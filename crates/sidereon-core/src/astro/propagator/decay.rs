//! Orbital decay helper built on the numerical propagator and drag force.
//!
//! The scan samples geodetic altitude on a coarse elapsed-time grid and refines
//! the first endpoint that falls at or below the reentry altitude. A coarse step
//! longer than the time spent below the threshold at perigee can miss a brief
//! crossing; callers should keep `scan_step_s` well below the orbital period,
//! for example no more than about one twentieth of the period in near-circular
//! decay cases.

use crate::astro::atmosphere::MAX_ALTITUDE_KM;
use crate::astro::constants::{J2_EARTH, MU_EARTH, RE_EARTH};
use crate::astro::error::PropagationError;
use crate::astro::events::root::{try_bisect_crossing_until, RootError};
use crate::astro::forces::drag::geodetic_altitude_km;
use crate::astro::forces::{DragForce, DragParameters, SpaceWeatherSource};
use crate::astro::integrators::DormandPrince853;
use crate::astro::propagator::api::{IntegrationMethod, IntegratorOptions, PropagationContext};
use crate::astro::propagator::driver::PropagationForceModel;
use crate::astro::propagator::numerical::{ForceModelKind, IntegratorKind, StatePropagator};
use crate::astro::state::CartesianState;

/// Result of an orbital-lifetime estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecayEstimate {
    /// Seconds from the initial epoch to reentry.
    pub time_to_decay_s: f64,
    /// State at reentry.
    pub reentry_state: CartesianState,
    /// Geodetic altitude at the reported state, km.
    pub reentry_altitude_km: f64,
}

/// Configuration for a decay run.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct DecayConfig {
    /// Gravity choice layered under drag. [`Self::new`] selects
    /// [`PropagationForceModel::TwoBodyJ2`]: J2 changes the altitude along the
    /// orbit, and so the density the drag is computed from.
    pub force_model: PropagationForceModel,
    /// Gravitational-parameter override, km^3/s^2.
    pub mu_km3_s2: Option<f64>,
    /// Numerical integrator.
    pub integrator: IntegratorKind,
    /// Integrator options. Automatic selection permits steps below
    /// `min_step` if the drag cutoff requires them to locate reentry. An
    /// estimate holds the reentry state only, so `dense_output` has no effect.
    pub options: IntegratorOptions,
    /// Drag parameters.
    pub drag: DragParameters,
    /// Reentry threshold altitude, km.
    pub reentry_altitude_km: f64,
    /// Coarse scan step, s.
    pub scan_step_s: f64,
    /// Bisection time tolerance, s.
    pub crossing_tolerance_s: f64,
    /// Maximum elapsed scan horizon, s.
    pub max_duration_s: f64,
    /// Maximum number of coarse scan samples.
    pub max_scan_samples: u32,
}

impl DecayConfig {
    /// Default reentry altitude, km.
    pub const DEFAULT_REENTRY_ALTITUDE_KM: f64 = DragForce::DEFAULT_REENTRY_ALTITUDE_KM;
    /// Default coarse scan step, s.
    pub const DEFAULT_SCAN_STEP_S: f64 = 60.0;
    /// Default bisection time tolerance, s.
    pub const DEFAULT_CROSSING_TOLERANCE_S: f64 = 1.0;
    /// Default maximum coarse scan samples.
    pub const DEFAULT_MAX_SCAN_SAMPLES: u32 = 200_000;
    /// Default maximum elapsed scan horizon, s.
    pub const DEFAULT_MAX_DURATION_S: f64 =
        Self::DEFAULT_MAX_SCAN_SAMPLES as f64 * Self::DEFAULT_SCAN_STEP_S;

    /// Build a decay config around required drag parameters.
    pub fn new(drag: DragParameters) -> Self {
        Self {
            force_model: PropagationForceModel::TwoBodyJ2,
            mu_km3_s2: None,
            integrator: IntegratorKind::Dp54,
            options: IntegratorOptions::default(),
            drag,
            reentry_altitude_km: Self::DEFAULT_REENTRY_ALTITUDE_KM,
            scan_step_s: Self::DEFAULT_SCAN_STEP_S,
            crossing_tolerance_s: Self::DEFAULT_CROSSING_TOLERANCE_S,
            max_duration_s: Self::DEFAULT_MAX_DURATION_S,
            max_scan_samples: Self::DEFAULT_MAX_SCAN_SAMPLES,
        }
    }

    /// Replace the gravity choice.
    pub fn with_force_model(mut self, force_model: PropagationForceModel) -> Self {
        self.force_model = force_model;
        self
    }

    /// Replace the gravitational parameter override.
    pub fn with_mu_km3_s2(mut self, mu_km3_s2: Option<f64>) -> Self {
        self.mu_km3_s2 = mu_km3_s2;
        self
    }

    /// Replace the integrator.
    pub fn with_integrator(mut self, integrator: IntegratorKind) -> Self {
        self.integrator = integrator;
        self
    }

    /// Replace the integrator options.
    pub fn with_options(mut self, options: IntegratorOptions) -> Self {
        self.options = options;
        self
    }

    /// Replace the reentry altitude, km.
    pub fn with_reentry_altitude_km(mut self, reentry_altitude_km: f64) -> Self {
        self.reentry_altitude_km = reentry_altitude_km;
        self
    }

    /// Replace the coarse scan step, s.
    pub fn with_scan_step_s(mut self, scan_step_s: f64) -> Self {
        self.scan_step_s = scan_step_s;
        self
    }

    /// Replace the crossing tolerance, s.
    pub fn with_crossing_tolerance_s(mut self, crossing_tolerance_s: f64) -> Self {
        self.crossing_tolerance_s = crossing_tolerance_s;
        self
    }

    /// Replace the maximum scan horizon, s.
    pub fn with_max_duration_s(mut self, max_duration_s: f64) -> Self {
        self.max_duration_s = max_duration_s;
        self
    }

    /// Replace the maximum coarse sample count.
    pub fn with_max_scan_samples(mut self, max_scan_samples: u32) -> Self {
        self.max_scan_samples = max_scan_samples;
        self
    }
}

/// Error returned by [`estimate_decay`].
#[derive(Debug, Clone, thiserror::Error)]
pub enum DecayError {
    /// Propagation or altitude evaluation failed.
    #[error("propagation failed: {0}")]
    Propagation(PropagationError),
    /// A config field was out of domain.
    #[error("invalid decay config field: {0}")]
    InvalidConfig(&'static str),
    /// The orbit did not decay within the requested horizon.
    #[error("no decay within horizon {horizon_s} s")]
    NoDecayWithinHorizon {
        /// Configured maximum elapsed scan time, in seconds, reached before a crossing was found.
        horizon_s: f64,
    },
    /// The coarse scan hit its sample budget before the horizon.
    #[error("scan budget exhausted after {samples} samples and {scanned_s} s")]
    ScanBudgetExhausted {
        /// Elapsed time covered by completed coarse samples, in seconds, when the budget check failed.
        scanned_s: f64,
        /// Number of completed coarse propagation samples reported at the budget check.
        samples: u32,
    },
}

/// Estimate time to reentry using drag-perturbed numerical propagation.
pub fn estimate_decay(
    initial: CartesianState,
    config: &DecayConfig,
) -> Result<DecayEstimate, DecayError> {
    let ctx = PropagationContext::default();
    estimate_decay_driver(initial, config, None, &ctx)
}

/// Estimate time to reentry using drag-perturbed numerical propagation with an
/// explicit [`PropagationContext`].
///
/// Passing [`PropagationContext::default`] is equivalent to [`estimate_decay`];
/// any UT1 departure encountered during the scan or bisection is recorded in
/// `ctx`.
pub fn estimate_decay_with_context(
    initial: CartesianState,
    config: &DecayConfig,
    ctx: &PropagationContext,
) -> Result<DecayEstimate, DecayError> {
    estimate_decay_driver(initial, config, None, ctx)
}

/// Estimate time to reentry using per-epoch space weather from `source`.
///
/// `config.drag` supplies the ballistic coefficient and cutoff altitude; its
/// fixed [`crate::astro::forces::SpaceWeather`] value is not consulted.
pub fn estimate_decay_with_source(
    initial: CartesianState,
    config: &DecayConfig,
    source: &SpaceWeatherSource,
) -> Result<DecayEstimate, DecayError> {
    let ctx = PropagationContext::default();
    estimate_decay_driver(initial, config, Some(source), &ctx)
}

/// Estimate time to reentry using per-epoch space weather from `source` and an
/// explicit [`PropagationContext`].
///
/// `config.drag` supplies the ballistic coefficient and cutoff altitude; its
/// fixed [`crate::astro::forces::SpaceWeather`] value is not consulted. Passing
/// [`PropagationContext::default`] is equivalent to
/// [`estimate_decay_with_source`].
pub fn estimate_decay_with_source_and_context(
    initial: CartesianState,
    config: &DecayConfig,
    source: &SpaceWeatherSource,
    ctx: &PropagationContext,
) -> Result<DecayEstimate, DecayError> {
    estimate_decay_driver(initial, config, Some(source), ctx)
}

fn estimate_decay_driver(
    initial: CartesianState,
    config: &DecayConfig,
    source: Option<&SpaceWeatherSource>,
    ctx: &PropagationContext,
) -> Result<DecayEstimate, DecayError> {
    validate_config(config)?;

    let initial_altitude = geodetic_altitude_km(&initial, ctx).map_err(DecayError::Propagation)?;
    if initial_altitude <= config.reentry_altitude_km {
        return Ok(DecayEstimate {
            time_to_decay_s: 0.0,
            reentry_state: initial,
            reentry_altitude_km: initial_altitude,
        });
    }

    let initial_epoch = initial.epoch_tdb_seconds;
    let mut elapsed_s = 0.0;
    let mut samples = 0_u32;
    let mut current = initial;

    loop {
        if elapsed_s >= config.max_duration_s {
            return Err(DecayError::NoDecayWithinHorizon {
                horizon_s: config.max_duration_s,
            });
        }
        if samples >= config.max_scan_samples {
            return Err(DecayError::ScanBudgetExhausted {
                scanned_s: elapsed_s,
                samples,
            });
        }

        let next_elapsed_s = (elapsed_s + config.scan_step_s).min(config.max_duration_s);
        let next_state =
            propagate_segment(current, initial_epoch + next_elapsed_s, config, source, ctx)?;
        samples += 1;
        let next_altitude =
            geodetic_altitude_km(&next_state, ctx).map_err(DecayError::Propagation)?;

        if next_altitude <= config.reentry_altitude_km {
            return refine_reentry(
                initial_epoch,
                current,
                elapsed_s,
                next_elapsed_s,
                config,
                source,
                ctx,
            );
        }

        elapsed_s = next_elapsed_s;
        current = next_state;
    }
}

fn validate_config(config: &DecayConfig) -> Result<(), DecayError> {
    validate_positive("scan_step_s", config.scan_step_s)?;
    validate_positive("crossing_tolerance_s", config.crossing_tolerance_s)?;
    validate_positive("max_duration_s", config.max_duration_s)?;
    if config.max_scan_samples == 0 {
        return Err(DecayError::InvalidConfig("max_scan_samples"));
    }
    if !config.reentry_altitude_km.is_finite() {
        return Err(DecayError::InvalidConfig("reentry_altitude_km"));
    }
    if !(0.0..=MAX_ALTITUDE_KM).contains(&config.reentry_altitude_km) {
        return Err(DecayError::InvalidConfig("reentry_altitude_km"));
    }
    if config.reentry_altitude_km < config.drag.cutoff_altitude_km() {
        return Err(DecayError::InvalidConfig("reentry_altitude_km"));
    }
    Ok(())
}

fn validate_positive(field: &'static str, value: f64) -> Result<(), DecayError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(DecayError::InvalidConfig(field));
    }
    Ok(())
}

fn refine_reentry(
    initial_epoch: f64,
    low_state: CartesianState,
    low_elapsed_s: f64,
    high_elapsed_s: f64,
    config: &DecayConfig,
    source: Option<&SpaceWeatherSource>,
    ctx: &PropagationContext,
) -> Result<DecayEstimate, DecayError> {
    let threshold = config.reentry_altitude_km;
    let root_elapsed_s = try_bisect_crossing_until(
        low_elapsed_s,
        high_elapsed_s,
        |elapsed_s| {
            let state =
                propagate_segment(low_state, initial_epoch + elapsed_s, config, source, ctx)?;
            let altitude = geodetic_altitude_km(&state, ctx).map_err(DecayError::Propagation)?;
            Ok(altitude - threshold)
        },
        |lo, hi| (lo + hi) * 0.5,
        |lo, hi| (hi - lo).abs() <= config.crossing_tolerance_s,
    )
    .map_err(map_root_error)?;

    let reentry_state = propagate_segment(
        low_state,
        initial_epoch + root_elapsed_s,
        config,
        source,
        ctx,
    )?;
    let reentry_altitude_km =
        geodetic_altitude_km(&reentry_state, ctx).map_err(DecayError::Propagation)?;
    Ok(DecayEstimate {
        time_to_decay_s: reentry_state.epoch_tdb_seconds - initial_epoch,
        reentry_state,
        reentry_altitude_km,
    })
}

fn map_root_error(error: RootError<DecayError>) -> DecayError {
    match error {
        RootError::Predicate(error) => error,
        RootError::InvalidInput { field, reason } => DecayError::Propagation(
            PropagationError::NumericalFailure(format!("drag decay bisection {field} {reason}")),
        ),
    }
}

fn propagate_segment(
    initial: CartesianState,
    t_end_tdb_seconds: f64,
    config: &DecayConfig,
    source: Option<&SpaceWeatherSource>,
    ctx: &PropagationContext,
) -> Result<CartesianState, DecayError> {
    let mut propagator = StatePropagator {
        initial,
        force_model: force_model_kind(config),
        integrator: config.integrator,
        options: config.options,
        drag: Some(config.drag),
        space_weather: source.cloned(),
    };
    let result = propagator.propagate_to_with_context(t_end_tdb_seconds, ctx);
    let result = match result {
        Err(error)
            if config.options.method == Some(IntegrationMethod::Automatic)
                && DormandPrince853::is_minimum_step_error(&error) =>
        {
            propagator.options.min_step = 0.0;
            propagator.propagate_to_with_context(t_end_tdb_seconds, ctx)
        }
        result => result,
    };
    result
        .map(|result| result.final_state)
        .map_err(DecayError::Propagation)
}

fn force_model_kind(config: &DecayConfig) -> ForceModelKind {
    let mu_km3_s2 = config.mu_km3_s2.unwrap_or(MU_EARTH);
    match config.force_model {
        PropagationForceModel::TwoBody => ForceModelKind::TwoBody { mu_km3_s2 },
        PropagationForceModel::TwoBodyJ2 => ForceModelKind::TwoBodyJ2 {
            mu_km3_s2,
            re_km: RE_EARTH,
            j2: J2_EARTH,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::constants::RE_EARTH;
    use crate::astro::forces::SpaceWeather;
    use crate::astro::frames::orientation::{
        EarthOrientationProvider, TdbEarthOrientationProvider,
    };
    use crate::astro::frames::transforms::geodetic_to_itrs;

    const TEST_EPOCH_S: f64 = 646_315_200.0;

    fn state_from_geodetic_alt(epoch: f64, altitude_km: f64) -> CartesianState {
        let (x_ecef, y_ecef, z_ecef) =
            geodetic_to_itrs(0.0, 0.0, altitude_km).expect("valid geodetic");
        let orientation = TdbEarthOrientationProvider::new()
            .orientation_at_tdb_seconds(epoch)
            .expect("valid orientation");
        let pos_eci = orientation
            .itrf_to_gcrf_position_km([x_ecef, y_ecef, z_ecef])
            .expect("valid ITRF to GCRF");
        let r = RE_EARTH + altitude_km;
        let v = (MU_EARTH / r).sqrt();
        CartesianState::new(
            epoch,
            pos_eci,
            [-v * pos_eci[1] / r, v * pos_eci[0] / r, 0.0],
        )
    }

    fn decay_drag() -> DragParameters {
        DragParameters::from_bc_factor_m2_kg(
            0.8,
            SpaceWeather::default(),
            DragForce::DEFAULT_REENTRY_ALTITUDE_KM,
        )
        .expect("valid drag")
    }

    fn decay_options() -> IntegratorOptions {
        IntegratorOptions {
            method: None,
            abs_tol: 1.0e-8,
            rel_tol: 1.0e-10,
            initial_step: 5.0,
            min_step: 1.0e-6,
            max_step: 30.0,
            max_steps: 200_000,
            dense_output: false,
        }
    }

    fn base_config() -> DecayConfig {
        DecayConfig::new(decay_drag())
            .with_options(decay_options())
            .with_scan_step_s(60.0)
            .with_crossing_tolerance_s(2.0)
            .with_max_duration_s(50_000.0)
            .with_max_scan_samples(2_000)
    }

    #[test]
    fn polar_reentry_decays_under_strong_magnetic_activity() {
        // Over the poles at 110 to 120 km the temperature of the model is
        // negative at some places at this Ap (see `atmosphere::gtd7`), and the
        // path with J2 meets one. The anomalous oxygen density is slightly
        // negative there.
        let drag = DragParameters::from_bc_factor_m2_kg(
            0.05,
            SpaceWeather {
                f107: 200.0,
                f107a: 180.0,
                ap: 400.0,
            },
            DragForce::DEFAULT_REENTRY_ALTITUDE_KM,
        )
        .expect("valid drag");
        let radius = RE_EARTH + 125.0;
        let initial = CartesianState::new(
            TEST_EPOCH_S,
            [radius, 0.0, 0.0],
            [0.0, 0.0, (MU_EARTH / radius).sqrt()],
        );
        for force_model in [
            PropagationForceModel::TwoBodyJ2,
            PropagationForceModel::TwoBody,
        ] {
            let config = DecayConfig::new(drag)
                .with_force_model(force_model)
                .with_scan_step_s(60.0)
                .with_crossing_tolerance_s(2.0)
                .with_max_duration_s(50_000.0)
                .with_max_scan_samples(2_000);
            let estimate = estimate_decay(initial, &config).expect("polar decay");
            assert!((estimate.reentry_altitude_km - config.reentry_altitude_km).abs() < 1.0);
        }
    }

    #[test]
    fn estimate_decay_brackets_and_refines_reentry() {
        let initial = state_from_geodetic_alt(TEST_EPOCH_S, 125.0);
        let config = base_config();
        let estimate = estimate_decay(initial, &config).expect("decays within horizon");

        assert!(estimate.time_to_decay_s > 0.0);
        assert_eq!(
            estimate.time_to_decay_s.to_bits(),
            (estimate.reentry_state.epoch_tdb_seconds - initial.epoch_tdb_seconds).to_bits()
        );
        let ctx = PropagationContext::default();
        let before = propagate_segment(
            initial,
            initial.epoch_tdb_seconds + estimate.time_to_decay_s - config.crossing_tolerance_s,
            &config,
            None,
            &ctx,
        )
        .expect("before crossing");
        let after = propagate_segment(
            initial,
            initial.epoch_tdb_seconds + estimate.time_to_decay_s + config.crossing_tolerance_s,
            &config,
            None,
            &ctx,
        )
        .expect("after crossing");
        let before_alt = geodetic_altitude_km(&before, &ctx).expect("before altitude");
        let after_alt = geodetic_altitude_km(&after, &ctx).expect("after altitude");
        let altitude_window_km = (before_alt - after_alt).abs().max(1.0e-6);
        assert!(
            (estimate.reentry_altitude_km - config.reentry_altitude_km).abs() <= altitude_window_km
        );

        let high = state_from_geodetic_alt(TEST_EPOCH_S, 700.0);
        let no_decay = base_config()
            .with_max_duration_s(120.0)
            .with_max_scan_samples(10);
        match estimate_decay(high, &no_decay).expect_err("short horizon should stop") {
            DecayError::NoDecayWithinHorizon { horizon_s } => assert_eq!(horizon_s, 120.0),
            other => panic!("expected horizon stop, got {other:?}"),
        }

        let budget = base_config()
            .with_max_duration_s(10_000.0)
            .with_max_scan_samples(2);
        match estimate_decay(high, &budget).expect_err("sample budget should stop") {
            DecayError::ScanBudgetExhausted { scanned_s, samples } => {
                assert_eq!(scanned_s, 120.0);
                assert_eq!(samples, 2);
            }
            other => panic!("expected scan budget stop, got {other:?}"),
        }
    }

    #[test]
    fn dense_output_has_no_effect_on_a_decay_estimate() {
        let initial = state_from_geodetic_alt(TEST_EPOCH_S, 125.0);
        for method in [
            IntegrationMethod::Automatic,
            IntegrationMethod::DormandPrince853,
            IntegrationMethod::DormandPrince54,
        ] {
            let [plain, dense] = [false, true].map(|dense| {
                let options = decay_options()
                    .with_method(Some(method))
                    .with_dense_output(dense);
                estimate_decay(initial, &base_config().with_options(options))
                    .map(|estimate| estimate.reentry_state)
                    .map_err(|error| error.to_string())
            });
            assert_eq!(plain, dense, "{method:?}");
        }
    }

    #[test]
    fn default_decay_config_propagates_with_j2() {
        let config = DecayConfig::new(decay_drag());
        assert_eq!(config.force_model, PropagationForceModel::TwoBodyJ2);
        let initial = state_from_geodetic_alt(TEST_EPOCH_S, 125.0);
        let decay = |config: DecayConfig| {
            estimate_decay(initial, &config)
                .expect("decays within horizon")
                .time_to_decay_s
        };
        let stated = config.with_force_model(PropagationForceModel::TwoBodyJ2);
        let two_body = config.with_force_model(PropagationForceModel::TwoBody);
        assert_eq!(decay(config).to_bits(), decay(stated).to_bits());
        assert_ne!(decay(config).to_bits(), decay(two_body).to_bits());
    }

    #[test]
    fn estimate_decay_zero_when_initial_below_threshold() {
        let initial = state_from_geodetic_alt(TEST_EPOCH_S, 90.0);
        let estimate = estimate_decay(initial, &base_config()).expect("initial is below threshold");

        assert_eq!(estimate.time_to_decay_s, 0.0);
        assert_eq!(estimate.reentry_state, initial);
        assert!(estimate.reentry_altitude_km <= DecayConfig::DEFAULT_REENTRY_ALTITUDE_KM);
    }

    #[test]
    fn estimate_decay_outside_ut1_table_succeeds_under_default_and_refuses_under_strict_context() {
        use crate::astro::time::DegradeReason;
        use std::sync::Arc;

        // 2028-01-01 00:00:00 TDB (after embedded UT1 table coverage).
        let state = CartesianState::new(883_569_600.0, [6503.137, 0.0, 0.0], [0.0, 7.83, 0.0]);
        let config = base_config();

        let default_estimate =
            estimate_decay(state, &config).expect("default context decay succeeds after UT1 table");
        assert!(default_estimate.time_to_decay_s > 0.0);

        let default_ctx = PropagationContext::default();
        let ctx_estimate = estimate_decay_with_context(state, &config, &default_ctx)
            .expect("explicit default context decay succeeds");
        assert_eq!(ctx_estimate, default_estimate);
        assert_eq!(
            default_ctx.ut1_departure(),
            Some(DegradeReason::AfterCoverage)
        );

        let fixed_source = SpaceWeatherSource::Fixed(config.drag.space_weather());
        let sourced_ctx = PropagationContext::default();
        let sourced_estimate =
            estimate_decay_with_source_and_context(state, &config, &fixed_source, &sourced_ctx)
                .expect("sourced decay with default context succeeds");
        assert_eq!(sourced_estimate, default_estimate);
        assert_eq!(
            sourced_ctx.ut1_departure(),
            Some(DegradeReason::AfterCoverage)
        );

        let strict_ctx = PropagationContext::new()
            .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
        assert!(matches!(
            estimate_decay_with_context(state, &config, &strict_ctx),
            Err(DecayError::Propagation(
                PropagationError::Ut1OutsideCoverage(DegradeReason::AfterCoverage)
            ))
        ));
        assert!(matches!(
            estimate_decay_with_source_and_context(state, &config, &fixed_source, &strict_ctx),
            Err(DecayError::Propagation(
                PropagationError::Ut1OutsideCoverage(DegradeReason::AfterCoverage)
            ))
        ));
    }

    #[test]
    fn automatic_decay_retries_after_dp853_minimum_step_failure() {
        let initial = state_from_geodetic_alt(TEST_EPOCH_S, 125.0);
        let config = DecayConfig::new(decay_drag())
            .with_force_model(PropagationForceModel::TwoBody)
            .with_scan_step_s(60.0)
            .with_crossing_tolerance_s(2.0)
            .with_max_duration_s(50_000.0)
            .with_max_scan_samples(2_000);

        // Explicit DP853 does not retry, proving this trajectory hits
        // Hipparchus's minimum-step failure at the drag cutoff discontinuity.
        let no_retry = config.with_options(IntegratorOptions {
            method: Some(IntegrationMethod::DormandPrince853),
            ..config.options
        });
        match estimate_decay(initial, &no_retry) {
            Err(DecayError::Propagation(ref error))
                if DormandPrince853::is_minimum_step_error(error) => {}
            other => panic!("expected minimum-step failure without retry, got {other:?}"),
        }

        // Default Automatic retries the failing segment with min_step = 0.
        // Hipparchus throws its minimum-step error at the drag cutoff
        // discontinuity, so no external reference value exists for this
        // recovery path; check the crossing bracket and pin the output bits as
        // a regression lock.
        let estimate = estimate_decay(initial, &config).expect("automatic decay retries");
        assert_eq!(
            estimate.time_to_decay_s.to_bits(),
            (estimate.reentry_state.epoch_tdb_seconds - initial.epoch_tdb_seconds).to_bits()
        );
        let ctx = PropagationContext::default();
        let before = propagate_segment(
            initial,
            initial.epoch_tdb_seconds + estimate.time_to_decay_s - config.crossing_tolerance_s,
            &config,
            None,
            &ctx,
        )
        .expect("before crossing");
        let after = propagate_segment(
            initial,
            initial.epoch_tdb_seconds + estimate.time_to_decay_s + config.crossing_tolerance_s,
            &config,
            None,
            &ctx,
        )
        .expect("after crossing");
        let before_alt = geodetic_altitude_km(&before, &ctx).expect("before altitude");
        let after_alt = geodetic_altitude_km(&after, &ctx).expect("after altitude");
        assert!(before_alt > config.reentry_altitude_km, "{before_alt}");
        assert!(after_alt <= config.reentry_altitude_km, "{after_alt}");
        let altitude_window_km = (before_alt - after_alt).abs().max(1.0e-6);
        assert!(
            (estimate.reentry_altitude_km - config.reentry_altitude_km).abs() <= altitude_window_km
        );

        // Regression lock for the min_step = 0 retry path under Automatic.
        assert_eq!(estimate.time_to_decay_s.to_bits(), 0x4084_2f80_0000_0000);
        assert_eq!(
            estimate.reentry_altitude_km.to_bits(),
            0x4058_fb99_a401_2d76
        );
        assert_eq!(
            estimate.reentry_state.epoch_tdb_seconds.to_bits(),
            0x41c3_42ff_a2f8_0000
        );
        assert_eq!(
            estimate.reentry_state.position_array().map(f64::to_bits),
            [
                0x40b2_8aad_f096_6b32,
                0xc0b1_3872_5642_a298,
                0xbfe0_95c5_2df1_1c8b,
            ]
        );
        assert_eq!(
            estimate.reentry_state.velocity_array().map(f64::to_bits),
            [
                0x4013_a2b4_ae4e_061a,
                0x4015_f85b_3559_40df,
                0x3f41_3fc2_f488_c75d,
            ]
        );
    }
}
