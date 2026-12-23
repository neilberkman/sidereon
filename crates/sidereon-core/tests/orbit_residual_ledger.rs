//! Clean-room validation for the SP3-style orbit fit.
//!
//! Oracles are generated from the crate's published numerical propagators and
//! public frame transforms. No external source code or non-public data is used.
//! The fit integrates with TT as the time argument and labels states in TDB;
//! where a test needs the fit's own trajectory to the bit it propagates with
//! [`propagate_variational`], which does the same.

use std::sync::Arc;

use serde::Deserialize;
use sidereon_core::astro::error::PropagationError;
use sidereon_core::astro::forces::{
    CompositeForceModel, DragParameters, ForceModel, J2Gravity, SpaceWeather, SpaceWeatherSource,
    TwoBodyGravity,
};
use sidereon_core::astro::frames::orientation::{
    EarthOrientationProvider, PolarMotionSample, PolarMotionSeriesEarthOrientationProvider,
    TdbEarthOrientationProvider,
};
use sidereon_core::astro::frames::transforms::gcrs_to_itrs_compute;
use sidereon_core::astro::math::least_squares::{SolveOptions, TrustRegionSolve};
use sidereon_core::astro::propagator::{
    propagate_variational, ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions,
    PropagationContext, StatePropagator, VariationalEpoch, VariationalEquations,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::civil::{
    civil_from_j2000_seconds, j2000_seconds, j2000_seconds_from_split,
    split_julian_date_from_j2000_seconds,
};
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::astro::time::scales::ut1_coverage;
use sidereon_core::astro::time::scales::TimeScales;
use sidereon_core::ephemeris::{
    fit_precise_ephemeris_sample_orbit, fit_precise_ephemeris_sample_orbit_with_initial_state,
    OrbitFitCovariance, OrbitFitError, OrbitFitOptions, PreciseEphemerisSample,
};
use sidereon_core::geometry_quality::ObservabilityTier;
use sidereon_core::orbit_determination::{OrbitFitEstimator, OrbitFitReport};
use sidereon_core::{GnssSatelliteId, GnssSystem};

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn instant_at(scale: TimeScale, epoch_j2000_s: i64) -> Instant {
    let (jd_whole, fraction) = split_julian_date_from_j2000_seconds(epoch_j2000_s);
    Instant::from_julian_date(
        scale,
        JulianDateSplit::new(jd_whole, fraction).expect("valid split Julian date"),
    )
}

fn time_scales_at(scale: TimeScale, epoch_j2000_s: i64) -> TimeScales {
    let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(epoch_j2000_s);
    TimeScales::from_scale(
        scale,
        year as i32,
        month as i32,
        day as i32,
        hour as i32,
        minute as i32,
        second as f64,
    )
    .expect("time scales in embedded coverage")
}

fn fit_options(force_model: ForceModelKind) -> OrbitFitOptions {
    let mut integrator_options = IntegratorOptions::default();
    integrator_options.abs_tol = 1.0e-12;
    integrator_options.max_step = 60.0;
    let mut solver_options = SolveOptions::default();
    solver_options.gtol = 1.0e-15;
    solver_options.ftol = 1.0e-15;
    solver_options.xtol = 1.0e-15;
    solver_options.max_nfev = 1200;
    let mut options = OrbitFitOptions::default();
    options.force_model = force_model;
    options.integrator = IntegratorKind::Dp54;
    options.integrator_options = integrator_options;
    options.solver_options = solver_options;
    options
}

/// Samples of `initial`, at the first of `epochs_j2000_s`, propagated with
/// `force` as the fit propagates: TT elapsed between the samples' own
/// epochs, states at their TDB.
fn generated_samples(
    sat: GnssSatelliteId,
    scale: TimeScale,
    initial: CartesianState,
    force: &dyn ForceModel,
    epochs_j2000_s: &[i64],
    options: IntegratorOptions,
) -> Vec<PreciseEphemerisSample> {
    let tt = |epoch: i64| {
        let ts = time_scales_at(scale, epoch);
        j2000_seconds_from_split(ts.jd_whole, ts.tt_fraction)
    };
    let tt0 = tt(epochs_j2000_s[0]);
    let epochs: Vec<VariationalEpoch> = epochs_j2000_s
        .iter()
        .map(|&epoch| VariationalEpoch {
            tdb_j2000_s: tdb_seconds_at(scale, epoch),
            elapsed_tt_s: tt(epoch) - tt0,
        })
        .collect();
    let states: Vec<CartesianState> = propagate_variational(
        initial,
        &epochs,
        &VariationalEquations {
            force,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &options,
        &PropagationContext::default(),
    )
    .expect("generated truth arc")
    .into_iter()
    .map(|propagated| propagated.state)
    .collect();
    to_samples(sat, scale, &states, epochs_j2000_s)
}

/// Two-body gravity plus J2, as [`ForceModelKind::two_body_j2`] builds it.
fn two_body_j2_force() -> CompositeForceModel {
    let mut force = CompositeForceModel::new();
    force.add(Box::new(TwoBodyGravity::default()));
    force.add(Box::new(J2Gravity::default()));
    force
}

/// Samples of `initial` propagated with the force model, integrator and
/// propagation context of `options` to whole-second epochs in `scale`, the
/// first of which is the initial state's epoch. Both [`StatePropagator`] and
/// the fit integrate with elapsed TT as the independent variable and pass TDB
/// epochs to the force models.
fn generated_samples_with_context(
    sat: GnssSatelliteId,
    scale: TimeScale,
    initial: CartesianState,
    epochs_j2000_s: &[i64],
    options: &OrbitFitOptions,
) -> Vec<PreciseEphemerisSample> {
    let propagator = StatePropagator {
        initial,
        force_model: options.force_model,
        integrator: options.integrator,
        options: options.integrator_options,
        drag: None,
        space_weather: None,
    };
    let epochs: Vec<f64> = epochs_j2000_s
        .iter()
        .map(|&epoch| tdb_seconds_at(scale, epoch))
        .collect();
    let states = propagator
        .ephemeris_with_context(&epochs, &options.propagation_context)
        .expect("generated truth arc");
    to_samples(sat, scale, &states, epochs_j2000_s)
}

/// ITRS samples of GCRS states at whole-second epochs in `scale`.
fn to_samples(
    sat: GnssSatelliteId,
    scale: TimeScale,
    states: &[CartesianState],
    epochs_j2000_s: &[i64],
) -> Vec<PreciseEphemerisSample> {
    states
        .iter()
        .zip(epochs_j2000_s)
        .map(|(state, &epoch)| {
            let ts = time_scales_at(scale, epoch);
            let (x_km, y_km, z_km) = gcrs_to_itrs_compute(
                state.position_km.x,
                state.position_km.y,
                state.position_km.z,
                &ts,
                false,
            )
            .expect("GCRS to ITRS");
            PreciseEphemerisSample::new(
                sat,
                instant_at(scale, epoch),
                [x_km * 1000.0, y_km * 1000.0, z_km * 1000.0],
                None,
            )
        })
        .collect()
}

fn state_position_error_km(a: CartesianState, b: CartesianState) -> f64 {
    let dx = a.position_km.x - b.position_km.x;
    let dy = a.position_km.y - b.position_km.y;
    let dz = a.position_km.z - b.position_km.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn state_velocity_error_km_s(a: CartesianState, b: CartesianState) -> f64 {
    let dx = a.velocity_km_s.x - b.velocity_km_s.x;
    let dy = a.velocity_km_s.y - b.velocity_km_s.y;
    let dz = a.velocity_km_s.z - b.velocity_km_s.z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[test]
fn dp54_self_consistency_recovers_own_dynamics_to_sub_micrometer_residuals() {
    let sat = gps(3);
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    let epochs: Vec<i64> = (0..=12).map(|step| start + step * 60).collect();
    let initial = CartesianState::new(
        tdb_seconds_at(TimeScale::Gpst, start),
        [7078.0, -30.0, 820.0],
        [0.20, 7.35, 1.05],
    );
    let mut options = fit_options(ForceModelKind::two_body());
    options.integrator_options.method = Some(IntegrationMethod::DormandPrince54);
    let samples = generated_samples(
        sat,
        TimeScale::Gpst,
        initial,
        &TwoBodyGravity::default(),
        &epochs,
        options.integrator_options,
    );

    let report =
        fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, sat, initial, &options)
            .expect("self fit succeeds");
    let fit = report.fits.get(&sat).expect("fit for satellite");
    let stats = report
        .ledger
        .per_sat
        .get(&sat)
        .expect("ledger for satellite");

    assert_eq!(fit.geometry_quality.tier, ObservabilityTier::Nominal);
    assert!(
        stats.rms_3d_m < 1.0e-9,
        "self-consistency RMS was {:.17e} m",
        stats.rms_3d_m
    );
    assert!(
        state_position_error_km(fit.initial_state, initial) < 1.0e-12,
        "position error was {:.17e} km",
        state_position_error_km(fit.initial_state, initial)
    );
    assert!(
        state_velocity_error_km_s(fit.initial_state, initial) < 1.0e-12,
        "velocity error was {:.17e} km/s",
        state_velocity_error_km_s(fit.initial_state, initial)
    );
}

#[test]
fn perturbed_truth_fit_beats_two_body_fit_strictly() {
    let sat = gps(7);
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    let epochs: Vec<i64> = (0..=24).map(|step| start + step * 300).collect();
    let initial = CartesianState::new(
        tdb_seconds_at(TimeScale::Gpst, start),
        [7078.0, 0.0, 900.0],
        [0.0, 7.32, 1.10],
    );
    let j2_options = fit_options(ForceModelKind::two_body_j2());
    let samples = generated_samples(
        sat,
        TimeScale::Gpst,
        initial,
        &two_body_j2_force(),
        &epochs,
        j2_options.integrator_options,
    );

    let perturbed_seed = CartesianState::new(
        tdb_seconds_at(TimeScale::Gpst, start),
        [
            initial.position_km.x + 0.050,
            initial.position_km.y - 0.025,
            initial.position_km.z + 0.020,
        ],
        [
            initial.velocity_km_s.x + 2.0e-5,
            initial.velocity_km_s.y - 1.0e-5,
            initial.velocity_km_s.z + 1.5e-5,
        ],
    );
    let two_body = fit_precise_ephemeris_sample_orbit_with_initial_state(
        &samples,
        sat,
        perturbed_seed,
        &fit_options(ForceModelKind::two_body()),
    )
    .expect("two-body fit succeeds");
    let j2 = fit_precise_ephemeris_sample_orbit_with_initial_state(
        &samples,
        sat,
        perturbed_seed,
        &j2_options,
    )
    .expect("matching-force fit succeeds");
    let two_body_fit = two_body.fits.get(&sat).expect("two-body fit");
    let j2_fit = j2.fits.get(&sat).expect("J2 fit");
    let two_body_rms = two_body.ledger.per_sat.get(&sat).unwrap().rms_3d_m;
    let j2_rms = j2.ledger.per_sat.get(&sat).unwrap().rms_3d_m;

    assert!(
        two_body_fit.seed_rms_3d_m > two_body_rms,
        "two-body solve did not reduce seed RMS"
    );
    assert!(
        two_body_rms > j2_rms,
        "matching force RMS {:.17e} m did not beat two-body {:.17e} m",
        j2_rms,
        two_body_rms
    );
    assert!(j2_rms < 2.5e-3, "matching-force RMS was {:.17e} m", j2_rms);
    assert_eq!(j2_fit.geometry_quality.tier, ObservabilityTier::Nominal);
}

#[test]
fn two_epoch_arc_returns_unbounded_covariance_and_low_n_ledger() {
    let sat = gps(11);
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    let epochs = [start, start + 600];
    let initial = CartesianState::new(
        tdb_seconds_at(TimeScale::Gpst, start),
        [7078.0, 0.0, 820.0],
        [0.15, 7.35, 1.00],
    );
    let options = fit_options(ForceModelKind::two_body());
    let samples = generated_samples(
        sat,
        TimeScale::Gpst,
        initial,
        &TwoBodyGravity::default(),
        &epochs,
        options.integrator_options,
    );

    let report =
        fit_precise_ephemeris_sample_orbit(&samples, sat, &options).expect("short fit succeeds");
    let fit = report.fits.get(&sat).expect("fit for satellite");
    let stats = report
        .ledger
        .per_sat
        .get(&sat)
        .expect("ledger for satellite");

    assert_eq!(fit.geometry_quality.tier, ObservabilityTier::ZeroRedundancy);
    assert_eq!(fit.covariance, OrbitFitCovariance::Unbounded);
    assert_eq!(stats.n, 2);
    assert!(stats.low_sample_count);
}

/// TDB seconds past J2000 of a whole-second epoch in `scale`.
fn tdb_seconds_at(scale: TimeScale, epoch_j2000_s: i64) -> f64 {
    let ts = time_scales_at(scale, epoch_j2000_s);
    j2000_seconds_from_split(ts.jd_whole, ts.tdb_fraction)
}

#[test]
fn the_fitted_initial_state_carries_the_tdb_epoch_of_the_first_sample() {
    let sat = gps(3);
    let start = j2000_seconds(2026, 6, 1, 0, 0, 0.0) as i64;
    let epochs: Vec<i64> = (0..=12).map(|step| start + step * 60).collect();
    let initial = CartesianState::new(
        tdb_seconds_at(TimeScale::Gpst, start),
        [7078.0, -30.0, 820.0],
        [0.20, 7.35, 1.05],
    );
    let options = fit_options(ForceModelKind::two_body());
    let samples = generated_samples(
        sat,
        TimeScale::Gpst,
        initial,
        &TwoBodyGravity::default(),
        &epochs,
        options.integrator_options,
    );
    let report = fit_precise_ephemeris_sample_orbit(&samples, sat, &options).expect("fit");
    let fit = report.fits.get(&sat).expect("fit for satellite");
    // GPS time runs 51.184 s behind TT; the state is labelled in TDB.
    let first_tdb = tdb_seconds_at(TimeScale::Gpst, start);
    assert!((first_tdb - start as f64 - 51.184).abs() < 2.0e-3);
    assert_eq!(fit.initial_state.epoch_tdb_seconds, first_tdb);
    // A seed is given at the same epoch; the samples' own seconds are not it.
    assert!(fit_precise_ephemeris_sample_orbit_with_initial_state(
        &samples,
        sat,
        fit.initial_state,
        &options
    )
    .is_ok());
    let mut gpst_labelled = fit.initial_state;
    gpst_labelled.epoch_tdb_seconds = start as f64;
    assert!(matches!(
        fit_precise_ephemeris_sample_orbit_with_initial_state(
            &samples,
            sat,
            gpst_labelled,
            &options
        ),
        Err(OrbitFitError::InvalidEpoch { .. })
    ));
    // The residual ledger keeps the samples' own time scale and seconds.
    assert_eq!(report.ledger.arc_span.time_scale, TimeScale::Gpst);
    assert_eq!(report.ledger.arc_span.start_j2000_s, start as f64);
}

#[test]
fn a_polar_motion_series_spanning_exactly_the_arc_covers_the_state_only_fit() {
    let sat = gps(5);
    let start = j2000_seconds(2020, 4, 1, 0, 0, 0.0) as i64;
    let epochs: Vec<i64> = (0..=8).map(|step| start + step * 900).collect();
    let first = tdb_seconds_at(TimeScale::Gpst, epochs[0]);
    let last = tdb_seconds_at(TimeScale::Gpst, epochs[8]);
    let pole = |epoch: f64| PolarMotionSample::from_arcseconds(epoch, 0.12, 0.31).expect("pole");
    let series = |from: f64, to: f64| -> Arc<dyn EarthOrientationProvider> {
        Arc::new(
            PolarMotionSeriesEarthOrientationProvider::new(vec![pole(from), pole(to)])
                .expect("series"),
        )
    };
    let kind = ForceModelKind::earth_phase_b(4, 4, None).expect("phase B");
    let initial = CartesianState::new(first, [15_934.0, 21_245.0, 1_200.0], [-2.235, 1.680, 3.170]);
    let mut options = fit_options(kind);
    options.propagation_context = PropagationContext::new()
        .with_body_fixed_frame_provider(series(first - 86_400.0, last + 86_400.0));
    let samples = generated_samples_with_context(sat, TimeScale::Gpst, initial, &epochs, &options);
    options.propagation_context =
        PropagationContext::new().with_body_fixed_frame_provider(series(first, last));
    let report = fit_precise_ephemeris_sample_orbit(&samples, sat, &options)
        .expect("the series covers every epoch the force models read");
    let fit = report.fits.get(&sat).expect("fit for satellite");
    assert_eq!(fit.initial_state.epoch_tdb_seconds, first);
    assert!(
        fit.fit_rms_3d_m < 1.0e-3,
        "fit RMS {:e} m",
        fit.fit_rms_3d_m
    );
}

fn circular_samples<const N: usize>(
    sat: GnssSatelliteId,
    step: i64,
) -> Vec<PreciseEphemerisSample> {
    use sidereon_core::astro::constants::MU_EARTH;
    let start = 646_315_200;
    let radius = 7078.0;
    let speed = (MU_EARTH / radius).sqrt();
    let epochs: [_; N] = std::array::from_fn(|i| start + step * i as i64);
    let states = epochs.map(|epoch| {
        let angle = speed / radius * (epoch - start) as f64;
        let (s, c) = (libm::sin(angle), libm::cos(angle));
        CartesianState::new(
            tdb_seconds_at(TimeScale::Gpst, epoch),
            [radius * c, radius * s, 0.0],
            [-speed * s, speed * c, 0.0],
        )
    });
    let mut samples = to_samples(sat, TimeScale::Gpst, &states, &epochs);
    for (sample, epoch) in samples.iter_mut().zip(epochs) {
        sample.epoch = Instant::from_nanos(TimeScale::Gpst, i128::from(epoch) * 1_000_000_000);
    }
    samples
}

fn state_bits(state: CartesianState) -> [u64; 7] {
    let [x, y, z] = state.position_array();
    let [vx, vy, vz] = state.velocity_array();
    [state.epoch_tdb_seconds, x, y, z, vx, vy, vz].map(f64::to_bits)
}

fn assert_fit_bits(actual: &OrbitFitReport, expected: &OrbitFitReport, label: &str) {
    let sat = gps(3);
    let actual_fit = &actual.fits[&sat];
    let expected_fit = &expected.fits[&sat];
    assert_eq!(
        state_bits(actual_fit.initial_state),
        state_bits(expected_fit.initial_state),
        "{label}: state"
    );
    let (
        OrbitFitCovariance::Estimated {
            matrix: actual_matrix,
        },
        OrbitFitCovariance::Estimated {
            matrix: expected_matrix,
        },
    ) = (&actual_fit.covariance, &expected_fit.covariance)
    else {
        panic!("{label}: expected estimated covariance");
    };
    assert_eq!(
        actual_matrix.map(|row| row.map(f64::to_bits)),
        expected_matrix.map(|row| row.map(f64::to_bits)),
        "{label}: covariance",
    );
    assert_eq!(
        actual_fit.geometry_quality.rank, expected_fit.geometry_quality.rank,
        "{label}: rank"
    );
    assert_eq!(
        actual_fit.iterations, expected_fit.iterations,
        "{label}: iterations"
    );
    assert_eq!(
        [actual_fit.seed_rms_3d_m, actual_fit.fit_rms_3d_m].map(f64::to_bits),
        [expected_fit.seed_rms_3d_m, expected_fit.fit_rms_3d_m].map(f64::to_bits),
        "{label}: RMS",
    );
    assert_eq!(
        actual.ledger.per_sat[&sat].rms_3d_m.to_bits(),
        expected.ledger.per_sat[&sat].rms_3d_m.to_bits(),
        "{label}: ledger RMS",
    );
}

#[test]
fn default_state_seed_uses_dp853() {
    let sat = gps(3);
    let samples = circular_samples::<4>(sat, 300);
    let mut options = OrbitFitOptions::default();
    options.force_model = ForceModelKind::two_body();
    let default = fit_precise_ephemeris_sample_orbit(&samples, sat, &options).unwrap();
    options.estimator = OrbitFitEstimator::NormalizedQr;
    options.integrator_options.method = Some(IntegrationMethod::DormandPrince853);
    let explicit = fit_precise_ephemeris_sample_orbit(&samples, sat, &options).unwrap();
    assert_fit_bits(&default, &explicit, "default normalized QR");
    options.integrator_options.method = None;
    let implicit = fit_precise_ephemeris_sample_orbit(&samples, sat, &options).unwrap();
    assert_fit_bits(
        &implicit,
        &explicit,
        "normalized QR with no method selected",
    );
}

#[test]
fn fitted_tdb_state_can_seed_the_same_arc() {
    let sat = gps(3);
    let fraction = 1.0_f64.next_down();
    let cases = [
        (instant_at(TimeScale::Tdb, 0), 0.0),
        (Instant::from_nanos(TimeScale::Tdb, -1), -1.0e-9),
        (
            Instant::from_julian_date(
                TimeScale::Tdb,
                JulianDateSplit::new(2_451_544.0, fraction).unwrap(),
            ),
            (fraction - 1.0) * 86_400.0,
        ),
    ];
    let mut options = OrbitFitOptions::default();
    options.force_model = ForceModelKind::two_body();
    options.estimator = OrbitFitEstimator::NormalizedQr;
    for (first_epoch, first_tdb) in cases {
        let samples = [0, 30, 60].map(|t| {
            let epoch = if t == 0 {
                first_epoch
            } else {
                instant_at(TimeScale::Tdb, t)
            };
            PreciseEphemerisSample::new(sat, epoch, [26_560_000.0, 1935.0 * t as f64, 0.0], None)
        });
        let report = fit_precise_ephemeris_sample_orbit(&samples, sat, &options).unwrap();
        let seed = report.fits[&sat].initial_state;
        // The fitted state carries the first sample's stored TDB.
        assert_eq!(seed.epoch_tdb_seconds.to_bits(), first_tdb.to_bits());
        let seeded =
            fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, sat, seed, &options)
                .unwrap();
        assert_eq!(seeded.fits[&sat].geometry_quality.rank, 6);
    }
}

#[test]
fn short_arc_covariance_uses_the_full_rank_design() {
    let sat = gps(3);
    let samples = [0, 1, 2].map(|i| {
        let epoch = Instant::from_nanos(TimeScale::Gpst, 646_315_200_000_000_000 + i * 100_000_000);
        let x = if i == 1 { 26_560_000.01 } else { 26_560_000.0 };
        PreciseEphemerisSample::new(sat, epoch, [x, 193.5 * i as f64, 0.0], None)
    });
    let mut options = OrbitFitOptions::default();
    options.force_model = ForceModelKind::two_body();
    options.estimator = OrbitFitEstimator::NormalizedQr;
    let report = fit_precise_ephemeris_sample_orbit(&samples, sat, &options).unwrap();
    let fit = &report.fits[&sat];
    assert_eq!(fit.geometry_quality.rank, 6);
    assert_eq!(fit.geometry_quality.redundancy, 3);
    let OrbitFitCovariance::Estimated { matrix } = &fit.covariance else {
        panic!("full-rank arc with three residual degrees of freedom");
    };
    assert!(matrix.iter().flatten().all(|x| x.is_finite()));
    assert!((0..6).all(|i| matrix[i][i] > 0.0));
    // Regression lock where the normalized normal matrix falls below the formal
    // cutoff. With unit weights, removing the driver scales gives the physical
    // design H. Covariance is (H^T H)^-1 times the sum of squared km residuals
    // divided by 9 - 6, the three residual degrees of freedom.
    assert_eq!(
        [matrix[0][0], matrix[0][3], matrix[3][3]].map(f64::to_bits),
        [
            0x3db1_9484_136d_6416,
            0xbdda_5ec6_1d0f_6879,
            0x3e10_7b3b_d22e_99ef
        ]
    );
}

/// State-only fit of a tagged release, written by
/// `fixtures-generators/orbit_state_fit_release/generate.sh`.
#[derive(Deserialize)]
struct ReleaseFixture {
    cases: Vec<ReleaseCase>,
}

#[derive(Deserialize)]
struct ReleaseCase {
    label: String,
    mu: f64,
    #[serde(default)]
    options: ReleaseSettings,
    samples: Vec<ReleaseSample>,
    seed: Option<[u64; 7]>,
    expected: ReleaseFit,
}

#[derive(Default, Deserialize)]
struct ReleaseSettings {
    method: Option<ReleaseMethod>,
    min_step: Option<u64>,
    linear_solve: Option<ReleaseSolve>,
}

#[derive(Deserialize)]
enum ReleaseMethod {
    DormandPrince853,
}

#[derive(Deserialize)]
enum ReleaseSolve {
    NalgebraLu,
    OwnedGaussianFirstTie,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ReleaseEpoch {
    Nanos { ns: String },
    JulianDate { jd: [u64; 2] },
}

#[derive(Deserialize)]
enum ReleaseScale {
    Utc,
    Gpst,
}

#[derive(Deserialize)]
struct ReleaseSample {
    scale: ReleaseScale,
    #[serde(flatten)]
    epoch: ReleaseEpoch,
    position: [u64; 3],
}

#[derive(Deserialize)]
struct ReleaseFit {
    state: [u64; 7],
    covariance: [[u64; 6]; 6],
    rank: usize,
    gdop: u64,
    rms: [u64; 3],
    iterations: usize,
}

impl ReleaseCase {
    fn samples(&self, sat: GnssSatelliteId) -> Vec<PreciseEphemerisSample> {
        self.samples
            .iter()
            .map(|sample| {
                let scale = match sample.scale {
                    ReleaseScale::Utc => TimeScale::Utc,
                    ReleaseScale::Gpst => TimeScale::Gpst,
                };
                let epoch = match &sample.epoch {
                    ReleaseEpoch::Nanos { ns } => Instant::from_nanos(scale, ns.parse().unwrap()),
                    ReleaseEpoch::JulianDate { jd } => {
                        let [whole, fraction] = jd.map(f64::from_bits);
                        Instant::from_julian_date(
                            scale,
                            JulianDateSplit::new(whole, fraction).unwrap(),
                        )
                    }
                };
                PreciseEphemerisSample::new(sat, epoch, sample.position.map(f64::from_bits), None)
            })
            .collect()
    }

    fn seed(&self) -> Option<CartesianState> {
        self.seed.map(|bits| {
            let [epoch, x, y, z, vx, vy, vz] = bits.map(f64::from_bits);
            CartesianState::new(epoch, [x, y, z], [vx, vy, vz])
        })
    }

    /// The release call's options: the defaults with two-body gravity and
    /// the case's integration and linear-solve settings.
    fn options(&self) -> OrbitFitOptions {
        let mut options = OrbitFitOptions::default();
        options.force_model = ForceModelKind::TwoBody { mu_km3_s2: self.mu };
        if let Some(ReleaseMethod::DormandPrince853) = self.options.method {
            options.integrator_options.method = Some(IntegrationMethod::DormandPrince853);
        }
        if let Some(bits) = self.options.min_step {
            options.integrator_options.min_step = f64::from_bits(bits);
        }
        match self.options.linear_solve {
            Some(ReleaseSolve::NalgebraLu) => options.linear_solve = TrustRegionSolve::NalgebraLu,
            Some(ReleaseSolve::OwnedGaussianFirstTie) => {
                options.linear_solve = TrustRegionSolve::OwnedGaussianFirstTie;
            }
            None => {}
        }
        options
    }
}

fn release_cases(json: &str) -> Vec<ReleaseCase> {
    serde_json::from_str::<ReleaseFixture>(json).unwrap().cases
}

fn assert_release_bits(report: &OrbitFitReport, expected: &ReleaseFit, label: &str) {
    let sat = gps(3);
    let solution = &report.fits[&sat];
    let OrbitFitCovariance::Estimated { matrix } = &solution.covariance else {
        panic!("{label}: expected estimated covariance");
    };
    assert_eq!(
        state_bits(solution.initial_state),
        expected.state,
        "{label}: release state"
    );
    assert_eq!(
        matrix.map(|row| row.map(f64::to_bits)),
        expected.covariance,
        "{label}: release covariance"
    );
    assert_eq!(
        solution.geometry_quality.rank, expected.rank,
        "{label}: release rank"
    );
    assert_eq!(
        solution.geometry_quality.gdop.to_bits(),
        expected.gdop,
        "{label}: release GDOP"
    );
    assert_eq!(
        solution.iterations, expected.iterations,
        "{label}: release iterations"
    );
    assert_eq!(
        [
            solution.seed_rms_3d_m,
            solution.fit_rms_3d_m,
            report.ledger.per_sat[&sat].rms_3d_m,
        ]
        .map(f64::to_bits),
        expected.rms,
        "{label}: release RMS"
    );
}

#[test]
fn trust_region_without_a_stated_method_integrates_with_dp853() {
    // The arcs of the v4.3.0 state fit of the same calls, which integrated with
    // Dormand-Prince 5(4). It is stated here; the arithmetic of the frame, the
    // covariance and the RTN axes is not that of v4.3.0, so the comparison is to
    // a bound.
    let cases = release_cases(include_str!(
        "fixtures/orbit_determination/orbit_state_fit_trust_region_430.json"
    ));
    let sat = gps(3);
    for case in cases {
        let samples = case.samples(sat);
        let seed = case.seed();
        let fit = |options: &OrbitFitOptions| match seed {
            Some(seed) => {
                fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, sat, seed, options)
            }
            None => fit_precise_ephemeris_sample_orbit(&samples, sat, options),
        };
        let label = &case.label;
        let mut options = OrbitFitOptions::default();
        options.force_model = ForceModelKind::TwoBody { mu_km3_s2: case.mu };
        options.estimator = OrbitFitEstimator::NormalizedQr;
        assert!(fit(&options).is_err(), "{label}: normalized QR should fail");
        let run = |estimator, method| {
            let mut options = options.clone();
            options.estimator = estimator;
            options.integrator_options.method = method;
            fit(&options).unwrap_or_else(|error| panic!("{label}: {error}"))
        };
        let stated = run(
            OrbitFitEstimator::TrustRegion,
            Some(IntegrationMethod::DormandPrince853),
        );
        for estimator in [OrbitFitEstimator::Auto, OrbitFitEstimator::TrustRegion] {
            for method in [None, Some(IntegrationMethod::Automatic)] {
                assert_fit_bits(&run(estimator, method), &stated, label);
            }
        }
        let dp54 = run(
            OrbitFitEstimator::TrustRegion,
            Some(IntegrationMethod::DormandPrince54),
        );
        let expected = case.expected.state.map(f64::from_bits);
        // Measured: 4.7e-11 km and 1.6e-12 km/s with Dormand-Prince 5(4), where
        // the rounding of the changed arithmetic is left, and 3.6e-8 km and
        // 4.5e-11 km/s with 8(5,3), where the 5(4) integration error is added.
        for (what, report, position_km, velocity_km_s) in [
            ("DP853", &stated, 1e-7, 1e-10),
            ("DP54", &dp54, 1e-10, 1e-11),
        ] {
            let state = report.fits[&sat].initial_state;
            let position = state.position_array();
            let velocity = state.velocity_array();
            let distance = |state: [f64; 3], offset: usize| {
                let square = |i: usize| {
                    let d = state[i] - expected[i + offset];
                    d * d
                };
                (0..3).map(square).sum::<f64>().sqrt()
            };
            let dr = distance(position, 1);
            let dv = distance(velocity, 4);
            assert!(
                dr < position_km && dv < velocity_km_s,
                "{label} {what}: {dr:e} km, {dv:e} km/s"
            );
        }
    }
}

#[test]
fn state_fit_rejects_non_finite_adaptive_settings() {
    let sat = gps(3);
    let samples = circular_samples::<4>(sat, 300);
    let mut options = OrbitFitOptions::default();
    options.force_model = ForceModelKind::two_body();
    let mut bad_step = options.integrator_options;
    bad_step.initial_step = f64::NAN;
    let mut bad_tolerance = options.integrator_options;
    bad_tolerance.rel_tol = f64::NAN;
    for estimator in [OrbitFitEstimator::Auto, OrbitFitEstimator::NormalizedQr] {
        options.estimator = estimator;
        for (field, integrator_options) in [("initial_step", bad_step), ("rel_tol", bad_tolerance)]
        {
            options.integrator_options = integrator_options;
            assert!(
                matches!(
                    fit_precise_ephemeris_sample_orbit(&samples, sat, &options),
                    Err(OrbitFitError::Propagation {
                        satellite,
                        source: PropagationError::InvalidInput(reason),
                    }) if satellite == sat && reason.starts_with(field)
                ),
                "{estimator:?} must reject non-finite {field}"
            );
        }
    }
}

#[test]
fn state_fit_refuses_integrator_fields_that_the_method_does_not_read() {
    let sat = gps(3);
    let samples = circular_samples::<4>(sat, 300);
    let default = IntegratorOptions::default();
    for estimator in [
        OrbitFitEstimator::Auto,
        OrbitFitEstimator::NormalizedQr,
        OrbitFitEstimator::TrustRegion,
    ] {
        for (kind, method, field, integrator_options) in [
            (
                IntegratorKind::Dp54,
                "Dormand-Prince 8(5,3) runs",
                "rel_tol",
                default.with_rel_tol(1.0e-9),
            ),
            (
                IntegratorKind::Dp54,
                "Dormand-Prince 8(5,3) runs",
                "initial_step",
                default.with_initial_step(10.0),
            ),
            (
                IntegratorKind::Rk4,
                "Runge-Kutta 4 runs",
                "max_step",
                default.with_max_step(300.0),
            ),
        ] {
            let mut options = OrbitFitOptions::default();
            options.force_model = ForceModelKind::two_body();
            options.estimator = estimator;
            options.integrator = kind;
            options.integrator_options = integrator_options;
            let result = fit_precise_ephemeris_sample_orbit(&samples, sat, &options);
            assert!(
                matches!(
                    &result,
                    Err(OrbitFitError::Propagation {
                        source: PropagationError::InvalidInput(reason),
                        ..
                    }) if reason.starts_with(&format!("{field}: {method}"))
                ),
                "{estimator:?} {field}: {result:?}"
            );
        }
    }
}

fn sample_bits(samples: &[PreciseEphemerisSample]) -> Vec<(Instant, [u64; 3])> {
    samples
        .iter()
        .map(|sample| (sample.epoch, sample.position_ecef_m.map(f64::to_bits)))
        .collect()
}

#[test]
fn trust_region_accepts_zero_dp853_min_step() {
    // Dormand-Prince 8(5,3) accepts a zero minimum step. No external
    // reference exists for the trust-region fit, so the expected bits are
    // from the v4.4.0 state fit of the same call.
    let cases = release_cases(include_str!(
        "fixtures/orbit_determination/orbit_state_fit_trust_region_440.json"
    ));
    let sat = gps(3);
    let zero_velocity_seed = CartesianState::new(
        tdb_seconds_at(TimeScale::Gpst, 646_315_200),
        [7078.0, 0.0, 0.0],
        [0.0; 3],
    );
    for case in cases {
        let label = &case.label;
        let samples = case.samples(sat);
        let seed = case.seed();
        let mut options = case.options();
        assert_eq!(options.integrator_options.min_step.to_bits(), 0, "{label}");
        assert_eq!(
            options.integrator_options.method,
            Some(IntegrationMethod::DormandPrince853),
            "{label}"
        );
        let fit = |options: &OrbitFitOptions| match seed {
            Some(seed) => {
                fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, sat, seed, options)
            }
            None => fit_precise_ephemeris_sample_orbit(&samples, sat, options),
        };
        let mut estimators = vec![OrbitFitEstimator::TrustRegion];
        if let Some(seed) = seed {
            assert_eq!(state_bits(seed), state_bits(zero_velocity_seed), "{label}");
            assert_eq!(
                sample_bits(&samples),
                sample_bits(&circular_samples::<3>(sat, 30)),
                "{label}"
            );
            // Normalized QR refuses the zero-velocity seed, so Auto recovers
            // with trust region.
            options.estimator = OrbitFitEstimator::NormalizedQr;
            assert!(
                matches!(
                    fit(&options),
                    Err(OrbitFitError::Propagation {
                        satellite,
                        source: PropagationError::InvalidInput(reason),
                    }) if satellite == sat
                        && reason == "Cartesian batch fit parameters or measurements"
                ),
                "{label}"
            );
            estimators.push(OrbitFitEstimator::Auto);
        } else {
            assert_eq!(
                sample_bits(&samples),
                sample_bits(&circular_samples::<4>(sat, 300)),
                "{label}"
            );
            // A non-default linear solve sends Auto straight to trust region.
            if options.linear_solve != OrbitFitOptions::default().linear_solve {
                estimators.push(OrbitFitEstimator::Auto);
            }
        }
        for estimator in estimators {
            options.estimator = estimator;
            let label = format!("{label}, {estimator:?}");
            let report = fit(&options).unwrap_or_else(|error| panic!("{label}: {error}"));
            let state = report.fits[&sat].initial_state;
            assert!(
                state
                    .position_array()
                    .into_iter()
                    .chain(state.velocity_array())
                    .all(f64::is_finite),
                "{label}"
            );
            assert_release_bits(&report, &case.expected, &label);
        }
    }
}

#[test]
fn auto_honors_trust_region_solver_settings() {
    let sat = gps(3);
    let samples = circular_samples::<4>(sat, 300);
    let fit = |options: &OrbitFitOptions| {
        fit_precise_ephemeris_sample_orbit(&samples, sat, options).unwrap()
    };
    let mut options = OrbitFitOptions::default();
    options.force_model = ForceModelKind::two_body();
    let default = fit(&options);

    options.linear_solve = TrustRegionSolve::NalgebraLu;
    let mut legacy = OrbitFitOptions::trust_region(TrustRegionSolve::NalgebraLu);
    legacy.force_model = options.force_model;
    assert_fit_bits(&fit(&options), &fit(&legacy), "NalgebraLu");

    options.linear_solve = TrustRegionSolve::OwnedGaussianFirstTie;
    legacy.linear_solve = options.linear_solve;
    let tight = fit(&legacy);
    options.solver_options.gtol = 1.0e9;
    legacy.solver_options.gtol = options.solver_options.gtol;
    let loose = fit(&options);
    assert_fit_bits(&loose, &fit(&legacy), "changed gtol");
    assert_ne!(
        state_bits(loose.fits[&sat].initial_state),
        state_bits(tight.fits[&sat].initial_state)
    );
    assert_ne!(
        state_bits(loose.fits[&sat].initial_state),
        state_bits(default.fits[&sat].initial_state)
    );
}
fn low_orbit(start: i64, step: i64) -> (CartesianState, Vec<PreciseEphemerisSample>) {
    let initial = CartesianState::new(
        tdb_seconds_at(TimeScale::Utc, start),
        [7078.0, 0.0, 0.0],
        [0.0, 7.5, 0.0],
    );
    let samples = generated_samples(
        gps(3),
        TimeScale::Utc,
        initial,
        &TwoBodyGravity::default(),
        &[start, start + step, start + 2 * step],
        OrbitFitOptions::default().integrator_options,
    );
    (initial, samples)
}
fn drag_options() -> OrbitFitOptions {
    let mut options = OrbitFitOptions::default();
    options.estimator = OrbitFitEstimator::NormalizedQr;
    options.force_model = ForceModelKind::two_body();
    options.drag =
        Some(DragParameters::from_bc_factor_m2_kg(0.01, SpaceWeather::default(), 100.0).unwrap());
    options
}

fn check_drag_coverage(start: i64, weather: Option<SpaceWeatherSource>) {
    let (seed, samples) = low_orbit(start, 10);
    let mut options = drag_options();
    options.space_weather = weather;
    let fit = |options: &OrbitFitOptions| {
        fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, gps(3), seed, options)
            .unwrap()
    };
    let implicit = fit(&options);
    assert_eq!(options.propagation_context.ut1_departure(), None);
    options.propagation_context = PropagationContext::new()
        .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
    assert_eq!(implicit, fit(&options));
}

fn june_24_weather() -> SpaceWeatherSource {
    let csv = "DATE,BSRN,ND,KP1,KP2,KP3,KP4,KP5,KP6,KP7,KP8,KP_SUM,AP1,AP2,AP3,AP4,AP5,AP6,AP7,AP8,AP_AVG,CP,C9,ISN,F10.7_OBS,F10.7_ADJ,F10.7_DATA_TYPE,F10.7_OBS_CENTER81,F10.7_OBS_LAST81,F10.7_ADJ_CENTER81,F10.7_ADJ_LAST81\n\
2020-06-23,2549,1,10,10,10,10,10,10,10,10,80,4,4,4,4,4,4,4,4,4,0.1,0,0,70.0,70.0,OBS,70.0,70.0,70.0,70.0\n\
2020-06-24,2549,2,10,10,10,10,10,10,10,10,80,4,4,4,4,4,4,4,4,4,0.1,0,0,220.0,220.0,OBS,80.0,80.0,80.0,80.0\n";
    SpaceWeatherSource::Table(Arc::new(
        sidereon_core::astro::space_weather::parse_csv(csv)
            .unwrap()
            .value,
    ))
}

#[test]
fn drag_at_midnight_needs_only_in_arc_weather() {
    let midnight = j2000_seconds(2020, 6, 24, 0, 0, 0.0) as i64;
    check_drag_coverage(midnight, Some(june_24_weather()));
}

#[test]
fn drag_ending_before_midnight_uses_the_last_covered_weather_day() {
    let midnight = j2000_seconds(2020, 6, 25, 0, 0, 0.0) as i64;
    let (seed, mut samples) = low_orbit(midnight - 20, 10);
    samples[2].epoch =
        Instant::from_nanos(TimeScale::Utc, i128::from(midnight) * 1_000_000_000 - 1);
    let mut options = drag_options();
    options.space_weather = Some(june_24_weather());
    let fit =
        fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, gps(3), seed, &options)
            .unwrap();
    assert_eq!(fit.ledger.per_sat[&gps(3)].n, 3);
}

#[test]
fn drag_probe_preserves_strict_ut1_coverage() {
    let midnight = (i64::from(ut1_coverage().first_mjd) - 51_544) * 86_400 - 43_200;
    check_drag_coverage(midnight + 2, None);
    let (_, samples) = low_orbit(midnight + 2, 1);
    let options = drag_options();
    fit_precise_ephemeris_sample_orbit(&samples, gps(3), &options).unwrap();
    assert_eq!(options.propagation_context.ut1_departure(), None);
}

#[test]
fn dp853_state_seed_respects_strict_ut1() {
    let midnight = (i64::from(ut1_coverage().first_mjd) - 51_544) * 86_400 - 43_200;
    let (_, samples) = low_orbit(midnight + 2, 1);
    let mut options = drag_options();
    options.integrator_options.method = Some(IntegrationMethod::DormandPrince853);
    let fit = |options: &OrbitFitOptions| {
        fit_precise_ephemeris_sample_orbit(&samples, gps(3), options).unwrap()
    };
    let implicit = fit(&options);
    assert_eq!(options.propagation_context.ut1_departure(), None);
    options.propagation_context = PropagationContext::new()
        .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
    assert_eq!(implicit, fit(&options));
}

#[test]
fn parameter_seed_respects_strict_ut1() {
    use sidereon_core::orbit_determination::{
        fit_inertial_orbit_parameters, InertialPositionSample, OrbitParameterFitOptions,
    };
    let midnight = (i64::from(ut1_coverage().first_mjd) - 51_544) * 86_400 - 43_200;
    let samples = [0, 1, 2].map(|dt| InertialPositionSample {
        epoch: instant_at(TimeScale::Utc, midnight + 2 + dt),
        position_gcrf_m: [7_078_000.0, 7500.0 * dt as f64, 0.0],
    });
    let mut options = OrbitParameterFitOptions::default();
    options.force_model = ForceModelKind::two_body();
    options.drag = drag_options().drag;
    let fit = |options: &OrbitParameterFitOptions| {
        fit_inertial_orbit_parameters(&samples, gps(3), None, options).unwrap()
    };
    let implicit = fit(&options);
    assert_eq!(options.propagation_context.ut1_departure(), None);
    options.propagation_context = PropagationContext::new()
        .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
    assert_eq!(implicit, fit(&options));
}

fn pole_series(from: f64, to: f64) -> Arc<dyn EarthOrientationProvider> {
    let pole = |epoch| PolarMotionSample::from_arcseconds(epoch, 0.12, 0.31).unwrap();
    Arc::new(PolarMotionSeriesEarthOrientationProvider::new(vec![pole(from), pole(to)]).unwrap())
}

fn check_polar_coverage(epochs: [i64; 3], before: f64, after: f64) {
    let sat = gps(5);
    let first = tdb_seconds_at(TimeScale::Gpst, epochs[0]);
    let last = tdb_seconds_at(TimeScale::Gpst, epochs[2]);
    let seed = CartesianState::new(first, [15_934.0, 21_245.0, 1_200.0], [-2.235, 1.680, 3.170]);
    let mut options = OrbitFitOptions::default();
    options.estimator = OrbitFitEstimator::NormalizedQr;
    options.force_model = ForceModelKind::earth_phase_b(4, 4, None).unwrap();
    options.propagation_context = PropagationContext::new()
        .with_body_fixed_frame_provider(pole_series(first - 300.0, last + 300.0));
    let samples = generated_samples_with_context(sat, TimeScale::Gpst, seed, &epochs, &options);
    options.propagation_context = PropagationContext::new()
        .with_body_fixed_frame_provider(pole_series(first - before, last + after));
    let report =
        fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, sat, seed, &options)
            .unwrap();
    assert_eq!(report.ledger.per_sat[&sat].n, 3);
    assert!(report.fits[&sat].fit_rms_3d_m.is_finite());
}

#[test]
fn residual_probe_respects_polar_coverage() {
    let start = 646_315_200;
    check_polar_coverage([start, start + 120, start + 121], 300.0, 2.0);
}

#[test]
fn force_epochs_respect_exact_tdb_endpoints() {
    let end = 638_973_343;
    check_polar_coverage([end - 120, end - 60, end], 0.0, 0.0);
}

#[test]
fn parameter_fit_accepts_polar_coverage_to_the_last_sample() {
    use sidereon_core::astro::time::tdb_from_tt_j2000_seconds;
    use sidereon_core::orbit_determination::{
        fit_inertial_orbit_parameters, InertialPositionSample, OrbitParameterFitOptions,
    };
    let start = 646_315_200;
    let first = tdb_from_tt_j2000_seconds(start as f64);
    let last = tdb_from_tt_j2000_seconds((start + 121) as f64);
    let seed = CartesianState::new(first, [15_934.0, 21_245.0, 1_200.0], [-2.235, 1.680, 3.170]);
    let mut options = OrbitParameterFitOptions::default();
    options.force_model = ForceModelKind::earth_phase_b(4, 4, None).unwrap();
    let samples = [0, 120, 121].map(|dt| InertialPositionSample {
        epoch: instant_at(TimeScale::Tt, start + dt),
        position_gcrf_m: (seed.position_km + seed.velocity_km_s * dt as f64)
            .map(|x| x * 1000.0)
            .into(),
    });
    for (from, to) in [(first, last), (first - 300.0, last + 2.0)] {
        options.propagation_context =
            PropagationContext::new().with_body_fixed_frame_provider(pole_series(from, to));
        let fit = fit_inertial_orbit_parameters(&samples, gps(5), Some(seed), &options).unwrap();
        assert_eq!(fit.residuals.len(), 3);
    }
}

#[test]
fn inertial_parameter_forces_respect_gpst_coverage_endpoints() {
    use sidereon_core::orbit_determination::{
        fit_inertial_orbit_parameters, InertialPositionSample, OrbitParameterFitOptions,
    };
    let start = 638_973_223;
    let first = tdb_seconds_at(TimeScale::Gpst, start);
    let last = tdb_seconds_at(TimeScale::Gpst, start + 120);
    let seed = CartesianState::new(first, [15_934.0, 21_245.0, 1_200.0], [-2.235, 1.680, 3.170]);
    let mut options = OrbitParameterFitOptions::default();
    options.force_model = ForceModelKind::earth_phase_b(4, 4, None).unwrap();
    options.propagation_context =
        PropagationContext::new().with_body_fixed_frame_provider(pole_series(first, last));
    let samples = [0, 60, 120].map(|dt| InertialPositionSample {
        epoch: instant_at(TimeScale::Gpst, start + dt),
        position_gcrf_m: (seed.position_km + seed.velocity_km_s * dt as f64)
            .map(|x| x * 1000.0)
            .into(),
    });
    let fit = fit_inertial_orbit_parameters(&samples, gps(5), Some(seed), &options).unwrap();
    assert_eq!(fit.residuals.len(), 3);
}

#[test]
fn inertial_parameter_forces_respect_tdb_coverage_ending_at_zero() {
    check_inertial_tdb_coverage_endpoint(Instant::from_nanos(TimeScale::Tdb, 0), 0.0);
}

#[test]
fn inertial_parameter_forces_respect_tdb_coverage_ending_one_nanosecond_before_j2000() {
    check_inertial_tdb_coverage_endpoint(Instant::from_nanos(TimeScale::Tdb, -1), -1.0e-9);
}

#[test]
fn inertial_parameter_forces_respect_split_tdb_coverage_before_j2000() {
    let fraction = 0.5 - f64::EPSILON / 2.0;
    let endpoint = Instant::from_julian_date(
        TimeScale::Tdb,
        JulianDateSplit::new(2_451_544.5, fraction).unwrap(),
    );
    check_inertial_tdb_coverage_endpoint(endpoint, (fraction - 0.5) * 86_400.0);
}

fn check_inertial_tdb_coverage_endpoint(last_epoch: Instant, last_tdb: f64) {
    use sidereon_core::orbit_determination::{
        fit_inertial_orbit_parameters, InertialPositionSample, OrbitParameterFitOptions,
    };

    let seed = CartesianState::new(-60.0, [15_934.0, 21_245.0, 1_200.0], [-2.235, 1.680, 3.170]);
    let samples = [
        (Instant::from_nanos(TimeScale::Tdb, -60_000_000_000), -60.0),
        (Instant::from_nanos(TimeScale::Tdb, -30_000_000_000), -30.0),
        (last_epoch, last_tdb),
    ]
    .map(|(epoch, tdb)| InertialPositionSample {
        epoch,
        position_gcrf_m: (seed.position_km + seed.velocity_km_s * (tdb + 60.0))
            .map(|x| x * 1000.0)
            .into(),
    });
    let mut options = OrbitParameterFitOptions::default();
    options.force_model = ForceModelKind::earth_phase_b(4, 4, None).unwrap();
    options.propagation_context =
        PropagationContext::new().with_body_fixed_frame_provider(pole_series(-60.0, last_tdb));
    let fit = fit_inertial_orbit_parameters(&samples, gps(5), Some(seed), &options).unwrap();
    assert_eq!(fit.residuals.len(), 3);
}

#[test]
fn inertial_split_utc_uses_the_ordinary_second_before_a_leap() {
    use sidereon_core::orbit_determination::{
        fit_inertial_orbit_parameters, InertialPositionSample, OrbitParameterFitOptions,
    };

    let tdb = [29.5, 44.5, 59.5].map(|second| {
        let scales = TimeScales::from_utc(2016, 12, 31, 23, 59, second).unwrap();
        j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction)
    });
    let midnight = j2000_seconds(2017, 1, 1, 0, 0, 0.0) as i64;
    let (jd, _) = split_julian_date_from_j2000_seconds(midnight);
    let midnight_jd = jd + 0.5;
    let seed = CartesianState::new(
        tdb[0],
        [15_934.0, 21_245.0, 1_200.0],
        [-2.235, 1.680, 3.170],
    );
    let samples = std::array::from_fn::<_, 3, _>(|index| InertialPositionSample {
        // Carried to the day before: half a second below the midnight itself is
        // the label 23:59:60.5.
        epoch: Instant::from_normalized_julian_date(
            TimeScale::Utc,
            midnight_jd - 1.0,
            1.0 + (-30.5 + 15.0 * index as f64) / 86_400.0,
        )
        .unwrap(),
        position_gcrf_m: ((seed.position_km + seed.velocity_km_s * (15 * index) as f64) * 1000.0)
            .into(),
    });
    let mut options = OrbitParameterFitOptions::default();
    options.force_model = ForceModelKind::earth_phase_b(4, 4, None).unwrap();
    options.propagation_context =
        PropagationContext::new().with_body_fixed_frame_provider(pole_series(tdb[0], tdb[2]));
    let fit = fit_inertial_orbit_parameters(&samples, gps(5), Some(seed), &options).unwrap();
    assert_eq!(fit.residuals.len(), 3);
}
