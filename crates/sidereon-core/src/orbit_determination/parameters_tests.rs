//! Synthetic checks of the force-parameter fit: noise-free observations made
//! by propagating known parameters are fitted back from a displaced guess,
//! and invalid inputs return typed errors. Orekit references cover the
//! normalized QR estimator with both inertial and SP3 observations.

use super::*;
use crate::astro::constants::MU_EARTH;
use crate::astro::error::PropagationError;
use crate::astro::forces::{
    AccelerationPartials, CompositeForceModel, EmpiricalHarmonic, EmpiricalRtnAcceleration,
    RtnAxis, SolarRadiationPressure,
};
use crate::astro::math::vec3::norm3;
use crate::astro::propagator::ForceModelComponents;
use crate::astro::time::model::TimeScale;
use crate::GnssSystem;

/// 2026-05-13 00:00 TT, in seconds past J2000.
const EPOCH_TT: f64 = 831_902_400.0;
/// Observation spacing and count: 12 hours, one GPS revolution.
const STEP_S: i128 = 900;
const SAMPLES: i128 = 49;
const AREA_TO_MASS: f64 = 0.02;

fn satellite() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 7).expect("valid satellite")
}

fn tight_integrator() -> IntegratorOptions {
    IntegratorOptions {
        method: Some(IntegrationMethod::DormandPrince54),
        abs_tol: 1.0e-12,
        rel_tol: 1.0e-13,
        initial_step: 30.0,
        max_step: 120.0,
        ..IntegratorOptions::default()
    }
}

/// A GPS-like state: 26560 km, 55 degrees inclination, slightly eccentric.
fn truth_state() -> CartesianState {
    let radius = 26_560.0_f64;
    let speed = (MU_EARTH / radius).sqrt() * 1.003;
    let (sin_i, cos_i) = libm::sincos(55.0_f64.to_radians());
    CartesianState::new(
        EPOCH_TT,
        [radius * 0.6, radius * 0.8, 0.0],
        [
            -speed * 0.8 * cos_i + 0.01,
            speed * 0.6 * cos_i,
            speed * sin_i,
        ],
    )
}

fn truth_empirical() -> EmpiricalRtnAcceleration {
    EmpiricalRtnAcceleration::new()
        .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, 1.5e-12)
        .and_then(|model| {
            model.with_term(RtnAxis::AlongTrack, EmpiricalHarmonic::Constant, -2.0e-12)
        })
        .and_then(|model| model.with_term(RtnAxis::CrossTrack, EmpiricalHarmonic::Cosine, 3.0e-12))
        .and_then(|model| model.with_term(RtnAxis::CrossTrack, EmpiricalHarmonic::Sine, -1.0e-12))
        .expect("finite")
}

fn force_kind(cr: f64) -> ForceModelKind {
    ForceModelKind::composite(ForceModelComponents::earth_phase_a(Some(
        SolarRadiationPressure::new(cr, AREA_TO_MASS).expect("valid SRP"),
    )))
}

fn tt_instant(seconds_past_j2000: i128) -> Instant {
    Instant::from_nanos(TimeScale::Tt, seconds_past_j2000 * 1_000_000_000)
}

/// The epochs of `instants` as propagation epochs from the first, as the fit
/// forms them: each instant's TDB, and its TT less the first one's.
fn propagation_epochs(instants: &[Instant]) -> Vec<VariationalEpoch> {
    let seconds: Vec<(f64, f64)> = instants
        .iter()
        .map(|&instant| dynamical_seconds_from_instant(instant, satellite()).expect("epoch"))
        .collect();
    seconds
        .iter()
        .map(|&(tdb, tt)| VariationalEpoch {
            tdb_j2000_s: tdb,
            elapsed_tt_s: tt - seconds[0].1,
        })
        .collect()
}

/// Positions from the truth model at the observation epochs.
fn synthetic_samples(cr: f64, empirical: EmpiricalRtnAcceleration) -> Vec<InertialPositionSample> {
    let mut composite = CompositeForceModel::new();
    composite.add(
        StatePropagator {
            initial: truth_state(),
            force_model: force_kind(cr),
            integrator: IntegratorKind::Dp54,
            options: tight_integrator(),
            drag: None,
            space_weather: None,
        }
        .force_model_with_drag()
        .expect("force"),
    );
    composite.add(Box::new(empirical));
    let values: Vec<f64> = composite.parameters().iter().map(|p| p.value).collect();
    let instants: Vec<Instant> = (0..SAMPLES)
        .map(|index| tt_instant(EPOCH_TT as i128 + index * STEP_S))
        .collect();
    let epochs = propagation_epochs(&instants);
    let initial = CartesianState {
        epoch_tdb_seconds: epochs[0].tdb_j2000_s,
        ..truth_state()
    };
    let states = propagate_variational(
        initial,
        &epochs,
        &VariationalEquations {
            force: &composite,
            parameters: &values,
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &tight_integrator(),
        &PropagationContext::default(),
    )
    .expect("truth propagation");
    states
        .iter()
        .zip(instants)
        .map(|(state, epoch)| InertialPositionSample {
            epoch,
            position_gcrf_m: (state.state.position_km * M_PER_KM).into(),
        })
        .collect()
}

/// Base options selecting the 4.2.0 column-scaled DP54 estimator with tight
/// tolerances for synthetic unit tests of that estimator.
fn column_scaled_base() -> OrbitParameterFitOptions {
    OrbitParameterFitOptions {
        estimator: OrbitParameterEstimator::ColumnScaled,
        integrator: IntegratorKind::Dp54,
        integrator_options: tight_integrator(),
        max_iterations: 25,
        ..OrbitParameterFitOptions::default()
    }
}

/// Options estimating C_R and the four empirical terms of
/// [`truth_empirical`], all starting from the model values 1.0 and zero,
/// using the column-scaled DP54 estimator.
fn estimation_options() -> OrbitParameterFitOptions {
    let empirical = EmpiricalRtnAcceleration::with_zero_terms(&[
        (RtnAxis::Radial, EmpiricalHarmonic::Constant),
        (RtnAxis::AlongTrack, EmpiricalHarmonic::Constant),
        (RtnAxis::CrossTrack, EmpiricalHarmonic::Cosine),
        (RtnAxis::CrossTrack, EmpiricalHarmonic::Sine),
    ]);
    let estimated = [SolarRadiationPressure::CR_PARAMETER.to_string()]
        .into_iter()
        .chain(empirical.parameters().into_iter().map(|p| p.name))
        .collect();
    OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        additional_forces: vec![Arc::new(empirical)],
        estimated_parameters: estimated,
        convergence_threshold: 1.0e-6,
        ..column_scaled_base()
    }
}

/// The truth state at the first epoch, labelled with its TDB epoch.
fn seed_label(samples: &[InertialPositionSample]) -> f64 {
    dynamical_seconds_from_instant(samples[0].epoch, satellite())
        .expect("epoch")
        .0
}

fn displaced_seed(samples: &[InertialPositionSample]) -> CartesianState {
    let truth = truth_state();
    CartesianState {
        epoch_tdb_seconds: seed_label(samples),
        position_km: truth.position_km + Vector3::new(0.3, -0.2, 0.15),
        velocity_km_s: truth.velocity_km_s + Vector3::new(-2.0e-5, 1.0e-5, 3.0e-5),
    }
}

#[test]
fn recovers_the_state_cr_and_empirical_terms_from_noise_free_positions() {
    let samples = synthetic_samples(1.25, truth_empirical());
    let options = estimation_options();
    let fit = fit_inertial_orbit_parameters(
        &samples,
        satellite(),
        Some(displaced_seed(&samples)),
        &options,
    )
    .expect("fit");

    // The observations are the truth trajectory itself, so the only error is
    // the integration error of the two propagations (tolerance 2.7 um per
    // step); the residuals stay below 1e-5 m and the estimates match the
    // truth to the precision those residuals allow.
    assert!(fit.seed_rms_3d_m > 100.0, "seed rms {}", fit.seed_rms_3d_m);
    assert!(
        fit.residual_stats.rms_3d_m < 1.0e-5,
        "post-fit rms {}",
        fit.residual_stats.rms_3d_m
    );
    let truth = truth_state();
    assert!((fit.initial_state.position_km - truth.position_km).norm() < 1.0e-8);
    assert!((fit.initial_state.velocity_km_s - truth.velocity_km_s).norm() < 1.0e-11);
    assert_eq!(fit.initial_state.epoch_tdb_seconds, seed_label(&samples));
    let cr = fit
        .force_parameter(SolarRadiationPressure::CR_PARAMETER)
        .expect("C_R estimated");
    assert_eq!(cr.initial_value, 1.0);
    assert!((cr.value - 1.25).abs() < 1.0e-6, "C_R {}", cr.value);
    for (axis, harmonic, truth_value) in truth_empirical().terms() {
        let name = EmpiricalRtnAcceleration::parameter_name(axis, harmonic);
        let estimate = fit.force_parameter(name).expect("estimated").value;
        assert!(
            (estimate - truth_value).abs() < 1.0e-17,
            "{name}: {estimate} vs {truth_value}"
        );
    }
    assert_eq!(fit.parameter_names.len(), 11);
    assert_eq!(&fit.parameter_names[..6], &STATE_PARAMETER_NAMES);
    assert_eq!(fit.residuals.len(), samples.len());
    assert!(fit.iterations >= 2 && fit.iterations <= 10);
    assert!(fit.condition_number > 1.0 && fit.condition_number.is_finite());
    match &fit.covariance {
        OrbitParameterCovariance::Estimated {
            matrix,
            correlation,
            variance_factor,
            degrees_of_freedom,
        } => {
            assert_eq!(*degrees_of_freedom, 3 * samples.len() - 11);
            // Residuals of 1e-5 m at a 1 m a-priori sigma.
            assert!(*variance_factor < 1.0e-10);
            for index in 0..11 {
                assert!(matrix[(index, index)] > 0.0);
                assert_eq!(correlation[(index, index)], 1.0);
                for other in 0..11 {
                    assert!(correlation[(index, other)].abs() <= 1.0 + 1.0e-12);
                    assert_eq!(correlation[(index, other)], correlation[(other, index)]);
                }
            }
        }
        OrbitParameterCovariance::Unbounded => panic!("covariance expected"),
    }
}

/// The synthetic arc with a deterministic pattern of centimetre-level offsets
/// standing in for observation noise, so the variance factor is well above
/// rounding.
fn noisy_samples() -> Vec<InertialPositionSample> {
    let mut samples = synthetic_samples(1.25, truth_empirical());
    add_offsets(&mut samples);
    samples
}

/// Add the centimetre-level offsets of [`noisy_samples`].
fn add_offsets(samples: &mut [InertialPositionSample]) {
    for (index, sample) in samples.iter_mut().enumerate() {
        let phase = index as f64 * 2.399;
        sample.position_gcrf_m[0] += 0.03 * libm::sin(phase);
        sample.position_gcrf_m[1] += 0.02 * libm::cos(1.7 * phase);
        sample.position_gcrf_m[2] -= 0.025 * libm::sin(0.6 * phase + 1.0);
    }
}

#[test]
fn the_scaled_covariance_does_not_depend_on_the_a_priori_sigma() {
    let samples = noisy_samples();
    let seed = displaced_seed(&samples);
    // A step's length in formal standard deviations scales with 1 / sigma,
    // so the convergence threshold is scaled with sigma; both are above the
    // integration noise of the steps (about 1e-6 formal standard deviations
    // at 1 m).
    let unit_options = OrbitParameterFitOptions {
        convergence_threshold: 1.0e-5,
        ..estimation_options()
    };
    let unit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &unit_options)
        .expect("fit at 1 m");
    let scaled_options = OrbitParameterFitOptions {
        observation_sigma_m: 0.01,
        convergence_threshold: 1.0e-3,
        ..estimation_options()
    };
    let centimetre =
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &scaled_options)
            .expect("fit at 1 cm");
    let (
        OrbitParameterCovariance::Estimated {
            matrix: unit_matrix,
            variance_factor: unit_factor,
            ..
        },
        OrbitParameterCovariance::Estimated {
            matrix: centimetre_matrix,
            variance_factor: centimetre_factor,
            ..
        },
    ) = (&unit.covariance, &centimetre.covariance)
    else {
        panic!("covariances expected");
    };
    // The weights scale by 1e4 and the variance factor by the same. Each fit
    // stops within 1e-5 formal standard deviations (at 1 m) of the minimum,
    // which leaves its sum of squares above the minimum by at most 1e-10 of
    // the a-priori variance, 2e-9 of the 0.047 sum; the sums also carry the
    // integration error of the trajectory, which moves them by about 1e-8 of
    // themselves between nearby estimates. 1e-6 relative covers both.
    assert!(
        (centimetre_factor / unit_factor / 1.0e4 - 1.0).abs() < 1.0e-6,
        "{unit_factor:e} vs {centimetre_factor:e}"
    );
    for row in 0..11 {
        for column in 0..11 {
            let a = unit_matrix[(row, column)];
            let b = centimetre_matrix[(row, column)];
            let scale = (unit_matrix[(row, row)] * unit_matrix[(column, column)]).sqrt();
            // The scaled covariance is the variance factor times a cofactor
            // that changes only to second order with the estimate.
            assert!(
                (a - b).abs() <= 1.0e-6 * scale,
                "C[{row}][{column}] {a} vs {b}"
            );
        }
    }
    // The pattern is about 2.6 cm per axis: the variance factor at a 1 m
    // a-priori sigma is of order (0.026)^2.
    assert!(
        *unit_factor > 1.0e-4 && *unit_factor < 2.0e-3,
        "{unit_factor}"
    );
    assert!(unit.sigma("srp.cr").expect("sigma") > 0.0);
    assert!(
        unit.correlation("srp.cr", "x_km")
            .expect("correlation")
            .abs()
            < 1.0
    );
    assert_eq!(unit.sigma("no.such"), None);
}

#[test]
fn the_state_alone_is_estimated_when_no_parameter_is_selected() {
    let instants: Vec<Instant> = (0..SAMPLES)
        .map(|index| tt_instant(EPOCH_TT as i128 + index * STEP_S))
        .collect();
    let samples = propagated_samples(
        ForceModelKind::earth_phase_a(None),
        &PropagationContext::default(),
        &instants,
    );
    let options = OrbitParameterFitOptions::default();
    // No seed: Herrick-Gibbs on the first three positions.
    let fit = fit_inertial_orbit_parameters(&samples, satellite(), None, &options)
        .expect("state-only fit");
    assert!(fit.force_parameters.is_empty());
    assert_eq!(fit.parameter_names.len(), 6);
    assert!(fit.residual_stats.rms_3d_m < 1.0e-5);
    assert!((fit.initial_state.position_km - truth_state().position_km).norm() < 1.0e-8);
}

/// A model with one parameter that has no effect.
struct Inert;

impl ForceModel for Inert {
    fn acceleration(
        &self,
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(Vector3::zeros())
    }

    fn parameters(&self) -> Vec<ForceParameter> {
        vec![ForceParameter::new("test.inert", 0.0)]
    }

    fn acceleration_with_parameters(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(Vector3::zeros())
    }

    fn acceleration_partials(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        Ok(AccelerationPartials::zeros())
    }

    fn parameter_partials(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vec<Vector3<f64>>, PropagationError> {
        Ok(vec![Vector3::zeros()])
    }
}

/// A second solar radiation pressure scale, `k * a_srp(C_R = 1)` with
/// `k = 0` held, listed under the given name: its parameter partial is the
/// C_R partial exactly.
struct SrpCopy(SolarRadiationPressure, &'static str);

impl ForceModel for SrpCopy {
    fn acceleration(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        self.acceleration_with_parameters(&[0.0], state, ctx)
    }

    fn parameters(&self) -> Vec<ForceParameter> {
        vec![ForceParameter::new(self.1, 0.0)]
    }

    fn acceleration_with_parameters(
        &self,
        parameters: &[f64],
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(self.0.acceleration_with_parameters(&[1.0], state, ctx)? * parameters[0])
    }

    fn acceleration_partials(
        &self,
        parameters: &[f64],
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        let unit = self.0.acceleration_partials(&[1.0], state, ctx)?;
        Ok(AccelerationPartials {
            wrt_position: unit.wrt_position * parameters[0],
            wrt_velocity: unit.wrt_velocity * parameters[0],
        })
    }

    fn parameter_partials(
        &self,
        _parameters: &[f64],
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vec<Vector3<f64>>, PropagationError> {
        self.0.parameter_partials(&[1.0], state, ctx)
    }
}

fn state_cr_options() -> OrbitParameterFitOptions {
    OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: vec![SolarRadiationPressure::CR_PARAMETER.to_string()],
        ..column_scaled_base()
    }
}

#[test]
fn a_parameter_without_effect_is_unobservable() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let mut options = state_cr_options();
    options.additional_forces = vec![Arc::new(Inert)];
    options.estimated_parameters.push("test.inert".to_string());
    let error = fit_inertial_orbit_parameters(&samples, satellite(), None, &options)
        .expect_err("unobservable");
    assert!(
        matches!(&error, OrbitParameterFitError::UnobservableParameter { name, .. } if name == "test.inert"),
        "{error}"
    );
}

#[test]
fn collinear_parameters_make_the_normal_equations_singular() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let mut options = state_cr_options();
    options.additional_forces = vec![Arc::new(SrpCopy(
        SolarRadiationPressure::new(1.0, AREA_TO_MASS).expect("valid SRP"),
        "test.srp_copy",
    ))];
    options
        .estimated_parameters
        .push("test.srp_copy".to_string());
    let error =
        fit_inertial_orbit_parameters(&samples, satellite(), None, &options).expect_err("singular");
    match error {
        OrbitParameterFitError::SingularNormalEquations {
            condition_number,
            weakest,
            ..
        } => {
            assert!(condition_number > 1.0e25, "{condition_number:e}");
            // The weakest combination is C_R minus the copy, each 1/sqrt(2)
            // of the unit vector.
            let names: Vec<&str> = weakest.iter().map(|(name, _)| name.as_str()).collect();
            assert!(names.contains(&"srp.cr") && names.contains(&"test.srp_copy"));
            for (_, component) in &weakest[..2] {
                assert!((component.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1.0e-6);
            }
        }
        other => panic!("expected singular normal equations, got {other}"),
    }
}

#[test]
fn a_condition_number_above_the_limit_is_refused_and_reported() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let mut options = state_cr_options();
    options.max_condition_number = 1.5;
    let error = fit_inertial_orbit_parameters(&samples, satellite(), None, &options)
        .expect_err("ill-conditioned");
    match error {
        OrbitParameterFitError::IllConditionedNormalEquations {
            condition_number,
            limit,
            weakest,
            ..
        } => {
            assert_eq!(limit, 1.5);
            assert!(condition_number > 1.5 && condition_number.is_finite());
            assert!(!weakest.is_empty());
        }
        other => panic!("expected ill-conditioned normal equations, got {other}"),
    }
}

#[test]
fn too_few_iterations_is_non_convergence() {
    let samples = synthetic_samples(1.25, truth_empirical());
    let options = OrbitParameterFitOptions {
        max_iterations: 1,
        ..estimation_options()
    };
    let error = fit_inertial_orbit_parameters(
        &samples,
        satellite(),
        Some(displaced_seed(&samples)),
        &options,
    )
    .expect_err("one iteration is not enough from a displaced guess");
    match error {
        OrbitParameterFitError::DidNotConverge {
            iterations,
            last_step_sigmas,
            ..
        } => {
            assert_eq!(iterations, 1);
            assert!(last_step_sigmas > 1.0e-6);
        }
        other => panic!("expected non-convergence, got {other}"),
    }
}

#[test]
fn invalid_parameter_selections_are_refused() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let run = |estimated: Vec<&str>, additional: Vec<Arc<dyn ForceModel>>| {
        let options = OrbitParameterFitOptions {
            estimated_parameters: estimated.into_iter().map(str::to_string).collect(),
            additional_forces: additional,
            ..state_cr_options()
        };
        fit_inertial_orbit_parameters(&samples, satellite(), None, &options)
    };
    let refused = |result: Result<OrbitParameterFit, OrbitParameterFitError>, expected: &str| matches!(result, Err(OrbitParameterFitError::InvalidParameter { reason, .. }) if reason.contains(expected));
    assert!(refused(run(vec!["srp.nope"], vec![]), "not a parameter"));
    assert!(refused(
        run(vec!["srp.cr", "srp.cr"], vec![]),
        "more than once"
    ));
    let second_srp: Arc<dyn ForceModel> =
        Arc::new(SolarRadiationPressure::new(1.0, AREA_TO_MASS).expect("valid SRP"));
    assert!(refused(
        run(vec!["srp.cr"], vec![second_srp]),
        "more than one force model"
    ));
}

#[test]
fn invalid_options_and_inputs_are_typed_errors() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let invalid_option = |options: OrbitParameterFitOptions, field: &str| {
        matches!(
            fit_inertial_orbit_parameters(&samples, satellite(), None, &options),
            Err(OrbitParameterFitError::Fit(OrbitFitError::InvalidOption { field: f, .. })) if f == field
        )
    };
    let base = state_cr_options;
    assert!(invalid_option(
        OrbitParameterFitOptions {
            observation_sigma_m: 0.0,
            ..base()
        },
        "observation_sigma_m"
    ));
    assert!(invalid_option(
        OrbitParameterFitOptions {
            observation_sigma_m: f64::NAN,
            ..base()
        },
        "observation_sigma_m"
    ));
    assert!(invalid_option(
        OrbitParameterFitOptions {
            max_iterations: 0,
            ..base()
        },
        "max_iterations"
    ));
    assert!(invalid_option(
        OrbitParameterFitOptions {
            convergence_threshold: f64::INFINITY,
            ..base()
        },
        "convergence_threshold"
    ));
    assert!(invalid_option(
        OrbitParameterFitOptions {
            max_condition_number: 1.0,
            ..base()
        },
        "max_condition_number"
    ));
    assert!(invalid_option(
        OrbitParameterFitOptions {
            max_condition_number: f64::NAN,
            ..base()
        },
        "max_condition_number"
    ));
    assert!(invalid_option(
        OrbitParameterFitOptions {
            min_ledger_samples: 0,
            ..base()
        },
        "min_ledger_samples"
    ));

    let options = base();
    let mut seed = displaced_seed(&samples);
    seed.epoch_tdb_seconds += 1.0;
    assert!(matches!(
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options),
        Err(OrbitParameterFitError::Fit(
            OrbitFitError::InvalidEpoch { .. }
        ))
    ));
    let mut seed = displaced_seed(&samples);
    seed.velocity_km_s.y = f64::NAN;
    assert!(matches!(
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options),
        Err(OrbitParameterFitError::Fit(
            OrbitFitError::InvalidObservation { .. }
        ))
    ));
    assert!(matches!(
        fit_inertial_orbit_parameters(&samples[..1], satellite(), None, &options),
        Err(OrbitParameterFitError::Fit(OrbitFitError::TooFewSamples {
            got: 1,
            ..
        }))
    ));
    let mut repeated = samples.clone();
    repeated[3].epoch = repeated[2].epoch;
    assert!(matches!(
        fit_inertial_orbit_parameters(&repeated, satellite(), None, &options),
        Err(OrbitParameterFitError::Fit(
            OrbitFitError::NonMonotonicEpochs { .. }
        ))
    ));
    let mut non_finite = samples.clone();
    non_finite[5].position_gcrf_m[2] = f64::INFINITY;
    assert!(matches!(
        fit_inertial_orbit_parameters(&non_finite, satellite(), None, &options),
        Err(OrbitParameterFitError::Fit(
            OrbitFitError::InvalidObservation { .. }
        ))
    ));
    let starved = OrbitParameterFitOptions {
        integrator_options: IntegratorOptions {
            max_steps: 3,
            ..tight_integrator()
        },
        ..base()
    };
    assert!(matches!(
        fit_inertial_orbit_parameters(&samples, satellite(), None, &starved),
        Err(OrbitParameterFitError::Fit(OrbitFitError::Propagation {
            source: PropagationError::MaxStepsExceeded,
            ..
        }))
    ));
}

#[test]
fn unsorted_samples_are_ordered_by_epoch() {
    let instants: Vec<Instant> = (0..SAMPLES)
        .map(|index| tt_instant(EPOCH_TT as i128 + index * STEP_S))
        .collect();
    let samples = propagated_samples(
        ForceModelKind::earth_phase_a(None),
        &PropagationContext::default(),
        &instants,
    );
    let mut shuffled = samples.clone();
    shuffled.reverse();
    shuffled.swap(3, 17);
    let options = OrbitParameterFitOptions::default();
    let sorted = fit_inertial_orbit_parameters(&samples, satellite(), None, &options).expect("fit");
    let unsorted =
        fit_inertial_orbit_parameters(&shuffled, satellite(), None, &options).expect("fit");
    assert_eq!(sorted, unsorted);
}

/// The scaled covariance, its correlations and the variance factor of a fit.
fn estimated_covariance(fit: &OrbitParameterFit) -> (&DMatrix<f64>, &DMatrix<f64>, f64) {
    match &fit.covariance {
        OrbitParameterCovariance::Estimated {
            matrix,
            correlation,
            variance_factor,
            ..
        } => (matrix, correlation, *variance_factor),
        OrbitParameterCovariance::Unbounded => panic!("covariance expected"),
    }
}

/// The estimate in the order of [`OrbitParameterFit::parameter_names`].
fn estimate_vector(fit: &OrbitParameterFit) -> Vec<f64> {
    let state = fit.initial_state;
    state
        .position_km
        .iter()
        .chain(state.velocity_km_s.iter())
        .copied()
        .chain(fit.force_parameters.iter().map(|parameter| parameter.value))
        .collect()
}

/// Options estimating the state, C_R and the four terms of
/// [`truth_empirical`], with the force models holding the true values.
fn truth_options() -> OrbitParameterFitOptions {
    let empirical = truth_empirical();
    let estimated = [SolarRadiationPressure::CR_PARAMETER.to_string()]
        .into_iter()
        .chain(empirical.parameters().into_iter().map(|p| p.name))
        .collect();
    OrbitParameterFitOptions {
        force_model: force_kind(1.25),
        additional_forces: vec![Arc::new(empirical)],
        estimated_parameters: estimated,
        ..column_scaled_base()
    }
}

/// Assert that two fits of the same observations agree: estimates within
/// `sigmas` formal standard deviations of the first, covariances within
/// `relative` of their scale and correlations within `correlation_bound`.
fn assert_fits_agree(
    reference: &OrbitParameterFit,
    other: &OrbitParameterFit,
    sigmas: f64,
    relative: f64,
    correlation_bound: f64,
) {
    assert_eq!(reference.parameter_names, other.parameter_names);
    let (reference_matrix, reference_correlation, reference_factor) =
        estimated_covariance(reference);
    let (matrix, correlation, _) = estimated_covariance(other);
    let a = estimate_vector(reference);
    let b = estimate_vector(other);
    let n = a.len();
    for k in 0..n {
        let formal = (reference_matrix[(k, k)] / reference_factor).sqrt();
        assert!(
            (a[k] - b[k]).abs() <= sigmas * formal,
            "{}: {:e} vs {:e}, formal sigma {formal:e}",
            reference.parameter_names[k],
            a[k],
            b[k]
        );
    }
    for row in 0..n {
        for column in 0..n {
            let scale = (reference_matrix[(row, row)] * reference_matrix[(column, column)]).sqrt();
            assert!(
                (reference_matrix[(row, column)] - matrix[(row, column)]).abs() <= relative * scale,
                "C[{row}][{column}] {:e} vs {:e}",
                reference_matrix[(row, column)],
                matrix[(row, column)]
            );
            assert!(
                (reference_correlation[(row, column)] - correlation[(row, column)]).abs()
                    <= correlation_bound,
                "rho[{row}][{column}] {} vs {}",
                reference_correlation[(row, column)],
                correlation[(row, column)]
            );
        }
    }
}

#[test]
fn a_weighted_sum_of_squares_below_the_binary64_range_keeps_the_covariance() {
    // Noise-free positions fitted with the true force parameters leave the
    // integration error, under 1e-8 km, as residuals. At an a-priori sigma
    // of 1e160 m each weighted square is below 1e-330 and rounds to zero, so
    // the weighted sum and the variance factor are zero; the covariance is
    // the variance factor times a cofactor that grows with the sigma squared,
    // so it does not depend on the sigma, and the correlations depend on
    // neither.
    let samples = synthetic_samples(1.25, truth_empirical());
    let seed = displaced_seed(&samples);
    let at = |sigma_m: f64| OrbitParameterFitOptions {
        observation_sigma_m: sigma_m,
        // A step's length in formal standard deviations scales with
        // 1 / sigma: the same threshold in metres.
        convergence_threshold: 1.0e-5 / sigma_m,
        ..truth_options()
    };
    let unit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &at(1.0))
        .expect("fit at 1 m");
    let huge = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &at(1.0e160))
        .expect("fit at 1e160 m");
    let (_, _, unit_factor) = estimated_covariance(&unit);
    let (_, _, huge_factor) = estimated_covariance(&huge);
    assert!(
        unit_factor > 0.0 && unit_factor < 1.0e-10,
        "{unit_factor:e}"
    );
    assert_eq!(huge_factor, 0.0);
    // Both fits take the same steps: the step does not depend on the sigma.
    assert_fits_agree(&unit, &huge, 1.0e-6, 1.0e-9, 1.0e-12);
}

#[test]
fn an_extreme_a_priori_sigma_leaves_the_estimate_and_covariance_unchanged() {
    // At 1e-145 m the weighted design of an empirical acceleration reaches
    // 4e157, whose square overflows; at 1e170 m the weighted design of a
    // position is near 1e-167, whose square underflows. Neither makes a
    // parameter unobservable, and the estimate and the scaled covariance do
    // not depend on the sigma.
    let samples = noisy_samples();
    let seed = displaced_seed(&samples);
    let at = |sigma_m: f64| OrbitParameterFitOptions {
        observation_sigma_m: sigma_m,
        convergence_threshold: 1.0e-5 / sigma_m,
        ..estimation_options()
    };
    let unit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &at(1.0))
        .expect("fit at 1 m");
    let (_, _, unit_factor) = estimated_covariance(&unit);
    for sigma_m in [1.0e-145, 1.0e170] {
        let fit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &at(sigma_m))
            .unwrap_or_else(|error| panic!("fit at {sigma_m:e} m: {error}"));
        assert_fits_agree(&unit, &fit, 1.0e-6, 1.0e-9, 1.0e-12);
        let (_, _, factor) = estimated_covariance(&fit);
        if sigma_m < 1.0 {
            // The variance factor scales with 1 / sigma^2.
            assert!(
                (factor * sigma_m * sigma_m / unit_factor - 1.0).abs() < 1.0e-9,
                "{factor:e} vs {unit_factor:e}"
            );
        } else {
            // Its value, 7e-4 * 1e-340, is below the smallest subnormal.
            assert_eq!(factor, 0.0);
        }
    }
}

#[test]
fn epochs_outside_the_calendar_are_invalid_epochs() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let options = state_cr_options();
    // i64::MAX seconds, where the civil date's noon offset overflows, and
    // 2^32 Gregorian years past J2000, whose year wraps into 0..=9999 when
    // narrowed to 32 bits.
    for start in [
        i128::from(i64::MAX),
        i128::from(i64::MIN) + 86_400,
        135_537_140_211_712_000,
        -135_537_140_211_712_000,
    ] {
        let far: Vec<InertialPositionSample> = samples
            .iter()
            .enumerate()
            .map(|(index, sample)| InertialPositionSample {
                epoch: tt_instant(start + index as i128 * STEP_S),
                ..*sample
            })
            .collect();
        let result = fit_inertial_orbit_parameters(&far, satellite(), None, &options);
        assert!(
            matches!(
                result,
                Err(OrbitParameterFitError::Fit(
                    OrbitFitError::InvalidEpoch { .. }
                ))
            ),
            "{start}: {result:?}"
        );
    }
}

/// A force without effect that records the epoch of every evaluation.
#[derive(Default)]
struct EpochRecorder(std::sync::Mutex<Vec<f64>>);

impl ForceModel for EpochRecorder {
    fn acceleration(
        &self,
        state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        self.0
            .lock()
            .expect("recorder")
            .push(state.epoch_tdb_seconds);
        Ok(Vector3::zeros())
    }

    fn acceleration_partials(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        Ok(AccelerationPartials::zeros())
    }
}

fn tdb_labels(samples: &[InertialPositionSample]) -> Vec<f64> {
    samples
        .iter()
        .map(|sample| {
            dynamical_seconds_from_instant(sample.epoch, satellite())
                .expect("epoch")
                .0
        })
        .collect()
}

#[test]
fn the_force_models_receive_tdb_epochs() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let recorder = Arc::new(EpochRecorder::default());
    let options = OrbitParameterFitOptions {
        additional_forces: vec![Arc::clone(&recorder) as Arc<dyn ForceModel>],
        ..state_cr_options()
    };
    fit_inertial_orbit_parameters(&samples, satellite(), None, &options).expect("fit");
    let labels = tdb_labels(&samples);
    let recorded = recorder.0.lock().expect("recorder");
    // Every observation's own TDB epoch is evaluated, and nothing outside
    // the arc's TDB span.
    for label in &labels {
        assert!(recorded.contains(label), "{label} not evaluated");
    }
    let first = labels[0];
    let last = labels[labels.len() - 1];
    assert!(
        recorded
            .iter()
            .all(|&epoch| (first..=last).contains(&epoch)),
        "an evaluation outside [{first}, {last}]"
    );
}

/// 2020-04-01 00:00 TT, in seconds past J2000, when TDB runs 1.65 ms ahead
/// of TT.
const APRIL_2020_TT: i128 = 638_971_200;

/// Positions of the truth state propagated with `kind` under `ctx` to the
/// epochs of `instants`, the first of which is the truth state's epoch.
fn propagated_samples(
    kind: ForceModelKind,
    ctx: &PropagationContext,
    instants: &[Instant],
) -> Vec<InertialPositionSample> {
    let force = StatePropagator {
        initial: truth_state(),
        force_model: kind,
        integrator: IntegratorKind::Dp54,
        options: tight_integrator(),
        drag: None,
        space_weather: None,
    }
    .force_model_with_drag()
    .expect("force");
    let values: Vec<f64> = force.parameters().iter().map(|p| p.value).collect();
    let epochs = propagation_epochs(instants);
    let initial = CartesianState {
        epoch_tdb_seconds: epochs[0].tdb_j2000_s,
        ..truth_state()
    };
    let states = propagate_variational(
        initial,
        &epochs,
        &VariationalEquations {
            force: force.as_ref(),
            parameters: &values,
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &tight_integrator(),
        ctx,
    )
    .expect("truth propagation");
    states
        .iter()
        .zip(instants)
        .map(|(state, &epoch)| InertialPositionSample {
            epoch,
            position_gcrf_m: (state.state.position_km * M_PER_KM).into(),
        })
        .collect()
}

#[test]
fn a_polar_motion_series_spanning_exactly_the_arc_covers_the_fit() {
    use crate::astro::frames::orientation::{
        PolarMotionSample, PolarMotionSeriesEarthOrientationProvider,
    };
    let instants: Vec<Instant> = (0..9)
        .map(|index| tt_instant(APRIL_2020_TT + index * STEP_S))
        .collect();
    let labels: Vec<f64> = instants
        .iter()
        .map(|&instant| {
            dynamical_seconds_from_instant(instant, satellite())
                .expect("epoch")
                .0
        })
        .collect();
    let (first, last) = (labels[0], labels[8]);
    let pole = |epoch: f64| PolarMotionSample::from_arcseconds(epoch, 0.12, 0.31).expect("pole");
    let series = |from: f64, to: f64| -> Arc<dyn EarthOrientationProvider> {
        Arc::new(
            PolarMotionSeriesEarthOrientationProvider::new(vec![pole(from), pole(to)])
                .expect("series"),
        )
    };
    let kind = ForceModelKind::earth_phase_b(4, 4, None).expect("phase B");
    let wide = PropagationContext::new()
        .with_body_fixed_frame_provider(series(first - 86_400.0, last + 86_400.0));
    let samples = propagated_samples(kind, &wide, &instants);
    let options = OrbitParameterFitOptions {
        force_model: kind,
        propagation_context: PropagationContext::new()
            .with_body_fixed_frame_provider(series(first, last)),
        ..column_scaled_base()
    };
    let seed = CartesianState {
        epoch_tdb_seconds: first,
        ..truth_state()
    };
    let fit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options)
        .expect("the series covers every epoch the force models read");
    // Both propagations read the same constant pole.
    assert!(
        fit.residual_stats.rms_3d_m < 1.0e-5,
        "post-fit rms {}",
        fit.residual_stats.rms_3d_m
    );
}

/// The fit's force model with its estimated parameters in place.
fn estimated_force(
    fit: &OrbitParameterFit,
    options: &OrbitParameterFitOptions,
) -> (Box<dyn ForceModel>, Vec<f64>) {
    let force = build_force(options).expect("force");
    let listed = force.parameters();
    let mut values: Vec<f64> = listed.iter().map(|p| p.value).collect();
    for estimated in &fit.force_parameters {
        let index = listed
            .iter()
            .position(|p| p.name == estimated.name)
            .expect("listed");
        values[index] = estimated.value;
    }
    (force, values)
}

/// A post-fit residual recomputed from a propagated state.
fn rtn_residual_m(sample: &InertialPositionSample, state: &CartesianState) -> [f64; 3] {
    let rotation =
        rtn_to_eci_rotation(state.position_array(), state.velocity_array()).expect("RTN frame");
    let difference_m =
        (Vector3::from(sample.position_gcrf_m) / M_PER_KM - state.position_km) * M_PER_KM;
    let project = |axis: usize| {
        (0..3)
            .map(|component| difference_m[component] * rotation[component][axis])
            .sum::<f64>()
    };
    [project(0), project(1), project(2)]
}

#[test]
fn propagating_the_estimate_reproduces_the_fitted_residuals() {
    let samples = noisy_samples();
    let options = estimation_options();
    let fit = fit_inertial_orbit_parameters(
        &samples,
        satellite(),
        Some(displaced_seed(&samples)),
        &options,
    )
    .expect("fit");
    let (force, values) = estimated_force(&fit, &options);
    let propagate = |epochs: &[VariationalEpoch]| {
        propagate_variational(
            fit.initial_state,
            epochs,
            &VariationalEquations {
                force: force.as_ref(),
                parameters: &values,
                sensitivity_parameters: &[],
            },
            options.integrator,
            &options.integrator_options,
            &options.propagation_context,
        )
        .expect("propagation")
    };
    // The fit's own epochs reproduce its trajectory exactly.
    let epochs: Vec<VariationalEpoch> = fit
        .residuals
        .iter()
        .map(OrbitRtnResidual::variational_epoch)
        .collect();
    for ((state, residual), sample) in propagate(&epochs).iter().zip(&fit.residuals).zip(&samples) {
        let recomputed = rtn_residual_m(sample, &state.state);
        let reported = [residual.radial_m, residual.along_m, residual.cross_m];
        assert_eq!(recomputed, reported, "at {}", residual.epoch_tdb_j2000_s);
    }
    // Epochs formed from TDB seconds alone still carry the TDB rounding of the
    // input timestamps themselves, well below 1 mm at GNSS speed.
    let from_tdb: Vec<VariationalEpoch> = fit
        .residuals
        .iter()
        .map(|residual| {
            VariationalEpoch::from_tdb_seconds(
                fit.initial_state.epoch_tdb_seconds,
                residual.epoch_tdb_j2000_s,
            )
        })
        .collect();
    for ((state, residual), sample) in propagate(&from_tdb)
        .iter()
        .zip(&fit.residuals)
        .zip(&samples)
    {
        let recomputed = rtn_residual_m(sample, &state.state);
        let reported = [residual.radial_m, residual.along_m, residual.cross_m];
        for axis in 0..3 {
            assert!(
                (recomputed[axis] - reported[axis]).abs() <= 1.0e-3,
                "residual at {}: {recomputed:?} vs {reported:?}",
                residual.epoch_tdb_j2000_s
            );
        }
    }
}

#[test]
fn epochs_equal_in_tt_are_not_strictly_increasing() {
    use crate::astro::time::civil::j2000_seconds_from_split;
    use crate::astro::time::scales::TimeScales;
    // Two epochs one unit in the last place apart in TDB seconds whose TT
    // seconds are equal: the fit integrates in TT.
    let scales = TimeScales::from_scale(TimeScale::Tt, 2020, 6, 25, 0, 0, 0.0).expect("TT");
    let tt = j2000_seconds_from_split(scales.jd_whole, scales.tt_fraction);
    let tdb = j2000_seconds_from_split(scales.jd_whole, scales.tdb_fraction);
    let observation = |epoch_tdb: f64, y_km: f64| super::super::OrbitObservation {
        label_j2000_s: epoch_tdb,
        epoch_tdb_j2000_s: epoch_tdb,
        epoch_tt_j2000_s: tt,
        time_scale: TimeScale::Tdb,
        orientation: None,
        trust_region_rotation: None,
        observed_itrs_km: [26_560.0, y_km, 0.0],
        si_observation: None,
        observed_gcrs_km: [26_560.0, y_km, 0.0],
        observed_gcrs_velocity_km_s: None,
    };
    let observations = vec![observation(tdb, 0.0), observation(tdb.next_up(), 1.0e-4)];
    let validated = super::super::validate_observations(satellite(), observations.clone());
    assert!(
        matches!(validated, Err(OrbitFitError::NonMonotonicEpochs { .. })),
        "{validated:?}"
    );
    // The seed refuses a zero time step rather than dividing by it.
    let arc: Vec<ArcObservation> = observations.iter().map(ArcObservation::from).collect();
    let options = column_scaled_base();
    let result = fit_arc(satellite(), &arc, None, &options);
    assert!(
        matches!(
            result,
            Err(OrbitParameterFitError::Fit(
                OrbitFitError::NonMonotonicEpochs { .. }
            ))
        ),
        "{result:?}"
    );
}

#[test]
fn inertial_observations_keep_inserted_utc_seconds() {
    use crate::bias::civil_datetime_instant;
    use crate::ppp_corrections::CivilDateTime;

    let samples = [
        (2016, 12, 31, 23, 59, 59.5),
        (2016, 12, 31, 23, 59, 60.5),
        (2017, 1, 1, 0, 0, 0.5),
    ]
    .map(
        |(year, month, day, hour, minute, second)| InertialPositionSample {
            epoch: civil_datetime_instant(
                CivilDateTime {
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                },
                TimeScale::Utc,
            )
            .unwrap(),
            position_gcrf_m: [26_560_000.0, 0.0, 0.0],
        },
    );
    for cartesian_si in [false, true] {
        let observations =
            collect_inertial_observations(&samples, satellite(), cartesian_si).unwrap();
        for pair in observations.windows(2) {
            assert_eq!(
                pair[1].propagation_epoch(&pair[0]).elapsed_tt_s.to_bits(),
                1.0_f64.to_bits()
            );
            assert!(pair[1].epoch_tdb_s > pair[0].epoch_tdb_s);
        }
    }
}

#[test]
fn precise_tt_keeps_the_1960_offset_during_an_insertion() {
    use crate::bias::civil_datetime_instant;
    use crate::ppp_corrections::CivilDateTime;

    let utc = civil_datetime_instant(
        CivilDateTime {
            year: 1960,
            month: 12,
            day: 31,
            hour: 23,
            minute: 59,
            second: 60.003,
        },
        TimeScale::Utc,
    )
    .unwrap();
    let tt = Offset::tt_from_instant(utc, f64::NAN).unwrap();
    let j2000 = crate::astro::time::civil::j2000_seconds(1961, 1, 1, 0, 0, 0.0);
    // ERFA 2.0.1 eraDat at 1960-12-31 23:59:59 UTC gives 1.417817985 s.
    let after_midnight = tt.minus(Offset::from_seconds(j2000).unwrap());
    assert_eq!(
        after_midnight.as_seconds().to_bits(),
        33.604_817_985_f64.to_bits()
    );
}

#[test]
fn precise_tt_has_the_1960_offset_on_both_sides_of_an_insertion() {
    let tt = [59.0, 60.003].map(|second| {
        let utc = crate::bias::civil_datetime_instant(
            crate::ppp_corrections::CivilDateTime {
                year: 1960,
                month: 12,
                day: 31,
                hour: 23,
                minute: 59,
                second,
            },
            TimeScale::Utc,
        )
        .unwrap();
        Offset::tt_from_instant(utc, f64::NAN).unwrap()
    });
    // Regression lock: both labels take eraDat's offset at :59, so the
    // interval is one second plus the binary64 label's part above :60.
    let elapsed = 1.0 + (60.003_f64 - 60.0);
    assert_eq!(tt[1].minus(tt[0]).as_seconds().to_bits(), elapsed.to_bits());
}

#[test]
fn a_force_parameter_named_like_a_state_component_is_refused() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    for name in STATE_PARAMETER_NAMES {
        let options = OrbitParameterFitOptions {
            additional_forces: vec![Arc::new(SrpCopy(
                SolarRadiationPressure::new(1.0, AREA_TO_MASS).expect("valid SRP"),
                name,
            ))],
            estimated_parameters: vec![name.to_string()],
            ..state_cr_options()
        };
        let result = fit_inertial_orbit_parameters(&samples, satellite(), None, &options);
        assert!(
            matches!(
                &result,
                Err(OrbitParameterFitError::InvalidParameter { name: refused, reason })
                    if refused == name && reason.contains("initial-state")
            ),
            "{name}: {result:?}"
        );
    }
}

#[test]
fn a_singular_value_that_is_not_a_number_is_refused() {
    assert_eq!(singular_value_extremes(&[1.0, 0.5]), Some((1, 0.5, 1.0)));
    for singular in [
        [1.0, f64::NAN, 0.5].as_slice(),
        &[f64::NAN, 1.0],
        &[1.0, f64::INFINITY],
        &[],
    ] {
        assert_eq!(singular_value_extremes(singular), None, "{singular:?}");
    }
}

/// A uniform acceleration `[k p, 0, 0]` km/s^2 with one parameter,
/// `test.uniform` = `p`, held at zero. Two models whose `k` differ by a power
/// of two give the same acceleration at values that differ by its inverse,
/// and their sensitivity columns differ by that power.
struct UniformAcceleration(f64);

impl ForceModel for UniformAcceleration {
    fn acceleration(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        self.acceleration_with_parameters(&[0.0], state, ctx)
    }

    fn parameters(&self) -> Vec<ForceParameter> {
        vec![ForceParameter::new("test.uniform", 0.0)]
    }

    fn acceleration_with_parameters(
        &self,
        parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(Vector3::new(self.0 * parameters[0], 0.0, 0.0))
    }

    fn acceleration_partials(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        Ok(AccelerationPartials::zeros())
    }

    fn parameter_partials(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vec<Vector3<f64>>, PropagationError> {
        Ok(vec![Vector3::new(self.0, 0.0, 0.0)])
    }
}

#[test]
fn a_sensitivity_column_whose_norm_exceeds_the_binary64_range_is_estimated() {
    // With k = 1.5e302 the x sensitivity grows as k t^2 / 2 to 1.1e308 at
    // 1200 s: every entry of the column is finite and its norm is not. The
    // same fit with k scaled by 2^-SHIFT has a column norm well inside the
    // range. Scaling the columns removes the factor, so both fits agree on
    // the state, its covariance and the correlations, and the parameter's
    // estimate and its rows of the covariance carry the factor. The
    // estimate, near -1.2e-312, is subnormal: its spacing, 5e-324, moves the
    // trajectory by under 1e-15 km.
    const SHIFT: i32 = 200;
    let k = 1.5e302;
    let instants: Vec<Instant> = [0, 1000, 1050, 1100, 1150, 1200]
        .iter()
        .map(|offset| tt_instant(EPOCH_TT as i128 + offset))
        .collect();
    let mut samples = propagated_samples(
        ForceModelKind::two_body(),
        &PropagationContext::default(),
        &instants,
    );
    add_offsets(&mut samples);
    let seed = CartesianState {
        epoch_tdb_seconds: seed_label(&samples),
        ..truth_state()
    };
    let options = |partial: f64| OrbitParameterFitOptions {
        force_model: ForceModelKind::two_body(),
        additional_forces: vec![Arc::new(UniformAcceleration(partial))],
        estimated_parameters: vec!["test.uniform".to_string()],
        max_condition_number: f64::INFINITY,
        ..column_scaled_base()
    };

    // The column at the seed: finite entries whose norm, computed directly
    // in binary64, is infinite.
    let force = build_force(&options(k)).expect("force");
    let listed = force.parameters();
    let values: Vec<f64> = listed.iter().map(|parameter| parameter.value).collect();
    let uniform = listed
        .iter()
        .position(|parameter| parameter.name == "test.uniform")
        .expect("listed");
    let states = propagate_variational(
        seed,
        &propagation_epochs(&instants),
        &VariationalEquations {
            force: force.as_ref(),
            parameters: &values,
            sensitivity_parameters: &[uniform],
        },
        IntegratorKind::Dp54,
        &tight_integrator(),
        &PropagationContext::default(),
    )
    .expect("variational propagation");
    let column: Vec<f64> = states
        .iter()
        .flat_map(|state| (0..3).map(move |axis| state.sensitivity[(axis, 0)]))
        .collect();
    let largest = column
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    assert!(largest.is_finite() && largest > 1.0e308, "{largest:e}");
    #[allow(clippy::disallowed_methods)] // literal exponent
    let direct = largest
        * column
            .iter()
            .map(|value| (value / largest).powi(2))
            .sum::<f64>()
            .sqrt();
    assert!(direct.is_infinite(), "{direct:e}");

    let overflowing = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options(k))
        .expect("fit with a column norm beyond the binary64 range");
    let reference = fit_inertial_orbit_parameters(
        &samples,
        satellite(),
        Some(seed),
        &options(libm::scalbn(k, -SHIFT)),
    )
    .expect("fit with the scaled partial");
    assert_eq!(overflowing.parameter_names, reference.parameter_names);
    assert!(
        (overflowing.condition_number / reference.condition_number - 1.0).abs() < 1.0e-9,
        "{:e} vs {:e}",
        overflowing.condition_number,
        reference.condition_number
    );

    let (matrix, correlation, factor) = estimated_covariance(&overflowing);
    let (reference_matrix, reference_correlation, reference_factor) =
        estimated_covariance(&reference);
    assert!(
        reference_factor > 0.0 && (factor / reference_factor - 1.0).abs() < 1.0e-9,
        "{factor:e} vs {reference_factor:e}"
    );
    // Values of the reference fit scaled to the overflowing one: 2^-SHIFT
    // per index of the parameter.
    let parameter = STATE_PARAMETER_COUNT;
    let scale = |value: f64, row: usize, column: usize| {
        let shift = SHIFT * (i32::from(row == parameter) + i32::from(column == parameter));
        libm::scalbn(value, -shift)
    };
    let spacing = f64::from_bits(1);
    let estimate = estimate_vector(&overflowing);
    let reference_estimate = estimate_vector(&reference);
    for index in 0..=parameter {
        let formal = scale(
            (reference_matrix[(index, index)] / reference_factor).sqrt(),
            index,
            parameter + 1,
        );
        let expected = scale(reference_estimate[index], index, parameter + 1);
        assert!(
            (estimate[index] - expected).abs() <= 1.0e-6 * formal + 2.0 * spacing,
            "{}: {:e} vs {expected:e}, formal sigma {formal:e}",
            overflowing.parameter_names[index],
            estimate[index]
        );
    }
    assert!(estimate[parameter] != 0.0 && !estimate[parameter].is_normal());
    for row in 0..=parameter {
        for column in 0..=parameter {
            let bound = scale(
                (reference_matrix[(row, row)] * reference_matrix[(column, column)]).sqrt(),
                row,
                column,
            );
            let expected = scale(reference_matrix[(row, column)], row, column);
            assert!(
                (matrix[(row, column)] - expected).abs() <= 1.0e-9 * bound + 2.0 * spacing,
                "C[{row}][{column}] {:e} vs {expected:e}",
                matrix[(row, column)]
            );
            assert!(
                (correlation[(row, column)] - reference_correlation[(row, column)]).abs()
                    <= 1.0e-12,
                "rho[{row}][{column}] {} vs {}",
                correlation[(row, column)],
                reference_correlation[(row, column)]
            );
        }
    }
}

#[test]
fn a_column_norm_outside_the_binary64_range_divides_its_entries() {
    // sqrt(2) * f64::MAX and sqrt(2) * 2^-1074 are not binary64 values; the
    // entries divided by them are 1 / sqrt(2).
    for entry in [f64::MAX, f64::from_bits(1)] {
        let norm = column_norm([entry, -entry].into_iter()).expect("finite entries");
        let unit = norm.divide(entry);
        assert!(
            (unit - std::f64::consts::FRAC_1_SQRT_2).abs() <= f64::EPSILON,
            "{entry:e}: {unit}"
        );
        assert_eq!(norm.divide(-entry), -unit);
    }
    assert_eq!(
        column_norm([0.0, -0.0].into_iter()).map(|norm| norm.fraction),
        Some(0.0)
    );
    assert_eq!(column_norm([1.0, f64::NAN].into_iter()), None);
    assert_eq!(column_norm([1.0, f64::INFINITY].into_iter()), None);
}

/// Observations at the positions propagated from `initial` with the force
/// model and integrator of `options`, in km and without rounding, so a fit
/// from `initial` has residuals of exactly zero.
fn exact_arc(
    options: &OrbitParameterFitOptions,
    initial: CartesianState,
    instants: &[Instant],
) -> Vec<ArcObservation> {
    let force = build_force(options).expect("force");
    let values: Vec<f64> = force.parameters().iter().map(|p| p.value).collect();
    let epochs = propagation_epochs(instants);
    let states = propagate_variational(
        CartesianState {
            epoch_tdb_seconds: epochs[0].tdb_j2000_s,
            ..initial
        },
        &epochs,
        &VariationalEquations {
            force: force.as_ref(),
            parameters: &values,
            sensitivity_parameters: &[],
        },
        options.integrator,
        &options.integrator_options,
        &options.propagation_context,
    )
    .expect("propagation");
    instants
        .iter()
        .zip(&states)
        .map(|(&instant, state)| {
            let (epoch_tdb_s, epoch_tt_s) =
                dynamical_seconds_from_instant(instant, satellite()).expect("epoch");
            ArcObservation {
                epoch_tdb_s,
                epoch_tt_s,
                position_km: state.state.position_km,
                velocity_km_s: None,
                si_observation: None,
            }
        })
        .collect()
}

#[test]
fn a_subnormal_a_priori_sigma_reports_the_zero_variance_factor_of_an_exact_fit() {
    // In km a sigma of 1e-322 m is zero. Fitted from the state they were
    // propagated from, the observations leave every residual exactly zero:
    // the variance factor and the covariance are zero, and the estimate and
    // the correlations are those at any other sigma.
    let sigma_m = 1.0e-322;
    assert_eq!(sigma_m / M_PER_KM, 0.0);
    let at = |sigma_m: f64| OrbitParameterFitOptions {
        force_model: ForceModelKind::two_body(),
        observation_sigma_m: sigma_m,
        ..column_scaled_base()
    };
    let instants: Vec<Instant> = (0..5)
        .map(|index| tt_instant(EPOCH_TT as i128 + index * STEP_S))
        .collect();
    let arc = exact_arc(&at(1.0), truth_state(), &instants);
    let seed = CartesianState {
        epoch_tdb_seconds: arc[0].epoch_tdb_s,
        ..truth_state()
    };
    let unit = fit_arc(satellite(), &arc, Some(seed), &at(1.0)).expect("fit at 1 m");
    let fit = fit_arc(satellite(), &arc, Some(seed), &at(sigma_m)).expect("fit at 1e-322 m");
    assert_eq!(fit.residual_stats.rms_3d_m, 0.0);
    let (matrix, correlation, factor) = estimated_covariance(&fit);
    assert_eq!(factor, 0.0);
    assert!(matrix.iter().all(|value| *value == 0.0), "{matrix}");
    let (_, unit_correlation, _) = estimated_covariance(&unit);
    assert_eq!(correlation, unit_correlation);
    assert_eq!(estimate_vector(&fit), estimate_vector(&unit));
}

#[test]
fn a_subnormal_a_priori_sigma_measures_the_step_in_formal_standard_deviations() {
    // A free particle a micrometre from the origin, observed twice, the
    // second x one 1e-21 km off its trajectory: six residual components for
    // six parameters, so the first step removes the offset. That step, under
    // 1e-18 m, is about 1e303 formal standard deviations of 2e-321 m, a
    // sigma that is zero in km.
    let sigma_m = 2.0e-321;
    assert_eq!(sigma_m / M_PER_KM, 0.0);
    let free = |sigma_m: f64, convergence_threshold: f64| OrbitParameterFitOptions {
        force_model: ForceModelKind::composite(ForceModelComponents::EMPTY),
        observation_sigma_m: sigma_m,
        convergence_threshold,
        max_iterations: 1,
        ..column_scaled_base()
    };
    let truth = CartesianState::new(0.0, [6.0e-10, 8.0e-10, 0.0], [-8.0e-13, 6.0e-13, 1.0e-13]);
    let instants = [
        tt_instant(EPOCH_TT as i128),
        tt_instant(EPOCH_TT as i128 + 60),
    ];
    let mut arc = exact_arc(&free(1.0, 1.0e-3), truth, &instants);
    arc[1].position_km.x += 1.0e-21;
    let seed = CartesianState {
        epoch_tdb_seconds: arc[0].epoch_tdb_s,
        ..truth
    };

    // Within a threshold of 1e308 the one step allowed converges.
    let fit = fit_arc(satellite(), &arc, Some(seed), &free(sigma_m, 1.0e308))
        .expect("converged in one step");
    assert_eq!(fit.iterations, 1);
    assert!(matches!(
        fit.covariance,
        OrbitParameterCovariance::Unbounded
    ));

    // The reported length is the length at 1 m divided by the sigma.
    let last_step = |sigma_m: f64, threshold: f64| match fit_arc(
        satellite(),
        &arc,
        Some(seed),
        &free(sigma_m, threshold),
    ) {
        Err(OrbitParameterFitError::DidNotConverge {
            last_step_sigmas, ..
        }) => last_step_sigmas,
        other => panic!("expected non-convergence at {sigma_m:e} m, got {other:?}"),
    };
    let at_unit = last_step(1.0, f64::MIN_POSITIVE);
    let at_sigma = last_step(sigma_m, 1.0e-3);
    assert!(at_unit > 0.0 && at_unit < 1.0e-18, "{at_unit:e}");
    assert!(
        (at_sigma * sigma_m / at_unit - 1.0).abs() < 4.0 * f64::EPSILON,
        "{at_sigma:e} vs {at_unit:e}"
    );
}

#[cfg(sidereon_repo_tests)]
use crate as core_api;
#[cfg(sidereon_repo_tests)]
#[path = "../../tests/orbit_parameter_fit_oracle_data/mod.rs"]
mod oracle;

#[cfg(sidereon_repo_tests)]
#[test]
fn analytic_gcrs_bodies_regression_lock_at_fit_epochs() {
    // Regression lock only: the fixture's GCRS vectors at the fit epochs come
    // from the generator's `SeriesBody`, a copy of the series rotated by
    // Orekit's MOD frame, not from a reference.
    // `sun_moon_eci_matches_rtklib_analytic_series_bit_for_bit` and
    // `propagation_and_fit_bodies_match_rtklib_series_bit_for_bit` pin the
    // series to RTKLIB, and `analytic_bodies_and_field_rates_match_mpmath`
    // checks the GCRS vectors and their time derivatives against 80-digit
    // mpmath.
    use crate::astro::bodies::sun_moon::{
        sun_moon_gcrs_at_tdb_seconds, sun_moon_gcrs_at_tt_seconds, sun_moon_gcrs_field,
    };
    use crate::astro::math::ad::Grad;
    use crate::astro::time::tdb_from_tt_j2000_seconds;
    use oracle::{bits, f, fixture, vector};

    let fixture = fixture();
    for body in fixture["bodies"].as_array().unwrap() {
        let tt_s = f(&body["tt_j2000_s"]);
        let epoch = tdb_from_tt_j2000_seconds(tt_s);
        let propagation = sun_moon_gcrs_at_tt_seconds(tt_s).unwrap();
        let tdb = sun_moon_gcrs_at_tdb_seconds(epoch).unwrap();
        let (field_sun, field_moon) = sun_moon_gcrs_field(Grad::<1>::constant(tt_s)).unwrap();
        let field_sun = [field_sun.x.value, field_sun.y.value, field_sun.z.value];
        let field_moon = [field_moon.x.value, field_moon.y.value, field_moon.z.value];
        for (label, sun, moon) in [
            ("propagation", propagation.sun, propagation.moon),
            ("tdb", tdb.sun, tdb.moon),
            ("field", field_sun, field_moon),
        ] {
            for (name, position) in [("sun_m", sun), ("moon_m", moon)] {
                for (actual, expected) in position.into_iter().zip(vector(&body[name])) {
                    bits(actual, expected, format_args!("{label} {name}"));
                }
            }
        }
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn analytic_bodies_and_field_rates_match_mpmath() {
    use crate::astro::bodies::sun_moon::{
        sun_moon_gcrs_at_tdb_seconds, sun_moon_gcrs_at_tt_seconds, sun_moon_gcrs_field,
    };
    use crate::astro::math::ad::Grad;
    use crate::astro::time::tdb_from_tt_j2000_seconds;
    use oracle::{f, vector};
    use serde_json::Value;

    let fixture: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/orbit_determination/sun_moon_series_mpmath.json"
    ))
    .unwrap();
    let diff_norm = |a: [f64; 3], b: [f64; 3]| norm3([a[0] - b[0], a[1] - b[1], a[2] - b[2]]);

    // `sun_moon_eci_matches_rtklib_analytic_series_bit_for_bit` pins the
    // mean-of-date series. The bounds here cover GCRS positions and rates.
    // Derived binary64 rounding bounds over 1990..2050 (|T| <= 0.5 Julian centuries):
    // - Sun mean anomaly is reduced modulo 1 rev from |99.997 * T| <= 50 rev,
    //   so 1 ULP of the revolution count is <= 2^-47 rev (~4.5e-14 rad), plus
    //   ~30 arithmetic/precession roundings (~1e-14): bound 1e-13 relative in
    //   position and rate.
    // - Moon mean longitude is reduced modulo 1 rev from |1336.855 * T| <= 670 rev,
    //   so 1 ULP of the revolution count is <= 2^-43 rev (~7.2e-13 rad), giving
    //   relative position/rate bound 5e-12.
    // - Entry points taking TDB seconds undergo a tt -> tdb -> tt round-trip of
    //   at most 2 ULP of |tt_s| (<= 5e-7 s at 2050), shifting position by at
    //   most ||v|| * 2 * ulp(|tt_s|).
    const SUN_FIELD_REL: f64 = 1.0e-13;
    const MOON_FIELD_REL: f64 = 5.0e-12;

    for sample in fixture["samples"].as_array().unwrap() {
        let tt_s = f(&sample["tt_j2000_s"]);
        let sun_ref = vector(&sample["sun_m"]);
        let sun_rate_ref = vector(&sample["sun_rate_m_s"]);
        let moon_ref = vector(&sample["moon_m"]);
        let moon_rate_ref = vector(&sample["moon_rate_m_s"]);

        let (sun_field, moon_field) = sun_moon_gcrs_field(Grad::<1>::variable(0, tt_s)).unwrap();
        let sun_val = [sun_field.x.value, sun_field.y.value, sun_field.z.value];
        let sun_rate = [
            sun_field.x.grad[0],
            sun_field.y.grad[0],
            sun_field.z.grad[0],
        ];
        let moon_val = [moon_field.x.value, moon_field.y.value, moon_field.z.value];
        let moon_rate = [
            moon_field.x.grad[0],
            moon_field.y.grad[0],
            moon_field.z.grad[0],
        ];

        let sun_pos_err = diff_norm(sun_val, sun_ref) / norm3(sun_ref);
        let sun_rate_err = diff_norm(sun_rate, sun_rate_ref) / norm3(sun_rate_ref);
        let moon_pos_err = diff_norm(moon_val, moon_ref) / norm3(moon_ref);
        let moon_rate_err = diff_norm(moon_rate, moon_rate_ref) / norm3(moon_rate_ref);

        assert!(
            sun_pos_err <= SUN_FIELD_REL,
            "tt={tt_s}: sun pos rel err {sun_pos_err:e} > {SUN_FIELD_REL:e}"
        );
        assert!(
            sun_rate_err <= SUN_FIELD_REL,
            "tt={tt_s}: sun rate rel err {sun_rate_err:e} > {SUN_FIELD_REL:e}"
        );
        assert!(
            moon_pos_err <= MOON_FIELD_REL,
            "tt={tt_s}: moon pos rel err {moon_pos_err:e} > {MOON_FIELD_REL:e}"
        );
        assert!(
            moon_rate_err <= MOON_FIELD_REL,
            "tt={tt_s}: moon rate rel err {moon_rate_err:e} > {MOON_FIELD_REL:e}"
        );

        let tdb_s = tdb_from_tt_j2000_seconds(tt_s);
        let dt_bound = 2.0 * (tt_s.abs().next_up() - tt_s.abs()).max(1.0e-12);
        let sun_tdb_bound = SUN_FIELD_REL * norm3(sun_ref) + norm3(sun_rate_ref) * dt_bound;
        let moon_tdb_bound = MOON_FIELD_REL * norm3(moon_ref) + norm3(moon_rate_ref) * dt_bound;
        for (label, pos) in [
            ("propagation", sun_moon_gcrs_at_tt_seconds(tt_s).unwrap()),
            ("tdb", sun_moon_gcrs_at_tdb_seconds(tdb_s).unwrap()),
        ] {
            let sun_err = diff_norm(pos.sun, sun_ref);
            let moon_err = diff_norm(pos.moon, moon_ref);
            assert!(
                sun_err <= sun_tdb_bound,
                "tt={tt_s} {label}: sun err {sun_err:e} m > {sun_tdb_bound:e} m"
            );
            assert!(
                moon_err <= moon_tdb_bound,
                "tt={tt_s} {label}: moon err {moon_err:e} m > {moon_tdb_bound:e} m"
            );
        }
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn normalized_fit_si_outputs_match_orekit() {
    use crate::astro::de::DeEphemeris;
    use oracle::{bits, f, fixture, g03, guess, inertial_samples, options_with_area, vector};
    use serde_json::Value;

    let fixture = fixture();
    let de: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/orbit_determination/orbit_parameter_fit_de440_orekit.json"
    ))
    .unwrap();
    let eclipse = &fixture["eclipse"];
    let shadow = &fixture["shadow_crossings"];
    let shadow_de440 = &fixture["shadow_crossings_de440"];
    let shadow_de440_high_srp = &fixture["shadow_crossings_de440_high_srp"];
    // The once-per-revolution empirical cases (`state_rtn_once_per_rev` and
    // `state_mixed_empirical`) use the generator's `ArgumentOfLatitudeHarmonic`
    // force model, so they verify Orekit's estimator rather than an Orekit
    // built-in harmonic model.
    let arcs = [
        (
            &fixture["observations"],
            &fixture["initial_guess"],
            None,
            fixture["cases"]
                .as_array()
                .unwrap()
                .iter()
                .chain([
                    &de,
                    &fixture["default_case"],
                    &fixture["default_case_de440"],
                ])
                .collect::<Vec<_>>(),
        ),
        (
            &eclipse["observations"],
            &eclipse["initial_guess"],
            eclipse.get("area_to_mass_m2_kg").map(f),
            vec![&eclipse["case"]],
        ),
        (
            &shadow["observations"],
            &shadow["initial_guess"],
            shadow.get("area_to_mass_m2_kg").map(f),
            vec![&shadow["case"]],
        ),
        (
            &shadow_de440["observations"],
            &shadow_de440["initial_guess"],
            shadow_de440.get("area_to_mass_m2_kg").map(f),
            vec![&shadow_de440["case"]],
        ),
        (
            &shadow_de440_high_srp["observations"],
            &shadow_de440_high_srp["initial_guess"],
            shadow_de440_high_srp.get("area_to_mass_m2_kg").map(f),
            vec![&shadow_de440_high_srp["case"]],
        ),
    ];
    for (reference, initial, area, cases) in arcs {
        let samples = inertial_samples(reference);
        let observations = collect_inertial_observations(&samples, g03(), true).unwrap();
        for case in cases {
            let label = case["name"].as_str().unwrap();
            let mut options = if label.starts_with("default_options") {
                OrbitParameterFitOptions::default()
            } else {
                options_with_area(&fixture, case, area)
            };
            if label.contains("_de440") {
                let ephemeris = DeEphemeris::from_bytes(include_bytes!(
                    "../../tests/fixtures/bodies/de440/lnxp1990.440"
                ))
                .unwrap();
                options.propagation_context =
                    PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
            }
            let is_penumbra = label.contains("penumbra") || label.contains("shadow");
            if is_penumbra {
                options.max_iterations = 80;
                if let OrbitParameterEstimator::NormalizedQr(ref mut qr) = options.estimator {
                    qr.max_evaluations = 120;
                }
            }
            let problem = ArcProblem::new(g03(), &observations, &options).unwrap();
            let seed = problem.seed(Some(guess(reference, initial))).unwrap();
            let OrbitParameterEstimator::NormalizedQr(configuration) = &options.estimator else {
                panic!("normalized estimator");
            };
            let mut optimum = None;
            let batch = problem
                .normalized_batch(&seed, configuration, |residuals, rms, _, _| {
                    optimum = Some((residuals.to_vec(), rms));
                })
                .unwrap();
            let order = &case["parameter_order"].as_array().unwrap()[6..];
            for (&index, name) in batch.solver_order.iter().zip(order) {
                assert_eq!(problem.names[6 + index], name.as_str().unwrap(), "{label}");
            }
            let fit = batch.fit;
            let (covariance, _) = fit.covariance.as_ref().expect("formal covariance");
            let (weighted_residuals, rms) = optimum.unwrap();
            assert_eq!(
                covariance.nrows(),
                case["parameter_order"].as_array().unwrap().len()
            );
            assert_eq!(weighted_residuals.len(), 3 * observations.len());
            let expected = vector(&case["initial_position_m"])
                .into_iter()
                .chain(vector(&case["initial_velocity_m_s"]))
                .chain(
                    case["parameter_order"].as_array().unwrap()[6..]
                        .iter()
                        .map(|name| f(&case["parameters"][name.as_str().unwrap()])),
                );
            if !is_penumbra {
                for (i, (actual, expected)) in fit
                    .initial_state
                    .into_iter()
                    .chain(fit.force_parameters)
                    .zip(expected)
                    .enumerate()
                {
                    bits(actual, expected, format_args!("{label} SI parameter {i}"));
                    bits(
                        covariance[(i, i)].to_f64().sqrt(),
                        f(&case["formal_sigmas"][i]),
                        format_args!("{label} SI formal sigma {i}"),
                    );
                    for j in 0..covariance.ncols() {
                        bits(
                            covariance[(i, j)].to_f64(),
                            f(&case["covariance_unscaled"][i][j]),
                            format_args!("{label} SI covariance {i} {j}"),
                        );
                    }
                }
                bits(rms, f(&case["rms_m"]), format_args!("{label} position RMS"));
                for (i, &residual) in weighted_residuals.iter().enumerate() {
                    bits(
                        residual,
                        f(&case["weighted_position_residuals"][i / 3][i % 3]),
                        format_args!("{label} weighted position residual {i}"),
                    );
                }
            } else {
                for (i, (actual, expected)) in fit
                    .initial_state
                    .into_iter()
                    .chain(fit.force_parameters)
                    .zip(expected)
                    .enumerate()
                {
                    let tol = if i < 6 { 1.0e-5 } else { 5.0e-4 };
                    assert!(
                        (actual - expected).abs() <= tol,
                        "{label} SI parameter {i}: {actual} vs {expected}"
                    );
                    let sigma = covariance[(i, i)].to_f64().sqrt();
                    let exp_sigma = f(&case["formal_sigmas"][i]);
                    assert!(
                        (sigma - exp_sigma).abs() <= 1.0e-3 * exp_sigma.abs().max(1.0),
                        "{label} SI formal sigma {i}: {sigma} vs {exp_sigma}"
                    );
                }
                let rms_bound = f(&case["rms_m"]).max(1.0e-5) * 1.5;
                assert!(
                    rms <= rms_bound,
                    "{label} position RMS {rms:e} > {rms_bound:e}"
                );
            }
        }
    }
}

#[cfg(sidereon_repo_tests)]
fn acceleration(
    model: &dyn ForceModel,
    state: &CartesianState,
    context: &PropagationContext,
    expected: &serde_json::Value,
    label: &str,
) {
    use oracle::{bits, f};

    let actual = model.acceleration(state, context).unwrap();
    for i in 0..3 {
        bits(actual[i], f(&expected[i]) / 1.0e3, label);
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn force_model_accelerations_at_the_guess_match_orekit() {
    use crate::astro::events::eclipse::EarthShadowModel;
    use crate::astro::forces::{
        Ecom2SolarRadiationPressure, SchwarzschildRelativity, ThirdBodyGravity, TwoBodyGravity,
        ZonalGravity,
    };
    use oracle::{f, fixture, guess, srp};

    let fixture = fixture();
    let expected = &fixture["accelerations_at_guess_m_s2"];
    let state = guess(&fixture["observations"], &fixture["initial_guess"]);
    let context = PropagationContext::new().with_cartesian_si();
    let cannonball = srp(&fixture["force_model"]);
    let ecom = Ecom2SolarRadiationPressure::new(
        2,
        1,
        vec![
            -1.0e-9, 3.0e-10, -4.0e-10, -1.0e-7, 2.0e-9, 1.0e-10, -5.0e-10, 2.0e-10, 5.0e-10,
        ],
    )
    .unwrap()
    .with_earth_shadow_model(EarthShadowModel::Spherical)
    .with_moon_eclipse(false);
    let models: [(&str, &dyn ForceModel); 7] = [
        ("central", &TwoBodyGravity::default()),
        ("zonal", &ZonalGravity::earth_j2_through_j6()),
        ("sun", &ThirdBodyGravity::sun()),
        ("moon", &ThirdBodyGravity::moon()),
        ("srp_unit_cr", &cannonball),
        ("relativity", &SchwarzschildRelativity::default()),
        ("ecom2_d4b1", &ecom),
    ];
    for (name, model) in models {
        acceleration(model, &state, &context, &expected[name], name);
    }
    // Once-per-revolution empirical terms are compared against the generator's
    // `ArgumentOfLatitudeHarmonic` implementation used to verify Orekit's estimator.
    for axis in RtnAxis::ALL {
        for harmonic in EmpiricalHarmonic::ALL {
            let name = EmpiricalRtnAcceleration::parameter_name(axis, harmonic);
            let model = EmpiricalRtnAcceleration::with_zero_terms(&[(axis, harmonic)])
                .with_term(axis, harmonic, 1.0e-9 / 1.0e3)
                .unwrap();
            acceleration(&model, &state, &context, &expected[name], name);
        }
    }
    let eclipse = &fixture["eclipse"];
    let ratio = f(&eclipse["lighting_at_guess"]);
    assert!(ratio > 0.0 && ratio < 1.0);
    let penumbra_actual = cannonball
        .acceleration(
            &guess(&eclipse["observations"], &eclipse["initial_guess"]),
            &context,
        )
        .unwrap();
    for i in 0..3 {
        let expected_i = f(&eclipse["srp_at_guess_m_s2"][i]) / 1.0e3;
        assert!(
            (penumbra_actual[i] - expected_i).abs() <= 1.0e-11 * expected_i.abs().max(1.0e-20),
            "penumbra[{i}]: {} vs {expected_i}",
            penumbra_actual[i]
        );
    }
}

#[test]
fn normalized_qr_singular_covariance_returns_unbounded_fit() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let subset = &samples[..8];
    let mut seed = truth_state();
    seed.epoch_tdb_seconds = dynamical_seconds_from_instant(subset[0].epoch, satellite())
        .unwrap()
        .0;
    let qr = NormalizedQrOptions {
        covariance_threshold: 1.0e30,
        ..NormalizedQrOptions::default()
    };
    let options = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: Vec::new(),
        estimator: OrbitParameterEstimator::NormalizedQr(qr),
        integrator_options: IntegratorOptions {
            method: Some(crate::astro::propagator::IntegrationMethod::DormandPrince853),
            min_step: 1.0e-3,
            max_step: 600.0,
            abs_tol: 1.0e-6,
            ..IntegratorOptions::default()
        },
        max_iterations: 20,
        convergence_threshold: 1.0e-3,
        ..OrbitParameterFitOptions::default()
    };
    let detailed = fit_inertial_orbit_parameters_with_formal_covariance(
        subset,
        satellite(),
        Some(seed),
        &options,
    )
    .expect("converged fit with singular formal covariance must not abort");
    assert_eq!(detailed.fit.covariance, OrbitParameterCovariance::Unbounded);
    assert!(detailed.formal_covariance.is_none());
    assert!(detailed.sigma("x_km").is_none());
    assert!(detailed.correlation("x_km", "y_km").is_none());
}

#[test]
fn zero_dof_fit_reports_formal_covariance_without_nan_variance_factor() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    // Two 3D observations give m = 6 components for n = 6 state parameters (dof = 0).
    let exact_pair = &samples[..2];
    let mut seed = truth_state();
    seed.epoch_tdb_seconds = dynamical_seconds_from_instant(exact_pair[0].epoch, satellite())
        .unwrap()
        .0;
    seed.position_km[0] += 1.0e-4;

    let svd_options = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: Vec::new(),
        max_iterations: 20,
        convergence_threshold: 1.0e-4,
        ..column_scaled_base()
    };
    let qr_options = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: Vec::new(),
        max_iterations: 20,
        convergence_threshold: 1.0e-4,
        ..OrbitParameterFitOptions::default()
    };

    for (label, options) in [("svd", svd_options), ("normalized_qr", qr_options)] {
        let detailed = fit_inertial_orbit_parameters_with_formal_covariance(
            exact_pair,
            satellite(),
            Some(seed),
            &options,
        )
        .unwrap_or_else(|err| panic!("{label}: {err}"));
        assert_eq!(
            detailed.fit.covariance,
            OrbitParameterCovariance::Unbounded,
            "{label}: OrbitParameterFit::covariance must not carry NaN variance factor"
        );
        let formal = detailed
            .formal_covariance
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: formal covariance must be defined for m == n"));
        assert_eq!(formal.degrees_of_freedom, 0, "{label}");
        assert_eq!(formal.variance_factor, None, "{label}");
        assert_eq!(formal.matrix.shape(), (6, 6), "{label}");
        assert_eq!(formal.correlation.shape(), (6, 6), "{label}");
        assert!(
            formal
                .matrix
                .iter()
                .chain(formal.correlation.iter())
                .all(|v| v.is_finite()),
            "{label}: formal covariance and correlation must be finite"
        );
        for name in STATE_PARAMETER_NAMES {
            let sigma = detailed.sigma(name).expect("formal sigma");
            assert!(sigma.is_finite() && sigma > 0.0, "{label} {name}");
            let diag_corr = detailed.correlation(name, name).expect("diag correlation");
            assert_eq!(diag_corr.to_bits(), 1.0_f64.to_bits(), "{label} {name}");
        }
    }
}

#[test]
fn normalized_qr_position_tolerance_accepts_direct_si_value_and_rejects_invalid() {
    let samples = synthetic_samples(1.0, EmpiricalRtnAcceleration::new());
    let subset = &samples[..6];
    let mut seed = truth_state();
    seed.epoch_tdb_seconds = dynamical_seconds_from_instant(subset[0].epoch, satellite())
        .unwrap()
        .0;
    // Choose a binary64 tolerance unreachable by `abs_tol * 1000.0`.
    let direct_tol = (0..10u64)
        .map(|k| f64::from_bits((1.0_f64 / 1024.0).to_bits() - 1 - k))
        .find(|&x| {
            let a = x / 1000.0;
            [a.next_down(), a, a.next_up()]
                .into_iter()
                .all(|v| v * 1000.0 != x)
        })
        .expect("binade below 2^-10 contains values unreachable by abs_tol * 1000.0");

    let qr = NormalizedQrOptions {
        position_tolerance_m: Some(direct_tol),
        ..NormalizedQrOptions::default()
    };
    let mut options = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: Vec::new(),
        estimator: OrbitParameterEstimator::NormalizedQr(qr),
        integrator_options: IntegratorOptions {
            method: Some(crate::astro::propagator::IntegrationMethod::DormandPrince853),
            min_step: 1.0e-3,
            max_step: 600.0,
            ..IntegratorOptions::default()
        },
        max_iterations: 20,
        convergence_threshold: 1.0e-3,
        ..OrbitParameterFitOptions::default()
    };
    let fit = fit_inertial_orbit_parameters(subset, satellite(), Some(seed), &options)
        .expect("direct SI position tolerance should succeed");
    assert!(fit.residual_stats.rms_3d_m < 1.0e-2);

    // The default of the fit options counts as not stated, like that of
    // `IntegratorOptions` above. Any other `abs_tol` would be dropped.
    options.integrator_options.abs_tol = OrbitParameterFitOptions::default()
        .integrator_options
        .abs_tol;
    let same = fit_inertial_orbit_parameters(subset, satellite(), Some(seed), &options)
        .expect("the default absolute tolerance is accepted");
    assert_eq!(same, fit);
    for stated in [1.0e-3, direct_tol / 1000.0, f64::NAN] {
        let mut both = options.clone();
        both.integrator_options.abs_tol = stated;
        let err = fit_inertial_orbit_parameters(subset, satellite(), Some(seed), &both)
            .expect_err("a stated abs_tol next to position_tolerance_m must fail");
        assert!(
            matches!(
                err,
                OrbitParameterFitError::Fit(OrbitFitError::InvalidOption {
                    field: "abs_tol",
                    ..
                })
            ),
            "expected InvalidOption for abs_tol {stated:?}, got {err:?}"
        );
    }
    // DP54 reads `abs_tol` and ignores the position tolerance.
    let mut dp54 = options.clone();
    dp54.integrator_options.method =
        Some(crate::astro::propagator::IntegrationMethod::DormandPrince54);
    dp54.integrator_options.abs_tol = 1.0e-10;
    fit_inertial_orbit_parameters(subset, satellite(), Some(seed), &dp54)
        .expect("DP54 reads the absolute tolerance");

    for bad in [0.0, -1.0e-3, f64::NAN, f64::INFINITY] {
        let bad_qr = NormalizedQrOptions {
            position_tolerance_m: Some(bad),
            ..NormalizedQrOptions::default()
        };
        options.estimator = OrbitParameterEstimator::NormalizedQr(bad_qr);
        let err = fit_inertial_orbit_parameters(subset, satellite(), Some(seed), &options)
            .expect_err("non-positive or non-finite position_tolerance_m must fail");
        assert!(
            matches!(
                err,
                OrbitParameterFitError::Fit(OrbitFitError::InvalidOption {
                    field: "estimator.position_tolerance_m",
                    ..
                })
            ),
            "expected InvalidOption for {bad:?}, got {err:?}"
        );
    }
}

#[test]
fn normalized_qr_covariance_scales_by_variance_factor_and_keeps_formal_unscaled() {
    let samples = noisy_samples();
    let seed = displaced_seed(&samples);
    let base = OrbitParameterFitOptions::default();
    let unit = fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        satellite(),
        Some(seed),
        &base,
    )
    .expect("default fit at 1 m");
    let centimetre_options = OrbitParameterFitOptions {
        observation_sigma_m: 0.01,
        ..OrbitParameterFitOptions::default()
    };
    let centimetre = fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        satellite(),
        Some(seed),
        &centimetre_options,
    )
    .expect("default fit at 1 cm");

    for detailed in [&unit, &centimetre] {
        let OrbitParameterCovariance::Estimated {
            matrix,
            correlation,
            variance_factor,
            degrees_of_freedom,
        } = &detailed.fit.covariance
        else {
            panic!("estimated covariance expected");
        };
        let formal = detailed
            .formal_covariance
            .as_ref()
            .expect("formal covariance expected");
        assert_eq!(*degrees_of_freedom, formal.degrees_of_freedom);
        assert_eq!(
            variance_factor.to_bits(),
            formal.variance_factor.expect("variance factor").to_bits()
        );
        let n = detailed.fit.parameter_names.len();
        for i in 0..n {
            let name = &detailed.fit.parameter_names[i];
            assert_eq!(
                detailed.fit.sigma(name).unwrap().to_bits(),
                (variance_factor * formal.matrix[(i, i)]).sqrt().to_bits()
            );
            assert_eq!(
                detailed.sigma(name).unwrap().to_bits(),
                formal.matrix[(i, i)].sqrt().to_bits()
            );
            for j in 0..n {
                assert_eq!(
                    matrix[(i, j)].to_bits(),
                    (variance_factor * formal.matrix[(i, j)]).to_bits()
                );
                assert_eq!(
                    correlation[(i, j)].to_bits(),
                    formal.correlation[(i, j)].to_bits()
                );
            }
        }
    }

    // Scaling sigma by 1e-2 scales variance_factor by 1e4 and formal covariance
    // by 1e-4, leaving the a-posteriori scaled covariance invariant.
    let (unit_mat, _, unit_vf) = estimated_covariance(&unit.fit);
    let (cm_mat, _, cm_vf) = estimated_covariance(&centimetre.fit);
    let unit_formal = unit.formal_covariance.as_ref().unwrap();
    let cm_formal = centimetre.formal_covariance.as_ref().unwrap();
    assert!(
        (cm_vf / unit_vf / 1.0e4 - 1.0).abs() < 1.0e-6,
        "unit_vf={unit_vf:e} cm_vf={cm_vf:e} rel={:e} iters=({}, {})",
        cm_vf / unit_vf / 1.0e4 - 1.0,
        unit.fit.iterations,
        centimetre.fit.iterations,
    );
    let n = unit.fit.parameter_names.len();
    for i in 0..n {
        for j in 0..n {
            let scale = (unit_mat[(i, i)] * unit_mat[(j, j)]).sqrt();
            assert!(
                (unit_mat[(i, j)] - cm_mat[(i, j)]).abs() <= 1.0e-6 * scale,
                "scaled[{i}][{j}]: {:e} vs {:e}",
                unit_mat[(i, j)],
                cm_mat[(i, j)]
            );
            let formal_scale = (unit_formal.matrix[(i, i)] * unit_formal.matrix[(j, j)]).sqrt();
            assert!(
                (unit_formal.matrix[(i, j)] - cm_formal.matrix[(i, j)] * 1.0e4).abs()
                    <= 1.0e-6 * formal_scale,
                "formal[{i}][{j}]: {:e} vs {:e}",
                unit_formal.matrix[(i, j)],
                cm_formal.matrix[(i, j)] * 1.0e4
            );
        }
    }
}

#[test]
fn effective_integration_method_follows_resolution_rule() {
    let qr = OrbitParameterEstimator::NormalizedQr(NormalizedQrOptions::default());
    let column_scaled = OrbitParameterEstimator::ColumnScaled;
    let cases = [
        (
            &qr,
            IntegratorKind::Dp54,
            None,
            IntegrationMethod::DormandPrince853,
        ),
        (
            &qr,
            IntegratorKind::Rk4,
            None,
            IntegrationMethod::RungeKutta4,
        ),
        (
            &qr,
            IntegratorKind::Dp54,
            Some(IntegrationMethod::DormandPrince54),
            IntegrationMethod::DormandPrince54,
        ),
        (
            &qr,
            IntegratorKind::Dp54,
            Some(IntegrationMethod::RungeKutta4),
            IntegrationMethod::RungeKutta4,
        ),
        (
            &qr,
            IntegratorKind::Rk4,
            Some(IntegrationMethod::DormandPrince54),
            IntegrationMethod::DormandPrince54,
        ),
        (
            &qr,
            IntegratorKind::Rk4,
            Some(IntegrationMethod::DormandPrince853),
            IntegrationMethod::DormandPrince853,
        ),
        (
            &column_scaled,
            IntegratorKind::Dp54,
            None,
            IntegrationMethod::DormandPrince54,
        ),
        (
            &column_scaled,
            IntegratorKind::Rk4,
            None,
            IntegrationMethod::RungeKutta4,
        ),
        (
            &column_scaled,
            IntegratorKind::Dp54,
            Some(IntegrationMethod::DormandPrince853),
            IntegrationMethod::DormandPrince853,
        ),
        (
            &column_scaled,
            IntegratorKind::Dp54,
            Some(IntegrationMethod::RungeKutta4),
            IntegrationMethod::RungeKutta4,
        ),
        (
            &column_scaled,
            IntegratorKind::Rk4,
            Some(IntegrationMethod::DormandPrince54),
            IntegrationMethod::DormandPrince54,
        ),
        (
            &column_scaled,
            IntegratorKind::Rk4,
            Some(IntegrationMethod::DormandPrince853),
            IntegrationMethod::DormandPrince853,
        ),
        (
            &qr,
            IntegratorKind::Dp54,
            Some(IntegrationMethod::Automatic),
            IntegrationMethod::DormandPrince853,
        ),
        (
            &qr,
            IntegratorKind::Rk4,
            Some(IntegrationMethod::Automatic),
            IntegrationMethod::RungeKutta4,
        ),
        (
            &column_scaled,
            IntegratorKind::Dp54,
            Some(IntegrationMethod::Automatic),
            IntegrationMethod::DormandPrince54,
        ),
        (
            &column_scaled,
            IntegratorKind::Rk4,
            Some(IntegrationMethod::Automatic),
            IntegrationMethod::RungeKutta4,
        ),
    ];
    for (estimator, integrator, method, expected) in cases {
        let options = OrbitParameterFitOptions {
            estimator: estimator.clone(),
            integrator,
            integrator_options: IntegratorOptions {
                method,
                ..IntegratorOptions::default()
            },
            ..OrbitParameterFitOptions::default()
        };
        assert_eq!(
            options.effective_integration_method(),
            expected,
            "estimator={estimator:?} integrator={integrator:?} method={method:?}"
        );
    }
}

#[test]
fn default_estimator_accepts_custom_integrator_options_with_method_none() {
    let samples = synthetic_samples(1.25, EmpiricalRtnAcceleration::new());
    let seed = displaced_seed(&samples);
    let custom_options = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: vec![SolarRadiationPressure::CR_PARAMETER.to_string()],
        integrator_options: IntegratorOptions {
            method: None,
            abs_tol: 1.0e-11,
            ..IntegratorOptions::default()
        },
        ..OrbitParameterFitOptions::default()
    };
    assert_eq!(custom_options.integrator_options.method, None);
    assert_eq!(
        custom_options.effective_integration_method(),
        IntegrationMethod::DormandPrince853
    );

    let fit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &custom_options)
        .expect("custom integrator options with method == None must fit");
    assert!(fit.iterations >= 2);
    assert!(
        fit.residual_stats.rms_3d_m < 1.0e-3,
        "post-fit rms {}",
        fit.residual_stats.rms_3d_m
    );
    let cr = fit
        .force_parameter(SolarRadiationPressure::CR_PARAMETER)
        .expect("C_R estimated");
    assert!((cr.value - 1.25).abs() < 1.0e-4, "C_R {}", cr.value);

    let explicit_dp853 = OrbitParameterFitOptions {
        integrator_options: IntegratorOptions {
            method: Some(IntegrationMethod::DormandPrince853),
            ..custom_options.integrator_options
        },
        ..custom_options
    };
    let explicit_fit =
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &explicit_dp853)
            .expect("explicit DP853 fit");
    assert_eq!(fit, explicit_fit);
}

#[test]
fn a_fit_refuses_fields_that_dp853_does_not_read() {
    let samples = noisy_samples();
    let seed = displaced_seed(&samples);
    let own = OrbitParameterFitOptions::default().integrator_options;
    for (name, integrator_options) in [
        ("rel_tol", own.with_rel_tol(1.0e-11)),
        ("rel_tol", own.with_rel_tol(f64::NAN)),
        ("initial_step", own.with_initial_step(30.0)),
    ] {
        let mut options = OrbitParameterFitOptions {
            integrator_options,
            ..OrbitParameterFitOptions::default()
        };
        assert!(
            matches!(
                fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options),
                Err(OrbitParameterFitError::Fit(OrbitFitError::InvalidOption {
                    field,
                    reason,
                })) if field == name && reason.starts_with("Dormand-Prince 8(5,3) runs")
            ),
            "{name}"
        );
        // Without a stated method, this estimator integrates with DP54, which
        // reads both.
        options.estimator = OrbitParameterEstimator::ColumnScaled;
        assert!(validate_options(&options).is_ok(), "{name}");
    }
}

#[test]
fn default_estimator_honours_explicit_rk4_integrator() {
    let samples = noisy_samples();
    let seed = displaced_seed(&samples);
    let dp853_options = OrbitParameterFitOptions::default();
    let rk4_options = OrbitParameterFitOptions {
        integrator: IntegratorKind::Rk4,
        ..OrbitParameterFitOptions::default()
    };
    assert_eq!(rk4_options.integrator_options.method, None);
    assert_eq!(
        rk4_options.effective_integration_method(),
        IntegrationMethod::RungeKutta4
    );

    let dp853_fit =
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &dp853_options)
            .expect("default DP853 fit");
    let rk4_fit = fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &rk4_options)
        .expect("default estimator with IntegratorKind::Rk4 must converge");

    assert!(rk4_fit.iterations >= 2);
    assert!(rk4_fit.residual_stats.rms_3d_m.is_finite());
    assert!(rk4_fit.residual_stats.rms_3d_m < rk4_fit.seed_rms_3d_m);
    assert!(matches!(
        rk4_fit.covariance,
        OrbitParameterCovariance::Estimated { .. }
    ));

    // Confirm RK4 actually ran rather than being silently overridden by DP853.
    let state_differs = rk4_fit
        .initial_state
        .position_array()
        .into_iter()
        .chain(rk4_fit.initial_state.velocity_array())
        .zip(
            dp853_fit
                .initial_state
                .position_array()
                .into_iter()
                .chain(dp853_fit.initial_state.velocity_array()),
        )
        .any(|(a, b)| a.to_bits() != b.to_bits());
    assert!(
        state_differs,
        "RK4 fit must differ from DP853 fit rather than silently running DP853"
    );

    // Explicit IntegrationMethod::RungeKutta4 produces the exact same fit.
    let explicit_rk4 = OrbitParameterFitOptions {
        integrator: IntegratorKind::Dp54,
        integrator_options: IntegratorOptions {
            method: Some(IntegrationMethod::RungeKutta4),
            ..rk4_options.integrator_options
        },
        ..rk4_options.clone()
    };
    let explicit_rk4_fit =
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &explicit_rk4)
            .expect("explicit IntegrationMethod::RungeKutta4 fit");
    assert_eq!(rk4_fit, explicit_rk4_fit);

    // RK4 refuses the fields it does not read, with both estimators. The
    // defaults of the fit and of `IntegratorOptions` pass.
    for estimator in [
        OrbitParameterEstimator::default(),
        OrbitParameterEstimator::ColumnScaled,
    ] {
        let fit = |integrator_options| {
            let options = OrbitParameterFitOptions {
                estimator: estimator.clone(),
                integrator_options,
                ..rk4_options.clone()
            };
            fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options)
        };
        let own = rk4_options.integrator_options;
        for (name, options) in [
            ("abs_tol", own.with_abs_tol(f64::NAN)),
            ("rel_tol", own.with_rel_tol(1.0e-9)),
            ("min_step", own.with_min_step(1.0)),
            ("max_step", own.with_max_step(30.0)),
        ] {
            assert!(
                matches!(
                    fit(options),
                    Err(OrbitParameterFitError::Fit(OrbitFitError::InvalidOption {
                        field,
                        reason,
                    })) if field == name && reason.starts_with("Runge-Kutta 4 runs")
                ),
                "{name}"
            );
        }
        let general = IntegratorOptions {
            initial_step: own.initial_step,
            ..IntegratorOptions::default()
        };
        assert_eq!(fit(general).unwrap(), fit(own).unwrap());
    }

    // RK4 also estimates force parameters via the SI variational equations.
    let srp_samples = synthetic_samples(1.25, EmpiricalRtnAcceleration::new());
    let srp_rk4 = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        estimated_parameters: vec![SolarRadiationPressure::CR_PARAMETER.to_string()],
        integrator: IntegratorKind::Rk4,
        integrator_options: IntegratorOptions {
            initial_step: 30.0,
            ..OrbitParameterFitOptions::default().integrator_options
        },
        ..OrbitParameterFitOptions::default()
    };
    let srp_rk4_fit = fit_inertial_orbit_parameters(
        &srp_samples,
        satellite(),
        Some(displaced_seed(&srp_samples)),
        &srp_rk4,
    )
    .expect("RK4 force-parameter fit must converge");
    assert!(srp_rk4_fit.residual_stats.rms_3d_m < 1.0e-3);
    let cr = srp_rk4_fit
        .force_parameter(SolarRadiationPressure::CR_PARAMETER)
        .expect("C_R estimated");
    assert!((cr.value - 1.25).abs() < 1.0e-4, "C_R {}", cr.value);
}

fn linear_rk4_fit(
    sigma_m: f64,
    configuration: NormalizedQrOptions,
) -> Result<FormalOrbitParameterFit, OrbitParameterFitError> {
    let samples = [0, 1, 2].map(|t| InertialPositionSample {
        epoch: tt_instant(t),
        position_gcrf_m: [7e6, 1000.0 * t as f64, 0.0],
    });
    let options = OrbitParameterFitOptions {
        estimator: OrbitParameterEstimator::NormalizedQr(configuration),
        integrator_options: IntegratorOptions {
            method: Some(IntegrationMethod::RungeKutta4),
            ..IntegratorOptions::default()
        },
        observation_sigma_m: sigma_m,
        force_model: ForceModelKind::composite(ForceModelComponents::EMPTY),
        ..OrbitParameterFitOptions::default()
    };
    let epoch = collect_inertial_observations(&samples, satellite(), true).unwrap()[0].epoch_tdb_s;
    let seed = CartesianState::new(epoch, [7000.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        satellite(),
        Some(seed),
        &options,
    )
}

#[test]
fn normalized_rk4_ignores_dp853_position_tolerance() {
    let options = NormalizedQrOptions::default();
    let reference = linear_rk4_fit(1.0, options.clone()).unwrap();
    let fit = linear_rk4_fit(
        1.0,
        NormalizedQrOptions {
            position_tolerance_m: Some(f64::NAN),
            ..options
        },
    )
    .unwrap();
    assert_eq!(fit, reference);
}

#[test]
fn normalized_qr_handles_a_full_rank_design_with_overflowing_column_squares() {
    let result = linear_rk4_fit(1e-160, NormalizedQrOptions::default()).unwrap();
    let state = result.fit.initial_state;
    assert_eq!(
        state.position_array().map(f64::to_bits),
        [7000.0, 0.0, 0.0].map(f64::to_bits)
    );
    assert_eq!(
        state.velocity_array().map(f64::to_bits),
        [0.0, 1.0, 0.0].map(f64::to_bits)
    );
    assert_eq!(
        result.fit.residual_stats.rms_3d_m.to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn normalized_qr_converts_covariance_with_overflowing_si_scales() {
    let result = linear_rk4_fit(
        1e155,
        NormalizedQrOptions {
            position_scale_m: 1e155,
            ..NormalizedQrOptions::default()
        },
    )
    .unwrap();
    let covariance = result.formal_covariance.unwrap();
    // Orekit 13.1.10's physical covariance overflows when squaring the
    // driver scale in metres. Hipparchus 4.0.3 gives the normalized
    // cofactor 0x3feaaaaaaaaaaaae for the weighted design at t = 0, 1, 2.
    // Squaring the scale with its exponent reduced by 512, multiplying by
    // the cofactor, dividing by 10^6 and restoring the exponent keeps the
    // kilometre covariance finite.
    assert_eq!(covariance.matrix[(0, 0)].to_bits(), 0x7f08_4dc1_e8ae_77a6);
}

#[test]
fn normalized_qr_counts_steps_and_evaluations_separately() {
    let fit = linear_rk4_fit(1.0, NormalizedQrOptions::default()).unwrap();
    assert_eq!(fit.fit.iterations, 1);
    assert_eq!(fit.evaluations, Some(2));
}

#[test]
fn dp853_fit_buffers_respect_de440_coverage() {
    use crate::astro::de::DeEphemeris;
    use crate::astro::forces::{ThirdBodyBodies, ThirdBodyGravity};

    let ephemeris = DeEphemeris::from_bytes(include_bytes!(
        "../../tests/fixtures/bodies/de440/lnxp1990.440"
    ))
    .unwrap();
    let [start, end] = ephemeris.coverage_tt();
    let nanos = |tt: Offset| {
        i128::from(tt.whole_seconds().unwrap()) * 1_000_000_000
            + i128::from(tt.subsecond_attoseconds() / 1_000_000_000)
    };
    let options = OrbitParameterFitOptions {
        // This solar GM bounds the 120 s displacement by 2e-21 m.
        // The resulting positions round to the straight-line observations.
        force_model: ForceModelKind::composite(
            ForceModelComponents::EMPTY.with_third_body(ThirdBodyGravity::new(
                ThirdBodyBodies::SUN,
                1e-12,
                0.0,
            )),
        ),
        propagation_context: PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris)),
        ..OrbitParameterFitOptions::default()
    };
    for first in [nanos(start) + 500_000_000, nanos(end) - 120_000_000_000] {
        let samples =
            [0, 60_000_000_000, 119_500_000_000_i128].map(|offset| InertialPositionSample {
                epoch: Instant::from_nanos(TimeScale::Tt, first + offset),
                position_gcrf_m: [7e6, 1024.0 * (offset as f64 * 1e-9), 1e6],
            });
        let epoch =
            collect_inertial_observations(&samples, satellite(), true).unwrap()[0].epoch_tdb_s;
        let seed = CartesianState::new(epoch, [7000.0, 0.0, 1000.0], [0.0, 1.024, 0.0]);
        let fit =
            fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options).unwrap();
        assert_eq!(
            fit.initial_state.position_array()[0].to_bits(),
            7000.0_f64.to_bits()
        );
        // Dense interpolation sums the stage terms for the linear coordinate.
        // Bound the resulting roundoff by the operations in two interpolants.
        let roundoff_m = 128.0 * f64::EPSILON * samples[2].position_gcrf_m[1];
        assert!(fit.residual_stats.rms_3d_m <= roundoff_m);
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn dp853_fit_buffers_stop_at_the_last_de_record_present() {
    use crate::astro::de::DeEphemeris;
    use crate::astro::forces::{ThirdBodyBodies, ThirdBodyGravity};

    // The fixture's final records follow a gap. The truncated file keeps the
    // header but lacks the last of them.
    let bytes: &[u8] = include_bytes!("../../tests/fixtures/bodies/de440/lnxp1990.440");
    let complete = DeEphemeris::from_bytes(bytes).unwrap();
    let [_, declared_end] = complete.coverage_tt();
    let [final_run_start, _] = complete
        .contiguous_coverage_tt(declared_end, declared_end)
        .unwrap();
    let ephemeris =
        DeEphemeris::from_bytes(&bytes[..bytes.len() - complete.record_size()]).unwrap();
    assert_eq!(ephemeris.coverage_tt()[1], declared_end);
    let [first_record, last_record] = ephemeris
        .contiguous_coverage_tt(final_run_start, final_run_start)
        .unwrap();
    assert_eq!(first_record, final_run_start);
    assert!(last_record < declared_end);

    // Instants carry nanoseconds, so the arcs begin and end at the nanoseconds
    // inside the first and last record bounds of the run.
    let nanos = |tt: Offset, ceiling: bool| {
        let attoseconds = tt.subsecond_attoseconds();
        let up = ceiling && !attoseconds.is_multiple_of(1_000_000_000);
        i128::from(tt.whole_seconds().unwrap()) * 1_000_000_000
            + i128::from(attoseconds / 1_000_000_000)
            + i128::from(up)
    };
    let options = OrbitParameterFitOptions {
        // This solar GM bounds the 120 s displacement by 2e-21 m, so the
        // binary64 positions are the straight-line observations.
        force_model: ForceModelKind::composite(
            ForceModelComponents::EMPTY.with_third_body(ThirdBodyGravity::new(
                ThirdBodyBodies::SUN,
                1e-12,
                0.0,
            )),
        ),
        propagation_context: PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris)),
        ..OrbitParameterFitOptions::default()
    };
    let span = 119_500_000_000_i128;
    for first in [nanos(first_record, true), nanos(last_record, false) - span] {
        let samples = [0, 60_000_000_000, span].map(|offset| InertialPositionSample {
            epoch: Instant::from_nanos(TimeScale::Tt, first + offset),
            position_gcrf_m: [7e6, 1024.0 * (offset as f64 * 1e-9), 1e6],
        });
        let epoch =
            collect_inertial_observations(&samples, satellite(), true).unwrap()[0].epoch_tdb_s;
        let seed = CartesianState::new(epoch, [7000.0, 0.0, 1000.0], [0.0, 1.024, 0.0]);
        let fit =
            fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &options).unwrap();
        assert_eq!(
            fit.initial_state.position_array()[0].to_bits(),
            7000.0_f64.to_bits()
        );
        // The interpolation bound of the complete-file test above.
        let bound_m = 128.0 * f64::EPSILON * samples[2].position_gcrf_m[1];
        assert!(fit.residual_stats.rms_3d_m <= bound_m);
    }
}

#[test]
fn normalized_qr_fits_with_dp54_integrator() {
    let samples = synthetic_samples(1.25, truth_empirical());
    let seed = displaced_seed(&samples);
    let empirical = EmpiricalRtnAcceleration::with_zero_terms(&[
        (RtnAxis::Radial, EmpiricalHarmonic::Constant),
        (RtnAxis::AlongTrack, EmpiricalHarmonic::Constant),
        (RtnAxis::CrossTrack, EmpiricalHarmonic::Cosine),
        (RtnAxis::CrossTrack, EmpiricalHarmonic::Sine),
    ]);
    let estimated = [SolarRadiationPressure::CR_PARAMETER.to_string()]
        .into_iter()
        .chain(empirical.parameters().into_iter().map(|p| p.name))
        .collect();
    let dp54_options = OrbitParameterFitOptions {
        force_model: force_kind(1.0),
        additional_forces: vec![Arc::new(empirical)],
        estimated_parameters: estimated,
        integrator_options: IntegratorOptions {
            method: Some(IntegrationMethod::DormandPrince54),
            ..tight_integrator()
        },
        ..OrbitParameterFitOptions::default()
    };
    assert_eq!(
        dp54_options.effective_integration_method(),
        IntegrationMethod::DormandPrince54
    );

    let detailed = fit_inertial_orbit_parameters_with_formal_covariance(
        &samples,
        satellite(),
        Some(seed),
        &dp54_options,
    )
    .expect("NormalizedQr + DP54 fit must converge");
    let fit = &detailed.fit;
    assert!(fit.iterations >= 2);
    assert!(
        fit.residual_stats.rms_3d_m < 1.0e-5,
        "post-fit rms {}",
        fit.residual_stats.rms_3d_m
    );
    let truth = truth_state();
    assert!((fit.initial_state.position_km - truth.position_km).norm() < 1.0e-8);
    assert!((fit.initial_state.velocity_km_s - truth.velocity_km_s).norm() < 1.0e-11);
    let cr = fit
        .force_parameter(SolarRadiationPressure::CR_PARAMETER)
        .expect("C_R estimated");
    assert!((cr.value - 1.25).abs() < 1.0e-6, "C_R {}", cr.value);
    for (axis, harmonic, truth_value) in truth_empirical().terms() {
        let name = EmpiricalRtnAcceleration::parameter_name(axis, harmonic);
        let estimate = fit.force_parameter(name).expect("estimated").value;
        assert!(
            (estimate - truth_value).abs() < 1.0e-17,
            "{name}: {estimate} vs {truth_value}"
        );
    }
    assert!(matches!(
        fit.covariance,
        OrbitParameterCovariance::Estimated { .. }
    ));
    assert!(detailed.formal_covariance.is_some());

    // DP54 differs from DP853 and rejects invalid adaptive tolerances.
    let dp853_options = OrbitParameterFitOptions {
        integrator_options: IntegratorOptions {
            method: None,
            rel_tol: IntegratorOptions::default().rel_tol,
            initial_step: IntegratorOptions::default().initial_step,
            ..dp54_options.integrator_options
        },
        ..dp54_options.clone()
    };
    let dp853_fit =
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &dp853_options)
            .expect("DP853 fit");
    let differs = fit
        .initial_state
        .position_array()
        .into_iter()
        .chain(fit.initial_state.velocity_array())
        .zip(
            dp853_fit
                .initial_state
                .position_array()
                .into_iter()
                .chain(dp853_fit.initial_state.velocity_array()),
        )
        .any(|(a, b)| a.to_bits() != b.to_bits());
    assert!(differs, "DP54 fit must differ from DP853 fit");

    let bad_dp54 = OrbitParameterFitOptions {
        integrator_options: IntegratorOptions {
            rel_tol: -1.0,
            ..dp54_options.integrator_options
        },
        ..dp54_options
    };
    assert!(matches!(
        fit_inertial_orbit_parameters(&samples, satellite(), Some(seed), &bad_dp54),
        Err(OrbitParameterFitError::Fit(OrbitFitError::Propagation {
            source: PropagationError::InvalidInput(_),
            ..
        }))
    ));
}

#[test]
fn grazing_penumbra_fit_recovers_state_and_cr_without_masking_cancellation() {
    use crate::astro::bodies::sun_moon::sun_moon_gcrs_at_tdb_seconds;
    use crate::astro::constants::astro::{AU_KM, IAU_2015_SOLAR_RADIUS_KM};
    use crate::astro::constants::earth::MEAN_EARTH_RADIUS_KM;
    use crate::astro::events::eclipse::EarthShadowModel;
    use crate::astro::forces::{ForceModel, ForceParameter};
    use crate::astro::math::ad::{FieldVec3, Grad, Vec3};
    use crate::astro::math::fast_math;
    use nalgebra::Matrix3;

    const SUN_RADIUS_M: f64 = IAU_2015_SOLAR_RADIUS_KM * M_PER_KM;
    const EARTH_RADIUS_M: f64 = MEAN_EARTH_RADIUS_KM * M_PER_KM;
    const ANGULAR_MARGIN: f64 = 1.0e-10;
    const P_REF_N_M2: f64 = 4.56e-6;
    const D_REF_M: f64 = AU_KM * M_PER_KM;

    /// Cannonball SRP identical to spherical Earth-only `SolarRadiationPressure`
    /// except that penumbra lighting uses Orekit 13.1.10's cancelling
    /// `maskingRatio` / `maskingRatio_field` formula.
    struct CancellingOrekitSrp {
        cr: f64,
        area_to_mass_m2_kg: f64,
    }

    impl CancellingOrekitSrp {
        fn orekit_min_const(d: f64, f: Grad<3>) -> Grad<3> {
            if f.value > d {
                Grad::constant(d)
            } else {
                f
            }
        }

        fn orekit_max_const(d: f64, f: Grad<3>) -> Grad<3> {
            if f.value <= d {
                Grad::constant(d)
            } else {
                f
            }
        }

        fn masking_ratio_cancelling(r_occ: f64, r_sun: f64, d: f64) -> f64 {
            if d - r_occ + r_sun <= ANGULAR_MARGIN {
                0.0
            } else if d - r_occ - r_sun < -ANGULAR_MARGIN {
                let s_ea2 = d * d;
                let oo2s_ea = 1.0 / (2.0 * d);
                let a_s2 = r_sun * r_sun;
                let a_e2 = r_occ * r_occ;
                let a_e2_m_a_s2 = a_e2 - a_s2;

                let alpha1 = (s_ea2 - a_e2_m_a_s2) * oo2s_ea;
                let alpha2 = (s_ea2 + a_e2_m_a_s2) * oo2s_ea;

                let almost0 = fast_math::SAFE_MIN;
                let almost1 = 1.0_f64.next_down();
                let a1_o_a_s = fast_math::min(almost1, fast_math::max(-almost1, alpha1 / r_sun));
                let a_s2_m_a12 = fast_math::max(almost0, a_s2 - alpha1 * alpha1);
                let a2_o_a_e = fast_math::min(almost1, fast_math::max(-almost1, alpha2 / r_occ));
                let a_e2_m_a22 = fast_math::max(almost0, a_e2 - alpha2 * alpha2);

                let p1 = a_s2 * fast_math::acos(a1_o_a_s) - alpha1 * fast_math::sqrt(a_s2_m_a12);
                let p2 = a_e2 * fast_math::acos(a2_o_a_e) - alpha2 * fast_math::sqrt(a_e2_m_a22);

                1.0 - (p1 + p2) / (fast_math::PI * a_s2)
            } else {
                1.0
            }
        }

        fn masking_ratio_field_cancelling(r_occ: Grad<3>, r_sun: Grad<3>, d: Grad<3>) -> Grad<3> {
            if d.value - r_occ.value + r_sun.value <= ANGULAR_MARGIN {
                Grad::ZERO
            } else if d.value - r_occ.value - r_sun.value < -ANGULAR_MARGIN {
                let s_ea2 = d.mul(d);
                let oo2s_ea = d.mul_f64(2.0).reciprocal();
                let a_s2 = r_sun.mul(r_sun);
                let a_e2 = r_occ.mul(r_occ);
                let a_e2_m_a_s2 = a_e2.sub(a_s2);

                let alpha1 = s_ea2.sub(a_e2_m_a_s2).mul(oo2s_ea);
                let alpha2 = s_ea2.add(a_e2_m_a_s2).mul(oo2s_ea);

                let almost0 = fast_math::SAFE_MIN;
                let almost1 = 1.0_f64.next_down();
                let a1_o_a_s = Self::orekit_min_const(
                    almost1,
                    Self::orekit_max_const(-almost1, alpha1.div(r_sun)),
                );
                let a_s2_m_a12 = Self::orekit_max_const(almost0, a_s2.sub(alpha1.mul(alpha1)));
                let a2_o_a_e = Self::orekit_min_const(
                    almost1,
                    Self::orekit_max_const(-almost1, alpha2.div(r_occ)),
                );
                let a_e2_m_a22 = Self::orekit_max_const(almost0, a_e2.sub(alpha2.mul(alpha2)));

                let p1 = a_s2.mul(a1_o_a_s.acos()).sub(alpha1.mul(a_s2_m_a12.sqrt()));
                let p2 = a_e2.mul(a2_o_a_e.acos()).sub(alpha2.mul(a_e2_m_a22.sqrt()));

                Grad::ONE.sub(p1.add(p2).div(a_s2.mul(Grad::PI)))
            } else {
                Grad::ONE
            }
        }

        fn lighting_double(sat_m: Vec3, sun_m: Vec3) -> f64 {
            let sat_sun = sun_m.sub(sat_m);
            let r_sun = fast_math::asin(SUN_RADIUS_M / sat_sun.norm());
            let sat_earth = Vec3::new(-sat_m.x, -sat_m.y, -sat_m.z);
            let r_occ = fast_math::asin(EARTH_RADIUS_M / sat_earth.norm());
            let d = Vec3::angle(sat_sun, sat_earth).unwrap_or(0.0);
            Self::masking_ratio_cancelling(r_occ, r_sun, d)
        }

        fn lighting_field(sat_m: Vec3, sun_m: Vec3) -> Grad<3> {
            let sat = FieldVec3::new(
                Grad::variable(0, sat_m.x),
                Grad::variable(1, sat_m.y),
                Grad::variable(2, sat_m.z),
            );
            let sun = FieldVec3::constant(sun_m);
            let sat_sun = sun.sub(sat);
            let r_sun = Grad::constant(SUN_RADIUS_M).div(sat_sun.norm()).asin();
            let sat_earth = sat.negate();
            let r_occ = Grad::constant(EARTH_RADIUS_M).div(sat_earth.norm()).asin();
            let d = FieldVec3::angle(sat_sun, sat_earth).unwrap_or(Grad::ZERO);
            Self::masking_ratio_field_cancelling(r_occ, r_sun, d)
        }
    }

    impl ForceModel for CancellingOrekitSrp {
        fn append_eclipse_detectors(
            &self,
            detectors: &mut crate::astro::forces::si::EclipseDetectors<'_>,
        ) {
            detectors.push(EarthShadowModel::Spherical, false);
        }

        fn acceleration(
            &self,
            state: &CartesianState,
            ctx: &PropagationContext,
        ) -> Result<Vector3<f64>, PropagationError> {
            self.acceleration_with_parameters(&[self.cr], state, ctx)
        }

        fn parameters(&self) -> Vec<ForceParameter> {
            vec![ForceParameter::new(
                SolarRadiationPressure::CR_PARAMETER,
                self.cr,
            )]
        }

        fn parameter_count(&self) -> usize {
            1
        }

        fn acceleration_with_parameters(
            &self,
            parameters: &[f64],
            state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<Vector3<f64>, PropagationError> {
            let cr = parameters[0];
            let sun_km = sun_moon_gcrs_at_tdb_seconds(state.epoch_tdb_seconds)
                .map_err(|e| PropagationError::InvalidInput(e.to_string()))?
                .sun;
            let sat_m = Vec3::new(
                state.position_km.x * M_PER_KM,
                state.position_km.y * M_PER_KM,
                state.position_km.z * M_PER_KM,
            );
            let sun_m = Vec3::new(
                sun_km[0] * M_PER_KM,
                sun_km[1] * M_PER_KM,
                sun_km[2] * M_PER_KM,
            );
            let nu = Self::lighting_double(sat_m, sun_m);
            let sun_sat = sat_m.sub(sun_m);
            let r2 = sun_sat.norm_sq();
            let k_ref = P_REF_N_M2 * D_REF_M * D_REF_M;
            let scale = (nu * k_ref / r2) / fast_math::sqrt(r2) * self.area_to_mass_m2_kg * cr;
            Ok(Vector3::new(
                sun_sat.x * scale / M_PER_KM,
                sun_sat.y * scale / M_PER_KM,
                sun_sat.z * scale / M_PER_KM,
            ))
        }

        fn acceleration_partials(
            &self,
            parameters: &[f64],
            state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<AccelerationPartials, PropagationError> {
            let cr = parameters[0];
            let sun_km = sun_moon_gcrs_at_tdb_seconds(state.epoch_tdb_seconds)
                .map_err(|e| PropagationError::InvalidInput(e.to_string()))?
                .sun;
            let sat_m = Vec3::new(
                state.position_km.x * M_PER_KM,
                state.position_km.y * M_PER_KM,
                state.position_km.z * M_PER_KM,
            );
            let sun_m = Vec3::new(
                sun_km[0] * M_PER_KM,
                sun_km[1] * M_PER_KM,
                sun_km[2] * M_PER_KM,
            );
            let nu = Self::lighting_field(sat_m, sun_m);
            let sat = FieldVec3::new(
                Grad::variable(0, sat_m.x),
                Grad::variable(1, sat_m.y),
                Grad::variable(2, sat_m.z),
            );
            let sun = FieldVec3::constant(sun_m);
            let sun_sat = sat.sub(sun);
            let r2 = sun_sat.norm_sq();
            let k_ref = P_REF_N_M2 * D_REF_M * D_REF_M;
            let scale = nu
                .mul_f64(k_ref)
                .div(r2)
                .div(r2.sqrt())
                .mul_f64(self.area_to_mass_m2_kg * cr);
            let ax = sun_sat.x.mul(scale);
            let ay = sun_sat.y.mul(scale);
            let az = sun_sat.z.mul(scale);
            let wrt_position = Matrix3::new(
                ax.grad[0], ax.grad[1], ax.grad[2], ay.grad[0], ay.grad[1], ay.grad[2], az.grad[0],
                az.grad[1], az.grad[2],
            );
            Ok(AccelerationPartials {
                wrt_position,
                wrt_velocity: Matrix3::zeros(),
            })
        }

        fn parameter_partials(
            &self,
            _parameters: &[f64],
            state: &CartesianState,
            ctx: &PropagationContext,
        ) -> Result<Vec<Vector3<f64>>, PropagationError> {
            Ok(vec![self.acceleration_with_parameters(
                &[1.0],
                state,
                ctx,
            )?])
        }
    }

    // Construct a circular 7000 km LEO orbit whose orbital plane tilts just
    // inside the external penumbra tangency around orbital midnight, so the
    // satellite grazes the penumbra boundary for several minutes.
    let area_to_mass = 0.2;
    let truth_cr = 1.4;
    let sun0 = Vector3::from(sun_moon_gcrs_at_tdb_seconds(EPOCH_TT).expect("sun").sun);
    let u_sun = sun0.normalize();
    let e_perp = u_sun.cross(&Vector3::z()).normalize();
    let e_north = e_perp.cross(&u_sun);

    let radius_km = 7_000.0;
    let speed_km_s = (MU_EARTH / radius_km).sqrt();
    let r_occ = fast_math::asin(MEAN_EARTH_RADIUS_KM / radius_km);
    let r_sun = fast_math::asin(IAU_2015_SOLAR_RADIUS_KM / sun0.norm());
    // Closest approach to the anti-solar axis is 5e-7 rad inside external tangency.
    let grazing_angle = r_occ + r_sun - 5.0e-7;
    let r_midnight =
        (-u_sun * libm::cos(grazing_angle) + e_north * libm::sin(grazing_angle)) * radius_km;
    let v_midnight = e_perp * speed_km_s;

    // Back-propagate 600 s to start the 20-minute grazing arc cleanly in sunlight.
    let fixed_srp_truth = SolarRadiationPressure::new(truth_cr, area_to_mass)
        .expect("SRP")
        .with_earth_shadow_model(EarthShadowModel::Spherical)
        .with_moon_eclipse(false);
    let mut truth_force = CompositeForceModel::new();
    truth_force.add(
        StatePropagator {
            initial: CartesianState::new(EPOCH_TT, r_midnight.into(), v_midnight.into()),
            force_model: ForceModelKind::TwoBody {
                mu_km3_s2: MU_EARTH,
            },
            integrator: IntegratorKind::Dp54,
            options: tight_integrator(),
            drag: None,
            space_weather: None,
        }
        .force_model_with_drag()
        .expect("two body"),
    );
    truth_force.add(Box::new(fixed_srp_truth));
    let truth_params: Vec<f64> = truth_force.parameters().iter().map(|p| p.value).collect();

    let n_obs: i128 = 41;
    let step_s: i128 = 30;
    let instants: Vec<Instant> = (0..n_obs)
        .map(|k| tt_instant(EPOCH_TT as i128 - 600 + k * step_s))
        .collect();
    let epochs = propagation_epochs(&instants);

    let midnight_tdb = dynamical_seconds_from_instant(tt_instant(EPOCH_TT as i128), satellite())
        .expect("midnight epoch")
        .0;
    let mut truth_state0 = CartesianState::new(midnight_tdb, r_midnight.into(), v_midnight.into());
    // Step back 600 s from midnight to the first observation epoch.
    let back = propagate_variational(
        truth_state0,
        &[VariationalEpoch {
            tdb_j2000_s: epochs[0].tdb_j2000_s,
            elapsed_tt_s: -600.0,
        }],
        &VariationalEquations {
            force: &truth_force,
            parameters: &truth_params,
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &tight_integrator(),
        &PropagationContext::default(),
    )
    .expect("back propagate");
    truth_state0 = back[0].state;
    truth_state0.epoch_tdb_seconds = epochs[0].tdb_j2000_s;

    let truth_states = propagate_variational(
        truth_state0,
        &epochs,
        &VariationalEquations {
            force: &truth_force,
            parameters: &truth_params,
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &tight_integrator(),
        &PropagationContext::default(),
    )
    .expect("truth forward");
    let samples: Vec<InertialPositionSample> = truth_states
        .iter()
        .zip(instants)
        .map(|(s, epoch)| InertialPositionSample {
            epoch,
            position_gcrf_m: (s.state.position_km * M_PER_KM).into(),
        })
        .collect();

    let seed = CartesianState {
        epoch_tdb_seconds: truth_state0.epoch_tdb_seconds,
        position_km: truth_state0.position_km + Vector3::new(0.05, -0.04, 0.03),
        velocity_km_s: truth_state0.velocity_km_s + Vector3::new(-1.0e-5, 1.0e-5, 1.0e-5),
    };

    let make_options = |srp: Arc<dyn ForceModel>| OrbitParameterFitOptions {
        force_model: ForceModelKind::TwoBody {
            mu_km3_s2: MU_EARTH,
        },
        additional_forces: vec![srp],
        estimated_parameters: vec![SolarRadiationPressure::CR_PARAMETER.to_string()],
        estimator: OrbitParameterEstimator::NormalizedQr(NormalizedQrOptions {
            position_tolerance_m: Some(1.0e-9),
            ..NormalizedQrOptions::default()
        }),
        integrator_options: IntegratorOptions {
            method: None,
            max_step: 60.0,
            ..IntegratorOptions::default()
        },
        max_iterations: 25,
        ..OrbitParameterFitOptions::default()
    };

    let fixed_fit = fit_inertial_orbit_parameters(
        &samples,
        satellite(),
        Some(seed),
        &make_options(Arc::new(
            SolarRadiationPressure::new(1.0, area_to_mass)
                .expect("SRP")
                .with_earth_shadow_model(EarthShadowModel::Spherical)
                .with_moon_eclipse(false),
        )),
    )
    .expect("fixed grazing penumbra fit must converge");

    let cancelling_fit = fit_inertial_orbit_parameters(
        &samples,
        satellite(),
        Some(seed),
        &make_options(Arc::new(CancellingOrekitSrp {
            cr: 1.0,
            area_to_mass_m2_kg: area_to_mass,
        })),
    );

    // With Orekit 13.1.10's cancelling maskingRatio_field, the corrupted
    // derivatives near external tangency drive DP853 below its minimum step.
    assert!(
        matches!(
            cancelling_fit,
            Err(OrbitParameterFitError::Fit(OrbitFitError::Propagation {
                source: PropagationError::NumericalFailure(_),
                ..
            }))
        ),
        "expected cancelling maskingRatio fit to fail with NumericalFailure, got {cancelling_fit:?}"
    );

    assert!(
        fixed_fit.iterations <= 8,
        "fixed fit took {} iterations",
        fixed_fit.iterations
    );
    assert!(
        fixed_fit.residual_stats.rms_3d_m < 1.0e-6,
        "fixed RMS {}",
        fixed_fit.residual_stats.rms_3d_m
    );
    let fixed_cr = fixed_fit
        .force_parameter(SolarRadiationPressure::CR_PARAMETER)
        .unwrap()
        .value;
    assert!((fixed_cr - truth_cr).abs() < 2.0e-5, "fixed C_R {fixed_cr}");
}
