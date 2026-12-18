//! Reference results for the shipped 4.2.0 Cartesian fit and force interface.

use std::sync::Arc;

use serde_json::Value;
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::forces::{
    Ecom2SolarRadiationPressure, EmpiricalHarmonic, EmpiricalRtnAcceleration, ForceModel, RtnAxis,
    SchwarzschildRelativity, SolarRadiationPressure, ThirdBodyGravity, TwoBodyGravity,
    ZonalGravity,
};
use sidereon_core::astro::propagator::{IntegratorKind, IntegratorOptions, PropagationContext};
use sidereon_core::orbit_determination::{
    fit_inertial_orbit_parameters_with_formal_covariance, FormalOrbitParameterFit,
    OrbitParameterCovariance, OrbitParameterEstimator, OrbitParameterFit, OrbitParameterFitOptions,
};

use super::oracle::{self, bits, f, fixture, g03, guess, inertial_samples, vector};

fn release() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/orbit_determination/orbit_parameter_fit_4_2_0.json"
    ))
    .unwrap()
}

fn compare_release(actual: &[f64], expected: &Value, label: &str) {
    let expected = expected.as_array().unwrap();
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&value, reference)) in actual.iter().zip(expected).enumerate() {
        bits(value, f(reference), format_args!("{label} output {i}"));
    }
}

/// Regression lock for the radial, along-track and cross-track residual
/// components and their RMS values, which project onto
/// `rtn_to_eci_rotation`, the transpose of Orekit's `LOFType.QSW` matrix.
fn rtn_lock() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/orbit_determination/orbit_parameter_fit_rtn_lock.json"
    ))
    .unwrap()
}

/// Compare the fit with the 4.2.0 lock: the solution bit for bit, and the
/// values projected onto the RTN frame bit for bit against their own lock and
/// within the change of that frame from 4.2.0's.
///
/// The fitted states and the inertial residual vectors `d` are 4.2.0's bit for
/// bit, so only the rotation the residuals are projected onto differs. Each
/// entry of either rotation is within 4 units of `2^-53` of the exact frame, so
/// a projected component moves by at most `8 * 2^-53 |d|_1` plus the rounding
/// of both three-term sums, `6 * 2^-53 |d|_1`, and `|d|_1 <= sqrt(3) |d|`:
/// at most `25 * 2^-53 |d|`. An RMS value moves by at most the largest change
/// of the components it accumulates, plus its own rounding. `32 * 2^-53 D`,
/// with `D` the longest residual of the fit, bounds both.
fn compare_release_rtn(fit: &OrbitParameterFit, release: &Value, lock: &Value, label: &str) {
    let actual = release_fit_values(fit);
    let release = release.as_array().unwrap();
    assert_eq!(actual.len(), release.len(), "{label}");
    let rtn = rtn_indices(fit);
    #[allow(clippy::disallowed_methods)] // literal exponents
    let longest = fit
        .residuals
        .iter()
        .map(|r| (r.radial_m.powi(2) + r.along_m.powi(2) + r.cross_m.powi(2)).sqrt())
        .fold(0.0_f64, f64::max);
    let bound = 32.0 * f64::EPSILON / 2.0 * longest;
    let locked = lock.as_array().unwrap();
    assert_eq!(locked.len(), rtn.len(), "{label} RTN lock");
    let mut locked = locked.iter();
    for (i, (&value, reference)) in actual.iter().zip(release).enumerate() {
        if rtn.contains(&i) {
            bits(
                value,
                f(locked.next().unwrap()),
                format_args!("{label} RTN output {i}"),
            );
            assert!(
                (value - f(reference)).abs() <= bound,
                "{label} RTN output {i}: {value:e} versus 4.2.0 {:e}",
                f(reference)
            );
        } else {
            bits(value, f(reference), format_args!("{label} output {i}"));
        }
    }
}

/// Indices into [`release_fit_values`] of the residual components and the
/// radial, along-track, cross-track and 3D RMS values.
fn rtn_indices(fit: &OrbitParameterFit) -> Vec<usize> {
    let n = fit.parameter_names.len();
    let start = 6 + fit.force_parameters.len() + 2 * n * n;
    let residuals = start..start + 3 * fit.residuals.len();
    let stats = residuals.end + 2..residuals.end + 6;
    residuals.chain(stats).collect()
}

fn release_fit_values(fit: &OrbitParameterFit) -> Vec<f64> {
    let OrbitParameterCovariance::Estimated {
        matrix,
        correlation,
        variance_factor,
        degrees_of_freedom,
    } = &fit.covariance
    else {
        panic!("estimated covariance");
    };
    let stats = &fit.residual_stats;
    fit.initial_state
        .position_array()
        .into_iter()
        .chain(fit.initial_state.velocity_array())
        .chain(fit.force_parameters.iter().map(|parameter| parameter.value))
        .chain(matrix.iter().copied())
        .chain(correlation.iter().copied())
        .chain(
            fit.residuals
                .iter()
                .flat_map(|residual| [residual.radial_m, residual.along_m, residual.cross_m]),
        )
        .chain([
            *variance_factor,
            *degrees_of_freedom as f64,
            stats.radial_rms_m,
            stats.along_rms_m,
            stats.cross_rms_m,
            stats.rms_3d_m,
            fit.seed_rms_3d_m,
            fit.condition_number,
            fit.iterations as f64,
        ])
        .collect()
}

#[test]
fn column_scaled_dp54_matches_4_2_0_bits() {
    let fixture = fixture();
    let release = release();
    let rtn_lock = rtn_lock();
    let de: Value = serde_json::from_str(include_str!(
        "../fixtures/orbit_determination/orbit_parameter_fit_de440_orekit.json"
    ))
    .unwrap();
    let observations = &fixture["observations"];
    let initial = guess(observations, &fixture["initial_guess"]);
    let samples = inertial_samples(observations);
    for case in fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .take(6)
        .chain([&de])
    {
        let name = case["name"].as_str().unwrap();
        let mut options = oracle::force_options(&fixture, case);
        // The 4.2.0 reference arc uses the default force shadow settings.
        if case["ecom2"].is_null() {
            options.force_model = sidereon_core::astro::propagator::ForceModelKind::earth_phase_a(
                Some(SolarRadiationPressure::new(1.0, 0.02).unwrap()),
            );
        } else {
            let n_d = case["ecom2"]["n_d"].as_u64().unwrap() as usize;
            let n_b = case["ecom2"]["n_b"].as_u64().unwrap() as usize;
            let count = Ecom2SolarRadiationPressure::coefficient_count(n_d, n_b).unwrap();
            options.additional_forces = vec![Arc::new(
                Ecom2SolarRadiationPressure::new(n_d, n_b, vec![0.0; count]).unwrap(),
            )];
        }
        options.estimator = OrbitParameterEstimator::ColumnScaled;
        options.integrator = IntegratorKind::Dp54;
        options.integrator_options = IntegratorOptions::default();
        options.integrator_options.abs_tol = 1.0e-13;
        options.integrator_options.rel_tol = 1.0e-15;
        options.integrator_options.initial_step = 30.0;
        options.integrator_options.max_step = 60.0;
        options.max_iterations = 25;
        options.convergence_threshold = 1.0e-4;
        if name == "state_cr_de440" {
            let ephemeris =
                DeEphemeris::from_bytes(include_bytes!("../fixtures/bodies/de440/lnxp1990.440"))
                    .unwrap();
            options.propagation_context =
                PropagationContext::new().with_de_ephemeris(Arc::new(ephemeris));
        }
        let detailed = fit_inertial_orbit_parameters_with_formal_covariance(
            &samples,
            g03(),
            Some(initial),
            &options,
        )
        .unwrap();
        compare_release_rtn(&detailed.fit, &release[name], &rtn_lock[name], name);
        compare_orekit_bounds(&detailed, case);
    }
}

fn compare_orekit_bounds(detailed: &FormalOrbitParameterFit, case: &Value) {
    // These bounds compare the 4.2.0 alternative algorithm
    // (`OrbitParameterEstimator::ColumnScaled` with `IntegratorKind::Dp54` and
    // kilometre force kernels) against the default normalized QR + DP853 fit
    // (pinned to Orekit at 0 ULP by `default_options_fit_matches_orekit`,
    // `fits_of_the_same_observations_agree_with_orekit`,
    // `sp3_fits_match_orekit_non_interpolating_frames`, and
    // `normalized_fit_si_outputs_match_orekit`), comparing like with like:
    // scaled covariance with scaled covariance on `OrbitParameterFit` and
    // unscaled formal sigmas on `FormalOrbitParameterFit`.
    const RESIDUAL_M: f64 = 1.0e-5;
    const ESTIMATE_SIGMAS: f64 = 1.7e-4 + 1.0e-4 + 1.3e-5;
    const COFACTOR: f64 = 1.0e-12 * 3.6e5;

    let fit = &detailed.fit;
    let name = case["name"].as_str().unwrap();
    let order = case["parameter_order"].as_array().unwrap();
    let estimate = fit
        .initial_state
        .position_array()
        .into_iter()
        .chain(fit.initial_state.velocity_array())
        .chain(fit.force_parameters.iter().map(|parameter| parameter.value));
    let reference = vector(&case["fit_initial_position_km"])
        .into_iter()
        .chain(vector(&case["fit_initial_velocity_km_s"]))
        .chain(
            fit.force_parameters
                .iter()
                .map(|parameter| f(&case["fit_parameters"][&parameter.name])),
        );
    let OrbitParameterCovariance::Estimated {
        matrix,
        variance_factor,
        degrees_of_freedom,
        ..
    } = &fit.covariance
    else {
        panic!("estimated covariance");
    };
    assert!(fit.iterations <= 10, "{name}");
    let n = fit.residuals.len() as f64;
    let residual_norm = (variance_factor * *degrees_of_freedom as f64).sqrt();
    let expected_variance_factor = f(&case["variance_factor"]);
    let variance_factor_bound = 2.0 * n.sqrt() * RESIDUAL_M / residual_norm;
    assert!(
        (variance_factor / expected_variance_factor - 1.0).abs() <= variance_factor_bound,
        "{name} variance factor"
    );
    let scaled_bound = COFACTOR + variance_factor_bound;
    let indices: Vec<_> = fit
        .parameter_names
        .iter()
        .enumerate()
        .map(|(i, parameter)| {
            if i < 6 {
                i
            } else {
                order.iter().position(|entry| entry == parameter).unwrap()
            }
        })
        .collect();
    for (i, (actual, expected)) in estimate.zip(reference).enumerate() {
        let parameter = &fit.parameter_names[i];
        let k = indices[i];
        let formal_sigma = f(&case["formal_sigmas_fit_units"][k]);
        assert!(
            (actual - expected).abs() <= ESTIMATE_SIGMAS * formal_sigma,
            "{name} {parameter}"
        );
        let expected_scaled_sigma =
            (expected_variance_factor * f(&case["covariance_fit_units"][k][k])).sqrt();
        assert!(
            (fit.sigma(parameter).unwrap() / expected_scaled_sigma - 1.0).abs() <= scaled_bound,
            "{name} scaled sigma {parameter}"
        );
        assert!(
            (detailed.sigma(parameter).unwrap() / formal_sigma - 1.0).abs() <= COFACTOR,
            "{name} formal sigma {parameter}"
        );
        for (j, other) in fit.parameter_names.iter().enumerate() {
            let l = indices[j];
            let expected_cov = expected_variance_factor * f(&case["covariance_fit_units"][k][l]);
            let cov_scale = expected_scaled_sigma
                * (expected_variance_factor * f(&case["covariance_fit_units"][l][l])).sqrt();
            assert!(
                (matrix[(i, j)] - expected_cov).abs() <= scaled_bound * cov_scale,
                "{name} scaled covariance {parameter} {other}"
            );
            let actual = fit.correlation(parameter, other).unwrap();
            let expected = f(&case["correlation"][k][l]);
            assert!(
                (actual - expected).abs() <= COFACTOR,
                "{name} correlation {parameter} {other}"
            );
        }
    }
    let residuals = case["rtn_residuals_m"].as_array().unwrap();
    assert_eq!(fit.residuals.len(), residuals.len(), "{name}");
    for (i, (actual, expected)) in fit.residuals.iter().zip(residuals).enumerate() {
        #[allow(clippy::disallowed_methods)] // literal exponent
        let difference = [actual.radial_m, actual.along_m, actual.cross_m]
            .into_iter()
            .zip(vector(expected))
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(difference <= RESIDUAL_M, "{name} residual {i}");
    }
    let stats = &fit.residual_stats;
    for (actual, expected) in [stats.radial_rms_m, stats.along_rms_m, stats.cross_rms_m]
        .into_iter()
        .zip(vector(&case["rtn_rms_m"]))
    {
        assert!(
            (actual - expected).abs() <= RESIDUAL_M,
            "{name} residual RMS"
        );
    }
}

#[test]
fn force_accelerations_in_kilometres_match_4_2_0_bits() {
    let fixture = fixture();
    let release = release();
    let seed = guess(
        &fixture["observations"],
        &fixture["release_acceleration_guess"],
    );
    let context = PropagationContext::new();
    let mut models: Vec<(&str, Box<dyn ForceModel>)> = vec![
        ("central", Box::new(TwoBodyGravity::default())),
        ("zonal", Box::new(ZonalGravity::earth_j2_through_j6())),
        ("sun", Box::new(ThirdBodyGravity::sun())),
        ("moon", Box::new(ThirdBodyGravity::moon())),
        (
            "srp_unit_cr",
            Box::new(SolarRadiationPressure::new(1.0, 0.02).unwrap()),
        ),
        ("relativity", Box::new(SchwarzschildRelativity::default())),
        (
            "ecom2_d4b1",
            Box::new(
                Ecom2SolarRadiationPressure::new(
                    2,
                    1,
                    vec![
                        -1.0e-9, 3.0e-10, -4.0e-10, -1.0e-7, 2.0e-9, 1.0e-10, -5.0e-10, 2.0e-10,
                        5.0e-10,
                    ],
                )
                .unwrap(),
            ),
        ),
    ];
    for axis in RtnAxis::ALL {
        for harmonic in EmpiricalHarmonic::ALL {
            let name = EmpiricalRtnAcceleration::parameter_name(axis, harmonic);
            let model = EmpiricalRtnAcceleration::with_zero_terms(&[(axis, harmonic)])
                .with_term(axis, harmonic, 1.0e-12)
                .unwrap();
            models.push((name, Box::new(model)));
        }
    }
    for (name, model) in models {
        let actual = model.acceleration(&seed, &context).unwrap();
        compare_release(actual.as_slice(), &release[name], name);
    }
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn default_options_agree_with_4_2_0_defaults_like_for_like() {
    let fixture = fixture();
    let observations = &fixture["observations"];
    let initial = guess(observations, &fixture["initial_guess"]);
    let samples = inertial_samples(observations);
    let ephemeris = Arc::new(
        DeEphemeris::from_bytes(include_bytes!("../fixtures/bodies/de440/lnxp1990.440")).unwrap(),
    );

    for (label, with_de440) in [("default_analytic", false), ("default_de440", true)] {
        let mut current_opts = OrbitParameterFitOptions::default();
        let mut v420_opts = OrbitParameterFitOptions::default();
        v420_opts.estimator = OrbitParameterEstimator::ColumnScaled;
        v420_opts.integrator = IntegratorKind::Dp54;
        v420_opts.integrator_options = IntegratorOptions::default();
        v420_opts.max_iterations = 25;
        if with_de440 {
            let ctx = PropagationContext::new().with_de_ephemeris(Arc::clone(&ephemeris));
            current_opts.propagation_context = ctx.clone();
            v420_opts.propagation_context = ctx;
        }
        let current = fit_inertial_orbit_parameters_with_formal_covariance(
            &samples,
            g03(),
            Some(initial),
            &current_opts,
        )
        .unwrap();
        let v420 = fit_inertial_orbit_parameters_with_formal_covariance(
            &samples,
            g03(),
            Some(initial),
            &v420_opts,
        )
        .unwrap();

        let (
            OrbitParameterCovariance::Estimated {
                matrix: cur_mat,
                variance_factor: cur_vf,
                ..
            },
            OrbitParameterCovariance::Estimated {
                matrix: old_mat,
                variance_factor: old_vf,
                ..
            },
        ) = (&current.fit.covariance, &v420.fit.covariance)
        else {
            panic!("estimated covariance expected");
        };

        let mut max_scaled_sigma_rel = 0.0_f64;
        let mut max_formal_sigma_rel = 0.0_f64;
        let mut max_scaled_cov_rel = 0.0_f64;
        let mut max_corr_diff = 0.0_f64;
        let mut max_est_sigmas = 0.0_f64;
        let cur_est: Vec<f64> = current
            .fit
            .initial_state
            .position_array()
            .into_iter()
            .chain(current.fit.initial_state.velocity_array())
            .collect();
        let old_est: Vec<f64> = v420
            .fit
            .initial_state
            .position_array()
            .into_iter()
            .chain(v420.fit.initial_state.velocity_array())
            .collect();
        for (i, name) in current.fit.parameter_names.iter().enumerate() {
            let cur_s = current.fit.sigma(name).unwrap();
            let old_s = v420.fit.sigma(name).unwrap();
            max_scaled_sigma_rel = max_scaled_sigma_rel.max((cur_s / old_s - 1.0).abs());
            let cur_f = current.sigma(name).unwrap();
            let old_f = v420.sigma(name).unwrap();
            max_formal_sigma_rel = max_formal_sigma_rel.max((cur_f / old_f - 1.0).abs());
            max_est_sigmas = max_est_sigmas.max((cur_est[i] - old_est[i]).abs() / old_f);
            for (j, other) in current.fit.parameter_names.iter().enumerate() {
                let scale = (old_mat[(i, i)] * old_mat[(j, j)]).sqrt();
                max_scaled_cov_rel =
                    max_scaled_cov_rel.max((cur_mat[(i, j)] - old_mat[(i, j)]).abs() / scale);
                let c_diff = (current.fit.correlation(name, other).unwrap()
                    - v420.fit.correlation(name, other).unwrap())
                .abs();
                max_corr_diff = max_corr_diff.max(c_diff);
            }
        }
        let vf_rel = (cur_vf / old_vf - 1.0).abs();
        let rms_diff =
            (current.fit.residual_stats.rms_3d_m - v420.fit.residual_stats.rms_3d_m).abs();
        assert!(
            max_scaled_sigma_rel < 1.0e-6,
            "{label} scaled sigma rel {max_scaled_sigma_rel:e}"
        );
        assert!(
            max_formal_sigma_rel < 1.0e-10,
            "{label} formal sigma rel {max_formal_sigma_rel:e}"
        );
        assert!(
            max_scaled_cov_rel < 2.0e-6,
            "{label} scaled cov rel {max_scaled_cov_rel:e}"
        );
        assert!(
            max_corr_diff < 1.0e-10,
            "{label} corr diff {max_corr_diff:e}"
        );
        assert!(
            max_est_sigmas < 1.0e-3,
            "{label} estimate diff {max_est_sigmas:e} formal sigmas"
        );
        assert!(vf_rel < 2.0e-6, "{label} vf rel {vf_rel:e}");
        assert!(rms_diff < 1.0e-4, "{label} rms diff {rms_diff:e} m");
        assert_eq!(current.fit.iterations, v420.fit.iterations, "{label}");
        assert_eq!(
            current.evaluations,
            Some(current.fit.iterations + 1),
            "{label}"
        );
        assert_eq!(v420.evaluations, None, "{label}");
    }
}
