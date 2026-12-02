use std::sync::Arc;

use super::core_api as sidereon_core;
use serde_json::Value;
use sidereon_core::astro::events::eclipse::EarthShadowModel;
use sidereon_core::astro::forces::{
    Ecom2SolarRadiationPressure, EmpiricalHarmonic, EmpiricalRtnAcceleration, RtnAxis,
    SolarRadiationPressure,
};
use sidereon_core::astro::propagator::{ForceModelKind, IntegrationMethod};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::model::{Instant, TimeScale};
use sidereon_core::astro::time::tdb_from_tt_j2000_seconds;
use sidereon_core::orbit_determination::{
    InertialPositionSample, NormalizedQrOptions, OrbitParameterEstimator, OrbitParameterFitOptions,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

pub(super) fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/orbit_determination/orbit_parameter_fit_orekit.json"
    ))
    .unwrap()
}

pub(super) fn f(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
}

pub(super) fn vector(value: &Value) -> [f64; 3] {
    std::array::from_fn(|i| f(&value[i]))
}

pub(super) fn ulps(a: f64, b: f64) -> u64 {
    let ordered = |x: f64| {
        let bits = x.to_bits();
        if x.is_sign_negative() {
            !bits
        } else {
            bits | (1 << 63)
        }
    };
    ordered(a).abs_diff(ordered(b))
}

pub(super) fn bits(actual: f64, expected: f64, context: impl std::fmt::Display) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{context}: {actual:e} versus {expected:e} ({} ULP)",
        ulps(actual, expected),
    );
}

pub(super) fn g03() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap()
}

fn tt_parts(sample: &Value) -> (i64, i64) {
    (
        sample["tt_seconds"].as_i64().unwrap(),
        sample["tt_attoseconds"].as_i64().unwrap(),
    )
}

fn tdb(sample: &Value) -> f64 {
    let (whole, fraction) = tt_parts(sample);
    let seconds = if fraction > 500_000_000_000_000_000 {
        (whole + 1) as f64 + (fraction - 1_000_000_000_000_000_000) as f64 / 1.0e18
    } else {
        whole as f64 + fraction as f64 / 1.0e18
    };
    tdb_from_tt_j2000_seconds(seconds)
}

pub(super) fn inertial_samples(observations: &Value) -> Vec<InertialPositionSample> {
    observations
        .as_array()
        .unwrap()
        .iter()
        .map(|sample| {
            let (seconds, attoseconds) = tt_parts(sample);
            assert_eq!(attoseconds % 1_000_000_000, 0);
            let nanos =
                i128::from(seconds) * 1_000_000_000 + i128::from(attoseconds) / 1_000_000_000;
            InertialPositionSample {
                epoch: Instant::from_nanos(TimeScale::Tt, nanos),
                position_gcrf_m: vector(&sample["gcrf_m"]),
            }
        })
        .collect()
}

pub(super) fn guess(observations: &Value, guess: &Value) -> CartesianState {
    CartesianState::new(
        tdb(&observations[0]),
        vector(&guess["position_km"]),
        vector(&guess["velocity_km_s"]),
    )
}

pub(super) fn srp_with_area(force: &Value, area_to_mass_m2_kg: f64) -> SolarRadiationPressure {
    SolarRadiationPressure::new(f(&force["cr_start"]), area_to_mass_m2_kg)
        .unwrap()
        .with_earth_shadow_model(EarthShadowModel::Spherical)
        .with_moon_eclipse(false)
}

pub(super) fn srp(force: &Value) -> SolarRadiationPressure {
    srp_with_area(force, f(&force["area_to_mass_m2_kg"]))
}

fn empirical_terms(names: &[String]) -> Vec<(RtnAxis, EmpiricalHarmonic)> {
    RtnAxis::ALL
        .into_iter()
        .flat_map(|axis| {
            EmpiricalHarmonic::ALL
                .into_iter()
                .map(move |harmonic| (axis, harmonic))
        })
        .filter(|&(axis, harmonic)| {
            let name = EmpiricalRtnAcceleration::parameter_name(axis, harmonic);
            names.iter().any(|entry| entry == name)
        })
        .collect()
}

pub(super) fn options_with_area(
    fixture: &Value,
    case: &Value,
    area_to_mass_m2_kg: Option<f64>,
) -> OrbitParameterFitOptions {
    let mut opts = options(fixture, case);
    if let Some(area) = area_to_mass_m2_kg {
        opts.force_model =
            ForceModelKind::earth_phase_a(Some(srp_with_area(&fixture["force_model"], area)));
    }
    opts
}

#[allow(
    clippy::field_reassign_with_default,
    reason = "The integration test configures public non-exhaustive options."
)]
pub(super) fn options(fixture: &Value, case: &Value) -> OrbitParameterFitOptions {
    let settings = &fixture["estimator"];
    let mut options = force_options(fixture, case);
    let mut estimator = NormalizedQrOptions::default();
    if case["default_driver_scales"] != true {
        estimator.position_scale_m = f(&settings["orbit_position_scale_m"]);
        estimator.position_tolerance_m = Some(f(&settings["position_tolerance_m"]));
        estimator.qr_threshold = f(&settings["qr_threshold"]);
        estimator.covariance_threshold = f(&settings["covariance_threshold"]);
        estimator.max_evaluations = settings["max_evaluations"].as_u64().unwrap() as usize;
        estimator.force_parameter_scales = options
            .estimated_parameters
            .iter()
            .map(|name| (name.clone(), f(&case["drivers"][name]["scale"])))
            .collect();
    }
    options.estimator = OrbitParameterEstimator::NormalizedQr(estimator);
    options.integrator_options.method = Some(IntegrationMethod::DormandPrince853);
    options.integrator_options.abs_tol = f(&settings["position_tolerance_m"]) / 1.0e3;
    options.integrator_options.min_step = f(&settings["min_step_s"]);
    options.integrator_options.max_step = f(&settings["max_step_s"]);
    options.max_iterations = settings["max_iterations"].as_u64().unwrap() as usize;
    options.convergence_threshold = f(&settings["parameters_convergence_threshold"]);
    options.observation_sigma_m = f(&settings["sigma_m"]);
    if case["default_driver_scales"] == true {
        options.max_condition_number = 1.0;
        options.integrator_options.rel_tol = f64::NAN;
        options.integrator_options.initial_step = f64::NAN;
        options.integrator_options.dense_output = true;
    }
    options
}

#[allow(
    clippy::field_reassign_with_default,
    reason = "The integration test configures public non-exhaustive options."
)]
pub(super) fn force_options(fixture: &Value, case: &Value) -> OrbitParameterFitOptions {
    let mut options = OrbitParameterFitOptions::default();
    options.estimated_parameters = case["estimated"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().into())
        .collect();
    let ecom = &case["ecom2"];
    options.force_model =
        ForceModelKind::earth_phase_a(ecom.is_null().then(|| srp(&fixture["force_model"])));
    if !ecom.is_null() {
        let n_d = ecom["n_d"].as_u64().unwrap() as usize;
        let n_b = ecom["n_b"].as_u64().unwrap() as usize;
        let coefficients =
            vec![0.0; Ecom2SolarRadiationPressure::coefficient_count(n_d, n_b).unwrap()];
        options.additional_forces.push(Arc::new(
            Ecom2SolarRadiationPressure::new(n_d, n_b, coefficients)
                .unwrap()
                .with_earth_shadow_model(EarthShadowModel::Spherical)
                .with_moon_eclipse(false),
        ));
    }
    let terms = empirical_terms(&options.estimated_parameters);
    if !terms.is_empty() {
        options
            .additional_forces
            .push(Arc::new(EmpiricalRtnAcceleration::with_zero_terms(&terms)));
    }
    options
}
