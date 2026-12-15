//! State-only orbit fits of a tagged release, for `generate.sh`.
//!
//! `generate.sh` copies this file into the release's
//! `crates/sidereon-core/tests` and names the case file in
//! `ORBIT_STATE_FIT_RELEASE_CASES`. Each case gives ITRS samples, an optional
//! seed, two-body gravity and optional integration and linear-solve settings,
//! with every float as its binary64 bit pattern. The fit starts from
//! `OrbitFitOptions::default()` with `IntegratorOptions::default()` assigned.

use serde_json::{json, Value};
use sidereon_core::astro::math::least_squares::TrustRegionSolve;
use sidereon_core::astro::propagator::{ForceModelKind, IntegrationMethod, IntegratorOptions};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::ephemeris::{
    fit_precise_ephemeris_sample_orbit, fit_precise_ephemeris_sample_orbit_with_initial_state,
    OrbitFitCovariance, OrbitFitOptions, PreciseEphemerisSample,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

fn float(value: &Value) -> f64 {
    f64::from_bits(value.as_u64().expect("binary64 bit pattern"))
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(float).collect()
}

fn options(case: &Value) -> OrbitFitOptions {
    let mut options = OrbitFitOptions::default();
    options.integrator_options = IntegratorOptions::default();
    options.force_model = ForceModelKind::TwoBody {
        mu_km3_s2: case["mu"].as_f64().expect("mu"),
    };
    let settings = &case["options"];
    match settings["method"].as_str() {
        None => {}
        Some("DormandPrince853") => {
            options.integrator_options.method = Some(IntegrationMethod::DormandPrince853);
        }
        Some(method) => panic!("unsupported method {method}"),
    }
    if !settings["min_step"].is_null() {
        options.integrator_options.min_step = float(&settings["min_step"]);
    }
    match settings["linear_solve"].as_str() {
        None => {}
        Some("NalgebraLu") => options.linear_solve = TrustRegionSolve::NalgebraLu,
        Some("OwnedGaussianFirstTie") => {
            options.linear_solve = TrustRegionSolve::OwnedGaussianFirstTie;
        }
        Some(solve) => panic!("unsupported linear solve {solve}"),
    }
    options
}

fn samples(case: &Value, sat: GnssSatelliteId) -> Vec<PreciseEphemerisSample> {
    let samples = case["samples"].as_array().expect("samples");
    samples
        .iter()
        .map(|sample| {
            let scale = match sample["scale"].as_str() {
                Some("Utc") => TimeScale::Utc,
                Some("Gpst") => TimeScale::Gpst,
                scale => panic!("unsupported scale {scale:?}"),
            };
            let epoch = match sample["ns"].as_str() {
                Some(ns) => Instant::from_nanos(scale, ns.parse().expect("nanoseconds")),
                None => {
                    let jd = floats(&sample["jd"]);
                    let split = JulianDateSplit::new(jd[0], jd[1]).expect("split Julian date");
                    Instant::from_julian_date(scale, split)
                }
            };
            let position = floats(&sample["position"]).try_into().expect("position");
            PreciseEphemerisSample::new(sat, epoch, position, None)
        })
        .collect()
}

#[test]
fn release_state_fits() {
    let path = std::env::var("ORBIT_STATE_FIT_RELEASE_CASES").expect("case file");
    let cases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(path).expect("case file")).unwrap();
    let sat = GnssSatelliteId::new(GnssSystem::Gps, 3).unwrap();
    let mut results = Vec::new();
    for case in &cases {
        let label = case["label"].as_str().expect("label");
        let options = options(case);
        let samples = samples(case, sat);
        let report = if case["seed"].is_null() {
            fit_precise_ephemeris_sample_orbit(&samples, sat, &options)
        } else {
            let seed = floats(&case["seed"]);
            let seed = CartesianState::new(
                seed[0],
                seed[1..4].try_into().unwrap(),
                seed[4..7].try_into().unwrap(),
            );
            fit_precise_ephemeris_sample_orbit_with_initial_state(&samples, sat, seed, &options)
        }
        .unwrap_or_else(|error| panic!("{label}: {error}"));
        let solution = &report.fits[&sat];
        let state = solution.initial_state;
        let OrbitFitCovariance::Estimated { matrix } = &solution.covariance else {
            panic!("{label}: expected estimated covariance");
        };
        let state = [
            state.epoch_tdb_seconds,
            state.position_km.x,
            state.position_km.y,
            state.position_km.z,
            state.velocity_km_s.x,
            state.velocity_km_s.y,
            state.velocity_km_s.z,
        ]
        .map(f64::to_bits);
        let covariance = matrix.map(|row| row.map(f64::to_bits));
        let rms = [
            solution.seed_rms_3d_m,
            solution.fit_rms_3d_m,
            report.ledger.per_sat[&sat].rms_3d_m,
        ]
        .map(f64::to_bits);
        results.push(json!({
            "label": label,
            "state": state,
            "covariance": covariance,
            "rank": solution.geometry_quality.rank,
            "gdop": solution.geometry_quality.gdop.to_bits(),
            "rms": rms,
            "iterations": solution.iterations,
        }));
    }
    println!(
        "ORBIT_STATE_FIT_RELEASE {}",
        serde_json::to_string(&results).unwrap()
    );
}
