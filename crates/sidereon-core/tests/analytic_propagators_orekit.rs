#![cfg(sidereon_repo_tests)]
//! The Eckstein-Hechler and Brouwer-Lyddane propagators and their
//! mean/osculating conversions against Orekit 13.1.10.
//!
//! Both theories use the same zonal coefficients and inertial Cartesian
//! inputs. The reference values use EME2000 and elapsed SI seconds.

use std::path::PathBuf;

use serde_json::Value;
use sidereon_core::astro::forces::{TideSystem, ZonalCoefficients, ZonalDegrees, ZonalGravity};
use sidereon_core::astro::propagator::analytic::brouwer_lyddane_orekit_replay;
use sidereon_core::astro::propagator::analytic::{
    brouwer_lyddane_mean_elements, brouwer_lyddane_mean_elements_with_orekit_terms,
    brouwer_lyddane_osculating_elements_with_orekit_terms,
    eckstein_hechler_mean_elements_with_terms, eckstein_hechler_osculating_elements_with_terms,
    AnalyticPropagationError, AnalyticTheory, BrouwerLyddanePropagator, CircularElements,
    EcksteinHechlerPropagator, EcksteinHechlerTerms, KeplerianElements, MeanConversionOptions,
    MeanElements, ZonalHarmonics,
};
use sidereon_core::astro::propagator::api::IntegratorOptions;
use sidereon_core::astro::propagator::{
    ForceModelComponents, ForceModelKind, IntegratorKind, StatePropagator,
};
use sidereon_core::astro::state::CartesianState;

/// Orekit's coefficients, which the fixtures of this file pin.
const OREKIT: EcksteinHechlerTerms = EcksteinHechlerTerms::Orekit;

fn orekit_eckstein_hechler(
    initial: &CartesianState,
    gravity: &ZonalHarmonics,
    options: MeanConversionOptions,
) -> Result<EcksteinHechlerPropagator, AnalyticPropagationError> {
    EcksteinHechlerPropagator::new_with_terms(initial, gravity, options, OREKIT)
}

fn orekit_eckstein_hechler_from_mean(
    epoch_tdb_seconds: f64,
    mean: CircularElements,
    gravity: &ZonalHarmonics,
) -> Result<EcksteinHechlerPropagator, AnalyticPropagationError> {
    EcksteinHechlerPropagator::from_mean_elements_with_terms(
        epoch_tdb_seconds,
        mean,
        gravity,
        OREKIT,
    )
}

fn orekit_mean_elements(
    osculating: &CartesianState,
    gravity: &ZonalHarmonics,
    options: MeanConversionOptions,
) -> Result<MeanElements<CircularElements>, AnalyticPropagationError> {
    eckstein_hechler_mean_elements_with_terms(osculating, gravity, options, OREKIT)
}

fn orekit_osculating_elements(
    mean: &CircularElements,
    gravity: &ZonalHarmonics,
) -> Result<CircularElements, AnalyticPropagationError> {
    eckstein_hechler_osculating_elements_with_terms(mean, gravity, OREKIT)
}

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/analytic/orekit_analytic_propagators.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}

fn gravity(fx: &Value) -> ZonalHarmonics {
    let g = &fx["gravity"];
    ZonalHarmonics {
        mu_km3_s2: f(&g["mu_km3_s2"]),
        re_km: f(&g["re_km"]),
        c20: f(&g["c20"]),
        c30: f(&g["c30"]),
        c40: f(&g["c40"]),
        c50: f(&g["c50"]),
        c60: f(&g["c60"]),
    }
}

fn circular(v: &Value) -> CircularElements {
    CircularElements {
        a_km: f(&v["a_km"]),
        ex: f(&v["ex"]),
        ey: f(&v["ey"]),
        i_rad: f(&v["i"]),
        raan_rad: f(&v["raan"]),
        mean_latitude_argument_rad: f(&v["alpha_m"]),
    }
}

fn keplerian(v: &Value) -> KeplerianElements {
    KeplerianElements {
        a_km: f(&v["a_km"]),
        e: f(&v["e"]),
        i_rad: f(&v["i"]),
        arg_perigee_rad: f(&v["pa"]),
        raan_rad: f(&v["raan"]),
        mean_anomaly_rad: f(&v["m"]),
    }
}

fn options(case: &Value) -> MeanConversionOptions {
    MeanConversionOptions::new(
        f(&case["tolerance"]),
        case["max_iterations"].as_u64().unwrap() as u32,
    )
}

fn values<const N: usize>(v: &Value) -> [f64; N] {
    let entries = v.as_array().unwrap();
    assert_eq!(entries.len(), N);
    core::array::from_fn(|i| f(&entries[i]))
}

fn bits(actual: f64, expected: f64, context: &str, field: &str) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{context}, {field}: got {actual:.18e}, expected {expected:.18e}"
    );
}

fn initial_state(v: &Value) -> CartesianState {
    CartesianState::new(0.0, values(&v["position_km"]), values(&v["velocity_km_s"]))
}

fn state_bits(state: CartesianState, expected: &Value, context: &str, dt: f64) {
    bits(state.epoch_tdb_seconds, dt, context, "epoch");
    for (field, components) in [
        ("position_km", state.position_array()),
        ("velocity_km_s", state.velocity_array()),
    ] {
        for (i, (actual, expected)) in components
            .into_iter()
            .zip(values::<3>(&expected[field]))
            .enumerate()
        {
            bits(actual, expected, context, &format!("{field}[{i}]"));
        }
    }
}

#[test]
fn analytic_propagators_preserve_secular_phase_with_large_gravity() {
    let fixture = fixture();
    let reference = &fixture["scaled_gravity"];
    let gravity = ZonalHarmonics {
        mu_km3_s2: 1e300,
        ..gravity(&fixture)
    };
    let mean_circular = CircularElements {
        a_km: 7000.0,
        ex: 0.0,
        ey: 0.0,
        i_rad: 0.5,
        raan_rad: 0.0,
        mean_latitude_argument_rad: 0.0,
    };
    let mean_keplerian = KeplerianElements {
        a_km: 7000.0,
        e: 0.0,
        i_rad: 0.5,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: 0.0,
    };
    let eh = orekit_eckstein_hechler_from_mean(0.0, mean_circular, &gravity).unwrap();
    let bl = BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms(
        0.0,
        mean_keplerian,
        &gravity,
        0.0,
    )
    .unwrap();
    // Rescaling mu by 2^980 scales velocity by 2^490 and elapsed time by 2^-490.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let velocity_scale = 2.0_f64.powi(490);
    for (eh_sample, bl_sample) in reference["eckstein_hechler"]
        .as_array()
        .unwrap()
        .iter()
        .zip(reference["brouwer_lyddane"].as_array().unwrap())
    {
        let dt = f(&eh_sample["dt_s"]) / velocity_scale;
        bits(
            f(&bl_sample["dt_s"]) / velocity_scale,
            dt,
            "large gravity",
            "sample time",
        );
        assert_circular_eq(
            eh.osculating_elements(dt).unwrap(),
            circular(&eh_sample["osculating"]),
            "Eckstein-Hechler large gravity",
        );
        assert_keplerian_eq(
            bl.osculating_elements(dt).unwrap(),
            keplerian(&bl_sample["osculating"]),
            "Brouwer-Lyddane large gravity",
        );
        for (theory, state, sample) in [
            ("Eckstein-Hechler", eh.propagate(dt).unwrap(), eh_sample),
            ("Brouwer-Lyddane", bl.propagate(dt).unwrap(), bl_sample),
        ] {
            scaled_state_bits(state, sample, theory, 1.0, velocity_scale, dt);
        }
    }
}

fn scaled_state_bits(
    state: CartesianState,
    sample: &Value,
    theory: &str,
    length: f64,
    speed: f64,
    dt: f64,
) {
    state_bits(
        CartesianState::new(
            state.epoch_tdb_seconds,
            state.position_array().map(|v| v / length),
            state.velocity_array().map(|v| v / speed),
        ),
        &sample["state"],
        theory,
        dt,
    );
}

#[test]
fn analytic_propagators_return_kilometres_when_the_metre_axis_overflows() {
    let fixture = fixture();
    let reference = &fixture["scaled_large_axis"];
    let gravity = ZonalHarmonics {
        re_km: 5e305,
        ..gravity(&fixture)
    };
    let circular_mean = CircularElements {
        a_km: 1e306,
        ex: 0.01,
        ey: 0.002,
        i_rad: 0.5,
        raan_rad: 0.6,
        mean_latitude_argument_rad: 0.7,
    };
    let keplerian_mean = KeplerianElements {
        a_km: 1e306,
        e: 0.01,
        i_rad: 0.5,
        arg_perigee_rad: 0.4,
        raan_rad: 0.6,
        mean_anomaly_rad: 0.7,
    };
    let eh = orekit_eckstein_hechler_from_mean(0.0, circular_mean, &gravity).unwrap();
    let bl = BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms(
        0.0,
        keplerian_mean,
        &gravity,
        0.0,
    )
    .unwrap();
    // At fixed mu, scaling the axis by 2^900 scales velocity by 2^-450.
    #[allow(clippy::disallowed_methods)] // literal exponent
    let length = 2.0_f64.powi(900);
    #[allow(clippy::disallowed_methods)] // literal exponent
    let speed = 2.0_f64.powi(-450);
    let mut ech = eh.osculating_elements(0.0).unwrap();
    ech.a_km /= length;
    assert_circular_eq(
        ech,
        circular(&reference["eckstein_hechler"]["osculating"]),
        "large axis",
    );
    let mut kep = bl.osculating_elements(0.0).unwrap();
    kep.a_km /= length;
    assert_keplerian_eq(
        kep,
        keplerian(&reference["brouwer_lyddane"]["osculating"]),
        "large axis",
    );
    for (theory, state) in [
        ("eckstein_hechler", eh.propagate(0.0).unwrap()),
        ("brouwer_lyddane", bl.propagate(0.0).unwrap()),
    ] {
        scaled_state_bits(state, &reference[theory], theory, length, speed, 0.0);
    }

    let published =
        BrouwerLyddanePropagator::from_mean_elements(0.0, keplerian_mean, &gravity, 0.0).unwrap();
    let reduced_mean = KeplerianElements {
        a_km: keplerian_mean.a_km / length,
        ..keplerian_mean
    };
    let reduced_gravity = ZonalHarmonics {
        re_km: gravity.re_km / length,
        ..gravity
    };
    let reduced =
        BrouwerLyddanePropagator::from_mean_elements(0.0, reduced_mean, &reduced_gravity, 0.0)
            .unwrap();
    let mut osc = published.osculating_elements(0.0).unwrap();
    osc.a_km /= length;
    assert_keplerian_eq(
        osc,
        reduced.osculating_elements(0.0).unwrap(),
        "published large axis",
    );
    let state = published.propagate(0.0).unwrap();
    let reference = reduced.propagate(0.0).unwrap();
    for (actual, expected) in state
        .position_array()
        .map(|x| x / length)
        .into_iter()
        .zip(reference.position_array())
    {
        bits(actual, expected, "published large axis", "position");
    }
    for (actual, expected) in state
        .velocity_array()
        .map(|x| x / speed)
        .into_iter()
        .zip(reference.velocity_array())
    {
        bits(actual, expected, "published large axis", "velocity");
    }
}

#[test]
fn cartesian_mean_conversion_recovers_the_circular_polar_invariants() {
    let a = 2e155;
    let state = CartesianState::new(0.0, [a, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let gravity = ZonalHarmonics {
        mu_km3_s2: a,
        re_km: 1e155,
        c20: -1e-15,
        c30: 0.0,
        c40: 0.0,
        c50: 0.0,
        c60: 0.0,
    };
    // Scaling position, reference radius and mu equally preserves r v² / mu and r · v = 0.
    let fixture = fixture();
    let reference = &fixture["scaled_circular_polar"];
    let length_scale = f64::from_bits(0x58f0_0000_0000_0000); // 2^400
    let eh_options = MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT;
    let mut circular = circular(&reference["eckstein_hechler"]);
    circular.a_km *= length_scale;
    let eh = orekit_mean_elements(&state, &gravity, eh_options).unwrap();
    assert_eq!(eh.iterations, 1);
    assert_circular_eq(eh.elements, circular, "circular polar state");
    let eh_prop = orekit_eckstein_hechler(&state, &gravity, eh_options).unwrap();
    assert_circular_eq(eh_prop.mean_elements(), circular, "circular polar state");

    let bl_options = MeanConversionOptions::BROUWER_LYDDANE_DEFAULT;
    let mut keplerian = keplerian(&reference["brouwer_lyddane"]);
    keplerian.a_km *= length_scale;
    let bl = brouwer_lyddane_mean_elements_with_orekit_terms(&state, &gravity, bl_options).unwrap();
    assert_eq!(bl.iterations, 1);
    assert_keplerian_eq(bl.elements, keplerian, "circular polar state");
    let bl_prop =
        BrouwerLyddanePropagator::new_with_orekit_terms(&state, &gravity, 0.0, bl_options).unwrap();
    assert_keplerian_eq(bl_prop.mean_elements(), keplerian, "circular polar state");
}

#[test]
fn cartesian_mean_conversion_iterates_for_an_oblique_eccentric_state() {
    let fixture = fixture();
    let reference = &fixture["scaled_oblique_eccentric"];
    let initial = initial_state(&reference["initial"]);
    let nominal_gravity = gravity(&fixture);
    let eh_options = MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT;
    let bl_options = MeanConversionOptions::BROUWER_LYDDANE_DEFAULT;
    let eh_reference = &reference["eckstein_hechler"];
    let bl_reference = &reference["brouwer_lyddane"];
    // Equal scaling of position, radius and mu preserves the fixed point in
    // the five dimensionless elements and leaves the velocity unchanged.
    for exponent in [520, 1002] {
        let length = simba::scalar::ComplexField::powi(
            sidereon_core::astro::math::portable::Portable(2.0),
            exponent,
        )
        .0;
        let state = CartesianState::new(
            0.0,
            initial.position_array().map(|x| x * length),
            initial.velocity_array(),
        );
        let gravity = ZonalHarmonics {
            mu_km3_s2: nominal_gravity.mu_km3_s2 * length,
            re_km: nominal_gravity.re_km * length,
            ..nominal_gravity
        };
        let mut eh = orekit_mean_elements(&state, &gravity, eh_options).unwrap();
        let mut bl =
            brouwer_lyddane_mean_elements_with_orekit_terms(&state, &gravity, bl_options).unwrap();
        for (actual, reference) in [(eh.iterations, eh_reference), (bl.iterations, bl_reference)] {
            assert!(actual > 1);
            assert_eq!(
                u64::from(actual),
                reference["mean_iterations"].as_u64().unwrap()
            );
        }
        eh.elements.a_km /= length;
        bl.elements.a_km /= length;
        assert_circular_eq(
            eh.elements,
            circular(&eh_reference["mean"]),
            "oblique eccentric state",
        );
        assert_keplerian_eq(
            bl.elements,
            keplerian(&bl_reference["mean"]),
            "oblique eccentric state",
        );
        let eh = orekit_eckstein_hechler(&state, &gravity, eh_options).unwrap();
        let bl = BrouwerLyddanePropagator::new_with_orekit_terms(&state, &gravity, 0.0, bl_options)
            .unwrap();
        scaled_state_bits(
            eh.propagate(0.0).unwrap(),
            &eh_reference["sample"],
            "Eckstein-Hechler",
            length,
            1.0,
            0.0,
        );
        scaled_state_bits(
            bl.propagate(0.0).unwrap(),
            &bl_reference["sample"],
            "Brouwer-Lyddane",
            length,
            1.0,
            0.0,
        );
    }
}

#[test]
fn brouwer_lyddane_preserves_axis_drift_with_a_large_drag_coefficient() {
    let fixture = fixture();
    let gravity = ZonalHarmonics {
        re_km: 5e124,
        ..gravity(&fixture)
    };
    let mean = KeplerianElements {
        a_km: 1e125,
        e: 0.01,
        i_rad: 0.5,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: 0.0,
    };
    // With mu fixed, length scaled by 2^20 scales time by 2^30, velocity by
    // 2^-10, and M2 by 2^-60.
    let length_scale = f64::from(1 << 20);
    let time_scale = f64::from(1 << 30);
    let velocity_scale = f64::from(1 << 10);
    for (sample, m2) in fixture["scaled_drag"]
        .as_array()
        .unwrap()
        .iter()
        .zip([0.0, 1e-196])
    {
        let prop =
            BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms(0.0, mean, &gravity, m2)
                .unwrap();
        let dt = f(&sample["dt_s"]);
        let mut osc = prop.osculating_elements(dt * time_scale).unwrap();
        osc.a_km /= length_scale;
        assert_keplerian_eq(
            osc,
            keplerian(&sample["osculating"]),
            "large drag coefficient",
        );
        let state = prop.propagate(dt * time_scale).unwrap();
        state_bits(
            CartesianState::new(
                state.epoch_tdb_seconds / time_scale,
                state.position_array().map(|v| v / length_scale),
                state.velocity_array().map(|v| v * velocity_scale),
            ),
            &sample["state"],
            "large drag coefficient",
            dt,
        );
    }
}

#[test]
fn brouwer_lyddane_uses_the_even_zonal_limit_at_the_retrograde_pole() {
    let gravity = ZonalHarmonics {
        c30: 0.0,
        c40: 0.0,
        c50: 0.0,
        c60: 0.0,
        ..ZonalHarmonics::earth()
    };
    let i = core::f64::consts::PI;
    let mean = KeplerianElements {
        a_km: 7000.0,
        e: 0.0,
        i_rad: i,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: 0.0,
    };
    // At epoch e = (3/2) (-C20) (6_378_137 / 7_000_000)^2 using SI radii.
    let expected = KeplerianElements {
        e: f64::from_bits(0x3f56_16da_f4ba_9a79),
        ..mean
    };
    let osc = brouwer_lyddane_osculating_elements_with_orekit_terms(&mean, &gravity).unwrap();
    assert_keplerian_eq(osc, expected, "retrograde circular state");
}

#[test]
fn eckstein_hechler_matches_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["eckstein_hechler"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let initial = initial_state(&case["initial"]);
        let opts = options(case);
        let mean = orekit_mean_elements(&initial, &g, opts).unwrap();
        assert_circular_eq(
            mean.elements,
            circular(&case["mean"]),
            &format!("{name} mean"),
        );
        assert_eq!(
            mean.iterations,
            case["mean_iterations"].as_u64().unwrap() as u32,
            "{name}"
        );
        let prop = orekit_eckstein_hechler(&initial, &g, opts).unwrap();
        for sample in case["samples"].as_array().unwrap() {
            let dt = f(&sample["dt_s"]);
            eh_sample(&prop, sample, &format!("{name} from initial at {dt} s"));
        }
        eh_from_mean(&case["from_mean"], &g, name);
    }
}

fn eh_from_mean(case: &Value, g: &ZonalHarmonics, context: &str) {
    let mean = circular(&case["mean"]);
    let prop = orekit_eckstein_hechler_from_mean(0.0, mean, g).unwrap();
    assert_circular_eq(prop.mean_elements(), mean, context);
    for sample in case["samples"].as_array().unwrap() {
        let dt = f(&sample["dt_s"]);
        let context = format!("{context} from mean at {dt} s");
        eh_sample(&prop, sample, &context);
        if dt == 0.0 {
            assert_circular_eq(
                orekit_osculating_elements(&mean, g).unwrap(),
                circular(&sample["osculating"]),
                &context,
            );
        }
    }
}

fn eh_sample(prop: &EcksteinHechlerPropagator, sample: &Value, context: &str) -> CircularElements {
    let dt = f(&sample["dt_s"]);
    let osc = prop.osculating_elements(dt).unwrap();
    assert_circular_eq(osc, circular(&sample["osculating"]), context);
    state_bits(prop.propagate(dt).unwrap(), &sample["state"], context, dt);
    osc
}

#[test]
fn eckstein_hechler_mean_inclination_and_axis_match_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["eckstein_hechler_mean_only"].as_array().unwrap() {
        let mean = circular(&case["mean"]);
        let context = format!("a = {} km, i = {} rad", mean.a_km, mean.i_rad);
        eh_from_mean(case, &g, &context);
    }
}

#[test]
fn eckstein_hechler_large_mean_angles_match_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["eckstein_hechler_large_mean_angles"].as_array().unwrap() {
        let mean = circular(&case["mean"]);
        let context = format!(
            "mean argument of latitude {}",
            mean.mean_latitude_argument_rad
        );
        eh_from_mean(case, &g, &context);
    }
}

#[test]
fn eckstein_hechler_position_with_a_large_argument_of_latitude_matches_orekit() {
    let fx = fixture();
    let case = &fx["eckstein_hechler_large_osculating_latitude"];
    let g = ZonalHarmonics {
        c30: f(&case["c30"]),
        c50: f(&case["c50"]),
        ..gravity(&fx)
    };
    let prop = orekit_eckstein_hechler_from_mean(0.0, circular(&case["mean"]), &g).unwrap();
    let osc = eh_sample(
        &prop,
        &case["sample"],
        "large osculating argument of latitude",
    );
    assert!(osc.mean_latitude_argument_rad.abs() > 1.0e16);
}

fn assert_circular_eq(actual: CircularElements, expected: CircularElements, context: &str) {
    for (field, actual, expected) in [
        ("a_km", actual.a_km, expected.a_km),
        ("ex", actual.ex, expected.ex),
        ("ey", actual.ey, expected.ey),
        ("i", actual.i_rad, expected.i_rad),
        ("raan", actual.raan_rad, expected.raan_rad),
        (
            "alpha_m",
            actual.mean_latitude_argument_rad,
            expected.mean_latitude_argument_rad,
        ),
    ] {
        bits(actual, expected, context, field);
    }
}

fn assert_keplerian_eq(actual: KeplerianElements, expected: KeplerianElements, context: &str) {
    for (field, actual, expected) in [
        ("a_km", actual.a_km, expected.a_km),
        ("e", actual.e, expected.e),
        ("i", actual.i_rad, expected.i_rad),
        ("pa", actual.arg_perigee_rad, expected.arg_perigee_rad),
        ("raan", actual.raan_rad, expected.raan_rad),
        ("m", actual.mean_anomaly_rad, expected.mean_anomaly_rad),
    ] {
        bits(actual, expected, context, field);
    }
}

#[test]
fn brouwer_lyddane_matches_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["brouwer_lyddane"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let m2 = f(&case["m2"]);
        let initial = initial_state(&case["initial"]);
        if let Some(error) = case.get("orekit_conversion_error") {
            assert_eq!(error.as_str().unwrap(), "UNABLE_TO_COMPUTE_MEAN_PARAMETERS");
            let max_iterations = case["max_iterations"].as_u64().unwrap() as u32;
            for tolerance in case["orekit_not_converged_at"].as_array().unwrap() {
                let opts = MeanConversionOptions::new(f(tolerance), max_iterations);
                let expected = AnalyticPropagationError::MeanElementsNotConverged {
                    theory: AnalyticTheory::BrouwerLyddane,
                    iterations: opts.max_iterations,
                };
                let mean = brouwer_lyddane_mean_elements_with_orekit_terms(&initial, &g, opts);
                let prop = BrouwerLyddanePropagator::new_with_orekit_terms(&initial, &g, m2, opts);
                assert_eq!(mean.expect_err(name), expected, "{name} at {tolerance}");
                assert_eq!(prop.expect_err(name), expected, "{name} at {tolerance}");
            }
            let opts = MeanConversionOptions::BROUWER_LYDDANE_DEFAULT;
            let mean = brouwer_lyddane_mean_elements(&initial, &g, opts).unwrap();
            assert!(
                mean.iterations <= 10,
                "{name}: {} iterations",
                mean.iterations
            );
            let prop = BrouwerLyddanePropagator::new(&initial, &g, m2, opts).unwrap();
            let again = prop.propagate(0.0).unwrap();
            assert!(
                (again.position_km - initial.position_km).norm() < 1.0e-8,
                "{name}"
            );
            assert!(
                (again.velocity_km_s - initial.velocity_km_s).norm() < 1.0e-11,
                "{name}"
            );
        } else {
            let opts = options(case);
            let mean = brouwer_lyddane_mean_elements_with_orekit_terms(&initial, &g, opts).unwrap();
            assert_keplerian_eq(
                mean.elements,
                keplerian(&case["mean"]),
                &format!("{name} mean"),
            );
            assert_eq!(
                mean.iterations,
                case["mean_iterations"].as_u64().unwrap() as u32,
                "{name}"
            );
            let prop =
                BrouwerLyddanePropagator::new_with_orekit_terms(&initial, &g, m2, opts).unwrap();
            bl_samples(&prop, &case["samples"], &format!("{name} from initial"));
        }

        bl_from_mean(&case["from_mean"], &g, m2, name);
    }
}

#[test]
fn brouwer_lyddane_replay_entry_points_match_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    let case = fx["brouwer_lyddane"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "leo_low_inclination_m2")
        .unwrap();
    let initial = initial_state(&case["initial"]);
    let opts = options(case);
    let m2 = f(&case["m2"]);
    let name = case["name"].as_str().unwrap();
    let mean = brouwer_lyddane_orekit_replay::mean_elements(&initial, &g, opts).unwrap();
    assert_keplerian_eq(mean.elements, keplerian(&case["mean"]), name);
    assert_eq!(
        mean.iterations,
        case["mean_iterations"].as_u64().unwrap() as u32
    );
    let initial_prop = brouwer_lyddane_orekit_replay::new(&initial, &g, m2, opts).unwrap();
    bl_samples(&initial_prop, &case["samples"], name);
    let from_mean = &case["from_mean"];
    let mean_prop = brouwer_lyddane_orekit_replay::from_mean_elements(
        0.0,
        keplerian(&from_mean["mean"]),
        &g,
        m2,
    )
    .unwrap();
    bl_samples(&mean_prop, &from_mean["samples"], name);
}

#[test]
fn brouwer_lyddane_orekit_terms_match_out_of_range_mean_elements() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["brouwer_lyddane_mean_only"].as_array().unwrap() {
        bl_from_mean(&case["from_mean"], &g, 0.0, case["name"].as_str().unwrap());
    }
}

fn bl_from_mean(case: &Value, g: &ZonalHarmonics, m2: f64, name: &str) {
    let mean = keplerian(&case["mean"]);
    let prop =
        BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms(0.0, mean, g, m2).unwrap();
    assert_keplerian_eq(prop.mean_elements(), mean, name);
    bl_samples(&prop, &case["samples"], &format!("{name} from mean"));
    assert_keplerian_eq(
        brouwer_lyddane_osculating_elements_with_orekit_terms(&mean, g).unwrap(),
        prop.osculating_elements(0.0).unwrap(),
        name,
    );
}

#[test]
fn brouwer_lyddane_orekit_terms_match_large_mean_angles() {
    let fx = fixture();
    let g = gravity(&fx);
    let case = &fx["brouwer_lyddane_large_mean_angles"];
    let prop = BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms(
        0.0,
        keplerian(&case["mean"]),
        &g,
        0.0,
    )
    .unwrap();
    bl_samples(&prop, &case["samples"], "large mean angles");
}

#[test]
fn brouwer_lyddane_orekit_terms_report_undefined_inclination() {
    let fx = fixture();
    let g = gravity(&fx);
    let case = &fx["brouwer_lyddane_undefined_inclination"];
    let mean = keplerian(&case["mean"]);
    let dt = f(&case["dt_s"]);
    assert_eq!(case["non_finite"], "i_rad");
    let prop =
        BrouwerLyddanePropagator::from_mean_elements_with_orekit_terms(0.0, mean, &g, 0.0).unwrap();
    let expected = AnalyticPropagationError::NonFiniteResult {
        theory: AnalyticTheory::BrouwerLyddane,
        field: "i_rad",
    };
    assert_eq!(prop.osculating_elements(dt).unwrap_err(), expected);
    assert_eq!(prop.propagate(dt).unwrap_err(), expected);
    BrouwerLyddanePropagator::from_mean_elements(0.0, mean, &g, 0.0)
        .unwrap()
        .propagate(dt)
        .unwrap();
}

fn bl_samples(prop: &BrouwerLyddanePropagator, samples: &Value, case: &str) {
    for sample in samples.as_array().unwrap() {
        let dt = f(&sample["dt_s"]);
        let context = format!("{case} at {dt} s");
        assert_keplerian_eq(
            prop.osculating_elements(dt).unwrap(),
            keplerian(&sample["osculating"]),
            &context,
        );
        state_bits(prop.propagate(dt).unwrap(), &sample["state"], &context, dt);
    }
}

#[test]
fn refusals_match_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["errors"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let initial = initial_state(&case["initial"]);
        let opts = options(case);
        let (theory, result) = match case["theory"].as_str().unwrap() {
            "eckstein_hechler" => (
                AnalyticTheory::EcksteinHechler,
                orekit_eckstein_hechler(&initial, &g, opts).map(|_| ()),
            ),
            "brouwer_lyddane" => {
                let result =
                    BrouwerLyddanePropagator::new_with_orekit_terms(&initial, &g, 0.0, opts)
                        .map(|_| ());
                assert_eq!(
                    brouwer_lyddane_mean_elements_with_orekit_terms(&initial, &g, opts).map(|_| ()),
                    result,
                    "{name}"
                );
                if name == "bl_retrograde_equatorial_band" {
                    let published = brouwer_lyddane_mean_elements(&initial, &g, opts);
                    assert!(matches!(
                        published,
                        Err(AnalyticPropagationError::RetrogradeEquatorial { inclination_rad })
                            if (inclination_rad - core::f64::consts::PI).abs() < 1.0e-10
                    ));
                    assert_eq!(
                        BrouwerLyddanePropagator::new(&initial, &g, 0.0, opts).unwrap_err(),
                        published.unwrap_err(),
                        "{name}"
                    );
                }
                (AnalyticTheory::BrouwerLyddane, result)
            }
            other => panic!("{name}: unknown analytic theory {other}"),
        };
        let error = result.expect_err(name);
        let expected = case["orekit_error"].as_str().unwrap();
        let matches = match expected {
            "TOO_LARGE_ECCENTRICITY_FOR_PROPAGATION_MODEL" => {
                matches!(error, AnalyticPropagationError::EccentricityTooLarge { .. })
            }
            "ALMOST_CRITICALLY_INCLINED_ORBIT" => {
                matches!(
                    error,
                    AnalyticPropagationError::NearCriticalInclination { .. }
                )
            }
            "ALMOST_EQUATORIAL_ORBIT" => {
                matches!(error, AnalyticPropagationError::NearlyEquatorial { .. })
            }
            "TRAJECTORY_INSIDE_BRILLOUIN_SPHERE" => {
                matches!(
                    error,
                    AnalyticPropagationError::InsideReferenceSphere { .. }
                )
            }
            "UNABLE_TO_COMPUTE_MEAN_PARAMETERS" => {
                error
                    == AnalyticPropagationError::MeanElementsNotConverged {
                        theory,
                        iterations: opts.max_iterations,
                    }
            }
            other => panic!("{name}: unmapped Orekit error {other}"),
        };
        assert!(matches, "{name}: Orekit {expected}, ours {error:?}");
    }
}

/// Radial, along-track and cross-track components (km) of `ours - truth`.
fn rtn(ours: &CartesianState, truth: &CartesianState) -> [f64; 3] {
    let r = truth.position_km.normalize();
    let n = truth.position_km.cross(&truth.velocity_km_s).normalize();
    let t = n.cross(&r);
    let d = ours.position_km - truth.position_km;
    [d.dot(&r), d.dot(&t), d.dot(&n)]
}

/// Independent check of the formulas: both theories against numerical
/// integration (Dormand-Prince 8(5,3), tolerances 1e-12 km and 1e-13, steps of
/// at most 60 s) of the same zonal field, J2 through J6 for Eckstein-Hechler
/// and J2 through J5 for Brouwer-Lyddane, over one day from the same
/// osculating state. The analytic theories truncate the perturbation series,
/// so they agree with the integration only to their accuracy; a wrong sign or
/// factor in a periodic term shows as a kilometre-level radial error within
/// one revolution, as the Orekit arrangement of the Brouwer-Lyddane terms
/// does here.
#[test]
fn theories_follow_numerical_integration_of_the_zonal_field() {
    let g = ZonalHarmonics::earth();
    let integrate =
        |initial: &CartesianState, max_degree: u8, t: f64| integrate(&g, initial, max_degree, t);
    // (name, a km, e, i deg, EH bound km, BL bound km)
    //
    // Eckstein-Hechler carries the J2..J6 short-period terms and the J2^2
    // secular terms: tens of metres per day in LEO for e near 1e-3, a few
    // hundred metres at e = 0.02, where its accuracy is documented to degrade
    // (e above about 0.005). Brouwer-Lyddane carries only the J2 short-period
    // terms. The LEO bounds here are 3 km in 3D at one day, and 200 m radial
    // and 100 m cross-track at the sampled epochs.
    for (name, a, e, i_deg, eh_bound, bl_bound) in [
        ("leo_sso", 7078.137, 0.0012, 98.19, 0.1, 3.0),
        ("leo_iss", 6778.137, 0.0005, 51.64, 0.1, 3.0),
        ("leo_e0p02", 7500.0, 0.02, 30.0, 0.5, 3.0),
        ("gps", 26_559.7, 0.01, 55.0, 0.05, 0.05),
    ] {
        let kep = KeplerianElements {
            a_km: a,
            e,
            i_rad: f64::to_radians(i_deg),
            arg_perigee_rad: 0.7,
            raan_rad: 1.3,
            mean_anomaly_rad: 2.1,
        };
        let (p, v) = kep.to_cartesian(g.mu_km3_s2).unwrap();
        let initial = CartesianState::new(0.0, p, v);
        let num6 = integrate(&initial, 6, 86_400.0);
        let num5 = integrate(&initial, 5, 86_400.0);
        let mut bl_radial_cross = 0.0f64;
        let mut bl_radial = 0.0f64;
        let mut bl_cross = 0.0f64;
        let mut orekit_radial = 0.0f64;
        let eh_prop = orekit_eckstein_hechler(
            &initial,
            &g,
            MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT,
        )
        .unwrap();
        let bl_prop = BrouwerLyddanePropagator::new(
            &initial,
            &g,
            0.0,
            MeanConversionOptions::BROUWER_LYDDANE_DEFAULT,
        )
        .unwrap();
        let orekit_prop = BrouwerLyddanePropagator::new_with_orekit_terms(
            &initial,
            &g,
            0.0,
            MeanConversionOptions::BROUWER_LYDDANE_DEFAULT,
        )
        .unwrap();
        let eh = (eh_prop.propagate(86_400.0).unwrap().position_km - num6.position_km).norm();
        let bl = (bl_prop.propagate(86_400.0).unwrap().position_km - num5.position_km).norm();
        for t in [1200.0, 2400.0, 3600.0, 21_600.0, 86_400.0] {
            let truth = integrate(&initial, 5, t);
            let d = rtn(&bl_prop.propagate(t).unwrap(), &truth);
            bl_radial_cross = bl_radial_cross.max(d[0].abs() / 0.2).max(d[2].abs() / 0.1);
            bl_radial = bl_radial.max(d[0].abs());
            bl_cross = bl_cross.max(d[2].abs());
            let d = rtn(&orekit_prop.propagate(t).unwrap(), &truth);
            orekit_radial = orekit_radial.max(d[0].abs());
        }
        println!(
            "{name}: EH {eh:.4} km, BL {bl:.4} km (radial {bl_radial:.4}, cross {bl_cross:.4}), \
             Orekit-arrangement radial {orekit_radial:.3} km"
        );
        assert!(eh < eh_bound, "{name}: Eckstein-Hechler {eh} km");
        assert!(bl < bl_bound, "{name}: Brouwer-Lyddane {bl} km");
        assert!(
            bl_radial_cross < 1.0,
            "{name}: Brouwer-Lyddane radial or cross-track"
        );
        if a < 10_000.0 {
            // The Orekit arrangement misses the J2 short-period eccentricity
            // terms by their own size, J2 (Re/a)^2 a, several kilometres in LEO.
            assert!(
                orekit_radial > 2.0,
                "{name}: Orekit arrangement radial {orekit_radial} km"
            );
        }
    }
}

/// The state of a numerical integration of the zonal field through degree
/// `max_degree` from `initial` to `t`.
fn integrate(
    g: &ZonalHarmonics,
    initial: &CartesianState,
    max_degree: u8,
    t: f64,
) -> CartesianState {
    let zonal = ZonalGravity::new(
        g.mu_km3_s2,
        g.re_km,
        ZonalDegrees::through(max_degree).unwrap(),
        ZonalCoefficients {
            j2: -g.c20,
            j3: -g.c30,
            j4: -g.c40,
            j5: -g.c50,
            j6: -g.c60,
            tide_system: TideSystem::TideFree,
        },
    );
    let components = ForceModelComponents {
        two_body_mu_km3_s2: Some(g.mu_km3_s2),
        zonal: Some(zonal),
        ..ForceModelComponents::EMPTY
    };
    let mut options = IntegratorOptions::default();
    options.abs_tol = 1.0e-12;
    options.rel_tol = 1.0e-13;
    options.max_step = 60.0;
    StatePropagator::new(
        initial.epoch_tdb_seconds,
        initial.position_array(),
        initial.velocity_array(),
        ForceModelKind::composite(components),
        IntegratorKind::Dp54,
    )
    .with_options(options)
    .propagate_to(t)
    .unwrap()
    .final_state
}

/// Brouwer-Lyddane at the equatorial inclinations, prograde and retrograde,
/// against the same integration. Lyddane's variables are regular at i = 0;
/// the retrograde orbits go through the time-reversed evaluation, so they
/// must follow the integration as closely as their prograde mirrors.
#[test]
fn brouwer_lyddane_follows_numerical_integration_near_equatorial() {
    let g = ZonalHarmonics::earth();
    // (a km, e, i deg, bound km)
    for (a, e, i_deg, bound) in [
        (7078.137, 0.0012, 0.1, 3.0),
        (7078.137, 0.0012, 179.9, 3.0),
        (7078.137, 0.0012, 180.0, 3.0),
        (7078.137, 0.0012, 120.0, 3.0),
        (12_000.0, 0.3, 1.0, 3.0),
        (12_000.0, 0.3, 179.0, 3.0),
        (12_000.0, 0.3, 179.5, 3.0),
    ] {
        let mean = KeplerianElements {
            a_km: a,
            e,
            i_rad: f64::to_radians(i_deg),
            arg_perigee_rad: 0.7,
            raan_rad: 1.3,
            mean_anomaly_rad: 2.1,
        };
        let prop = BrouwerLyddanePropagator::from_mean_elements(0.0, mean, &g, 0.0).unwrap();
        let initial = prop.propagate(0.0).unwrap();
        let mut worst = 0.0f64;
        let mut worst_radial_cross = 0.0f64;
        for t in [1200.0, 2400.0, 3600.0, 21_600.0, 86_400.0] {
            let truth = integrate(&g, &initial, 5, t);
            let ours = prop.propagate(t).unwrap();
            worst = worst.max((ours.position_km - truth.position_km).norm());
            let d = rtn(&ours, &truth);
            worst_radial_cross = worst_radial_cross.max(d[0].abs()).max(d[2].abs());
        }
        println!("a {a} e {e} i {i_deg}: {worst:.4} km, radial/cross {worst_radial_cross:.4} km");
        assert!(worst < bound, "a {a} e {e} i {i_deg}: {worst} km");
        assert!(
            worst_radial_cross < 0.2,
            "a {a} e {e} i {i_deg}: radial or cross-track {worst_radial_cross} km"
        );
    }
}

#[test]
fn element_rotations_at_overflow_midpoint() {
    // mpmath 1.4.1, exact binary64 M = PI, E - sin(E)/2 = M.
    // x/a = (cos(E)-1/2)cos(node) - sqrt(3)/2 sin(E)sin(node).
    // At 1400 bits |x| differs from MAX by -0.21307 and +0.78135 ULP.
    // The solve has dE/dM < 1 here. Even 1e-20 rad angle errors move
    // x by < 0.001 ULP, well clear of the +0.5 ULP cutoff.
    for (a_km, raan_rad, fits) in [
        (1.452_090_602_002_393_6e308, -0.6, true),
        (1.637_939_486_154_578e308, 0.75, false),
    ] {
        let circular = CircularElements {
            a_km,
            ex: 0.5,
            ey: 0.0,
            i_rad: 0.0,
            raan_rad,
            mean_latitude_argument_rad: std::f64::consts::PI,
        };
        let keplerian = KeplerianElements {
            a_km,
            e: 0.5,
            i_rad: 0.0,
            arg_perigee_rad: 0.0,
            raan_rad,
            mean_anomaly_rad: std::f64::consts::PI,
        };
        for result in [circular.to_cartesian(a_km), keplerian.to_cartesian(a_km)] {
            if fits {
                let (position, _) = result.unwrap();
                assert_eq!(position[0].to_bits(), (-f64::MAX).to_bits());
                assert_eq!(position[1].to_bits(), 0x7fe5_e472_e03a_280b);
            } else {
                assert!(matches!(
                    result,
                    Err(AnalyticPropagationError::InvalidParameter { .. })
                ));
            }
        }
    }
}

#[test]
fn element_rotations_reject_rounded_finite_overflow() {
    let circular = CircularElements {
        a_km: 1.302_676_184_682_837_6e308,
        ex: 0.38,
        ey: 0.0,
        i_rad: 0.0,
        raan_rad: 0.0,
        mean_latitude_argument_rad: std::f64::consts::PI,
    };
    let keplerian = KeplerianElements {
        a_km: circular.a_km,
        e: circular.ex,
        i_rad: 0.0,
        arg_perigee_rad: 0.0,
        raan_rad: 0.0,
        mean_anomaly_rad: circular.mean_latitude_argument_rad,
    };
    // mpmath 1.4.1 at 1400 bits with exact inputs: E - e sin(E) = M
    // and |a (cos(E) - e)| = MAX + 1.009 ULP. The angle sensitivity of
    // the projection is bounded by a, so 1e-20 rad contributes < 0.001 ULP.
    for result in [
        circular.to_cartesian(circular.a_km),
        keplerian.to_cartesian(keplerian.a_km),
    ] {
        assert!(matches!(
            result,
            Err(AnalyticPropagationError::InvalidParameter { .. })
        ));
    }
}

#[test]
fn element_rotations_preserve_tiny_inclination() {
    let circular = CircularElements {
        a_km: 1.3e308,
        ex: 0.5,
        ey: 0.0,
        i_rad: f64::from_bits(1),
        raan_rad: std::f64::consts::FRAC_PI_4,
        mean_latitude_argument_rad: 2.75,
    };
    let keplerian = KeplerianElements {
        a_km: circular.a_km,
        e: circular.ex,
        i_rad: circular.i_rad,
        arg_perigee_rad: 0.0,
        raan_rad: circular.raan_rad,
        mean_anomaly_rad: circular.mean_latitude_argument_rad,
    };
    let mu = circular.a_km;
    for result in [circular.to_cartesian(mu), keplerian.to_cartesian(mu)] {
        let (position, _) = result.unwrap();
        // mpmath 1.4.1, E - sin(E)/2 = 2.75, z = a sqrt(3)/2 sin(E) sin(i).
        // At E near 2.88, dE/dM < 1 and |dz/dE| < a*i. Allow eight eps
        // each for the angle solve and the sine, square root and products.
        let bound = 16.0 * f64::EPSILON * (circular.a_km * circular.i_rad);
        assert!((position[2] - 1.441_033_485_423_217e-16).abs() <= bound);
    }
}

#[test]
fn element_rotations_recover_projected_apoapsis_components() {
    use std::f64::consts::{FRAC_PI_4, PI};

    let circular = CircularElements {
        a_km: 1.3e308,
        ex: 0.5,
        ey: 0.0,
        i_rad: 0.0,
        raan_rad: FRAC_PI_4,
        mean_latitude_argument_rad: PI,
    };
    let keplerian = KeplerianElements {
        a_km: circular.a_km,
        e: circular.ex,
        i_rad: circular.i_rad,
        arg_perigee_rad: 0.0,
        raan_rad: circular.raan_rad,
        mean_anomaly_rad: PI,
    };
    let mu = circular.a_km;
    for result in [circular.to_cartesian(mu), keplerian.to_cartesian(mu)] {
        let (position, velocity) = result.unwrap();
        // At apoapsis the dimensionless radius is 3/2 and the speed is 1/sqrt(3).
        // mpmath 1.4.1 solves E - e sin(E) = M on the exact input floats.
        // Near PI, dE/dM is 2/3. Allow 16 eps for angle reduction, the
        // solve, elementary functions and rotation, using a as the length unit.
        for (actual, expected) in position[..2]
            .iter()
            .zip([-1.378_858_223_313_767_8e308, -1.378_858_223_313_767_6e308])
        {
            assert!(((actual - expected) / circular.a_km).abs() <= 16.0 * f64::EPSILON);
        }
        for (actual, expected) in
            velocity
                .iter()
                .zip([0.408_248_290_463_862_96, -0.408_248_290_463_863_1, 0.0])
        {
            assert!((actual - expected).abs() <= 16.0 * f64::EPSILON);
        }
        assert_eq!(position[2].abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(velocity[2].abs().to_bits(), 0.0_f64.to_bits());
    }
    for result in [
        CircularElements {
            raan_rad: 0.0,
            ..circular
        }
        .to_cartesian(mu),
        KeplerianElements {
            raan_rad: 0.0,
            ..keplerian
        }
        .to_cartesian(mu),
    ] {
        assert!(matches!(
            result,
            Err(AnalyticPropagationError::InvalidParameter { .. })
        ));
    }
}

/// Compare `EcksteinHechlerTerms::Orekit` and `EcksteinHechlerTerms::Published`
/// against Sidereon's numerical `StatePropagator` using the same zonal terms
/// (J2..J6 over 5 revolutions for `ly1`, and J2-only / J2..J6 over 10 days for
/// `rdpomp` and `eps1`) across three inclinations (30, 50, 98 deg).
#[test]
fn eckstein_hechler_published_terms_reduce_along_track_error_against_numerical() {
    let g = ZonalHarmonics::earth();
    let opts = MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT;

    // 1) Short-period `ly1` check: 5 revolutions (~8.2 h) with J2..J6, starting
    //    at alpha_0 = 0 and ey = 0.002 (w = 90 deg) where `ly1 * ey * cos(alpha)`
    //    reaches its full peak-to-peak swing.
    for i_deg in [30.0_f64, 50.0, 98.0] {
        let initial_circ = CircularElements {
            a_km: 7078.137,
            ex: 0.0,
            ey: 0.002,
            i_rad: i_deg.to_radians(),
            raan_rad: 0.5,
            mean_latitude_argument_rad: 0.0,
        };
        let (p0, v0) = initial_circ.to_cartesian(g.mu_km3_s2).unwrap();
        let initial = CartesianState::new(0.0, p0, v0);
        let orekit = EcksteinHechlerPropagator::new_with_terms(
            &initial,
            &g,
            opts,
            EcksteinHechlerTerms::Orekit,
        )
        .unwrap();
        let published = EcksteinHechlerPropagator::new_with_terms(
            &initial,
            &g,
            opts,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();

        let period_s = 2.0
            * core::f64::consts::PI
            * (initial_circ.a_km * initial_circ.a_km * initial_circ.a_km / g.mu_km3_s2).sqrt();
        let n_steps = 40usize; // 5 revolutions, 8 samples per revolution
        let mut ts = Vec::with_capacity(n_steps);
        let mut alphas = Vec::with_capacity(n_steps);
        let mut at_orekit = Vec::with_capacity(n_steps);
        let mut at_pub = Vec::with_capacity(n_steps);

        let mut cur = initial;
        for step in 1..=n_steps {
            let t = 5.0 * period_s * (step as f64 / n_steps as f64);
            cur = integrate(&g, &cur, 6, t);
            ts.push(t);
            alphas.push(
                published
                    .osculating_elements(t)
                    .unwrap()
                    .mean_latitude_argument_rad,
            );
            at_orekit.push(rtn(&orekit.propagate(t).unwrap(), &cur)[1] * 1.0e3);
            at_pub.push(rtn(&published.propagate(t).unwrap(), &cur)[1] * 1.0e3);
        }
        let max_abs = |xs: &[f64]| xs.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        let rms = |xs: &[f64]| (xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64).sqrt();
        // Remove the secular mean-motion drift line (shared by both term sets,
        // O(e^2 J2)) to isolate the short-period along-track oscillation.
        let detrend = |ys: &[f64]| -> Vec<f64> {
            let n = ys.len() as f64;
            let mt = ts.iter().sum::<f64>() / n;
            let my = ys.iter().sum::<f64>() / n;
            let num: f64 = ts.iter().zip(ys).map(|(t, y)| (t - mt) * (y - my)).sum();
            let den: f64 = ts.iter().map(|t| (t - mt) * (t - mt)).sum();
            let slope = num / den;
            let intercept = my - slope * mt;
            ts.iter()
                .zip(ys)
                .map(|(t, y)| y - (intercept + slope * t))
                .collect()
        };
        let max_at_orekit_m = max_abs(&at_orekit);
        let max_at_pub_m = max_abs(&at_pub);
        let rms_at_orekit_m = rms(&at_orekit);
        let rms_at_pub_m = rms(&at_pub);
        let per_or = detrend(&at_orekit);
        let per_pb = detrend(&at_pub);
        let cos1_signed = |ys: &[f64]| -> f64 {
            let sum: f64 = alphas
                .iter()
                .zip(ys)
                .map(|(&alpha, &y)| y * libm::cos(alpha))
                .sum();
            2.0 * sum / ys.len() as f64
        };
        let cos1_or_m = cos1_signed(&per_or);
        let cos1_pb_m = cos1_signed(&per_pb);
        println!(
            "EH 5-rev J2..J6 i={i_deg:4.1} deg: raw along-track max Orekit={max_at_orekit_m:.2} m Published={max_at_pub_m:.2} m (rms {rms_at_orekit_m:.2} vs {rms_at_pub_m:.2} m) | cos(alpha) Orekit={cos1_or_m:+.2} m Published={cos1_pb_m:+.2} m"
        );
        // Correcting `ly1` from -7.50 to -6 cuts raw peak/RMS along-track error
        // across all three inclinations and removes the ~28 m once-per-rev
        // `ey cos(alpha)` bias.
        assert!(
            max_at_pub_m < max_at_orekit_m - 20.0,
            "i={i_deg}: raw peak along-track Published {max_at_pub_m:.2} m vs Orekit {max_at_orekit_m:.2} m"
        );
        assert!(
            rms_at_pub_m < rms_at_orekit_m - 10.0,
            "i={i_deg}: raw RMS along-track Published {rms_at_pub_m:.2} m vs Orekit {rms_at_orekit_m:.2} m"
        );
        assert!(
            cos1_pb_m.abs() < cos1_or_m.abs()
                && ((cos1_pb_m - cos1_or_m).abs() - 28.0).abs() < 2.0,
            "i={i_deg}: cos(alpha) along-track Orekit {cos1_or_m:+.2} m vs Published {cos1_pb_m:+.2} m"
        );
    }

    // 2) Multi-day eccentricity-vector rotation (`rdpomp` J2^2 + `eps1` J2):
    //    pure J2 over 10 days (~145 revolutions) at i = 30, 50, 98 deg,
    //    comparing 1-revolution averaged mean eccentricity vectors so O(J2^2)
    //    short-period harmonics cancel out.
    let g_j2 = ZonalHarmonics {
        c30: 0.0,
        c40: 0.0,
        c50: 0.0,
        c60: 0.0,
        ..g
    };
    let avg_mean_rev = |start: &CartesianState, t_start: f64, period_s: f64| -> CircularElements {
        let n_rev = 16usize;
        let mut cur = *start;
        let (mut sa, mut sex, mut sey, mut si) = (0.0, 0.0, 0.0, 0.0);
        for k in 0..n_rev {
            let t = t_start + period_s * ((k as f64 + 0.5) / n_rev as f64);
            cur = integrate(&g_j2, &cur, 2, t);
            let m = eckstein_hechler_mean_elements_with_terms(
                &cur,
                &g_j2,
                opts,
                EcksteinHechlerTerms::Published,
            )
            .unwrap()
            .elements;
            sa += m.a_km;
            sex += m.ex;
            sey += m.ey;
            si += m.i_rad;
        }
        let inv = 1.0 / n_rev as f64;
        CircularElements {
            a_km: sa * inv,
            ex: sex * inv,
            ey: sey * inv,
            i_rad: si * inv,
            raan_rad: 0.5,
            mean_latitude_argument_rad: 0.0,
        }
    };
    for i_deg in [30.0_f64, 50.0, 98.0] {
        let initial_circ = CircularElements {
            a_km: 7078.137,
            ex: 0.002,
            ey: 0.0,
            i_rad: i_deg.to_radians(),
            raan_rad: 0.5,
            mean_latitude_argument_rad: 0.0,
        };
        let (p0, v0) = initial_circ.to_cartesian(g_j2.mu_km3_s2).unwrap();
        let initial = CartesianState::new(0.0, p0, v0);
        let mean_init = eckstein_hechler_mean_elements_with_terms(
            &initial,
            &g_j2,
            opts,
            EcksteinHechlerTerms::Published,
        )
        .unwrap()
        .elements;
        let q = g_j2.re_km / mean_init.a_km;
        let g2 = g_j2.c20 * q * q;
        let s1 = libm::sin(mean_init.i_rad);
        let s2 = s1 * s1;
        let a_m_d = 1.0 - 1.5 * g2 * (3.0 - 4.0 * s2)
            + 2.25 * g2 * g2 * (9.0 - 263.0 / 12.0 * s2 + 341.0 / 24.0 * s2 * s2);
        let a3 = mean_init.a_km * mean_init.a_km * mean_init.a_km;
        let n0 = (g_j2.mu_km3_s2 / a3).sqrt();
        let draconic_period_s = 2.0 * core::f64::consts::PI / (n0 * a_m_d);

        let mean0 = avg_mean_rev(&initial, 0.0, draconic_period_s);
        let t_span = 10.0 * 86_400.0;
        let state_10d = integrate(&g_j2, &initial, 2, t_span);
        let mean10 = avg_mean_rev(&state_10d, t_span, draconic_period_s);

        let orekit = EcksteinHechlerPropagator::from_mean_elements_with_terms(
            0.0,
            mean0,
            &g_j2,
            EcksteinHechlerTerms::Orekit,
        )
        .unwrap();
        let published = EcksteinHechlerPropagator::from_mean_elements_with_terms(
            0.0,
            mean0,
            &g_j2,
            EcksteinHechlerTerms::Published,
        )
        .unwrap();

        let avg_prop_e = |prop: &EcksteinHechlerPropagator| -> (f64, f64) {
            let n_rev = 16usize;
            let (mut sex, mut sey) = (0.0, 0.0);
            for k in 0..n_rev {
                let t = t_span + draconic_period_s * ((k as f64 + 0.5) / n_rev as f64 - 0.5);
                let osc = prop.osculating_elements(t).unwrap();
                sex += osc.ex;
                sey += osc.ey;
            }
            (sex / n_rev as f64, sey / n_rev as f64)
        };
        let (or_ex, or_ey) = avg_prop_e(&orekit);
        let (pb_ex, pb_ey) = avg_prop_e(&published);
        let (dex_or, dey_or) = (or_ex - mean10.ex, or_ey - mean10.ey);
        let (dex_pb, dey_pb) = (pb_ex - mean10.ex, pb_ey - mean10.ey);
        let err_or = (dex_or * dex_or + dey_or * dey_or).sqrt();
        let err_pb = (dex_pb * dex_pb + dey_pb * dey_pb).sqrt();
        println!(
            "EH 10-day J2 i={i_deg:4.1} deg: mean |de| Orekit={err_or:.3e} ({:.2} m radial) Published={err_pb:.3e} ({:.2} m radial)",
            err_or * mean0.a_km * 1.0e3,
            err_pb * mean0.a_km * 1.0e3,
        );
        assert!(
            err_pb < 0.2 * err_or,
            "i={i_deg} 10d J2: mean eccentricity error Published {err_pb:.3e} vs Orekit {err_or:.3e}"
        );
    }
}

/// The default terms against the integration of
/// [`theories_follow_numerical_integration_of_the_zonal_field`], over one day
/// at 48 epochs, for near-circular orbits all around the argument of perigee.
/// Together the orbits favour the default, 60.0 m RMS against 70.7 m. A single
/// orbit can favour either, and 64 of the 108 favour Orekit's terms, most by
/// little: both sets leave out the same terms of higher order, and an error in
/// the lower ones can cancel these for a day.
#[test]
fn default_eckstein_hechler_is_closer_to_integration_over_many_orbits() {
    let g = ZonalHarmonics::earth();
    let opts = MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT;
    let (mut better, mut orbits) = (0_usize, 0_u32);
    let mut all = [0.0_f64; 2];
    for (e, a, i_deg) in [0.001, 0.003, 0.005].into_iter().flat_map(|e| {
        [6878.137, 7178.137, 7578.137]
            .into_iter()
            .flat_map(move |a| [30.0, 50.0, 98.0].map(move |i| (e, a, i)))
    }) {
        for perigee in [0.0, 0.5, 1.0, 1.5] {
            let kep = KeplerianElements {
                a_km: a,
                e,
                i_rad: f64::to_radians(i_deg),
                arg_perigee_rad: perigee * std::f64::consts::PI,
                raan_rad: 1.3,
                mean_anomaly_rad: 2.1,
            };
            let (p, v) = kep.to_cartesian(g.mu_km3_s2).unwrap();
            let initial = CartesianState::new(0.0, p, v);
            let default = EcksteinHechlerPropagator::new(&initial, &g, opts).unwrap();
            let orekit = orekit_eckstein_hechler(&initial, &g, opts).unwrap();
            let mut squares = [0.0_f64; 2];
            let mut truth = initial;
            for step in 1..=48 {
                let t = 1_800.0 * f64::from(step);
                truth = integrate(&g, &truth, 6, t);
                for (sum, theory) in squares.iter_mut().zip([&default, &orekit]) {
                    *sum += (theory.propagate(t).unwrap().position_km - truth.position_km)
                        .norm_squared();
                }
            }
            orbits += 1;
            better += usize::from(squares[0] < squares[1]);
            all[0] += squares[0];
            all[1] += squares[1];
        }
    }
    let rms = all.map(|sum| 1e3 * (sum / (48.0 * f64::from(orbits))).sqrt());
    println!(
        "default {:.1} m, Orekit {:.1} m RMS; {better} of {orbits} orbits",
        rms[0], rms[1]
    );
    assert!(rms[0] < 61.0 && rms[1] > 70.0, "{rms:?} m");
}
