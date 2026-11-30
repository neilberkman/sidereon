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
    brouwer_lyddane_osculating_elements_with_orekit_terms, eckstein_hechler_mean_elements,
    eckstein_hechler_osculating_elements, AnalyticPropagationError, AnalyticTheory,
    BrouwerLyddanePropagator, CircularElements, EcksteinHechlerPropagator, KeplerianElements,
    MeanConversionOptions, ZonalHarmonics,
};
use sidereon_core::astro::propagator::api::IntegratorOptions;
use sidereon_core::astro::propagator::{
    ForceModelComponents, ForceModelKind, IntegratorKind, StatePropagator,
};
use sidereon_core::astro::state::CartesianState;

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
fn eckstein_hechler_matches_orekit() {
    let fx = fixture();
    let g = gravity(&fx);
    for case in fx["eckstein_hechler"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let initial = initial_state(&case["initial"]);
        let opts = options(case);
        let mean = eckstein_hechler_mean_elements(&initial, &g, opts).unwrap();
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
        let prop = EcksteinHechlerPropagator::new(&initial, &g, opts).unwrap();
        for sample in case["samples"].as_array().unwrap() {
            let dt = f(&sample["dt_s"]);
            eh_sample(&prop, sample, &format!("{name} from initial at {dt} s"));
        }
        eh_from_mean(&case["from_mean"], &g, name);
    }
}

fn eh_from_mean(case: &Value, g: &ZonalHarmonics, context: &str) {
    let mean = circular(&case["mean"]);
    let prop = EcksteinHechlerPropagator::from_mean_elements(0.0, mean, g).unwrap();
    assert_circular_eq(prop.mean_elements(), mean, context);
    for sample in case["samples"].as_array().unwrap() {
        let dt = f(&sample["dt_s"]);
        let context = format!("{context} from mean at {dt} s");
        eh_sample(&prop, sample, &context);
        if dt == 0.0 {
            assert_circular_eq(
                eckstein_hechler_osculating_elements(&mean, g).unwrap(),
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
    let prop =
        EcksteinHechlerPropagator::from_mean_elements(0.0, circular(&case["mean"]), &g).unwrap();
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
                EcksteinHechlerPropagator::new(&initial, &g, opts).map(|_| ()),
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
/// integration (Dormand-Prince 5(4), tolerances 1e-12 km and 1e-13, steps of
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
    // terms, so the mean semi-major axis it recovers is off by the omitted
    // J2^2 and J4 short-period amplitudes, about 1e-6 relative in LEO; the
    // mean motion error 1.5e-6 n then drifts 1 to 3 km along-track per day.
    // Its radial and cross-track errors stay below 200 m and 100 m.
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
        let eh_prop = EcksteinHechlerPropagator::new(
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
