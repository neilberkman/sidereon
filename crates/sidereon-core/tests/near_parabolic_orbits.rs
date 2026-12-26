#![cfg(sidereon_repo_tests)]
//! Two-body motion on nearly parabolic ellipses (`e` of 0.985 to 0.996, periods
//! of 18,000 to 44,000 years) against 60-digit references.
//!
//! The orbits are three objects of the MPCORB catalogue at 2026-06-09, carried
//! to 2029-07-10, a century and half a period away in both directions.

use std::f64::consts::{PI, TAU};

use serde_json::Value;
use sidereon_core::astro::constants::astro::GM_SUN_KM3_S2;
use sidereon_core::astro::math::vec3::norm3;
use sidereon_core::astro::spk::{
    evaluate_type15_state, evaluate_type17_state, evaluate_type5_state, DafByteOrder, SpkError,
    SpkSegmentDescriptor, SpkStateVector,
};
use sidereon_core::astro::{
    coe2rv, eccentric_to_mean, eccentric_to_true, mean_to_eccentric, mean_to_true,
    propagate_kepler, rv2coe, true_to_eccentric, true_to_mean, ClassicalElements,
};

type State = [f64; 6];

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "fixtures/astrodynamics/near_parabolic_orbits.json"
    ))
    .expect("near-parabolic orbit fixture")
}

fn number(value: &Value) -> f64 {
    let hex = value.as_str().expect("binary64 hex string");
    f64::from_bits(u64::from_str_radix(hex, 16).expect("valid hex"))
}

fn numbers<const N: usize>(value: &Value) -> [f64; N] {
    let values: Vec<f64> = value.as_array().unwrap().iter().map(number).collect();
    values.try_into().expect("array length")
}

fn elements(object: &Value) -> ClassicalElements {
    let field = |name: &str| number(&object[name]);
    let mut coe = ClassicalElements::new(
        field("p_km"),
        field("ecc"),
        field("incl"),
        field("raan"),
        field("argp"),
        field("nu"),
    );
    coe.a = field("a_km");
    coe
}

fn assert_state(name: &str, got: State, want: State, tolerance: f64) {
    for part in [0..3, 3..6] {
        let size = norm3([want[part.start], want[part.start + 1], want[part.start + 2]]);
        for i in part {
            let error = (got[i] - want[i]).abs() / size;
            assert!(
                error <= tolerance,
                "{name} [{i}]: {:e} is not {:e}, relative error {error:e}",
                got[i],
                want[i]
            );
        }
    }
}

fn assert_angle(name: &str, got: f64, want: f64) {
    let error = (got - want).abs();
    let error = error.min((error - TAU).abs());
    // One unit in the last place.
    let tolerance = f64::EPSILON * want.abs();
    assert!(error <= tolerance, "{name}: {got:e} is not {want:e}");
}

fn segment(data_type: i32, words: &[f64], dt: f64) -> (Vec<u8>, SpkSegmentDescriptor) {
    let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let descriptor = SpkSegmentDescriptor {
        name: format!("TYPE {data_type}"),
        start_et: dt.min(0.0),
        stop_et: dt.max(0.0),
        target: 1000,
        center: 10,
        frame: 1,
        data_type,
        start_address: 1,
        end_address: words.len() as i32,
    };
    (bytes, descriptor)
}

fn flat(state: SpkStateVector) -> State {
    let ([x, y, z], [u, v, w]) = (state.position_km, state.velocity_km_s);
    [x, y, z, u, v, w]
}

#[test]
fn anomalies_match_the_reference() {
    for object in fixture()["objects"].as_array().unwrap() {
        let ecc = number(&object["ecc"]);
        for row in object["anomalies"].as_array().unwrap() {
            let field = |name: &str| number(&row[name]);
            let (mean, eccentric, nu) = (field("mean"), field("eccentric"), field("true"));
            let name = format!("{} at M = {mean:e}", object["designation"]);
            for (got, want) in [
                (mean_to_eccentric(mean, ecc), "eccentric"),
                (mean_to_true(mean, ecc), "true"),
                (eccentric_to_true(eccentric, ecc), "true_of_eccentric"),
                (eccentric_to_mean(eccentric, ecc), "mean_of_eccentric"),
                (true_to_eccentric(nu, ecc), "eccentric_of_true"),
                (true_to_mean(nu, ecc), "mean_of_true"),
            ] {
                assert_angle(&format!("{name}, {want}"), got.unwrap(), field(want));
            }
        }
    }
}

#[test]
fn propagated_elements_match_the_reference() {
    let data = fixture();
    let mu = number(&data["mu_km3_s2"]);
    assert_eq!(mu.to_bits(), GM_SUN_KM3_S2.to_bits());
    for object in data["objects"].as_array().unwrap() {
        let start = elements(object);
        for row in object["elements"].as_array().unwrap() {
            let dt = number(&row["dt_s"]);
            let name = format!("{} after {dt:e} s", object["designation"]);
            let end = propagate_kepler(&start, mu, dt).unwrap();
            assert_angle(&name, end.nu, number(&row["nu"]));
            let (r, v) = coe2rv(&end, mu).unwrap();
            let got = [r[0], r[1], r[2], v[0], v[1], v[2]];
            assert_state(&name, got, numbers(&row["state"]), 1.0e-11);
            let back = rv2coe(r, v, mu).unwrap();
            assert!((back.ecc - start.ecc).abs() <= 1.0e-13, "{name}: {back:?}");
        }
    }
}

#[test]
fn spk_two_body_segments_match_the_reference() {
    let data = fixture();
    let mu = number(&data["mu_km3_s2"]);
    let order = DafByteOrder::LittleEndian;
    for object in data["objects"].as_array().unwrap() {
        let state: State = numbers(&object["state"]);
        for row in object["states"].as_array().unwrap() {
            let dt = number(&row["dt_s"]);
            let name = format!("type 5 {} after {dt:e} s", object["designation"]);
            let mut words = state.to_vec();
            words.extend([0.0, mu, 1.0]);
            let (bytes, descriptor) = segment(5, &words, dt);
            let got = evaluate_type5_state(&bytes, order, &descriptor, dt).unwrap();
            assert_state(&name, flat(got), numbers(&row["state"]), 1.0e-11);
        }
        let pole: [f64; 3] = numbers(&object["orbit_pole"]);
        let axis: [f64; 3] = numbers(&object["periapsis_axis"]);
        for row in object["periapsis"].as_array().unwrap() {
            let dt = number(&row["dt_s"]);
            let name = format!("type 15 {} after {dt:e} s", object["designation"]);
            let mut words = vec![0.0];
            words.extend(pole);
            words.extend(axis);
            words.extend([number(&object["p_km"]), number(&object["ecc"])]);
            // J2 of zero, so the orbit stays a conic.
            words.extend([3.0, 0.0, 0.0, 1.0, mu, 0.0, 695_700.0]);
            let (bytes, descriptor) = segment(15, &words, dt);
            let got = evaluate_type15_state(&bytes, order, &descriptor, dt).unwrap();
            assert_state(&name, flat(got), numbers(&row["state"]), 1.0e-11);
        }
    }
}

/// SPICE limits type 17 to eccentricities of 0.9.
#[test]
fn spk_equinoctial_segments_refuse_the_orbits() {
    for object in fixture()["objects"].as_array().unwrap() {
        let ecc = number(&object["ecc"]);
        let words = [
            0.0,
            number(&object["a_km"]),
            0.6 * ecc,
            0.8 * ecc,
            0.1,
            0.2,
            0.3,
            0.0,
            1.0e-12,
            0.0,
            0.0,
            PI / 2.0,
        ];
        let (bytes, descriptor) = segment(17, &words, 1.0);
        let got = evaluate_type17_state(&bytes, DafByteOrder::LittleEndian, &descriptor, 0.5);
        assert!(
            matches!(
                got,
                Err(SpkError::InvalidDoubleField {
                    field: "type-17 eccentricity",
                    ..
                })
            ),
            "{got:?}"
        );
    }
}

/// Around the three orbits and closer to `e = 1`, every step gives a finite
/// state, and the way back returns to the start.
#[test]
fn every_step_of_a_nearly_parabolic_ellipse_is_finite() {
    let data = fixture();
    let mu = number(&data["mu_km3_s2"]);
    for object in data["objects"].as_array().unwrap() {
        let base = elements(object);
        for w in [1.0e-1, 1.5e-2, 4.0e-3, 1.0e-4, 1.0e-6, 2.0e-8] {
            let mut start = base;
            start.ecc = 1.0 - w;
            start.a = start.p / (w * (2.0 - w));
            let period = TAU * start.a * (start.a / mu).sqrt();
            for k in 0..64 {
                start.nu = mean_to_true(TAU * f64::from(k) / 64.0 - PI, start.ecc).unwrap();
                for turns in [1.0e-9, 1.0e-4, 0.013, 0.31, 0.5, 0.97, 3.3] {
                    let dt = turns * period;
                    if dt > 1.0e15 {
                        continue;
                    }
                    let name = format!("w {w:e}, k {k}, {turns} turns");
                    let end = propagate_kepler(&start, mu, dt)
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let (r, v) = coe2rv(&end, mu).unwrap();
                    assert!(r.iter().chain(&v).all(|x| x.is_finite()), "{name}");
                    let back = propagate_kepler(&end, mu, -dt).unwrap();
                    let mean = |nu: f64| true_to_mean(nu, start.ecc).unwrap();
                    let error = (mean(back.nu) - mean(start.nu)).rem_euclid(TAU);
                    let error = error.min(TAU - error);
                    // The mean anomaly of the sweep is rounded at each of the
                    // two steps, and near apoapsis by the true anomaly, whose
                    // last place is sqrt((1 + e)^3 / w) times wider in E.
                    let bound = 1.0e-15 * (4.0 + TAU * turns + 8.0 / w.sqrt() / w.sqrt());
                    assert!(error <= bound, "{name}: {error:e} beyond {bound:e}");
                }
            }
        }
    }
}
