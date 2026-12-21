#![cfg(sidereon_repo_tests)]
//! Clohessy-Wiltshire state-transition matrix and propagation verification.
//!
//! Validates [`sidereon_core::astro::relative::cw_stm`] and
//! [`sidereon_core::astro::relative::cw_propagate`] against:
//! - 80-digit closed-form and matrix-exponential (`exp(dt * A)`) evaluations
//!   and direct `mpmath.odefun` integrations of the linearized Hill /
//!   Clohessy-Wiltshire differential equations (`fixtures/relative_frames/cw_mpmath.json`,
//!   written by `fixtures-generators/generate_cw_mpmath.py`);
//! - 900-digit evaluations for subnormal, cancellation, and overflowing-phase cases;
//! - orbital release and two-impulse rendezvous targeting scenarios verified
//!   against high-precision closed-form evaluation;
//! - exact dynamical invariants, matrix symmetries, chief-orbit geometries,
//!   and invalid/overflow edge cases.

use nalgebra::{Matrix3, Vector3};
use serde_json::Value;
use sidereon_core::astro::constants::{earth::WGS84_A_KM, MU_EARTH};
use sidereon_core::astro::covariance::{Mat6, RtnFrameError};
use sidereon_core::astro::relative::{
    absolute_from_relative, cw_propagate, cw_stm, mean_motion_circular, mean_motion_from_state,
    relative_state, rsw_to_inertial_rotation,
};
use sidereon_core::astro::state::CartesianState;

const FIXTURE: &str = include_str!("fixtures/relative_frames/cw_mpmath.json");

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("CW mpmath fixture JSON")
}

fn hex_f64(value: &Value) -> f64 {
    let text = value.as_str().expect("hex binary64 string");
    f64::from_bits(u64::from_str_radix(text, 16).expect("valid 64-bit hex"))
}

fn hex_vec3(value: &Value) -> [f64; 3] {
    let items = value.as_array().expect("3-element vector");
    assert_eq!(items.len(), 3);
    std::array::from_fn(|i| hex_f64(&items[i]))
}

fn hex_mat6(value: &Value) -> Mat6 {
    let rows = value.as_array().expect("6-row matrix");
    assert_eq!(rows.len(), 6);
    std::array::from_fn(|i| {
        let row = rows[i].as_array().expect("6-column row");
        assert_eq!(row.len(), 6);
        std::array::from_fn(|j| hex_f64(&row[j]))
    })
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    assert!(a.is_finite() && b.is_finite(), "non-finite: a={a}, b={b}");
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ordered = |v: f64| -> i64 {
        let bits = v.to_bits() as i64;
        if bits < 0 {
            i64::MIN - bits
        } else {
            bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}

#[test]
fn cw_stm_matches_80_digit_mpmath_and_expm() {
    let data = fixture();
    let cases = data["stm_cases"].as_array().expect("stm_cases array");
    assert!(cases.len() >= 40);

    let mut worst_ulp = 0_u64;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = hex_f64(&case["n"]);
        let dt = hex_f64(&case["dt"]);
        let expected = hex_mat6(&case["stm"]);
        let actual = cw_stm(n, dt).expect("valid CW STM");

        // Exact structural entries and algebraic symmetries.
        assert_eq!(actual[1][1].to_bits(), 1.0_f64.to_bits(), "{name}");
        for &(i, j) in &[
            (0, 1),
            (0, 2),
            (0, 5),
            (1, 2),
            (1, 5),
            (2, 0),
            (2, 1),
            (2, 3),
            (2, 4),
            (3, 1),
            (3, 2),
            (3, 5),
            (4, 1),
            (4, 2),
            (4, 5),
            (5, 0),
            (5, 1),
            (5, 3),
            (5, 4),
        ] {
            assert_eq!(
                actual[i][j].to_bits(),
                0.0_f64.to_bits(),
                "{name} [{i}][{j}]"
            );
        }
        assert_eq!(actual[2][5].to_bits(), actual[0][3].to_bits(), "{name}");
        assert_eq!(actual[1][3], -actual[0][4], "{name}");
        assert_eq!(actual[3][3].to_bits(), actual[2][2].to_bits(), "{name}");
        assert_eq!(actual[5][5].to_bits(), actual[2][2].to_bits(), "{name}");
        assert_eq!(actual[4][3], -actual[3][4], "{name}");

        for i in 0..6 {
            for j in 0..6 {
                let ulp = ulp_distance(actual[i][j], expected[i][j]);
                worst_ulp = worst_ulp.max(ulp);
                assert!(
                    ulp <= 1,
                    "{name} STM[{i}][{j}]: actual={:e} ({:#018x}), expected={:e} ({:#018x}), ulp={ulp}",
                    actual[i][j],
                    actual[i][j].to_bits(),
                    expected[i][j],
                    expected[i][j].to_bits()
                );
            }
        }
    }
    assert!(worst_ulp <= 1);
}

#[test]
fn cw_propagate_matches_80_digit_mpmath_and_ode_integration() {
    let data = fixture();
    let cases = data["propagate_cases"]
        .as_array()
        .expect("propagate_cases array");
    assert!(cases.len() >= 22);

    let mut ode_checked = 0_usize;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = hex_f64(&case["n"]);
        let dt = hex_f64(&case["dt"]);
        let r0 = hex_vec3(&case["r0"]);
        let v0 = hex_vec3(&case["v0"]);
        let exp_r = hex_vec3(&case["r"]);
        let exp_v = hex_vec3(&case["v"]);
        if !case["ode_max_rel_diff"].is_null() {
            ode_checked += 1;
        }

        let initial = CartesianState::new(125.5, r0, v0);
        let actual = cw_propagate(&initial, n, dt).expect("valid CW propagation");
        assert_eq!(
            actual.epoch_tdb_seconds.to_bits(),
            (125.5 + dt).to_bits(),
            "{name} epoch"
        );

        for (axis, (&a, &e)) in actual.position_array().iter().zip(exp_r.iter()).enumerate() {
            let ulp = ulp_distance(a, e);
            assert!(
                ulp <= 1,
                "{name} r[{axis}]: actual={a:e} ({:#018x}), expected={e:e} ({:#018x}), ulp={ulp}",
                a.to_bits(),
                e.to_bits()
            );
        }
        for (axis, (&a, &e)) in actual.velocity_array().iter().zip(exp_v.iter()).enumerate() {
            let ulp = ulp_distance(a, e);
            assert!(
                ulp <= 1,
                "{name} v[{axis}]: actual={a:e} ({:#018x}), expected={e:e} ({:#018x}), ulp={ulp}",
                a.to_bits(),
                e.to_bits()
            );
        }
    }
    assert!(ode_checked >= 17);
}

#[test]
fn cw_propagate_extreme_cases_match_900_digit_mpmath_bits() {
    let data = fixture();
    let cases = data["extreme_cases"]
        .as_array()
        .expect("extreme_cases array");
    assert_eq!(cases.len(), 12);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let n = hex_f64(&case["n"]);
        let dt = hex_f64(&case["dt"]);
        let r0 = hex_vec3(&case["r0"]);
        let v0 = hex_vec3(&case["v0"]);
        let exp_r = hex_vec3(&case["r"]);
        let exp_v = hex_vec3(&case["v"]);

        let initial = CartesianState::new(0.0, r0, v0);
        let actual = cw_propagate(&initial, n, dt).expect("valid extreme CW propagation");

        for (axis, (&a, &e)) in actual.position_array().iter().zip(exp_r.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{name} r[{axis}]: actual={a:e} ({:#018x}), expected={e:e} ({:#018x})",
                a.to_bits(),
                e.to_bits()
            );
        }
        for (axis, (&a, &e)) in actual.velocity_array().iter().zip(exp_v.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{name} v[{axis}]: actual={a:e} ({:#018x}), expected={e:e} ({:#018x})",
                a.to_bits(),
                e.to_bits()
            );
        }
    }
}

#[test]
fn cw_590km_leo_release_matches_high_precision() {
    // 590 km circular LEO spacecraft release with initial relative velocity
    // (-0.1, -0.04, -0.02) m/s in (radial, along-track, cross-track), checked
    // at 5 min and 20 min against 80-digit closed-form and ODE integration
    // values in cw_mpmath.json.
    let data = fixture();
    let cases = data["propagate_cases"]
        .as_array()
        .expect("propagate_cases array");
    let find_case = |target: &str| {
        cases
            .iter()
            .find(|c| c["name"].as_str() == Some(target))
            .unwrap_or_else(|| panic!("missing fixture case {target}"))
    };

    let radius_km = WGS84_A_KM + 590.0;
    let n = mean_motion_circular(radius_km).expect("590 km circular mean motion");
    let initial = CartesianState::new(0.0, [0.0, 0.0, 0.0], [-0.0001, -0.00004, -0.00002]);

    for (dt, fixture_name) in [
        (300.0, "leo_590km_release_5min"),
        (1200.0, "leo_590km_release_20min"),
    ] {
        let case = find_case(fixture_name);
        let exp_r = hex_vec3(&case["r"]);
        let exp_v = hex_vec3(&case["v"]);
        let actual = cw_propagate(&initial, n, dt).expect("valid release state");
        for (axis, (&a, &e)) in actual.position_array().iter().zip(exp_r.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "{fixture_name} r[{axis}]");
        }
        for (axis, (&a, &e)) in actual.velocity_array().iter().zip(exp_v.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "{fixture_name} v[{axis}]");
        }
    }
}

#[test]
fn cw_two_impulse_rendezvous_targeting() {
    // 300 km circular target orbit, 8-hour two-impulse Clohessy-Wiltshire
    // rendezvous targeting: delta_v0+ = -Phi_rv^-1 Phi_rr delta_r0
    // (H. D. Curtis, "Orbital Mechanics for Engineering Students", 2020,
    // two-impulse Clohessy-Wiltshire rendezvous targeting).
    let radius_km = WGS84_A_KM + 300.0;
    let n = mean_motion_circular(radius_km).expect("300 km circular mean motion");
    let dt = 8.0 * 3600.0;
    let stm = cw_stm(n, dt).expect("8 h CW STM");

    let phi_rr = Matrix3::from_fn(|i, j| stm[i][j]);
    let phi_rv = Matrix3::from_fn(|i, j| stm[i][j + 3]);
    let r0 = Vector3::new(12.5, -45.0, 3.2);
    let v0_plus = -phi_rv.try_inverse().expect("invertible Phi_rv at 8 h") * (phi_rr * r0);

    let departure = CartesianState::new(0.0, [r0.x, r0.y, r0.z], [v0_plus.x, v0_plus.y, v0_plus.z]);
    let arrival = cw_propagate(&departure, n, dt).expect("rendezvous arrival");
    for (axis, &coord) in arrival.position_array().iter().enumerate() {
        assert!(
            coord.abs() < 1.0e-11,
            "rendezvous miss on axis {axis}: {coord:e} km"
        );
    }
}

#[test]
fn cw_dynamical_invariants_and_symmetries() {
    let n = mean_motion_circular(WGS84_A_KM + 500.0).expect("500 km mean motion");
    let period = 2.0 * std::f64::consts::PI / n;
    let initial = CartesianState::new(0.0, [1.8, -3.4, 2.1], [0.0007, -0.0019, 0.0004]);

    let x0 = initial.position_km.x;
    let z0 = initial.position_km.z;
    let vx0 = initial.velocity_km_s.x;
    let vy0 = initial.velocity_km_s.y;
    let vz0 = initial.velocity_km_s.z;

    let c_momentum = vy0 + 2.0 * n * x0;
    let u0 = 2.0 * vy0 + 3.0 * n * x0;
    let c_ecc = vx0 * vx0 + u0 * u0;
    let c_z_energy = vz0 * vz0 + (n * z0) * (n * z0);

    // Time-reversal signature S = diag(1, -1, 1, -1, 1, -1): S Phi(t) S = Phi(-t).
    let sig = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    for &dt in &[1.0e-5, 17.5, 0.37 * period, 2.8 * period, -1.3 * period] {
        let phi = cw_stm(n, dt).expect("Phi(dt)");
        let phi_neg = cw_stm(n, -dt).expect("Phi(-dt)");
        assert!((det6(&phi) - 1.0).abs() < 1.0e-12, "det(Phi) at dt={dt}");

        for i in 0..6 {
            for j in 0..6 {
                let reflected = sig[i] * phi[i][j] * sig[j];
                assert!(
                    (reflected - phi_neg[i][j]).abs() <= 1.0e-13 * (1.0 + phi_neg[i][j].abs()),
                    "time reversal at dt={dt} [{i}][{j}]"
                );
            }
        }

        // Propagated state matches STM columns on unit states and conserves all three integrals.
        let out = cw_propagate(&initial, n, dt).expect("propagated state");
        let x = out.position_km.x;
        let z = out.position_km.z;
        let vx = out.velocity_km_s.x;
        let vy = out.velocity_km_s.y;
        let vz = out.velocity_km_s.z;

        let u = 2.0 * vy + 3.0 * n * x;
        assert!((vy + 2.0 * n * x - c_momentum).abs() < 1.0e-14);
        assert!((vx * vx + u * u - c_ecc).abs() < 1.0e-17);
        assert!((vz * vz + (n * z) * (n * z) - c_z_energy).abs() < 1.0e-17);
    }

    // Column consistency: cw_propagate on each unit basis state matches cw_stm.
    let dt = 612.25;
    let stm = cw_stm(n, dt).expect("STM");
    for j in 0..6 {
        let mut basis = [0.0_f64; 6];
        basis[j] = 1.0;
        let unit = CartesianState::new(
            0.0,
            [basis[0], basis[1], basis[2]],
            [basis[3], basis[4], basis[5]],
        );
        let col = cw_propagate(&unit, n, dt).expect("basis propagation");
        let vec = [
            col.position_km.x,
            col.position_km.y,
            col.position_km.z,
            col.velocity_km_s.x,
            col.velocity_km_s.y,
            col.velocity_km_s.z,
        ];
        for i in 0..6 {
            assert_eq!(
                vec[i].to_bits(),
                stm[i][j].to_bits(),
                "basis column mismatch at [{i}][{j}]"
            );
        }
    }
}

#[test]
fn chief_orbit_geometries_and_edge_cases() {
    let r = WGS84_A_KM + 600.0;
    let v_circ = (MU_EARTH / r).sqrt();
    let v_escape = (2.0 * MU_EARTH / r).sqrt();

    // Circular equatorial prograde, equatorial retrograde, polar, inclined retrograde.
    let circular_chiefs = [
        ("equatorial_prograde", [r, 0.0, 0.0], [0.0, v_circ, 0.0]),
        ("equatorial_retrograde", [r, 0.0, 0.0], [0.0, -v_circ, 0.0]),
        ("polar", [r, 0.0, 0.0], [0.0, 0.0, v_circ]),
        (
            "inclined_retrograde",
            [r, 0.0, 0.0],
            [0.0, -0.5 * v_circ, 0.5 * 3.0_f64.sqrt() * v_circ],
        ),
    ];

    for (name, pos, vel) in circular_chiefs {
        let chief = CartesianState::new(0.0, pos, vel);
        let rot = rsw_to_inertial_rotation(&chief).expect(name);
        let n_from_state = mean_motion_from_state(&chief).expect(name);
        let n_circ = mean_motion_circular(r).expect(name);
        assert!(
            (n_from_state - n_circ).abs() < 1.0e-12,
            "{name}: mean motion mismatch"
        );
        assert!((det3(&rot) - 1.0).abs() < 1.0e-12, "{name}: det != 1");

        let rel0 =
            CartesianState::new(0.0, [0.2, -0.5, 0.1], [1.0e-5, -2.0 * n_circ * 0.2, 5.0e-6]);
        let deputy = absolute_from_relative(&chief, &rel0).expect(name);
        let back = relative_state(&chief, &deputy).expect(name);
        for axis in 0..3 {
            assert!((back.position_array()[axis] - rel0.position_array()[axis]).abs() < 1.0e-9);
            assert!((back.velocity_array()[axis] - rel0.velocity_array()[axis]).abs() < 1.0e-12);
        }
        let propagated = cw_propagate(&back, n_from_state, 600.0).expect(name);
        assert!(propagated.position_array().iter().all(|c| c.is_finite()));
        assert!(propagated.velocity_array().iter().all(|c| c.is_finite()));
    }

    // Parabolic and hyperbolic chiefs are rejected by mean_motion_from_state.
    let parabolic = CartesianState::new(0.0, [r, 0.0, 0.0], [0.0, v_escape, 0.0]);
    assert!(matches!(
        mean_motion_from_state(&parabolic),
        Err(RtnFrameError::InvalidInput {
            field: "semi_major_axis",
            ..
        })
    ));
    let hyperbolic = CartesianState::new(0.0, [r, 0.0, 0.0], [0.0, 1.25 * v_escape, 0.0]);
    assert!(matches!(
        mean_motion_from_state(&hyperbolic),
        Err(RtnFrameError::InvalidInput {
            field: "semi_major_axis",
            ..
        })
    ));

    // Negative zero and invalid inputs to cw_stm and cw_propagate.
    assert!(matches!(
        cw_stm(-0.0, 1.0),
        Err(RtnFrameError::InvalidInput { field: "n", .. })
    ));
    assert!(matches!(
        cw_stm(-1.0e-3, 1.0),
        Err(RtnFrameError::InvalidInput { field: "n", .. })
    ));
    assert!(matches!(
        cw_stm(f64::INFINITY, 1.0),
        Err(RtnFrameError::InvalidInput { field: "n", .. })
    ));
    assert!(matches!(
        cw_stm(1.0e-3, f64::NAN),
        Err(RtnFrameError::InvalidInput { field: "dt", .. })
    ));
    assert!(matches!(
        cw_stm(1.0e-3, f64::NEG_INFINITY),
        Err(RtnFrameError::InvalidInput { field: "dt", .. })
    ));

    // Zero relative state and pure along-track state stay exact even at f64::MAX phase.
    let zero_state = CartesianState::new(0.0, [0.0; 3], [0.0; 3]);
    let zero_out = cw_propagate(&zero_state, f64::MAX, f64::MAX).expect("zero state stays zero");
    assert_eq!(zero_out.position_array(), [0.0; 3]);
    assert_eq!(zero_out.velocity_array(), [0.0; 3]);

    let along_track = CartesianState::new(0.0, [0.0, -42.5, 0.0], [0.0; 3]);
    let along_out =
        cw_propagate(&along_track, f64::MAX, -f64::MAX).expect("along-track offset stays constant");
    assert_eq!(along_out.position_array(), [0.0, -42.5, 0.0]);
    assert_eq!(along_out.velocity_array(), [0.0; 3]);

    // Negative zero dt returns exact identity / unchanged state.
    let stm_neg_zero = cw_stm(1.0e-3, -0.0).expect("STM at -0.0");
    for i in 0..6 {
        for j in 0..6 {
            assert_eq!(stm_neg_zero[i][j], if i == j { 1.0 } else { 0.0 });
        }
    }

    // Velocity overflow returns typed error rather than Inf/NaN.
    let huge_z = CartesianState::new(0.0, [0.0, 0.0, f64::MAX], [0.0; 3]);
    assert!(matches!(
        cw_propagate(&huge_z, 10.0, 0.1),
        Err(RtnFrameError::InvalidInput {
            field: "relative.velocity",
            ..
        })
    ));

    // Non-finite velocity input returns typed error.
    let bad_vel = CartesianState::new(0.0, [0.0; 3], [0.0, f64::NEG_INFINITY, 0.0]);
    assert!(matches!(
        cw_propagate(&bad_vel, 1.0e-3, 10.0),
        Err(RtnFrameError::InvalidInput {
            field: "rel.velocity",
            ..
        })
    ));
}

fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn det6(m: &Mat6) -> f64 {
    let mut a = *m;
    let mut det = 1.0_f64;
    for col in 0..6 {
        let mut pivot = col;
        for row in (col + 1)..6 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if pivot != col {
            a.swap(pivot, col);
            det = -det;
        }
        let diag = a[col][col];
        det *= diag;
        if diag == 0.0 {
            return 0.0;
        }
        for row in (col + 1)..6 {
            let factor = a[row][col] / diag;
            for k in (col + 1)..6 {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    det
}
