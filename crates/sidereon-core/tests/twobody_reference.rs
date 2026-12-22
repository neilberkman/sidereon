//! Two-body reference, high-precision, and edge-case verification suite.
//!
//! - Cross-verification against Orekit 13.1.10 / Hipparchus 4.0.3 covering
//!   `KeplerianAnomalyUtility`, `KeplerianOrbit`, `CircularOrbit`,
//!   `EquinoctialOrbit`, and `EquinoctialLongitudeArgumentUtility`.
//! - 80-digit `mpmath` checks across all conic regimes (circular, elliptic,
//!   parabolic Barker, hyperbolic, retrograde equinoctial `I = -1`, modified
//!   equinoctial elements) up to the limits of the supported input range:
//!   eccentricities up to `1e6`, angles up to `1e9` rad, open-orbit mean
//!   anomalies up to `1e24`, open-orbit radii up to `1e9` times the semi-latus
//!   rectum, and lengths, speeds, and `mu` at both ends of their ranges.
//! - Edge-case, range-boundary, and typed-error checks ensuring every input
//!   yields either an accurate finite value or the expected typed error.

use core::f64::consts::{PI, TAU};

use serde_json::Value;
use sidereon_core::astro::{
    coe2eq, coe2mee, coe2rv, eccentric_to_mean, eccentric_to_true, eq2coe, eq2mee, eq2rv,
    mean_to_eccentric, mean_to_true, mee2coe, mee2eq, mee2rv, propagate_kepler, rv2coe, rv2eq,
    rv2mee, solve_kepler, true_to_eccentric, true_to_mean, AnomalyError, ClassicalElements,
    ElementsError, EquinoctialElements, EquinoctialError, ModifiedEquinoctialElements, OrbitType,
    RetrogradeFactor,
};

fn hex_f64(v: &Value) -> f64 {
    let s = v.as_str().expect("hex f64 string");
    f64::from_bits(u64::from_str_radix(s, 16).expect("valid 16-char hex"))
}

fn hex_vec3(v: &Value) -> [f64; 3] {
    let arr = v.as_array().expect("vec3 array");
    [hex_f64(&arr[0]), hex_f64(&arr[1]), hex_f64(&arr[2])]
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let norm = |x: f64| -> f64 {
        if x.abs() <= 1.0e4 {
            x % TAU
        } else {
            let (s, c) = libm::sincos(x);
            libm::atan2(s, c)
        }
    };
    let mut d = (norm(a) - norm(b)) % TAU;
    if d > PI {
        d -= TAU;
    } else if d < -PI {
        d += TAU;
    }
    d.abs()
}

fn assert_rel_or_abs(label: &str, got: f64, want: f64, rel_tol: f64, abs_tol: f64) {
    let diff = (got - want).abs();
    let limit = abs_tol.max(rel_tol * want.abs());
    assert!(
        diff <= limit,
        "{label}: got {got:.17e}, want {want:.17e}, diff {diff:.3e} > limit {limit:.3e}"
    );
}

fn assert_angle_close(label: &str, got: f64, want: f64, tol: f64) {
    let d = angle_diff(got, want);
    assert!(
        d <= tol,
        "{label}: got {got:.17e}, want {want:.17e}, angle diff {d:.3e} > {tol:.3e}"
    );
}

fn assert_vec_close(label: &str, got: [f64; 3], want: [f64; 3], rel_tol: f64, abs_tol: f64) {
    let norm = (want[0] * want[0] + want[1] * want[1] + want[2] * want[2]).sqrt();
    let limit = abs_tol.max(rel_tol * norm);
    for i in 0..3 {
        let diff = (got[i] - want[i]).abs();
        assert!(
            diff <= limit,
            "{label}[{i}]: got {:.17e}, want {:.17e}, diff {diff:.3e} > limit {limit:.3e}",
            got[i],
            want[i]
        );
    }
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    assert!(a.is_finite() && b.is_finite(), "non-finite ulp comparison");
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let to_ordered = |x: f64| -> i64 {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            i64::MIN - bits
        } else {
            bits
        }
    };
    to_ordered(a).abs_diff(to_ordered(b))
}

fn assert_ulps(label: &str, got: f64, want: f64, max_ulps: u64) {
    let d = ulp_distance(got, want);
    assert!(
        d <= max_ulps,
        "{label}: got {got:.17e} ({:#018x}), want {want:.17e} ({:#018x}), {d} ULPs > {max_ulps}",
        got.to_bits(),
        want.to_bits()
    );
}

fn orekit_fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/astrodynamics/twobody_orekit.json"))
        .expect("valid twobody_orekit.json")
}

fn mpmath_fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/astrodynamics/twobody_mpmath.json"))
        .expect("valid twobody_mpmath.json")
}

// ===========================================================================
// 1. Orekit 13.1.10 / Hipparchus 4.0.3 cross-verification tests
// ===========================================================================

#[test]
fn elliptic_anomalies_match_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["elliptic_anomalies"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e = hex_f64(&row["e"]);
        let ang = hex_f64(&row["angle"]);
        let sol = solve_kepler(ang, e).expect("elliptic solve_kepler");
        if e == 0.0 {
            assert_eq!(sol.iterations, 0);
        } else {
            assert!(sol.iterations >= 1);
        }
        // Orekit subtracts binary64 2*pi in wrap_centered (losing ~2.45e-16
        // magnified by 1/(1-e) near 2*pi) and evaluates sqrt(1 - e*e) in
        // ellipticTrueToEccentric (losing up to ~3.5e-10 rad at e = 1 - 1e-8).
        let near_parab = e > 0.99;
        let tol_me = if near_parab { 1.0e-11 } else { 1.0e-13 };
        let tol_mv = if near_parab { 5.0e-10 } else { 1.0e-13 };
        let tol_ve = if near_parab { 5.0e-10 } else { 1.0e-13 };
        let tol_em = 1.0e-14;

        assert_angle_close(
            &format!("ell[{idx}] solve_kepler"),
            sol.anomaly,
            hex_f64(&row["m_to_e"]),
            tol_me,
        );
        assert_angle_close(
            &format!("ell[{idx}] mean_to_eccentric"),
            mean_to_eccentric(ang, e).unwrap(),
            hex_f64(&row["m_to_e"]),
            tol_me,
        );
        assert_angle_close(
            &format!("ell[{idx}] mean_to_true"),
            mean_to_true(ang, e).unwrap(),
            hex_f64(&row["m_to_v"]),
            tol_mv,
        );
        assert_angle_close(
            &format!("ell[{idx}] eccentric_to_mean"),
            eccentric_to_mean(ang, e).unwrap(),
            hex_f64(&row["e_to_m"]),
            tol_em,
        );
        assert_angle_close(
            &format!("ell[{idx}] eccentric_to_true"),
            eccentric_to_true(ang, e).unwrap(),
            hex_f64(&row["e_to_v"]),
            if near_parab { 1.0e-13 } else { 1.0e-14 },
        );
        assert_angle_close(
            &format!("ell[{idx}] true_to_eccentric"),
            true_to_eccentric(ang, e).unwrap(),
            hex_f64(&row["v_to_e"]),
            tol_ve,
        );
        assert_angle_close(
            &format!("ell[{idx}] true_to_mean"),
            true_to_mean(ang, e).unwrap(),
            hex_f64(&row["v_to_m"]),
            tol_ve,
        );
    }
}

#[test]
fn hyperbolic_anomalies_match_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["hyperbolic_mean"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e = hex_f64(&row["e"]);
        let m = hex_f64(&row["m"]);
        // Near-parabolic e = 1 + 1e-6 has condition number ~1/(e-1) in Orekit's 1 - 1/e.
        let tol = if e < 1.001 { 1.0e-11 } else { 1.0e-13 };
        assert_rel_or_abs(
            &format!("hyp_mean[{idx}] mean_to_eccentric"),
            mean_to_eccentric(m, e).unwrap(),
            hex_f64(&row["h"]),
            tol,
            1.0e-14,
        );
        assert_angle_close(
            &format!("hyp_mean[{idx}] mean_to_true"),
            mean_to_true(m, e).unwrap(),
            hex_f64(&row["nu"]),
            tol,
        );
    }
    for (idx, row) in data["hyperbolic_eccentric"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e = hex_f64(&row["e"]);
        let h = hex_f64(&row["h"]);
        // Orekit evaluates plain e*sinh(H) - H, which cancels for small |H| near e=1.
        let tol_m = if e < 1.001 && h.abs() < 1.0e-3 {
            1.0e-10
        } else {
            1.0e-14
        };
        assert_rel_or_abs(
            &format!("hyp_ecc[{idx}] eccentric_to_mean"),
            eccentric_to_mean(h, e).unwrap(),
            hex_f64(&row["m"]),
            tol_m,
            1.0e-15,
        );
        assert_angle_close(
            &format!("hyp_ecc[{idx}] eccentric_to_true"),
            eccentric_to_true(h, e).unwrap(),
            hex_f64(&row["nu"]),
            1.0e-14,
        );
    }
    for (idx, row) in data["hyperbolic_true"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e = hex_f64(&row["e"]);
        let nu = hex_f64(&row["nu"]);
        // Orekit evaluates sqrt(e*e - 1), which loses precision near e = 1.
        let tol = if e < 1.001 { 1.0e-10 } else { 1.0e-12 };
        assert_rel_or_abs(
            &format!("hyp_true[{idx}] true_to_eccentric"),
            true_to_eccentric(nu, e).unwrap(),
            hex_f64(&row["h"]),
            tol,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("hyp_true[{idx}] true_to_mean"),
            true_to_mean(nu, e).unwrap(),
            hex_f64(&row["m"]),
            tol,
            1.0e-14,
        );
    }
}

#[test]
fn keplerian_rv2coe_matches_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["keplerian_rv2coe"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let coe = rv2coe(r, v, mu).expect("keplerian rv2coe");
        assert_eq!(coe.orbit_type, OrbitType::EllipticalInclined);
        assert_rel_or_abs(
            &format!("kep[{idx}].p"),
            coe.p,
            hex_f64(&row["p"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("kep[{idx}].a"),
            coe.a,
            hex_f64(&row["a"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("kep[{idx}].ecc"),
            coe.ecc,
            hex_f64(&row["e"]),
            1.0e-14,
            1.0e-15,
        );
        assert_angle_close(
            &format!("kep[{idx}].incl"),
            coe.incl,
            hex_f64(&row["i"]),
            1.0e-14,
        );
        assert_angle_close(
            &format!("kep[{idx}].raan"),
            coe.raan,
            hex_f64(&row["raan"]),
            1.0e-14,
        );
        assert_angle_close(
            &format!("kep[{idx}].argp"),
            coe.argp,
            hex_f64(&row["argp"]),
            1.0e-13,
        );
        assert_angle_close(
            &format!("kep[{idx}].nu"),
            coe.nu,
            hex_f64(&row["nu"]),
            1.0e-13,
        );
        assert!(coe.arglat.is_nan());
        assert!(coe.truelon.is_nan());
        assert!(coe.lonper.is_nan());
    }
}

#[test]
fn circular_rv2coe_matches_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["circular_rv2coe"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let coe = rv2coe(r, v, mu).expect("circular rv2coe");
        assert_eq!(coe.orbit_type, OrbitType::CircularInclined);
        assert_rel_or_abs(
            &format!("circ[{idx}].p"),
            coe.p,
            hex_f64(&row["p"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("circ[{idx}].a"),
            coe.a,
            hex_f64(&row["a"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("circ[{idx}].ecc"),
            coe.ecc,
            hex_f64(&row["e"]),
            1.0e-14,
            1.0e-14,
        );
        assert_angle_close(
            &format!("circ[{idx}].incl"),
            coe.incl,
            hex_f64(&row["i"]),
            1.0e-14,
        );
        assert_angle_close(
            &format!("circ[{idx}].raan"),
            coe.raan,
            hex_f64(&row["raan"]),
            1.0e-14,
        );
        assert_angle_close(
            &format!("circ[{idx}].arglat"),
            coe.arglat,
            hex_f64(&row["arglat"]),
            1.0e-14,
        );
        assert!(coe.argp.is_nan());
        assert!(coe.nu.is_nan());
        assert!(coe.truelon.is_nan());
        assert!(coe.lonper.is_nan());
    }
}

#[test]
fn equatorial_rv2coe_matches_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["equatorial_rv2coe"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let circular = row["circular"].as_bool().unwrap();
        let coe = rv2coe(r, v, mu).expect("equatorial rv2coe");
        assert_rel_or_abs(
            &format!("eq_rv[{idx}].p"),
            coe.p,
            hex_f64(&row["p"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("eq_rv[{idx}].a"),
            coe.a,
            hex_f64(&row["a"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("eq_rv[{idx}].ecc"),
            coe.ecc,
            hex_f64(&row["e"]),
            1.0e-14,
            1.0e-14,
        );
        assert_angle_close(
            &format!("eq_rv[{idx}].incl"),
            coe.incl,
            hex_f64(&row["i"]),
            1.0e-14,
        );
        assert!(coe.raan.is_nan());
        assert!(coe.argp.is_nan());
        assert!(coe.arglat.is_nan());
        if circular {
            assert_eq!(coe.orbit_type, OrbitType::CircularEquatorial);
            assert!(coe.nu.is_nan());
            assert!(coe.lonper.is_nan());
            assert_angle_close(
                &format!("eq_rv[{idx}].truelon"),
                coe.truelon,
                hex_f64(&row["truelon"]),
                1.0e-14,
            );
        } else {
            assert_eq!(coe.orbit_type, OrbitType::EllipticalEquatorial);
            assert!(coe.truelon.is_nan());
            assert_angle_close(
                &format!("eq_rv[{idx}].lonper"),
                coe.lonper,
                hex_f64(&row["lonper"]),
                1.0e-13,
            );
            assert_angle_close(
                &format!("eq_rv[{idx}].nu"),
                coe.nu,
                hex_f64(&row["nu"]),
                1.0e-13,
            );
        }
    }
}

#[test]
fn coe2rv_matches_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["coe2rv"].as_array().unwrap().iter().enumerate() {
        let kind = row["kind"].as_i64().unwrap();
        let p = hex_f64(&row["p"]);
        let a = hex_f64(&row["a"]);
        let ecc = hex_f64(&row["e"]);
        let incl = hex_f64(&row["i"]);
        let raan = hex_f64(&row["raan"]);
        let argp = hex_f64(&row["argp"]);
        let nu = hex_f64(&row["nu"]);
        let mu = hex_f64(&row["mu"]);
        let coe = match kind {
            0 => ClassicalElements {
                p,
                a,
                ecc,
                incl,
                raan,
                argp,
                nu,
                arglat: f64::NAN,
                truelon: f64::NAN,
                lonper: f64::NAN,
                orbit_type: OrbitType::EllipticalInclined,
            },
            1 => ClassicalElements {
                p,
                a,
                ecc,
                incl,
                raan: f64::NAN,
                argp: f64::NAN,
                nu,
                arglat: f64::NAN,
                truelon: f64::NAN,
                lonper: argp,
                orbit_type: OrbitType::EllipticalEquatorial,
            },
            2 => ClassicalElements {
                p,
                a,
                ecc,
                incl,
                raan,
                argp: f64::NAN,
                nu: f64::NAN,
                arglat: nu,
                truelon: f64::NAN,
                lonper: f64::NAN,
                orbit_type: OrbitType::CircularInclined,
            },
            3 => ClassicalElements {
                p,
                a,
                ecc,
                incl,
                raan: f64::NAN,
                argp: f64::NAN,
                nu: f64::NAN,
                arglat: f64::NAN,
                truelon: nu,
                lonper: f64::NAN,
                orbit_type: OrbitType::CircularEquatorial,
            },
            _ => unreachable!(),
        };
        let (r, v) = coe2rv(&coe, mu).expect("coe2rv");
        assert_vec_close(
            &format!("coe2rv[{idx}].r"),
            r,
            hex_vec3(&row["r"]),
            1.0e-14,
            1.0e-12,
        );
        assert_vec_close(
            &format!("coe2rv[{idx}].v"),
            v,
            hex_vec3(&row["v"]),
            1.0e-14,
            1.0e-14,
        );
    }
}

#[test]
fn propagate_kepler_matches_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["propagate_kepler"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let coe = ClassicalElements {
            p: hex_f64(&row["p"]),
            a: hex_f64(&row["a"]),
            ecc: hex_f64(&row["e"]),
            incl: hex_f64(&row["i"]),
            raan: hex_f64(&row["raan"]),
            argp: hex_f64(&row["argp"]),
            nu: hex_f64(&row["nu"]),
            arglat: f64::NAN,
            truelon: f64::NAN,
            lonper: f64::NAN,
            orbit_type: OrbitType::EllipticalInclined,
        };
        let mu = hex_f64(&row["mu"]);
        let dt = hex_f64(&row["dt"]);
        let out = propagate_kepler(&coe, mu, dt).expect("propagate_kepler");
        assert_angle_close(
            &format!("prop[{idx}].nu"),
            out.nu,
            hex_f64(&row["nu_out"]),
            1.0e-13,
        );
    }
}

#[test]
fn equinoctial_matches_orekit() {
    let data = orekit_fixture();
    for (idx, row) in data["equinoctial_rv2eq"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);

        let eq = rv2eq(r, v, mu, RetrogradeFactor::Prograde).expect("rv2eq");
        assert_rel_or_abs(
            &format!("eq[{idx}].a"),
            eq.a,
            hex_f64(&row["a"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("eq[{idx}].h"),
            eq.h,
            hex_f64(&row["h"]),
            1.0e-13,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("eq[{idx}].k"),
            eq.k,
            hex_f64(&row["k"]),
            1.0e-13,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("eq[{idx}].p"),
            eq.p,
            hex_f64(&row["p"]),
            1.0e-13,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("eq[{idx}].q"),
            eq.q,
            hex_f64(&row["q"]),
            1.0e-13,
            1.0e-14,
        );
        assert_angle_close(
            &format!("eq[{idx}].lambda"),
            eq.lambda,
            hex_f64(&row["lambda"]),
            1.0e-13,
        );

        let (r_back, v_back) = eq2rv(&eq, mu).expect("eq2rv");
        assert_vec_close(
            &format!("eq2rv[{idx}].r"),
            r_back,
            hex_vec3(&row["eq2rv_r"]),
            1.0e-13,
            1.0e-10,
        );
        assert_vec_close(
            &format!("eq2rv[{idx}].v"),
            v_back,
            hex_vec3(&row["eq2rv_v"]),
            1.0e-13,
            1.0e-13,
        );

        let mee = rv2mee(r, v, mu, RetrogradeFactor::Prograde).expect("rv2mee");
        assert_rel_or_abs(
            &format!("mee[{idx}].p"),
            mee.p,
            hex_f64(&row["mee_p"]),
            1.0e-14,
            0.0,
        );
        assert_rel_or_abs(
            &format!("mee[{idx}].f"),
            mee.f,
            hex_f64(&row["k"]),
            1.0e-13,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("mee[{idx}].g"),
            mee.g,
            hex_f64(&row["h"]),
            1.0e-13,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("mee[{idx}].h"),
            mee.h,
            hex_f64(&row["q"]),
            1.0e-13,
            1.0e-14,
        );
        assert_rel_or_abs(
            &format!("mee[{idx}].k"),
            mee.k,
            hex_f64(&row["p"]),
            1.0e-13,
            1.0e-14,
        );
        assert_angle_close(
            &format!("mee[{idx}].l"),
            mee.l,
            hex_f64(&row["mee_l"]),
            1.0e-13,
        );

        let mee_from_eq = eq2mee(&eq).expect("eq2mee");
        assert_angle_close(
            &format!("eq2mee[{idx}].l"),
            mee_from_eq.l,
            hex_f64(&row["eq2mee_l"]),
            1.0e-13,
        );
        let eq_from_mee = mee2eq(&mee).expect("mee2eq");
        assert_angle_close(
            &format!("mee2eq[{idx}].lambda"),
            eq_from_mee.lambda,
            hex_f64(&row["mee2eq_lambda"]),
            1.0e-13,
        );
    }
}

// ===========================================================================
// 2. 80-digit mpmath checks across all conic regimes
// ===========================================================================

#[test]
fn elliptic_and_parabolic_match_mpmath() {
    let data = mpmath_fixture();

    for (idx, row) in data["elliptic"].as_array().unwrap().iter().enumerate() {
        let e = hex_f64(&row["e"]);
        let m = hex_f64(&row["m"]);
        let want_e = hex_f64(&row["E"]);
        let want_nu = hex_f64(&row["nu"]);
        let got_e = mean_to_eccentric(m, e).unwrap();
        let got_nu = mean_to_true(m, e).unwrap();
        if m > 0.0 && m < 1.0e-6 {
            assert_ulps(&format!("mp ell[{idx}] m->E"), got_e, want_e, 2);
            assert_ulps(&format!("mp ell[{idx}] m->nu"), got_nu, want_nu, 2);
        } else {
            assert_angle_close(&format!("mp ell[{idx}] m->E"), got_e, want_e, 1.0e-15);
            assert_angle_close(&format!("mp ell[{idx}] m->nu"), got_nu, want_nu, 1.0e-15);
        }
        // Round-trip from rounded want_e / want_nu back to M / E; near e = 1,
        // 0.5 ULP in want_nu can amplify by dE/dnu ~ 1/sqrt(1-e) ~ 1e5, so scale
        // the round-trip tolerance accordingly when checking the inverse on rounded fixture values.
        let inv_tol = if e > 0.9999 { 1.0e-10 } else { 1.0e-14 };
        if m > 0.0 && m < 1.0e-6 {
            assert_ulps(
                &format!("mp ell[{idx}] E->m"),
                eccentric_to_mean(want_e, e).unwrap(),
                m,
                4,
            );
            assert_ulps(
                &format!("mp ell[{idx}] nu->E"),
                true_to_eccentric(want_nu, e).unwrap(),
                want_e,
                4,
            );
        } else {
            assert_angle_close(
                &format!("mp ell[{idx}] E->m"),
                eccentric_to_mean(want_e, e).unwrap(),
                m,
                1.0e-14,
            );
            assert_angle_close(
                &format!("mp ell[{idx}] nu->E"),
                true_to_eccentric(want_nu, e).unwrap(),
                want_e,
                inv_tol,
            );
        }
    }

    for (idx, row) in data["parabolic"].as_array().unwrap().iter().enumerate() {
        let m = hex_f64(&row["m"]);
        let want_d = hex_f64(&row["D"]);
        let want_nu = hex_f64(&row["nu"]);
        let sol = solve_kepler(m, 1.0).expect("parabolic solve_kepler");
        assert_eq!(sol.iterations, 0);
        assert_ulps(&format!("mp para[{idx}] D"), sol.anomaly, want_d, 2);
        assert_angle_close(
            &format!("mp para[{idx}] m->nu"),
            mean_to_true(m, 1.0).unwrap(),
            want_nu,
            1.0e-15,
        );
        assert_angle_close(
            &format!("mp para[{idx}] D->nu"),
            eccentric_to_true(want_d, 1.0).unwrap(),
            want_nu,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("mp para[{idx}] D->m"),
            eccentric_to_mean(want_d, 1.0).unwrap(),
            m,
            1.0e-14,
            1.0e-15,
        );
        if want_nu > 1.0e-10 && (want_nu - PI).abs() > 1.0e-6 {
            assert_rel_or_abs(
                &format!("mp para[{idx}] nu->D"),
                true_to_eccentric(want_nu, 1.0).unwrap(),
                want_d,
                1.0e-10,
                1.0e-14,
            );
            assert_rel_or_abs(
                &format!("mp para[{idx}] nu->m"),
                true_to_mean(want_nu, 1.0).unwrap(),
                m,
                1.0e-10,
                1.0e-14,
            );
        }
    }

    for (idx, row) in data["parabolic_large_d"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let d = hex_f64(&row["D"]);
        let want_m = hex_f64(&row["m"]);
        assert_ulps(
            &format!("mp para_large_d[{idx}]"),
            eccentric_to_mean(d, 1.0).unwrap(),
            want_m,
            2,
        );
    }

    for (idx, row) in data["propagate_parabolic"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let p = hex_f64(&row["p"]);
        let nu0 = hex_f64(&row["nu0"]);
        let dt = hex_f64(&row["dt"]);
        let mu = hex_f64(&row["mu"]);
        let want_nu1 = hex_f64(&row["nu1"]);
        let coe = ClassicalElements::new(p, 1.0, 0.5, 0.3, 0.2, nu0);
        let prop = propagate_kepler(&coe, mu, dt).expect("parabolic propagate_kepler");
        assert_angle_close(&format!("mp prop_para[{idx}]"), prop.nu, want_nu1, 1.0e-14);
    }
}

#[test]
fn hyperbolic_anomalies_and_near_asymptote_match_mpmath() {
    let data = mpmath_fixture();

    for (idx, row) in data["hyperbolic_mean"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e = hex_f64(&row["e"]);
        let m = hex_f64(&row["m"]);
        let want_h = hex_f64(&row["H"]);
        let want_nu = hex_f64(&row["nu"]);
        let got_h = mean_to_eccentric(m, e).expect("hyperbolic mean_to_eccentric");
        assert_ulps(&format!("mp hyp[{idx}] H"), got_h, want_h, 4);
        let got_nu = mean_to_true(m, e).expect("hyperbolic mean_to_true");
        assert_angle_close(&format!("mp hyp[{idx}] nu"), got_nu, want_nu, 1.0e-14);
        let got_nu2 = eccentric_to_true(want_h, e).expect("hyperbolic eccentric_to_true");
        assert_angle_close(&format!("mp hyp[{idx}] H->nu"), got_nu2, want_nu, 1.0e-14);
    }

    for (idx, row) in data["hyperbolic_near_asymptote"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let e = hex_f64(&row["e"]);
        let nu = hex_f64(&row["nu"]);
        let want_h = hex_f64(&row["H"]);
        let got_h = true_to_eccentric(nu, e).expect("near-asymptote true_to_eccentric");
        assert_ulps(&format!("mp hyp_asymp[{idx}] H"), got_h, want_h, 4);
        if !row["m"].is_null() {
            let want_m = hex_f64(&row["m"]);
            let got_m = true_to_mean(nu, e).expect("near-asymptote true_to_mean");
            assert_ulps(&format!("mp hyp_asymp[{idx}] M"), got_m, want_m, 4);
        }
    }
}

#[test]
fn rv2coe_coe2rv_and_equinoctial_match_mpmath() {
    let data = mpmath_fixture();

    for row in data["rv2coe"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let coe = rv2coe(r, v, mu).unwrap_or_else(|e| panic!("rv2coe {name}: {e}"));
        let want_type = match row["orbit_type"].as_str().unwrap() {
            "EllipticalInclined" => OrbitType::EllipticalInclined,
            "EllipticalEquatorial" => OrbitType::EllipticalEquatorial,
            "CircularInclined" => OrbitType::CircularInclined,
            "CircularEquatorial" => OrbitType::CircularEquatorial,
            other => panic!("unknown type {other}"),
        };
        assert_eq!(coe.orbit_type, want_type, "{name} orbit_type");
        assert_ulps(&format!("{name}.p"), coe.p, hex_f64(&row["p"]), 2);
        let want_a = hex_f64(&row["a"]);
        if want_a.is_infinite() {
            assert!(coe.a.is_infinite(), "{name}.a should be infinite");
        } else {
            assert_ulps(&format!("{name}.a"), coe.a, want_a, 2);
        }
        assert_rel_or_abs(
            &format!("{name}.ecc"),
            coe.ecc,
            hex_f64(&row["ecc"]),
            1.0e-14,
            1.0e-15,
        );
        assert_angle_close(
            &format!("{name}.incl"),
            coe.incl,
            hex_f64(&row["incl"]),
            1.0e-15,
        );
        if let Some(v) = row.get("raan") {
            assert_angle_close(&format!("{name}.raan"), coe.raan, hex_f64(v), 1.0e-15);
        }
        if let Some(v) = row.get("argp") {
            assert_angle_close(&format!("{name}.argp"), coe.argp, hex_f64(v), 1.0e-15);
        }
        if let Some(v) = row.get("nu") {
            assert_angle_close(&format!("{name}.nu"), coe.nu, hex_f64(v), 1.0e-15);
        }
        if let Some(v) = row.get("arglat") {
            assert_angle_close(&format!("{name}.arglat"), coe.arglat, hex_f64(v), 1.0e-15);
        }
        if let Some(v) = row.get("truelon") {
            assert_angle_close(&format!("{name}.truelon"), coe.truelon, hex_f64(v), 1.0e-15);
        }
        if let Some(v) = row.get("lonper") {
            assert_angle_close(&format!("{name}.lonper"), coe.lonper, hex_f64(v), 1.0e-15);
        }

        // Verify coe2rv recovers the original Cartesian state where the derived
        // semi-latus rectum lies inside the input range.
        if (1.0e-9..=1.0e15).contains(&coe.p) {
            let (rb, vb) = coe2rv(&coe, mu).unwrap_or_else(|e| panic!("coe2rv {name}: {e}"));
            assert_vec_close(&format!("{name} back r"), rb, r, 1.0e-13, 1.0e-11);
            assert_vec_close(&format!("{name} back v"), vb, v, 1.0e-13, 1.0e-13);
        }
    }

    for row in data["coe2rv"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let coe = ClassicalElements::new(
            hex_f64(&row["p"]),
            hex_f64(&row["ecc"]),
            hex_f64(&row["incl"]),
            hex_f64(&row["raan"]),
            hex_f64(&row["argp"]),
            hex_f64(&row["nu"]),
        );
        let mu = hex_f64(&row["mu"]);
        let (r, v) = coe2rv(&coe, mu).expect("mp coe2rv");
        assert_vec_close(
            &format!("{name}.r"),
            r,
            hex_vec3(&row["r"]),
            1.0e-14,
            1.0e-13,
        );
        assert_vec_close(
            &format!("{name}.v"),
            v,
            hex_vec3(&row["v"]),
            1.0e-14,
            1.0e-14,
        );
    }

    for row in data["equinoctial"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let factor = if row["factor"].as_i64().unwrap() == 1 {
            RetrogradeFactor::Prograde
        } else {
            RetrogradeFactor::Retrograde
        };
        let eq = rv2eq(r, v, mu, factor).unwrap_or_else(|e| panic!("rv2eq {name}: {e}"));
        let w = &row["eq"];
        assert_ulps(&format!("{name} eq.a"), eq.a, hex_f64(&w["a"]), 2);
        assert_rel_or_abs(
            &format!("{name} eq.h"),
            eq.h,
            hex_f64(&w["h"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} eq.k"),
            eq.k,
            hex_f64(&w["k"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} eq.p"),
            eq.p,
            hex_f64(&w["p"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} eq.q"),
            eq.q,
            hex_f64(&w["q"]),
            1.0e-14,
            1.0e-15,
        );
        if eq.a > 0.0 {
            assert_angle_close(
                &format!("{name} eq.lambda"),
                eq.lambda,
                hex_f64(&w["lambda"]),
                1.0e-14,
            );
        } else {
            assert_ulps(
                &format!("{name} eq.lambda"),
                eq.lambda,
                hex_f64(&w["lambda"]),
                4,
            );
        }

        let mee = rv2mee(r, v, mu, factor).unwrap_or_else(|e| panic!("rv2mee {name}: {e}"));
        let wm = &row["mee"];
        assert_ulps(&format!("{name} mee.p"), mee.p, hex_f64(&wm["p"]), 2);
        assert_rel_or_abs(
            &format!("{name} mee.f"),
            mee.f,
            hex_f64(&wm["f"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.g"),
            mee.g,
            hex_f64(&wm["g"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.h"),
            mee.h,
            hex_f64(&wm["h"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.k"),
            mee.k,
            hex_f64(&wm["k"]),
            1.0e-14,
            1.0e-15,
        );
        assert_angle_close(&format!("{name} mee.l"), mee.l, hex_f64(&wm["l"]), 1.0e-14);

        let (re, ve) = eq2rv(&eq, mu).unwrap_or_else(|e| panic!("eq2rv {name}: {e}"));
        let (rm, vm) = mee2rv(&mee, mu).unwrap_or_else(|e| panic!("mee2rv {name}: {e}"));
        let coe = rv2coe(r, v, mu).unwrap();
        let eq_via_coe = coe2eq(&coe, factor).unwrap();
        let mee_via_coe = coe2mee(&coe, factor).unwrap();
        let (rc1, vc1) = coe2rv(&eq2coe(&eq_via_coe).unwrap(), mu).unwrap();
        let (rc2, vc2) = coe2rv(&mee2coe(&mee_via_coe).unwrap(), mu).unwrap();
        let (rm2, vm2) = mee2rv(&eq2mee(&eq).unwrap(), mu).unwrap();
        let (re2, ve2) = eq2rv(&mee2eq(&mee).unwrap(), mu).unwrap();
        for (tag, rr, vv) in [
            ("eq2rv", re, ve),
            ("mee2rv", rm, vm),
            ("coe->eq->coe->rv", rc1, vc1),
            ("coe->mee->coe->rv", rc2, vc2),
            ("eq->mee->rv", rm2, vm2),
            ("mee->eq->rv", re2, ve2),
        ] {
            assert_vec_close(&format!("{name} {tag} r"), rr, r, 1.0e-13, 1.0e-11);
            assert_vec_close(&format!("{name} {tag} v"), vv, v, 1.0e-13, 1.0e-13);
        }
    }

    for row in data["mee_parabolic"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let factor = if row["factor"].as_i64().unwrap() == 1 {
            RetrogradeFactor::Prograde
        } else {
            RetrogradeFactor::Retrograde
        };
        let mee = rv2mee(r, v, mu, factor).expect("parabolic rv2mee");
        let wm = &row["mee"];
        assert_ulps(&format!("{name} mee.p"), mee.p, hex_f64(&wm["p"]), 2);
        assert_rel_or_abs(
            &format!("{name} mee.f"),
            mee.f,
            hex_f64(&wm["f"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.g"),
            mee.g,
            hex_f64(&wm["g"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.h"),
            mee.h,
            hex_f64(&wm["h"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.k"),
            mee.k,
            hex_f64(&wm["k"]),
            1.0e-14,
            1.0e-15,
        );
        assert_angle_close(&format!("{name} mee.l"), mee.l, hex_f64(&wm["l"]), 1.0e-14);
        let (rb, vb) = mee2rv(&mee, mu).expect("parabolic mee2rv");
        assert_vec_close(&format!("{name} back r"), rb, r, 1.0e-13, 1.0e-11);
        assert_vec_close(&format!("{name} back v"), vb, v, 1.0e-13, 1.0e-13);
        assert_eq!(
            rv2eq(r, v, mu, factor),
            Err(EquinoctialError::ParabolicEquinoctial)
        );
        assert_eq!(mee2eq(&mee), Err(EquinoctialError::ParabolicEquinoctial));
    }
}

// ===========================================================================
// 3. Representative numerical cases verified against 80-digit mpmath
// ===========================================================================

#[test]
fn representative_orbital_cases_match_high_precision() {
    let data = mpmath_fixture();
    let deg = PI / 180.0;
    let mu_round = 398_600.0;

    // Moderate-eccentricity elliptic Kepler inversion: e = 0.37255, M = 3.6029 rad.
    let ell_row = data["elliptic"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| hex_f64(&row["e"]) == 0.37255 && hex_f64(&row["m"]) == 3.6029)
        .expect("elliptic fixture row");
    let e_ell = mean_to_eccentric(3.6029, 0.37255).unwrap();
    assert_ulps("elliptic e=0.37255 E", e_ell, hex_f64(&ell_row["E"]), 2);

    // Parabolic six-hour propagation from periapsis: r_p = 6678 km (p = 13356 km),
    // mu = 398600 km^3/s^2, dt = 21600 s.
    let para_row = &data["parabolic"].as_array().unwrap()[5];
    let para_6h = ClassicalElements::new(13_356.0, 1.0, 0.5, 0.0, 0.0, 0.0);
    let prop_6h = propagate_kepler(&para_6h, mu_round, 21_600.0).unwrap();
    assert_angle_close(
        "parabolic 6h nu",
        prop_6h.nu,
        hex_f64(&para_row["nu"]),
        1.0e-14,
    );

    // Hyperbolic Kepler inversion: e = 2.7696, M_h = 40.690 rad.
    let hyp_row = &data["hyperbolic_mean"].as_array().unwrap()[0];
    let h_hyp = mean_to_eccentric(40.690, 2.7696).unwrap();
    assert_ulps("hyperbolic H", h_hyp, hex_f64(&hyp_row["H"]), 2);
    let nu_hyp = eccentric_to_true(h_hyp, 2.7696).unwrap();
    assert_angle_close("hyperbolic nu", nu_hyp, hex_f64(&hyp_row["nu"]), 1.0e-14);

    // Retrograde inclined LEO Cartesian-to-classical conversion.
    let leo_row = data["rv2coe"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"].as_str() == Some("retrograde_inclined_leo"))
        .expect("retrograde_inclined_leo row");
    let coe_leo = rv2coe([-6045.0, -3490.0, 2500.0], [-3.457, 6.618, 2.533], mu_round).unwrap();
    assert_eq!(coe_leo.orbit_type, OrbitType::EllipticalInclined);
    assert_ulps("leo a", coe_leo.a, hex_f64(&leo_row["a"]), 2);
    assert_rel_or_abs(
        "leo ecc",
        coe_leo.ecc,
        hex_f64(&leo_row["ecc"]),
        1.0e-14,
        0.0,
    );
    assert_angle_close("leo incl", coe_leo.incl, hex_f64(&leo_row["incl"]), 1.0e-15);
    assert_angle_close("leo raan", coe_leo.raan, hex_f64(&leo_row["raan"]), 1.0e-15);
    assert_angle_close("leo argp", coe_leo.argp, hex_f64(&leo_row["argp"]), 1.0e-15);
    assert_angle_close("leo nu", coe_leo.nu, hex_f64(&leo_row["nu"]), 1.0e-15);

    // Inclined hyperbolic flyby classical-to-Cartesian conversion.
    let flyby_row = data["coe2rv"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["name"].as_str() == Some("hyperbolic_flyby_inclined"))
        .expect("hyperbolic_flyby_inclined row");
    let p_flyby = 80_000.0 * 80_000.0 / mu_round;
    let coe_flyby =
        ClassicalElements::new(p_flyby, 1.4, 30.0 * deg, 40.0 * deg, 60.0 * deg, 30.0 * deg);
    let (r_flyby, v_flyby) = coe2rv(&coe_flyby, mu_round).unwrap();
    assert_vec_close(
        "flyby r",
        r_flyby,
        hex_vec3(&flyby_row["r"]),
        1.0e-14,
        1.0e-13,
    );
    assert_vec_close(
        "flyby v",
        v_flyby,
        hex_vec3(&flyby_row["v"]),
        1.0e-14,
        1.0e-14,
    );
}

// ===========================================================================
// 4. Edge cases, domain boundaries, and typed errors
// ===========================================================================

#[test]
fn edge_cases_and_typed_errors() {
    let mu = 398_600.441_8;

    assert_eq!(
        rv2coe([0.0, 0.0, 0.0], [0.0, 7.5, 0.0], mu),
        Err(ElementsError::ZeroPosition)
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [7.5, 0.0, 0.0], mu),
        Err(ElementsError::DegenerateOrbit)
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [0.0, 0.0, 0.0], mu),
        Err(ElementsError::DegenerateOrbit)
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], 0.0),
        Err(ElementsError::NonPositiveMu)
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], -1.0),
        Err(ElementsError::NonPositiveMu)
    );
    assert_eq!(
        rv2coe([f64::NAN, 0.0, 0.0], [0.0, 7.5, 0.0], mu),
        Err(ElementsError::NonFinite { field: "r" })
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [0.0, f64::INFINITY, 0.0], mu),
        Err(ElementsError::NonFinite { field: "v" })
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], f64::NAN),
        Err(ElementsError::NonFinite { field: "mu" })
    );
    assert_eq!(
        rv2coe([1.0e200, 0.0, 0.0], [0.0, 1.0e200, 0.0], 1.0),
        Err(ElementsError::DegenerateOrbit)
    );

    let hyp_asymp = ClassicalElements::new(10_000.0, 2.0, 0.5, 0.2, 0.3, libm::acos(-0.5));
    assert_eq!(coe2rv(&hyp_asymp, mu), Err(ElementsError::DegenerateOrbit));
    let para_asymp = ClassicalElements::new(10_000.0, 1.0, 0.5, 0.2, 0.3, PI);
    assert_eq!(coe2rv(&para_asymp, mu), Err(ElementsError::DegenerateOrbit));
    let neg_ecc = ClassicalElements::new(7000.0, -0.1, 0.5, 0.0, 0.0, 0.0);
    assert_eq!(coe2rv(&neg_ecc, mu), Err(ElementsError::DegenerateOrbit));
    let zero_p = ClassicalElements::new(0.0, 0.1, 0.5, 0.0, 0.0, 0.0);
    assert_eq!(
        coe2rv(&zero_p, mu),
        Err(ElementsError::NonPositiveSemiLatus)
    );

    assert_eq!(
        solve_kepler(1.0, -0.1),
        Err(AnomalyError::NegativeEccentricity)
    );
    assert_eq!(
        solve_kepler(f64::NAN, 0.1),
        Err(AnomalyError::NonFinite { field: "mean_anom" })
    );
    assert_eq!(
        solve_kepler(1.0, f64::INFINITY),
        Err(AnomalyError::NonFinite { field: "ecc" })
    );
    assert!(matches!(
        true_to_eccentric(PI, 1.0),
        Err(AnomalyError::BeyondAsymptote { .. })
    ));
    assert!(matches!(
        true_to_eccentric(-PI, 1.0),
        Err(AnomalyError::BeyondAsymptote { .. })
    ));
    let next_turn = true_to_eccentric(TAU + 0.1, 1.0).unwrap();
    assert!((next_turn - libm::tan(0.05)).abs() < 1e-15);

    // One ULP inside the asymptote of e = 2 the radius exceeds 1e9 times p, so
    // the anomaly lies outside the input range; at the binary64 asymptote and
    // beyond it the state does not exist.
    let hyp_limit = libm::acos(-0.5);
    assert_eq!(
        true_to_eccentric(f64::from_bits(hyp_limit.to_bits() - 1), 2.0),
        Err(AnomalyError::InconsistentElements { field: "true_anom" })
    );
    assert!(matches!(
        true_to_eccentric(hyp_limit, 2.0),
        Err(AnomalyError::BeyondAsymptote { .. })
    ));
    assert!(matches!(
        true_to_eccentric(2.5, 2.0),
        Err(AnomalyError::BeyondAsymptote { .. })
    ));
    assert_eq!(
        eccentric_to_mean(8.14e102, 1.0),
        Err(AnomalyError::InconsistentElements { field: "ecc_anom" })
    );
    assert_eq!(
        eccentric_to_mean(800.0, 2.0),
        Err(AnomalyError::InconsistentElements { field: "ecc_anom" })
    );

    let retro_eq_r = [0.0, 7000.0, 0.0];
    let retro_eq_v = [(mu / 7000.0).sqrt(), 0.0, 0.0];
    assert_eq!(
        rv2eq(retro_eq_r, retro_eq_v, mu, RetrogradeFactor::Prograde),
        Err(EquinoctialError::RetrogradePole)
    );
    assert_eq!(
        rv2mee(retro_eq_r, retro_eq_v, mu, RetrogradeFactor::Prograde),
        Err(EquinoctialError::RetrogradePole)
    );
    let pro_eq_r = [7000.0, 0.0, 0.0];
    let pro_eq_v = [0.0, (mu / 7000.0).sqrt(), 0.0];
    assert_eq!(
        rv2eq(pro_eq_r, pro_eq_v, mu, RetrogradeFactor::Retrograde),
        Err(EquinoctialError::RetrogradePole)
    );
    assert_eq!(
        rv2mee(pro_eq_r, pro_eq_v, mu, RetrogradeFactor::Retrograde),
        Err(EquinoctialError::RetrogradePole)
    );
    let para_eq = EquinoctialElements {
        a: 10_000.0,
        h: 0.6,
        k: 0.8,
        p: 0.1,
        q: 0.2,
        lambda: 1.0,
        retrograde: RetrogradeFactor::Prograde,
    };
    assert_eq!(
        eq2coe(&para_eq),
        Err(EquinoctialError::ParabolicEquinoctial)
    );
    assert_eq!(
        eq2rv(&para_eq, mu),
        Err(EquinoctialError::ParabolicEquinoctial)
    );
    assert_eq!(
        eq2mee(&para_eq),
        Err(EquinoctialError::ParabolicEquinoctial)
    );
    let bad_mee = ModifiedEquinoctialElements {
        p: 10_000.0,
        f: 2.0,
        g: 0.0,
        h: 0.0,
        k: 0.0,
        l: PI,
        retrograde: RetrogradeFactor::Prograde,
    };
    assert_eq!(
        mee2rv(&bad_mee, mu),
        Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit))
    );

    let retro_coe = rv2coe(retro_eq_r, retro_eq_v, mu).unwrap();
    assert_eq!(retro_coe.orbit_type, OrbitType::CircularEquatorial);
    let retro_step = propagate_kepler(&retro_coe, mu, 10.0).unwrap();
    let (r_step, _) = coe2rv(&retro_step, mu).unwrap();
    assert!(
        r_step[0] > 70.0 && r_step[1] > 6999.0 && r_step[2].abs() < 1.0e-10,
        "retrograde equatorial propagation direction wrong: {r_step:?}"
    );
}

#[test]
fn hyperbolic_small_h_near_parabolic_mean_anomaly() {
    // Small-H near-parabolic cancellation check: e*sinh(H) - H at e = 1 + 2e-10, H = 1e-5.
    let e_small = 1.0_f64 + 2.0e-10;
    let h_small = 1.0e-5_f64;
    let m_small = eccentric_to_mean(h_small, e_small).expect("small H");
    let want_small = (e_small - 1.0) * libm::sinh(h_small)
        + h_small * h_small * h_small / 6.0 * (1.0 + h_small * h_small / 20.0);
    assert_ulps("small H hyp M", m_small, want_small, 2);
}

#[test]
fn large_angles_up_to_1e9_preserve_double_word_precision() {
    let mu = 398_600.441_8;
    let data = mpmath_fixture();

    // Elliptic true_to_eccentric / true_to_mean at angles in (1e7, 1e9] rad.
    for row in data["elliptic_large_true"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let e = hex_f64(&row["e"]);
        let nu = hex_f64(&row["nu"]);
        let want_e = hex_f64(&row["E"]);
        let want_m = hex_f64(&row["m"]);
        let got_e = true_to_eccentric(nu, e).unwrap_or_else(|err| panic!("{name} E: {err}"));
        let got_m = true_to_mean(nu, e).unwrap_or_else(|err| panic!("{name} M: {err}"));
        assert_ulps(&format!("{name} E"), got_e, want_e, 4);
        assert_ulps(&format!("{name} M"), got_m, want_m, 4);
    }

    // Large-angle and near-pi MEE cases verified against 80-digit mpmath.
    for row in data["mee_large_and_near_pi"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let factor = if row["factor"].as_i64().unwrap() == 1 {
            RetrogradeFactor::Prograde
        } else {
            RetrogradeFactor::Retrograde
        };
        let mee = ModifiedEquinoctialElements {
            p: hex_f64(&row["p"]),
            f: hex_f64(&row["f"]),
            g: hex_f64(&row["g"]),
            h: hex_f64(&row["h"]),
            k: hex_f64(&row["k"]),
            l: hex_f64(&row["l"]),
            retrograde: factor,
        };
        let case_mu = hex_f64(&row["mu"]);
        let (r, v) = mee2rv(&mee, case_mu).unwrap_or_else(|err| panic!("{name} mee2rv: {err}"));
        assert_vec_close(&format!("{name}.r"), r, hex_vec3(&row["r"]), 1.0e-13, 0.0);
        assert_vec_close(&format!("{name}.v"), v, hex_vec3(&row["v"]), 1.0e-13, 0.0);
        let coe = mee2coe(&mee).unwrap_or_else(|err| panic!("{name} mee2coe: {err}"));
        assert!(coe.p.is_finite() && coe.ecc.is_finite());
        if let Some(lam) = row.get("eq_lambda") {
            let eq = mee2eq(&mee).unwrap_or_else(|err| panic!("{name} mee2eq: {err}"));
            assert_rel_or_abs(
                &format!("{name}.eq_lambda"),
                eq.lambda,
                hex_f64(lam),
                1.0e-13,
                0.0,
            );
        }
    }

    // Binary64 0.6^2 + 0.8^2 = 1 + 4.44e-17 > 1, so l = 0x419821854f3e4e57 has
    // exact w = -2.22e-17 < 0 (beyond asymptote) and must return DegenerateOrbit,
    // never a spurious positive radius.
    let mee_beyond_bin64 = ModifiedEquinoctialElements {
        p: 1.0e4,
        f: 0.6,
        g: 0.8,
        h: 0.0,
        k: 0.0,
        l: f64::from_bits(0x4198_2185_4f3e_4e57),
        retrograde: RetrogradeFactor::Prograde,
    };
    assert_eq!(
        mee2rv(&mee_beyond_bin64, mu),
        Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit))
    );

    // coe2rv, coe2mee, eq2mee, eq2rv, mee2coe, and propagate_kepler at 1e9 rad.
    let coe_large_nu = ClassicalElements::new(7000.0 * 0.75, 0.5, 0.5, 0.1, 0.2, 1.0e9);
    let (r_large, v_large) = coe2rv(&coe_large_nu, mu).expect("coe2rv nu=1e9");
    let nu_red = libm::atan2(libm::sin(1.0e9), libm::cos(1.0e9));
    let coe_red = ClassicalElements::new(7000.0 * 0.75, 0.5, 0.5, 0.1, 0.2, nu_red);
    let (r_red, v_red) = coe2rv(&coe_red, mu).expect("coe2rv reduced");
    assert_vec_close("coe2rv nu=1e9 r", r_large, r_red, 1.0e-14, 1.0e-11);
    assert_vec_close("coe2rv nu=1e9 v", v_large, v_red, 1.0e-14, 1.0e-14);
    let mee_from_large = coe2mee(&coe_large_nu, RetrogradeFactor::Prograde).expect("coe2mee 1e9");
    let mee_from_red = coe2mee(&coe_red, RetrogradeFactor::Prograde).expect("coe2mee reduced");
    assert_angle_close(
        "coe2mee nu=1e9 l",
        mee_from_large.l,
        mee_from_red.l,
        1.0e-14,
    );

    let eq_large = EquinoctialElements {
        a: 7000.0,
        h: 0.3,
        k: 0.4,
        p: 0.1,
        q: 0.2,
        lambda: 1.0e9,
        retrograde: RetrogradeFactor::Prograde,
    };
    let mee_large = eq2mee(&eq_large).expect("eq2mee lambda=1e9");
    let (r_eq, v_eq) = eq2rv(&eq_large, mu).expect("eq2rv lambda=1e9");
    let (r_mee, v_mee) = mee2rv(&mee_large, mu).expect("mee2rv from eq2mee");
    assert_vec_close("eq2rv lambda=1e9 r", r_eq, r_mee, 1.0e-13, 1.0e-10);
    assert_vec_close("eq2rv lambda=1e9 v", v_eq, v_mee, 1.0e-13, 1.0e-13);

    // propagate_kepler round-trip with swept mean anomaly ~1e9 rad (dt = 9e11 s on LEO).
    let coe_prop = ClassicalElements::new(7000.0 * 0.75, 0.5, 0.5, 0.1, 0.2, 0.3);
    let prop = propagate_kepler(&coe_prop, mu, 9.0e11).expect("propagate dt=9e11");
    assert!(prop.nu.is_finite() && (0.0..TAU).contains(&prop.nu));
    let back = propagate_kepler(&prop, mu, -9.0e11).expect("propagate back -9e11");
    assert_angle_close("propagate dt=±9e11 round-trip", back.nu, 0.3, 1.0e-12);
}

#[test]
fn boundary_scales_and_near_asymptote_inputs() {
    let mu = 398_600.441_8;

    // CircularInclined and CircularEquatorial at dt = 0 with a = 1e-9 km and
    // mu = 1e15 km^3/s^2.
    let circ_inc = ClassicalElements {
        p: 1.0e-9,
        a: 1.0e-9,
        ecc: 0.0,
        incl: 0.5,
        raan: 0.1,
        argp: f64::NAN,
        nu: f64::NAN,
        arglat: 0.7,
        truelon: f64::NAN,
        lonper: f64::NAN,
        orbit_type: OrbitType::CircularInclined,
    };
    let out_ci = propagate_kepler(&circ_inc, 1.0e15, 0.0).expect("CI dt=0 boundary mu/a");
    assert_angle_close("CI dt=0 arglat", out_ci.arglat, 0.7, 1.0e-15);
    let circ_eq = ClassicalElements {
        incl: 0.0,
        raan: f64::NAN,
        arglat: f64::NAN,
        truelon: 1.2,
        orbit_type: OrbitType::CircularEquatorial,
        ..circ_inc
    };
    let out_ce = propagate_kepler(&circ_eq, 1.0e15, 0.0).expect("CE dt=0 boundary mu/a");
    assert_angle_close("CE dt=0 truelon", out_ce.truelon, 1.2, 1.0e-15);

    // EllipticalInclined where n * dt = 1 rad at both ends of the time range:
    // (a, mu, dt) = (0.1 km, 1e15, 1e-9 s) and (1e15 km, 1e15, 1e15 s).
    let m0 = true_to_mean(0.3, 0.5).unwrap();
    let want_nu = mean_to_true(m0 + 1.0, 0.5).unwrap();
    for (a, case_mu, dt) in [(0.1, 1.0e15, 1.0e-9), (1.0e15, 1.0e15, 1.0e15)] {
        let coe = ClassicalElements::new(0.75 * a, 0.5, 0.5, 0.1, 0.2, 0.3);
        let prop = propagate_kepler(&coe, case_mu, dt).expect("n * dt = 1 rad");
        assert_angle_close("propagate n * dt = 1 rad", prop.nu, want_nu, 1.0e-14);
    }

    // coe2rv, eq2rv, and mee2rv speeds sqrt(mu / p) at both ends of the length
    // and mu ranges: 1e12 and 1e-12 km/s.
    for (size, case_mu, speed) in [(1.0e-9, 1.0e15, 1.0e12), (1.0e15, 1.0e-9, 1.0e-12)] {
        let coe = ClassicalElements::new(size, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (_, v_coe) = coe2rv(&coe, case_mu).expect("coe2rv boundary speed");
        assert_rel_or_abs("coe2rv speed", v_coe[1], speed, 1.0e-15, 0.0);
        let eq = EquinoctialElements {
            a: size,
            h: 0.0,
            k: 0.0,
            p: 0.0,
            q: 0.0,
            lambda: 0.0,
            retrograde: RetrogradeFactor::Prograde,
        };
        let (_, v_eq) = eq2rv(&eq, case_mu).expect("eq2rv boundary speed");
        assert_rel_or_abs("eq2rv speed", v_eq[1], speed, 1.0e-15, 0.0);
        let mee = ModifiedEquinoctialElements {
            p: size,
            f: 0.0,
            g: 0.0,
            h: 0.0,
            k: 0.0,
            l: 0.0,
            retrograde: RetrogradeFactor::Prograde,
        };
        let (_, v_mee) = mee2rv(&mee, case_mu).expect("mee2rv boundary speed");
        assert_rel_or_abs("mee2rv speed", v_mee[1], speed, 1.0e-15, 0.0);
    }

    // Open-orbit true anomalies at the radius limit of the anomalies:
    // 1 + e cos(nu) near 2e-9 (radius 5e8 p) is accepted, near 5e-10 (radius
    // 2e9 p) refused. The state needs no anomaly and exists for both.
    let e_na = 1.0001_f64;
    let p_na = 1.0e4;
    let nu_in = libm::acos((2.0e-9 - 1.0) / e_na);
    let nu_out = libm::acos((0.5e-9 - 1.0) / e_na);
    let near = ClassicalElements::new(p_na, e_na, 0.5, 0.1, 0.2, nu_in);
    let (r_na, v_na) = coe2rv(&near, mu).expect("radius 5e8 p");
    let r_mag = (r_na[0] * r_na[0] + r_na[1] * r_na[1] + r_na[2] * r_na[2]).sqrt();
    let v_mag = (v_na[0] * v_na[0] + v_na[1] * v_na[1] + v_na[2] * v_na[2]).sqrt();
    assert_rel_or_abs("radius 5e8 p", r_mag, p_na / 2.0e-9, 1.0e-6, 0.0);
    // Vis-viva v^2 = mu (2 / r + (e^2 - 1) / p).
    let v_vis = (mu * (2.0 / r_mag + (e_na - 1.0) * (e_na + 1.0) / p_na)).sqrt();
    assert_rel_or_abs("near-asymptote vis-viva", v_mag, v_vis, 1.0e-12, 0.0);
    assert!(true_to_eccentric(nu_in, e_na).is_ok());
    assert!(true_to_mean(nu_in, e_na).is_ok());
    let far = ClassicalElements::new(p_na, e_na, 0.5, 0.1, 0.2, nu_out);
    let (r_out, _) = coe2rv(&far, mu).expect("radius 2e9 p");
    let r_mag = (r_out[0] * r_out[0] + r_out[1] * r_out[1] + r_out[2] * r_out[2]).sqrt();
    assert_rel_or_abs("radius 2e9 p", r_mag, p_na / 0.5e-9, 1.0e-6, 0.0);
    assert_eq!(
        true_to_eccentric(nu_out, e_na),
        Err(AnomalyError::InconsistentElements { field: "true_anom" })
    );
    assert_eq!(
        true_to_mean(nu_out, e_na),
        Err(AnomalyError::InconsistentElements { field: "true_anom" })
    );
    // On the parabolic band the limit applies to 1 + e cos(nu): with
    // 1 + cos(nu) near 9.7e-10, e = 1 - 5e-11 gives 1 + e cos(nu) near 1.02e-9.
    let nu_band = PI - 4.405e-5;
    assert!(true_to_eccentric(nu_band, 1.0 - 5.0e-11).is_ok());
    assert_eq!(
        true_to_eccentric(nu_band, 1.0),
        Err(AnomalyError::InconsistentElements { field: "true_anom" })
    );

    // Eccentricity at the limit 1e6: derived a = p / (1 - e^2) and
    // p = a (1 - e^2).
    let want_a = -1.0e15 / (1.0e12 - 1.0);
    let coe_big_e = ClassicalElements::new(1.0e15, 1.0e6, 0.5, 0.1, 0.2, 0.3);
    assert_rel_or_abs("new e=1e6 a", coe_big_e.a, want_a, 1.0e-15, 0.0);
    let mee_big_e = ModifiedEquinoctialElements {
        p: 1.0e15,
        f: 1.0e6,
        g: 0.0,
        h: 0.0,
        k: 0.0,
        l: 0.0,
        retrograde: RetrogradeFactor::Prograde,
    };
    let eq_from_big_mee = mee2eq(&mee_big_e).expect("mee2eq e=1e6");
    assert_rel_or_abs("mee2eq e=1e6 a", eq_from_big_mee.a, want_a, 1.0e-15, 0.0);
    let coe_from_big_mee = mee2coe(&mee_big_e).expect("mee2coe e=1e6");
    assert_rel_or_abs("mee2coe e=1e6 a", coe_from_big_mee.a, want_a, 1.0e-15, 0.0);
    let eq_big_e = EquinoctialElements {
        a: -1.0e-9,
        h: 0.0,
        k: 1.0e6,
        p: 0.0,
        q: 0.0,
        lambda: 0.0,
        retrograde: RetrogradeFactor::Prograde,
    };
    let want_p = 1.0e-9 * (1.0e12 - 1.0);
    let coe_from_big_eq = eq2coe(&eq_big_e).expect("eq2coe e=1e6");
    assert_rel_or_abs("eq2coe e=1e6 p", coe_from_big_eq.p, want_p, 1.0e-15, 0.0);
    let mee_from_big_eq = eq2mee(&eq_big_e).expect("eq2mee e=1e6");
    assert_rel_or_abs("eq2mee e=1e6 p", mee_from_big_eq.p, want_p, 1.0e-15, 0.0);
}

#[test]
fn hyperbolic_eq2rv_large_mean_longitude_matches_mpmath() {
    let data = mpmath_fixture();
    for row in data["eq2rv_hyperbolic_large_lambda"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let factor = if row["factor"].as_i64().unwrap() == 1 {
            RetrogradeFactor::Prograde
        } else {
            RetrogradeFactor::Retrograde
        };
        let eq = EquinoctialElements {
            a: hex_f64(&row["a"]),
            h: hex_f64(&row["h"]),
            k: hex_f64(&row["k"]),
            p: hex_f64(&row["p"]),
            q: hex_f64(&row["q"]),
            lambda: hex_f64(&row["lambda"]),
            retrograde: factor,
        };
        let mu = hex_f64(&row["mu"]);
        let (r, v) = eq2rv(&eq, mu).unwrap_or_else(|e| panic!("eq2rv {name}: {e}"));
        let want_r = hex_vec3(&row["r"]);
        let want_v = hex_vec3(&row["v"]);
        assert_vec_close(&format!("{name}.r"), r, want_r, 1.0e-14, 0.0);
        assert_vec_close(&format!("{name}.v"), v, want_v, 1.0e-14, 0.0);
    }
}

#[test]
fn elliptic_smallest_mean_anomalies_and_negligible_inputs() {
    // The smallest nonzero mean anomalies of the input range, 1e-20 and 3e-20.
    for &m in &[1.0e-20, 3.0e-20] {
        let sol = solve_kepler(m, 0.5).expect("small m e=0.5");
        assert_ulps("solve_kepler small m e=0.5", sol.anomaly, 2.0 * m, 2);
        let nu = mean_to_true(m, 0.5).expect("mean_to_true small m e=0.5");
        assert_ulps(
            "mean_to_true small m e=0.5",
            nu,
            2.0 * 3.0_f64.sqrt() * m,
            2,
        );
    }
    // Near e = 1 E = M / (1 - e) up to the relative cubic term
    // E^2 / (6 (1 - e)), below 2e-20 at e = 0.9999999 (the fixture rows check
    // e = 1 - 2e-10, where that term is 2e-12).
    let m_tiny = 1.0e-20_f64;
    let e = 0.999_999_9_f64;
    let want_e = m_tiny / (1.0 - e);
    let sol = solve_kepler(m_tiny, e).expect("small m near e = 1");
    assert_ulps("solve_kepler small m near e = 1", sol.anomaly, want_e, 2);
    let want_nu = ((1.0 + e) / (1.0 - e)).sqrt() * want_e;
    let got_nu = mean_to_true(m_tiny, e).expect("mean_to_true small m near e = 1");
    assert_ulps("mean_to_true small m near e = 1", got_nu, want_nu, 4);

    // Anomalies and eccentricities below 1e-20 are treated as zero.
    assert_eq!(solve_kepler(9.0e-21, 0.5).unwrap().anomaly, 0.0);
    assert_eq!(mean_to_true(-9.0e-21, 0.5).unwrap(), 0.0);
    assert_eq!(true_to_eccentric(9.0e-21, 2.0).unwrap(), 0.0);
    assert_eq!(eccentric_to_mean(9.0e-21, 1.0).unwrap(), 0.0);
    let sol = solve_kepler(1.0, 9.0e-21).unwrap();
    assert_eq!((sol.anomaly, sol.iterations), (1.0, 0));

    // propagate_kepler from periapsis inside the range producing
    // n * dt = sqrt(1e-9 / (9e14)^3) * 1e-9 ~ 1.2e-36 rad on e = 0.9999999.
    let e_near1 = 0.999_999_9_f64;
    let p = 9.0e14 * (1.0 - e_near1) * (1.0 + e_near1);
    let coe = ClassicalElements::new(p, e_near1, 0.5, 0.1, 0.2, 0.0);
    let prop = propagate_kepler(&coe, 1.0e-9, 1.0e-9).expect("propagate_kepler small n*dt");
    let dm = (1.0e-9 / (coe.a * coe.a * coe.a)).sqrt() * 1.0e-9;
    let want_prop_nu = ((1.0 + e_near1) / (1.0 - e_near1)).sqrt() * (dm / (1.0 - e_near1));
    assert_ulps("propagate_kepler small n*dt", prop.nu, want_prop_nu, 8);
}

#[test]
fn open_orbit_wrapped_angles_preserve_precision() {
    let data = mpmath_fixture();
    for row in data["open_orbit_wrapped_nu"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let e = hex_f64(&row["e"]);
        let nu = hex_f64(&row["nu"]);
        let want_mid = hex_f64(&row["mid"]);
        let want_m = hex_f64(&row["m"]);
        let got_mid = true_to_eccentric(nu, e).unwrap_or_else(|err| panic!("{name} mid: {err}"));
        let got_m = true_to_mean(nu, e).unwrap_or_else(|err| panic!("{name} m: {err}"));
        assert_ulps(&format!("{name} mid"), got_mid, want_mid, 4);
        assert_ulps(&format!("{name} m"), got_m, want_m, 4);
    }

    // At -3*PI an ellipse with e = 1 - 5e-11 is at its apoapsis, a radius of
    // 2e10 p; 1e-3 rad further in the radius is near 4e6 p.
    let coe_neg_3pi = ClassicalElements::new(1.0e4, 1.0 - 5.0e-11, 0.5, 0.1, 0.2, -3.0 * PI);
    let (r_apo, _) = coe2rv(&coe_neg_3pi, 398_600.441_8).expect("coe2rv at the apoapsis");
    let r_mag = (r_apo[0] * r_apo[0] + r_apo[1] * r_apo[1] + r_apo[2] * r_apo[2]).sqrt();
    let gap = 1.0 - (1.0 - 5.0e-11);
    assert_rel_or_abs("apoapsis radius", r_mag, 1.0e4 / gap, 1.0e-15, 0.0);
    let coe_in = ClassicalElements::new(1.0e4, 1.0 - 5.0e-11, 0.5, 0.1, 0.2, -3.0 * PI + 1.0e-3);
    let (r_in, _) = coe2rv(&coe_in, 398_600.441_8).expect("coe2rv wrapped -3*PI + 1e-3");
    let r_mag = (r_in[0] * r_in[0] + r_in[1] * r_in[1] + r_in[2] * r_in[2]).sqrt();
    assert_rel_or_abs(
        "wrapped -3*PI + 1e-3 radius",
        r_mag,
        1.0e4 / 5.0005e-7,
        1.0e-4,
        0.0,
    );

    // The asymptote of a parabola at nu = ±pi (l = 0, f = -1, g = 0) is refused,
    // the apoapsis of an ellipse beside it is not.
    for f_val in [-1.0_f64, -(1.0 - 5.0e-11)] {
        let mee_asymp = ModifiedEquinoctialElements {
            p: 1.0e4,
            f: f_val,
            g: 0.0,
            h: 0.0,
            k: 0.0,
            l: 0.0,
            retrograde: RetrogradeFactor::Prograde,
        };
        if f_val > -1.0 {
            let (r, _) = mee2rv(&mee_asymp, 398_600.441_8).expect("mee2rv at the apoapsis");
            assert_eq!(r, [1.0e4 / gap, 0.0, 0.0]);
            assert!(mee2coe(&mee_asymp).is_ok());
            continue;
        }
        assert_eq!(
            mee2rv(&mee_asymp, 398_600.441_8),
            Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit))
        );
        assert_eq!(
            mee2coe(&mee_asymp),
            Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit))
        );
    }
}

#[test]
fn mee2coe_large_unnormalized_true_longitude_preserves_angles() {
    let l_big = 1.0e9_f64;
    let l_red = libm::atan2(libm::sin(l_big), libm::cos(l_big));
    let mee_ecc = ModifiedEquinoctialElements {
        p: 7000.0,
        f: 0.3,
        g: 0.4,
        h: 0.1,
        k: 0.2,
        l: l_big,
        retrograde: RetrogradeFactor::Prograde,
    };
    let coe_ecc = mee2coe(&mee_ecc).expect("mee2coe eccentric large l");
    let coe_ecc_ref = mee2coe(&ModifiedEquinoctialElements {
        l: l_red,
        ..mee_ecc
    })
    .expect("mee2coe eccentric reduced l");
    assert_angle_close("mee2coe large l nu", coe_ecc.nu, coe_ecc_ref.nu, 1.0e-14);
    assert_angle_close(
        "mee2coe large l argp",
        coe_ecc.argp,
        coe_ecc_ref.argp,
        1.0e-14,
    );
    assert_angle_close(
        "mee2coe large l raan",
        coe_ecc.raan,
        coe_ecc_ref.raan,
        1.0e-14,
    );

    let mee_circ = ModifiedEquinoctialElements {
        p: 7000.0,
        f: 0.0,
        g: 0.0,
        h: 0.1,
        k: 0.2,
        l: l_big,
        retrograde: RetrogradeFactor::Prograde,
    };
    let coe_circ = mee2coe(&mee_circ).expect("mee2coe circular large l");
    let coe_circ_ref = mee2coe(&ModifiedEquinoctialElements {
        l: l_red,
        ..mee_circ
    })
    .expect("mee2coe circular reduced l");
    assert_angle_close(
        "mee2coe large l arglat",
        coe_circ.arglat,
        coe_circ_ref.arglat,
        1.0e-14,
    );

    let mee_retro = ModifiedEquinoctialElements {
        retrograde: RetrogradeFactor::Retrograde,
        ..mee_circ
    };
    let coe_retro = mee2coe(&mee_retro).expect("mee2coe retrograde large l");
    let coe_retro_ref = mee2coe(&ModifiedEquinoctialElements {
        l: l_red,
        ..mee_retro
    })
    .expect("mee2coe retrograde reduced l");
    assert_angle_close(
        "mee2coe retrograde large l arglat",
        coe_retro.arglat,
        coe_retro_ref.arglat,
        1.0e-14,
    );
}

#[test]
fn hyperbolic_mee2eq_and_rv2eq_near_asymptote_match_mpmath() {
    // e = 1e6 with 1 + g sin(L) near 1e-3, 1e-6, and 2e-9: mee2eq evaluates
    // sinh(H) from f, g, and L without truncating L - varpi, and rv2eq accepts
    // the mee2rv state and evaluates sinh(H) from (r . v) / |h|.
    let data = mpmath_fixture();
    for row in data["mee_hyperbolic_near_asymptote"].as_array().unwrap() {
        let mee = ModifiedEquinoctialElements {
            p: hex_f64(&row["p"]),
            f: hex_f64(&row["f"]),
            g: hex_f64(&row["g"]),
            h: 0.0,
            k: 0.0,
            l: hex_f64(&row["l"]),
            retrograde: RetrogradeFactor::Prograde,
        };
        let mu = hex_f64(&row["mu"]);
        let eq = mee2eq(&mee).expect("hyperbolic mee2eq near asymptote");
        assert_ulps(
            "mee2eq near-asymptote lambda",
            eq.lambda,
            hex_f64(&row["lambda"]),
            4,
        );
        let (r, v) = mee2rv(&mee, mu).expect("mee2rv near asymptote");
        assert_vec_close(
            "mee2rv near-asymptote r",
            r,
            hex_vec3(&row["r"]),
            1.0e-15,
            0.0,
        );
        assert_vec_close(
            "mee2rv near-asymptote v",
            v,
            hex_vec3(&row["v"]),
            1.0e-15,
            0.0,
        );
        let eq_from_rv = rv2eq(
            hex_vec3(&row["r"]),
            hex_vec3(&row["v"]),
            mu,
            RetrogradeFactor::Prograde,
        )
        .expect("rv2eq accepts the mee2rv state");
        assert_rel_or_abs(
            "rv2eq near-asymptote lambda",
            eq_from_rv.lambda,
            hex_f64(&row["rv2eq_lambda"]),
            1.0e-14,
            0.0,
        );
    }
}

#[test]
fn opposite_equatorial_pole_is_rejected_consistently() {
    let mu = 398_600.441_8;

    // Inputs with hypot(p, q) > 2e10 sit within EQUATORIAL_INCL_TOL (1e-10) of
    // the singular opposite pole and must return Err(RetrogradePole) across
    // eq2coe, eq2rv, eq2mee, mee2coe, mee2rv, and mee2eq.
    for factor in [RetrogradeFactor::Prograde, RetrogradeFactor::Retrograde] {
        for &(h, k) in &[(0.0_f64, 0.5_f64), (0.0, 0.0)] {
            for &(p, q) in &[(2.01e10_f64, 0.0_f64), (1.5e10, 1.5e10)] {
                let eq = EquinoctialElements {
                    a: 7000.0,
                    h,
                    k,
                    p,
                    q,
                    lambda: 0.0,
                    retrograde: factor,
                };
                assert_eq!(eq2coe(&eq), Err(EquinoctialError::RetrogradePole));
                assert_eq!(eq2rv(&eq, mu), Err(EquinoctialError::RetrogradePole));
                assert_eq!(eq2mee(&eq), Err(EquinoctialError::RetrogradePole));

                let mee = ModifiedEquinoctialElements {
                    p: 7000.0 * (1.0 - h * h - k * k),
                    f: k,
                    g: h,
                    h: q,
                    k: p,
                    l: 0.0,
                    retrograde: factor,
                };
                assert_eq!(mee2coe(&mee), Err(EquinoctialError::RetrogradePole));
                assert_eq!(mee2rv(&mee, mu), Err(EquinoctialError::RetrogradePole));
                assert_eq!(mee2eq(&mee), Err(EquinoctialError::RetrogradePole));
            }

            // Just outside the singular pole (hypot = 1.9e10 -> delta_i ~ 1.05e-10),
            // eq2coe/mee2coe remain inclined and match eq2rv/mee2rv via coe2rv.
            let eq_ok = EquinoctialElements {
                a: 7000.0,
                h,
                k,
                p: 1.9e10,
                q: 0.0,
                lambda: 0.4,
                retrograde: factor,
            };
            let (r_eq, v_eq) = eq2rv(&eq_ok, mu).expect("near-pole non-singular eq2rv");
            let coe_eq = eq2coe(&eq_ok).expect("near-pole non-singular eq2coe");
            let (r_coe, v_coe) = coe2rv(&coe_eq, mu).expect("coe2rv from eq2coe");
            assert_vec_close("near-pole eq->coe->rv r", r_coe, r_eq, 1.0e-12, 1.0e-9);
            assert_vec_close("near-pole eq->coe->rv v", v_coe, v_eq, 1.0e-12, 1.0e-12);

            let mee_ok = eq2mee(&eq_ok).expect("near-pole non-singular eq2mee");
            let (r_mee, v_mee) = mee2rv(&mee_ok, mu).expect("near-pole non-singular mee2rv");
            let coe_mee = mee2coe(&mee_ok).expect("near-pole non-singular mee2coe");
            let (r_mc, v_mc) = coe2rv(&coe_mee, mu).expect("coe2rv from mee2coe");
            assert_vec_close("near-pole mee->coe->rv r", r_mc, r_mee, 1.0e-12, 1.0e-9);
            assert_vec_close("near-pole mee->coe->rv v", v_mc, v_mee, 1.0e-12, 1.0e-12);
        }
    }
}

/// Compare the defined fields of two element sets bit for bit.
fn assert_same_elements(label: &str, got: &ClassicalElements, want: &ClassicalElements) {
    assert_eq!(got.orbit_type, want.orbit_type, "{label} orbit_type");
    for (field, g, w) in [
        ("p", got.p, want.p),
        ("a", got.a, want.a),
        ("ecc", got.ecc, want.ecc),
        ("incl", got.incl, want.incl),
        ("raan", got.raan, want.raan),
        ("argp", got.argp, want.argp),
        ("nu", got.nu, want.nu),
        ("arglat", got.arglat, want.arglat),
        ("truelon", got.truelon, want.truelon),
        ("lonper", got.lonper, want.lonper),
    ] {
        assert_eq!(g.to_bits(), w.to_bits(), "{label}.{field}: {g:e} vs {w:e}");
    }
}

#[test]
fn documented_input_range_boundaries_and_refusals() {
    let mu = 398_600.441_8;
    let pro = RetrogradeFactor::Prograde;

    // State conversions accept |r|, |v|, and mu at both ends of their ranges and
    // refuse them outside.
    for (r, v, case_mu) in [
        ([1.0e-9, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0e-9),
        ([1.0e15, 0.0, 0.0], [0.0, 1.0e-9, 0.0], 1.0e-9),
        ([7000.0, 0.0, 0.0], [0.0, 1.0e9, 0.0], 1.0e15),
        ([7000.0, 0.0, 0.0], [0.0, 7.5, 0.0], 1.0e15),
    ] {
        assert!(
            rv2coe(r, v, case_mu).is_ok(),
            "rv2coe {r:?} {v:?} {case_mu}"
        );
        assert!(
            rv2mee(r, v, case_mu, pro).is_ok(),
            "rv2mee {r:?} {v:?} {case_mu}"
        );
    }
    let r0 = [7000.0, 0.0, 0.0];
    let v0 = [0.0, 7.5, 0.0];
    assert_eq!(
        rv2coe([0.9e-9, 0.0, 0.0], v0, mu),
        Err(ElementsError::ZeroPosition)
    );
    for (r, v, case_mu) in [
        ([1.1e15, 0.0, 0.0], v0, mu),
        (r0, [0.0, 0.9e-9, 0.0], mu),
        (r0, [0.0, 1.1e9, 0.0], mu),
        (r0, v0, 0.9e-9),
        (r0, v0, 1.1e15),
    ] {
        assert_eq!(
            rv2coe(r, v, case_mu),
            Err(ElementsError::DegenerateOrbit),
            "rv2coe {r:?} {v:?} {case_mu}"
        );
        assert_eq!(
            rv2eq(r, v, case_mu, pro),
            Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit))
        );
    }

    // ClassicalElements::new leaves a undefined outside the range of p and ecc.
    assert!(ClassicalElements::new(1.1e15, 0.1, 0.5, 0.0, 0.0, 0.0)
        .a
        .is_nan());
    assert!(ClassicalElements::new(0.9e-9, 0.1, 0.5, 0.0, 0.0, 0.0)
        .a
        .is_nan());
    assert!(ClassicalElements::new(-7000.0, 0.1, 0.5, 0.0, 0.0, 0.0)
        .a
        .is_nan());
    assert!(ClassicalElements::new(7000.0, 1.1e6, 0.5, 0.0, 0.0, 0.0)
        .a
        .is_nan());
    assert!(ClassicalElements::new(7000.0, 1.0, 0.5, 0.0, 0.0, 0.0)
        .a
        .is_infinite());

    // coe2rv accepts ecc = 1e6 and nu = 1e9 rad and refuses p, mu, ecc, and
    // angles outside the range.
    let base_coe = ClassicalElements::new(7000.0, 0.1, 0.5, 0.1, 0.2, 0.3);
    assert!(coe2rv(
        &ClassicalElements::new(7000.0, 1.0e6, 0.5, 0.1, 0.2, 0.0),
        mu
    )
    .is_ok());
    assert!(coe2rv(
        &ClassicalElements::new(7000.0, 0.1, 0.5, 0.1, 0.2, 1.0e9),
        mu
    )
    .is_ok());
    for (coe, case_mu) in [
        (base_coe, 1.1e15),
        (base_coe, 0.9e-9),
        (ClassicalElements::new(1.1e15, 0.1, 0.5, 0.1, 0.2, 0.3), mu),
        (ClassicalElements::new(0.9e-9, 0.1, 0.5, 0.1, 0.2, 0.3), mu),
        (
            ClassicalElements::new(7000.0, 1.1e6, 0.5, 0.1, 0.2, 0.3),
            mu,
        ),
        (
            ClassicalElements::new(7000.0, 0.1, 0.5, 0.1, 0.2, 1.1e9),
            mu,
        ),
    ] {
        assert_eq!(coe2rv(&coe, case_mu), Err(ElementsError::DegenerateOrbit));
    }

    // Scalar anomaly functions: eccentricity up to 1e6, elliptic anomalies up
    // to 1e9 rad, open-orbit mean anomalies up to 1e24.
    let inconsistent = |field| Err(AnomalyError::InconsistentElements { field });
    assert!(solve_kepler(1.0, 1.0e6).is_ok());
    assert_eq!(solve_kepler(1.0, 1.1e6).map(|_| ()), inconsistent("ecc"));
    assert!(solve_kepler(1.0e9, 0.5).is_ok());
    for m in [1.1e9, -1.1e9] {
        assert_eq!(solve_kepler(m, 0.5).map(|_| ()), inconsistent("mean_anom"));
        assert_eq!(
            mean_to_eccentric(m, 0.5).map(|_| ()),
            inconsistent("mean_anom")
        );
        assert_eq!(mean_to_true(m, 0.5).map(|_| ()), inconsistent("mean_anom"));
        assert_eq!(
            eccentric_to_mean(m, 0.5).map(|_| ()),
            inconsistent("ecc_anom")
        );
        assert_eq!(
            eccentric_to_true(m, 0.5).map(|_| ()),
            inconsistent("ecc_anom")
        );
        assert_eq!(
            true_to_eccentric(m, 0.5).map(|_| ()),
            inconsistent("true_anom")
        );
        assert_eq!(true_to_mean(m, 2.0).map(|_| ()), inconsistent("true_anom"));
    }
    for e in [1.0, 2.0, 1.0e6] {
        assert!(solve_kepler(1.0e24, e).is_ok());
        assert!(mean_to_true(-1.0e24, e).is_ok());
        assert_eq!(
            solve_kepler(1.1e24, e).map(|_| ()),
            inconsistent("mean_anom")
        );
        assert_eq!(
            mean_to_true(-1.1e24, e).map(|_| ()),
            inconsistent("mean_anom")
        );
    }
    // Barker anomalies up to 1e12 and hyperbolic anomalies up to 56.
    assert!(eccentric_to_mean(1.0e12, 1.0).is_ok());
    assert_eq!(
        eccentric_to_mean(1.1e12, 1.0).map(|_| ()),
        inconsistent("ecc_anom")
    );
    assert!(eccentric_to_true(-56.0, 1.0e6).is_ok());
    assert_eq!(
        eccentric_to_true(-56.5, 2.0).map(|_| ()),
        inconsistent("ecc_anom")
    );
    assert_eq!(
        true_to_eccentric(PI / 2.0, f64::MAX),
        Err(AnomalyError::InconsistentElements { field: "ecc" })
    );

    // propagate_kepler refuses mu, p, and dt outside the range, a swept
    // elliptic mean anomaly above 1e9 rad, and a hyperbolic mean anomaly above
    // 1e24.
    assert_eq!(
        propagate_kepler(&base_coe, 1.1e15, 60.0).map(|_| ()),
        inconsistent("mu")
    );
    assert_eq!(
        propagate_kepler(&base_coe, mu, 0.9e-9).map(|_| ()),
        inconsistent("dt")
    );
    assert_eq!(
        propagate_kepler(&base_coe, mu, 1.1e15).map(|_| ()),
        inconsistent("dt")
    );
    assert_eq!(
        propagate_kepler(
            &ClassicalElements::new(1.1e15, 0.1, 0.5, 0.1, 0.2, 0.3),
            mu,
            60.0
        )
        .map(|_| ()),
        inconsistent("p")
    );
    let fast_ell = ClassicalElements::new(1.5e-9, 0.5, 0.5, 0.1, 0.2, 0.3);
    assert_eq!(
        propagate_kepler(&fast_ell, 1.0e15, 1.0e-9).map(|_| ()),
        inconsistent("dt")
    );
    // |a| = 1e3 / (1e12 - 1) ~ 1e-9 km and n = sqrt(1e15 / |a|^3) ~ 1e21 rad/s.
    let fast_hyp = ClassicalElements::new(1.0e3, 1.0e6, 0.5, 0.1, 0.2, 0.3);
    assert!(propagate_kepler(&fast_hyp, 1.0e15, 100.0).is_ok());
    assert_eq!(
        propagate_kepler(&fast_hyp, 1.0e15, 1.0e4).map(|_| ()),
        inconsistent("dt")
    );

    // Equinoctial and MEE conversions refuse a, ecc, and angles outside the
    // range, and parabolic MEE at the asymptote.
    let anomaly = |error| Err(EquinoctialError::Anomaly(error));
    let eq_base = EquinoctialElements {
        a: 7000.0,
        h: 0.0,
        k: 0.1,
        p: 0.0,
        q: 0.0,
        lambda: 0.2,
        retrograde: pro,
    };
    let bad_eq_a = EquinoctialElements {
        a: 1.1e25,
        ..eq_base
    };
    let a_error = AnomalyError::InconsistentElements { field: "a" };
    assert_eq!(eq2coe(&bad_eq_a).map(|_| ()), anomaly(a_error));
    assert_eq!(eq2rv(&bad_eq_a, mu).map(|_| ()), anomaly(a_error));
    assert_eq!(eq2mee(&bad_eq_a).map(|_| ()), anomaly(a_error));
    let lambda_error = AnomalyError::InconsistentElements { field: "lambda" };
    let bad_eq_lam = EquinoctialElements {
        lambda: 1.1e9,
        ..eq_base
    };
    assert_eq!(eq2rv(&bad_eq_lam, mu).map(|_| ()), anomaly(lambda_error));
    let hyp_eq = EquinoctialElements {
        a: -7000.0,
        k: 2.0,
        ..eq_base
    };
    assert!(eq2rv(
        &EquinoctialElements {
            lambda: 1.0e24,
            ..hyp_eq
        },
        mu
    )
    .is_ok());
    assert_eq!(
        eq2rv(
            &EquinoctialElements {
                lambda: 1.1e24,
                ..hyp_eq
            },
            mu
        )
        .map(|_| ()),
        anomaly(lambda_error)
    );
    let mee_base = ModifiedEquinoctialElements {
        p: 7000.0,
        f: 0.1,
        g: 0.0,
        h: 0.0,
        k: 0.0,
        l: 0.2,
        retrograde: pro,
    };
    let l_error = AnomalyError::InconsistentElements { field: "l" };
    let bad_mee_l = ModifiedEquinoctialElements {
        l: 1.1e9,
        ..mee_base
    };
    assert_eq!(mee2rv(&bad_mee_l, mu).map(|_| ()), anomaly(l_error));
    assert_eq!(mee2coe(&bad_mee_l).map(|_| ()), anomaly(l_error));
    assert_eq!(mee2eq(&bad_mee_l).map(|_| ()), anomaly(l_error));
    let ecc_error = AnomalyError::InconsistentElements { field: "ecc" };
    let bad_mee_e = ModifiedEquinoctialElements {
        f: 1.1e6,
        ..mee_base
    };
    assert_eq!(mee2rv(&bad_mee_e, mu).map(|_| ()), anomaly(ecc_error));
    // Parabolic MEE: accepted short of the asymptote, refused at the double
    // nearest to its direction.
    let para_in = ModifiedEquinoctialElements {
        f: 1.0,
        l: PI - 1.0e-5,
        ..mee_base
    };
    assert!(mee2rv(&para_in, mu).is_ok());
    let para_out = ModifiedEquinoctialElements { l: PI, ..para_in };
    let degenerate = Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit));
    assert_eq!(mee2rv(&para_out, mu).map(|_| ()), degenerate);
    assert_eq!(mee2coe(&para_out).map(|_| ()), degenerate);
    assert_eq!(
        coe2eq(
            &ClassicalElements::new(7000.0, 0.1, 0.5, 0.1, 0.2, 1.1e9),
            pro
        )
        .map(|_| ()),
        anomaly(AnomalyError::InconsistentElements { field: "nu" })
    );
    assert_eq!(
        coe2mee(
            &ClassicalElements::new(7000.0, 1.1e6, 0.5, 0.1, 0.2, 0.3),
            pro
        )
        .map(|_| ()),
        anomaly(ecc_error)
    );
}

#[test]
fn negligible_components_and_same_directions() {
    let mu = 398_600.441_8;
    let pro = RetrogradeFactor::Prograde;

    // A component below 1e-20 times the length of its vector is treated as zero
    // (|r| ~ 7071 km, so 7.0e-17 km is negligible and 7.2e-17 km is not).
    let v = [0.0, 7.5, 1.0];
    let base = rv2coe([7000.0, 0.0, 1000.0], v, mu).unwrap();
    let tiny = rv2coe([7000.0, 7.0e-17, 1000.0], v, mu).unwrap();
    assert_same_elements("negligible r_y", &tiny, &base);
    // On a polar orbit a kept 7.2e-17 km component sets raan = 7.2e-17 / 7000.
    let polar_v = [0.0, 0.0, 7.5];
    assert_eq!(
        rv2coe([7000.0, 6.9e-17, 0.0], polar_v, mu).unwrap().raan,
        0.0
    );
    let kept = rv2coe([7000.0, 7.2e-17, 0.0], polar_v, mu).unwrap().raan;
    assert_rel_or_abs("kept r_y raan", kept, 7.2e-17 / 7000.0, 1.0e-14, 0.0);
    assert_eq!(
        rv2mee([7000.0, 7.0e-17, 1000.0], v, mu, pro),
        rv2mee([7000.0, 0.0, 1000.0], v, mu, pro)
    );

    // Pairs (f, g), (h, k), and (p, q) shorter than 1e-20, and components below
    // 1e-20 times their pair's length, are treated as zero.
    let mee = ModifiedEquinoctialElements {
        p: 7000.0,
        f: 0.1,
        g: 1.0e-22,
        h: 9.0e-21,
        k: 0.0,
        l: 0.3,
        retrograde: pro,
    };
    let mee_zero = ModifiedEquinoctialElements {
        g: 0.0,
        h: 0.0,
        ..mee
    };
    assert_eq!(mee2rv(&mee, mu), mee2rv(&mee_zero, mu));
    assert_eq!(mee2eq(&mee), mee2eq(&mee_zero));
    let eq = EquinoctialElements {
        a: 7000.0,
        h: 5.0e-21,
        k: 5.0e-21,
        p: 0.2,
        q: 1.0e-22,
        lambda: 0.3,
        retrograde: pro,
    };
    let eq_zero = EquinoctialElements {
        h: 0.0,
        k: 0.0,
        q: 0.0,
        ..eq
    };
    assert_eq!(eq2rv(&eq, mu), eq2rv(&eq_zero, mu));
    assert_eq!(eq2mee(&eq), eq2mee(&eq_zero));

    // Negligible (< 1e-20) ecc, incl, and angles are treated as zero across
    // classical, equinoctial, and propagation entry points.
    let coe_tiny = ClassicalElements::new(7000.0, 5.0e-21, 5.0e-21, 5.0e-21, 5.0e-21, 5.0e-21);
    let coe_zero = ClassicalElements::new(7000.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(coe2rv(&coe_tiny, mu), coe2rv(&coe_zero, mu));
    assert_eq!(coe2eq(&coe_tiny, pro), coe2eq(&coe_zero, pro));
    assert_eq!(coe2mee(&coe_tiny, pro), coe2mee(&coe_zero, pro));
    assert_eq!(propagate_kepler(&coe_tiny, mu, 0.0).unwrap().nu, 0.0);
    let eq_tiny_lam = EquinoctialElements {
        lambda: 5.0e-21,
        ..eq_zero
    };
    let eq_zero_lam = EquinoctialElements {
        lambda: 0.0,
        ..eq_zero
    };
    assert_eq!(eq2rv(&eq_tiny_lam, mu), eq2rv(&eq_zero_lam, mu));
    let mee_tiny_l = ModifiedEquinoctialElements {
        l: 5.0e-21,
        ..mee_zero
    };
    let mee_zero_l = ModifiedEquinoctialElements { l: 0.0, ..mee_zero };
    assert_eq!(mee2rv(&mee_tiny_l, mu), mee2rv(&mee_zero_l, mu));

    // Position and velocity within 1e-15 rad of one line are a rectilinear
    // trajectory; 2e-15 rad apart they are an orbit.
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [7.5, 7.5 * 5.0e-16, 0.0], mu),
        Err(ElementsError::DegenerateOrbit)
    );
    assert_eq!(
        rv2coe([7000.0, 0.0, 0.0], [-7.5, 7.5 * 5.0e-16, 0.0], mu),
        Err(ElementsError::DegenerateOrbit)
    );
    assert!(rv2coe([7000.0, 0.0, 0.0], [7.5, 7.5 * 2.0e-15, 0.0], mu).is_ok());
}

#[test]
fn near_parabolic_sizes_match_mpmath() {
    // p = a (1 - h^2 - k^2) and a = p / (1 - f^2 - g^2) from the components,
    // not from their rounded hypot, at e = 1 -+ 1.6e-9.
    let data = mpmath_fixture();
    for row in data["near_parabolic_sizes"].as_array().unwrap() {
        let (x, y) = (hex_f64(&row["x"]), hex_f64(&row["y"]));
        let eq = EquinoctialElements {
            a: hex_f64(&row["a"]),
            h: x,
            k: y,
            p: 0.1,
            q: 0.2,
            lambda: 0.3,
            retrograde: RetrogradeFactor::Prograde,
        };
        let want_p = hex_f64(&row["p_from_a"]);
        assert_ulps("eq2coe p", eq2coe(&eq).unwrap().p, want_p, 1);
        assert_ulps("eq2mee p", eq2mee(&eq).unwrap().p, want_p, 1);
        let mee = ModifiedEquinoctialElements {
            p: 1.0e4,
            f: x,
            g: y,
            h: 0.1,
            k: 0.2,
            l: 0.3,
            retrograde: RetrogradeFactor::Prograde,
        };
        let want_a = hex_f64(&row["a_from_p"]);
        assert_ulps("mee2coe a", mee2coe(&mee).unwrap().a, want_a, 1);
        assert_ulps("mee2eq a", mee2eq(&mee).unwrap().a, want_a, 1);
    }
}

#[test]
fn circular_equinoctial_angles_use_the_true_longitude() {
    // e = 5e-11 is classified circular; its argument of latitude is the angle
    // of the position, the true longitude L = lambda + 2 e sin(lambda - varpi)
    // + O(e^2), which mee2coe(eq2mee(eq)) also returns.
    let eq = EquinoctialElements {
        a: 7000.0,
        h: 3.0e-11,
        k: 4.0e-11,
        p: 0.1,
        q: 0.2,
        lambda: 1.0,
        retrograde: RetrogradeFactor::Prograde,
    };
    let coe = eq2coe(&eq).unwrap();
    assert_eq!(coe.orbit_type, OrbitType::CircularInclined);
    let via_mee = mee2coe(&eq2mee(&eq).unwrap()).unwrap();
    assert_angle_close("eq2coe arglat", coe.arglat, via_mee.arglat, 1.0e-15);
    let mean_arglat = libm::atan2(libm::sin(1.0 - coe.raan), libm::cos(1.0 - coe.raan));
    let true_shift = 2.0 * 5.0e-11 * libm::sin(1.0 - libm::atan2(3.0, 4.0));
    assert_angle_close(
        "arglat - mean arglat",
        angle_diff(coe.arglat, mean_arglat),
        true_shift.abs(),
        1.0e-15,
    );
}

#[test]
fn overflowing_equinoctial_pairs_are_refused() {
    let mu = 398_600.441_8;
    let ecc_err = Err(EquinoctialError::Anomaly(
        AnomalyError::InconsistentElements { field: "ecc" },
    ));
    let pole_err = Err(EquinoctialError::RetrogradePole);

    for factor in [RetrogradeFactor::Prograde, RetrogradeFactor::Retrograde] {
        for &(x, y) in &[
            (1.5e308_f64, 1.5e308_f64),
            (1.5e308, 1.0e308),
            (f64::MAX, f64::MAX),
            (-f64::MAX, f64::MAX),
        ] {
            let eq_ecc = EquinoctialElements {
                a: 7000.0,
                h: x,
                k: y,
                p: 0.0,
                q: 0.0,
                lambda: 0.5,
                retrograde: factor,
            };
            assert_eq!(eq2rv(&eq_ecc, mu).map(|_| ()), ecc_err);
            assert_eq!(eq2coe(&eq_ecc).map(|_| ()), ecc_err);
            assert_eq!(eq2mee(&eq_ecc).map(|_| ()), ecc_err);

            let eq_inc = EquinoctialElements {
                a: 7000.0,
                h: 0.0,
                k: 0.1,
                p: x,
                q: y,
                lambda: 0.5,
                retrograde: factor,
            };
            assert_eq!(eq2rv(&eq_inc, mu).map(|_| ()), pole_err);
            assert_eq!(eq2coe(&eq_inc).map(|_| ()), pole_err);
            assert_eq!(eq2mee(&eq_inc).map(|_| ()), pole_err);

            let mee_ecc = ModifiedEquinoctialElements {
                p: 7000.0,
                f: x,
                g: y,
                h: 0.0,
                k: 0.0,
                l: 0.5,
                retrograde: factor,
            };
            assert_eq!(mee2rv(&mee_ecc, mu).map(|_| ()), ecc_err);
            assert_eq!(mee2coe(&mee_ecc).map(|_| ()), ecc_err);
            assert_eq!(mee2eq(&mee_ecc).map(|_| ()), ecc_err);

            let mee_inc = ModifiedEquinoctialElements {
                p: 7000.0,
                f: 0.1,
                g: 0.0,
                h: x,
                k: y,
                l: 0.5,
                retrograde: factor,
            };
            assert_eq!(mee2rv(&mee_inc, mu).map(|_| ()), pole_err);
            assert_eq!(mee2coe(&mee_inc).map(|_| ()), pole_err);
            assert_eq!(mee2eq(&mee_inc).map(|_| ()), pole_err);
        }
    }
}

#[test]
fn hyperbolic_periapsis_near_pi_matches_across_branch_cut() {
    let mu = 398_600.441_8;

    // Hyperbolic flyby (r_p = 7000 km, e = 2, i = 0.8 rad) whose periapsis
    // longitude falls just past pi so h lies inside the negligible band.
    let r = [-6118.898111947725, -1046.0810198380027, 3234.934372678563];
    let v = [-1.9532047757587934, -10.751221278650098, -7.171122150185628];
    let eq = rv2eq(r, v, mu, RetrogradeFactor::Prograde).expect("rv2eq near pi");
    assert_eq!(eq.h, 0.0);
    assert!(eq.k < -1.9 && eq.lambda > 3.0);
    let (r_eq, v_eq) = eq2rv(&eq, mu).expect("eq2rv from rv2eq");
    assert_vec_close("flyby rv2eq->eq2rv r", r_eq, r, 1.0e-13, 1.0e-10);
    assert_vec_close("flyby rv2eq->eq2rv v", v_eq, v, 1.0e-13, 1.0e-13);
    let coe_from_eq = eq2coe(&eq).expect("eq2coe from rv2eq");
    let (r_coe, v_coe) = coe2rv(&coe_from_eq, mu).expect("coe2rv from eq2coe");
    assert_vec_close("flyby rv2eq->eq2coe->coe2rv r", r_coe, r, 1.0e-13, 1.0e-10);
    assert_vec_close("flyby rv2eq->eq2coe->coe2rv v", v_coe, v, 1.0e-13, 1.0e-13);
    let mee_from_eq = eq2mee(&eq).expect("eq2mee from rv2eq");
    let (r_mee, v_mee) = mee2rv(&mee_from_eq, mu).expect("mee2rv from eq2mee");
    assert_vec_close("flyby rv2eq->eq2mee->mee2rv r", r_mee, r, 1.0e-13, 1.0e-10);
    assert_vec_close("flyby rv2eq->eq2mee->mee2rv v", v_mee, v, 1.0e-13, 1.0e-13);
    let eq_via_mee = mee2eq(&rv2mee(r, v, mu, RetrogradeFactor::Prograde).unwrap()).unwrap();
    assert_eq!(eq.h, eq_via_mee.h);
    assert_rel_or_abs(
        "flyby lambda vs mee2eq",
        eq.lambda,
        eq_via_mee.lambda,
        1.0e-14,
        0.0,
    );

    // Classical-to-equinoctial with varpi just past pi for both retrograde
    // factors and multiple true anomalies.
    for (factor, raan) in [
        (RetrogradeFactor::Prograde, PI),
        (RetrogradeFactor::Retrograde, -PI),
    ] {
        for &nu in &[0.0_f64, 0.7, -0.5] {
            let coe = ClassicalElements::new(21_000.0, 2.0, 0.8, raan, 1.22465e-16, nu);
            let eq = coe2eq(&coe, factor).expect("coe2eq near pi");
            assert_eq!(eq.h, 0.0);
            assert_eq!(eq.k, -2.0);
            let (r_ref, v_ref) = coe2rv(&coe, mu).expect("coe2rv reference");
            let (r_got, v_got) = eq2rv(&eq, mu).expect("eq2rv from coe2eq");
            assert_vec_close("coe2eq->eq2rv r", r_got, r_ref, 1.0e-13, 1.0e-10);
            assert_vec_close("coe2eq->eq2rv v", v_got, v_ref, 1.0e-13, 1.0e-13);
            let coe_got = eq2coe(&eq).expect("eq2coe from coe2eq");
            assert_angle_close("coe2eq->eq2coe nu", coe_got.nu, nu, 1.0e-13);
            let mee_got = eq2mee(&eq).expect("eq2mee from coe2eq");
            assert_angle_close("coe2eq->eq2mee l", mee_got.l, PI + nu, 1.0e-13);
            let (r_mg, v_mg) = mee2rv(&mee_got, mu).expect("mee2rv from eq2mee");
            assert_vec_close("coe2eq->eq2mee->mee2rv r", r_mg, r_ref, 1.0e-13, 1.0e-10);
            assert_vec_close("coe2eq->eq2mee->mee2rv v", v_mg, v_ref, 1.0e-13, 1.0e-13);
        }
    }
}

#[test]
fn near_singular_pole_equinoctial_matches_mpmath() {
    let data = mpmath_fixture();
    for row in data["near_pole_equinoctial"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let r = hex_vec3(&row["r"]);
        let v = hex_vec3(&row["v"]);
        let mu = hex_f64(&row["mu"]);
        let factor = if row["factor"].as_i64().unwrap() == 1 {
            RetrogradeFactor::Prograde
        } else {
            RetrogradeFactor::Retrograde
        };

        let eq = rv2eq(r, v, mu, factor).unwrap_or_else(|e| panic!("rv2eq {name}: {e}"));
        let we = &row["eq"];
        assert_ulps(&format!("{name} eq.a"), eq.a, hex_f64(&we["a"]), 2);
        assert_ulps(&format!("{name} eq.p"), eq.p, hex_f64(&we["p"]), 2);
        assert_ulps(&format!("{name} eq.q"), eq.q, hex_f64(&we["q"]), 2);
        assert_rel_or_abs(
            &format!("{name} eq.h"),
            eq.h,
            hex_f64(&we["h"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} eq.k"),
            eq.k,
            hex_f64(&we["k"]),
            1.0e-14,
            1.0e-15,
        );
        assert_angle_close(
            &format!("{name} eq.lambda"),
            eq.lambda,
            hex_f64(&we["lambda"]),
            1.0e-14,
        );

        let mee = rv2mee(r, v, mu, factor).unwrap_or_else(|e| panic!("rv2mee {name}: {e}"));
        let wm = &row["mee"];
        assert_ulps(&format!("{name} mee.p"), mee.p, hex_f64(&wm["p"]), 2);
        assert_ulps(&format!("{name} mee.h"), mee.h, hex_f64(&wm["h"]), 2);
        assert_ulps(&format!("{name} mee.k"), mee.k, hex_f64(&wm["k"]), 2);
        assert_rel_or_abs(
            &format!("{name} mee.f"),
            mee.f,
            hex_f64(&wm["f"]),
            1.0e-14,
            1.0e-15,
        );
        assert_rel_or_abs(
            &format!("{name} mee.g"),
            mee.g,
            hex_f64(&wm["g"]),
            1.0e-14,
            1.0e-15,
        );
        assert_angle_close(&format!("{name} mee.l"), mee.l, hex_f64(&wm["l"]), 1.0e-14);

        let (re, ve) = eq2rv(&eq, mu).unwrap_or_else(|e| panic!("eq2rv {name}: {e}"));
        let (rm, vm) = mee2rv(&mee, mu).unwrap_or_else(|e| panic!("mee2rv {name}: {e}"));
        assert_vec_close(&format!("{name} eq2rv r"), re, r, 1.0e-13, 1.0e-10);
        assert_vec_close(&format!("{name} eq2rv v"), ve, v, 1.0e-13, 1.0e-13);
        assert_vec_close(&format!("{name} mee2rv r"), rm, r, 1.0e-13, 1.0e-10);
        assert_vec_close(&format!("{name} mee2rv v"), vm, v, 1.0e-13, 1.0e-13);
    }

    // Diagonal near-pole equinoctial axes (|h| == |k| ~ 1.4e10, delta_i ~ 1.01e-10):
    // ux = (1 + h^2 - k^2) / (1 + h^2 + k^2) = 1 / (1 + 2 h^2) must avoid
    // cancellation between h^2 and k^2.
    let h_diag = 1.400_000_000_123_456_7e10_f64;
    let mee_diag = ModifiedEquinoctialElements {
        p: 7000.0,
        f: 0.0,
        g: 0.0,
        h: h_diag,
        k: h_diag,
        l: 0.0,
        retrograde: RetrogradeFactor::Prograde,
    };
    let (r_diag, _) = mee2rv(&mee_diag, 398_600.441_8).expect("diagonal near-pole mee2rv");
    let want_rx = 7000.0 / (2.0 * h_diag * h_diag);
    assert_ulps("diagonal near-pole mee2rv r.x", r_diag[0], want_rx, 2);
}
