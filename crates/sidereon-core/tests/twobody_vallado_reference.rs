//! Classical elements, anomalies and Kepler propagation against Vallado's
//! Python reference code (`valladopy` 8605af6), run under the portable libm
//! preload and Netlib BLAS by `fixtures-generators/astrodynamics/vallado.py`.

use serde_json::Value;
use sidereon_core::astro::{
    coe2rv, eccentric_to_mean, eccentric_to_true, mean_to_eccentric, mean_to_true,
    propagate_kepler, rv2coe, solve_kepler, true_to_eccentric, true_to_mean, AnomalyError,
    ClassicalElements, OrbitType,
};

const PI: f64 = std::f64::consts::PI;
const TWO_PI: f64 = 2.0 * PI;
/// Vallado's `SMALL`.
const SMALL: f64 = 1.0e-10;
/// Vallado's `constants.MU` (km^3/s^2), which its `kepler` uses.
const VALLADO_MU: f64 = 398600.4415;

fn vallado() -> Value {
    serde_json::from_str(include_str!("fixtures/astrodynamics/vallado.json")).unwrap()
}

fn rows<'a>(data: &'a Value, key: &str) -> &'a [Value] {
    data[key].as_array().unwrap()
}

/// A recorded binary64 word.
fn word(json: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(json.as_str().unwrap(), 16).unwrap())
}

/// A recorded word, or NaN where Vallado leaves the value undefined.
fn maybe(json: &Value) -> f64 {
    if json.is_null() {
        f64::NAN
    } else {
        word(json)
    }
}

fn words(json: &Value) -> Vec<f64> {
    json.as_array().unwrap().iter().map(maybe).collect()
}

fn vector(json: &Value) -> [f64; 3] {
    std::array::from_fn(|i| word(&json[i]))
}

/// Bit equality, with NaN standing for an undefined value on both sides.
fn same(label: &str, got: f64, want: f64) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: got {got:e}, want NaN");
        return;
    }
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{label}: got {got:e} ({:016x}), want {want:e} ({:016x})",
        got.to_bits(),
        want.to_bits()
    );
}

/// The `[0, 2*pi)` range the crate documents for these angles, applied to
/// Vallado's `(-pi, pi]` or `[0, 2*pi]` value.
fn documented_range(angle: f64) -> f64 {
    angle.rem_euclid(TWO_PI)
}

fn orbit_type(name: &str) -> OrbitType {
    match name {
        "elliptical_inclined" => OrbitType::EllipticalInclined,
        "elliptical_equatorial" => OrbitType::EllipticalEquatorial,
        "circular_inclined" => OrbitType::CircularInclined,
        "circular_equatorial" => OrbitType::CircularEquatorial,
        other => panic!("unknown orbit type {other}"),
    }
}

/// Elements recorded as `[p, ecc, incl, raan, argp, nu, arglat, truelon, lonper]`.
fn elements(row: &Value, a: f64) -> ClassicalElements {
    let e = words(&row["elements"]);
    ClassicalElements {
        p: e[0],
        a,
        ecc: e[1],
        incl: e[2],
        raan: e[3],
        argp: e[4],
        nu: e[5],
        arglat: e[6],
        truelon: e[7],
        lonper: e[8],
        orbit_type: orbit_type(row["orbit_type"].as_str().unwrap()),
    }
}

fn label(row: &Value) -> String {
    row["name"].as_str().unwrap_or("").to_string()
}

#[test]
fn rv2coe_matches_vallado() {
    let data = vallado();
    for row in rows(&data, "rv2coe") {
        let name = label(row);
        let mu = word(&row["mu"]);
        let coe = rv2coe(vector(&row["r"]), vector(&row["v"]), mu).unwrap();
        let out = words(&row["output"]);
        let [p, a, ecc, incl, raan, argp, nu, m, arglat, truelon, lonper] = out[..] else {
            panic!("{name}: output length");
        };
        let kind = orbit_type(row["orbit_type"].as_str().unwrap());
        assert_eq!(coe.orbit_type, kind, "{name}");
        same(&format!("{name} p"), coe.p, p);
        same(&format!("{name} a"), coe.a, a);
        same(&format!("{name} ecc"), coe.ecc, ecc);
        same(&format!("{name} incl"), coe.incl, incl);
        same(&format!("{name} argp"), coe.argp, argp);
        same(&format!("{name} nu"), coe.nu, nu);
        let equatorial = matches!(
            kind,
            OrbitType::EllipticalEquatorial | OrbitType::CircularEquatorial
        );
        // Vallado returns the node of an equatorial orbit whose node vector
        // exceeds 1e-10, and the argument of latitude of an elliptical
        // inclined orbit; the crate documents both fields as NaN there.
        same(
            &format!("{name} raan"),
            coe.raan,
            if equatorial { f64::NAN } else { raan },
        );
        same(
            &format!("{name} arglat"),
            coe.arglat,
            if kind == OrbitType::CircularInclined {
                arglat
            } else {
                f64::NAN
            },
        );
        same(
            &format!("{name} truelon"),
            coe.truelon,
            documented_range(truelon),
        );
        same(
            &format!("{name} lonper"),
            coe.lonper,
            documented_range(lonper),
        );
        // rv2coe's mean anomaly is newtonnu of its true anomaly, NaN where the
        // true anomaly is undefined.
        match true_to_mean(coe.nu, coe.ecc) {
            Ok(mean) if !m.is_finite() => {
                // newtonnu takes rv2coe's [0, 2*pi) true anomaly unwrapped, so
                // every inbound hyperbolic or parabolic state fails its
                // asymptote or 168-degree test, giving infinity (NaN once
                // reduced below unit eccentricity). The crate wraps an
                // open-orbit true anomaly to (-pi, pi] first, the path the
                // newtonnu grid pins.
                assert!(coe.ecc > 1.0 - SMALL && coe.nu > PI, "{name}");
                same(
                    &format!("{name} m"),
                    mean,
                    true_to_mean(coe.nu - TWO_PI, coe.ecc).unwrap(),
                );
            }
            Ok(mean) => same(&format!("{name} m"), mean, m),
            Err(AnomalyError::NonFinite { field: "true_anom" }) => assert!(m.is_nan(), "{name}"),
            Err(error) => panic!("{name}: {error}"),
        }
    }
}

#[test]
fn coe2rv_matches_vallado() {
    let data = vallado();
    for row in rows(&data, "coe2rv") {
        let name = label(row);
        let (r, v) = coe2rv(&elements(row, f64::NAN), word(&row["mu"])).unwrap();
        let out = words(&row["output"]);
        for (axis, (got, want)) in r.iter().chain(&v).zip(&out).enumerate() {
            same(&format!("{name} component {axis}"), *got, *want);
        }
    }
}

fn elliptic(ecc: f64) -> bool {
    !(ecc - 1.0 > SMALL || (ecc - 1.0).abs() < SMALL)
}

#[test]
fn mean_anomaly_conversions_match_vallado_newtonm() {
    let data = vallado();
    for row in rows(&data, "newtonm") {
        let (ecc, m) = (word(&row["ecc"]), word(&row["m"]));
        let name = format!("ecc {ecc:e}, M {m:e}");
        let solution = solve_kepler(m, ecc).unwrap();
        let eccentric = mean_to_eccentric(m, ecc).unwrap();
        let true_anom = mean_to_true(m, ecc).unwrap();
        same(&format!("{name} E"), eccentric, solution.anomaly);
        if row["converged"].as_bool().unwrap() {
            let out = words(&row["output"]);
            let e0 = if elliptic(ecc) {
                documented_range(out[0])
            } else {
                out[0]
            };
            same(&format!("{name} E"), eccentric, e0);
            same(&format!("{name} nu"), true_anom, documented_range(out[1]));
            continue;
        }
        assert_recovered(&name, ecc, m, &row["mpmath"], Some(eccentric), true_anom);
    }
}

/// Where newtonm's 51 Newton steps end unconverged from its seed `M -/+ e`
/// (or overflow), the Halley recovery solves `e sinh H - H = M`; mpmath gives
/// the exact `H` and true anomaly. The recovery stops at a residual of
/// `1e-12 + 1e-14 |M|`, the residual is evaluated to `4 eps (|M| + |H|)`, and
/// dividing by the slope `e cosh H - 1` bounds the error in `H`; the parsed
/// reference adds `eps |H|`. The true anomaly moves by
/// `sqrt(e^2 - 1) / (e cosh H - 1)` per unit `H`, and its sine-cosine
/// evaluation adds at most `32 eps`.
fn assert_recovered(
    name: &str,
    ecc: f64,
    mean: f64,
    reference: &Value,
    hyperbolic: Option<f64>,
    true_anom: f64,
) {
    let reference = reference.as_array().unwrap();
    let exact_h: f64 = reference[0].as_str().unwrap().parse().unwrap();
    let exact_nu: f64 = reference[1].as_str().unwrap().parse().unwrap();
    let eps = f64::EPSILON;
    let slope = ecc * libm::cosh(exact_h) - 1.0;
    let bound_h = (1.0e-12 + 1.0e-14 * mean.abs() + 4.0 * eps * (mean.abs() + exact_h.abs()))
        / slope
        + eps * exact_h.abs();
    let bound_nu = ((ecc * ecc - 1.0).sqrt() / slope) * bound_h + 32.0 * eps;
    if let Some(h) = hyperbolic {
        assert!(
            (h - exact_h).abs() <= bound_h,
            "{name}: H {h} vs {exact_h}, bound {bound_h:e}"
        );
    }
    let nu_error = (true_anom - exact_nu + PI).rem_euclid(TWO_PI) - PI;
    assert!(
        nu_error.abs() <= bound_nu,
        "{name}: nu {true_anom} vs {exact_nu}, bound {bound_nu:e}"
    );
}

#[test]
fn eccentric_anomaly_conversions_match_vallado_newtone() {
    let data = vallado();
    for row in rows(&data, "newtone") {
        let (ecc, e0) = (word(&row["ecc"]), word(&row["e0"]));
        let name = format!("ecc {ecc:e}, E {e0:e}");
        let out = words(&row["output"]);
        let mean = if elliptic(ecc) {
            documented_range(out[0])
        } else {
            out[0]
        };
        same(
            &format!("{name} M"),
            eccentric_to_mean(e0, ecc).unwrap(),
            mean,
        );
        // newtone's hyperbolic sine lacks the sign newtonm gives it, so its
        // true anomaly is the negation of the one newtonm forms; negating the
        // sine negates atan2 exactly.
        let nu = if ecc - 1.0 > SMALL { -out[1] } else { out[1] };
        same(
            &format!("{name} nu"),
            eccentric_to_true(e0, ecc).unwrap(),
            documented_range(nu),
        );
    }
}

#[test]
fn true_anomaly_conversions_match_vallado_newtonnu() {
    let data = vallado();
    for row in rows(&data, "newtonnu") {
        let (ecc, nu) = (word(&row["ecc"]), word(&row["nu"]));
        let name = format!("ecc {ecc:e}, nu {nu:e}");
        let out = words(&row["output"]);
        if out[0].is_infinite() {
            if (ecc - 1.0).abs() <= SMALL {
                // newtonnu stops at a parabolic true anomaly of 168 degrees;
                // the anomaly is defined up to pi and the crate's 4.3.0
                // domain applies. Regression lock.
                lock(
                    &name,
                    &[
                        true_to_eccentric(nu, ecc).unwrap(),
                        true_to_mean(nu, ecc).unwrap(),
                    ],
                    &[0x402c_33ed_50b8_8777, 0x408d_a653_73b9_f972],
                );
            } else {
                assert!(
                    matches!(
                        true_to_eccentric(nu, ecc),
                        Err(AnomalyError::BeyondAsymptote { .. })
                    ),
                    "{name}"
                );
                assert!(
                    matches!(
                        true_to_mean(nu, ecc),
                        Err(AnomalyError::BeyondAsymptote { .. })
                    ),
                    "{name}"
                );
            }
            continue;
        }
        let e0 = if ecc < 1.0 {
            documented_range(out[0])
        } else {
            out[0]
        };
        same(
            &format!("{name} E"),
            true_to_eccentric(nu, ecc).unwrap(),
            e0,
        );
        same(&format!("{name} M"), true_to_mean(nu, ecc).unwrap(), out[1]);
    }
}

#[test]
fn propagate_kepler_matches_vallado() {
    let data = vallado();
    for row in rows(&data, "propagate") {
        let dt = word(&row["dt"]);
        let name = format!("{} dt {dt}", label(row));
        let coe = elements(row, word(&row["a"]));
        let out = propagate_kepler(&coe, word(&row["mu"]), dt).unwrap();
        let mut expected = coe;
        if row.get("mpmath").is_some() {
            // newtonm does not converge on the advanced hyperbolic mean anomaly.
            assert_recovered(
                &name,
                coe.ecc,
                word(&row["m"]),
                &row["mpmath"],
                None,
                out.nu,
            );
            expected.nu = out.nu;
        } else {
            let want = word(&row["output"]);
            match coe.orbit_type {
                OrbitType::CircularInclined => expected.arglat = want,
                OrbitType::CircularEquatorial => expected.truelon = want,
                _ => expected.nu = documented_range(want),
            }
        }
        assert_eq!(out.orbit_type, expected.orbit_type, "{name}");
        for (field, got, want) in [
            ("p", out.p, expected.p),
            ("a", out.a, expected.a),
            ("ecc", out.ecc, expected.ecc),
            ("incl", out.incl, expected.incl),
            ("raan", out.raan, expected.raan),
            ("argp", out.argp, expected.argp),
            ("nu", out.nu, expected.nu),
            ("arglat", out.arglat, expected.arglat),
            ("truelon", out.truelon, expected.truelon),
            ("lonper", out.lonper, expected.lonper),
        ] {
            same(&format!("{name} {field}"), got, want);
        }
    }
}

/// Vallado's universal-variable `kepler` propagates the state that
/// [`propagate_kepler`] advances as elements, a different algorithm, so the
/// two agree to its 1e-10 s time tolerance and binary64 error: 1e-6 km and
/// 1e-9 km/s. An equatorial orbit also loses the inclination below the
/// `2^-26` rad that rv2coe's `acos(h_z / |h|)` resolves, up to `2^-26 |r|`
/// out of plane. `propagate_kepler_matches_vallado` pins the element path
/// bit for bit to Vallado's `pkepler` step and `newtonm`.
#[test]
fn propagate_kepler_agrees_with_vallado_universal_variables() {
    let data = vallado();
    for row in rows(&data, "kepler") {
        let dt = word(&row["dt"]);
        let name = format!("{} dt {dt}", label(row));
        let coe = rv2coe(vector(&row["r"]), vector(&row["v"]), VALLADO_MU).unwrap();
        let out = propagate_kepler(&coe, VALLADO_MU, dt).unwrap();
        let (r, v) = coe2rv(&out, VALLADO_MU).unwrap();
        let want = words(&row["output"]);
        let equatorial = matches!(
            coe.orbit_type,
            OrbitType::EllipticalEquatorial | OrbitType::CircularEquatorial
        );
        let resolution = if equatorial { 2.0_f64.powi(-26) } else { 0.0 };
        let r_norm = want[..3].iter().map(|x| x * x).sum::<f64>().sqrt();
        let v_norm = want[3..].iter().map(|x| x * x).sum::<f64>().sqrt();
        for axis in 0..3 {
            assert!(
                (r[axis] - want[axis]).abs() <= 1.0e-6 + resolution * r_norm,
                "{name} r[{axis}]: {} vs {}",
                r[axis],
                want[axis]
            );
            assert!(
                (v[axis] - want[axis + 3]).abs() <= 1.0e-9 + resolution * v_norm,
                "{name} v[{axis}]: {} vs {}",
                v[axis],
                want[axis + 3]
            );
        }
    }
}

fn lock(label: &str, got: &[f64], want: &[u64]) {
    let words: Vec<String> = got
        .iter()
        .map(|x| format!("0x{:016x}", x.to_bits()))
        .collect();
    assert_eq!(
        got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        want,
        "{label}: [{}]",
        words.join(", ")
    );
}
