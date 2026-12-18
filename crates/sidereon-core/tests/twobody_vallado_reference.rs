//! Classical elements, anomalies, Kepler and relative motion, and equinoctial elements
//! against Vallado's Python reference code (`valladopy` 8605af6), run under
//! the portable libm preload and Netlib BLAS by
//! `fixtures-generators/astrodynamics/vallado.py`.

use serde_json::Value;
use sidereon_core::astro::equinoctial::{
    coe2eq, eq2coe, eq2rv, rv2eq, rv2mee, EquinoctialElements, EquinoctialError, RetrogradeFactor,
};
use sidereon_core::astro::relative::{cw_propagate, cw_stm};
use sidereon_core::astro::{
    coe2rv, eccentric_to_mean, eccentric_to_true, mean_to_eccentric, mean_to_true,
    propagate_kepler, rv2coe, solve_kepler, true_to_eccentric, true_to_mean, AnomalyError,
    CartesianState, ClassicalElements, OrbitType,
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

/// NumPy's `mod(x, 2*pi)`, the reduction Vallado applies.
fn numpy_mod(x: f64) -> f64 {
    let r = x % TWO_PI;
    if r == 0.0 {
        0.0
    } else if r < 0.0 {
        r + TWO_PI
    } else {
        r
    }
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
fn cw_stm_matches_vallado_hillsr_columns() {
    let data = vallado();
    let arcs = rows(&data["hillsr"], "arcs");
    assert_eq!(arcs.len(), 18);
    for arc in arcs {
        let (n, dt) = (word(&arc["n"]), word(&arc["dt"]));
        let stm = cw_stm(n, dt).unwrap();
        // The first six inputs are the unit states in position, velocity order.
        for j in 0..6 {
            for i in 0..6 {
                same(
                    &format!("n={n} dt={dt} STM[{i}][{j}]"),
                    stm[i][j],
                    word(&arc["output"][j][i]),
                );
            }
        }
    }
}

#[test]
fn cw_propagate_matches_vallado_hillsr() {
    let data = vallado();
    let hillsr = &data["hillsr"];
    let states = rows(hillsr, "states");
    assert_eq!(states.len(), 9);
    for arc in rows(hillsr, "arcs") {
        let (n, dt) = (word(&arc["n"]), word(&arc["dt"]));
        for (j, state) in states.iter().enumerate() {
            let r = std::array::from_fn(|i| word(&state[i]));
            let v = std::array::from_fn(|i| word(&state[i + 3]));
            let initial = CartesianState::new(42.0, r, v);
            let result = cw_propagate(&initial, n, dt).unwrap();
            same("epoch", result.epoch_tdb_seconds, 42.0 + dt);
            let components = result
                .position_array()
                .into_iter()
                .chain(result.velocity_array());
            for (i, value) in components.enumerate() {
                same(
                    &format!("n={n} dt={dt} state {j} component {i}"),
                    value,
                    word(&arc["output"][j][i]),
                );
            }
        }
    }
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
        if (ecc - 1.0).abs() < SMALL && row.get("mpmath").is_some() {
            // Beyond M near 3.87e15, atan(1.5 M) is binary64 pi/2 and newtonm's
            // Barker quotient 2 / tan(2w) is 2 / 0: D = inf and nu = pi.
            let out = words(&row["output"]);
            assert!(out[0].is_infinite() && out[1] == PI, "{name}");
            assert_barker(&name, &row["mpmath"], Some(eccentric), true_anom);
            continue;
        }
        if let Some(exact) = row.get("mpmath_nu") {
            // Above an eccentricity of 1.34e154 ecc^2 overflows: newtonm's
            // anomaly keeps Vallado's bits, and its true anomaly quotients are
            // infinite or NaN, so atan2 gives pi/2 or NaN.
            let out = words(&row["output"]);
            same(&format!("{name} E"), eccentric, out[0]);
            assert!(
                out[1].is_nan() || out[1].abs() == PI || out[1].abs() == PI / 2.0,
                "{name}: newtonm nu {}",
                out[1]
            );
            assert_half_angle(&name, exact, true_anom);
            continue;
        }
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

/// Where newtonm's Barker quotient divides by zero, the crate takes
/// `D = 2 sinh(t / 3)` with `t = asinh(1.5 M)`, or `ln 3 + ln M` where `1.5 M`
/// overflows; mpmath gives the root of `D + D^3/3 = M` and `2 atan D`. With
/// `u = 2^-53` and each libm call within one ulp (`2u`), `t` is within
/// `3u T + u` of `T = asinh(1.5 M)`, `t / 3` within `(4/3) u T + u / 3` of
/// `T / 3`, and `sinh` turns that absolute error into a relative one (times
/// `coth(T / 3) < 1.0001` from `M = 3.8e15`) before adding `2u`: at most
/// `(T + 4) eps |D|` with `eps = 2u`, and the parsed reference adds
/// `eps / 2`. The true anomaly `2 atan D` is within one ulp of `pi / 2` per
/// `atan`, doubled, plus `2 dD / (1 + D^2)` and the parsed reference's
/// half ulp of pi.
fn assert_barker(name: &str, reference: &Value, barker: Option<f64>, true_anom: f64) {
    let reference = reference.as_array().unwrap();
    let exact_d: f64 = reference[0].as_str().unwrap().parse().unwrap();
    let exact_nu: f64 = reference[1].as_str().unwrap().parse().unwrap();
    let eps = f64::EPSILON;
    let t = 3.0 * libm::asinh(exact_d / 2.0);
    let bound_d = (t + 5.0) * eps * exact_d.abs();
    let bound_nu = 3.0 * eps + 2.0 * bound_d / (1.0 + exact_d * exact_d);
    assert!(exact_d.is_finite(), "{name}");
    if let Some(d) = barker {
        assert!(
            (d - exact_d).abs() <= bound_d,
            "{name}: D {d:e} vs {exact_d:e}, bound {bound_d:e}"
        );
    }
    assert!(
        (true_anom - exact_nu).abs() <= bound_nu,
        "{name}: nu {true_anom} vs {exact_nu}, bound {bound_nu:e}"
    );
}

/// Where newtone's or newtonm's hyperbolic true anomaly quotients overflow,
/// the crate takes `nu = 2 atan(k tanh(H / 2))` with
/// `k = sqrt((e + 1) / (e - 1))`; mpmath gives that true anomaly reduced to
/// `[0, 2*pi)`, of newtone's `H` or of the iterate newtonm forms its true
/// anomaly from, one Newton step past the anomaly it returns, whose bits the
/// caller checks. With `u = 2^-53`, `sqrt`
/// correctly rounded and `tanh` and `atan` each within one ulp: the sum,
/// difference and quotient under `k` carry at most `3u` of rounding error,
/// so `k` is within `2.5u`; `tanh` adds `2u` and the product `u`, `5.5u` in
/// all. `atan` turns a relative error `d` of its argument into at most
/// `d / 2` and adds one ulp of a result below 2 (`2u`), which doubles to
/// `9.5u`. Reducing a negative result adds binary64 `2*pi` (within `4u` of
/// `2*pi`) and that sum carries at most `4u` of rounding error, and the
/// parsed reference adds half an ulp below `2*pi` (`4u`): `21.5u`, within
/// `11 eps`.
fn assert_half_angle(name: &str, reference: &Value, true_anom: f64) {
    let exact_nu: f64 = reference.as_str().unwrap().parse().unwrap();
    let bound = 11.0 * f64::EPSILON;
    assert!(
        (true_anom - exact_nu).abs() <= bound,
        "{name}: nu {true_anom} vs {exact_nu}, bound {bound:e}"
    );
}

/// Where newtone's mean anomaly is infinite, mpmath gives `e sinh(E) - E` or
/// Barker's `D + D^3/3`. Where that exceeds the binary64 range, from
/// `2^1024 - 2^970`, the parsed reference is infinite and the crate returns
/// `NonFinite { "mean_anom" }`.
///
/// Where the binary64 `e sinh(E)` overflows, the crate bounds
/// `M = e sinh(E) - E` in fixed point, from the series of `sinh` with each
/// term bounded below and above and the omitted terms below a third of the
/// last, at doubling precision until both bounds, rounded to nearest, agree:
/// the result is `M` rounded to nearest, within `u |M|` with `u = 2^-53`,
/// and infinite exactly where `M` is at or above the threshold.
///
/// Where `pow(D, 3)` overflows, from `|D|` near `5.6438e102`, `D` is below
/// `1e-205` of `D^3 / 3`. The crate takes `a = |D| 2^-64`, exact, and `a^2`
/// as an exact double word; `DWTimesFP3` and `DWDivFP3` add `2u^2` and
/// `3.5u^2`, so the double word is within `5.6u^2` of `a^3 / 3`. Its leading
/// word is it rounded to nearest, and the scaling by `2^192` is exact or
/// overflows where a value rounded with an unbounded exponent reaches
/// `2^1024`: the mean anomaly is within `(u + 6u^2) |M|` of `M`, and infinite
/// only within `6u^2` of the threshold or above it.
///
/// The reference as a word `hi` plus a remainder `lo` is within `1.1e-29` of
/// `M` relative to it, `hi` is within half an ulp of `M`, the difference of
/// the result and `hi` is exact, and subtracting `lo` adds `u^2 |M|`: the
/// error is within `(u + 1.2e-29) |hi|`. The generator raises for a row
/// within `1e-30` of the threshold relative to it, so the parsed reference
/// and the result fall on the side of it that `M` does.
fn assert_newtone_mean(name: &str, exact: &Value, mean: Result<f64, AnomalyError>) {
    let parsed: f64 = exact.as_str().unwrap().parse().unwrap();
    if parsed.is_infinite() {
        assert_eq!(
            mean,
            Err(AnomalyError::NonFinite { field: "mean_anom" }),
            "{name}"
        );
        return;
    }
    let (hi, lo) = reference(exact);
    let mean = mean.unwrap_or_else(|error| panic!("{name}: {error:?}"));
    let u = f64::EPSILON / 2.0;
    let bound = (u + 1.2e-29) * hi.abs();
    let error = ((mean - hi) - lo).abs();
    assert!(
        error <= bound,
        "{name}: M {mean:e} vs {hi:e} + {lo:e}, error {error:e}, bound {bound:e}"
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
        if mean.is_infinite() {
            // ecc sinh(E) or pow(D, 3) overflows: newtone's mean anomaly is
            // infinite.
            assert_newtone_mean(&name, &row["mpmath_mean"], eccentric_to_mean(e0, ecc));
        } else {
            same(
                &format!("{name} M"),
                eccentric_to_mean(e0, ecc).unwrap(),
                mean,
            );
        }
        if let Some(exact) = row.get("mpmath") {
            // ecc cosh(E) or sqrt(ecc^2 - 1) sinh(E) overflows: newtone's sine
            // and cosine are signed zeros, infinite or NaN, and its atan2
            // gives pi, pi/2 or NaN.
            assert!(
                out[1].is_nan() || out[1].abs() == PI || out[1].abs() == PI / 2.0,
                "{name}: newtone nu {}",
                out[1]
            );
            assert_half_angle(&name, exact, eccentric_to_true(e0, ecc).unwrap());
            continue;
        }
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

/// A 30-digit mpmath value as the binary64 nearest it and the decimal
/// remainder: `hi + lo` is within `1.1e-29` of the exact value relative to
/// it, from the roundings of the value and of `hi` to 30 digits and of the
/// remainder to binary64.
fn reference(json: &Value) -> (f64, f64) {
    let text = json.as_str().unwrap();
    let hi: f64 = text.parse().unwrap();
    let (digits, exponent) = decimal(text);
    let (hi_digits, hi_exponent) = decimal(&format!("{hi:.29e}"));
    let base = exponent.min(hi_exponent);
    let scaled = |digits: i128, exponent: i32| digits * 10_i128.pow((exponent - base) as u32);
    let remainder = scaled(digits, exponent) - scaled(hi_digits, hi_exponent);
    (hi, format!("{remainder}e{base}").parse().unwrap())
}

/// A decimal `[-]d.ddd[e[+-]x]` as integer digits and a power of ten.
fn decimal(text: &str) -> (i128, i32) {
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().unwrap()),
        None => (text, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}").parse().unwrap();
    (digits, exponent - fraction.len() as i32)
}

/// Where newtonnu's hyperbolic quotient `sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu))`
/// or its mean anomaly is infinite or NaN, the crate replaces `H`, and takes
/// `M = e sinh(H) - H`; mpmath gives both, and `H` is compared with its value
/// as a pair of binary64 words, within `1.1e-29 |H|`. With `u = 2^-53`, `sqrt`
/// correctly rounded, `sin` and `cos` within one ulp and `asinh` and `sinh`
/// within two:
///
/// Above an eccentricity of `1.34e154`, where `e^2` overflows, the crate
/// takes `H = asinh(q)` with `q = sqrt(1 - 1/e^2) sin(nu) / (1/e + cos(nu))`.
///
/// - Vallado's limit there is binary64 `pi/2`, below `pi/2`, so every accepted
///   `nu` has `cos(nu) > 2.8e-16`. `1/e` is below `7.5e-155`: the binary64
///   `1/e^2` is below `u`, the square root is exactly one, and the exact one
///   short of it by less than `3e-309`; and both terms of the denominator are
///   positive.
/// - `sin` carries `2u`, the denominator `3u` (`cos`'s `2u` and the sum's
///   `u`) and the quotient `u`, so `q` is within `6u` of the exact quotient
///   relative to it, `6.5u` with the second-order terms.
/// - `asinh` has slope `1 / sqrt(1 + q^2)`, so a relative error `d` of `q`
///   moves `H` by at most `d / (1 - d)`, below `7u`, and `asinh`'s two ulps of
///   a result below `|H| + 7u` add `4u (|H| + 7u)`. Up to Vallado's limit,
///   where `|H|` is 36.49, that is below `1.71e-14`.
///
/// Elsewhere, where `1 + e cos(nu)` evaluates to zero, the crate takes
/// `H = asinh(q)` with `q = sqrt((e - 1)(e + 1)) sin(z) / D`, `z = pi - |nu|`
/// and `D = 1 + e cos(nu)` evaluated in double-word arithmetic as
/// `e (1 - cos z) - (e - 1)`. The binary64 `e cos(nu)` is exactly -1 there,
/// so `|nu| > pi/2`, and `z` is in `(0, pi/2)`, above `1.4e-5`.
///
/// - `z` is binary64 `pi` less `|nu|`, exact, plus the other two parts of a
///   three-part `pi` within `1.2e-49` of it: within `1.0001 u^2` relative to
///   it. Joldes, Muller and Popescu (2017) bound the double-word operations
///   with a correctly rounded `fma`: `DWPlusFP` `2u^2`, `AccurateDWPlusDW`
///   `3u^2 + 13u^3`, `DWTimesFP3` `2u^2`, `DWTimesDW3` `5u^2` and `DWDivFP3`
///   `3.5u^2`. Its square `z^2` is within `7.01u^2`.
/// - `1 - cos z` is `(z^2 / 2) S_1` with `S_j = 1 - (z^2 / m_j) S_(j+1)`,
///   `m_j = (2j + 1)(2j + 2)`, and `S_17 = 1`, the series to `z^34 / 34!`;
///   the first omitted term is below `3.2e-35` of `1 - cos z` for `z` up to
///   `pi/2`. Each `S_j` lies in `[0.79, 1]`; the product and quotient add
///   `8.5u^2` to the error of `S_(j+1)`, which enters `S_j` scaled by
///   `(z^2 / m_j) / (1 - z^2 / m_j)`, at most 0.259, 0.090 and 0.047 for
///   `j` = 1, 2, 3 and 0.029 beyond, and the sum adds `2u^2`: `S_j` is within
///   `2.32u^2` for `j >= 4` and `4.98u^2` for `j = 1`. The last product adds
///   `5u^2`, and the error of `z^2` moves `1 - cos z` no more, relative to it,
///   since `(z / 2) cot(z / 2) <= 1`: `1 - cos z` is within `17.1u^2`.
/// - `e` times it adds `2u^2` and the difference `3u^2` of `D`, so the
///   double-word `D` is within `20u^2 (e (1 - cos z) / D) + 3u^2` of `D`
///   relative to it. Here `e (1 - cos z) = D + e - 1` and
///   `D = sqrt(e^2 - 1) |sin nu| / sinh|H|`, so
///   `e (1 - cos z) / D = 1 + sqrt((e - 1) / (e + 1)) sinh|H| / |sin nu|`.
/// - The square root carries `2.5u`, `sin` of the leading part of `z` `3.02u`,
///   and the product, the leading part of `D` and the quotient `3u`, so `q` is
///   within `rho = 20u^2 (e (1 - cos z) / D) + 3u^2 + 9u` relative to it.
///   `asinh` moves by at most `rho / (1 - rho)` and adds two ulps of a result
///   below `|H| + rho / (1 - rho)`.
/// - Where its double-word `D` is not above `2^-80` times `e (1 - cos z)`,
///   the crate bounds `D` in fixed-point interval arithmetic to `2^-106` of
///   it and takes `H = ln w - s ln 2`, with `D = d 2^s` (`d` in `[1, 2]`,
///   within `1.0000001u` of `D 2^-s`) and `w = 2 n / d` from the binary64
///   numerator `n` above. The double-word `D` is within `20u^2` of
///   `e (1 - cos z)` plus `3u^2 D` of `D`, so it takes this form wherever
///   `e (1 - cos z) / D` is `2^81` or more. `w` is within `8.6u` of
///   `2 q 2^s` relative to it, so `ln w` is within `8.7u` of
///   `ln(2q) + s ln 2`; `log` adds one ulp, at most `2u |ln w|`, with
///   `|ln w|` at most `|ln n| + ln 2 + 16u` for the numerator `n` formed
///   here; `s ln 2` is within `1.2u |s|`, with `|s|` at most
///   `|log2 D| + 1`; and the difference adds `u |H|` with these. `asinh(q)`
///   exceeds `ln(2q)` by less than `1 / (4 q^2)`, below `2^-162`.
/// - Every row whose `D` is positive must return `H`.
///
/// With `b` the bound on `H`, `e sinh(H) - H` moves by at most
/// `(e cosh(|H| + b) - 1) b`; `sinh`'s two ulps and the product add at most
/// `6u e sinh(|H| + b)`, and the difference and the parsed reference
/// `3u |M|`. Where the binary64 product overflows, the crate returns
/// `e sinh(H) - H` of its `H` rounded to nearest, within `u |M|` of it, and
/// `NonFinite { "mean_anom" }` only where that is at or above
/// `2^1024 - 2^970`, from which the parsed reference is infinite; every row
/// here has `M` on the side of that threshold that the crate's mean anomaly
/// is.
///
/// `coe2eq` adds this mean anomaly to the longitude of periapsis as summed.
fn assert_recovered_inverse(name: &str, ecc: f64, nu: f64, reference_value: &Value) {
    let reference_value = reference_value.as_array().unwrap();
    let (exact_h, exact_h_low) = reference(&reference_value[0]);
    let exact_m: f64 = reference_value[1].as_str().unwrap().parse().unwrap();
    let u = f64::EPSILON / 2.0;
    let representation = 1.1e-29 * exact_h.abs();

    let bound_h = if (ecc * ecc).is_finite() {
        let ratio = 1.0
            + ((ecc - 1.0) / (ecc + 1.0)).sqrt() * libm::sinh(exact_h.abs()) / libm::sin(nu).abs();
        if ratio < libm::ldexp(1.0, 81) {
            let rho = 20.0 * u * u * ratio + 3.0 * u * u + 9.0 * u;
            let shift = rho / (1.0 - rho);
            shift + 4.0 * u * (exact_h.abs() + shift) + representation
        } else {
            let numerator = ((ecc - 1.0) * (ecc + 1.0)).sqrt() * libm::sin(nu).abs();
            let denominator = numerator / libm::sinh(exact_h.abs());
            let log_w = libm::log(numerator).abs() + std::f64::consts::LN_2 + 16.0 * u;
            let exponent = libm::log2(denominator).abs() + 1.0;
            let sum = 8.7 * u + 2.0 * u * log_w + 1.2 * u * exponent + 1e-48;
            sum + u * (exact_h.abs() + sum) + representation
        }
    } else {
        7.0 * u + 4.0 * u * (exact_h.abs() + 7.0 * u) + representation
    };
    let h = true_to_eccentric(nu, ecc).unwrap_or_else(|error| panic!("{name}: {error:?}"));
    let error_h = ((h - exact_h) - exact_h_low).abs();
    assert!(
        error_h <= bound_h,
        "{name}: H {h} vs {exact_h}, error {error_h:e}, bound {bound_h:e}"
    );

    let mean = true_to_mean(nu, ecc);
    match mean {
        Ok(m) => {
            let h = exact_h.abs() + bound_h;
            let bound_m = (ecc * libm::cosh(h) - 1.0) * bound_h
                + 6.0 * u * ecc * libm::sinh(h)
                + 3.0 * u * exact_m.abs();
            assert!(
                (m - exact_m).abs() <= bound_m,
                "{name}: M {m:e} vs {exact_m:e}, bound {bound_m:e}"
            );
        }
        _ => {
            assert_eq!(
                mean,
                Err(AnomalyError::NonFinite { field: "mean_anom" }),
                "{name}"
            );
            assert!(exact_m.is_infinite(), "{name}: M {exact_m:e}");
        }
    }

    let coe = ClassicalElements::new(7000.0, ecc, 0.5, 0.25, 0.75, nu);
    match (coe2eq(&coe, RetrogradeFactor::Prograde), mean) {
        (Ok(eq), Ok(m)) => {
            assert!(eq.lambda.is_finite(), "{name}: lambda {}", eq.lambda);
            same(&format!("{name} lambda"), eq.lambda, (0.25 + 0.75) + m);
        }
        (Err(EquinoctialError::Anomaly(error)), Err(expected)) => {
            assert_eq!(error, expected, "{name}");
        }
        (eq, m) => panic!("{name}: coe2eq {eq:?} with mean anomaly {m:?}"),
    }
}

/// Where `1 + e cos(nu)` evaluates to zero below Vallado's limit but mpmath
/// gives a negative value, `nu` is beyond the asymptote and `H` undefined:
/// `true_to_eccentric`, `true_to_mean` and `coe2eq` return
/// `NonFinite { "ecc_anom" }`.
fn assert_beyond_asymptote(name: &str, ecc: f64, nu: f64, denominator: &Value) {
    let denominator: f64 = denominator.as_str().unwrap().parse().unwrap();
    assert!(denominator < 0.0, "{name}: 1 + e cos(nu) = {denominator:e}");
    let undefined = AnomalyError::NonFinite { field: "ecc_anom" };
    assert_eq!(true_to_eccentric(nu, ecc), Err(undefined), "{name}");
    assert_eq!(true_to_mean(nu, ecc), Err(undefined), "{name}");
    let coe = ClassicalElements::new(7000.0, ecc, 0.5, 0.25, 0.75, nu);
    match coe2eq(&coe, RetrogradeFactor::Prograde) {
        Err(EquinoctialError::Anomaly(error)) => assert_eq!(error, undefined, "{name}"),
        other => panic!("{name}: coe2eq {other:?}"),
    }
}

#[test]
fn true_anomaly_conversions_match_vallado_newtonnu() {
    let data = vallado();
    for row in rows(&data, "newtonnu") {
        let (ecc, nu) = (word(&row["ecc"]), word(&row["nu"]));
        let name = format!("ecc {ecc:e}, nu {nu:e}");
        let out = words(&row["output"]);
        if let Some(exact) = row.get("mpmath") {
            // 1 + e cos(nu) evaluates to zero a few ulps inside the
            // asymptote, or e^2 overflows above 1.34e154: newtonnu's anomaly
            // is infinite or NaN and its mean anomaly NaN.
            assert!(!(out[0].is_finite() && out[1].is_finite()), "{name}");
            assert_recovered_inverse(&name, ecc, nu, exact);
            continue;
        }
        if let Some(denominator) = row.get("mpmath_denominator") {
            // 1 + e cos(nu) evaluates to zero just beyond the asymptote.
            assert!(!(out[0].is_finite() && out[1].is_finite()), "{name}");
            assert_beyond_asymptote(&name, ecc, nu, denominator);
            continue;
        }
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

/// The propagated elements of `row`: the recorded angle placed in the field
/// the orbit type advances, or the crate's true anomaly where it is checked
/// against mpmath, with every other field kept.
fn propagated(row: &Value, coe: ClassicalElements, out: &ClassicalElements) -> ClassicalElements {
    let mut expected = coe;
    if row.get("mpmath").is_some() {
        expected.nu = out.nu;
        return expected;
    }
    let want = word(&row["output"]);
    match coe.orbit_type {
        OrbitType::CircularInclined => expected.arglat = want,
        OrbitType::CircularEquatorial => expected.truelon = want,
        _ => expected.nu = documented_range(want),
    }
    expected
}

fn same_elements(name: &str, out: &ClassicalElements, expected: &ClassicalElements) {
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

/// Elliptic and circular elements against Vallado's `pkepler` element update
/// with zero J2 and mean-motion-rate terms.
#[test]
fn propagate_kepler_matches_vallado_pkepler() {
    let data = vallado();
    let mut count = 0;
    for row in rows(&data, "propagate") {
        if row["routine"] != "pkepler" {
            continue;
        }
        let dt = word(&row["dt"]);
        let name = format!("{} dt {dt}", label(row));
        let coe = elements(row, word(&row["a"]));
        let out = propagate_kepler(&coe, word(&row["mu"]), dt).unwrap();
        same_elements(&name, &out, &propagated(row, coe, &out));
        count += 1;
    }
    assert_eq!(count, 150);
}

/// Regression lock. No Vallado routine advances hyperbolic or parabolic
/// elements: `pkepler` returns zero vectors for `a < 0` and reduces the mean
/// anomaly modulo `2*pi`. The recorded true anomaly composes Vallado's
/// `newtonnu` mean anomaly, the step `M = M0 + n dt` and Vallado's `newtonm`,
/// both pinned by their own grids above. `n` is `sqrt(mu / (-a)^3)` for a
/// hyperbola; for a parabola, differentiating Barker's `M = D + D^3/3` with
/// `D = tan(nu/2)`, `r = p (1 + D^2) / 2` and `r^2 dnu/dt = sqrt(mu p)` gives
/// `n = 2 sqrt(mu / p^3)`. Where `newtonm` does not converge, or its Barker
/// quotient divides by zero, the true anomaly is checked against mpmath
/// instead, and a parabolic state there stays finite.
#[test]
fn open_orbit_propagate_kepler_regression_lock() {
    let data = vallado();
    let mut count = 0;
    for row in rows(&data, "propagate") {
        if row["routine"] == "pkepler" {
            continue;
        }
        assert_eq!(row["routine"], "regression lock");
        let dt = word(&row["dt"]);
        let name = format!("{} dt {dt}", label(row));
        let coe = elements(row, word(&row["a"]));
        let mu = word(&row["mu"]);
        let out = propagate_kepler(&coe, mu, dt).unwrap();
        if row.get("mpmath").is_some() {
            if (coe.ecc - 1.0).abs() < SMALL {
                assert_barker(&name, &row["mpmath"], None, out.nu);
                let (r, v) = coe2rv(&out, mu).unwrap();
                assert!(r.iter().chain(&v).all(|x| x.is_finite()), "{name}");
            } else {
                assert_recovered(
                    &name,
                    coe.ecc,
                    word(&row["m"]),
                    &row["mpmath"],
                    None,
                    out.nu,
                );
            }
        }
        same_elements(&name, &out, &propagated(row, coe, &out));
        count += 1;
    }
    assert_eq!(count, 58);
}

/// Vallado's universal-variable `kepler` propagates the state that
/// [`propagate_kepler`] advances as elements, a different algorithm, so the
/// two agree to its 1e-10 s time tolerance and binary64 error: 1e-6 km and
/// 1e-9 km/s. An equatorial orbit also loses the inclination below the
/// `2^-26` rad that rv2coe's `acos(h_z / |h|)` resolves, up to `2^-26 |r|`
/// out of plane. For elliptic and circular orbits,
/// `propagate_kepler_matches_vallado_pkepler` pins the element path bit for
/// bit to Vallado's `pkepler` step. Hyperbolic and parabolic elements have no
/// Vallado element step: their `newtonnu` and `newtonm` conversions are
/// pinned to Vallado, the mean-motion step between them is the regression
/// lock `open_orbit_propagate_kepler_regression_lock`, and this comparison is
/// that step's only reference check.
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
        #[allow(clippy::disallowed_methods)] // literal exponent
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

fn factor(fr: &Value) -> RetrogradeFactor {
    if fr.as_i64().unwrap() > 0 {
        RetrogradeFactor::Prograde
    } else {
        RetrogradeFactor::Retrograde
    }
}

#[test]
fn rv2eq_and_rv2mee_match_vallado_rv2eq() {
    let data = vallado();
    for row in rows(&data, "rv2eq") {
        let name = label(row);
        let (r, v, mu) = (vector(&row["r"]), vector(&row["v"]), word(&row["mu"]));
        let out = words(&row["output"]);
        let [a, _mean_motion, af, ag, chi, psi, meanlon, truelon] = out[..] else {
            panic!("{name}: output length");
        };
        let eq = rv2eq(r, v, mu, factor(&row["fr"])).unwrap();
        same(&format!("{name} a"), eq.a, a);
        same(&format!("{name} k"), eq.k, af);
        same(&format!("{name} h"), eq.h, ag);
        same(&format!("{name} p"), eq.p, chi);
        same(&format!("{name} q"), eq.q, psi);
        same(&format!("{name} lambda"), eq.lambda, meanlon);

        let mee = rv2mee(r, v, mu, factor(&row["fr"])).unwrap();
        same(&format!("{name} mee p"), mee.p, word(&row["p"]));
        same(&format!("{name} f"), mee.f, af);
        same(&format!("{name} g"), mee.g, ag);
        same(&format!("{name} mee h"), mee.h, psi);
        same(&format!("{name} mee k"), mee.k, chi);
        same(&format!("{name} l"), mee.l, truelon);
    }
}

#[test]
fn rv2eq_cases_vallado_rejects() {
    let data = vallado();
    for row in rows(&data, "rv2eq_rejected") {
        let name = label(row);
        let (r, v, mu) = (vector(&row["r"]), vector(&row["v"]), word(&row["mu"]));
        let error = row["error"].as_str().unwrap();
        if error.starts_with("TypeError") {
            // Vallado's rv2eq unpacks the scalar argument of latitude of a
            // circular inclined orbit into (nu, m) and raises; the crate
            // takes that argument of latitude as both anomalies, and
            // `circular_inclined_equinoctial_regression_lock` locks it.
            rv2eq(r, v, mu, RetrogradeFactor::Prograde).unwrap();
            continue;
        }
        let out = words(&row["output"]);
        let [a, _mean_motion, af, ag, chi, psi, meanlon, truelon] = out[..] else {
            panic!("{name}: output length");
        };
        let mee = rv2mee(r, v, mu, RetrogradeFactor::Prograde).unwrap();
        same(&format!("{name} mee p"), mee.p, rv2coe(r, v, mu).unwrap().p);
        same(&format!("{name} f"), mee.f, af);
        same(&format!("{name} g"), mee.g, ag);
        same(&format!("{name} mee h"), mee.h, psi);
        same(&format!("{name} mee k"), mee.k, chi);
        same(&format!("{name} l"), mee.l, truelon);
        match error {
            // The equinoctial set has no finite semimajor axis on a parabola.
            "infinite semimajor axis" => assert_eq!(
                rv2eq(r, v, mu, RetrogradeFactor::Prograde),
                Err(EquinoctialError::ParabolicEquinoctial),
                "{name}"
            ),
            // Vallado's mean motion is NaN for a < 0 and it reduces the
            // hyperbolic mean longitude modulo 2*pi; the crate keeps the
            // unreduced value, which reduces to Vallado's. On an inbound
            // state Vallado's mean anomaly is infinite (see
            // rv2coe_matches_vallado) and its mean longitude NaN.
            "NaN mean motion" => {
                let eq = rv2eq(r, v, mu, RetrogradeFactor::Prograde).unwrap();
                same(&format!("{name} a"), eq.a, a);
                same(&format!("{name} k"), eq.k, af);
                same(&format!("{name} h"), eq.h, ag);
                same(&format!("{name} p"), eq.p, chi);
                same(&format!("{name} q"), eq.q, psi);
                if meanlon.is_nan() {
                    assert!(eq.lambda.is_finite(), "{name}");
                } else {
                    same(
                        &format!("{name} lambda"),
                        numpy_mod(eq.lambda + TWO_PI),
                        meanlon,
                    );
                }
            }
            other => panic!("{name}: unexpected {other}"),
        }
    }
}

#[test]
fn eq2rv_and_eq2coe_match_vallado_eq2rv() {
    let data = vallado();
    for row in rows(&data, "eq2rv") {
        let name = label(row);
        let e = words(&row["elements"]);
        let eq = EquinoctialElements {
            a: e[0],
            k: e[1],
            h: e[2],
            p: e[3],
            q: e[4],
            lambda: e[5],
            retrograde: factor(&row["fr"]),
        };
        let (r, v) = eq2rv(&eq, word(&row["mu"])).unwrap();
        let out = words(&row["output"]);
        for (axis, (got, want)) in r.iter().chain(&v).zip(&out).enumerate() {
            same(&format!("{name} component {axis}"), *got, *want);
        }

        // eq2coe returns the elements eq2rv passes to coe2rv.
        let passed = words(&row["coe2rv"]);
        let [p, ecc, incl, raan, argp, nu, arglat, truelon, lonper] = passed[..] else {
            panic!("{name}: coe2rv arguments");
        };
        let coe = eq2coe(&eq).unwrap();
        same(&format!("{name} p"), coe.p, p);
        same(&format!("{name} ecc"), coe.ecc, ecc);
        same(&format!("{name} incl"), coe.incl, incl);
        let circular = ecc < SMALL;
        let equatorial = incl < SMALL || (incl - PI).abs() < SMALL;
        let nan = f64::NAN;
        let (kind, expected) = match (circular, equatorial) {
            (false, false) => (
                OrbitType::EllipticalInclined,
                [raan, argp, nu, nan, nan, nan],
            ),
            (true, false) => (
                OrbitType::CircularInclined,
                [raan, nan, nan, arglat, nan, nan],
            ),
            (false, true) => (
                OrbitType::EllipticalEquatorial,
                [nan, nan, nu, nan, nan, lonper],
            ),
            (true, true) => (
                OrbitType::CircularEquatorial,
                [nan, nan, nan, nan, truelon, nan],
            ),
        };
        assert_eq!(coe.orbit_type, kind, "{name}");
        let got = [
            coe.raan,
            coe.argp,
            coe.nu,
            coe.arglat,
            coe.truelon,
            coe.lonper,
        ];
        for (index, (got, want)) in got.iter().zip(expected).enumerate() {
            same(
                &format!("{name} angle {index}"),
                *got,
                documented_range(want),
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

/// Regression lock. Vallado's `rv2eq` raises on a circular inclined orbit
/// and has no retrograde factor for an inclined one, and the pinned checkout
/// has no modified equinoctial routines. Orekit 13.1.10's `EquinoctialOrbit`
/// computes the prograde circular inclined set, from the unit angular
/// momentum and its own longitude arithmetic rather than Vallado's `rv2coe`
/// angles, so it does not give these bits; it has no retrograde factor or
/// modified equinoctial form.
#[test]
fn circular_inclined_equinoctial_regression_lock() {
    use sidereon_core::astro::equinoctial::{eq2mee, mee2coe, mee2eq, mee2rv};

    let deg = PI / 180.0;
    let circular = ClassicalElements {
        p: 7000.0,
        a: 7000.0,
        ecc: 0.0,
        incl: 51.6 * deg,
        raan: 80.0 * deg,
        argp: f64::NAN,
        nu: f64::NAN,
        arglat: 135.0 * deg,
        truelon: f64::NAN,
        lonper: f64::NAN,
        orbit_type: OrbitType::CircularInclined,
    };
    let (r, v) = coe2rv(&circular, VALLADO_MU).unwrap();
    let eq = rv2eq(r, v, VALLADO_MU, RetrogradeFactor::Prograde).unwrap();
    lock(
        "circular inclined rv2eq",
        &[eq.a, eq.h, eq.k, eq.p, eq.q, eq.lambda],
        &[
            0x40bb_57ff_ffff_fffe,
            0x3ca3_93f4_5a03_7c2f,
            0x3c7b_9df1_434f_d810,
            0x3fde_7801_e35c_9b71,
            0x3fb5_7d68_3128_cfc9,
            0x400e_0508_a4a6_c418,
        ],
    );

    let inclined = ClassicalElements::new(
        12000.0 * (1.0 - 0.1 * 0.1),
        0.1,
        150.0 * deg,
        45.0 * deg,
        10.0 * deg,
        250.0 * deg,
    );
    let retro = coe2eq(&inclined, RetrogradeFactor::Retrograde).unwrap();
    lock(
        "retrograde factor coe2eq",
        &[retro.a, retro.h, retro.k, retro.p, retro.q, retro.lambda],
        &[
            0x40c7_7000_0000_0000,
            0xbfad_5dfb_272d_425a,
            0x3fb4_f865_1411_3906,
            0x3fc8_4082_93b0_d4f0,
            0x3fc8_4082_93b0_d4f1,
            0x400f_8f72_7331_3b10,
        ],
    );

    let mee = eq2mee(&retro).unwrap();
    lock(
        "eq2mee",
        &[mee.p, mee.f, mee.g, mee.h, mee.k, mee.l],
        &[
            0x40c7_3400_0000_0000,
            0x3fb4_f865_1411_3906,
            0xbfad_5dfb_272d_425a,
            0x3fc8_4082_93b0_d4f1,
            0x3fc8_4082_93b0_d4f0,
            0x400e_0508_a4a6_c414,
        ],
    );
    let back = mee2eq(&mee).unwrap();
    lock(
        "mee2eq",
        &[back.a, back.h, back.k, back.p, back.q, back.lambda],
        &[
            0x40c7_7000_0000_0000,
            0xbfad_5dfb_272d_425a,
            0x3fb4_f865_1411_3906,
            0x3fc8_4082_93b0_d4f0,
            0x3fc8_4082_93b0_d4f1,
            0x400f_8f72_7331_3b10,
        ],
    );
    let coe = mee2coe(&mee).unwrap();
    lock(
        "mee2coe",
        &[coe.p, coe.a, coe.ecc, coe.incl, coe.raan, coe.argp, coe.nu],
        &[
            0x40c7_3400_0000_0000,
            0x40c7_7000_0000_0000,
            0x3fb9_9999_9999_999a,
            0x4004_f1a6_c638_d03f,
            0x3fe9_21fb_5444_2d18,
            0x3fc6_5718_4ae7_4488,
            0x4011_740a_fa84_ad89,
        ],
    );
    let (r, v) = mee2rv(&mee, VALLADO_MU).unwrap();
    lock(
        "mee2rv",
        &[r[0], r[1], r[2], v[0], v[1], v[2]],
        &[
            0xc0c1_7047_0532_ae75,
            0x40b7_13cc_fde1_39b9,
            0xc0b7_a8ea_b3f4_4a1c,
            0x400d_912d_b0da_77f9,
            0x4010_eaa4_bc17_80d7,
            0xbfcb_dd9f_7780_b317,
        ],
    );
}
