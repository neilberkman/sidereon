//! The two-body conversions return the nearest double to the exact result.
//!
//! `fixtures/astrodynamics/twobody_rounded.bits` holds results computed with
//! 1400-bit arithmetic for ordinary orbits and for edges of the supported input
//! range: circular, equatorial, polar, near-parabolic, and hyperbolic orbits,
//! states in short decimal numbers, large angles, and both ends of every range.
//! Its last cases have an exact result midway between two doubles, computed with
//! rational arithmetic, where the double with the even last bit is right.

use sidereon_core::astro::{
    coe2eq, coe2mee, coe2rv, eccentric_to_mean, eccentric_to_true, eq2coe, eq2mee, eq2rv,
    mean_to_eccentric, mean_to_true, mee2coe, mee2eq, mee2rv, propagate_kepler, rv2coe, rv2eq,
    rv2mee, solve_kepler, true_to_eccentric, true_to_mean, ClassicalElements, EquinoctialElements,
    ModifiedEquinoctialElements, RetrogradeFactor,
};

fn value(word: &str) -> f64 {
    if word == "-" {
        f64::NAN
    } else {
        f64::from_bits(u64::from_str_radix(word, 16).expect("hexadecimal bits"))
    }
}

/// `p, a, ecc, incl, raan, argp, nu` of an inclined orbit.
fn coe(x: &[f64]) -> ClassicalElements {
    ClassicalElements {
        a: x[1],
        ..ClassicalElements::new(x[0], x[2], x[3], x[4], x[5], x[6])
    }
}

fn coe_values(c: ClassicalElements) -> Vec<f64> {
    vec![
        c.p, c.a, c.ecc, c.incl, c.raan, c.argp, c.nu, c.arglat, c.truelon, c.lonper,
    ]
}

fn eq_values(e: EquinoctialElements) -> Vec<f64> {
    vec![e.a, e.h, e.k, e.p, e.q, e.lambda]
}

fn mee_values(m: ModifiedEquinoctialElements) -> Vec<f64> {
    vec![m.p, m.f, m.g, m.h, m.k, m.l]
}

fn evaluate(name: &str, x: &[f64]) -> Vec<f64> {
    let retrograde = if name.ends_with('-') {
        RetrogradeFactor::Retrograde
    } else {
        RetrogradeFactor::Prograde
    };
    let vec3 = |i: usize| [x[i], x[i + 1], x[i + 2]];
    let eq = || EquinoctialElements {
        a: x[0],
        h: x[1],
        k: x[2],
        p: x[3],
        q: x[4],
        lambda: x[5],
        retrograde,
    };
    let mee = || ModifiedEquinoctialElements {
        p: x[0],
        f: x[1],
        g: x[2],
        h: x[3],
        k: x[4],
        l: x[5],
        retrograde,
    };
    match name.trim_end_matches('-') {
        "mean_to_eccentric" => vec![mean_to_eccentric(x[0], x[1]).unwrap()],
        "mean_to_true" => vec![mean_to_true(x[0], x[1]).unwrap()],
        "eccentric_to_mean" => vec![eccentric_to_mean(x[0], x[1]).unwrap()],
        "eccentric_to_true" => vec![eccentric_to_true(x[0], x[1]).unwrap()],
        "true_to_eccentric" => vec![true_to_eccentric(x[0], x[1]).unwrap()],
        "true_to_mean" => vec![true_to_mean(x[0], x[1]).unwrap()],
        "propagate_kepler" => vec![propagate_kepler(&coe(x), x[7], x[8]).unwrap().nu],
        "semi_major_axis" => vec![ClassicalElements::new(x[0], x[1], 0.5, 0.5, 0.5, 0.5).a],
        "rv2coe" => coe_values(rv2coe(vec3(0), vec3(3), x[6]).unwrap()),
        "rv2eq" => eq_values(rv2eq(vec3(0), vec3(3), x[6], retrograde).unwrap()),
        "rv2mee" => mee_values(rv2mee(vec3(0), vec3(3), x[6], retrograde).unwrap()),
        "coe2rv" => coe2rv(&coe(x), x[7]).map(|(r, v)| [r, v].concat()).unwrap(),
        "eq2rv" => eq2rv(&eq(), x[6]).map(|(r, v)| [r, v].concat()).unwrap(),
        "mee2rv" => mee2rv(&mee(), x[6]).map(|(r, v)| [r, v].concat()).unwrap(),
        "coe2eq" => eq_values(coe2eq(&coe(x), retrograde).unwrap()),
        "coe2mee" => mee_values(coe2mee(&coe(x), retrograde).unwrap()),
        "eq2coe" => coe_values(eq2coe(&eq()).unwrap()),
        "mee2coe" => coe_values(mee2coe(&mee()).unwrap()),
        "eq2mee" => mee_values(eq2mee(&eq()).unwrap()),
        "mee2eq" => eq_values(mee2eq(&mee()).unwrap()),
        other => panic!("unknown conversion {other}"),
    }
}

#[test]
fn conversions_return_the_nearest_double() {
    let text = include_str!("fixtures/astrodynamics/twobody_rounded.bits");
    let mut cases = 0;
    for line in text.lines().filter(|line| !line.starts_with('#')) {
        let (input, output) = line.split_once(" = ").expect("inputs = outputs");
        let mut words = input.split(' ');
        let name = words.next().expect("conversion");
        let x: Vec<f64> = words.map(value).collect();
        let want: Vec<f64> = output.split(' ').map(value).collect();
        let got = evaluate(name, &x);
        assert_eq!(got.len(), want.len(), "{name}");
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                "{name}{x:?} output {i}: got {got:e}, nearest double {want:e}"
            );
        }
        cases += 1;
    }
    assert!(cases > 1000, "{cases} cases");
}

/// The periapsis of these hyperbolas is so close to the `-x` axis that rounding
/// decides the sign of `h`, and with it whether the longitude of periapsis in the
/// unreduced `lambda` is next to `pi` or to `-pi`. A turn more gives the next
/// double. The values are from 500-bit arithmetic.
#[test]
fn hyperbolas_with_the_apsis_next_to_minus_x_have_the_right_turn() {
    for (r, v, [a, h, k, lambda]) in [
        (
            [551040563.8999627, -99999999998486.16, 0.0],
            [0.00014288023683150744, -25.929155891797016, 0.0],
            [
                -0.0014873844691125266,
                -2.51313071028749e-15,
                -181474.7544320485,
                6.723211252815558e16,
            ],
        ),
        (
            [677374213.9603044, -99999999997710.1, 0.0],
            [0.00015841315565199177, -23.38634823373677, 0.0],
            [
                -0.0018284166839721736,
                -1.74497204581782e-15,
                -147628.82626774622,
                5.469212837347206e16,
            ],
        ),
    ] {
        let eq = rv2eq(r, v, 1.0, RetrogradeFactor::Prograde).unwrap();
        assert_eq!([eq.a, eq.h, eq.k, eq.lambda], [a, h, k, lambda], "{r:?}");
    }
}

#[test]
fn iteration_count_starts_at_one() {
    let iterations = |m, e| solve_kepler(m, e).unwrap().iterations;
    for (m, e) in [
        (0.0, 0.5),
        (0.0, 1.5),
        (1.0, 0.5),
        (1.0e-3, 0.99),
        (2.0, 1.5),
    ] {
        assert!(iterations(m, e) >= 1, "M = {m}, e = {e}");
    }
    for (m, e) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
        assert_eq!(iterations(m, e), 0, "M = {m}, e = {e}");
    }
}
