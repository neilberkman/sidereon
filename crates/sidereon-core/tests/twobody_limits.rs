//! Two-body conversions, relative motion, and initial orbits at and beyond the
//! limits of their input range: every finite, infinite, or NaN input gives a finite
//! result or a typed error.

use sidereon_core::astro::iod::{gauss_angles, gibbs, hgibbs};
use sidereon_core::astro::relative::{cw_propagate, cw_stm};
use sidereon_core::astro::{
    coe2eq, coe2mee, coe2rv, eccentric_to_mean, eccentric_to_true, eq2coe, eq2mee, eq2rv,
    mean_to_eccentric, mean_to_true, mee2coe, mee2eq, mee2rv, propagate_kepler, rv2coe, rv2eq,
    rv2mee, true_to_eccentric, true_to_mean, AnomalyError, CartesianState, ClassicalElements,
    ElementsError, EquinoctialElements, EquinoctialError, ModifiedEquinoctialElements, OrbitType,
    RetrogradeFactor,
};
use std::f64::consts::{PI, TAU};

const MU: f64 = 398600.4418;
const FACTORS: [RetrogradeFactor; 2] = [RetrogradeFactor::Prograde, RetrogradeFactor::Retrograde];

fn eq(
    size: f64,
    ecc: f64,
    (q, p): (f64, f64),
    retrograde: RetrogradeFactor,
) -> EquinoctialElements {
    EquinoctialElements {
        a: size,
        h: 0.0,
        k: ecc,
        p,
        q,
        lambda: 0.7,
        retrograde,
    }
}

fn mee(ecc: f64, (h, k): (f64, f64), retrograde: RetrogradeFactor) -> ModifiedEquinoctialElements {
    ModifiedEquinoctialElements {
        p: 7000.0,
        f: ecc,
        g: 0.0,
        h,
        k,
        l: 0.7,
        retrograde,
    }
}

/// The inclinations or errors of the six conversions that read the components.
fn from_components(
    node: (f64, f64),
    retrograde: RetrogradeFactor,
) -> Vec<Result<Option<f64>, EquinoctialError>> {
    let mut out = Vec::new();
    for (size, ecc) in [(7000.0, 0.01), (7000.0, 0.0), (-7000.0, 1.5)] {
        let eq = eq(size, ecc, node, retrograde);
        out.push(eq2coe(&eq).map(|coe| Some(coe.incl)));
        out.push(eq2rv(&eq, MU).map(|_| None));
        out.push(eq2mee(&eq).map(|_| None));
        let mee = mee(ecc, node, retrograde);
        out.push(mee2coe(&mee).map(|coe| Some(coe.incl)));
        out.push(mee2rv(&mee, MU).map(|_| None));
        out.push(mee2eq(&mee).map(|_| None));
    }
    out
}

/// Pairs of length `t` along the axes and beside them.
fn pairs(t: f64) -> [(f64, f64); 7] {
    [
        (t, 0.0),
        (0.0, t),
        (-t, 0.0),
        (0.0, -t),
        (t, 1.0),
        (0.5, -t),
        (t, t),
    ]
}

#[test]
fn inclination_components_beyond_the_pole_are_refused_at_every_size() {
    let mut sizes = vec![
        2.1e10,
        4.0e10_f64.next_down(),
        4.0e10,
        4.0e10_f64.next_up(),
        f64::MAX.sqrt().next_down(),
        f64::MAX.sqrt(),
        f64::MAX.sqrt().next_up(),
        f64::MAX / 2.0,
        f64::MAX.next_down(),
        f64::MAX,
    ];
    sizes.extend((11..=308).map(|k| libm::pow(10.0, f64::from(k))));
    for t in sizes {
        for node in pairs(t) {
            for factor in FACTORS {
                for result in from_components(node, factor) {
                    assert_eq!(
                        result,
                        Err(EquinoctialError::RetrogradePole),
                        "{node:?} {factor:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn inclination_components_before_the_pole_give_their_inclination() {
    for t in [
        0.0, 5e-324, 1e-320, 1e-200, 1e-155, 1e-21, 1e-10, 1.0, 1e8, 1e10, 1.9999e10,
    ] {
        for node in &pairs(t)[..4] {
            for factor in FACTORS {
                let expected = match factor {
                    RetrogradeFactor::Prograde => 2.0 * libm::atan(t),
                    RetrogradeFactor::Retrograde => 2.0 * libm::atan2(1.0, t),
                };
                for result in from_components(*node, factor) {
                    if let Some(incl) = result.expect("a regular inclination") {
                        assert!(
                            (incl - expected).abs() <= 1e-15,
                            "{node:?} {factor:?}: {incl} for {expected}"
                        );
                    }
                }
            }
        }
    }
    // The pole begins 1e-10 rad from the singular inclination.
    for (t, refused) in [(1.9999e10, false), (2.0001e10, true)] {
        for factor in FACTORS {
            for result in from_components((t, 0.0), factor) {
                assert_eq!(result.is_err(), refused, "{t} {factor:?}");
            }
        }
    }
}

fn coe(ecc: f64, nu: f64) -> ClassicalElements {
    ClassicalElements::new(7000.0, ecc, 0.9, 1.1, 2.2, nu)
}

#[test]
fn open_orbits_accept_a_true_anomaly_after_whole_turns() {
    // (nu, ecc, eccentric or Barker anomaly, mean anomaly) as the doubles nearest
    // to the exact values.
    let cases = [
        (TAU, 1.0, 0xbca1a62633145c07, 0xbca1a62633145c07),
        (TAU, 1.5, 0xbc9f924f9f58fd97, 0xbc8f924f9f58fd97),
        (6.5, 1.0, 0x3fbbdc8bf445936c, 0x3fbbf8b53f77325a),
        (7.0, 1.5, 0x3fd5a584ec87ccdd, 0x3fc6e44e5d7be12a),
        (56.0, 1.0, 0xbfd202f150eeb3ec, 0xbfd27cacf153f26a),
        (57.0, 1.0000001, 0x3f1aea0c6fc897db, 0x3da6f9556c249a33),
        (100.0, 3.0, 0xbfd8eb764ba756f1, 0xbfe9df1975d8f602),
        (1e6, 1.0, 0xbfc7218e7465b38b, 0xbfc7620411fa999b),
        (1e9, 1.5, 0x3fd11a1ef3c27ce5, 0x3fc1b6fe08c0f667),
        (1e9, 2e5, 0x3fe399181596e6f9, 0x40ffcf10ced8f160_u64),
    ];
    for (nu, ecc, middle, mean) in cases {
        for (nu, sign) in [(nu, 0), (-nu, 1 << 63)] {
            let context = format!("nu {nu} ecc {ecc}");
            let (middle, mean) = (middle ^ sign, mean ^ sign);
            assert_eq!(
                true_to_eccentric(nu, ecc).unwrap().to_bits(),
                middle,
                "{context}"
            );
            assert_eq!(true_to_mean(nu, ecc).unwrap().to_bits(), mean, "{context}");
            let still = propagate_kepler(&coe(ecc, nu), MU, 0.0).unwrap();
            assert!((0.0..TAU).contains(&still.nu), "{context}");
            for factor in FACTORS {
                coe2mee(&coe(ecc, nu), factor).unwrap();
                if ecc != 1.0 {
                    coe2eq(&coe(ecc, nu), factor).unwrap();
                }
            }
        }
    }
    for (nu, ecc) in [
        (PI, 1.0),
        (-PI, 1.0),
        (PI, 1.5),
        (3.0 * PI, 1.5),
        (9.0, 1.5),
    ] {
        for result in [true_to_eccentric(nu, ecc), true_to_mean(nu, ecc)] {
            assert!(
                matches!(result, Err(AnomalyError::BeyondAsymptote { .. })),
                "{nu} {ecc} {result:?}"
            );
        }
    }
}

#[test]
fn circular_types_with_an_eccentricity_are_refused() {
    for (orbit_type, incl) in [
        (OrbitType::CircularInclined, 0.9),
        (OrbitType::CircularEquatorial, 0.0),
    ] {
        let state = |ecc: f64| {
            let elements = ClassicalElements {
                incl,
                arglat: 0.7,
                truelon: 0.7,
                orbit_type,
                ..coe(ecc, f64::NAN)
            };
            let mee = coe2mee(&elements, RetrogradeFactor::Prograde).is_ok();
            let step = propagate_kepler(&elements, MU, 60.0).is_ok();
            (coe2rv(&elements, MU), mee, step)
        };
        let circle = state(0.0);
        assert!(circle.0.is_ok() && circle.1 && circle.2);
        assert_eq!(state(1e-10_f64.next_down()), circle);
        for ecc in [1e-10, 0.01, 1.0, 3.0, 1e6] {
            assert_eq!(
                state(ecc),
                (Err(ElementsError::DegenerateOrbit), false, false),
                "{ecc}"
            );
        }
    }
}

/// Every function on the arguments `x`, as the outputs of accepted inputs.
/// Fields that an orbit type leaves undefined, and the infinite `a` of a parabola,
/// are left out.
fn accepted_outputs(name: &str, x: &[f64]) -> Option<Vec<f64>> {
    let v3 = |i: usize| [x[i], x[i + 1], x[i + 2]];
    let state = |(r, v): ([f64; 3], [f64; 3])| [r, v].concat();
    let classical = |c: ClassicalElements| {
        let mut out = vec![c.p, c.ecc, c.incl];
        if (c.ecc - 1.0).abs() >= 1e-10 {
            out.push(c.a);
        }
        out.extend(match c.orbit_type {
            OrbitType::EllipticalInclined => vec![c.raan, c.argp, c.nu],
            OrbitType::EllipticalEquatorial => vec![c.lonper, c.nu],
            OrbitType::CircularInclined => vec![c.raan, c.arglat],
            OrbitType::CircularEquatorial => vec![c.truelon],
        });
        out
    };
    let equinoctial = |e: EquinoctialElements| vec![e.a, e.h, e.k, e.p, e.q, e.lambda];
    let modified = |m: ModifiedEquinoctialElements| vec![m.p, m.f, m.g, m.h, m.k, m.l];
    let (name, retrograde) = match name.strip_suffix('-') {
        Some(name) => (name, RetrogradeFactor::Retrograde),
        None => (name, RetrogradeFactor::Prograde),
    };
    let elements = || ClassicalElements {
        a: x[1],
        ..ClassicalElements::new(x[0], x[2], x[3], x[4], x[5], x[6])
    };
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
    let one = |y: f64| vec![y];
    match name {
        "mean_to_eccentric" => mean_to_eccentric(x[0], x[1]).ok().map(one),
        "mean_to_true" => mean_to_true(x[0], x[1]).ok().map(one),
        "eccentric_to_mean" => eccentric_to_mean(x[0], x[1]).ok().map(one),
        "eccentric_to_true" => eccentric_to_true(x[0], x[1]).ok().map(one),
        "true_to_eccentric" => true_to_eccentric(x[0], x[1]).ok().map(one),
        "true_to_mean" => true_to_mean(x[0], x[1]).ok().map(one),
        "propagate_kepler" => propagate_kepler(&elements(), x[7], x[8])
            .ok()
            .map(|c| one(c.nu)),
        "rv2coe" => rv2coe(v3(0), v3(3), x[6]).ok().map(classical),
        "coe2rv" => coe2rv(&elements(), x[7]).ok().map(state),
        "rv2eq" => rv2eq(v3(0), v3(3), x[6], retrograde).ok().map(equinoctial),
        "rv2mee" => rv2mee(v3(0), v3(3), x[6], retrograde).ok().map(modified),
        "eq2rv" => eq2rv(&eq(), x[6]).ok().map(state),
        "eq2coe" => eq2coe(&eq()).ok().map(classical),
        "eq2mee" => eq2mee(&eq()).ok().map(modified),
        "mee2rv" => mee2rv(&mee(), x[6]).ok().map(state),
        "mee2coe" => mee2coe(&mee()).ok().map(classical),
        "mee2eq" => mee2eq(&mee()).ok().map(equinoctial),
        "coe2eq" => coe2eq(&elements(), retrograde).ok().map(equinoctial),
        "coe2mee" => coe2mee(&elements(), retrograde).ok().map(modified),
        "cw_stm" => cw_stm(x[0], x[1]).ok().map(|m| m.concat()),
        "cw_propagate" => cw_propagate(&CartesianState::new(0.0, v3(0), v3(3)), x[6], x[7])
            .ok()
            .map(|s| [s.position_array(), s.velocity_array()].concat()),
        "gibbs" => gibbs(&v3(0), &v3(3), &v3(6))
            .ok()
            .map(|(v, a, b, c)| [v, [a, b, c]].concat()),
        "hgibbs" => hgibbs(&v3(0), &v3(3), &v3(6), x[9], x[10], x[11])
            .ok()
            .map(|(v, a, b, c)| [v, [a, b, c]].concat()),
        "gauss_angles" => gauss_angles(&v3(0), &v3(3), &v3(6), &v3(9), &[v3(12), v3(15), v3(18)])
            .ok()
            .map(state),
        _ => unreachable!("{name}"),
    }
}

#[test]
fn inputs_of_every_size_give_finite_results_or_errors() {
    let mut values = vec![
        0.0,
        5e-324,
        1e-320,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
    ];
    values.extend(
        (-308..=308)
            .step_by(22)
            .map(|k| libm::pow(10.0, f64::from(k))),
    );
    for limit in [
        1e-20,
        1e-15,
        1e-10,
        1e-9,
        1.0 - 1e-10,
        1.0,
        1.0 + 1e-10,
        PI,
        TAU,
        56.0,
        1e6,
        1e9,
        2e10,
        4e10,
        1e12,
        1e15,
        1e24,
        f64::MIN_POSITIVE.sqrt(),
        f64::MAX.sqrt(),
        1e155,
    ] {
        values.extend([limit.next_down(), limit, limit.next_up()]);
    }
    let mut values: Vec<f64> = values.iter().flat_map(|x| [*x, -*x]).collect();
    values.push(f64::NAN);

    let anomaly: &[&[f64]] = &[&[0.7, 0.01], &[0.7, 1.0], &[0.7, 1.5]];
    let state: &[&[f64]] = &[
        &[6778.0, 1200.0, 300.0, -1.1, 5.4, 5.1, MU],
        &[7000.0, 0.0, 0.0, 0.0, 9.0, 8.0, MU],
    ];
    let classical: &[&[f64]] = &[
        &[
            7000.0,
            7000.0 / 0.9999,
            0.01,
            0.9,
            1.1,
            2.2,
            0.7,
            MU,
            3000.0,
        ],
        &[9000.0, -9000.0 / 1.25, 1.5, 0.9, 1.1, 2.2, 0.7, MU, 3000.0],
        &[9000.0, f64::INFINITY, 1.0, 0.9, 1.1, 2.2, 0.7, MU, 3000.0],
    ];
    let equinoctial: &[&[f64]] = &[
        &[7000.0, 0.01, 0.02, 0.3, 0.4, 0.7, MU],
        &[-7000.0, 1.0, 1.2, 0.3, 0.4, 5.0, MU],
    ];
    let modified: &[&[f64]] = &[
        &[7000.0, 0.01, 0.02, 0.3, 0.4, 0.7, MU],
        &[7000.0, 1.0, 1.2, 0.3, 0.4, 0.7, MU],
    ];
    let functions: &[(&str, &[&[f64]])] = &[
        ("mean_to_eccentric", anomaly),
        ("mean_to_true", anomaly),
        ("eccentric_to_mean", anomaly),
        ("eccentric_to_true", anomaly),
        ("true_to_eccentric", anomaly),
        ("true_to_mean", anomaly),
        ("propagate_kepler", classical),
        ("rv2coe", state),
        ("coe2rv", classical),
        ("rv2eq", state),
        ("rv2eq-", state),
        ("rv2mee", state),
        ("rv2mee-", state),
        ("eq2rv", equinoctial),
        ("eq2rv-", equinoctial),
        ("eq2coe", equinoctial),
        ("eq2coe-", equinoctial),
        ("eq2mee", equinoctial),
        ("eq2mee-", equinoctial),
        ("mee2rv", modified),
        ("mee2rv-", modified),
        ("mee2coe", modified),
        ("mee2coe-", modified),
        ("mee2eq", modified),
        ("mee2eq-", modified),
        ("coe2eq", classical),
        ("coe2eq-", classical),
        ("coe2mee", classical),
        ("coe2mee-", classical),
        ("cw_stm", &[&[1.1e-3, 600.0]]),
        (
            "cw_propagate",
            &[&[1.0, -2.0, 0.5, 1e-3, 2e-3, -1e-3, 1.1e-3, 600.0]],
        ),
        (
            "gibbs",
            &[&[
                7000.0, 0.0, 0.0, 6900.0, 1200.0, 100.0, 6600.0, 2350.0, 196.0,
            ]],
        ),
        (
            "hgibbs",
            &[&[
                7000.0, 0.0, 0.0, 6999.0, 75.0, 0.0, 6996.0, 150.0, 0.0, 0.0, 1.2e-4, 2.4e-4,
            ]],
        ),
        (
            "gauss_angles",
            &[&[
                0.1, 0.2, 0.35, 0.0, 0.3, 0.7, 0.0, 0.0, 0.0, 0.0, 0.003, 0.006, 6378.0, 0.0, 0.0,
                6377.0, 100.0, 0.0, 6375.0, 200.0, 0.0,
            ]],
        ),
    ];
    for (name, bases) in functions {
        for base in *bases {
            let parabolic_eq = name.starts_with("coe2eq") && base[2] == 1.0;
            assert_eq!(
                accepted_outputs(name, base).is_some(),
                !parabolic_eq,
                "{name} {base:?}"
            );
            let check = |x: &[f64]| {
                let finite = accepted_outputs(name, x)
                    .is_none_or(|out| out.iter().all(|value| value.is_finite()));
                assert!(finite, "{name} {x:?}");
            };
            let mut x = base.to_vec();
            for i in 0..base.len() {
                for value in &values {
                    x[i] = *value;
                    check(&x);
                    // The next argument of the same size, larger, and smaller.
                    if i + 1 < base.len() {
                        for factor in [1.0, 1e21, 1e-21] {
                            x[i + 1] = *value * factor;
                            check(&x);
                        }
                        x[i + 1] = base[i + 1];
                    }
                }
                x[i] = base[i];
            }
        }
    }
}

/// The fields of classical elements by index: `p`, `a`, `ecc`, `incl`, `raan`,
/// `argp`, `nu`, `arglat`, `truelon`, `lonper`.
fn fields(coe: &mut ClassicalElements) -> [&mut f64; 10] {
    [
        &mut coe.p,
        &mut coe.a,
        &mut coe.ecc,
        &mut coe.incl,
        &mut coe.raan,
        &mut coe.argp,
        &mut coe.nu,
        &mut coe.arglat,
        &mut coe.truelon,
        &mut coe.lonper,
    ]
}

fn field_bits(mut coe: ClassicalElements) -> [u64; 10] {
    fields(&mut coe).map(|x| x.to_bits())
}

#[test]
fn elements_that_are_not_used_may_hold_any_value() {
    const A: usize = 1;
    const RAAN: usize = 4;
    const ARGP: usize = 5;
    const NU: usize = 6;
    const ARGLAT: usize = 7;
    const TRUELON: usize = 8;
    const LONPER: usize = 9;
    let placeholders = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        5e-324,
        -1.0,
        7000.0,
        -7000.0,
        1e10,
        1e30,
        f64::MAX,
        f64::MIN,
    ];
    let eccentric = [0.01, 1.0 - 5e-11, 1.0, 1.0 + 5e-11, 1.0 + 2e-10, 1.5];
    // The angles that each orbit type leaves undefined.
    let types: [(OrbitType, f64, &[f64], &[usize]); 4] = [
        (
            OrbitType::EllipticalInclined,
            0.9,
            &eccentric,
            &[ARGLAT, TRUELON, LONPER],
        ),
        (
            OrbitType::EllipticalEquatorial,
            0.0,
            &eccentric,
            &[RAAN, ARGP, ARGLAT, TRUELON],
        ),
        (
            OrbitType::CircularInclined,
            0.9,
            &[0.0],
            &[ARGP, NU, TRUELON, LONPER],
        ),
        (
            OrbitType::CircularEquatorial,
            0.0,
            &[0.0],
            &[RAAN, ARGP, NU, ARGLAT, LONPER],
        ),
    ];
    for (orbit_type, incl, eccentricities, undefined) in types {
        for &ecc in eccentricities {
            let parabolic = (ecc - 1.0).abs() < 1e-10;
            let elements = ClassicalElements {
                arglat: 0.7,
                truelon: 0.7,
                lonper: 3.3,
                orbit_type,
                ..ClassicalElements::new(9000.0, ecc, incl, 1.1, 2.2, 0.7)
            };
            let state = coe2rv(&elements, MU).unwrap();
            let steps = [0.0, 600.0, -600.0];
            let moved = steps.map(|dt| propagate_kepler(&elements, MU, dt).unwrap());
            let mee = FACTORS.map(|factor| coe2mee(&elements, factor));
            let eq = FACTORS.map(|factor| coe2eq(&elements, factor));
            let check = |changed: &[usize], value: f64| {
                let context = format!("{orbit_type:?} ecc {ecc} fields {changed:?} = {value}");
                let mut input = elements;
                for &i in changed {
                    *fields(&mut input)[i] = value;
                }
                assert_eq!(coe2rv(&input, MU), Ok(state), "{context}");
                for (factor, mee) in FACTORS.into_iter().zip(mee) {
                    assert_eq!(coe2mee(&input, factor), mee, "{context}");
                }
                if parabolic || !changed.contains(&A) {
                    for (factor, eq) in FACTORS.into_iter().zip(eq) {
                        assert_eq!(coe2eq(&input, factor), eq, "{context}");
                    }
                    for (dt, moved) in steps.into_iter().zip(moved) {
                        let mut expected = moved;
                        for &i in changed {
                            *fields(&mut expected)[i] = value;
                        }
                        let out = propagate_kepler(&input, MU, dt).expect(&context);
                        assert_eq!(field_bits(out), field_bits(expected), "{context} dt {dt}");
                        assert_eq!(out.orbit_type, orbit_type);
                    }
                }
            };
            let mut unused = vec![A];
            unused.extend(undefined);
            for value in placeholders {
                for i in &unused {
                    check(&[*i], value);
                }
                check(undefined, value);
                check(&unused, value);
            }
            // The mean motion of the other orbits is that of their `a`.
            if !parabolic {
                for a in [f64::NAN, f64::INFINITY, 0.0, -elements.a] {
                    assert_eq!(
                        propagate_kepler(&ClassicalElements { a, ..elements }, MU, 600.0),
                        Err(AnomalyError::InconsistentElements { field: "a" }),
                        "{orbit_type:?} ecc {ecc} a {a}"
                    );
                }
            }
        }
    }
}
