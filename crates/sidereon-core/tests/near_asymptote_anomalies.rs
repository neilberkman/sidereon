//! Anomalies of open orbits up to the last true anomaly short of the asymptote,
//! compared bit for bit with values of 140 decimal digits rounded once.

use sidereon_core::astro::anomaly::{
    eccentric_to_mean, eccentric_to_true, mean_to_true, propagate_kepler, true_to_eccentric,
    true_to_mean, AnomalyError,
};
use sidereon_core::astro::elements::{coe2rv, ClassicalElements, ElementsError, OrbitType};
use sidereon_core::astro::equinoctial::{
    coe2eq, coe2mee, mee2coe, mee2rv, EquinoctialError, ModifiedEquinoctialElements,
    RetrogradeFactor,
};
use std::f64::consts::{PI, TAU};

const MU: f64 = 398_600.441_8;

/// `(e, nu, H, M)`. The second to seventh rows are the last double short of the
/// asymptote, the eighth its mirror image, the ninth has `1 + e cos(nu)` of
/// `1.1e-21`, and the last is many turns away.
const HYPERBOLAS: [(u64, u64, u64, u64); 10] = [
    (
        0x3ff8_0000_0000_0000,
        0x4002_6779_1e32_8128,
        0x4037_6cd3_bfd2_f1e8,
        0x4204_d335_4cfe_7691,
    ),
    (
        0x3ff0_0000_000d_be70,
        0x4009_21f0_d7e9_6163,
        0x403a_f594_eba9_40a3,
        0x424d_bbf7_9222_b685,
    ),
    (
        0x3ff0_0068_db8b_ac71,
        0x4009_0505_1609_8b50,
        0x4040_4f33_eaea_98a1,
        0x42d0_ab3b_4eff_5491,
    ),
    (
        0x3ff8_0000_0000_0000,
        0x4002_6779_1e35_f0c3,
        0x4042_0e0e_3af4_705e,
        0x4329_a435_481e_bbcd,
    ),
    (
        0x4000_0000_0000_0000,
        0x4000_c152_382d_7365,
        0x4042_4793_45a1_7286,
        0x433a_cad8_e31d_00be,
    ),
    (
        0x4024_0000_0000_0000,
        0x3ffa_bc44_7ba4_64a0,
        0x4042_b3ce_58db_d66e,
        0x4373_8085_e66e_addd,
    ),
    (
        0x412e_8480_0000_0000,
        0x3ff9_21fc_60b3_a723,
        0x4042_960a_53d0_d756,
        0x4477_955d_171e_9c6b,
    ),
    (
        0x4000_0000_0000_0000,
        0xc000_c152_382d_7365,
        0xc042_4793_45a1_7286,
        0xc33a_cad8_e31d_00be,
    ),
    (
        0x4007_0978_fe30_502f,
        0x3ffe_cea6_a926_783b,
        0x4048_eeb8_6c74_0c69,
        0x4476_1934_9fe2_ad03,
    ),
    (
        0x3ffb_3333_3333_3333,
        0x4137_f7ee_86c6_7c4c,
        0x403a_cc10_0155_7778,
        0x4255_7d7c_8724_8730,
    ),
];

/// `(nu, D, M)` of a parabola next to `pi`, `3 pi` and an odd multiple of `pi`
/// near `9e7`, from either side.
const PARABOLAS: [(u64, u64, u64); 7] = [
    (
        0x4009_21fb_5421_d100,
        0x41dd_cd64_9965_c245,
        0x45a1_3ba0_9157_b021,
    ),
    (
        0x4009_21fb_5444_2d17,
        0x4329_153d_9443_ed0b,
        0x4984_8c5c_c7cd_e625,
    ),
    (
        0xc009_21fb_5444_2d17,
        0xc329_153d_9443_ed0b,
        0xc984_8c5c_c7cd_e625,
    ),
    (
        0x4022_d97c_7f33_21d2,
        0x4333_570e_fd76_8923,
        0x49a2_d69e_b11f_ce71,
    ),
    (
        0xc022_d97c_7f33_21d2,
        0xc333_570e_fd76_8923,
        0xc9a2_d69e_b11f_ce71,
    ),
    (
        0x4022_d97c_7f33_21d1,
        0x430a_8410_0872_62e4,
        0x4928_465c_05f9_11bd,
    ),
    (
        0x4196_7c51_7d86_3000,
        0x42a9_2e79_633f_c2e5,
        0x4804_ca9f_1f8d_b5c6,
    ),
];

/// `(e, a, nu, dt, nu(dt))` for a semi-latus rectum of 7000 km.
const PROPAGATED: [(u64, u64, u64, f64, u64); 26] = [
    (
        0x3ff8_0000_0000_0000,
        0xc0b5_e000_0000_0000,
        0x4002_6779_1e32_8128,
        60.0,
        0x4002_6779_1e32_8128,
    ),
    (
        0x3ff8_0000_0000_0000,
        0xc0b5_e000_0000_0000,
        0x4002_6779_1e32_8128,
        -60.0,
        0x4002_6779_1e32_8128,
    ),
    (
        0x3ff8_0000_0000_0000,
        0xc0b5_e000_0000_0000,
        0x4002_6779_1e32_8128,
        1.0e9,
        0x4002_6779_1e32_8146,
    ),
    (
        0x3ff8_0000_0000_0000,
        0xc0b5_e000_0000_0000,
        0x4002_6779_1e32_8128,
        -1.0e15,
        0x400f_dc7d_8a52_7000,
    ),
    (
        0x3ff0_0068_db8b_ac71,
        0xc180_b03f_50b3_32ed,
        0x4009_0505_1609_8b50,
        60.0,
        0x4009_0505_1609_8b50,
    ),
    (
        0x3ff0_0068_db8b_ac71,
        0xc180_b03f_50b3_32ed,
        0x4009_0505_1609_8b50,
        -60.0,
        0x4009_0505_1609_8b50,
    ),
    (
        0x3ff0_0068_db8b_ac71,
        0xc180_b03f_50b3_32ed,
        0x4009_0505_1609_8b50,
        1.0e9,
        0x4009_0505_1609_8b50,
    ),
    (
        0x3ff0_0068_db8b_ac71,
        0xc180_b03f_50b3_32ed,
        0x4009_0505_1609_8b50,
        -1.0e15,
        0x4009_0505_1609_8b50,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0x4000_c152_382d_7365,
        60.0,
        0x4000_c152_382d_7365,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0x4000_c152_382d_7365,
        -60.0,
        0x4000_c152_382d_7365,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0x4000_c152_382d_7365,
        1.0e9,
        0x4000_c152_382d_7365,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0x4000_c152_382d_7365,
        -1.0e15,
        0x4000_c152_382d_7365,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0xc000_c152_382d_7365,
        60.0,
        0x4010_c152_382d_7366,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0xc000_c152_382d_7365,
        -60.0,
        0x4010_c152_382d_7366,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0xc000_c152_382d_7365,
        1.0e9,
        0x4010_c152_382d_7366,
    ),
    (
        0x4000_0000_0000_0000,
        0xc0a2_3aaa_aaaa_aaab,
        0xc000_c152_382d_7365,
        -1.0e15,
        0x4010_c152_382d_7366,
    ),
    (
        0x4007_0978_fe30_502f,
        0xc08d_ff64_e859_5a4b,
        0x3ffe_cea6_a926_783b,
        60.0,
        0x3ffe_cea6_a926_783b,
    ),
    (
        0x4007_0978_fe30_502f,
        0xc08d_ff64_e859_5a4b,
        0x3ffe_cea6_a926_783b,
        -60.0,
        0x3ffe_cea6_a926_783b,
    ),
    (
        0x4007_0978_fe30_502f,
        0xc08d_ff64_e859_5a4b,
        0x3ffe_cea6_a926_783b,
        1.0e9,
        0x3ffe_cea6_a926_783b,
    ),
    (
        0x4007_0978_fe30_502f,
        0xc08d_ff64_e859_5a4b,
        0x3ffe_cea6_a926_783b,
        -1.0e15,
        0x3ffe_cea6_a926_783b,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x4009_21fb_5421_d100,
        60.0,
        0x4009_21fb_5421_d100,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x4009_21fb_5421_d100,
        -1.0e15,
        0x4009_21fb_5421_d100,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x4009_21fb_5444_2d17,
        60.0,
        0x4009_21fb_5444_2d17,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0x4009_21fb_5444_2d17,
        -1.0e15,
        0x4009_21fb_5444_2d17,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0xc009_21fb_5444_2d17,
        60.0,
        0x4009_21fb_5444_2d1a,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0xc009_21fb_5444_2d17,
        -1.0e15,
        0x4009_21fb_5444_2d1a,
    ),
];

fn orbit(ecc: f64, a: f64, nu: f64) -> ClassicalElements {
    let mut orbit = ClassicalElements::new(7000.0, ecc, 0.5, 0.0, 0.0, nu);
    orbit.a = a;
    orbit
}

#[test]
fn anomalies_next_to_the_asymptote_are_rounded_once() {
    let hyperbolas = HYPERBOLAS.map(|(e, nu, h, m)| (f64::from_bits(e), nu, h, m));
    let parabolas = PARABOLAS.map(|(nu, d, m)| (1.0, nu, d, m));
    for (e, nu, x, m) in hyperbolas.into_iter().chain(parabolas) {
        let nu = f64::from_bits(nu);
        assert_eq!(true_to_eccentric(nu, e).unwrap().to_bits(), x, "{e} {nu}");
        assert_eq!(true_to_mean(nu, e).unwrap().to_bits(), m, "{e} {nu}");
        // The anomalies are accepted in turn and lead back to the angle.
        let (x, m) = (f64::from_bits(x), f64::from_bits(m));
        let mean = eccentric_to_mean(x, e).unwrap();
        assert!((mean / m - 1.0).abs() < 1.0e-13, "{e} {nu}: {mean}");
        for back in [eccentric_to_true(x, e), mean_to_true(m, e)] {
            let turns = (back.unwrap() - nu) / TAU;
            assert!((turns - turns.round()).abs() < 1.0e-8, "{e} {nu}: {back:?}");
        }
    }
}

#[test]
fn hyperbolic_mean_longitude_next_to_the_asymptote_is_the_mean_anomaly() {
    for (e, nu, _, m) in HYPERBOLAS {
        let (e, nu) = (f64::from_bits(e), f64::from_bits(nu));
        let a = 7000.0 / ((1.0 - e) * (1.0 + e));
        let eq = coe2eq(&orbit(e, a, nu), RetrogradeFactor::Prograde).unwrap();
        // With the periapsis on the k axis, lambda = M.
        assert_eq!(eq.lambda.to_bits(), m, "{e} {nu}");
    }
}

#[test]
fn propagation_next_to_the_asymptote_is_rounded_once() {
    for (e, a, nu, dt, end) in PROPAGATED {
        let (e, a, nu) = (f64::from_bits(e), f64::from_bits(a), f64::from_bits(nu));
        let moved = propagate_kepler(&orbit(e, a, nu), MU, dt).unwrap();
        assert_eq!(moved.nu.to_bits(), end, "{e} {nu} {dt}: {}", moved.nu);
    }
}

#[test]
fn anomalies_at_or_beyond_the_asymptote_are_refused() {
    let beyond = |ecc: f64, nu: f64| {
        let a = 7000.0 / ((1.0 - ecc) * (1.0 + ecc));
        for result in [
            true_to_eccentric(nu, ecc),
            true_to_mean(nu, ecc),
            propagate_kepler(&orbit(ecc, a, nu), MU, 60.0).map(|end| end.nu),
        ] {
            assert!(
                matches!(result, Err(AnomalyError::BeyondAsymptote { .. })),
                "{ecc} {nu}: {result:?}"
            );
        }
        if ecc > 1.0 {
            assert!(coe2eq(&orbit(ecc, a, nu), RetrogradeFactor::Prograde).is_err());
        }
    };
    for (e, nu, ..) in &HYPERBOLAS[1..7] {
        let next = f64::from_bits(nu + 1);
        beyond(f64::from_bits(*e), next);
        beyond(f64::from_bits(*e), -next);
    }
    beyond(1.0, PI);
    beyond(1.0, -PI);
}

/// `(e, nu, l)` of `coe2mee` for `argp = 0.3` and `raan = 0.7`, prograde. The
/// parabolas are the doubles next to `pi`, the hyperbolas the last double short
/// of the asymptote.
const LONGITUDES: [(u64, u64, u64); 8] = [
    (
        0x3ff0_0000_0000_0000,
        0x4009_21fb_5444_2d17,
        0x4010_90fd_aa22_168b,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x4009_21fb_5444_2d18,
        0x4010_90fd_aa22_168c,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x4009_21fb_5444_2d19,
        0x4010_90fd_aa22_168c,
    ),
    (
        0x3ff0_0000_0000_0000,
        0xc009_21fb_5444_2d18,
        0x4010_90fd_aa22_168c,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x4009_21fb_5444_2d1a,
        0x4010_90fd_aa22_168d,
    ),
    (
        0x3ff8_0000_0000_0000,
        0x4002_6779_1e35_f0c3,
        0x400a_6779_1e35_f0c3,
    ),
    (
        0x3ff0_0000_0044_b830,
        0x4009_21e3_e1dd_e64d,
        0x4010_90f1_f0ee_f326,
    ),
    (
        0x4024_0000_0000_0000,
        0x3ffa_bc44_7ba4_64a0,
        0x4005_5e22_3dd2_3250,
    ),
];

/// `(f, g, h, k, l, retrograde)` and `(raan, argp, nu)` of `mee2coe`.
const ELEMENTS: [([u64; 5], bool, [u64; 3]); 8] = [
    (
        [
            0x3ff0_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3fd6_5153_3cd7_56a4,
            0x3fe6_4ed7_1eaf_81de,
            0x4009_21fb_5444_2d18,
        ],
        true,
        [
            0x3ff1_b62b_1791_4e72,
            0x3ff1_b62b_1791_4e72,
            0x4009_21fb_5444_2d18,
        ],
    ),
    (
        [
            0x3ff0_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3fd3_3333_3333_3333,
            0x3fd9_9999_9999_999a,
            0x4009_21fb_5444_2d17,
        ],
        false,
        [
            0x3fed_ac67_0561_bb50,
            0x4015_6c6e_7397_f5ae,
            0x4009_21fb_5444_2d17,
        ],
    ),
    (
        [
            0x3ff0_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3fd3_3333_3333_3333,
            0x3fd9_9999_9999_999a,
            0x4009_21fb_5444_2d19,
        ],
        false,
        [
            0x3fed_ac67_0561_bb50,
            0x4015_6c6e_7397_f5ae,
            0x4009_21fb_5444_2d19,
        ],
    ),
    (
        [
            0x3ff0_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3fd3_3333_3333_3333,
            0x3fd9_9999_9999_999a,
            0xc009_21fb_5444_2d18,
        ],
        false,
        [
            0x3fed_ac67_0561_bb50,
            0x4015_6c6e_7397_f5ae,
            0x4009_21fb_5444_2d19,
        ],
    ),
    (
        [
            0x3ff0_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x3fd3_3333_3333_3333,
            0xbfd9_9999_9999_999a,
            0x4009_21fb_5444_2d18,
        ],
        true,
        [
            0x4015_6c6e_7397_f5ae,
            0x4015_6c6e_7397_f5ae,
            0x4009_21fb_5444_2d18,
        ],
    ),
    (
        [
            0x3fe3_3333_3333_3333,
            0x3fe9_9999_9999_999a,
            0x3fd3_3333_3333_3333,
            0x3fd9_9999_9999_999a,
            0x4010_468a_8a5b_d15f,
        ],
        false,
        [
            0x3fed_ac67_0561_bb50,
            0x0000_0000_0000_0000,
            0x4009_21fb_535f_33ea,
        ],
    ),
    (
        [
            0x3ff3_3333_3333_3333,
            0xbfec_cccc_cccc_cccd,
            0x3fd3_3333_3333_3333,
            0x3fd9_9999_9999_999a,
            0x3ffa_832a_6ad8_9216,
        ],
        false,
        [
            0x3fed_ac67_0561_bb50,
            0x4012_d97c_7f33_21d2,
            0x4002_6779_1e35_f0c3,
        ],
    ),
    (
        [
            0x4008_0000_0000_0000,
            0x4010_0000_0000_0000,
            0x3fd3_3333_3333_3333,
            0x3fd9_9999_9999_999a,
            0x4005_9878_f61f_3383,
        ],
        false,
        [
            0x3fed_ac67_0561_bb50,
            0x0000_0000_0000_0000,
            0x3ffc_5abe_698d_895e,
        ],
    ),
];

#[test]
fn elements_next_to_the_asymptote_are_rounded_once() {
    for (e, nu, l) in LONGITUDES {
        let (e, nu) = (f64::from_bits(e), f64::from_bits(nu));
        let coe = ClassicalElements::new(7000.0, e, 0.5, 0.7, 0.3, nu);
        let mee = coe2mee(&coe, RetrogradeFactor::Prograde).unwrap();
        assert_eq!(mee.l.to_bits(), l, "{e} {nu}: {}", mee.l);
    }
    for (input, retrograde, want) in ELEMENTS {
        let [f, g, h, k, l] = input.map(f64::from_bits);
        let retrograde = if retrograde {
            RetrogradeFactor::Retrograde
        } else {
            RetrogradeFactor::Prograde
        };
        let mee = ModifiedEquinoctialElements {
            p: 7000.0,
            f,
            g,
            h,
            k,
            l,
            retrograde,
        };
        let coe = mee2coe(&mee).unwrap();
        let got = [coe.raan, coe.argp, coe.nu].map(f64::to_bits);
        assert_eq!(got, want, "{f} {g} {l}: {coe:?}");
    }
}

#[test]
fn elements_beyond_the_asymptote_are_refused() {
    let pro = RetrogradeFactor::Prograde;
    for (e, nu, _) in &LONGITUDES[5..] {
        let coe = ClassicalElements::new(
            7000.0,
            f64::from_bits(*e),
            0.5,
            0.7,
            0.3,
            f64::from_bits(nu + 1),
        );
        assert!(matches!(
            coe2mee(&coe, pro),
            Err(EquinoctialError::Anomaly(
                AnomalyError::BeyondAsymptote { .. }
            ))
        ));
    }
    let degenerate = EquinoctialError::Elements(ElementsError::DegenerateOrbit);
    for (f, g, l) in [(-1.0, 0.0, 0.0), (-1.0, 0.5, 0.0), (0.0, -2.0, PI / 2.0)] {
        let mee = ModifiedEquinoctialElements {
            p: 7000.0,
            f,
            g,
            h: 0.1,
            k: 0.2,
            l,
            retrograde: pro,
        };
        assert_eq!(mee2coe(&mee), Err(degenerate), "{f} {g} {l}");
    }
}

/// The radius of a parabola at the doubles nearest to `pi` is more than `2e30`
/// times the semi-latus rectum.
#[test]
fn states_at_the_asymptote_of_a_parabola_are_refused() {
    for nu in [PI.next_down(), PI, PI.next_up(), -PI] {
        let coe = ClassicalElements::new(7000.0, 1.0, 0.5, 0.7, 0.3, nu);
        assert_eq!(coe2rv(&coe, MU), Err(ElementsError::DegenerateOrbit));
        let mee = ModifiedEquinoctialElements {
            p: 7000.0,
            f: 1.0,
            g: 0.0,
            h: 0.1,
            k: 0.2,
            l: nu,
            retrograde: RetrogradeFactor::Prograde,
        };
        assert_eq!(
            mee2rv(&mee, MU),
            Err(EquinoctialError::Elements(ElementsError::DegenerateOrbit))
        );
    }
}

/// The angle of an equatorial orbit does not depend on which side of the plane
/// the inclination was rounded to.
#[test]
fn propagation_accepts_inclinations_rounded_across_the_equator() {
    let mut start = ClassicalElements::new(7000.0, 0.2, 0.0, 0.0, 0.0, 0.3);
    start.a = 7000.0 / 0.96;
    start.lonper = 0.7;
    start.truelon = 0.3;
    for (orbit_type, ecc) in [
        (OrbitType::EllipticalEquatorial, 0.2),
        (OrbitType::CircularEquatorial, 0.0),
    ] {
        start.orbit_type = orbit_type;
        start.ecc = ecc;
        let angle = |end: ClassicalElements| match orbit_type {
            OrbitType::CircularEquatorial => end.truelon.to_bits(),
            _ => end.nu.to_bits(),
        };
        let want = angle(propagate_kepler(&start, MU, 60.0).unwrap());
        if ecc > 0.0 {
            assert_eq!(want, 0x3fd9_0b17_8580_583e);
        }
        for incl in [-1.0e-15, -9.9e-11, PI, PI.next_up(), PI + 9.9e-11] {
            let end = propagate_kepler(&ClassicalElements { incl, ..start }, MU, 60.0).unwrap();
            assert_eq!(angle(end), want, "{incl}");
            assert_eq!(end.incl.to_bits(), incl.to_bits());
        }
        for incl in [-1.0e-10, -0.1, PI + 1.1e-10, 4.0] {
            assert_eq!(
                propagate_kepler(&ClassicalElements { incl, ..start }, MU, 60.0),
                Err(AnomalyError::InconsistentElements { field: "incl" }),
                "{incl}"
            );
        }
    }
}
