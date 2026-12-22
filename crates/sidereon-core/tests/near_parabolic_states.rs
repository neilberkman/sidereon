//! States with an eccentricity next to 1: nearly rectilinear ellipses and
//! hyperbolas, and orbits on both sides of the escape speed.

use std::f64::consts::TAU;

use sidereon_core::astro::relative::mean_motion_from_state;
use sidereon_core::astro::{
    coe2mee, coe2rv, mee2coe, mee2rv, propagate_kepler, rv2coe, rv2eq, rv2mee, true_to_mean,
    CartesianState, ClassicalElements, EquinoctialError, OrbitType, RetrogradeFactor,
};

const MU: f64 = 398600.4418;
const R: [f64; 3] = [7000.0, 0.0, 0.0];

/// Velocities at `R` and the double nearest to `mu / (2 mu / |r| - |v|^2)`, from
/// rational arithmetic.
const STATES: [([f64; 3], u64); 12] = [
    ([0.0, 5e-05, 0.0], 0x40ab5800000293fa),
    ([0.0, 3e-05, 4e-05], 0x40ab5800000293fa),
    ([3.0, 4e-05, 1e-05], 0x40adb0a72e49e69d),
    ([-9.5, 2e-05, -3e-05], 0x40d0780f3cd1b9fb),
    ([10.67, 4e-05, 0.0], 0x416494b7a790172c),
    ([10.68, 4e-05, 0.0], 0xc141395f45db4d7e),
    ([12.0, 5e-05, 0.0], 0xc0c9da28118fba31),
    ([-12.0, 3e-05, 4e-05], 0xc0c9da28118fba31),
    ([0.0, 10.671730905249529, 0.0], 0x4318de49377a47fe),
    ([0.0, 10.671730905270874, 0.0], 0xc318dde6219fa85a),
    ([0.0, 6.4, 8.537384724122788], 0x41638afc9609781e),
    ([1.0, 2.0, 11.0], 0xc0e010f5cc711dde),
];

fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn assert_state(name: &str, coe: &ClassicalElements, back: ([f64; 3], [f64; 3]), v: [f64; 3]) {
    // The rounding of e and of the angles moves the radius p / w by up to one unit
    // of roundoff over w = p / r, and the velocity by one over sqrt(p / mu).
    let r_tol = norm(R) * (1.0e-15 * norm(R) / coe.p + 1.0e-14);
    let v_tol = 3.0e-15 * ((MU / coe.p).sqrt() + norm(v));
    for i in 0..3 {
        let (dr, dv) = (back.0[i] - R[i], back.1[i] - v[i]);
        assert!(dr.abs() <= r_tol, "{name} r[{i}] of {v:?}: {dr:e}");
        assert!(dv.abs() <= v_tol, "{name} v[{i}] of {v:?}: {dv:e}");
    }
}

#[test]
fn semi_major_axis_follows_the_energy_and_the_state_returns() {
    for (v, a) in STATES {
        let coe = rv2coe(R, v, MU).unwrap();
        assert_eq!(coe.a.to_bits(), a, "a of {v:?}: {:?}", coe.a);
        assert_state("coe2rv", &coe, coe2rv(&coe, MU).unwrap(), v);

        let state = CartesianState::new(0.0, R, v);
        let n = mean_motion_from_state(&state);
        assert_eq!(n.is_ok(), coe.a > 0.0, "{v:?}: {n:?}");

        for factor in [RetrogradeFactor::Prograde, RetrogradeFactor::Retrograde] {
            let (Ok(mee), Ok(from_coe)) = (rv2mee(R, v, MU, factor), coe2mee(&coe, factor)) else {
                // The equatorial orbits here are at the pole of the retrograde set.
                assert_eq!(factor, RetrogradeFactor::Retrograde);
                assert_eq!(coe.orbit_type, OrbitType::EllipticalEquatorial);
                assert_eq!(coe2mee(&coe, factor), Err(EquinoctialError::RetrogradePole));
                continue;
            };
            assert_state("mee2rv", &coe, mee2rv(&mee, MU).unwrap(), v);
            assert_state("coe2mee", &coe, mee2rv(&from_coe, MU).unwrap(), v);
            assert!(mee2coe(&mee).is_ok(), "{v:?}");
            if (coe.ecc - 1.0).abs() < 1e-10 {
                assert_eq!(
                    rv2eq(R, v, MU, factor),
                    Err(EquinoctialError::ParabolicEquinoctial)
                );
            }
        }
    }
}

#[test]
fn mean_motion_of_a_nearly_rectilinear_ellipse() {
    let state = CartesianState::new(0.0, R, [0.0, 5e-5, 0.0]);
    assert_eq!(mean_motion_from_state(&state), Ok(0.003049065972831087));
}

#[test]
fn only_zero_energy_has_an_infinite_axis() {
    // 2 mu / |r| = |v|^2 = 4 exactly.
    let parabola = rv2coe([4.0, 0.0, 0.0], [0.0, 2.0, 0.0], 8.0).unwrap();
    assert_eq!((parabola.a, parabola.ecc), (f64::INFINITY, 1.0));
    let ellipse = rv2coe([4.0, 0.0, 0.0], [0.0, 2.0f64.next_down(), 0.0], 8.0).unwrap();
    assert!(ellipse.a.is_finite() && ellipse.a > 1e15);
    let hyperbola = rv2coe([4.0, 0.0, 0.0], [0.0, 2.0f64.next_up(), 0.0], 8.0).unwrap();
    assert!(hyperbola.a.is_finite() && hyperbola.a < -1e15);
    for coe in [parabola, ellipse, hyperbola] {
        // Barker's equation reads p, so the axis of any size is accepted.
        let later = propagate_kepler(&coe, 8.0, 3.0).unwrap();
        assert_eq!(later.a, coe.a);
    }
}

#[test]
fn an_axis_beyond_the_longest_length_is_accepted() {
    // Just outside the parabolic band, |a| = p / |1 - e^2| exceeds 1e15 km.
    for (speed, sign) in [(1.0 - 1e-10, 1.0), (1.0 + 1e-10, -1.0)] {
        let r = [1.0e7, 0.0, 0.0];
        let v = [0.0, (2.0 * MU / r[0]).sqrt() * speed, 0.0];
        let coe = rv2coe(r, v, MU).unwrap();
        assert!(coe.a * sign > 1e15 && (coe.ecc - 1.0).abs() > 1e-10);
        let later = propagate_kepler(&coe, MU, 1.0e6).unwrap();
        assert!(later.nu > 0.0 && later.nu < 1.0);
        let eq = rv2eq(r, v, MU, RetrogradeFactor::Prograde).unwrap();
        assert_eq!(eq.a, coe.a);
        let (back, _) = sidereon_core::astro::eq2rv(&eq, MU).unwrap();
        assert!((back[0] / r[0] - 1.0).abs() < 1e-5, "{back:?}");
    }
}

#[test]
fn open_orbit_anomalies_of_a_turn_or_more_are_reduced() {
    // The double nearest to a full turn lies 2.4e-16 rad short of it.
    assert_eq!(true_to_mean(TAU, 1.5), Ok(-5.476786982642026e-17));
    assert_eq!(true_to_mean(6.4, 1.5), Ok(0.026192060531674864));
    assert_eq!(true_to_mean(7.0, 1.0), Ok(0.39210556016746195));
    let coe = ClassicalElements::new(7000.0, 1.5, 1.0, 2.0, 0.3, TAU);
    let later = propagate_kepler(&coe, MU, 100.0).unwrap();
    assert_eq!(later.nu, 0.6213450789204359);
}
