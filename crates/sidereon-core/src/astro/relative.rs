//! Satellite-relative RSW, RTN, RIC, LVLH frames and Clohessy-Wiltshire motion.
//!
//! The RSW, RTN, RIC, and LVLH names all use the same right-handed chief
//! triad in this module. The first axis is radial and points outward from the
//! central body. The third axis is the positive orbit normal, along `r x v`.
//! The second axis is `W x R`, the transverse in-plane direction. For an
//! eccentric orbit this transverse axis is not exactly the velocity direction.
//!
//! LVLH is pinned to the same axes: `x` radial outward, `y` transverse
//! in-plane, and `z` positive orbit normal. This is the frame used by the
//! Clohessy-Wiltshire state-transition matrix below. The nadir-pointing LVLH
//! convention with `z = -R`, `x = S`, and `y = -W` is not used here.
//!
//! Relative states are carried in [`CartesianState`]. For relative-returning
//! APIs, `position_km` is the deputy position relative to the chief expressed
//! in the rotating chief frame, and `velocity_km_s` is the relative velocity
//! seen by that rotating frame. The epoch is copied as documented on each
//! function.
//!
//! The rotating-frame rate used by the state transforms is the osculating
//! two-body RSW rate `[0, 0, |r x v| / |r|^2]`. This is exact for unperturbed
//! Keplerian motion and is consistent with the inverse transform and the
//! Clohessy-Wiltshire model. Perturbed chiefs can have additional basis-vector
//! rate terms that are outside this API.
//!
//! The axes are Orekit 13.1.10's `LOFType.QSW` (`Q = R`, `S = T`, `W = N`),
//! and the state transforms are Orekit's
//! `LOFType.QSW.transformFromInertial(date, chief)` for a chief with zero
//! acceleration, applied with `Transform.transformPVCoordinates` and inverted
//! with `Transform.getInverse`. Orekit forms the rate above as
//! `R (r x v) / |r|^2`, with `R` the rotation from inertial axes, so its first
//! two components are rounding-level rather than exactly zero. Where Orekit's
//! binary64 arithmetic carries a non-finite intermediate, the transforms
//! repeat its operations with an unbounded exponent range, with binary64's
//! 53-bit rounding at each operation and one final rounding to binary64.
//!
//! The Clohessy-Wiltshire equations linearize relative motion about a circular
//! chief orbit. They are appropriate for short arcs and separations small
//! relative to the chief orbit radius. Error grows for eccentric chiefs,
//! hundreds-of-kilometers separations in LEO, and long arcs where J2, drag,
//! solar radiation pressure, or third-body effects dominate. Eccentric-chief
//! models such as Tschauner-Hempel or Yamanaka-Ankersen are future work.
//!
//! Both Clohessy-Wiltshire functions follow Vallado's `hillsr` (8605af6)
//! with the supplied mean motion. Finite components retain Vallado's bits.
//! For each non-finite component, rational coefficients and bounds on the
//! sine and cosine of the exact phase determine the binary64 result. If
//! `n * dt` overflows, all six components use these bounds.
//! An output outside the finite range gives [`RtnFrameError::InvalidInput`].
//!
//! References: W. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System
//! for Satellite Rendezvous," Journal of the Aerospace Sciences, 27(9),
//! pp. 653-658, 1960, DOI 10.2514/8.8704. G. W. Hill, "Researches in the Lunar
//! Theory," American Journal of Mathematics, 1(1), pp. 5-26, 1878,
//! DOI 10.2307/2369430. D. A. Vallado, "Fundamentals of Astrodynamics and
//! Applications," 4th ed., 2013, Section 6.7 "Clohessy-Wiltshire".

use crate::astro::constants::MU_EARTH;
use crate::astro::covariance::{rtn_to_eci_rotation, Mat6, RtnFrameError};
use crate::astro::elements::{rv2coe, ElementsError};
use crate::astro::math::mat3::Mat3;
use crate::astro::qsw;
use crate::astro::state::CartesianState;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

/// Return the chief RSW-to-inertial rotation.
///
/// The returned matrix has the chief radial, transverse, and orbit-normal unit
/// vectors as columns. Its transpose maps inertial vector components into the
/// chief frame. It is [`rtn_to_eci_rotation`] of the chief state, the
/// transpose of Orekit's `LOFType.QSW` rotation matrix.
pub fn rsw_to_inertial_rotation(chief: &CartesianState) -> Result<Mat3, RtnFrameError> {
    rtn_to_eci_rotation(chief.position_array(), chief.velocity_array())
}

/// Return the chief RTN-to-inertial rotation.
///
/// This is an alias of [`rsw_to_inertial_rotation`].
pub fn rtn_to_inertial_rotation(chief: &CartesianState) -> Result<Mat3, RtnFrameError> {
    rsw_to_inertial_rotation(chief)
}

/// Return the chief RIC-to-inertial rotation.
///
/// This is an alias of [`rsw_to_inertial_rotation`].
pub fn ric_to_inertial_rotation(chief: &CartesianState) -> Result<Mat3, RtnFrameError> {
    rsw_to_inertial_rotation(chief)
}

/// Return the chief LVLH-to-inertial rotation.
///
/// This module defines LVLH with the same axes as RSW: radial outward,
/// transverse in-plane, and positive orbit normal.
pub fn lvlh_to_inertial_rotation(chief: &CartesianState) -> Result<Mat3, RtnFrameError> {
    rsw_to_inertial_rotation(chief)
}

/// Express an absolute deputy state relative to a chief in the chief frame.
///
/// The chief and deputy states must be synchronized by the caller. No epoch
/// tolerance is applied and no propagation is performed. The returned
/// [`CartesianState`] carries the deputy epoch. Its position and velocity are
/// relative quantities in the rotating RSW, RTN, RIC, LVLH frame.
pub fn relative_state(
    chief: &CartesianState,
    deputy: &CartesianState,
) -> Result<CartesianState, RtnFrameError> {
    rsw_to_inertial_rotation(chief)?;
    validate_vec3("deputy.position", deputy.position_array())?;
    validate_vec3("deputy.velocity", deputy.velocity_array())?;

    let (rho, rho_dot) = qsw::relative(
        (chief.position_array(), chief.velocity_array()),
        (deputy.position_array(), deputy.velocity_array()),
        false,
    );
    validate_vec3("relative.position", rho)?;
    validate_vec3("relative.velocity", rho_dot)?;

    Ok(CartesianState::new(deputy.epoch_tdb_seconds, rho, rho_dot))
}

/// Convert a chief-relative state in the chief frame back to absolute ECI.
///
/// This is the inverse of [`relative_state`] for the same chief, evaluated as
/// Orekit's `Transform.getInverse` of the same transform. The returned
/// [`CartesianState`] carries the chief epoch.
pub fn absolute_from_relative(
    chief: &CartesianState,
    rel: &CartesianState,
) -> Result<CartesianState, RtnFrameError> {
    rsw_to_inertial_rotation(chief)?;
    let rho = rel.position_array();
    let rho_dot = rel.velocity_array();
    validate_vec3("rel.position", rho)?;
    validate_vec3("rel.velocity", rho_dot)?;

    let (position, velocity) = qsw::relative(
        (chief.position_array(), chief.velocity_array()),
        (rho, rho_dot),
        true,
    );
    validate_vec3("deputy.position", position)?;
    validate_vec3("deputy.velocity", velocity)?;

    Ok(CartesianState::new(
        chief.epoch_tdb_seconds,
        position,
        velocity,
    ))
}

/// Build the Clohessy-Wiltshire state-transition matrix.
///
/// The state order is `[x, y, z, xdot, ydot, zdot]` in the LVLH convention
/// documented at module level. `n` is the chief mean motion in rad/s and `dt`
/// is seconds. `n` must be finite and positive. `dt` must be finite.
/// Column `j` is Vallado's `hillsr` applied to unit state `j`.
pub fn cw_stm(n: f64, dt: f64) -> Result<Mat6, RtnFrameError> {
    let motion = Hills::new(n, dt)?;
    let mut stm = [[0.0; 6]; 6];
    for j in 0..6 {
        let mut unit = [0.0; 6];
        unit[j] = 1.0;
        let column = motion.propagate(unit);
        for i in 0..6 {
            if !column[i].is_finite() {
                return Err(invalid_input("cw_stm", "components must be finite"));
            }
            stm[i][j] = column[i];
        }
    }
    Ok(stm)
}

/// Propagate a relative state with the Clohessy-Wiltshire equations.
///
/// The input and output states are relative states carried in [`CartesianState`]
/// as documented at module level. The output epoch is
/// `rel.epoch_tdb_seconds + dt`. Vallado's component expressions can differ
/// in their last bits from the product of [`cw_stm`] and the input state.
pub fn cw_propagate(
    rel: &CartesianState,
    n: f64,
    dt: f64,
) -> Result<CartesianState, RtnFrameError> {
    let motion = Hills::new(n, dt)?;
    let [x, y, z] = rel.position_array();
    let [vx, vy, vz] = rel.velocity_array();
    validate_vec3("rel.position", [x, y, z])?;
    validate_vec3("rel.velocity", [vx, vy, vz])?;

    let epoch = rel.epoch_tdb_seconds + dt;
    if !epoch.is_finite() {
        return Err(invalid_input(
            "epoch_tdb_seconds",
            "rel epoch plus dt must be finite",
        ));
    }

    let [x, y, z, vx, vy, vz] = motion.propagate([x, y, z, vx, vy, vz]);
    validate_vec3("relative.position", [x, y, z])?;
    validate_vec3("relative.velocity", [vx, vy, vz])?;
    Ok(CartesianState::new(epoch, [x, y, z], [vx, vy, vz]))
}

struct Hills {
    n: f64,
    dt: f64,
    sin: f64,
    cos: f64,
}

impl Hills {
    fn new(n: f64, dt: f64) -> Result<Self, RtnFrameError> {
        if !n.is_finite() || n <= 0.0 {
            return Err(invalid_input("n", "must be finite and positive"));
        }
        if !dt.is_finite() {
            return Err(invalid_input("dt", "must be finite"));
        }
        let nt = n * dt;
        // An infinite phase makes both functions NaN, so every component
        // uses the exact phase and drift in recovery.
        let (sin, cos) = (libm::sin(nt), libm::cos(nt));
        Ok(Self { n, dt, sin, cos })
    }

    fn propagate(&self, state: [f64; 6]) -> [f64; 6] {
        let mut result = self.hillsr(state);
        if result.iter().any(|v| !v.is_finite()) {
            self.recover(state, &mut result);
        }
        result
    }

    // Vallado, Algorithm 48. The velocity divisions precede the trigonometric
    // products and the secular term uses dt directly.
    fn hillsr(&self, [x, y, z, vx, vy, vz]: [f64; 6]) -> [f64; 6] {
        let [n, dt, s, c] = [self.n, self.dt, self.sin, self.cos];
        let tx = 2.0 * vx / n;
        let ty = 2.0 * vy / n;
        let drift = 3.0 * vy + 6.0 * n * x;
        [
            (vx / n) * s - (ty + 3.0 * x) * c + (ty + 4.0 * x),
            tx * c + (4.0 * vy / n + 6.0 * x) * s + (y - tx) - drift * dt,
            z * c + (vz / n) * s,
            vx * c + (2.0 * vy + 3.0 * n * x) * s,
            -2.0 * vx * s + (4.0 * vy + 6.0 * n * x) * c - drift,
            -z * n * s + vz * c,
        ]
    }

    #[cold]
    fn recover(&self, state: [f64; 6], result: &mut [f64; 6]) {
        let exact = |v| BigRational::from_float(v).unwrap();
        let [x, y, z, vx, vy, vz] = state.map(exact);
        let [n, dt, two, three] = [self.n, self.dt, 2.0, 3.0].map(exact);
        let phase = &n * &dt;

        // Each row is constant + a*sin(phase) + b*(1 - cos(phase)).
        // Keep the secular term and both coefficients exact, including
        // cancellations in the drift and quotients outside binary64.
        let k = &two * &vy + &three * &n * &x;
        let drift = &two * &k - &vy;
        let rows = [
            (x, &vx / &n, &k / &n),
            (y - drift * dt, &two * &k / &n, -&two * &vx / &n),
            (z.clone(), &vz / &n, -&z),
            (vx.clone(), k.clone(), -&vx),
            (vy, -&two * vx, -&two * k),
            (vz.clone(), -z * n, -vz),
        ];

        // Refine until the bounds on each failed component agree in
        // binary64, including at the overflow and subnormal thresholds.
        // For nonzero rational phase, a nonconstant row cannot equal a
        // rational midpoint (Lindemann-Weierstrass applied to exp(±i*phase)).
        let mut precision = 128;
        loop {
            let (sin, cos, error) = phase_sin_cos(&phase, precision);
            let d = exact(1.0) - cos;
            let mut resolved = true;
            for (value, (constant, a, b)) in result.iter_mut().zip(&rows) {
                if value.is_finite() {
                    continue;
                }
                let center = constant + a * &sin + b * &d;
                let radius = (a.abs() + b.abs()) * &error;
                let lo = (&center - &radius).to_f64().unwrap();
                let hi = (center + radius).to_f64().unwrap();
                if lo.to_bits() == hi.to_bits() {
                    *value = lo;
                } else {
                    resolved = false;
                }
            }
            if resolved {
                return;
            }
            precision *= 2;
        }
    }
}

// Approximate exp(i*phase) in fixed point, returning sine, cosine and
// a common absolute error bound. Halve the angle until |x| <= 1, keeping
// one extra fraction bit per subsequent squaring.
pub(crate) fn phase_sin_cos(
    phase: &BigRational,
    precision: usize,
) -> (BigRational, BigRational, BigRational) {
    let halvings = (phase.numer().bits() + 1).saturating_sub(phase.denom().bits()) as usize;
    let bits = precision + halvings;
    let unit = BigInt::from(1) << bits;
    let x = (phase.numer().abs() << precision) / phase.denom();
    let mut sin = BigInt::ZERO;
    let mut cos = unit.clone();
    let mut term = unit.clone();
    let mut k = 1_u64;
    loop {
        term = ((term * &x) >> bits) / k;
        if term.is_zero() {
            break;
        }
        match k % 4 {
            0 => cos += &term,
            1 => sin += &term,
            2 => cos -= &term,
            _ => sin -= &term,
        }
        k += 1;
    }

    // In units of 2^-bits, truncating x costs < 1 in exp(i*x).
    // For that x the error of term k is at most 1 + error(k-1)/k,
    // hence at most 2. The tail from the first zero term has norm at
    // most 2 by the integral Taylor remainder. Zero phase is exact.
    let mut error = if phase.is_zero() {
        BigInt::ZERO
    } else {
        BigInt::from(2 * k + 1)
    };
    for _ in 0..halvings {
        // Squaring a unit complex number with error e adds at most
        // 2e + e² in absolute error, plus < 2 units for both shifts.
        (sin, cos) = (
            (&sin * &cos) >> (bits - 1),
            (&cos * &cos - &sin * &sin) >> bits,
        );
        error = 2 * &error + ((&error * &error) >> bits) + 3;
    }
    if phase.is_negative() {
        sin = -sin;
    }
    let rational = |v| BigRational::new(v, unit.clone());
    (rational(sin), rational(cos), rational(error))
}

/// Mean motion for a circular Earth orbit of `radius_km`.
pub fn mean_motion_circular(radius_km: f64) -> Result<f64, RtnFrameError> {
    if !radius_km.is_finite() || radius_km <= 0.0 {
        return Err(invalid_input("radius_km", "must be finite and positive"));
    }

    #[allow(clippy::disallowed_methods)] // constant exponent
    let n = (MU_EARTH / radius_km.powi(3)).sqrt();
    if !n.is_finite() {
        return Err(invalid_input("mean_motion", "not finite"));
    }
    Ok(n)
}

/// Mean motion from the semi-major axis of an osculating Earth orbit.
///
/// The semi-major axis is obtained from [`rv2coe`]. This is appropriate for the
/// near-circular chief orbits assumed by Clohessy-Wiltshire and degrades as the
/// chief eccentricity grows.
pub fn mean_motion_from_state(chief: &CartesianState) -> Result<f64, RtnFrameError> {
    let elements =
        rv2coe(chief.position_array(), chief.velocity_array(), MU_EARTH).map_err(|error| {
            match error {
                ElementsError::ZeroPosition | ElementsError::DegenerateOrbit => {
                    invalid_input("state", "degenerate orbit geometry")
                }
                ElementsError::NonFinite { field: "r" } => {
                    invalid_input("position", "components must be finite")
                }
                ElementsError::NonFinite { field: "v" } => {
                    invalid_input("velocity", "components must be finite")
                }
                ElementsError::NonFinite { field } => invalid_input(field, "not finite"),
                ElementsError::NonPositiveMu => invalid_input("mu", "must be positive"),
                ElementsError::NonPositiveSemiLatus => {
                    invalid_input("semi_latus_rectum", "must be positive")
                }
            }
        })?;

    if !elements.a.is_finite() || elements.a <= 0.0 {
        return Err(invalid_input(
            "semi_major_axis",
            "orbit is not elliptical (a must be finite and positive)",
        ));
    }

    #[allow(clippy::disallowed_methods)] // constant exponent
    let n = (MU_EARTH / elements.a.powi(3)).sqrt();
    if !n.is_finite() {
        return Err(invalid_input("mean_motion", "not finite"));
    }
    Ok(n)
}

fn invalid_input(field: &'static str, reason: &'static str) -> RtnFrameError {
    RtnFrameError::InvalidInput { field, reason }
}

fn validate_vec3(field: &'static str, values: [f64; 3]) -> Result<(), RtnFrameError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid_input(field, "components must be finite"))
    }
}

#[cfg(test)]
mod tests {
    //! Clohessy-Wiltshire analytic tests use these references:
    //! W. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System for
    //! Satellite Rendezvous," Journal of the Aerospace Sciences, 27(9),
    //! pp. 653-658, 1960, DOI 10.2514/8.8704. D. A. Vallado,
    //! "Fundamentals of Astrodynamics and Applications," 4th ed., 2013,
    //! Section 6.7 "Clohessy-Wiltshire".

    use super::*;

    const N: f64 = 0.001_078_007_612_872_506;

    #[test]
    fn cw_closed_orbit_is_periodic_after_one_chief_period() {
        let x0 = 1.25;
        let initial = CartesianState::new(10.0, [x0, 0.0, 0.0], [0.0, -2.0 * N * x0, 0.0]);
        let period = 2.0 * std::f64::consts::PI / N;

        let propagated = cw_propagate(&initial, N, period).expect("valid CW state");

        assert_vec_close(
            propagated.position_array(),
            initial.position_array(),
            1.0e-6,
        );
        assert_vec_close(
            propagated.velocity_array(),
            initial.velocity_array(),
            1.0e-9,
        );
        assert!(
            (propagated.epoch_tdb_seconds - (initial.epoch_tdb_seconds + period)).abs() < 1.0e-12
        );
    }

    #[test]
    fn cw_out_of_plane_motion_matches_harmonic_solution() {
        let z0 = 2.5;
        let dt = 1234.5;
        let initial = CartesianState::new(0.0, [0.0, 0.0, z0], [0.0, 0.0, 0.0]);
        let propagated = cw_propagate(&initial, N, dt).expect("valid CW state");
        let nt = N * dt;

        assert!((propagated.position_km.z - z0 * libm::cos(nt)).abs() < 1.0e-6);
        assert!((propagated.velocity_km_s.z - (-N * z0 * libm::sin(nt))).abs() < 1.0e-9);
    }

    #[test]
    fn cw_along_track_offset_and_radial_drift_match_closed_form() {
        let dt = 2222.0;
        let y0 = 3.0;
        let along_track = CartesianState::new(0.0, [0.0, y0, 0.0], [0.0, 0.0, 0.0]);
        let propagated = cw_propagate(&along_track, N, dt).expect("valid CW state");
        assert_vec_close(propagated.position_array(), [0.0, y0, 0.0], 1.0e-12);
        assert_vec_close(propagated.velocity_array(), [0.0, 0.0, 0.0], 1.0e-12);

        let x0 = 1.1;
        let radial = CartesianState::new(0.0, [x0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let propagated = cw_propagate(&radial, N, dt).expect("valid CW state");
        let nt = N * dt;
        assert!((propagated.position_km.y - 6.0 * (libm::sin(nt) - nt) * x0).abs() < 1.0e-6);
    }

    #[test]
    fn cw_stm_zero_dt_is_identity() {
        let stm = cw_stm(N, 0.0).expect("valid STM");
        assert_mat6_close(&stm, &identity6(), 1.0e-12);
    }

    #[test]
    fn cw_stm_inverse_and_semigroup_are_consistent() {
        let a = 400.0;
        let b = 850.0;
        let stm_a = cw_stm(N, a).expect("valid STM");
        let stm_b = cw_stm(N, b).expect("valid STM");
        let stm_neg_a = cw_stm(N, -a).expect("valid STM");
        let stm_a_b = cw_stm(N, a + b).expect("valid STM");

        assert_mat6_close(&mat6_mul(&stm_a, &stm_neg_a), &identity6(), 1.0e-9);
        assert_mat6_close(&mat6_mul(&stm_b, &stm_a), &stm_a_b, 1.0e-9);
    }

    #[test]
    fn cw_recovers_finite_components_after_overflow() {
        // Regression locks where hillsr overflows. At zero time even 6*n
        // outside binary64 leaves the transition equal to the identity.
        assert_eq!(cw_stm(f64::MAX, 0.0).unwrap(), identity6());
        assert_eq!(cw_stm(f64::from_bits(1), 1.0).unwrap()[2][5], 1.0);

        // 2*vx overflows, but -2*vx*sin(1.5) fits. In the independent z
        // component, vz / n gives two subnormal units before multiplication.
        let vx = f64::from_bits(0x7fe0_0000_0000_0000);
        let initial = CartesianState::new(0.0, [0.0; 3], [vx, 0.0, f64::from_bits(3)]);
        let result = cw_propagate(&initial, 2.0, 0.75).unwrap();
        assert_eq!(result.position_km.z.to_bits(), 2);
        assert_eq!(result.velocity_km_s.y.to_bits(), 0xffef_eb7a_9b2c_6d8b);
    }

    // Regression locks for non-finite hillsr components. At tiny n*dt the
    // leading velocity terms in x and y are vx*dt + vy*n*dt² and
    // vy*dt - vx*n*dt², respectively.
    #[test]
    fn cw_rejects_overflow_after_cancellation() {
        // The two terms in 2*vx/n cancel to within 2^-961 km. The remaining
        // y + vy*dt exceeds the finite range by nearly 2^1021 km.
        #[allow(clippy::disallowed_methods)] // literal exponents
        let initial = CartesianState::new(
            0.0,
            [0.0, f64::MAX, 0.0],
            [2.0_f64.powi(60), 2.0_f64.powi(1021), 0.0],
        );
        assert!(matches!(
            cw_propagate(&initial, f64::MIN_POSITIVE, 1.0),
            Err(RtnFrameError::InvalidInput {
                field: "relative.position",
                ..
            })
        ));
    }

    #[test]
    fn cw_preserves_displacements_after_cancellation() {
        let n = f64::MIN_POSITIVE;
        for (y, expected) in [(0.0, 4.0), (-4.0, -4.0 * n)] {
            let initial = CartesianState::new(0.0, [0.0, y, 0.0], [4.0, 4.0, 0.0]);
            let result = cw_propagate(&initial, n, 1.0).unwrap();
            assert_eq!(result.position_km.x.to_bits(), 4.0_f64.to_bits());
            assert_eq!(result.position_km.y.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn cw_preserves_maximum_position_at_zero_time() {
        let initial = CartesianState::new(0.0, [f64::MAX, 0.0, 0.0], [0.0; 3]);
        let result = cw_propagate(&initial, 0.001, 0.0).unwrap();
        assert_eq!(result.position_km.x.to_bits(), f64::MAX.to_bits());
    }

    #[test]
    fn cw_stm_recovers_maximum_elapsed_time() {
        let stm = cw_stm(f64::from_bits(1), f64::MAX).unwrap();
        // 4*sin(n*dt)/n - 3*dt still fits. The transverse coupling
        // 2*(1-cos(n*dt))/n is about 2^974 km per km/s.
        assert_eq!(stm[1][4].to_bits(), f64::MAX.to_bits());
        assert_eq!(stm[0][4].to_bits(), 0x7ccf_ffff_ffff_fffe);
        assert_eq!(stm[1][3].to_bits(), 0xfccf_ffff_ffff_fffe);
    }

    #[test]
    fn cw_stm_recovers_subnormal_phase() {
        for dt in [0.5, -0.5, -1.5] {
            let stm = cw_stm(f64::from_bits(1), dt).unwrap();
            for i in 0..3 {
                assert_eq!(stm[i][i + 3].to_bits(), dt.to_bits());
            }
        }
    }

    #[test]
    fn cw_propagate_recovers_underflowed_phase() {
        #[allow(clippy::disallowed_methods)] // literal exponent
        let vy = 3.0 * 2.0_f64.powi(1022);
        let initial = CartesianState::new(0.0, [0.0; 3], [0.0, vy, 0.0]);
        let result = cw_propagate(&initial, f64::from_bits(1), 0.5).unwrap();
        assert_eq!(result.position_km.x.to_bits(), 0x3ca8_0000_0000_0000);
        assert_eq!(result.position_km.y.to_bits(), (0.5 * vy).to_bits());
        assert_eq!(result.velocity_km_s.y.to_bits(), vy.to_bits());
    }

    // Regression locks for components where hillsr cannot compute. M is
    // f64::MAX and U = 2^971 is the spacing at M.
    #[test]
    fn cw_rejects_drift_hidden_by_phase_overflow() {
        // 3*vy + 6*n*x is exactly 12, so y contains -12*M. The two
        // binary64 products would cancel to zero.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let a = 2.0_f64.powi(54);
        let initial = CartesianState::new(0.0, [a + 12.0, 0.0, 0.0], [0.0, -(3.0 * a + 32.0), 0.0]);
        assert!(matches!(
            cw_propagate(&initial, 1.5, f64::MAX),
            Err(RtnFrameError::InvalidInput {
                field: "relative.position",
                ..
            })
        ));
    }

    #[test]
    fn cw_recovers_normal_position_just_inside_range() {
        // vz/n overflows, but 2*vz*sin(dt/2) is M - 0.2112 U.
        let vz = f64::from_bits(0x7fef_ed8d_652f_6b48);
        let initial = CartesianState::new(0.0, [0.0; 3], [0.0, 0.0, vz]);
        let result = cw_propagate(&initial, 0.5, 1.0498046875).unwrap();
        assert_eq!(result.position_km.z.to_bits(), f64::MAX.to_bits());
    }

    #[test]
    fn cw_rejects_normal_position_just_outside_range() {
        // Here 2*vz*sin(dt/2) is M + 0.7134 U.
        let vz = f64::from_bits(0x7fef_e6aa_d1f4_90c6);
        let initial = CartesianState::new(0.0, [0.0; 3], [0.0, 0.0, vz]);
        assert!(matches!(
            cw_propagate(&initial, 0.5, 1.05078125),
            Err(RtnFrameError::InvalidInput {
                field: "relative.position",
                ..
            })
        ));
    }

    #[test]
    fn cw_stm_rejects_transverse_velocity_outside_range() {
        // |STM[4][0]| = 6*n*(1 - cos(n*dt)) is M + 2.073 U.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let n = 47.0 * 2.0_f64.powi(1017);
        let dt = f64::from_bits(0x000a_d182_d1ab_bc2c);
        assert!(matches!(
            cw_stm(n, dt),
            Err(RtnFrameError::InvalidInput {
                field: "cw_stm",
                ..
            })
        ));
    }

    #[test]
    fn cw_preserves_small_angle_residual() {
        // 4*vy overflows. In y + 2*vx*(cos(dt)-1) + vy*(4*sin(dt)-3*dt),
        // the terms through degree five sum to zero. The displacement
        // starts with the degree-six and degree-seven terms.
        #[allow(clippy::disallowed_methods)] // literal exponent
        let dt = 2.0_f64.powi(-14);
        let vx = f64::from_bits(0xfeed_ffff_ffe8_0000);
        let vy = f64::from_bits(0x7fd6_7fff_ffe2_0000);
        let initial = CartesianState::new(0.0, [0.0, -vy * dt, 0.0], [vx, vy, 0.0]);
        let result = cw_propagate(&initial, 1.0, dt).unwrap();
        assert_eq!(result.position_km.y.to_bits(), 0x7918_6186_184f_a4fa);
    }

    #[test]
    fn cw_reduces_overflowing_phase() {
        // Regression lock for the normal oscillation where n*dt overflows.
        // For M = f64::MAX, z = cos(-M²) and vz = -M sin(-M²).
        let initial = CartesianState::new(0.0, [0.0, 0.0, 1.0], [0.0; 3]);
        let result = cw_propagate(&initial, f64::MAX, -f64::MAX).unwrap();
        assert_eq!(result.position_km.z.to_bits(), 0x3fea_ce82_6e9c_3f95);
        assert_eq!(result.velocity_km_s.z.to_bits(), 0xffe1_79cb_1c0f_f4ae);
    }

    #[test]
    fn cw_rejects_unrepresentable_drift() {
        let radial = CartesianState::new(0.0, [1.0, 0.0, 0.0], [0.0; 3]);
        assert!(matches!(
            cw_stm(1.0, f64::MAX),
            Err(RtnFrameError::InvalidInput { .. })
        ));
        assert!(matches!(
            cw_propagate(&radial, 1.0, f64::MAX),
            Err(RtnFrameError::InvalidInput { .. })
        ));
    }

    #[test]
    fn cw_rejects_invalid_inputs() {
        assert!(matches!(
            cw_stm(0.0, 1.0),
            Err(RtnFrameError::InvalidInput { field: "n", .. })
        ));
        assert!(matches!(
            cw_stm(f64::NAN, 1.0),
            Err(RtnFrameError::InvalidInput { field: "n", .. })
        ));
        assert!(matches!(
            cw_stm(N, f64::INFINITY),
            Err(RtnFrameError::InvalidInput { field: "dt", .. })
        ));

        let bad_position = CartesianState::new(0.0, [f64::NAN, 0.0, 0.0], [0.0, 0.0, 0.0]);
        assert!(matches!(
            cw_propagate(&bad_position, N, 1.0),
            Err(RtnFrameError::InvalidInput {
                field: "rel.position",
                ..
            })
        ));

        let bad_epoch = CartesianState::new(f64::MAX, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        assert!(matches!(
            cw_propagate(&bad_epoch, N, f64::MAX),
            Err(RtnFrameError::InvalidInput {
                field: "epoch_tdb_seconds",
                ..
            })
        ));
    }

    #[test]
    fn mean_motion_rejects_invalid_inputs() {
        assert!(matches!(
            mean_motion_circular(f64::NAN),
            Err(RtnFrameError::InvalidInput {
                field: "radius_km",
                ..
            })
        ));
        assert!(matches!(
            mean_motion_circular(0.0),
            Err(RtnFrameError::InvalidInput {
                field: "radius_km",
                ..
            })
        ));
        assert!(matches!(
            mean_motion_circular(f64::MIN_POSITIVE),
            Err(RtnFrameError::InvalidInput {
                field: "mean_motion",
                ..
            })
        ));

        let degenerate = CartesianState::new(0.0, [0.0, 0.0, 0.0], [0.0, 7.5, 0.0]);
        assert!(matches!(
            mean_motion_from_state(&degenerate),
            Err(RtnFrameError::InvalidInput { field: "state", .. })
        ));

        let hyperbolic = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [0.0, 11.0, 0.0]);
        assert!(matches!(
            mean_motion_from_state(&hyperbolic),
            Err(RtnFrameError::InvalidInput {
                field: "semi_major_axis",
                ..
            })
        ));
    }

    fn assert_vec_close(actual: [f64; 3], expected: [f64; 3], tolerance: f64) {
        for (idx, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (*actual - *expected).abs() <= tolerance,
                "component {idx}: actual {}, expected {}",
                actual,
                expected
            );
        }
    }

    fn assert_mat6_close(actual: &Mat6, expected: &Mat6, tolerance: f64) {
        for (i, (actual_row, expected_row)) in actual.iter().zip(expected.iter()).enumerate() {
            for (j, (actual, expected)) in actual_row.iter().zip(expected_row.iter()).enumerate() {
                assert!(
                    (*actual - *expected).abs() <= tolerance,
                    "entry ({i},{j}): actual {}, expected {}",
                    actual,
                    expected
                );
            }
        }
    }

    fn identity6() -> Mat6 {
        let mut matrix = [[0.0_f64; 6]; 6];
        for (idx, row) in matrix.iter_mut().enumerate() {
            row[idx] = 1.0;
        }
        matrix
    }

    fn mat6_mul(a: &Mat6, b: &Mat6) -> Mat6 {
        let mut out = [[0.0_f64; 6]; 6];
        let b_t = transpose6(b);
        for (i, row) in a.iter().enumerate() {
            for (j, col) in b_t.iter().enumerate() {
                out[i][j] = row.iter().zip(col.iter()).map(|(lhs, rhs)| lhs * rhs).sum();
            }
        }
        out
    }

    fn transpose6(m: &Mat6) -> Mat6 {
        let mut out = [[0.0_f64; 6]; 6];
        for (i, row) in m.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                out[j][i] = *value;
            }
        }
        out
    }
}
