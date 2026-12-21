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
//! Both Clohessy-Wiltshire functions evaluate the closed-form solution of the
//! linearized relative-motion equations for the supplied circular chief mean
//! motion `n` and elapsed time `dt`. Ordinary phases (`2^-256 <= |n * dt| < 2^20`)
//! use 106-bit double-double arithmetic with 159-bit `pi/2` range reduction,
//! 12-term Maclaurin expansions, and cancellation-free `1 - cos(theta)` and
//! `sin(theta) - theta` formulations; phases outside that range, angles very
//! close to quadrant multiples of `pi/2`, entries or state combinations with
//! severe cancellation, and values near the subnormal or overflow boundaries
//! are evaluated in exact rational interval arithmetic via [`phase_sin_cos`]
//! to the nearest binary64 value. An output outside the finite binary64 range
//! returns [`RtnFrameError::InvalidInput`].
//!
//! References:
//! - G. W. Hill, "Researches in the Lunar Theory" (1878), linearized
//!   rotating-frame relative-motion equations.
//! - W. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System for
//!   Satellite Rendezvous" (1960), closed-form linearized relative-motion
//!   equations and state-transition solution for circular chief orbits.
//! - H. D. Curtis, *Orbital Mechanics for Engineering Students* (2020),
//!   Clohessy-Wiltshire relative-motion equations and state-transition matrix.
//! - H. Schaub and J. L. Junkins, *Analytical Mechanics of Space Systems*
//!   (2018), Hill-Clohessy-Wiltshire relative-motion equations and closed-form
//!   solution.

use crate::astro::constants::MU_EARTH;
use crate::astro::covariance::{rtn_to_eci_rotation, Mat6, RtnFrameError};
use crate::astro::elements::{rv2coe, ElementsError};
use crate::astro::math::mat3::Mat3;
use crate::astro::qsw;
use crate::astro::state::CartesianState;
use core::cmp::Ordering;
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
/// documented at module level (`x` radial outward, `y` transverse in-plane,
/// `z` positive orbit normal). `n` is the circular chief mean motion in rad/s
/// and `dt` is the elapsed time in seconds. `n` must be finite and positive;
/// `dt` must be finite.
///
/// Evaluates the closed-form state-transition matrix of the linearized
/// Hill / Clohessy-Wiltshire equations:
/// - `x'' - 2 n y' - 3 n^2 x = 0`
/// - `y'' + 2 n x' = 0`
/// - `z'' + n^2 z = 0`
///
/// (Hill 1878; Clohessy & Wiltshire 1960; Curtis 2020; Schaub & Junkins 2018).
pub fn cw_stm(n: f64, dt: f64) -> Result<Mat6, RtnFrameError> {
    validate_cw_parameters(n, dt)?;
    if dt == 0.0 {
        return Ok(identity_mat6());
    }

    let entries = evaluate_cw_stm_entries(n, dt);
    if entries.iter().any(|value| !value.is_finite()) {
        return Err(invalid_input("cw_stm", "matrix entries must be finite"));
    }
    Ok(assemble_cw_stm(&entries))
}

/// Propagate a relative state with the Clohessy-Wiltshire equations.
///
/// The input and output states are relative states carried in [`CartesianState`]
/// as documented at module level. The output epoch is
/// `rel.epoch_tdb_seconds + dt`.
///
/// Evaluates `X(dt) = Phi(n, dt) X(0)` for the closed-form Clohessy-Wiltshire
/// state-transition matrix [`cw_stm`] (Hill 1878; Clohessy & Wiltshire 1960;
/// Curtis 2020; Schaub & Junkins 2018), recovering exact nearest binary64
/// values in rational interval arithmetic whenever severe cancellation,
/// subnormal scaling, extreme phases, or overflow boundaries occur.
pub fn cw_propagate(
    rel: &CartesianState,
    n: f64,
    dt: f64,
) -> Result<CartesianState, RtnFrameError> {
    validate_cw_parameters(n, dt)?;
    let pos = rel.position_array();
    let vel = rel.velocity_array();
    validate_vec3("rel.position", pos)?;
    validate_vec3("rel.velocity", vel)?;

    let epoch = rel.epoch_tdb_seconds + dt;
    if !rel.epoch_tdb_seconds.is_finite() || !epoch.is_finite() {
        return Err(invalid_input("epoch_tdb_seconds", "must be finite"));
    }

    if dt == 0.0 {
        return Ok(CartesianState::new(epoch, pos, vel));
    }

    let state = [pos[0], pos[1], pos[2], vel[0], vel[1], vel[2]];
    let out = propagate_cw_state(state, n, dt);
    let out_pos = [out[0], out[1], out[2]];
    let out_vel = [out[3], out[4], out[5]];
    validate_vec3("relative.position", out_pos)?;
    validate_vec3("relative.velocity", out_vel)?;

    Ok(CartesianState::new(epoch, out_pos, out_vel))
}

// Fast-path phase bounds: above 2^-256, theta, theta^2, and theta^3 remain
// strictly normal; below 2^20 rad, range reduction by pi/2 uses at most 20
// quotient bits against a 159-bit split of pi/2, leaving >115 bits of phase
// accuracy whenever |r| >= CW_REDUCED_MIN.
const CW_FAST_PHASE_MIN: f64 = f64::from_bits(0x2ff0_0000_0000_0000); // 2^-256
const CW_FAST_PHASE_MAX: f64 = f64::from_bits(0x4130_0000_0000_0000); // 2^20

// Safety margins away from subnormal and overflow boundaries so double-double
// error-free transformations stay exact without subnormal residuals or
// overflow, and values near either boundary use exact rational rounding.
const CW_SAFE_MIN: f64 = f64::from_bits(0x03f0_0000_0000_0000); // 2^-960
const CW_SAFE_MAX: f64 = f64::from_bits(0x7f90_0000_0000_0000); // 2^1018

// Cancellation and near-root thresholds for the 106-bit double-double fast
// path. Each 1e-5 guard loses at most ~16.6 bits; even compounded across an
// STM entry and a row sum, >70 bits remain (>17 bits beyond binary64).
const CW_REDUCED_MIN: f64 = 1.0e-5;
const CW_ENTRY_CANCEL: f64 = 1.0e-5;
const CW_CANCEL_RATIO: f64 = 1.0e-5;
// Below 2^-55 rad, |4 (sin(theta) - theta) / theta| < (2/3) * 2^-110, which
// stays more than 35 bits below binary64 precision even after 1e5 cancellation.
const CW_E14_TINY_PHASE: f64 = f64::from_bits(0x3c80_0000_0000_0000); // 2^-55

// 159-bit three-part IEEE-754 split of pi/2 (error < 6e-50) and 2/pi.
const INV_PIO2: f64 = f64::from_bits(0x3fe4_5f30_6dc9_c883);
const PIO2_0: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const PIO2_1: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
const PIO2_2: f64 = f64::from_bits(0xb91f_1976_b7ed_8fbc);

// Double-double Maclaurin coefficients (-1)^k / (2k+1)! for (sin(x) - x) / x^3.
const SIN_S1: (f64, f64) = (
    f64::from_bits(0xbfc5_5555_5555_5555),
    f64::from_bits(0xbc65_5555_5555_5555),
);
const SIN_S2: (f64, f64) = (
    f64::from_bits(0x3f81_1111_1111_1111),
    f64::from_bits(0x3c01_1111_1111_1111),
);
const SIN_S3: (f64, f64) = (
    f64::from_bits(0xbf2a_01a0_1a01_a01a),
    f64::from_bits(0xbb6a_01a0_1a01_a01a),
);
const SIN_S4: (f64, f64) = (
    f64::from_bits(0x3ec7_1de3_a556_c734),
    f64::from_bits(0xbb6c_154f_8ddc_6c00),
);
const SIN_S5: (f64, f64) = (
    f64::from_bits(0xbe5a_e645_67f5_44e4),
    f64::from_bits(0x3afc_062e_06d1_f209),
);
const SIN_S6: (f64, f64) = (
    f64::from_bits(0x3de6_1246_13a8_6d09),
    f64::from_bits(0x3a8f_28e0_cc74_8ebe),
);
const SIN_S7: (f64, f64) = (
    f64::from_bits(0xbd6a_e7f3_e733_b81f),
    f64::from_bits(0xb9e1_d865_6b0e_e8cb),
);
const SIN_S8_HI: f64 = f64::from_bits(0x3ce9_52c7_7030_ad4a);
const SIN_S9_HI: f64 = f64::from_bits(0xbc62_f49b_4681_4157);
const SIN_S10_HI: f64 = f64::from_bits(0x3bd7_1b8e_f6dc_f572);
const SIN_S11_HI: f64 = f64::from_bits(0xbb47_61b4_1316_381a);
const SIN_S12_HI: f64 = f64::from_bits(0x3ab3_f3cc_dd16_5fa9);

// Double-double Maclaurin coefficients (-1)^k / (2k)! for (cos(x) - 1) / x^2.
const COS_C1: (f64, f64) = (f64::from_bits(0xbfe0_0000_0000_0000), 0.0);
const COS_C2: (f64, f64) = (
    f64::from_bits(0x3fa5_5555_5555_5555),
    f64::from_bits(0x3c45_5555_5555_5555),
);
const COS_C3: (f64, f64) = (
    f64::from_bits(0xbf56_c16c_16c1_6c17),
    f64::from_bits(0x3bef_49f4_9f49_f49f),
);
const COS_C4: (f64, f64) = (
    f64::from_bits(0x3efa_01a0_1a01_a01a),
    f64::from_bits(0x3b3a_01a0_1a01_a01a),
);
const COS_C5: (f64, f64) = (
    f64::from_bits(0xbe92_7e4f_b778_9f5c),
    f64::from_bits(0xbb3c_bbc0_5b4f_a99a),
);
const COS_C6: (f64, f64) = (
    f64::from_bits(0x3e21_eed8_eff8_d898),
    f64::from_bits(0xbac2_aec9_59e1_4c06),
);
const COS_C7: (f64, f64) = (
    f64::from_bits(0xbda9_3974_a8c0_7c9d),
    f64::from_bits(0xba30_5d6f_8a2e_fd1f),
);
const COS_C8_HI: f64 = f64::from_bits(0x3d2a_e7f3_e733_b81f);
const COS_C9_HI: f64 = f64::from_bits(0xbca6_8278_63b9_7d97);
const COS_C10_HI: f64 = f64::from_bits(0x3c1e_542b_a402_0225);
const COS_C11_HI: f64 = f64::from_bits(0xbb90_ce39_6db7_f853);
const COS_C12_HI: f64 = f64::from_bits(0x3aff_2cf0_1972_f578);

// Indices of the 11 distinct non-constant entries in Phi(n, dt):
//   [e00,  0,   0,  e03, e04,  0 ]
//   [e10,  1,   0, -e04, e14,  0 ]
//   [  0,  0, e22,    0,   0, e03]
//   [e30,  0,   0,  e22, e34,  0 ]
//   [e40,  0,   0, -e34, e44,  0 ]
//   [  0,  0, e52,    0,   0, e22]
const STM_E00: usize = 0; // 4 - 3 cos(theta)
const STM_E03: usize = 1; // sin(theta) / n             (= Phi[2][5])
const STM_E04: usize = 2; // 2 (1 - cos(theta)) / n     (= -Phi[1][3])
const STM_E10: usize = 3; // 6 (sin(theta) - theta)
const STM_E14: usize = 4; // 4 sin(theta) / n - 3 dt
const STM_E22: usize = 5; // cos(theta)                 (= Phi[3][3] = Phi[5][5])
const STM_E30: usize = 6; // 3 n sin(theta)
const STM_E34: usize = 7; // 2 sin(theta)               (= -Phi[4][3])
const STM_E40: usize = 8; // -6 n (1 - cos(theta))
const STM_E44: usize = 9; // 4 cos(theta) - 3
const STM_E52: usize = 10; // -n sin(theta)

#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Dd {
    const ZERO: Self = Self(0.0, 0.0);
    const ONE: Self = Self(1.0, 0.0);

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self(x, 0.0)
    }

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    #[inline]
    fn scale_pow2(self, factor: f64) -> Self {
        Self(self.0 * factor, self.1 * factor)
    }

    #[inline]
    fn add_f64(self, b: f64) -> Self {
        let (s_hi, s_lo) = two_sum(self.0, b);
        let (hi, lo) = two_sum(s_hi, s_lo + self.1);
        Self(hi, lo)
    }

    #[inline]
    fn add(self, b: Self) -> Self {
        let (s_hi, s_lo) = two_sum(self.0, b.0);
        let (t_hi, t_lo) = two_sum(self.1, b.1);
        let (v_hi, v_lo) = two_sum(s_hi, s_lo + t_hi);
        let (hi, lo) = two_sum(v_hi, v_lo + t_lo);
        Self(hi, lo)
    }

    #[inline]
    fn sub(self, b: Self) -> Self {
        self.add(b.neg())
    }

    #[inline]
    fn mul_f64(self, b: f64) -> Self {
        let (p, e) = two_prod(self.0, b);
        let (hi, lo) = two_sum(p, libm::fma(self.1, b, e));
        Self(hi, lo)
    }

    #[inline]
    fn mul(self, b: Self) -> Self {
        let (p, e) = two_prod(self.0, b.0);
        let (hi, lo) = two_sum(p, libm::fma(self.0, b.1, libm::fma(self.1, b.0, e)));
        Self(hi, lo)
    }

    #[inline]
    fn sqr(self) -> Self {
        let (p, e) = two_prod(self.0, self.0);
        let (hi, lo) = two_sum(p, libm::fma(2.0 * self.0, self.1, e));
        Self(hi, lo)
    }

    #[inline]
    fn div_f64(self, b: f64) -> Self {
        let q1 = self.0 / b;
        let (p_hi, p_lo) = two_prod(q1, b);
        let rem = self.sub(Self(p_hi, p_lo));
        let q2 = rem.0 / b;
        let (hi, lo) = two_sum(q1, q2);
        Self(hi, lo)
    }

    #[inline]
    fn div(self, b: Self) -> Self {
        let q1 = self.0 / b.0;
        let r1 = self.sub(b.mul_f64(q1));
        let q2 = r1.0 / b.0;
        let r2 = r1.sub(b.mul_f64(q2));
        let q3 = r2.0 / b.0;
        let (s_hi, s_lo) = two_sum(q1, q2);
        let (hi, lo) = two_sum(s_hi, s_lo + q3);
        Self(hi, lo)
    }
}

struct CwStmFast {
    entries: [Dd; 11],
    safe: [bool; 11],
}

struct TrigTriple {
    a: BigRational,
    b: BigRational,
    c: BigRational,
}

fn validate_cw_parameters(n: f64, dt: f64) -> Result<(), RtnFrameError> {
    if !n.is_finite() || n <= 0.0 {
        return Err(invalid_input("n", "must be finite and positive"));
    }
    if !dt.is_finite() {
        return Err(invalid_input("dt", "must be finite"));
    }
    Ok(())
}

fn identity_mat6() -> Mat6 {
    let mut matrix = [[0.0_f64; 6]; 6];
    for (idx, row) in matrix.iter_mut().enumerate() {
        row[idx] = 1.0;
    }
    matrix
}

fn is_safe_normal(value: f64) -> bool {
    (CW_SAFE_MIN..CW_SAFE_MAX).contains(&value.abs())
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = libm::fma(a, b, -p);
    (p, e)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

// Evaluate (sin(x), cos(x) - 1, sin(x) - x) to >105 bits for |x| <= pi/8
// using 12-term Maclaurin expansions (truncation < 2^-120).
fn dd_sincos_small(x: Dd) -> (Dd, Dd, Dd) {
    let u = x.sqr();

    let mut s_tail = SIN_S12_HI;
    s_tail = libm::fma(s_tail, u.0, SIN_S11_HI);
    s_tail = libm::fma(s_tail, u.0, SIN_S10_HI);
    s_tail = libm::fma(s_tail, u.0, SIN_S9_HI);
    s_tail = libm::fma(s_tail, u.0, SIN_S8_HI);
    let mut s_poly = Dd::from_f64(s_tail);
    for &(hi, lo) in &[SIN_S7, SIN_S6, SIN_S5, SIN_S4, SIN_S3, SIN_S2, SIN_S1] {
        s_poly = s_poly.mul(u).add(Dd(hi, lo));
    }
    let smt = x.mul(u).mul(s_poly);
    let sx = x.add(smt);

    let mut c_tail = COS_C12_HI;
    c_tail = libm::fma(c_tail, u.0, COS_C11_HI);
    c_tail = libm::fma(c_tail, u.0, COS_C10_HI);
    c_tail = libm::fma(c_tail, u.0, COS_C9_HI);
    c_tail = libm::fma(c_tail, u.0, COS_C8_HI);
    let mut c_poly = Dd::from_f64(c_tail);
    for &(hi, lo) in &[COS_C7, COS_C6, COS_C5, COS_C4, COS_C3, COS_C2, COS_C1] {
        c_poly = c_poly.mul(u).add(Dd(hi, lo));
    }
    let cm1 = u.mul(c_poly);

    (sx, cm1, smt)
}

// Evaluate (sin(r), cos(r), cos(r) - 1, sin(r) - r) for |r| <= pi/4.
fn dd_sincos_reduced(r: Dd) -> (Dd, Dd, Dd, Dd) {
    if r.0.abs() > 0.4 {
        let x = r.scale_pow2(0.5);
        let (sx, cm1x, smtx) = dd_sincos_small(x);
        let cx = cm1x.add_f64(1.0);
        let sin_r = sx.mul(cx).scale_pow2(2.0);
        let cm1_r = sx.sqr().scale_pow2(-2.0);
        let cos_r = cm1_r.add_f64(1.0);
        let smt_r = x.mul(cm1x).add(smtx.mul(cx)).scale_pow2(2.0);
        (sin_r, cos_r, cm1_r, smt_r)
    } else {
        let (sr, cm1r, smtr) = dd_sincos_small(r);
        (sr, cm1r.add_f64(1.0), cm1r, smtr)
    }
}

// Fast double-double evaluation of the 11 distinct Clohessy-Wiltshire STM
// entries from the closed-form solution of the linearized Hill /
// Clohessy-Wiltshire equations (Hill 1878; Clohessy & Wiltshire 1960;
// Curtis 2020; Schaub & Junkins 2018).
fn cw_stm_fast(n: f64, dt: f64) -> Option<CwStmFast> {
    let (th_hi, th_lo) = two_prod(n, dt);
    if !(CW_FAST_PHASE_MIN..CW_FAST_PHASE_MAX).contains(&th_hi.abs()) {
        return None;
    }
    let theta = Dd(th_hi, th_lo);

    let k_f = libm::round(th_hi * INV_PIO2);
    let k = k_f as i64;
    let r = if k == 0 {
        theta
    } else {
        let (p0_hi, p0_lo) = two_prod(k_f, PIO2_0);
        let (p1_hi, p1_lo) = two_prod(k_f, PIO2_1);
        let p2 = k_f * PIO2_2;
        let rem = theta
            .sub(Dd(p0_hi, p0_lo))
            .sub(Dd(p1_hi, p1_lo))
            .add_f64(-p2);
        if rem.0.abs() < CW_REDUCED_MIN {
            return None;
        }
        rem
    };

    let (sin_r, cos_r, cm1_r, smt_r) = dd_sincos_reduced(r);
    let (s, c) = match k.rem_euclid(4) {
        0 => (sin_r, cos_r),
        1 => (cos_r, sin_r.neg()),
        2 => (sin_r.neg(), cos_r.neg()),
        _ => (cos_r.neg(), sin_r),
    };

    // h = 1 - cos(theta), cancellation-free across all quadrants.
    let h = if k == 0 {
        cm1_r.neg()
    } else if c.0 <= 0.5 {
        Dd::ONE.sub(c)
    } else {
        s.sqr().div(c.add_f64(1.0))
    };

    // sin(theta) - theta, cancellation-free for k == 0 and via 106-bit
    // difference for k != 0 (|theta| >= pi/4).
    let smt = if k == 0 { smt_r } else { s.sub(theta) };

    let mut entries = [Dd::ZERO; 11];
    let mut safe = [false; 11];
    let n_safe = is_safe_normal(n);

    // STM_E00 = 4 - 3 cos(theta) = 1 + 3 h (same-sign sum in both branches).
    entries[STM_E00] = if c.0 <= 0.0 {
        c.mul_f64(-3.0).add_f64(4.0)
    } else {
        h.mul_f64(3.0).add_f64(1.0)
    };
    safe[STM_E00] = is_safe_normal(entries[STM_E00].0);

    // STM_E03 = sin(theta) / n.
    entries[STM_E03] = s.div_f64(n);
    safe[STM_E03] = n_safe && is_safe_normal(s.0) && is_safe_normal(entries[STM_E03].0);

    // STM_E04 = 2 (1 - cos(theta)) / n = 2 h / n.
    let two_h = h.scale_pow2(2.0);
    entries[STM_E04] = two_h.div_f64(n);
    safe[STM_E04] = n_safe && is_safe_normal(two_h.0) && is_safe_normal(entries[STM_E04].0);

    // STM_E10 = 6 (sin(theta) - theta).
    entries[STM_E10] = smt.mul_f64(6.0);
    safe[STM_E10] = is_safe_normal(smt.0) && is_safe_normal(entries[STM_E10].0);

    // STM_E14 = 4 sin(theta) / n - 3 dt = dt + 4 (sin(theta) - theta) / n.
    if k == 0 {
        if th_hi.abs() < CW_E14_TINY_PHASE {
            entries[STM_E14] = Dd::from_f64(dt);
            safe[STM_E14] = is_safe_normal(dt);
        } else {
            let corr = smt.scale_pow2(4.0).div_f64(n);
            entries[STM_E14] = corr.add_f64(dt);
            safe[STM_E14] = n_safe
                && is_safe_normal(smt.0)
                && is_safe_normal(dt)
                && is_safe_normal(corr.0)
                && is_safe_normal(entries[STM_E14].0);
        }
    } else {
        let q = s.scale_pow2(4.0).div_f64(n);
        let (t3_hi, t3_lo) = two_prod(-3.0, dt);
        let t3 = Dd(t3_hi, t3_lo);
        entries[STM_E14] = q.add(t3);
        safe[STM_E14] = n_safe
            && is_safe_normal(s.0)
            && is_safe_normal(q.0)
            && is_safe_normal(t3.0)
            && is_safe_normal(entries[STM_E14].0)
            && entries[STM_E14].0.abs() >= CW_ENTRY_CANCEL * t3.0.abs();
    }

    // STM_E22 = cos(theta).
    entries[STM_E22] = c;
    safe[STM_E22] = is_safe_normal(c.0);

    // STM_E30 = 3 n sin(theta).
    let (n3_hi, n3_lo) = two_prod(3.0, n);
    entries[STM_E30] = s.mul(Dd(n3_hi, n3_lo));
    safe[STM_E30] = n_safe
        && is_safe_normal(n3_hi)
        && is_safe_normal(s.0)
        && is_safe_normal(entries[STM_E30].0);

    // STM_E34 = 2 sin(theta).
    entries[STM_E34] = s.scale_pow2(2.0);
    safe[STM_E34] = is_safe_normal(s.0) && is_safe_normal(entries[STM_E34].0);

    // STM_E40 = -6 n (1 - cos(theta)) = -6 n h.
    let (n6_hi, n6_lo) = two_prod(-6.0, n);
    entries[STM_E40] = h.mul(Dd(n6_hi, n6_lo));
    safe[STM_E40] = n_safe
        && is_safe_normal(n6_hi)
        && is_safe_normal(h.0)
        && is_safe_normal(entries[STM_E40].0);

    // STM_E44 = 4 cos(theta) - 3 = 1 - 4 h.
    entries[STM_E44] = if c.0 <= 0.5 {
        c.scale_pow2(4.0).add_f64(-3.0)
    } else {
        Dd::ONE.sub(h.scale_pow2(4.0))
    };
    safe[STM_E44] =
        is_safe_normal(entries[STM_E44].0) && entries[STM_E44].0.abs() >= CW_ENTRY_CANCEL;

    // STM_E52 = -n sin(theta).
    entries[STM_E52] = s.mul_f64(-n);
    safe[STM_E52] = n_safe && is_safe_normal(s.0) && is_safe_normal(entries[STM_E52].0);

    Some(CwStmFast { entries, safe })
}

fn evaluate_cw_stm_entries(n: f64, dt: f64) -> [f64; 11] {
    if let Some(fast) = cw_stm_fast(n, dt) {
        let hi = fast.entries.map(|v| v.0);
        if fast.safe.iter().all(|&ok| ok) {
            return hi;
        }
        return recover_cw_stm_entries(n, dt, hi, fast.safe);
    }
    recover_cw_stm_entries(n, dt, [0.0; 11], [false; 11])
}

#[cold]
fn recover_cw_stm_entries(n: f64, dt: f64, mut entries: [f64; 11], safe: [bool; 11]) -> [f64; 11] {
    let r_n = exact_rational(n);
    let r_dt = exact_rational(dt);
    let phase = &r_n * &r_dt;
    let zero = BigRational::zero();
    let one = BigRational::from_integer(BigInt::from(1));
    let two = BigRational::from_integer(BigInt::from(2));
    let three = BigRational::from_integer(BigInt::from(3));
    let four = BigRational::from_integer(BigInt::from(4));
    let six = BigRational::from_integer(BigInt::from(6));
    let inv_n = &one / &r_n;

    let mut triples: [Option<TrigTriple>; 11] = core::array::from_fn(|_| None);
    if !safe[STM_E00] {
        triples[STM_E00] = Some(TrigTriple {
            a: four.clone(),
            b: zero.clone(),
            c: -&three,
        });
    }
    if !safe[STM_E03] {
        triples[STM_E03] = Some(TrigTriple {
            a: zero.clone(),
            b: inv_n.clone(),
            c: zero.clone(),
        });
    }
    if !safe[STM_E04] {
        let two_over_n = &two * &inv_n;
        triples[STM_E04] = Some(TrigTriple {
            a: two_over_n.clone(),
            b: zero.clone(),
            c: -two_over_n,
        });
    }
    if !safe[STM_E10] {
        triples[STM_E10] = Some(TrigTriple {
            a: -(&six * &phase),
            b: six.clone(),
            c: zero.clone(),
        });
    }
    if !safe[STM_E14] {
        triples[STM_E14] = Some(TrigTriple {
            a: -(&three * &r_dt),
            b: &four * &inv_n,
            c: zero.clone(),
        });
    }
    if !safe[STM_E22] {
        triples[STM_E22] = Some(TrigTriple {
            a: zero.clone(),
            b: zero.clone(),
            c: one.clone(),
        });
    }
    if !safe[STM_E30] {
        triples[STM_E30] = Some(TrigTriple {
            a: zero.clone(),
            b: &three * &r_n,
            c: zero.clone(),
        });
    }
    if !safe[STM_E34] {
        triples[STM_E34] = Some(TrigTriple {
            a: zero.clone(),
            b: two.clone(),
            c: zero.clone(),
        });
    }
    if !safe[STM_E40] {
        let six_n = &six * &r_n;
        triples[STM_E40] = Some(TrigTriple {
            a: -&six_n,
            b: zero.clone(),
            c: six_n,
        });
    }
    if !safe[STM_E44] {
        triples[STM_E44] = Some(TrigTriple {
            a: -&three,
            b: zero.clone(),
            c: four,
        });
    }
    if !safe[STM_E52] {
        triples[STM_E52] = Some(TrigTriple {
            a: zero,
            b: -&r_n,
            c: BigRational::zero(),
        });
    }

    let exact = evaluate_trig_triples(&phase, &triples);
    for (idx, value) in exact.into_iter().enumerate() {
        if let Some(v) = value {
            entries[idx] = v;
        }
    }
    entries
}

fn assemble_cw_stm(e: &[f64; 11]) -> Mat6 {
    [
        [e[STM_E00], 0.0, 0.0, e[STM_E03], e[STM_E04], 0.0],
        [e[STM_E10], 1.0, 0.0, -e[STM_E04], e[STM_E14], 0.0],
        [0.0, 0.0, e[STM_E22], 0.0, 0.0, e[STM_E03]],
        [e[STM_E30], 0.0, 0.0, e[STM_E22], e[STM_E34], 0.0],
        [e[STM_E40], 0.0, 0.0, -e[STM_E34], e[STM_E44], 0.0],
        [0.0, 0.0, e[STM_E52], 0.0, 0.0, e[STM_E22]],
    ]
}

fn combine_row_terms<const K: usize>(terms: [(Dd, bool, f64); K]) -> Option<f64> {
    let mut sum = Dd::ZERO;
    let mut abs_sum = 0.0_f64;
    for (coeff, coeff_safe, state_val) in terms {
        if state_val == 0.0 {
            continue;
        }
        if !coeff_safe {
            return None;
        }
        let prod = coeff.mul_f64(state_val);
        if !is_safe_normal(prod.0) {
            return None;
        }
        sum = sum.add(prod);
        abs_sum += prod.0.abs();
    }
    if abs_sum == 0.0 {
        return Some(0.0);
    }
    if !is_safe_normal(sum.0) || !abs_sum.is_finite() || sum.0.abs() < CW_CANCEL_RATIO * abs_sum {
        return None;
    }
    Some(sum.0)
}

fn propagate_cw_state(state: [f64; 6], n: f64, dt: f64) -> [f64; 6] {
    let [x, y, z, vx, vy, vz] = state;
    if let Some(fast) = cw_stm_fast(n, dt) {
        let e = &fast.entries;
        let s = &fast.safe;
        let rows = [
            combine_row_terms([
                (e[STM_E00], s[STM_E00], x),
                (e[STM_E03], s[STM_E03], vx),
                (e[STM_E04], s[STM_E04], vy),
            ]),
            combine_row_terms([
                (e[STM_E10], s[STM_E10], x),
                (Dd::ONE, true, y),
                (e[STM_E04].neg(), s[STM_E04], vx),
                (e[STM_E14], s[STM_E14], vy),
            ]),
            combine_row_terms([(e[STM_E22], s[STM_E22], z), (e[STM_E03], s[STM_E03], vz)]),
            combine_row_terms([
                (e[STM_E30], s[STM_E30], x),
                (e[STM_E22], s[STM_E22], vx),
                (e[STM_E34], s[STM_E34], vy),
            ]),
            combine_row_terms([
                (e[STM_E40], s[STM_E40], x),
                (e[STM_E34].neg(), s[STM_E34], vx),
                (e[STM_E44], s[STM_E44], vy),
            ]),
            combine_row_terms([(e[STM_E52], s[STM_E52], z), (e[STM_E22], s[STM_E22], vz)]),
        ];
        if rows.iter().all(Option::is_some) {
            return rows.map(|v| v.expect("all fast rows succeeded"));
        }
        return recover_cw_state(state, n, dt, rows);
    }
    recover_cw_state(state, n, dt, [None; 6])
}

// Exact rational evaluation of each component of X(dt) = Phi(n, dt) X(0) as
// A_i + B_i * sin(n * dt) + C_i * cos(n * dt) (Hill 1878; Clohessy &
// Wiltshire 1960; Curtis 2020; Schaub & Junkins 2018).
#[cold]
fn recover_cw_state(state: [f64; 6], n: f64, dt: f64, rows: [Option<f64>; 6]) -> [f64; 6] {
    let r_n = exact_rational(n);
    let r_dt = exact_rational(dt);
    let phase = &r_n * &r_dt;
    let [x, y, z, vx, vy, vz] = state.map(exact_rational);

    let zero = BigRational::zero();
    let two = BigRational::from_integer(BigInt::from(2));
    let three = BigRational::from_integer(BigInt::from(3));
    let four = BigRational::from_integer(BigInt::from(4));
    let six = BigRational::from_integer(BigInt::from(6));

    let mut triples: [Option<TrigTriple>; 6] = core::array::from_fn(|_| None);
    if rows[0].is_none() {
        let two_vy_over_n = (&two * &vy) / &r_n;
        triples[0] = Some(TrigTriple {
            a: &four * &x + &two_vy_over_n,
            b: &vx / &r_n,
            c: -(&three * &x) - &two_vy_over_n,
        });
    }
    if rows[1].is_none() {
        let two_vx_over_n = (&two * &vx) / &r_n;
        let drift_rate = &six * &r_n * &x + &three * &vy;
        triples[1] = Some(TrigTriple {
            a: &y - drift_rate * &r_dt - &two_vx_over_n,
            b: &six * &x + (&four * &vy) / &r_n,
            c: two_vx_over_n,
        });
    }
    if rows[2].is_none() {
        triples[2] = Some(TrigTriple {
            a: zero.clone(),
            b: &vz / &r_n,
            c: z.clone(),
        });
    }
    if rows[3].is_none() {
        triples[3] = Some(TrigTriple {
            a: zero.clone(),
            b: &three * &r_n * &x + &two * &vy,
            c: vx.clone(),
        });
    }
    if rows[4].is_none() {
        let six_n_x = &six * &r_n * &x;
        triples[4] = Some(TrigTriple {
            a: -&six_n_x - &three * &vy,
            b: -(&two * &vx),
            c: six_n_x + &four * &vy,
        });
    }
    if rows[5].is_none() {
        triples[5] = Some(TrigTriple {
            a: zero,
            b: -&r_n * &z,
            c: vz,
        });
    }

    let exact = evaluate_trig_triples(&phase, &triples);
    core::array::from_fn(|idx| rows[idx].unwrap_or_else(|| exact[idx].expect("recovered row")))
}

fn exact_rational(value: f64) -> BigRational {
    BigRational::from_float(value).expect("validated finite binary64")
}

// Certified interval rounding of a + b*sin(phase) + c*cos(phase) for nonzero
// rational phase. By Lindemann-Weierstrass, e^(i*phase) is transcendental for
// nonzero rational phase, so any triple with (b, c) != (0, 0) cannot equal an
// exact binary64 midpoint or overflow threshold and resolves at finite width.
fn evaluate_trig_triples(phase: &BigRational, triples: &[Option<TrigTriple>]) -> Vec<Option<f64>> {
    let mut results = vec![None; triples.len()];
    let mut pending = Vec::new();
    for (idx, maybe_triple) in triples.iter().enumerate() {
        let Some(triple) = maybe_triple else {
            continue;
        };
        if triple.b.is_zero() && triple.c.is_zero() {
            results[idx] = Some(rational_to_f64(&triple.a));
        } else {
            pending.push(idx);
        }
    }
    if pending.is_empty() {
        return results;
    }

    let mut precision = 128_usize;
    loop {
        let (sin, cos, trig_err) = phase_sin_cos(phase, precision);
        let mut next_pending = Vec::new();
        for idx in pending {
            let triple = triples[idx].as_ref().expect("pending triple");
            let approx = &triple.a + &triple.b * &sin + &triple.c * &cos;
            let bound = (triple.b.abs() + triple.c.abs()) * &trig_err;
            let lo = rational_to_f64(&(&approx - &bound));
            let hi = rational_to_f64(&(&approx + &bound));
            if lo.to_bits() == hi.to_bits() {
                results[idx] = Some(lo);
            } else if lo == 0.0 && hi == 0.0 && precision >= 16_384 {
                results[idx] = Some(0.0);
            } else {
                next_pending.push(idx);
            }
        }
        if next_pending.is_empty() {
            break;
        }
        pending = next_pending;
        precision *= 2;
    }
    results
}

// Exact nearest-even IEEE-754 binary64 conversion of a BigRational, returning
// +/-inf when |value| >= 2^1024 - 2^970 and +/-0.0 on underflow.
fn rational_to_f64(value: &BigRational) -> f64 {
    if value.is_zero() {
        return 0.0;
    }
    let neg = value.is_negative();
    let p = value.numer().magnitude();
    let d = value.denom().magnitude();

    // Since 2^(bits(p)-1) <= p < 2^bits(p) and 2^(bits(d)-1) <= d < 2^bits(d),
    // floor(log2(p / d)) is either e0 or e0 - 1 where e0 = bits(p) - bits(d).
    let e0 = p.bits() as i64 - d.bits() as i64;
    if e0 > 1024 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if e0 < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }
    let ge = if e0 >= 0 {
        *p >= (d << (e0 as usize))
    } else {
        (p << ((-e0) as usize)) >= *d
    };
    let e = if ge { e0 } else { e0 - 1 };

    if e > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if e < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }

    // Convert (p / d) * 2^s to the nearest integer (ties to even), with unit 2^-s.
    let s = (52 - e).min(1074);
    let (num, den) = if s >= 0 {
        (p << (s as usize), d.clone())
    } else {
        (p.clone(), d << ((-s) as usize))
    };
    let q = &num / &den;
    let r = &num - &q * &den;
    let mut m = q.to_u64().expect("rounded significand fits in u64");
    let twice_r = &r << 1_usize;
    match twice_r.cmp(&den) {
        Ordering::Greater => m += 1,
        Ordering::Equal if (m & 1) == 1 => m += 1,
        _ => {}
    }
    let mag = libm::ldexp(m as f64, (-s) as i32);
    if neg {
        -mag
    } else {
        mag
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

    let n = (MU_EARTH / crate::astro::math::powi(radius_km, 3)).sqrt();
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

    let n = (MU_EARTH / crate::astro::math::powi(elements.a, 3)).sqrt();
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
    //! G. W. Hill, "Researches in the Lunar Theory" (1878);
    //! W. H. Clohessy and R. S. Wiltshire, "Terminal Guidance System for
    //! Satellite Rendezvous" (1960); H. D. Curtis, "Orbital Mechanics for
    //! Engineering Students" (2020); H. Schaub and J. L. Junkins, "Analytical
    //! Mechanics of Space Systems" (2018).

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
        // Exact recovery locks where naive intermediates overflow. At zero
        // elapsed time even 6*n outside binary64 leaves the STM equal to I_6.
        assert_eq!(cw_stm(f64::MAX, 0.0).unwrap(), identity6());
        assert_eq!(cw_stm(f64::from_bits(1), 1.0).unwrap()[2][5], 1.0);

        // 2*vx overflows, but -2*vx*sin(1.5) fits. In the independent z
        // component, vz * sin(1.5) / 2 = 1.49624... * 2^-1074 rounds to
        // 1 * 2^-1074 (bits = 1).
        let vx = f64::from_bits(0x7fe0_0000_0000_0000);
        let initial = CartesianState::new(0.0, [0.0; 3], [vx, 0.0, f64::from_bits(3)]);
        let result = cw_propagate(&initial, 2.0, 0.75).unwrap();
        assert_eq!(result.position_km.z.to_bits(), 1);
        assert_eq!(result.velocity_km_s.y.to_bits(), 0xffef_eb7a_9b2c_6d8b);
    }

    // Exact recovery locks for tiny n*dt. At tiny n*dt the leading velocity
    // terms in x and y are vx*dt + vy*n*dt² and vy*dt - vx*n*dt², respectively.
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

    #[test]
    fn cw_recovers_underflowed_fast_path_stm_entries() {
        // Near multiples of pi with extreme n, individual STM entries underflow
        // to +/-0.0 in binary64 even though n * dt is exact and the propagated
        // state product is finite and normal.
        //
        // STM_E03 = sin(pi) / 2^1023 underflows to 0.0; multiplying by 2^1021
        // gives z(dt) = sin(pi) / 4 = 3.061616997868383e-17 km.
        let n_e03 = libm::ldexp(1.0, 1023);
        let dt_e03 = libm::ldexp(std::f64::consts::PI, -1023);
        let vz_e03 = libm::ldexp(1.0, 1021);
        let res_e03 = cw_propagate(
            &CartesianState::new(0.0, [0.0; 3], [0.0, 0.0, vz_e03]),
            n_e03,
            dt_e03,
        )
        .unwrap();
        assert_eq!(res_e03.position_km.z.to_bits(), 0x3c81_a626_3314_5c07);

        // Combined-term case: with z0 = 1e-17, cos(pi)*z0 = -1e-17 while the
        // underflowed STM_E03 term contributes +3.0616e-17, flipping the sign
        // to +2.061616997868383e-17 km.
        let res_e03_flip = cw_propagate(
            &CartesianState::new(0.0, [0.0, 0.0, 1.0e-17], [0.0, 0.0, vz_e03]),
            n_e03,
            dt_e03,
        )
        .unwrap();
        assert_eq!(res_e03_flip.position_km.z.to_bits(), 0x3c77_c4d1_c305_4dc2);

        // STM_E04 = 2*(1 - cos(2*pi)) / 2^975 underflows to 0.0; multiplying by
        // vy = 2^1021 gives x(dt) = 4.221448358594366e-18 km.
        let n_e04 = libm::ldexp(1.0, 975);
        let dt_e04 = libm::ldexp(2.0 * std::f64::consts::PI, -975);
        let vy_e04 = libm::ldexp(1.0, 1021);
        let res_e04 = cw_propagate(
            &CartesianState::new(0.0, [0.0; 3], [0.0, vy_e04, 0.0]),
            n_e04,
            dt_e04,
        )
        .unwrap();
        assert_eq!(res_e04.position_km.x.to_bits(), 0x3c53_77ce_858a_5d48);

        // Combined-term sign flip on STM_E04 with x0 = -1e-18.
        let res_e04_flip = cw_propagate(
            &CartesianState::new(0.0, [-1.0e-18, 0.0, 0.0], [0.0, vy_e04, 0.0]),
            n_e04,
            dt_e04,
        )
        .unwrap();
        assert_eq!(res_e04_flip.position_km.x.to_bits(), 0x3c4d_b66e_222b_98ba);

        // STM_E30 = 3*n*sin(2*pi), STM_E40 = -6*n*(1 - cos(2*pi)), and
        // STM_E52 = -n*sin(2*pi) underflow to +/-0.0 at n = 2^-1020.
        let n_e40 = libm::ldexp(1.0, -1020);
        let dt_e40 = libm::ldexp(2.0 * std::f64::consts::PI, 1020);
        let x_e40 = libm::ldexp(1.0, 1018);
        let z_e52 = libm::ldexp(1.0, 1021);
        let res_e40 = cw_propagate(
            &CartesianState::new(0.0, [x_e40, 0.0, z_e52], [0.0; 3]),
            n_e40,
            dt_e40,
        )
        .unwrap();
        assert_eq!(res_e40.velocity_km_s.x.to_bits(), 0xbcaa_7939_4c9e_8a0a);
        assert_eq!(res_e40.velocity_km_s.y.to_bits(), 0xb96d_33b5_c84f_8bec);
        assert_eq!(res_e40.velocity_km_s.z.to_bits(), 0x3cc1_a626_3314_5c07);

        // Combined-term sign flip on STM_E40 with vy0 = +1e-32.
        let res_e40_flip = cw_propagate(
            &CartesianState::new(0.0, [x_e40, 0.0, 0.0], [0.0, 1.0e-32, 0.0]),
            n_e40,
            dt_e40,
        )
        .unwrap();
        assert_eq!(
            res_e40_flip.velocity_km_s.y.to_bits(),
            0xb966_b62c_d2e5_621f
        );

        // Direct row check at x0 = 2^1021 (where y(dt) overflows binary64):
        // vy(dt) = -6 * 2^-1020 * (1 - cos(2*pi)) * 2^1021 = -3.599423478388458e-31.
        let raw_e40 = propagate_cw_state(
            [libm::ldexp(1.0, 1021), 0.0, 0.0, 0.0, 0.0, 0.0],
            n_e40,
            dt_e40,
        );
        assert_eq!(raw_e40[4].to_bits(), 0xb99d_33b5_c84f_8bec);

        // Fast path must reject or mark unsafe every underflowed STM entry so
        // cw_stm routes it through exact rational rounding.
        assert!(cw_stm_fast(n_e03, dt_e03).is_none_or(|f| !f.safe[STM_E03]));
        assert!(cw_stm_fast(n_e04, dt_e04).is_none_or(|f| !f.safe[STM_E04]));
        assert!(cw_stm_fast(n_e40, dt_e40)
            .is_none_or(|f| !f.safe[STM_E30] && !f.safe[STM_E40] && !f.safe[STM_E52]));

        // A zero fast-path coefficient must never pass combine_row_terms.
        assert_eq!(combine_row_terms([(Dd::ZERO, true, 1.0)]), None);
    }

    #[test]
    fn cw_avoids_fast_path_cancellation_amplification() {
        // Near-root STM_E44 (4 cos(theta) - 3) and STM_E14 (4 sin(theta)/n - 3 dt)
        // cases must match 120-digit closed-form values to exact binary64 bits.
        let stm_e44_neg24 = cw_stm(
            f64::from_bits(0x411d_1564_703a_4e0d),
            f64::from_bits(0xbf0a_ec2e_fc7a_abfd),
        )
        .unwrap();
        assert_eq!(stm_e44_neg24[4][4].to_bits(), 0x3fc3_44b6_c823_b84d);

        let stm_e44_6p95 = cw_stm(0.7, f64::from_bits(0x4023_e075_0e16_1d77)).unwrap();
        assert_eq!(stm_e44_6p95[4][4].to_bits(), 0x3fc0_240b_7803_46fd);

        let stm_e44_9p99e7 = cw_stm(0.7, f64::from_bits(0x41a1_0368_e66f_ecb7)).unwrap();
        assert_eq!(stm_e44_9p99e7[4][4].to_bits(), 0x3fc1_ad42_e10d_ff4f);

        let stm_e44_lt1 = cw_stm(1.0, f64::from_bits(0x3fe5_5031_d277_c5f5)).unwrap();
        assert_eq!(stm_e44_lt1[4][4].to_bits(), 0x3fc2_92a3_0553_260f);

        let stm_e14_1544 = cw_stm(0.7, f64::from_bits(0x4001_a54d_880b_b3ef)).unwrap();
        assert_eq!(stm_e14_1544[1][4].to_bits(), 0xbfec_f502_d245_de94);

        let stm_e14_1524 = cw_stm(0.7, f64::from_bits(0x4001_6ac9_dfd1_3047)).unwrap();
        assert_eq!(stm_e14_1524[1][4].to_bits(), 0xbfea_5947_f0c1_d448);

        // Compounded row-cancellation cases on Row 4, Row 1, and a bounded LEO
        // periodic orbit (vy0 = -2 n x0) must also match exact 120-digit bits.
        let prop_row4_6p95 = cw_propagate(
            &CartesianState::new(
                0.0,
                [0.0; 3],
                [1.0, f64::from_bits(0x4029_8763_7a09_ddc0), 0.0],
            ),
            0.7,
            f64::from_bits(0x4023_e075_0e16_1d77),
        )
        .unwrap();
        assert_eq!(
            prop_row4_6p95.velocity_km_s.y.to_bits(),
            0x3fd7_287f_cd38_c7f9
        );

        let prop_row4_9p99e7 = cw_propagate(
            &CartesianState::new(
                0.0,
                [0.0; 3],
                [1.0, f64::from_bits(0x4027_2b61_4a3c_9faf), 0.0],
            ),
            0.7,
            f64::from_bits(0x41a1_0368_e66f_ecb7),
        )
        .unwrap();
        assert_eq!(
            prop_row4_9p99e7.velocity_km_s.y.to_bits(),
            0x3fd7_049c_d963_d72d
        );

        let prop_row4_exact = cw_propagate(
            &CartesianState::new(
                0.0,
                [0.0; 3],
                [1.0, f64::from_bits(0x4028_cbb4_56c2_ba48), 0.0],
            ),
            1.0,
            f64::from_bits(0x401b_d267_16de_b1c5),
        )
        .unwrap();
        assert_eq!(
            prop_row4_exact.velocity_km_s.y.to_bits(),
            0x3fd7_1e11_750e_97ff
        );

        let prop_row1_1528 = cw_propagate(
            &CartesianState::new(
                0.0,
                [1.0, 0.0, 0.0],
                [0.0, f64::from_bits(0xc01b_dd72_044e_1196), 0.0],
            ),
            1.0,
            f64::from_bits(0x3ff8_72b0_20c4_9ba6),
        )
        .unwrap();
        assert_eq!(
            prop_row1_1528.position_km.y.to_bits(),
            0x3fed_7334_a275_cf83
        );

        let prop_row4_lt1 = cw_propagate(
            &CartesianState::new(
                0.0,
                [0.0; 3],
                [1.0, f64::from_bits(0x4028_4bb6_c7cc_8d40), 0.0],
            ),
            1.0,
            f64::from_bits(0x3fe5_7b24_1cba_0682),
        )
        .unwrap();
        assert_eq!(
            prop_row4_lt1.velocity_km_s.y.to_bits(),
            0x3fd7_1699_598a_e603
        );

        let n_leo = f64::from_bits(0x3f52_8957_c8e8_dcfd);
        let prop_leo_periodic = cw_propagate(
            &CartesianState::new(
                0.0,
                [1.5, 0.0, 0.4],
                [0.0, f64::from_bits(0xbf6b_ce03_ad5d_4b7c), 0.0001],
            ),
            n_leo,
            f64::from_bits(0x409b_9f06_0ec2_90a3),
        )
        .unwrap();
        assert_eq!(
            prop_leo_periodic.position_km.y.to_bits(),
            0xc005_d2b9_301d_4734
        );

        // Severe cancellation (< CW_CANCEL_RATIO) must route to exact recovery.
        assert_eq!(
            combine_row_terms([(Dd::ONE, true, 1.0), (Dd::ONE, true, -(1.0 - 1.0e-7))]),
            None
        );
    }

    // Exact recovery locks for extreme-scale components. M is f64::MAX and
    // U = 2^971 is the spacing at M.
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
    fn rational_to_f64_handles_halfway_ties_and_boundaries() {
        let two = BigInt::from(2);
        // Exact halfway between 0 and smallest subnormal (2^-1075) ties to even (0.0).
        let half_sub = BigRational::new(BigInt::from(1), two.pow(1075));
        assert_eq!(rational_to_f64(&half_sub).to_bits(), 0);
        // Slightly above halfway (2^-1075 + 2^-1200) moves up to 1 * 2^-1074.
        let above_half_sub = &half_sub + BigRational::new(BigInt::from(1), two.pow(1200));
        assert_eq!(rational_to_f64(&above_half_sub).to_bits(), 1);
        // Exact halfway between 1*2^-1074 and 2*2^-1074 ties to even (2*2^-1074).
        let three_halves_sub = BigRational::new(BigInt::from(3), two.pow(1075));
        assert_eq!(rational_to_f64(&three_halves_sub).to_bits(), 2);
        // Exact overflow threshold 2^1024 - 2^970 ties to even (+inf); 1 less is f64::MAX.
        let threshold = BigRational::from_integer(two.pow(1024) - two.pow(970));
        assert_eq!(rational_to_f64(&threshold), f64::INFINITY);
        assert_eq!(rational_to_f64(&(-&threshold)), f64::NEG_INFINITY);
        let below_threshold = &threshold - BigRational::from_integer(BigInt::from(1));
        assert_eq!(
            rational_to_f64(&below_threshold).to_bits(),
            f64::MAX.to_bits()
        );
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
