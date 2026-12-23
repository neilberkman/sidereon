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
//! motion `n` and elapsed time `dt`, and return the binary64 values nearest to
//! its exact values. The solution is evaluated in double-double arithmetic with
//! a proven error bound, and again with more bits where that bound does not
//! decide the rounding, as after severe cancellation or near the subnormal and
//! overflow boundaries. An output outside the finite binary64 range returns
//! [`RtnFrameError::InvalidInput`].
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
use crate::astro::math::dyadic::{binary64_integer, round_binary64, BINARY64_SHIFT};
use crate::astro::math::exact::{Quick, QuickTrig};
use crate::astro::math::fma_exact;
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
/// Each entry is the binary64 value nearest to the exact one.
pub fn cw_stm(n: f64, dt: f64) -> Result<Mat6, RtnFrameError> {
    validate_cw_parameters(n, dt)?;
    if dt == 0.0 {
        return Ok(identity_mat6());
    }
    // From 2^1022 on, the entry 6 (sin(n dt) - n dt) is beyond the range.
    if (n * dt).abs() >= f64::MAX / 4.0 {
        return Err(invalid_input("cw_stm", "matrix entries must be finite"));
    }

    let entries = nearest_values!(|one| Ok(cw_entries(one, n, dt)), ()).unwrap_or([f64::NAN; 11]);
    if entries.iter().any(|value| !value.is_finite()) {
        return Err(invalid_input("cw_stm", "matrix entries must be finite"));
    }
    Ok(assemble_cw_stm(entries))
}

/// Propagate a relative state with the Clohessy-Wiltshire equations.
///
/// The input and output states are relative states carried in [`CartesianState`]
/// as documented at module level. The output epoch is
/// `rel.epoch_tdb_seconds + dt`.
///
/// Evaluates `X(dt) = Phi(n, dt) X(0)` for the closed-form Clohessy-Wiltshire
/// state-transition matrix [`cw_stm`] (Hill 1878; Clohessy & Wiltshire 1960;
/// Curtis 2020; Schaub & Junkins 2018). Each output component is the binary64
/// value nearest to the exact one.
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
    let out = nearest_cw_rows(&state, n, dt);
    let out_pos = [out[0], out[1], out[2]];
    let out_vel = [out[3], out[4], out[5]];
    validate_vec3("relative.position", out_pos)?;
    validate_vec3("relative.velocity", out_vel)?;

    Ok(CartesianState::new(epoch, out_pos, out_vel))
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

/// The entries of `Phi(n, dt)` that are not constant, with `s`, `c` the sine
/// and cosine of `n dt` and `h = 1 - c`:
/// `[4 - 3c, s/n, 2h/n, 6(s - n dt), 4s/n - 3dt, c, 3ns, 2s, -6nh, 4c - 3, -ns]`.
#[inline(always)]
fn cw_entries<T: Enclosed>(one: &T, n: f64, dt: f64) -> [T; 11] {
    let (n, dt) = (one.of(n), one.of(dt));
    let Trig {
        sin: s,
        cos: c,
        one_minus_cos: h,
        sin_minus_x: lag,
    } = n.mul(&dt).trig();
    let (s_n, ns) = (s.div(&n), s.mul(&n));
    [
        one.add(&h.times(3.0)),
        s_n,
        h.div(&n).times(2.0),
        lag.times(6.0),
        dt.add(&lag.div(&n).times(4.0)),
        c,
        ns.times(3.0),
        s.times(2.0),
        h.mul(&n).times(-6.0),
        one.sub(&h.times(4.0)),
        ns.times(-1.0),
    ]
}

fn assemble_cw_stm(entries: [f64; 11]) -> Mat6 {
    let [e00, e03, e04, e10, e14, e22, e30, e34, e40, e44, e52] = entries;
    [
        [e00, 0.0, 0.0, e03, e04, 0.0],
        [e10, 1.0, 0.0, -e04, e14, 0.0],
        [0.0, 0.0, e22, 0.0, 0.0, e03],
        [e30, 0.0, 0.0, e22, e34, 0.0],
        [e40, 0.0, 0.0, -e34, e44, 0.0],
        [0.0, 0.0, e52, 0.0, 0.0, e22],
    ]
}

/// The rows of `Phi(n, dt) X`, with `s`, `c`, `h` as in [`cw_entries`] and
/// `g = 3 n x + 2 y'`:
/// - `x + (h g + s x') / n`,
/// - `y + dt y' + 2 ((s - n dt) g - h x') / n`,
/// - `c z + s z' / n`,
/// - `s g + c x'`,
/// - `y' - 2 (h g + s x')`,
/// - `c z' - n s z`.
#[inline(always)]
fn cw_rows<T: Enclosed>(one: &T, state: &[f64; 6], n: f64, dt: f64) -> [T; 6] {
    let [x, y, z, vx, vy, vz] = state.map(|v| one.of(v));
    let (n, dt) = (one.of(n), one.of(dt));
    let Trig {
        sin: s,
        cos: c,
        one_minus_cos: h,
        sin_minus_x: lag,
    } = n.mul(&dt).trig();
    let g = x.mul(&n).times(3.0).add(&vy.times(2.0));
    let radial = h.mul(&g).add(&s.mul(&vx));
    let along = lag.mul(&g).sub(&h.mul(&vx)).times(2.0);
    [
        x.add(&radial.div(&n)),
        y.add(&dt.mul(&vy)).add(&along.div(&n)),
        c.mul(&z).add(&s.mul(&vz).div(&n)),
        s.mul(&g).add(&c.mul(&vx)),
        vy.sub(&radial.times(2.0)),
        c.mul(&vz).sub(&s.mul(&n).mul(&z)),
    ]
}

fn nearest_cw_rows(state: &[f64; 6], n: f64, dt: f64) -> [f64; 6] {
    nearest_values!(|one| Ok(cw_rows(one, state, n, dt)), ()).unwrap_or([f64::NAN; 6])
}

/// A real number known to lie within a proven distance of a computed value.
///
/// The closed forms of this module and of [`crate::astro::iod`] are written once
/// over this trait. [`Quick`] evaluates them with one error bound for the whole
/// form, and [`Dd`] in about as many bits with a bound for every operation. Where
/// neither bound decides the nearest binary64 value, [`Ball`] evaluates them again
/// with more bits. See [`nearest_values!`] and [`nearest`].
pub(crate) trait Enclosed: Clone {
    /// The binary64 number `x`, exactly, in the precision of `self`.
    fn of(&self, x: f64) -> Self;
    fn add(&self, b: &Self) -> Self;
    fn sub(&self, b: &Self) -> Self;
    /// `a - b` for binary64 numbers.
    #[inline(always)]
    fn difference(&self, a: f64, b: f64) -> Self {
        self.of(a).sub(&self.of(b))
    }
    fn mul(&self, b: &Self) -> Self;
    /// `a b` for binary64 numbers that are zero or at least `2^-300`.
    #[inline(always)]
    fn product(&self, a: f64, b: f64) -> Self {
        self.of(a).mul(&self.of(b))
    }
    fn div(&self, b: &Self) -> Self;
    fn sqrt(&self) -> Self;
    /// The value times the binary64 number `k`.
    #[inline(always)]
    fn times(&self, k: f64) -> Self {
        self.mul(&self.of(k))
    }
    fn trig(&self) -> Trig<Self>;
    fn pi(&self) -> Self;
    /// Angle of the point `(x, self)` in `(-pi, pi]`.
    fn atan2(&self, x: &Self) -> Self;
    /// The computed value without its error bound.
    fn center(&self) -> Self;
    /// The same value with its error bound enlarged by `|by|`.
    fn widen(&self, by: &Self) -> Self;
    /// The computed value in binary64.
    fn hi(&self) -> f64;
    /// A binary64 number that the magnitude of the exact value does not exceed.
    fn bound(&self) -> f64;
    /// Sign of the exact value, if the error bound decides it.
    fn sign(&self) -> Option<Ordering>;
    /// The binary64 value nearest to the exact value, if the error bound
    /// decides it.
    fn round(&self) -> Option<f64>;
    /// Significant bits of the arithmetic.
    fn bits(&self) -> i64;
    /// Whether the computed value is below `2^-bits` in magnitude.
    fn below(&self, bits: i64) -> bool;
    /// The same number. The least arithmetic gives up here if its exponent is far
    /// from zero. See [`Quick::guarded`].
    #[inline(always)]
    fn guarded(&self) -> Self {
        self.clone()
    }
    /// Whether quotients by this value may keep enough digits for a result. Only the
    /// least arithmetic says no, to end an evaluation that would decide nothing.
    #[inline(always)]
    fn is_promising(&self) -> bool {
        true
    }
    /// Whether this result is known to be open. Only the least arithmetic says so,
    /// for the same purpose.
    #[inline(always)]
    fn is_open(&self) -> bool {
        false
    }
    /// `a · (b × c)` for components that are zero or at least `2^-300`.
    #[inline(always)]
    fn triple(&self, a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> Self {
        dot(&a.map(|x| self.of(x)), &cross_of(self, b, c))
    }
}

/// Sine and cosine of `x` with the two differences that cancel at small `x`.
pub(crate) struct Trig<T> {
    pub(crate) sin: T,
    pub(crate) cos: T,
    /// `1 - cos(x)`
    one_minus_cos: T,
    /// `sin(x) - x`
    sin_minus_x: T,
}

/// Why an evaluation ended without a result.
#[derive(Debug)]
pub(crate) enum Stop<E> {
    /// The error bound leaves a sign or a root open: more bits are needed.
    Undecided,
    Error(E),
}

/// [`nearest`] for a form written once, as `|one| form` over [`Enclosed`], with
/// a first evaluation in [`Quick`]. That alone decides ordinary inputs.
macro_rules! nearest_values {
    (|$one:ident| $form:expr, $open:expr) => {
        $crate::astro::relative::quick_or(
            |$one| $form,
            || $crate::astro::relative::nearest(|$one| $form, |$one| $form, $open),
        )
    };
}
pub(crate) use nearest_values;

/// The values of `quick`, if its bound decides all of them, or its error, and
/// otherwise those of `careful`.
#[inline(always)]
pub(crate) fn quick_or<const N: usize, E>(
    quick: impl FnOnce(&Quick) -> Result<[Quick; N], Stop<E>>,
    careful: impl FnOnce() -> Result<[f64; N], E>,
) -> Result<[f64; N], E> {
    #[cold]
    #[inline(never)]
    fn cold<T>(careful: impl FnOnce() -> T) -> T {
        careful()
    }
    match quick(&Quick::from_f64(1.0)) {
        Ok(values) => {
            let mut out = [0.0; N];
            let mut is_decided = true;
            for (out, value) in out.iter_mut().zip(&values) {
                let double = value.round();
                is_decided &= double.is_some();
                *out = double.unwrap_or(f64::NAN);
            }
            if is_decided {
                return Ok(out);
            }
        }
        Err(Stop::Undecided) => {}
        Err(Stop::Error(error)) => return Err(error),
    }
    cold(careful)
}

/// The binary64 values nearest to the exact values of a closed form.
///
/// `dd` and `ball` evaluate the same form from a unit of either arithmetic. The
/// values whose nearest binary64 value the double-double error bound does not
/// decide are evaluated with 256 bits, and those still open with 2,304. Exact
/// operations add nothing to a bound, so values that they reach are decided as
/// they are. A value that the last bound does not tell from the midpoint of two
/// binary64 values is taken for it and goes to the even one. `open` is the
/// error of a form that has no result there.
pub(crate) fn nearest<const N: usize, E>(
    dd: impl FnOnce(&Dd) -> Result<[Dd; N], Stop<E>>,
    ball: impl Fn(&Ball) -> Result<[Ball; N], Stop<E>>,
    open: E,
) -> Result<[f64; N], E> {
    let mut out = match dd(&Dd::exact(1.0)) {
        Ok(values) => values.map(|v| v.round()),
        Err(Stop::Undecided) => [None; N],
        Err(Stop::Error(error)) => return Err(error),
    };
    for bits in Ball::BITS {
        if !out.contains(&None) {
            break;
        }
        match ball(&Ball::unit(bits)) {
            Ok(values) => {
                for (out, value) in out.iter_mut().zip(&values) {
                    *out = out.or_else(|| value.round());
                }
            }
            Err(Stop::Undecided) => {}
            Err(Stop::Error(error)) => return Err(error),
        }
    }
    if out.contains(&None) {
        return Err(open);
    }
    Ok(out.map(|v| v.expect("every value is decided")))
}

/// Dot product in the arithmetic of `T`; `vec3` has only the binary64 forms.
#[inline(always)]
pub(crate) fn dot<T: Enclosed>(a: &[T; 3], b: &[T; 3]) -> T {
    a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
}

/// Cross product in the arithmetic of `T`; `vec3` has only the binary64 forms.
#[inline(always)]
pub(crate) fn cross<T: Enclosed>(a: &[T; 3], b: &[T; 3]) -> [T; 3] {
    let minor = |i: usize, j: usize| a[i].mul(&b[j]).sub(&a[j].mul(&b[i]));
    [minor(1, 2), minor(2, 0), minor(0, 1)]
}

/// [`dot`] of binary64 vectors in the arithmetic of `one`.
#[inline(always)]
pub(crate) fn dot_of<T: Enclosed>(one: &T, a: &[f64; 3], b: &[f64; 3]) -> T {
    one.product(a[0], b[0])
        .add(&one.product(a[1], b[1]))
        .add(&one.product(a[2], b[2]))
}

/// [`cross`] of binary64 vectors in the arithmetic of `one`.
#[inline(always)]
pub(crate) fn cross_of<T: Enclosed>(one: &T, a: &[f64; 3], b: &[f64; 3]) -> [T; 3] {
    let minor = |i: usize, j: usize| one.product(a[i], b[j]).sub(&one.product(a[j], b[i]));
    [minor(1, 2), minor(2, 0), minor(0, 1)]
}

impl Enclosed for Quick {
    #[inline(always)]
    fn of(&self, x: f64) -> Self {
        Self::from_f64(x)
    }
    #[inline(always)]
    fn add(&self, b: &Self) -> Self {
        self.plus(*b)
    }
    #[inline(always)]
    fn sub(&self, b: &Self) -> Self {
        self.minus(*b)
    }
    #[inline(always)]
    fn difference(&self, a: f64, b: f64) -> Self {
        Self::difference(a, b)
    }
    #[inline(always)]
    fn mul(&self, b: &Self) -> Self {
        Self::times(*self, *b)
    }
    #[inline(always)]
    fn product(&self, a: f64, b: f64) -> Self {
        Self::product(a, b)
    }
    #[inline(always)]
    fn times(&self, k: f64) -> Self {
        self.times_f64(k)
    }
    #[inline(always)]
    fn div(&self, b: &Self) -> Self {
        self.over(*b)
    }
    #[inline(always)]
    fn sqrt(&self) -> Self {
        self.root()
    }
    #[inline(always)]
    fn trig(&self) -> Trig<Self> {
        let QuickTrig {
            sin,
            cos,
            one_minus_cos,
            sin_minus_x,
        } = Self::trig(*self);
        Trig {
            sin,
            cos,
            one_minus_cos,
            sin_minus_x,
        }
    }
    #[inline(always)]
    fn pi(&self) -> Self {
        Self::pi()
    }
    #[inline(always)]
    fn atan2(&self, x: &Self) -> Self {
        self.angle(*x)
    }
    #[inline(always)]
    fn center(&self) -> Self {
        Self::center(*self)
    }
    #[inline(always)]
    fn widen(&self, by: &Self) -> Self {
        Self::widen(*self, *by)
    }
    #[inline(always)]
    fn hi(&self) -> f64 {
        Self::hi(*self)
    }
    #[inline(always)]
    fn bound(&self) -> f64 {
        Self::bound(*self)
    }
    #[inline(always)]
    fn sign(&self) -> Option<Ordering> {
        Self::sign(*self)
    }
    #[inline(always)]
    fn round(&self) -> Option<f64> {
        Self::round(*self)
    }
    #[inline(always)]
    fn bits(&self) -> i64 {
        Self::BITS
    }
    #[inline(always)]
    fn below(&self, bits: i64) -> bool {
        Self::hi(*self).abs() < libm::ldexp(1.0, -bits as i32)
    }
    #[inline(always)]
    fn guarded(&self) -> Self {
        Self::guarded(*self)
    }
    #[inline(always)]
    fn is_promising(&self) -> bool {
        Self::is_promising(*self)
    }
    #[inline(always)]
    fn is_open(&self) -> bool {
        Self::round(*self).is_none()
    }
    #[inline(always)]
    fn triple(&self, a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> Self {
        Self::triple(a, b, c)
    }
}

/// Error-free sum `a + b = s + e`.
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// [`two_sum`] for `|a| >= |b|` or `a == 0`.
#[inline]
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// Error-free product `a * b = p + e` for `|a * b| >= 2^-960` or `a * b == 0`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, fma_exact(a, b, -p))
}

/// Double-double number: the exact value is within `err` of `hi + lo`, where
/// `hi` is the binary64 value nearest to `hi + lo`.
///
/// With `u = 2^-53`, a sum has two roundings, each within `u` of the low part
/// it leaves. The roundings and the neglected terms of a product, a quotient,
/// and a root add up to less than `12 u^2` of the result, so [`Dd::UNIT`] of it
/// bounds them. A sum without low parts, a product of two binary64 numbers, and
/// a quotient or a root of them without a remainder are exact. The bounds of
/// the operands are carried by the triangle inequality. The bounds themselves
/// are sums of positive terms rounded to nearest, which [`Dd::SLACK`] covers.
/// Products below [`Dd::TINY`], whose low parts can underflow, and divisors or
/// radicands not separated from zero get an infinite bound.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dd {
    hi: f64,
    lo: f64,
    err: f64,
}

impl Dd {
    const UNIT: f64 = f64::from_bits(0x39a0_0000_0000_0000); // 2^-101
    const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000); // 2^-900
    /// Covers the binary64 roundings of a bound in up to `2^30` operations.
    const SLACK: f64 = 1.0 + 1.0e-6;

    #[inline]
    pub(crate) const fn exact(x: f64) -> Self {
        Self::new(x, 0.0, 0.0)
    }

    /// A constant of magnitude below 1, known to `hi + lo` within one operation.
    const fn constant(hi: f64, lo: f64) -> Self {
        Self::new(hi, lo, Self::UNIT)
    }

    #[inline]
    const fn new(hi: f64, lo: f64, err: f64) -> Self {
        Self { hi, lo, err }
    }

    /// `hi + lo` renormalized, for `|hi| >= |lo|`, with the bound `err` of the
    /// operands and the bound of one operation, unless that was `exact`.
    #[inline]
    fn result(hi: f64, lo: f64, err: f64, exact: bool) -> Self {
        let (hi, lo) = quick_two_sum(hi, lo);
        let own = if exact { 0.0 } else { Self::UNIT * hi.abs() };
        Self::new(hi, lo, err + own)
    }

    #[inline]
    fn neg(&self) -> Self {
        Self::new(-self.hi, -self.lo, self.err)
    }
}

impl Enclosed for Dd {
    #[inline]
    fn of(&self, x: f64) -> Self {
        Self::exact(x)
    }

    #[inline]
    fn add(&self, b: &Self) -> Self {
        let (s, e) = two_sum(self.hi, b.hi);
        let low = self.lo + b.lo;
        let e = e + low;
        let (hi, lo) = two_sum(s, e);
        let rounding = if low == 0.0 {
            0.0
        } else {
            (low.abs() + e.abs()) * f64::EPSILON
        };
        Self::new(hi, lo, self.err + b.err + rounding)
    }

    #[inline]
    fn sub(&self, b: &Self) -> Self {
        self.add(&b.neg())
    }

    #[inline]
    fn mul(&self, b: &Self) -> Self {
        let (p, e) = two_prod(self.hi, b.hi);
        let mut err = self.hi.abs() * b.err + self.err * (b.hi.abs() + b.err);
        if p.abs() < Self::TINY && self.hi != 0.0 && b.hi != 0.0 {
            err = f64::INFINITY;
        }
        let low = e + fma_exact(self.hi, b.lo, self.lo * b.hi);
        Self::result(p, low, err, self.lo == 0.0 && b.lo == 0.0)
    }

    #[inline]
    fn times(&self, k: f64) -> Self {
        let (p, e) = two_prod(self.hi, k);
        let mut err = self.err * k.abs();
        if p.abs() < Self::TINY && self.hi != 0.0 {
            err = f64::INFINITY;
        }
        Self::result(p, fma_exact(self.lo, k, e), err, self.lo == 0.0)
    }

    #[inline]
    fn div(&self, b: &Self) -> Self {
        let q = self.hi / b.hi;
        let (p, e) = two_prod(q, b.hi);
        let r = (self.hi - p) - e + fma_exact(-q, b.lo, self.lo);
        let mut err = 1.01 * (self.err + q.abs() * b.err) / (b.hi.abs() - b.err);
        if b.hi.abs() <= 2.0 * b.err
            || (self.hi != 0.0 && (self.hi.abs() < Self::TINY || q.abs() < Self::TINY))
        {
            err = f64::INFINITY;
        }
        let exact = r == 0.0 && self.lo == 0.0 && b.lo == 0.0;
        Self::result(q, r / b.hi, err, exact)
    }

    #[inline]
    fn sqrt(&self) -> Self {
        if self.hi == 0.0 && self.err == 0.0 {
            return *self;
        }
        let x = self.hi.sqrt();
        let (p, e) = two_prod(x, x);
        let mut err = 1.01 * self.err / x;
        if !(self.hi > Self::TINY && self.hi > 2.0 * self.err) {
            err = f64::INFINITY;
        }
        let r = ((self.hi - p) - e) + self.lo;
        Self::result(x, r / (2.0 * x), err, r == 0.0 && self.lo == 0.0)
    }

    /// Reduces the argument to `|r| <= pi / 256` around the multiple `k` of
    /// `pi / 128`, sums the Maclaurin series of `sin(r)` and `cos(r)`, and turns
    /// by the tabulated angle.
    #[inline]
    fn trig(&self) -> Trig<Self> {
        let one = Self::exact(1.0);
        let k = (self.hi * INV_PI128).round_ties_even();
        let mut r = *self;
        if k != 0.0 {
            for part in &PI128[..2] {
                let (p, e) = two_prod(k, *part);
                r = r.sub(&Self::new(p, e, 0.0));
            }
            r = r.sub(&Self::new(k * PI128[2], 0.0, k.abs() * PI128_ERR));
            if k.abs() >= 1.0e12 {
                r.err = f64::INFINITY;
            }
        }
        let r2 = r.mul(&r);
        let excess = r.mul(&r2).mul(&series(&r2, &SIN, &SIN_TAIL));
        let versine = r2.mul(&series(&r2, &COS, &COS_TAIL));
        let sin_r = r.add(&excess);
        let k = k as i64;
        let (sin_k, cos_k) = turn(k);
        let sin = sin_k.add(&sin_r.mul(&cos_k).sub(&versine.mul(&sin_k)));
        let cos = cos_k.sub(&sin_r.mul(&sin_k).add(&versine.mul(&cos_k)));
        Trig {
            sin,
            cos,
            one_minus_cos: if k & 255 == 0 { versine } else { one.sub(&cos) },
            sin_minus_x: if k == 0 { excess } else { sin.sub(self) },
        }
    }

    #[inline]
    fn pi(&self) -> Self {
        Self::constant(PI128[0], PI128[1]).times(128.0)
    }

    /// Turns the point back by the nearest multiple of `pi / 128` and sums the
    /// Maclaurin series of `atan(d)` for the remaining `|d| <= tan(pi / 256)`.
    #[inline]
    fn atan2(&self, x: &Self) -> Self {
        let k = (libm::atan2(self.hi, x.hi) * INV_PI128).round_ties_even();
        let (sin, cos) = turn(k as i64);
        let d = self
            .mul(&cos)
            .sub(&x.mul(&sin))
            .div(&x.mul(&cos).add(&self.mul(&sin)));
        let d2 = d.mul(&d);
        let rest = d.add(&d.mul(&d2).mul(&series(&d2, &ATAN, &ATAN_TAIL)));
        let (p, e) = two_prod(k, PI128[0]);
        Self::new(p, e, 0.0)
            .add(&Self::new(k * PI128[1], 0.0, k.abs() * PI128_1_ERR))
            .add(&rest)
    }

    #[inline]
    fn center(&self) -> Self {
        Self { err: 0.0, ..*self }
    }

    #[inline]
    fn widen(&self, by: &Self) -> Self {
        Self {
            err: self.err + (by.hi.abs() + by.err) * Self::SLACK,
            ..*self
        }
    }

    #[inline]
    fn hi(&self) -> f64 {
        self.hi
    }

    #[inline]
    fn bound(&self) -> f64 {
        (self.hi.abs() + self.err) * Self::SLACK
    }

    #[inline]
    fn sign(&self) -> Option<Ordering> {
        let bound = self.err * Self::SLACK;
        if self.hi.abs() > bound || (self.hi == 0.0 && self.err == 0.0) {
            self.hi.partial_cmp(&0.0)
        } else {
            None
        }
    }

    /// Both ends of the enclosing interval round to the same value. The last
    /// term of the bound covers the roundings of `lo - bound` and `lo + bound`.
    #[inline]
    fn round(&self) -> Option<f64> {
        if self.err == 0.0 {
            return Some(self.hi + 0.0);
        }
        let bound = self.err * Self::SLACK + self.hi.abs() * (0.125 * Self::UNIT);
        let (low, high) = (self.hi + (self.lo - bound), self.hi + (self.lo + bound));
        (low == high).then_some(low)
    }

    #[inline]
    fn bits(&self) -> i64 {
        100
    }

    #[inline]
    fn below(&self, bits: i64) -> bool {
        self.hi.abs() < libm::ldexp(1.0, -bits as i32)
    }

    /// Expands the six products without error and adds the parts by magnitude:
    /// the first two levels without error, the last one in binary64. This keeps
    /// the full precision of the result down to `2^-100` of the products, where
    /// three nearly coplanar positions rounded to binary64 leave it.
    fn triple(&self, a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> Self {
        let mut sum = [0.0; 3];
        let mut last_abs = 0.0;
        for (i, j, k, sign) in [
            (0, 1, 2, 1.0),
            (1, 2, 0, 1.0),
            (2, 0, 1, 1.0),
            (0, 2, 1, -1.0),
            (1, 0, 2, -1.0),
            (2, 1, 0, -1.0),
        ] {
            let (p, e) = two_prod(sign * a[i], b[j]);
            let (p, q) = two_prod(p, c[k]);
            let (e, f) = two_prod(e, c[k]);
            if p.abs() < Self::TINY && a[i] != 0.0 && b[j] != 0.0 && c[k] != 0.0 {
                last_abs = f64::INFINITY;
            }
            let (s, s_err) = two_sum(sum[0], p);
            sum[0] = s;
            for part in [s_err, q, e] {
                let (s, s_err) = two_sum(sum[1], part);
                sum[1] = s;
                sum[2] += s_err;
                last_abs += s_err.abs();
            }
            sum[2] += f;
            last_abs += f.abs();
        }
        let (s, e) = two_sum(sum[0], sum[1]);
        let (s, e2) = two_sum(s, sum[2]);
        // 24 additions of the last level, each within 2^-53 of a partial sum.
        let err = last_abs * (32.0 * f64::EPSILON);
        let (e, e3) = two_sum(e, e2);
        let (s, e) = two_sum(s, e);
        Self::new(s, e + e3, err + (e.abs() + e3.abs()) * f64::EPSILON)
    }
}

/// `(sin(k pi / 128), cos(k pi / 128))`
#[inline]
fn turn(k: i64) -> (Dd, Dd) {
    let i = (k & 63) as usize;
    let (sin, cos) = (SIN_PI128[i], SIN_PI128[64 - i]);
    match (k >> 6) & 3 {
        0 => (sin, cos),
        1 => (cos, sin.neg()),
        2 => (sin.neg(), cos.neg()),
        _ => (cos.neg(), sin),
    }
}

/// `head[0] + head[1] x + tail[0] x^2 + ...` for `0 <= x < 1.6e-4`. The powers
/// from the second on are summed in binary64: the roundings and the omitted
/// terms are below `2^-50` of their sum.
#[inline]
fn series(x: &Dd, head: &[Dd; 2], tail: &[f64]) -> Dd {
    let sum = tail.iter().rev().fold(0.0, |s, c| fma_exact(x.hi, s, *c)) * x.hi;
    let tail = Dd::new(sum, 0.0, sum.abs() * (4.0 * f64::EPSILON));
    head[0].add(&x.mul(&head[1].add(&tail)))
}

// 128 / pi, and pi / 128 in three parts. For an integer k the third part times
// k, rounded, and the bits of pi / 128 beyond it are within 2^-167 k.
const INV_PI128: f64 = f64::from_bits(0x4044_5f30_6dc9_c883);
const PI128: [f64; 3] = [
    f64::from_bits(0x3f99_21fb_5444_2d18),
    f64::from_bits(0x3c31_a626_3314_5c07),
    f64::from_bits(0xb8bf_1976_b7ed_8fbc),
];
const PI128_ERR: f64 = f64::from_bits(0x3580_0000_0000_0000); // 2^-167
                                                              // The same for the second part times k, rounded, and the bits beyond it.
const PI128_1_ERR: f64 = f64::from_bits(0x38f0_0000_0000_0000); // 2^-112

// Maclaurin coefficients of (sin(x) - x) / x^3, (1 - cos(x)) / x^2, and
// (atan(x) - x) / x^3 in powers of x^2.
const SIN: [Dd; 2] = [
    Dd::constant(
        f64::from_bits(0xbfc5_5555_5555_5555),
        f64::from_bits(0xbc65_5555_5555_5555),
    ),
    Dd::constant(
        f64::from_bits(0x3f81_1111_1111_1111),
        f64::from_bits(0x3c01_1111_1111_1111),
    ),
];
const SIN_TAIL: [f64; 3] = [
    f64::from_bits(0xbf2a_01a0_1a01_a01a),
    f64::from_bits(0x3ec7_1de3_a556_c734),
    f64::from_bits(0xbe5a_e645_67f5_44e4),
];
const COS: [Dd; 2] = [
    Dd::exact(0.5),
    Dd::constant(
        f64::from_bits(0xbfa5_5555_5555_5555),
        f64::from_bits(0xbc45_5555_5555_5555),
    ),
];
const COS_TAIL: [f64; 3] = [
    f64::from_bits(0x3f56_c16c_16c1_6c17),
    f64::from_bits(0xbefa_01a0_1a01_a01a),
    f64::from_bits(0x3e92_7e4f_b778_9f5c),
];
const ATAN: [Dd; 2] = [
    Dd::constant(
        f64::from_bits(0xbfd5_5555_5555_5555),
        f64::from_bits(0xbc75_5555_5555_5555),
    ),
    Dd::constant(
        f64::from_bits(0x3fc9_9999_9999_999a),
        f64::from_bits(0xbc69_9999_9999_999a),
    ),
];
const ATAN_TAIL: [f64; 5] = [-1.0 / 7.0, 1.0 / 9.0, -1.0 / 11.0, 1.0 / 13.0, -1.0 / 15.0];

// sin(i pi / 128) for i = 0..=64.
#[rustfmt::skip]
const SIN_PI128: [Dd; 65] = [
    Dd::exact(0.0),
    Dd::constant(f64::from_bits(0x3f99_2155_f7a3_667e), f64::from_bits(0xbbfb_1d63_091a_0130)),
    Dd::constant(f64::from_bits(0x3fa9_1f65_f10d_d814), f64::from_bits(0xbc29_12bd_0d56_9a90)),
    Dd::constant(f64::from_bits(0x3fb2_d520_92ce_19f6), f64::from_bits(0xbc49_a088_a8bf_6b2c)),
    Dd::constant(f64::from_bits(0x3fb9_17a6_bc29_b42c), f64::from_bits(0xbc3e_2718_d26e_d688)),
    Dd::constant(f64::from_bits(0x3fbf_564e_56a9_730e), f64::from_bits(0x3c4a_2704_729a_e56d)),
    Dd::constant(f64::from_bits(0x3fc2_c810_6e8e_613a), f64::from_bits(0x3c51_3000_a89a_11e0)),
    Dd::constant(f64::from_bits(0x3fc5_e214_448b_3fc6), f64::from_bits(0x3c65_31ff_779d_dac6)),
    Dd::constant(f64::from_bits(0x3fc8_f8b8_3c69_a60b), f64::from_bits(0xbc62_6d19_b9ff_8d82)),
    Dd::constant(f64::from_bits(0x3fcc_0b82_6a7e_4f63), f64::from_bits(0xbc1a_f143_9e52_1935)),
    Dd::constant(f64::from_bits(0x3fcf_19f9_7b21_5f1b), f64::from_bits(0xbc64_2dee_f11d_a2c4)),
    Dd::constant(f64::from_bits(0x3fd1_11d2_62b1_f677), f64::from_bits(0x3c78_24c2_0ab7_aa9a)),
    Dd::constant(f64::from_bits(0x3fd2_9406_2ed5_9f06), f64::from_bits(0xbc75_d28d_a2c4_612d)),
    Dd::constant(f64::from_bits(0x3fd4_135c_9417_6601), f64::from_bits(0x3c70_c97c_4afa_2518)),
    Dd::constant(f64::from_bits(0x3fd5_8f9a_75ab_1fdd), f64::from_bits(0xbc1e_fdc0_d58c_f620)),
    Dd::constant(f64::from_bits(0x3fd7_0885_30fa_459f), f64::from_bits(0xbc74_4b19_e086_4c5d)),
    Dd::constant(f64::from_bits(0x3fd8_7de2_a6ae_a963), f64::from_bits(0xbc67_2ced_d3d5_a610)),
    Dd::constant(f64::from_bits(0x3fd9_ef79_43a8_ed8a), f64::from_bits(0x3c66_da81_290b_dbab)),
    Dd::constant(f64::from_bits(0x3fdb_5d10_09e1_5cc0), f64::from_bits(0x3c65_b362_cb97_4183)),
    Dd::constant(f64::from_bits(0x3fdc_c66e_9931_c45e), f64::from_bits(0x3c56_850e_59c3_7f8f)),
    Dd::constant(f64::from_bits(0x3fde_2b5d_3806_f63b), f64::from_bits(0x3c5e_0d89_1d3c_6841)),
    Dd::constant(f64::from_bits(0x3fdf_8ba4_dbf8_9aba), f64::from_bits(0xbc32_ec1f_c1b7_76b8)),
    Dd::constant(f64::from_bits(0x3fe0_7387_9922_ffee), f64::from_bits(0xbc8a_5a01_4347_406c)),
    Dd::constant(f64::from_bits(0x3fe1_1eb3_541b_4b23), f64::from_bits(0xbc8e_f23b_69ab_e4f1)),
    Dd::constant(f64::from_bits(0x3fe1_c73b_39ae_68c8), f64::from_bits(0x3c8b_25dd_267f_6600)),
    Dd::constant(f64::from_bits(0x3fe2_6d05_4cdd_12df), f64::from_bits(0xbc85_da74_3ef3_770c)),
    Dd::constant(f64::from_bits(0x3fe3_0ff7_fce1_7035), f64::from_bits(0xbc6e_fcc6_26f7_4a6f)),
    Dd::constant(f64::from_bits(0x3fe3_affa_2920_50b9), f64::from_bits(0x3c7e_3e25_e395_4964)),
    Dd::constant(f64::from_bits(0x3fe4_4cf3_2509_1dd6), f64::from_bits(0x3c68_076a_2cfd_c6b3)),
    Dd::constant(f64::from_bits(0x3fe4_e6ca_bbe3_e5e9), f64::from_bits(0x3c63_c293_edce_b327)),
    Dd::constant(f64::from_bits(0x3fe5_7d69_348c_eca0), f64::from_bits(0xbc87_5720_992b_fbb2)),
    Dd::constant(f64::from_bits(0x3fe6_10b7_551d_2cdf), f64::from_bits(0xbc72_51b3_52ff_2a37)),
    Dd::constant(f64::from_bits(0x3fe6_a09e_667f_3bcd), f64::from_bits(0xbc8b_dd34_13b2_6456)),
    Dd::constant(f64::from_bits(0x3fe7_2d08_37ef_ff96), f64::from_bits(0x3c80_d4ef_0f1d_915c)),
    Dd::constant(f64::from_bits(0x3fe7_b5df_226a_afaf), f64::from_bits(0xbc70_f537_acdf_0ad7)),
    Dd::constant(f64::from_bits(0x3fe8_3b0e_0bff_976e), f64::from_bits(0xbc76_f420_f8ea_3475)),
    Dd::constant(f64::from_bits(0x3fe8_bc80_6b15_1741), f64::from_bits(0xbc82_c5e1_2ed1_336d)),
    Dd::constant(f64::from_bits(0x3fe9_3a22_4992_63fb), f64::from_bits(0x3c83_d419_a920_df0b)),
    Dd::constant(f64::from_bits(0x3fe9_b3e0_47f3_8741), f64::from_bits(0xbc83_0ee2_8671_2474)),
    Dd::constant(f64::from_bits(0x3fea_29a7_a046_2782), f64::from_bits(0xbc71_28bb_015d_f175)),
    Dd::constant(f64::from_bits(0x3fea_9b66_290e_a1a3), f64::from_bits(0x3c39_f630_e8b6_dac8)),
    Dd::constant(f64::from_bits(0x3feb_090a_5815_0200), f64::from_bits(0xbc89_26da_300f_fcce)),
    Dd::constant(f64::from_bits(0x3feb_7283_4519_6e3e), f64::from_bits(0xbc8b_c69f_324e_6d61)),
    Dd::constant(f64::from_bits(0x3feb_d7c0_ac6f_952a), f64::from_bits(0xbc88_25a7_32ac_700a)),
    Dd::constant(f64::from_bits(0x3fec_38b2_f180_bdb1), f64::from_bits(0xbc76_e0b1_757c_8d07)),
    Dd::constant(f64::from_bits(0x3fec_954b_2134_11f5), f64::from_bits(0xbc52_fb76_1e94_6603)),
    Dd::constant(f64::from_bits(0x3fec_ed7a_f43c_c773), f64::from_bits(0xbc5e_7b6b_b5ab_58ae)),
    Dd::constant(f64::from_bits(0x3fed_4134_d14d_c93a), f64::from_bits(0xbc84_ef52_95d2_5af2)),
    Dd::constant(f64::from_bits(0x3fed_906b_cf32_8d46), f64::from_bits(0x3c74_57e6_1023_1ac2)),
    Dd::constant(f64::from_bits(0x3fed_db13_b6cc_c23c), f64::from_bits(0x3c88_3c37_c610_7db3)),
    Dd::constant(f64::from_bits(0x3fee_2121_04f6_86e5), f64::from_bits(0xbc80_14c7_6c12_6527)),
    Dd::constant(f64::from_bits(0x3fee_6288_ec48_e112), f64::from_bits(0xbc61_6b56_f284_7754)),
    Dd::constant(f64::from_bits(0x3fee_9f41_56c6_2dda), f64::from_bits(0x3c87_60b1_e2e3_f81e)),
    Dd::constant(f64::from_bits(0x3fee_d740_e768_4963), f64::from_bits(0x3c7e_82c7_91f5_9cc2)),
    Dd::constant(f64::from_bits(0x3fef_0a7e_fb92_30d7), f64::from_bits(0x3c75_2c7a_dc6b_4989)),
    Dd::constant(f64::from_bits(0x3fef_38f3_ac64_e589), f64::from_bits(0xbc7d_7baf_b51f_72e6)),
    Dd::constant(f64::from_bits(0x3fef_6297_cff7_5cb0), f64::from_bits(0x3c75_6217_2a36_1fd3)),
    Dd::constant(f64::from_bits(0x3fef_8764_fa71_4ba9), f64::from_bits(0x3c7a_b256_778f_fcb6)),
    Dd::constant(f64::from_bits(0x3fef_a755_7f08_a517), f64::from_bits(0xbc87_a0a8_ca13_571f)),
    Dd::constant(f64::from_bits(0x3fef_c264_70e1_9fd3), f64::from_bits(0x3c81_ec86_68ec_acee)),
    Dd::constant(f64::from_bits(0x3fef_d88d_a3d1_2526), f64::from_bits(0xbc88_7df6_3788_11c7)),
    Dd::constant(f64::from_bits(0x3fef_e9cd_ad01_883a), f64::from_bits(0x3c65_21ec_d0c6_7e35)),
    Dd::constant(f64::from_bits(0x3fef_f621_e379_6d7e), f64::from_bits(0xbc6c_57bc_2e24_aa15)),
    Dd::constant(f64::from_bits(0x3fef_fd88_6084_cd0d), f64::from_bits(0xbc81_354d_4556_e4cb)),
    Dd::exact(1.0),
];

/// Binary number `mid * 2^exp` with the exact value within `rad * 2^exp`.
/// Quotients, roots, sines, and cosines have `bits` significant bits. Sums and
/// products add nothing to the radius, and digits far below the radius are
/// dropped, so a value that exact operations reach stays exact. An infinite
/// distance clears `finite`.
#[derive(Clone, Debug)]
pub(crate) struct Ball {
    mid: BigInt,
    rad: BigInt,
    exp: i64,
    bits: i64,
    finite: bool,
}

impl Ball {
    /// The significant bits of the two steps.
    pub(crate) const BITS: [i64; 2] = [256, 2_304];
    const RADIUS_BITS: i64 = 32;

    pub(crate) fn unit(bits: i64) -> Self {
        Self {
            mid: BigInt::from(1),
            rad: BigInt::ZERO,
            exp: 0,
            bits,
            finite: true,
        }
    }

    fn is_last(&self) -> bool {
        self.bits >= Self::BITS[1]
    }

    /// The ball in the precision of `self`. Dropping low bits moves the center
    /// and the radius by less than one unit each.
    fn ball(&self, mid: BigInt, rad: BigInt, exp: i64) -> Self {
        let drop = rad.bits() as i64 - Self::RADIUS_BITS;
        let (mid, rad, exp) = if drop > 0 {
            (mid >> drop, (rad >> drop) + 2, exp + drop)
        } else {
            (mid, rad, exp)
        };
        Self {
            mid,
            rad,
            exp,
            ..*self
        }
    }

    /// `pi / 2` with `bits` bits after the point, from Machin's
    /// `pi / 4 = 4 atan(1/5) - atan(1/239)`.
    fn half_pi(&self, bits: i64) -> Self {
        let mut terms = 0;
        let mut atan_inverse = |n: u32| {
            let mut power = (BigInt::from(1) << bits) / n;
            let (mut sum, mut k) = (BigInt::ZERO, 1_u32);
            while !power.is_zero() {
                let term = &power / k;
                sum = if k & 2 == 0 { sum + term } else { sum - term };
                power /= n * n;
                k += 2;
                terms += 1;
            }
            sum
        };
        let mid = 8 * atan_inverse(5) - 2 * atan_inverse(239);
        // Each power and each term is less than two units too small, and the
        // omitted tail is below one unit.
        self.ball(mid, BigInt::from(16 * terms + 16), -bits)
    }

    /// Both numbers in units of the smaller of the two exponents.
    fn aligned(&self, b: &Self) -> ([BigInt; 4], i64) {
        let exp = self.exp.min(b.exp);
        let up = |v: &BigInt, e: i64| v << (e - exp);
        (
            [
                up(&self.mid, self.exp),
                up(&self.rad, self.exp),
                up(&b.mid, b.exp),
                up(&b.rad, b.exp),
            ],
            exp,
        )
    }

    /// The binary64 value nearest to `value * 2^exp`.
    fn nearest(&self, value: &BigInt) -> f64 {
        if self.exp > 0 {
            round_binary64(&(value << self.exp), 0)
        } else {
            round_binary64(value, -self.exp as usize)
        }
    }
}

impl Enclosed for Ball {
    fn of(&self, x: f64) -> Self {
        let (significand, shift) = binary64_integer(x).expect("validated finite binary64");
        let exp = shift as i64 - BINARY64_SHIFT as i64;
        Self {
            mid: significand.into(),
            exp,
            ..Self::unit(self.bits)
        }
    }

    fn add(&self, b: &Self) -> Self {
        let ([x, dx, y, dy], exp) = self.aligned(b);
        let finite = self.finite && b.finite;
        Self {
            finite,
            ..self.ball(x + y, dx + dy, exp)
        }
    }

    fn sub(&self, b: &Self) -> Self {
        let b = Self {
            mid: -&b.mid,
            ..b.clone()
        };
        self.add(&b)
    }

    fn mul(&self, b: &Self) -> Self {
        let rad = self.mid.abs() * &b.rad + &self.rad * (b.mid.abs() + &b.rad);
        let finite = self.finite && b.finite;
        Self {
            finite,
            ..self.ball(&self.mid * &b.mid, rad, self.exp + b.exp)
        }
    }

    fn div(&self, b: &Self) -> Self {
        let low = b.mid.abs() - &b.rad;
        if !low.is_positive() {
            return Self {
                finite: false,
                ..self.clone()
            };
        }
        let up = (self.bits + 2 + b.mid.bits() as i64 - self.mid.bits() as i64).max(0);
        let scaled = &self.mid << up;
        let q = &scaled / &b.mid;
        let exact = self.rad.is_zero() && b.rad.is_zero() && &q * &b.mid == scaled;
        let rad = if exact {
            BigInt::ZERO
        } else {
            ((&self.rad << up) + (q.abs() + 1) * &b.rad) / low + 2
        };
        let finite = self.finite && b.finite;
        Self {
            finite,
            ..self.ball(q, rad, self.exp - b.exp - up)
        }
    }

    fn sqrt(&self) -> Self {
        if self.mid.is_zero() && self.rad.is_zero() {
            return self.clone();
        }
        if self.mid <= self.rad {
            return Self {
                finite: false,
                ..self.clone()
            };
        }
        let mut up = (2 * self.bits + 2 - self.mid.bits() as i64).max(0);
        up += (self.exp - up) & 1;
        let scaled = &self.mid << up;
        let x = scaled.sqrt();
        let rad = if self.rad.is_zero() && &x * &x == scaled {
            BigInt::ZERO
        } else {
            (&self.rad << up) / &x + 2
        };
        self.ball(x, rad, (self.exp - up) / 2)
    }

    /// An argument beyond `2^32` is reduced by the nearest multiple of `pi / 2`.
    /// For an argument near `2^-j` the sine and cosine get `3 j` bits more, which
    /// `sin(x) - x` loses.
    fn trig(&self) -> Trig<Self> {
        let size = self.mid.bits() as i64 + self.exp;
        let precision = self.bits + 3 * (-size).max(0);
        let mut x = self.center();
        let mut quarters = 0;
        if size > 32 {
            // The multiple k has `size` bits, and the bound of pi / 2 below 16.
            let point = precision + size + 16;
            let half_pi = self.half_pi(point);
            let ([x_mid, _, unit, _], _) = x.aligned(&half_pi);
            let k: BigInt = (2 * x_mid / unit + 1) >> 1;
            quarters = (&k & BigInt::from(3)).to_u8().unwrap_or(0);
            x = x.sub(&half_pi.mul(&self.ball(k, BigInt::ZERO, 0)));
        }
        let (up, down) = (x.exp.max(0), (-x.exp).max(0));
        let phase = BigRational::new_raw(&x.mid << up, BigInt::from(1) << down);
        // Halving once more saves terms of the series and costs two products.
        let halvings = (libm::sqrt(precision as f64) / 2.0) as i64 + size.min(0);
        let (sin, cos, err, scale) =
            fixed_sin_cos(&phase, precision as usize, halvings.max(0) as usize);
        let ball = |mid| {
            let value = self.ball(mid, err.clone(), -(scale as i64));
            let moved = |of: &Self| Self {
                mid: of.rad.clone(),
                ..of.center()
            };
            Self {
                finite: self.finite,
                ..value.widen(&moved(&x)).widen(&moved(self))
            }
        };
        let (sin, cos) = (ball(sin), ball(cos));
        let (sin, cos) = match quarters {
            0 => (sin, cos),
            1 => (cos, sin.times(-1.0)),
            2 => (sin.times(-1.0), cos.times(-1.0)),
            _ => (cos.times(-1.0), sin),
        };
        Trig {
            one_minus_cos: self.of(1.0).sub(&cos),
            sin_minus_x: sin.sub(self),
            sin,
            cos,
        }
    }

    fn pi(&self) -> Self {
        self.half_pi(self.bits + 16).times(2.0)
    }

    /// From an approximation `t`, `atan2(y, x) = t + atan(d)` with
    /// `d = (y cos t - x sin t) / (x cos t + y sin t)`. As
    /// `|atan(d) - d| <= |d|^3 / 3`, each step triples the correct bits.
    fn atan2(&self, x: &Self) -> Self {
        let mut t = self.of(libm::atan2(self.hi(), x.hi()));
        let mut bits = 50;
        loop {
            let Trig { sin, cos, .. } = t.trig();
            let d = self
                .mul(&cos)
                .sub(&x.mul(&sin))
                .div(&x.mul(&cos).add(&self.mul(&sin)));
            let next = t.add(&d).widen(&d.mul(&d).mul(&d));
            bits *= 3;
            if bits > self.bits {
                return next;
            }
            t = next.center();
        }
    }

    fn center(&self) -> Self {
        Self {
            rad: BigInt::ZERO,
            ..self.clone()
        }
    }

    fn widen(&self, by: &Self) -> Self {
        let ([x, dx, y, dy], exp) = self.aligned(by);
        let finite = self.finite && by.finite;
        Self {
            finite,
            ..self.ball(x, dx + y.abs() + dy, exp)
        }
    }

    fn hi(&self) -> f64 {
        self.nearest(&self.mid)
    }

    fn bound(&self) -> f64 {
        if self.finite {
            self.nearest(&(self.mid.abs() + &self.rad)).next_up()
        } else {
            f64::INFINITY
        }
    }

    fn sign(&self) -> Option<Ordering> {
        if self.finite && (self.mid.abs() > self.rad || self.rad.is_zero()) {
            Some(self.mid.cmp(&BigInt::ZERO))
        } else {
            self.is_last().then_some(Ordering::Equal)
        }
    }

    fn round(&self) -> Option<f64> {
        if !self.finite {
            return None;
        }
        let low = self.nearest(&(&self.mid - &self.rad));
        let high = self.nearest(&(&self.mid + &self.rad));
        if low.to_bits() == high.to_bits() {
            Some(low)
        } else if low == 0.0 && high == 0.0 {
            Some(0.0)
        } else if self.is_last() && low.next_up() == high {
            Some(if low.to_bits() & 1 == 0 { low } else { high })
        } else {
            None
        }
    }

    fn bits(&self) -> i64 {
        self.bits
    }

    fn below(&self, bits: i64) -> bool {
        self.mid.is_zero() || self.mid.bits() as i64 + self.exp <= -bits
    }
}

/// Sine and cosine of `phase` with a common absolute error bound.
pub(crate) fn phase_sin_cos(
    phase: &BigRational,
    precision: usize,
) -> (BigRational, BigRational, BigRational) {
    let (sin, cos, error, bits) = fixed_sin_cos(phase, precision, 0);
    let rational = |v| BigRational::new(v, BigInt::from(1) << bits);
    (rational(sin), rational(cos), rational(error))
}

// Approximate exp(i*phase) in fixed point, returning sine, cosine, a common
// absolute error bound, and the number of fraction bits. Halve the angle until
// |x| <= 1 and `more` times, keeping one extra fraction bit per subsequent
// squaring.
fn fixed_sin_cos(
    phase: &BigRational,
    precision: usize,
    more: usize,
) -> (BigInt, BigInt, BigInt, usize) {
    let halvings = (phase.numer().bits() + 1).saturating_sub(phase.denom().bits()) as usize + more;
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
            ((&cos - &sin) * (&cos + &sin)) >> bits,
        );
        error = 2 * &error + ((&error * &error) >> bits) + 3;
    }
    if phase.is_negative() {
        sin = -sin;
    }
    (sin, cos, error, bits)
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

/// A [`Quick`] with what is known of it for all inputs, by the rules in the
/// documentation of its module, and with its exact value.
#[cfg(test)]
pub(crate) mod audit {
    use super::*;

    #[derive(Clone, Debug)]
    pub(crate) struct Audited {
        value: Quick,
        exact: Ball,
        k: f64,
        e: f64,
        /// The size is zero or at least `2^least`.
        least: i32,
        /// The value is at most `2^most`.
        most: i32,
    }

    const UNIT: f64 = f64::EPSILON / 2.0;

    fn power_of_two(power: i32) -> f64 {
        libm::ldexp(1.0, power)
    }

    impl Audited {
        pub(crate) fn unit() -> Self {
            Self::argument(Quick::from_f64(1.0), Ball::unit(512))
        }

        /// A number in the range of an argument.
        fn argument(value: Quick, exact: Ball) -> Self {
            Self::checked(value, exact, [1.0, 0.0], [-45, 50])
        }

        /// Compares the value with the exact one, where it has a finite size.
        fn checked(value: Quick, exact: Ball, [k, e]: [f64; 2], [least, most]: [i32; 2]) -> Self {
            let [hi, lo, size] = value.parts();
            if size.is_finite() {
                let miss = exact.of(hi).add(&exact.of(lo)).sub(&exact);
                let text = || format!("{value:?} {} {k} {e} {least} {most}", exact.hi());
                assert!(
                    exact.bound() <= size * (1.0 + power_of_two(-30)) + power_of_two(-1000),
                    "{}",
                    text()
                );
                assert!(lo.abs() <= k * UNIT * size, "{}", text());
                assert!(
                    miss.bound() <= e * UNIT * UNIT * size + power_of_two(-1000),
                    "{}",
                    text()
                );
                assert!(size == 0.0 || size >= power_of_two(least), "{}", text());
                assert!(
                    exact.bound() <= 1.001 * power_of_two(most.min(1000)),
                    "{}",
                    text()
                );
                assert!(least >= -960, "{}", text());
            }
            Self {
                value,
                exact,
                k,
                e,
                least,
                most,
            }
        }

        /// The error is below the bound that decides a sign or a rounding.
        fn in_bound(&self) -> &Quick {
            assert!(self.e + self.k <= power_of_two(19), "{self:?}");
            &self.value
        }

        /// `k` and `e` of a sum and a product, for the larger of those of the
        /// arguments.
        fn of_sum([k, e]: [f64; 2]) -> [f64; 2] {
            [k + 2.0, e + 2.0 * k + 4.0]
        }
        fn of_product([k, e]: [f64; 2]) -> [f64; 2] {
            [k + 2.0, (1.0 + power_of_two(-15)) * e + 6.0 * k + 13.0]
        }
        fn of_quotient(k_first: f64, e: f64) -> [f64; 2] {
            [k_first + 6.0, e + 5.0 * k_first + 30.0]
        }
        fn larger(&self, b: &Self) -> [f64; 2] {
            [self.k.max(b.k), self.e.max(b.e)]
        }
    }

    impl Enclosed for Audited {
        fn of(&self, x: f64) -> Self {
            Self::argument(Quick::from_f64(x), self.exact.of(x))
        }
        fn add(&self, b: &Self) -> Self {
            Self::checked(
                self.value.add(&b.value),
                self.exact.add(&b.exact),
                Self::of_sum(self.larger(b)),
                [self.least.min(b.least), self.most.max(b.most) + 1],
            )
        }
        fn sub(&self, b: &Self) -> Self {
            Self::checked(
                self.value.sub(&b.value),
                self.exact.sub(&b.exact),
                Self::of_sum(self.larger(b)),
                [self.least.min(b.least), self.most.max(b.most) + 1],
            )
        }
        fn difference(&self, a: f64, b: f64) -> Self {
            Self::argument(Quick::difference(a, b), self.exact.difference(a, b))
        }
        fn mul(&self, b: &Self) -> Self {
            // The part 2^-24 of the size is certain, and where an argument is a
            // double, all of it.
            let is_double = |x: &Self| x.e == 0.0;
            let loss = if is_double(self) || is_double(b) {
                0
            } else {
                24
            };
            Self::checked(
                self.value.mul(&b.value),
                self.exact.mul(&b.exact),
                Self::of_product(self.larger(b)),
                [self.least + b.least - loss, self.most + b.most],
            )
        }
        fn product(&self, a: f64, b: f64) -> Self {
            Self::checked(
                Quick::product(a, b),
                self.exact.product(a, b),
                [1.0, 0.0],
                [-90, 100],
            )
        }
        fn times(&self, k: f64) -> Self {
            let power = libm::ilogb(k);
            Self::checked(
                Enclosed::times(&self.value, k),
                Enclosed::times(&self.exact, k),
                Self::of_product([self.k, self.e]),
                [self.least + power, self.most + power + 1],
            )
        }
        fn div(&self, b: &Self) -> Self {
            // The divisor is at least 2^-60 of its size.
            Self::checked(
                self.value.div(&b.value),
                self.exact.div(&b.exact),
                Self::of_quotient(self.k, self.e.max(b.e)),
                [self.least - b.most - 1, self.most - b.least + 61],
            )
        }
        fn sqrt(&self) -> Self {
            Self::checked(
                self.value.sqrt(),
                self.exact.sqrt(),
                [2.0, self.e + 8.0],
                [self.least.div_euclid(2), self.most.div_euclid(2) + 1],
            )
        }
        fn trig(&self) -> Trig<Self> {
            let (value, exact) = (Enclosed::trig(&self.value), self.exact.trig());
            let is_first_step = value.sin.parts()[2] == self.value.parts()[2];
            let (k, e, least) = (self.k, self.e, self.least);
            let ([sin, cos, versine, lag], sizes) = if is_first_step {
                let versine = [8.0, e + power_of_two(14) + 16.0];
                let sin = [8.0, e + power_of_two(16) + 16.0];
                let lag = [8.0, e + power_of_two(18) + 16.0];
                let sizes = [least, 0, 2 * least, 3 * least + 14];
                ([sin, Self::of_sum(versine), versine, lag], sizes)
            } else {
                let sin = [8.0, e + 4.0 * k + power_of_two(9) + 1.0];
                let lag = Self::of_sum([k.max(8.0), sin[1]]);
                ([sin, sin, Self::of_sum(sin), lag], [0; 4])
            };
            Trig {
                sin: Self::checked(value.sin, exact.sin, sin, [sizes[0], 0]),
                cos: Self::checked(value.cos, exact.cos, cos, [sizes[1], 0]),
                one_minus_cos: Self::checked(
                    value.one_minus_cos,
                    exact.one_minus_cos,
                    versine,
                    [sizes[2], 1],
                ),
                sin_minus_x: Self::checked(
                    value.sin_minus_x,
                    exact.sin_minus_x,
                    lag,
                    [sizes[3], 21],
                ),
            }
        }
        fn pi(&self) -> Self {
            Self::checked(Quick::pi(), self.exact.pi(), [1.0, 1.0], [1, 2])
        }
        fn atan2(&self, x: &Self) -> Self {
            let z = Self::of_sum(Self::of_product(self.larger(x)));
            let [_, e] = Self::of_quotient(z[0], z[1]);
            let least = self.least.min(x.least) - self.most.max(x.most) - 10;
            Self::checked(
                self.value.atan2(&x.value),
                self.exact.atan2(&x.exact),
                [1.0, e.max(power_of_two(18)) + 8.0],
                [least, 2],
            )
        }
        fn center(&self) -> Self {
            let value = self.value.center();
            let [hi, lo, _] = value.parts();
            let exact = self.exact.of(hi).add(&self.exact.of(lo));
            Self::argument(value, exact)
        }
        fn widen(&self, by: &Self) -> Self {
            by.in_bound();
            Self::checked(
                self.value.widen(by.value),
                self.exact.clone(),
                [self.k, self.e.max(power_of_two(14))],
                [self.least.min(by.least + 6), self.most],
            )
        }
        fn hi(&self) -> f64 {
            self.value.hi()
        }
        fn bound(&self) -> f64 {
            let bound = self.in_bound().bound();
            // An undecided value may have a bound that is not a number.
            let is_above = self.exact.bound() > bound;
            assert!(!is_above, "{self:?}");
            bound
        }
        fn sign(&self) -> Option<Ordering> {
            let sign = self.in_bound().sign();
            // The exact value of a zero may have gone through inexact operations.
            let expected = self.exact.sign().unwrap_or(Ordering::Equal);
            assert!(sign.is_none_or(|sign| sign == expected), "{self:?}");
            sign
        }
        fn round(&self) -> Option<f64> {
            let double = self.in_bound().round();
            assert!(double.is_none() || double == self.exact.round(), "{self:?}");
            double
        }
        fn bits(&self) -> i64 {
            self.value.bits()
        }
        fn below(&self, bits: i64) -> bool {
            self.value.below(bits)
        }
        fn guarded(&self) -> Self {
            Self::checked(
                self.value.guarded(),
                self.exact.clone(),
                [self.k, self.e],
                [-90, 100],
            )
        }
        fn triple(&self, a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> Self {
            Self::checked(
                Quick::triple(a, b, c),
                self.exact.triple(a, b, c),
                [2.0, power_of_two(13)],
                [-190, 153],
            )
        }
    }

    /// Evaluates a form with every check above. Returns how many of its values
    /// are decided, or nothing if it has none.
    pub(crate) fn decided<const N: usize, E>(
        values: Result<[Audited; N], Stop<E>>,
    ) -> Option<usize> {
        let values = values.ok()?;
        Some(
            values
                .iter()
                .filter(|value| value.round().is_some())
                .count(),
        )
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

    /// [`nearest`] for a form that has a result for every input.
    fn nearest_total<const N: usize>(
        dd: impl FnOnce(&Dd) -> [Dd; N],
        ball: impl Fn(&Ball) -> [Ball; N],
    ) -> [f64; N] {
        match nearest(|one| Ok(dd(one)), |one| Ok(ball(one)), ()) {
            Ok(values) => values,
            Err(()) => [f64::NAN; N],
        }
    }

    /// Values in `[-1, 1)` times a power of two in `[2^-span, 2^span]`.
    fn samples(count: usize, span: i32) -> impl Iterator<Item = [f64; 9]> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..count).map(move |_| {
            core::array::from_fn(|_| {
                let unit = next() as i64 as f64 / 9_223_372_036_854_775_808.0;
                libm::ldexp(unit, (next() % (2 * span as u64 + 1)) as i32 - span)
            })
        })
    }

    /// Assert that each exact value lies within the double-double bound, and
    /// return the largest bound relative to its value.
    fn assert_encloses<const N: usize>(label: &str, dd: [Dd; N], exact: [Ball; N]) -> f64 {
        let mut widest = 0.0_f64;
        for (i, (dd, exact)) in dd.iter().zip(&exact).enumerate() {
            let miss = exact.of(dd.hi).add(&exact.of(dd.lo)).sub(exact);
            assert!(
                exact.finite && miss.hi().abs() <= dd.err,
                "{label} {i}: {dd:?}"
            );
            if dd.hi != 0.0 {
                widest = widest.max(dd.err / dd.hi.abs());
            }
        }
        widest
    }

    #[test]
    fn double_double_bounds_enclose_the_exact_values() {
        fn arithmetic<T: Enclosed>(one: &T, x: &[f64; 9]) -> [T; 9] {
            let [a, b, c, d, ..] = x.map(|v| one.of(v));
            let (ab, cd) = (a.mul(&b), c.div(&d));
            let sum = ab.add(&cd);
            let square = sum.mul(&sum);
            let root = square.add(one).sqrt();
            // Cancels to about 2^-50 of the operands.
            let rest = root.mul(&root).sub(&square).sub(one).add(&a.times(1.0e-16));
            [
                ab,
                cd,
                sum.clone(),
                square,
                root.clone(),
                rest.clone(),
                rest.mul(&root),
                rest.div(&root),
                sum.times(7.0).sub(&sum.times(6.0)),
            ]
        }
        let (dd, ball) = (Dd::exact(1.0), Ball::unit(512));
        for x in samples(4_000, 20) {
            let exact = arithmetic(&ball, &x);
            assert_encloses("arithmetic", arithmetic(&dd, &x), exact);
        }
    }

    #[test]
    fn double_double_functions_enclose_the_exact_values() {
        fn functions<T: Enclosed>(one: &T, x: &[f64; 9]) -> [T; 4] {
            let Trig { sin, cos, .. } = one.of(x[0]).trig();
            let [y, u, v, w] = [x[1], x[2], x[3], x[4]].map(|v| one.of(v));
            [sin, cos, y.atan2(&u), y.mul(&v).atan2(&u.mul(&w))]
        }
        fn differences<T: Enclosed>(one: &T, x: f64) -> [T; 2] {
            let trig = one.of(x).trig();
            [trig.one_minus_cos, trig.sin_minus_x]
        }
        fn heights<T: Enclosed>(one: &T, r: &[[f64; 3]; 3]) -> [T; 1] {
            [one.triple(&r[0], &r[1], &r[2])]
        }
        let (dd, ball) = (Dd::exact(1.0), Ball::unit(512));
        let quarter = core::f64::consts::FRAC_PI_2;
        for (i, x) in samples(1_500, 30).enumerate() {
            let exact = functions(&ball, &x);
            let widest = assert_encloses("functions", functions(&dd, &x), exact);
            assert!(widest < 1.0e-20, "{x:?}: {widest:e}");
            // Phases next to the table nodes and to multiples of a right angle.
            let node = (i as f64 - 700.0) * quarter / 64.0;
            for phase in [x[0], node, node + quarter / 128.0, node + x[1] * 1.0e-15] {
                let exact = differences(&ball, phase);
                assert_encloses("differences", differences(&dd, phase), exact);
            }
            // The third row is a rounded combination of the others.
            let [a, b, c, d, e, f, g, h, _] = x;
            let third = [g * a + h * d, g * b + h * e, g * c + h * f];
            let r = [[a, b, c], [d, e, f], third];
            assert_encloses("heights", heights(&dd, &r), heights(&ball, &r));
        }
        for zero in [
            functions(&dd, &[0.0; 9])[0],
            heights(&dd, &[[1.0, 2.0, 4.0]; 3])[0],
        ] {
            assert_eq!(zero.round(), Some(0.0));
        }
        let back = Dd::exact(0.0).atan2(&Dd::exact(-1.0)).round();
        assert_eq!(back, Some(core::f64::consts::PI));
    }

    #[test]
    fn quick_bounds_enclose_the_exact_values() {
        fn form<T: Enclosed>(one: &T, x: &[f64; 9]) -> [T; 7] {
            let [a, b, c, d, e, ..] = x.map(|v| one.of(v));
            let rest = a.mul(&b).add(&c.div(&d));
            let root = rest.mul(&rest).add(one).sqrt();
            [
                root.mul(&root).sub(&rest.mul(&rest)).sub(one).add(&d),
                rest.div(&root).sub(&one.difference(x[5], x[6])),
                rest.atan2(&root),
                root.atan2(&rest.times(-3.0)),
                a.atan2(&e).add(&one.pi()),
                one.product(x[7], x[8]).sub(&a),
                rest.center().widen(&root),
            ]
        }
        fn turns<T: Enclosed>(one: &T, x: f64, k: f64) -> [T; 4] {
            let Trig {
                sin,
                cos,
                one_minus_cos,
                sin_minus_x,
            } = one.of(x).mul(&one.of(k)).trig();
            [sin, cos, one_minus_cos, sin_minus_x]
        }
        let one = audit::Audited::unit();
        let decided = |values| audit::decided::<4, ()>(Ok(values)).unwrap_or(0);
        let (mut forms, mut phases, mut heights) = (0, 0, 0);
        for (i, x) in samples(1_200, 12).enumerate() {
            forms += audit::decided::<7, ()>(Ok(form(&one, &x))).unwrap_or(0);
            // Phases of every size, and next to the nodes of the tables and the
            // middles between them.
            let node = (i as f64 - 600.0) * core::f64::consts::PI / 1024.0;
            for (phase, k) in [
                (x[0], 1.0),
                (libm::ldexp(x[1], 6), x[2]),
                (libm::ldexp(x[3], -(i as i32 % 30)), x[4]),
                (node, 1.0),
                (node * (1.0 + 4.0 * f64::EPSILON * x[5]), 1.0),
                (node, 1.0 + 1.0e-12 * x[6]),
            ] {
                phases += decided(turns(&one, phase, k));
            }
            // The third row is a rounded combination of the others.
            let [a, b, c, d, e, f, g, h, _] = x;
            let third = [g * a + h * d, g * b + h * e, g * c + h * f];
            let height = one.triple(&[a, b, c], &[d, e, f], &third);
            heights += usize::from(height.round().is_some());
        }
        assert!(
            forms > 6_000 && phases > 24_000 && heights > 1_100,
            "{forms} {phases} {heights}"
        );
    }

    /// The third row is up to 0.1 off the plane of the others, and every other
    /// time one component is far below the rest, so that each sum in the triple
    /// product has an error. The bound is the one of the proof, `2^-148` of the
    /// products, and not the larger part of the size.
    #[test]
    fn quick_triple_keeps_every_exact_part() {
        let exact = Ball::unit(512);
        let mut offsets = 0;
        for (i, x) in samples(4_000, 1).enumerate() {
            let [a, b, c, d, e, f, g, h, _] = x;
            let normal = [b * f - c * e, c * d - a * f, a * e - b * d];
            let off = libm::ldexp(0.1, -(i as i32 % 17));
            let third = [
                g * a + h * d + off * normal[0],
                g * b + h * e + off * normal[1],
                g * c + h * f + off * normal[2],
            ];
            let mut rows = [[a, b, c], [d, e, f], third];
            rows.rotate_left(i % 3);
            if i % 2 == 0 {
                rows[0][i / 2 % 3] *= libm::ldexp(1.0, -48 - (i as i32 / 6 % 16));
            }
            let [p, q, r] = &rows;
            let [hi, lo, _] = Quick::triple(p, q, r).parts();
            let miss = exact
                .of(hi)
                .add(&exact.of(lo))
                .sub(&exact.triple(p, q, r))
                .bound();
            let products: f64 = (0..3)
                .map(|i| {
                    let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                    p[i].abs() * ((q[j] * r[k]).abs() + (q[k] * r[j]).abs())
                })
                .sum();
            // The last addition rounds the low part of the result.
            let bound = libm::ldexp(products, -148) + libm::ldexp(lo.abs(), -53);
            assert!(miss <= bound, "{rows:?}: {miss:e} {bound:e}");
            offsets += usize::from(lo != 0.0);
        }
        assert!(offsets > 3_900, "{offsets}");
    }

    #[test]
    fn quick_bounds_of_the_clohessy_wiltshire_forms() {
        let one = audit::Audited::unit();
        let (mut entries, mut rows) = (0, 0);
        for (i, x) in samples(1_000, 4).enumerate() {
            let n = libm::ldexp(x[0].abs() + 0.1, -(i as i32 % 20));
            let dt = libm::ldexp(x[1], i as i32 % 23);
            entries += audit::decided::<11, ()>(Ok(cw_entries(&one, n, dt))).unwrap_or(0);
            let state = [x[2], x[3], x[4], x[5] * n, x[6] * n, 0.0];
            rows += audit::decided::<6, ()>(Ok(cw_rows(&one, &state, n, dt))).unwrap_or(0);
        }
        assert!(entries > 10_000 && rows > 5_000, "{entries} {rows}");
    }

    #[test]
    fn quick_leaves_what_it_cannot_decide() {
        let [tiny, huge] = [-46, 51].map(|power| Quick::from_f64(libm::ldexp(1.0, power)));
        let one = Quick::from_f64(1.0);
        // Zero up to rounding.
        let nothing = one.sub(&one.div(&Quick::from_f64(3.0)).times_f64(3.0));
        let undecided = [
            tiny,
            huge,
            Quick::from_f64(f64::NAN),
            Quick::from_f64(f64::INFINITY),
            Quick::difference(1.0, 1.0 - f64::EPSILON),
            Quick::product(1.0e-14, 1.0e-14),
            one.div(&Quick::from_f64(0.0)),
            nothing.sqrt(),
            Quick::from_f64(0.0).atan2(&Quick::from_f64(0.0)),
            nothing.atan2(&Quick::from_f64(-1.0)),
            Quick::from_f64(2.0e6).trig().sin,
            // The middle between 1 and the next double.
            one.add(
                &Quick::from_f64(libm::ldexp(1.0, -27))
                    .mul(&Quick::from_f64(libm::ldexp(1.0, -26))),
            ),
        ];
        for (i, value) in undecided.iter().enumerate() {
            assert_eq!(value.round(), None, "{i}: {value:?}");
            // An infinite size does not come back.
            let zero = Quick::from_f64(0.0);
            if !value.parts()[2].is_finite() {
                assert_eq!(value.sign(), None, "{i}");
                assert_eq!(value.mul(&zero).add(&one).round(), None, "{i}");
                assert_eq!(one.div(value).round(), None, "{i}");
            }
        }
        let zero = Quick::from_f64(0.0);
        assert_eq!(zero.sign(), Some(Ordering::Equal));
        for zero in [
            zero,
            zero.sqrt(),
            zero.trig().sin,
            zero.atan2(&one),
            zero.negated(),
        ] {
            assert_eq!(zero.round().map(f64::to_bits), Some(0));
        }
        let back = zero.atan2(&Quick::from_f64(-1.0)).round();
        assert_eq!(back, Some(core::f64::consts::PI));
    }

    #[test]
    fn balls_enclose_the_exact_values() {
        fn assert_contains(label: &str, ball: &Ball, exact: &Ball) {
            let miss = ball.sub(exact);
            assert!(
                miss.finite && miss.mid.abs() <= miss.rad,
                "{label}: {ball:?}"
            );
        }
        let (ball, exact) = (Ball::unit(256), Ball::unit(2_304));
        assert_contains("pi", &ball.pi(), &exact.pi());
        let pi = exact.of(0.0).atan2(&exact.of(-1.0));
        assert_contains("pi", &ball.pi(), &pi);
        for (i, [x, y, ..]) in samples(300, 40).enumerate() {
            let form = |one: &Ball| {
                let (x, y) = (one.of(x), one.of(y));
                let root = x.mul(&x).add(&y.mul(&y)).sqrt();
                [x.div(&y), root.clone(), root.sub(&x), y.atan2(&x)]
            };
            for (a, b) in form(&ball).iter().zip(&form(&exact)) {
                assert_contains("arithmetic", a, b);
            }
            // Phases from about 2^-1000 to 2^800.
            let phase = libm::ldexp(x, 6 * i as i32 - 1_000);
            let trig = [&ball, &exact].map(|one| one.of(phase).trig());
            assert_contains("sin", &trig[0].sin, &trig[1].sin);
            assert_contains("cos", &trig[0].cos, &trig[1].cos);
            assert_contains("sin(x) - x", &trig[0].sin_minus_x, &trig[1].sin_minus_x);
            let relative = trig[0].one_minus_cos.div(&trig[1].one_minus_cos);
            assert!(
                phase.abs() > 1.0 || relative.sub(&ball).below(200),
                "{phase:e}"
            );
        }
        // Exact operations keep the radius zero.
        let quotient = ball.of(3.0e5).mul(&ball.of(1.1)).div(&ball.of(6.0e5));
        let root = quotient.mul(&quotient).sqrt().sub(&quotient);
        assert!(quotient.rad.is_zero() && root.rad.is_zero() && root.mid.is_zero());
    }

    #[test]
    fn cw_stm_refuses_a_phase_beyond_the_range() {
        // The entry 6 (sin(n dt) - n dt) overflows from n dt = 2^1024 / 6 on.
        let n = libm::ldexp(1.0, 500);
        for (dt, refused) in [(0.99 / 6.0, false), (1.01 / 6.0, true), (1.0, true)] {
            let stm = cw_stm(n, libm::ldexp(dt, 524));
            assert_eq!(stm.is_err(), refused, "{dt}");
        }
        assert!(cw_stm(f64::MAX, f64::MAX).is_err());
    }

    #[test]
    fn undecided_roundings_are_left_open() {
        // 1 + 2^-53 is a tie, and 2^-90 above or below it decides the rounding.
        let tie = Dd::exact(1.0).add(&Dd::exact(libm::ldexp(1.0, -53)));
        assert_eq!(tie.widen(&Dd::exact(libm::ldexp(1.0, -120))).round(), None);
        for (side, nearest) in [(1.0, 1.0 + f64::EPSILON), (-1.0, 1.0)] {
            let near = tie.add(&Dd::exact(side * libm::ldexp(1.0, -90)));
            assert_eq!(near.round(), Some(nearest));
        }
        // A product with a low part below the subnormal range has no bound.
        let small = Dd::exact(libm::ldexp(1.1, -500));
        assert_eq!(small.mul(&small).round(), None);
        assert_eq!(Dd::exact(1.0).div(&Dd::exact(0.0)).round(), None);

        // An exact tie goes to the even neighbor, an exact zero to zero.
        let form = |unit: f64| unit + libm::ldexp(1.0, -53);
        let half = |one: &Ball, x: f64| one.of(x).add(&one.of(libm::ldexp(1.0, -53)));
        for (x, even) in [(1.0, 1.0), (1.0 + f64::EPSILON, 1.0 + 2.0 * f64::EPSILON)] {
            assert_eq!(form(x), even);
            let got = nearest_total(|_| [Dd::new(x, 0.0, 1.0)], |one| [half(one, x)]);
            assert_eq!(got, [even]);
        }
        let third = |one: &Ball| one.div(&one.of(3.0));
        let got = nearest_total(
            |_| [Dd::new(0.0, 0.0, 1.0)],
            |one| [third(one).times(3.0).sub(one)],
        );
        assert_eq!(got, [0.0]);
    }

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
        let raw_e40 = nearest_cw_rows(
            &[libm::ldexp(1.0, 1021), 0.0, 0.0, 0.0, 0.0, 0.0],
            n_e40,
            dt_e40,
        );
        assert_eq!(raw_e40[4].to_bits(), 0xb99d_33b5_c84f_8bec);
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
    fn ball_rounds_at_the_ends_of_the_binary64_range() {
        let one = Ball::unit(256);
        let at = |mid: i64, exp: i64| {
            Ball {
                mid: mid.into(),
                exp,
                ..one.clone()
            }
            .round()
        };
        assert_eq!(at(1, -1075), Some(0.0));
        assert_eq!(at(1025, -1085), Some(f64::from_bits(1)));
        assert_eq!(at(3, -1075), Some(f64::from_bits(2)));
        assert_eq!(at((1 << 54) - 1, 970), Some(f64::INFINITY));
        assert_eq!(at(1 - (1 << 54), 970), Some(f64::NEG_INFINITY));
        assert_eq!(at((1 << 55) - 3, 969), Some(f64::MAX));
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
