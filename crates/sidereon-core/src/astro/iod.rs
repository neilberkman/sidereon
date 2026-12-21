//! Initial orbit determination (IOD) from position or optical-angle observations.
//!
//! All routines operate in kilometers, seconds, and radians using the EGM96 /
//! JGM-3 geocentric gravitational parameter (`398_600.441_5` km^3/s^2):
//!
//! - [`gibbs`] — Gibbs three-vector velocity determination at the middle
//!   position vector (J. W. Gibbs, *On the Determination of Elliptic Orbits
//!   from Three Complete Observations*, 1889; P. R. Escobal, *Methods of Orbit
//!   Determination*, 1965; R. R. Bate, D. D. Mueller, and J. E. White,
//!   *Fundamentals of Astrodynamics*, 1971, Gibbs three-vector velocity
//!   identity).
//! - [`hgibbs`] — Herrick–Gibbs fourth-order Taylor-series velocity
//!   determination from three closely spaced timed positions (S. Herrick,
//!   *Astrodynamics*, 1971; P. R. Escobal, *Methods of Orbit Determination*,
//!   1965, Herrick–Gibbs Taylor-series velocity formula).
//! - [`gauss_angles`] — Gauss angles-only orbit determination from three
//!   right-ascension / declination sightings (C. F. Gauss, *Theoria Motus
//!   Corporum Coelestium in Sectionibus Conicis Solem Ambientium*, 1809;
//!   P. R. Escobal, *Methods of Orbit Determination*, 1965; R. R. Bate,
//!   D. D. Mueller, and J. E. White, *Fundamentals of Astrodynamics*, 1971;
//!   O. Montenbruck and E. Gill, *Satellite Orbits: Models, Methods and
//!   Applications*, 2000, Gauss angles-only slant-range and eighth-degree
//!   radius method), solving the scaled eighth-degree polynomial for its
//!   largest root, then determining `v2` from the three reconstructed
//!   positions via [`gibbs`] (switching to [`hgibbs`] on short arcs).
//!
//! Every output is the binary64 value nearest to the exact value of its formula
//! for the given inputs. The formulas are evaluated in double-double arithmetic
//! with a proven error bound, and again with more bits where that bound does not
//! decide the rounding. Limits and choices between formulas are decided in the
//! same way, on exact values. Angles in degrees and the gravitational parameter
//! are exact decimals; the other limits are the binary64 numbers nearest to the
//! stated ones. A quantity equal to its limit is accepted. Only the ends of the
//! supported input ranges, for lengths, times, and their ratios, are compared
//! with values rounded to binary64.

use crate::astro::constants::time::SECONDS_PER_DAY;
use crate::astro::math::brent::brent_pq;
use crate::astro::relative::{cross, dot, nearest, Ball, Dd, Enclosed, Stop, Trig};
use core::cmp::Ordering;
use core::f64::consts::PI;

pub(crate) use crate::astro::relative::two_sum;

/// EGM96 / JGM-3 geocentric gravitational parameter `398600.4415` km^3/s^2
/// (`3.986004415e14` m^3/s^2) in units of `1e-4` km^3/s^2, where it is a
/// binary64 number.
const EARTH_GM_1E4: f64 = 3_986_004_415.0;

/// Sine of the coplanarity tolerance for [`gibbs`] and [`hgibbs`] (5 degrees,
/// `pi / 36`), rounded.
const COPLANAR_THRESHOLD_SIN: f64 = f64::from_bits(0x3fb6_4fd6_b8c2_8102);
const COPLANAR_HALF_TURNS: f64 = 36.0;

/// The same tolerance as an angle, for [`trust_region_seed_velocity`].
const SEED_COPLANAR_THRESHOLD_RAD: f64 = 5.0 * (PI / 180.0);

/// Angular separation threshold below which [`gauss_angles`] switches from
/// [`gibbs`] to [`hgibbs`] for the middle-epoch velocity: `0.15` degrees,
/// `pi / 1200`.
///
/// In binary64, Gibbs velocity roundoff from position uncertainty scales as
/// `O(eps / theta^3)` whereas Herrick–Gibbs fifth-order truncation scales as
/// `O(theta^4 / 30)` (P. R. Escobal, *Methods of Orbit Determination*, 1965,
/// Herrick–Gibbs truncation error analysis). Balancing those terms on pure
/// double-precision positions gives `theta ~ 0.25–0.35 deg`; measured across
/// synthetic LEO, MEO, GEO, and HEO Gauss arcs, Herrick–Gibbs yields lower
/// velocity error below `~0.15 deg` while Gibbs reduces error by 2x–5x above.
const GAUSS_GIBBS_MIN_HALF_TURNS: f64 = 1200.0;

/// Upper bound on the larger inter-position angle when switching to
/// Herrick–Gibbs on an asymmetric short arc: `1` degree, `pi / 180`, ensuring
/// the fourth-order Taylor remainder stays negligible.
const GAUSS_HGIBBS_MAX_HALF_TURNS: f64 = 180.0;

/// Net gravitational curvature of the arc, relative to `1 + |c1| + |c3|`, below
/// which [`gauss_angles`] uses [`hgibbs`].
const GAUSS_MIN_CURVATURE: f64 = 1.0e-10;

/// Minimum relative determinant `|det(L)| / max(|L_i x L_j|)` accepted for the
/// 3x3 line-of-sight matrix `L` in [`gauss_angles`].
const LOS_SINGULARITY_THRESHOLD: f64 = 1.0e-11;

/// Minimum supported nonzero vector length (km) for IOD and Lambert inputs.
pub(crate) const MIN_LENGTH_KM: f64 = 1.0e-9;

/// Maximum supported vector length (km) for IOD and Lambert inputs.
pub(crate) const MAX_LENGTH_KM: f64 = 1.0e15;

/// Minimum supported nonzero speed (km/s) for Lambert plane-reference velocity.
pub(crate) const MIN_SPEED_KM_S: f64 = 1.0e-9;

/// Maximum supported speed (km/s) for Lambert plane-reference velocity.
pub(crate) const MAX_SPEED_KM_S: f64 = 1.0e9;

/// Minimum supported nonzero time or time difference (s) for IOD and Lambert inputs.
pub(crate) const MIN_TIME_S: f64 = 1.0e-9;

/// Maximum supported time or time difference (s) for IOD and Lambert inputs.
pub(crate) const MAX_TIME_S: f64 = 1.0e15;

/// Minimum supported gravitational parameter (km^3/s^2).
pub(crate) const MIN_GM_KM3_S2: f64 = 1.0e-9;

/// Maximum supported gravitational parameter (km^3/s^2).
pub(crate) const MAX_GM_KM3_S2: f64 = 1.0e15;

/// Maximum supported ratio between two nonzero position lengths in one call.
pub(crate) const MAX_LENGTH_RATIO: f64 = 1.0e9;

/// Maximum supported ratio between two nonzero time differences in one call.
pub(crate) const MAX_TIME_RATIO: f64 = 1.0e9;

/// Maximum supported angle magnitude (rad) for optical-angle inputs.
pub(crate) const MAX_ANGLE_RAD: f64 = 1.0e9;

/// Minimum nonzero component or dimensionless quantity relative to its scale
/// (vector length, or `1.0` for dimensionless angles); smaller nonzero values
/// are treated as zero.
pub(crate) const ZERO_COMPONENT_RATIO: f64 = 1.0e-20;

/// Minimum angular separation (rad) between distinct directions; closer
/// directions count as the same direction.
pub(crate) const SAME_DIRECTION_RAD: f64 = 1.0e-15;

const _: () =
    assert!(EARTH_GM_1E4 / 1.0e4 >= MIN_GM_KM3_S2 && EARTH_GM_1E4 / 1.0e4 <= MAX_GM_KM3_S2);

/// Entry-point input range violation classification shared by `iod` and `lambert`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeViolation {
    NonFinite,
    ZeroOrTooSmallLength,
    LengthOrRatioOutOfRange,
    SpeedOutOfRange,
    TimeNonPositive,
    TimeOutOfRange,
    AngleOutOfRange,
}

/// Shared entry-point input range check for `iod` and `lambert`.
///
/// Checks finiteness of every argument first, then verifies:
/// - `radii`: Euclidean norm in `[MIN_LENGTH_KM, MAX_LENGTH_KM]` (allowing
///   `[0, 0, 0]` only when `allow_zero_radius` is `true`) and ratio of largest
///   to smallest nonzero length at most `MAX_LENGTH_RATIO`;
/// - `speeds`: zero allowed, nonzero Euclidean norm in
///   `[MIN_SPEED_KM_S, MAX_SPEED_KM_S]`;
/// - `times_s`: strictly positive when `require_positive_time` is `true`,
///   nonzero otherwise, with magnitude in `[MIN_TIME_S, MAX_TIME_S]` and ratio
///   of largest to smallest magnitude at most `MAX_TIME_RATIO`;
/// - `angles_rad`: zero allowed, magnitude at most `MAX_ANGLE_RAD`.
pub(crate) fn check_input_range(
    radii: &[[f64; 3]],
    allow_zero_radius: bool,
    speeds: &[[f64; 3]],
    times_s: &[f64],
    require_positive_time: bool,
    angles_rad: &[f64],
) -> Result<(), RangeViolation> {
    for v in radii {
        if !all_finite3(v) {
            return Err(RangeViolation::NonFinite);
        }
    }
    for v in speeds {
        if !all_finite3(v) {
            return Err(RangeViolation::NonFinite);
        }
    }
    for &t in times_s {
        if !t.is_finite() {
            return Err(RangeViolation::NonFinite);
        }
    }
    for &a in angles_rad {
        if !a.is_finite() {
            return Err(RangeViolation::NonFinite);
        }
    }

    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0_f64;
    for v in radii {
        let m = max_abs3(v);
        if m == 0.0 {
            if !allow_zero_radius {
                return Err(RangeViolation::ZeroOrTooSmallLength);
            }
            continue;
        }
        if m < 0.5 * MIN_LENGTH_KM {
            return Err(RangeViolation::ZeroOrTooSmallLength);
        }
        if m > MAX_LENGTH_KM {
            return Err(RangeViolation::LengthOrRatioOutOfRange);
        }
        let n = v3_norm(*v);
        if n < MIN_LENGTH_KM {
            return Err(RangeViolation::ZeroOrTooSmallLength);
        }
        if n > MAX_LENGTH_KM {
            return Err(RangeViolation::LengthOrRatioOutOfRange);
        }
        min_r = min_r.min(n);
        max_r = max_r.max(n);
    }
    if max_r > 0.0 && max_r > MAX_LENGTH_RATIO * min_r {
        return Err(RangeViolation::LengthOrRatioOutOfRange);
    }

    for v in speeds {
        let m = max_abs3(v);
        if m == 0.0 {
            continue;
        }
        if m < 0.5 * MIN_SPEED_KM_S || m > MAX_SPEED_KM_S {
            return Err(RangeViolation::SpeedOutOfRange);
        }
        let n = v3_norm(*v);
        if !(MIN_SPEED_KM_S..=MAX_SPEED_KM_S).contains(&n) {
            return Err(RangeViolation::SpeedOutOfRange);
        }
    }

    let mut min_t = f64::INFINITY;
    let mut max_t = 0.0_f64;
    for &t in times_s {
        if require_positive_time {
            if t <= 0.0 {
                return Err(RangeViolation::TimeNonPositive);
            }
        } else if t == 0.0 {
            return Err(RangeViolation::TimeNonPositive);
        }
        let at = t.abs();
        if !(MIN_TIME_S..=MAX_TIME_S).contains(&at) {
            return Err(RangeViolation::TimeOutOfRange);
        }
        min_t = min_t.min(at);
        max_t = max_t.max(at);
    }
    if max_t > 0.0 && max_t > MAX_TIME_RATIO * min_t {
        return Err(RangeViolation::TimeOutOfRange);
    }

    for &a in angles_rad {
        if a.abs() > MAX_ANGLE_RAD {
            return Err(RangeViolation::AngleOutOfRange);
        }
    }

    Ok(())
}

/// Treat nonzero vector components smaller than `ZERO_COMPONENT_RATIO` of the
/// vector length as exact zero.
#[inline]
pub(crate) fn flush_tiny_components(v: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(v);
    if n == 0.0 {
        return v;
    }
    let floor = ZERO_COMPONENT_RATIO * n;
    [
        if v[0] != 0.0 && v[0].abs() < floor {
            0.0
        } else {
            v[0]
        },
        if v[1] != 0.0 && v[1].abs() < floor {
            0.0
        } else {
            v[1]
        },
        if v[2] != 0.0 && v[2].abs() < floor {
            0.0
        } else {
            v[2]
        },
    ]
}

/// Treat nonzero dimensionless angles smaller than `ZERO_COMPONENT_RATIO` as
/// exact zero.
#[inline]
fn flush_tiny_angle(a: f64) -> f64 {
    if a != 0.0 && a.abs() < ZERO_COMPONENT_RATIO {
        0.0
    } else {
        a
    }
}

#[inline]
fn map_iod_range_error(v: RangeViolation) -> IodError {
    match v {
        RangeViolation::NonFinite => IodError::NonFiniteValue,
        RangeViolation::ZeroOrTooSmallLength => IodError::ZeroVector,
        RangeViolation::LengthOrRatioOutOfRange
        | RangeViolation::SpeedOutOfRange
        | RangeViolation::AngleOutOfRange => IodError::OrbitNotPossible,
        RangeViolation::TimeNonPositive | RangeViolation::TimeOutOfRange => {
            IodError::InvalidTimeGeometry
        }
    }
}

/// Error returned by the initial-orbit-determination methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IodError {
    /// The line-of-sight matrix determinant is too small to invert (degenerate
    /// geometry).
    #[error("line-of-sight determinant too small")]
    DeterminantTooSmall,
    /// The position vectors do not admit an orbit solution (degenerate D or N
    /// vector in the Gibbs construction).
    #[error("orbit determination not possible from the given geometry")]
    OrbitNotPossible,
    /// A supplied position vector has (near) zero magnitude, so it cannot be
    /// normalized.
    #[error("position vector has near-zero magnitude")]
    ZeroVector,
    /// The two position vectors whose cross product is normalized for the
    /// coplanarity check are collinear, leaving the coplanarity angle undefined.
    #[error("position vectors are collinear")]
    CollinearVectors,
    /// The three position vectors are not sufficiently coplanar to define a
    /// single orbit.
    #[error("position vectors are not coplanar")]
    NotCoplanar,
    /// The observation times are equal or near-equal, so the time geometry is
    /// degenerate (zero denominators).
    #[error("observation times are equal or near-equal")]
    InvalidTimeGeometry,
    /// The Gauss radius polynomial has no positive real root.
    #[error("no positive real root for the slant-range polynomial")]
    NoPositiveRoot,
    /// The Gauss radius root solver failed numerically.
    #[error("slant-range root solver did not converge")]
    RootSolveFailed,
    /// An intermediate or output value was not finite (NaN or infinity).
    #[error("non-finite value encountered")]
    NonFiniteValue,
}

#[inline]
pub(crate) fn all_finite3(v: &[f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn max_abs3(v: &[f64; 3]) -> f64 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}

#[inline]
pub(crate) fn v3_norm(v: [f64; 3]) -> f64 {
    libm::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

/// The product `a * b` without rounding.
#[inline]
fn product(a: f64, b: f64) -> Dd {
    Dd::exact(a).mul(&Dd::exact(b))
}

/// Compensated two-term linear combination `a1 * b1 + a2 * b2` via error-free
/// products and double-double summation.
#[inline]
pub(crate) fn sum_prod2(a1: f64, b1: f64, a2: f64, b2: f64) -> f64 {
    product(a1, b1).add(&product(a2, b2)).hi()
}

/// Compensated 3D dot product `a · b`.
#[inline]
pub(crate) fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    product(a[0], b[0])
        .add(&product(a[1], b[1]))
        .add(&product(a[2], b[2]))
        .hi()
}

/// Compensated 3D cross product `a × b`.
#[inline]
pub(crate) fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        sum_prod2(a[1], b[2], -a[2], b[1]),
        sum_prod2(a[2], b[0], -a[0], b[2]),
        sum_prod2(a[0], b[1], -a[1], b[0]),
    ]
}

/// Compensated 3D linear combination `a1 * u1 + a2 * u2`.
#[inline]
pub(crate) fn v3_lincomb2(a1: f64, u1: [f64; 3], a2: f64, u2: [f64; 3]) -> [f64; 3] {
    [
        sum_prod2(a1, u1[0], a2, u2[0]),
        sum_prod2(a1, u1[1], a2, u2[1]),
        sum_prod2(a1, u1[2], a2, u2[2]),
    ]
}

/// The order of a quantity and its limit. `near` and `limit` are their binary64
/// values, whose errors are below `1e-13` of the larger of the two. Where they
/// are within `1e-12` of the limit of each other, the sign of `difference`
/// decides, which is the quantity minus the limit up to a positive factor.
#[inline]
fn order(near: f64, limit: f64, difference: impl Fn(&Ball) -> Ball) -> Ordering {
    #[cold]
    fn exact(difference: &dyn Fn(&Ball) -> Ball) -> Ordering {
        let mut signs = Ball::BITS
            .iter()
            .map(|&bits| difference(&Ball::unit(bits)).sign());
        signs.find_map(|sign| sign).unwrap_or(Ordering::Equal)
    }
    let gap = near - limit;
    if gap > 1.0e-12 * limit {
        Ordering::Greater
    } else if -gap > 1.0e-12 * limit {
        Ordering::Less
    } else {
        exact(&difference)
    }
}

/// `|v|^2` in the arithmetic of `one`.
fn square<T: Enclosed>(one: &T, v: &[f64; 3]) -> T {
    let v = v.map(|x| one.of(x));
    dot(&v, &v)
}

/// `x^2` in the arithmetic of `one`.
fn squared<T: Enclosed>(one: &T, x: f64) -> T {
    one.of(x).mul(&one.of(x))
}

/// The angle `pi / parts`.
fn half_turn<T: Enclosed>(one: &T, parts: f64) -> T {
    one.pi().div(&one.of(parts))
}

/// Whether two directions are closer than [`SAME_DIRECTION_RAD`], on the same
/// ray or on opposite ones: `|a × b| < 1e-15 |a| |b|`.
fn collinear(a: &[f64; 3], b: &[f64; 3]) -> bool {
    let limit = SAME_DIRECTION_RAD * v3_norm(*a) * v3_norm(*b);
    order(v3_norm(v3_cross(*a, *b)), limit, |one| {
        let [a, b] = [a, b].map(|v| v.map(|x| one.of(x)));
        let c = cross(&a, &b);
        let limit = squared(one, SAME_DIRECTION_RAD)
            .mul(&dot(&a, &a))
            .mul(&dot(&b, &b));
        dot(&c, &c).sub(&limit)
    })
    .is_lt()
}

/// Whether two positions lie on the same ray from the focus. No conic with its
/// focus at the origin passes through both. Opposite rays are valid.
fn same_ray(a: &[f64; 3], b: &[f64; 3]) -> bool {
    collinear(a, b) && v3_dot(*a, *b) >= 0.0
}

/// Whole part and day fraction of three Julian dates.
type Epochs = [[f64; 2]; 3];

/// Seconds from the first to the second, from the second to the third, and from
/// the first to the third epoch.
fn span<T: Enclosed>(one: &T, epoch: &Epochs, i: usize) -> T {
    let (from, to) = [(0, 1), (1, 2), (0, 2)][i];
    let part = |k: usize| one.of(epoch[to][k]).sub(&one.of(epoch[from][k]));
    part(0).add(&part(1)).times(SECONDS_PER_DAY)
}

fn magnitude<T: Enclosed>(x: &T) -> T {
    x.times(1.0_f64.copysign(x.hi()))
}

/// Treat nonzero components below [`ZERO_COMPONENT_RATIO`] of the length as zero.
fn without_tiny_components(v: [f64; 3]) -> [f64; 3] {
    let limit = ZERO_COMPONENT_RATIO * v3_norm(v);
    v.map(|c| {
        let tiny = c != 0.0
            && order(c.abs(), limit, |one| {
                let limit = squared(one, ZERO_COMPONENT_RATIO).mul(&square(one, &v));
                squared(one, c).sub(&limit)
            })
            .is_lt();
        if tiny {
            0.0
        } else {
            c
        }
    })
}

/// Check the positions of [`gibbs`] and [`hgibbs`] and set negligible components
/// to zero: ranges, with the times `dts` in seconds, a defined `r2 × r3`, and
/// `r1` within 5 degrees of the plane of `r2` and `r3`.
fn check_positions(r: [&[f64; 3]; 3], dts: &[f64]) -> Result<[[f64; 3]; 3], IodError> {
    let r = r.map(|v| *v);
    check_input_range(&r, false, &[], dts, false, &[]).map_err(map_iod_range_error)?;
    let r = r.map(without_tiny_components);
    if collinear(&r[1], &r[2]) {
        return Err(IodError::CollinearVectors);
    }
    let normal = v3_cross(r[1], r[2]);
    let limit = COPLANAR_THRESHOLD_SIN * v3_norm(r[0]) * v3_norm(normal);
    let height = order(v3_dot(r[0], normal).abs(), limit, |one| {
        let normal = cross(&r[1].map(|x| one.of(x)), &r[2].map(|x| one.of(x)));
        let height = dot(&r[0].map(|x| one.of(x)), &normal);
        let sine = half_turn(one, COPLANAR_HALF_TURNS).trig().sin;
        let length = square(one, &r[0]).mul(&dot(&normal, &normal));
        height.mul(&height).sub(&sine.mul(&sine).mul(&length))
    });
    if height.is_gt() {
        return Err(IodError::NotCoplanar);
    }
    Ok(r)
}

/// Whether three values repeat, or change sign around zero, when their order is
/// reversed.
fn symmetry(x: [f64; 3]) -> (bool, bool) {
    (x[0] == x[2], x[0] == -x[2] && x[1] == 0.0)
}

/// The axes along which the middle velocity is zero because the arc is its own
/// mirror image in reversed time: every axis is even or odd by [`symmetry`], and
/// the velocity along an even one changes sign with the time.
fn still_axes(symmetry: [(bool, bool); 3]) -> [bool; 3] {
    let mirrored = symmetry.iter().all(|(even, odd)| *even || *odd);
    symmetry.map(|(even, _)| mirrored && even)
}

fn position_symmetry(r: &[[f64; 3]; 3]) -> [(bool, bool); 3] {
    core::array::from_fn(|k| symmetry([r[0][k], r[1][k], r[2][k]]))
}

/// Whether the two time steps are exactly equal.
fn has_equal_steps(epoch: &Epochs) -> bool {
    let one = Ball::unit(Ball::BITS[0]);
    let difference = span(&one, epoch, 0).sub(&span(&one, epoch, 1));
    difference.sign() == Some(Ordering::Equal)
}

fn with_zeros<T: Enclosed>(v: [T; 3], zero: [bool; 3]) -> [T; 3] {
    core::array::from_fn(|k| if zero[k] { v[k].of(0.0) } else { v[k].clone() })
}

/// The binary64 vectors in the arithmetic of `one`.
fn exact3<T: Enclosed>(one: &T, r: &[[f64; 3]; 3]) -> [[T; 3]; 3] {
    r.map(|v| v.map(|x| one.of(x)))
}

/// `a x + b y`
fn blend<T: Enclosed>(a: &T, x: &[T; 3], b: &T, y: &[T; 3]) -> [T; 3] {
    core::array::from_fn(|k| a.mul(&x[k]).add(&b.mul(&y[k])))
}

fn minus<T: Enclosed>(a: &[T; 3], b: &[T; 3]) -> [T; 3] {
    core::array::from_fn(|k| a[k].sub(&b[k]))
}

/// The angles between `r1` and `r2` and between `r2` and `r3`, and the angle of
/// `r1` above the plane of `r2` and `r3`.
fn angles<T: Enclosed>(one: &T, r: &[[f64; 3]; 3]) -> [T; 3] {
    let [r1, r2, r3] = exact3(one, r);
    let (c12, c23) = (cross(&r1, &r2), cross(&r2, &r3));
    let c23_sq = dot(&c23, &c23);
    let height = one.triple(&r[0], &r[1], &r[2]);
    let level = dot(&r1, &r1).mul(&c23_sq).sub(&height.mul(&height));
    [
        dot(&c12, &c12).sqrt().atan2(&dot(&r1, &r2)),
        c23_sq.sqrt().atan2(&dot(&r2, &r3)),
        height.atan2(&level.sqrt()),
    ]
}

/// [`nearest`] for the three angles of a triplet that passed the checks.
fn nearest_angles(r: &[[f64; 3]; 3]) -> Result<[f64; 3], IodError> {
    nearest(
        |one| Ok(angles(one, r)),
        |one| Ok(angles(one, r)),
        IodError::NonFiniteValue,
    )
}

fn finite3(v: [f64; 3]) -> Result<[f64; 3], IodError> {
    if all_finite3(&v) {
        Ok(v)
    } else {
        Err(IodError::NonFiniteValue)
    }
}

/// Gibbs method: determine the velocity at `r2` from three coplanar position
/// vectors (km).
///
/// Implements the exact conic-section vector identity of J. W. Gibbs,
/// *On the Determination of Elliptic Orbits from Three Complete Observations*
/// (1889) (also presented in P. R. Escobal, *Methods of Orbit Determination*,
/// 1965, and R. R. Bate, D. D. Mueller, and J. E. White, *Fundamentals of
/// Astrodynamics*, 1971):
///
/// - `D = r1 × r2 + r2 × r3 + r3 × r1 = (p1 - p0) × (p2 - p0)`
/// - `N = |r1|(r2 × r3) + |r2|(r3 × r1) + |r3|(r1 × r2)`
/// - `S = r1(|r2| - |r3|) + r2(|r3| - |r1|) + r3(|r1| - |r2|)`
/// - `B = D × r2`
/// - `L = sqrt(mu / (|N| |D|))`
/// - `v2 = (L / |r2|) B + L S`
///
/// Each output is the binary64 value nearest to the exact value for the given
/// positions and the decimal `398600.4415` km^3/s^2. Impossible conics
/// (`D · N <= 0`) are refused.
///
/// # Supported Input Range
///
/// - Position vector lengths in `[1e-9, 1e15]` km (`MIN_LENGTH_KM..=MAX_LENGTH_KM`).
/// - Ratio of largest to smallest position length at most `1e9` (`MAX_LENGTH_RATIO`).
/// - Nonzero vector components smaller than `1e-20` of the vector length
///   (`ZERO_COMPONENT_RATIO`) are treated as zero.
/// - Two directions closer than `1e-15` rad (`SAME_DIRECTION_RAD`) count as the
///   same direction (collinear `r2, r3` return `IodError::CollinearVectors`;
///   same-ray `r1, r2` or `r3, r1` return `IodError::OrbitNotPossible`).
/// - Conic geometries with `D · N > 0` and coplanarity angle within `5` degrees.
///
/// Inputs outside these bounds return a typed [`IodError`].
///
/// Returns `(v2, theta12_rad, theta23_rad, copa_rad)`: the velocity at `r2`
/// (km/s), the angles between successive position vectors (rad), and the
/// coplanarity angle (rad).
pub fn gibbs(
    r1: &[f64; 3],
    r2: &[f64; 3],
    r3: &[f64; 3],
) -> Result<([f64; 3], f64, f64, f64), IodError> {
    let r = check_positions([r1, r2, r3], &[])?;
    if same_ray(&r[0], &r[1]) || same_ray(&r[2], &r[0]) {
        return Err(IodError::OrbitNotPossible);
    }
    let still = still_axes(position_symmetry(&r));
    let v2 = nearest(
        |one| Ok(with_zeros(gibbs_velocity(&exact3(one, &r))?, still)),
        |one| Ok(with_zeros(gibbs_velocity(&exact3(one, &r))?, still)),
        IodError::OrbitNotPossible,
    )?;
    let [theta12, theta23, copa] = nearest_angles(&r)?;
    Ok((finite3(v2)?, theta12, theta23, copa))
}

/// The velocity of [`gibbs`].
///
/// With `p0` the shortest position, `p1` and `p2` the next two in cyclic order,
/// `u = p1 - p0`, and `v = p2 - p0`, its sums are `D = u × v`,
/// `S = (|p2| - |p0|) u - (|p1| - |p0|) v`, and `N = |p0| D + p0 × S`. Differences
/// of lengths come from the squares, so that of equal lengths is exactly zero.
fn gibbs_velocity<T: Enclosed>(r: &[[T; 3]; 3]) -> Result<[T; 3], Stop<IodError>> {
    let n_sq = r.each_ref().map(|v| dot(v, v));
    let n = n_sq.each_ref().map(Enclosed::sqrt);
    let k = if n[0].hi() <= n[1].hi() && n[0].hi() <= n[2].hi() {
        0
    } else if n[1].hi() <= n[2].hi() {
        1
    } else {
        2
    };
    let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
    let (u, v) = (minus(&r[k1], &r[k]), minus(&r[k2], &r[k]));
    let d = cross(&u, &v);
    let longer = |i: usize| n_sq[i].sub(&n_sq[k]).div(&n[i].add(&n[k]));
    let s = blend(&longer(k2), &u, &longer(k1).times(-1.0), &v);
    let one = n[0].of(1.0);
    let n_vec = blend(&n[k], &d, &one, &cross(&r[k], &s));

    // On every conic with semi-latus rectum p > 0, N = p D, so D · N > 0.
    match dot(&d, &n_vec).sign() {
        None => return Err(Stop::Undecided),
        Some(Ordering::Greater) => {}
        Some(_) => return Err(Stop::Error(IodError::OrbitNotPossible)),
    }
    let l = dot(&n_vec, &n_vec).mul(&dot(&d, &d)).sqrt();
    let l = earth_gm(&one).div(&l).sqrt().div(&n[1]);
    Ok(blend(&one, &cross(&d, &r[1]), &n[1], &s).map(|x| l.mul(&x)))
}

/// Lengths and products of three positions. Pair `i` is `r[i]` and the next one
/// in cyclic order.
struct Triangle<T> {
    n: [T; 3],
    /// `|a| |b|`
    n_n: [T; 3],
    /// `a · b`
    dot: [T; 3],
}

impl<T: Enclosed> Triangle<T> {
    fn new(r: &[[T; 3]; 3]) -> Self {
        let n = r.each_ref().map(|v| dot(v, v).sqrt());
        Self {
            n_n: core::array::from_fn(|i| n[i].mul(&n[(i + 1) % 3])),
            dot: core::array::from_fn(|i| dot(&r[i], &r[(i + 1) % 3])),
            n,
        }
    }

    /// Whether [`gauss_angles`] takes the velocity from [`gibbs`] and not, by the
    /// cases listed there, from [`hgibbs`]. `D · N` is left to
    /// [`gauss_gibbs_velocity`].
    fn is_gibbs_arc(
        &self,
        r: &[[T; 3]; 3],
        [c1, c3]: [&T; 2],
        k: &T,
    ) -> Result<bool, Stop<IodError>> {
        let one = k.of(1.0);
        let size = one.add(&magnitude(c1)).add(&magnitude(c3));
        if is_less(&magnitude(k), &size.times(GAUSS_MIN_CURVATURE))? {
            return Ok(false);
        }

        // Whether pair `i` is certainly farther than 1.1 degrees from a common ray
        // (for `apart`, also from opposite rays).
        let wide = |i: usize| self.n_n[i].times(0.9998).sub(&self.dot[i]).sign();
        let apart = |i: usize| self.n_n[i].times(0.9998).add(&self.dot[i]).sign();
        let is_wide = [0, 1, 2].map(|i| wide(i) == Some(Ordering::Greater));
        if !is_wide.contains(&true) {
            // An angle t is below a limit a where cos(t) > cos(a).
            let within = |half_turns: f64| -> Result<[bool; 3], Stop<IodError>> {
                let cos = half_turn(&one, half_turns).trig().cos;
                let mut within = [false; 3];
                for (i, within) in within.iter_mut().enumerate() {
                    *within = is_less(&cos.mul(&self.n_n[i]), &self.dot[i])?;
                }
                Ok(within)
            };
            if within(GAUSS_GIBBS_MIN_HALF_TURNS)?.contains(&true)
                && within(GAUSS_HGIBBS_MAX_HALF_TURNS)? == [true; 3]
            {
                return Ok(false);
            }
        }

        // The same direction, or for r2 and r3 also the opposite one.
        for i in 0..3 {
            let opposite_counts = i == 1;
            if is_wide[i] && (!opposite_counts || apart(i) == Some(Ordering::Greater)) {
                continue;
            }
            let c = cross(&r[i], &r[(i + 1) % 3]);
            let limit = one.of(SAME_DIRECTION_RAD).mul(&self.n_n[i]);
            if is_less(&dot(&c, &c), &limit.mul(&limit))?
                && (opposite_counts || self.dot[i].hi() >= 0.0)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// [`gibbs_velocity`] for positions with `r2 = c1 r1 + c3 r3`, given
/// `k = c1 + c3 - 1`.
///
/// With `C = r1 × r3` the cross products are `r1 × r2 = c3 C`, `r2 × r3 = c1 C`,
/// and `r3 × r1 = -C`, so `D = k C` and `N = m C` with
/// `m = c1 |r1| + c3 |r3| - |r2|`. Lagrange's identity
/// `|a|^2 |b|^2 - (a · b)^2 = |a × b|^2` turns the differences of lengths into
/// quotients that lose no digits:
///
/// - `m / |C|^2 = M = 2 c1 c3 / ((|r1| |r3| + r1 · r3) (c1 |r1| + c3 |r3| + |r2|))`,
/// - `v2 = sqrt(mu / (k M)) (B r3 - A r1)`,
/// - `A = M - k c1^2 / (|r2| (|r2| |r3| + r2 · r3))`,
/// - `B = M - k c3^2 / (|r2| (|r1| |r2| + r1 · r2))`.
fn gauss_gibbs_velocity<T: Enclosed>(
    r: &[[T; 3]; 3],
    Triangle { n, n_n, dot }: &Triangle<T>,
    [c1, c3]: [&T; 2],
    k: &T,
) -> Result<[T; 3], Stop<IodError>> {
    let facing = |pair: usize| n_n[pair].add(&dot[pair]);
    let sum = c1.mul(&n[0]).add(&c3.mul(&n[2])).add(&n[1]);
    let m = c1.mul(c3).times(2.0).div(&facing(2).mul(&sum));
    match k.mul(&m).sign() {
        None => return Err(Stop::Undecided),
        Some(Ordering::Greater) => {}
        Some(_) => return Err(Stop::Error(IodError::OrbitNotPossible)),
    }
    let weight = |c: &T, pair: usize| m.sub(&k.mul(c).mul(c).div(&n[1].mul(&facing(pair))));
    let l = earth_gm(k).div(&k.mul(&m)).sqrt();
    let (a, b) = (l.mul(&weight(c1, 1)), l.mul(&weight(c3, 0)));
    Ok(blend(&b, &r[2], &a.times(-1.0), &r[0]))
}

fn earth_gm<T: Enclosed>(one: &T) -> T {
    one.of(EARTH_GM_1E4).div(&one.of(1.0e4))
}

/// Herrick–Gibbs method: determine the velocity at `r2` from three closely
/// spaced position vectors (km) with Julian-day timestamps.
///
/// Implements the fourth-order Taylor-series identity of S. Herrick,
/// *Astrodynamics* (1971) and P. R. Escobal, *Methods of Orbit Determination*
/// (1965):
///
/// `v2 = -dt32 * (1 / (dt21 * dt31) + mu / (12 * |r1|^3)) * r1`
/// `   + (dt32 - dt21) * (1 / (dt21 * dt32) + mu / (12 * |r2|^3)) * r2`
/// `   + dt21 * (1 / (dt32 * dt31) + mu / (12 * |r3|^3)) * r3`
///
/// where `dt21 = (jd2 - jd1) * 86400`, `dt32 = (jd3 - jd2) * 86400`, and
/// `dt31 = (jd3 - jd1) * 86400`. Each output is the binary64 value nearest to the
/// exact value for the given positions and times and the decimal `398600.4415`
/// km^3/s^2.
///
/// # Supported Input Range
///
/// - Position vector lengths in `[1e-9, 1e15]` km (`MIN_LENGTH_KM..=MAX_LENGTH_KM`).
/// - Ratio of largest to smallest position length at most `1e9` (`MAX_LENGTH_RATIO`).
/// - Nonzero epoch differences `|dt21|, |dt32|, |dt31|` in `[1e-9, 1e15]` s
///   (`MIN_TIME_S..=MAX_TIME_S`), with ratio of largest to smallest at most
///   `1e9` (`MAX_TIME_RATIO`).
/// - Nonzero vector components smaller than `1e-20` of the vector length
///   (`ZERO_COMPONENT_RATIO`) are treated as zero.
/// - Directions `r2` and `r3` closer than `1e-15` rad (`SAME_DIRECTION_RAD`)
///   count as collinear (`IodError::CollinearVectors`).
/// - Coplanarity angle within `5` degrees.
///
/// Inputs outside these bounds return a typed [`IodError`].
///
/// Returns `(v2, theta12_rad, theta23_rad, copa_rad)`.
pub fn hgibbs(
    r1: &[f64; 3],
    r2: &[f64; 3],
    r3: &[f64; 3],
    jd1: f64,
    jd2: f64,
    jd3: f64,
) -> Result<([f64; 3], f64, f64, f64), IodError> {
    let dts = [jd2 - jd1, jd3 - jd2, jd3 - jd1].map(|days| days * SECONDS_PER_DAY);
    let r = check_positions([r1, r2, r3], &dts)?;
    let epoch = [jd1, jd2, jd3].map(|jd| [jd, 0.0]);
    let mut still = still_axes(position_symmetry(&r));
    if still.contains(&true) && !has_equal_steps(&epoch) {
        still = [false; 3];
    }
    let v2 = nearest(
        |one| Ok(with_zeros(hgibbs_state(one, &r, &epoch), still)),
        |one| Ok(with_zeros(hgibbs_state(one, &r, &epoch), still)),
        IodError::NonFiniteValue,
    )?;
    let [theta12, theta23, copa] = nearest_angles(&r)?;
    Ok((finite3(v2)?, theta12, theta23, copa))
}

/// [`hgibbs_velocity`] for binary64 positions and epochs.
fn hgibbs_state<T: Enclosed>(one: &T, r: &[[f64; 3]; 3], epoch: &Epochs) -> [T; 3] {
    hgibbs_velocity(&exact3(one, r), &span(one, epoch, 0), &span(one, epoch, 1))
}

/// The velocity of [`hgibbs`], with the terms in `1 / (dt dt)` collected into
/// the differences of the positions:
///
/// `v2 = dt32 / (dt21 dt31) (r2 - r1) + dt21 / (dt32 dt31) (r3 - r2)`
/// `   + mu / 12 ((dt32 - dt21) r2 / |r2|^3 + dt21 r3 / |r3|^3 - dt32 r1 / |r1|^3)`
fn hgibbs_velocity<T: Enclosed>(r: &[[T; 3]; 3], dt21: &T, dt32: &T) -> [T; 3] {
    let dt31 = dt21.add(dt32);
    let first = dt32.div(&dt21.mul(&dt31));
    let second = dt21.div(&dt32.mul(&dt31));
    let chords = blend(&first, &minus(&r[1], &r[0]), &second, &minus(&r[2], &r[1]));

    let gm_12 = dt21.of(EARTH_GM_1E4).div(&dt21.of(12.0e4));
    let pull = |r: &[T; 3], dt: &T| {
        let square = dot(r, r);
        gm_12.mul(dt).div(&square.mul(&square.sqrt()))
    };
    let outer = blend(
        &pull(&r[2], dt21),
        &r[2],
        &pull(&r[1], &dt32.sub(dt21)),
        &r[1],
    );
    let inner = pull(&r[0], dt32);
    core::array::from_fn(|k| chords[k].add(&outer[k].sub(&inner.mul(&r[0][k]))))
}

/// Herrick–Gibbs velocity that starts the orbit fits. The fits iterate from it, so
/// it and its limits are evaluated in binary64 without correction.
pub(crate) fn trust_region_seed_velocity(
    r1: &[f64; 3],
    r2: &[f64; 3],
    r3: &[f64; 3],
    jd1: f64,
    jd2: f64,
    jd3: f64,
) -> Result<[f64; 3], IodError> {
    let dts = [jd2 - jd1, jd3 - jd2, jd3 - jd1].map(|days| days * SECONDS_PER_DAY);
    check_input_range(&[*r1, *r2, *r3], false, &[], &dts, false, &[])
        .map_err(map_iod_range_error)?;
    let r = [r1, r2, r3].map(|v| flush_tiny_components(*v));
    let [n1, n2, n3] = r.map(v3_norm);
    let normal = v3_cross(r[1], r[2]);
    let length = v3_norm(normal);
    if length < SAME_DIRECTION_RAD * n2 * n3 {
        return Err(IodError::CollinearVectors);
    }
    let sine = v3_dot(r[0].map(|x| x / n1), normal.map(|x| x / length));
    if libm::asin(sine.clamp(-1.0, 1.0)).abs() > SEED_COPLANAR_THRESHOLD_RAD {
        return Err(IodError::NotCoplanar);
    }

    let [dt21, dt32, dt31] = dts;
    let gm_12 = EARTH_GM_1E4 / 1.0e4 / 12.0;
    let pull = [n1, n2, n3].map(|n| gm_12 / (n * n * n));
    let weights = [
        -dt32 * (1.0 / (dt21 * dt31) + pull[0]),
        (dt32 - dt21) * (1.0 / (dt21 * dt32) + pull[1]),
        dt21 * (1.0 / (dt32 * dt31) + pull[2]),
    ];
    finite3(core::array::from_fn(|k| {
        r[0][k] * weights[0] + r[1][k] * weights[1] + r[2][k] * weights[2]
    }))
}

/// A polynomial and its derivative at a point.
type Slope<'a, T> = &'a dyn Fn(&T) -> (T, T);

/// Newton's method for `f` from `start`, with a proven bound on the distance to
/// the root. `bend(x)` bounds `|f''|` on `[0, x]`.
///
/// Where `8 |f''| |f| <= f'^2` holds within `2 |f / f'|` of a point `u`, exactly
/// one root lies there, and by Taylor's theorem it is within
/// `|f''| (2 f / f')^2 / (2 f')` of `u - f / f'`. The roots here are below 2, so
/// a step of 1/2 or more is a failure.
fn enclose_root<T: Enclosed>(f: Slope<T>, bend: &dyn Fn(f64) -> f64, start: T) -> Option<T> {
    let mut u = start;
    for _ in 0..64 {
        let (value, slope) = f(&u);
        slope.sign().filter(|sign| sign.is_ne())?;
        let step = value.div(&slope);
        let reach = 2.0 * step.bound();
        if reach.is_nan() || reach >= 1.0 {
            return None;
        }
        let bend = u.of(2.0 * bend(u.hi().abs() + reach)).div(&slope);
        let converges = bend.bound() * step.bound() <= 0.25;
        if !converges {
            return None;
        }
        let next = u.sub(&step).widen(&bend.mul(&step).mul(&step));
        if step.below(u.bits() / 2) {
            return Some(next);
        }
        u = next.center();
    }
    None
}

/// Newton's method from above for a function that increases and is convex above
/// its largest root, so the iterates fall until rounding stops them.
fn descend<T: Enclosed>(f: Slope<T>, start: T) -> T {
    let mut u = start;
    loop {
        let (value, slope) = f(&u);
        let step = value.div(&slope).center();
        if step.hi() <= 0.0 || !step.hi().is_finite() || step.below(u.bits() / 2) {
            return u;
        }
        u = u.sub(&step).center();
    }
}

/// Largest positive root of `p(u) = u^8 + a6 u^6 + a3 u^3 + a0` with `a6` and
/// `a0` in `[-1, 0]` and `|a3| <= 2`, so `p(2) >= 175`.
///
/// `q(u) = p'(u) / u^2 = 8 u^5 + 6 a6 u^3 + 3 a3` falls to its minimum at
/// `u_q = sqrt(-9 a6 / 20)` and rises from there. A root above `u_q` with
/// `p' > 0` is therefore the largest one, and `p` is convex above it, so
/// Newton's method from above finds it. Without one, `p` is positive from `u_q`
/// on and has one root below, which Brent's `p / q` method (R. P. Brent,
/// *Algorithms for Minimization without Derivatives*, 1973) finds.
fn largest_root<T: Enclosed>(a6: &T, a3: &T, a0: &T) -> Result<T, Stop<IodError>> {
    let of = |x: f64| a6.of(x);
    let q = |u: &T| {
        let u2 = u.mul(u);
        let inner = u2.times(8.0).add(&a6.times(6.0));
        let value = u2.mul(u).mul(&inner).add(&a3.times(3.0));
        let slope = u2.mul(&u2.times(40.0).add(&a6.times(18.0)));
        (value, slope)
    };
    let p = |u: &T| {
        let u2 = u.mul(u);
        let u3 = u2.mul(u);
        let value = u3.mul(&u3).mul(&u2.add(a6)).add(&a3.mul(&u3)).add(a0);
        (value, u2.mul(&q(u).0))
    };
    // 56 u^6 + 30 a6 u^4 + 6 a3 u and 160 u^3 + 36 a6 u, with room for rounding.
    let p_bend = |x: f64| x * (13.0 + x * x * x * (31.0 + 57.0 * x * x));
    let q_bend = |x: f64| x * (37.0 + 161.0 * x * x);
    let minimum_sq = a6.times(-9.0).div(&of(20.0));

    let (b6, b3, b0) = (a6.hi(), a3.hi(), a0.hi());
    let mut start = 2.0;
    for _ in 0..64 {
        let u3 = start * start * start;
        let value = u3 * u3 * (start * start + b6) + b3 * u3 + b0;
        let slope = start * start * (u3 * (8.0 * start * start + 6.0 * b6) + 3.0 * b3);
        let step = value / slope;
        start -= step;
        if step.is_nan() || step <= 1.0e-14 {
            break;
        }
    }
    if start.is_finite() && start > 0.0 {
        if let Some(u) = enclose_root(&p, &p_bend, of(start)) {
            let rises = q(&u).0.sign() == Some(Ordering::Greater);
            if rises && u.mul(&u).sub(&minimum_sq).sign() == Some(Ordering::Greater) {
                return Ok(u);
            }
        }
    }

    let u_q = minimum_sq.sqrt();
    let mut upper = 2.0;
    if q(&u_q).0.sign().ok_or(Stop::Undecided)?.is_lt() {
        let u_r = enclose_root(&q, &q_bend, descend(&q, of(2.0))).ok_or(Stop::Undecided)?;
        match p(&u_r).0.sign().ok_or(Stop::Undecided)? {
            Ordering::Equal => return Ok(u_r),
            Ordering::Less => {
                let root = enclose_root(&p, &p_bend, descend(&p, of(2.0)));
                return root
                    .filter(|u| u.sub(&u_r).sign() == Some(Ordering::Greater))
                    .ok_or(Stop::Undecided);
            }
            Ordering::Greater => upper = u_q.hi(),
        }
    }
    let value = |x: f64| p(&of(x)).0.hi();
    brent_pq(value, 0.0, upper, 0.0, 2.0 * f64::EPSILON, 128)
        .and_then(|x| enclose_root(&p, &p_bend, of(x)))
        .ok_or(Stop::Undecided)
}

/// Gauss angles-only initial orbit determination.
///
/// Given three optical angular observations (declination and right ascension in
/// radians), their split Julian dates (`jd` whole part, `jdf` day fraction),
/// and the observer ECI site positions (km), determine the position (km) and
/// velocity (km/s) at the middle observation epoch.
///
/// Implements the classical Gauss method (C. F. Gauss, *Theoria Motus Corporum
/// Coelestium in Sectionibus Conicis Solem Ambientium*, 1809; P. R. Escobal,
/// *Methods of Orbit Determination*, 1965; R. R. Bate, D. D. Mueller, and
/// J. E. White, *Fundamentals of Astrodynamics*, 1971; O. Montenbruck and
/// E. Gill, *Satellite Orbits: Models, Methods and Applications*, 2000):
///
/// 1. Form normalized line-of-sight unit vectors
///    `L_i = [cos(dec_i) cos(ra_i), cos(dec_i) sin(ra_i), sin(dec_i)]`.
/// 2. Compute time intervals `tau1 = t1 - t2`, `tau3 = t3 - t2`,
///    `tau = tau3 - tau1`, and first-order Lagrange ratios `a1, a3, a1u, a3u`
///    in factored form without square-difference cancellation.
/// 3. Form `L^-1` via the 3x3 cross-product cofactors and `M = L^-1 R`.
/// 4. Evaluate `w = d1 L_2 + R_2` and solve the cancellation-free eighth-degree
///    Gauss polynomial
///    `r2^8 - |w|^2 r2^6 - 2 mu d2 (w · L_2) r2^3 - (mu d2)^2 = 0`
///    for its largest positive real root.
/// 5. Reconstruct the slant ranges `rho_1, rho_2, rho_3` and three geocentric
///    positions `r_i = rho_i L_i + R_i`, then determine `v2` via [`gibbs`], or
///    via [`hgibbs`] in these cases:
///    - the smallest angle between two positions is below `0.15` degrees and the
///      largest one below `1` degree;
///    - the curvature `|c1 + c3 - 1| = |tau1 tau3| mu / (2 |r2|^3)` is below
///      `1e-10 (1 + |c1| + |c3|)`, with the Lagrange coefficients `c1`, `c3` of
///      `r2 = c1 r1 + c3 r3`;
///    - no conic passes through the positions: `r1` and `r2`, or `r3` and `r1`,
///      have the same direction, `r2` and `r3` are collinear, or `D · N <= 0`.
///
/// Each output is the binary64 value nearest to the exact value of these steps
/// for the given inputs and the decimal `398600.4415` km^3/s^2. The cases are
/// told apart on the exact positions. At exactly `0.15` degrees, `1` degree, or
/// the limit of the curvature, [`gibbs`] applies.
///
/// # Supported Input Range
///
/// - Declination and right ascension magnitudes at most `1e9` rad
///   (`MAX_ANGLE_RAD`); zero allowed, and nonzero magnitudes smaller than
///   `1e-20` rad (`ZERO_COMPONENT_RATIO`) are treated as zero.
/// - Nonzero epoch differences `|tau1|, |tau3|, |tau|` in `[1e-9, 1e15]` s
///   (`MIN_TIME_S..=MAX_TIME_S`), with ratio of largest to smallest at most
///   `1e9` (`MAX_TIME_RATIO`).
/// - Nonzero observer position lengths in `[1e-9, 1e15]` km
///   (`MIN_LENGTH_KM..=MAX_LENGTH_KM`; `[0, 0, 0]` allowed) with ratio of
///   largest to smallest nonzero site length at most `1e9`
///   (`MAX_LENGTH_RATIO`); nonzero site components smaller than `1e-20` of the
///   site length (`ZERO_COMPONENT_RATIO`) are treated as zero.
///
/// Inputs outside these bounds return a typed [`IodError`]. Lines of sight with
/// `|det(L)| < 1e-11 max(|L_i × L_j|)`, or two of them closer than `1e-15`, return
/// [`IodError::DeterminantTooSmall`].
pub fn gauss_angles(
    decl: &[f64; 3],
    rtasc: &[f64; 3],
    jd: &[f64; 3],
    jdf: &[f64; 3],
    rseci: &[[f64; 3]; 3],
) -> Result<([f64; 3], [f64; 3]), IodError> {
    let epoch: Epochs = core::array::from_fn(|i| [jd[i], jdf[i]]);
    let times = [0, 1, 2].map(|i| span(&Dd::exact(1.0), &epoch, i).hi());
    let angles = [decl[0], decl[1], decl[2], rtasc[0], rtasc[1], rtasc[2]];
    check_input_range(rseci, true, &[], &times, false, &angles).map_err(map_iod_range_error)?;

    let sight = Sightings {
        decl: decl.map(flush_tiny_angle),
        rtasc: rtasc.map(flush_tiny_angle),
        epoch,
        site: rseci.map(without_tiny_components),
    };
    let still = sight.still_axes();
    let [x, y, z, vx, vy, vz] = nearest(
        |one| gauss_state(one, &sight, still),
        |one| gauss_state(one, &sight, still),
        IodError::RootSolveFailed,
    )?;
    Ok((finite3([x, y, z])?, finite3([vx, vy, vz])?))
}

/// Three optical sightings with checked inputs.
struct Sightings {
    decl: [f64; 3],
    rtasc: [f64; 3],
    epoch: Epochs,
    site: [[f64; 3]; 3],
}

impl Sightings {
    /// [`still_axes`] of the positions, from the symmetry of the angles in
    /// `L = [cos(dec) cos(ra), cos(dec) sin(ra), sin(dec)]` and of the sites.
    fn still_axes(&self) -> [bool; 3] {
        let (decl, rtasc) = (symmetry(self.decl), symmetry(self.rtasc));
        let even_cosines =
            self.decl[0].abs() == self.decl[2].abs() && self.rtasc[0].abs() == self.rtasc[2].abs();
        if !even_cosines {
            return [false; 3];
        }
        let sight = [(true, false), rtasc, decl];
        let site = position_symmetry(&self.site);
        let both = core::array::from_fn(|k| (sight[k].0 && site[k].0, sight[k].1 && site[k].1));
        let still = still_axes(both);
        if still.contains(&true) && has_equal_steps(&self.epoch) {
            still
        } else {
            [false; 3]
        }
    }
}

/// `a < b`, if the error bounds decide it.
fn is_less<T: Enclosed>(a: &T, b: &T) -> Result<bool, Stop<IodError>> {
    Ok(a.sub(b).sign().ok_or(Stop::Undecided)?.is_lt())
}

/// Position and velocity of [`gauss_angles`] at the middle sighting. The velocity
/// along the axes `still` is zero.
fn gauss_state<T: Enclosed>(
    one: &T,
    sight: &Sightings,
    still: [bool; 3],
) -> Result<[T; 6], Stop<IodError>> {
    let site = exact3(one, &sight.site);
    let before = span(one, &sight.epoch, 0);
    let after = span(one, &sight.epoch, 1);
    let tau = before.add(&after);

    // First-order Lagrange ratios in factored cancellation-free form, with
    // before = -tau1 and after = tau3:
    //   tau^2 - tau3^2 = (-tau1)(tau + tau3),
    //   tau^2 - tau1^2 = tau3(tau - tau1).
    let (a1, a3) = (after.div(&tau), before.div(&tau));
    let both = before.mul(&after).div(&tau.times(6.0));
    let (a1u, a3u) = (both.mul(&tau.add(&after)), both.mul(&tau.add(&before)));

    // Line-of-sight unit vectors, the cofactors of L = [L_1 | L_2 | L_3], and its
    // determinant L_1 · (L_2 × L_3) = L_2 · ((L_3 - L_2) × (L_1 - L_2)).
    let los: [[T; 3]; 3] = core::array::from_fn(|i| {
        let Trig { sin, cos, .. } = one.of(sight.decl[i]).trig();
        let azimuth = one.of(sight.rtasc[i]).trig();
        [cos.mul(&azimuth.cos), cos.mul(&azimuth.sin), sin]
    });
    let cofactor = |i: usize, j: usize| {
        let mut p = cross(&los[i], &los[j]);
        if sight.rtasc[i] == sight.rtasc[j] {
            // cos(dec_i) cos(dec_j) sin(ra_j - ra_i)
            p[2] = one.of(0.0);
        }
        p
    };
    let p = [cofactor(1, 2), cofactor(2, 0), cofactor(0, 1)];
    let turns = [2, 0].map(|i| minus(&los[i], &los[1]));
    let d0 = dot(&los[1], &cross(&turns[0], &turns[1]));
    let lengths = p
        .each_ref()
        .map(|v| v3_norm(v.each_ref().map(Enclosed::hi)));
    let shortest = lengths[0].min(lengths[1]).min(lengths[2]);
    let longest = lengths[0].max(lengths[1]).max(lengths[2]);
    // The error bounds, below 1e-28, and the binary64 roundings leave no doubt
    // about twice the limits.
    let regular = shortest > 2.0 * SAME_DIRECTION_RAD
        && d0.hi().abs() > 2.0 * LOS_SINGULARITY_THRESHOLD * longest;
    if !regular {
        let d0_sq = d0.mul(&d0);
        for p in &p {
            let p_sq = dot(p, p);
            let limit = squared(one, LOS_SINGULARITY_THRESHOLD).mul(&p_sq);
            if is_less(&p_sq, &squared(one, SAME_DIRECTION_RAD))? || is_less(&d0_sq, &limit)? {
                return Err(Stop::Error(IodError::DeterminantTooSmall));
            }
        }
    }

    // Site sums with a1 + a3 = 1: L^-1 q_a = M (a1, -1, a3) and
    // L^-1 q_b = M (a1u, 0, a3u), whose middle rows are d1 and d2.
    let q_a = blend(
        &a1,
        &minus(&site[0], &site[1]),
        &a3,
        &minus(&site[2], &site[1]),
    );
    let q_b = blend(&a1u, &site[0], &a3u, &site[2]);
    let row = |i: usize, q: &[T; 3]| dot(&p[i], q).div(&d0);
    let (d1, d2) = (row(1, &q_a), row(1, &q_b));

    // Cancellation-free Gauss polynomial formulation via w = d1 L_2 + R_2:
    //   r2 = w + (d2 u) L_2  =>  r2^2 = |w|^2 + 2 (w · L_2) (d2 u) + (d2 u)^2.
    // With r2 = scale * x its coefficients and its roots are of order one.
    let gm = earth_gm(one);
    let w = blend(&d1, &los[1], one, &site[1]);
    let (w_sq, pull) = (dot(&w, &w), gm.mul(&d2));
    let r2 = if pull.sign().ok_or(Stop::Undecided)?.is_eq() {
        if w_sq.sign().ok_or(Stop::Undecided)?.is_eq() {
            return Err(Stop::Error(IodError::NoPositiveRoot));
        }
        w_sq.sqrt()
    } else {
        let quartic = libm::sqrt(libm::sqrt(pull.hi().abs()));
        let scale = one.of(libm::sqrt(w_sq.hi()).max(quartic));
        let scale_sq = scale.mul(&scale);
        let m = pull.div(&scale_sq.mul(&scale_sq));
        let a6 = w_sq.div(&scale_sq).times(-1.0);
        let a3 = dot(&w, &los[1]).div(&scale).mul(&m).times(-2.0);
        let a0 = m.mul(&m).times(-1.0);
        scale.mul(&largest_root(&a6, &a3, &a0)?)
    };

    // Slant ranges and the three geocentric positions.
    let u = gm.div(&r2.mul(&r2).mul(&r2));
    let (c1, c3) = (a1.add(&a1u.mul(&u)), a3.add(&a3u.mul(&u)));
    for c in [&c1, &c3] {
        if c.sign().ok_or(Stop::Undecided)?.is_eq() {
            return Err(Stop::Error(IodError::InvalidTimeGeometry));
        }
    }
    let q_c = blend(&one.of(-1.0), &q_a, &u.times(-1.0), &q_b);
    let rho = [
        row(0, &q_c).div(&c1),
        d1.add(&u.mul(&d2)),
        row(2, &q_c).div(&c3),
    ];
    let r: [[T; 3]; 3] = core::array::from_fn(|i| blend(&rho[i], &los[i], one, &site[i]));
    let triangle = Triangle::new(&r);
    for n in &triangle.n {
        if n.sign().ok_or(Stop::Undecided)?.is_eq() {
            return Err(Stop::Error(IodError::ZeroVector));
        }
    }

    let k = before.mul(&after).mul(&u).times(0.5);
    let gibbs = if triangle.is_gibbs_arc(&r, [&c1, &c3], &k)? {
        match gauss_gibbs_velocity(&r, &triangle, [&c1, &c3], &k) {
            Err(Stop::Error(_)) => None,
            velocity => Some(velocity?),
        }
    } else {
        None
    };
    let v2 = match gibbs {
        // Gibbs assumes forward progression r1 -> r2 -> r3; any odd permutation
        // of chronological order reverses D and S, negating the velocity at r2.
        Some(v2) => {
            let odd = (before.hi() < 0.0) ^ (after.hi() < 0.0) ^ (tau.hi() < 0.0);
            v2.map(|x| if odd { x.times(-1.0) } else { x })
        }
        None => hgibbs_velocity(&r, &before, &after),
    };
    let [_, [x, y, z], _] = r;
    let [vx, vy, vz] = with_zeros(v2, still);
    Ok([x, y, z, vx, vy, vz])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_root_next_to_a_tangency() {
        // u^8 - u^6 + a3 u^3 + a0 with a3 on both sides of the value where the
        // local minimum near u = 0.75 touches zero: one step of a3 moves the
        // largest root to the other branch. Rows are the bits of a3, a0, and the
        // root rounded from 120 digits.
        for row in [
            [
                0x3fcb_08bb_3fe7_a592,
                0xbf87_02e6_644d_8772,
                0x3fe7_fd68_08c4_749f,
            ],
            [
                0x3fcb_08bb_3fe7_a593,
                0xbf87_02e6_644d_8772,
                0x3fe7_fd68_07c1_aa1c,
            ],
            [
                0x3fcb_08bb_3fe7_a594,
                0xbf87_02e6_644d_8772,
                0x3fdb_03da_5cc3_9906,
            ],
            [
                0x3fcb_08bb_3fe7_a595,
                0xbf87_02e6_644d_8772,
                0x3fdb_03da_5cc3_9905,
            ],
            [
                0x3fcb_4c42_c341_385a,
                0xbf88_c7e2_8240_b780,
                0x3fe7_e8e2_a315_9e96,
            ],
            [
                0x3fcb_4c42_c341_385b,
                0xbf88_c7e2_8240_b780,
                0x3fdb_e380_6443_3d44,
            ],
            [
                0x3fcb_8107_32da_47a3,
                0xbf8a_26a2_2b38_92ef,
                0x3fe7_d83d_7384_a438,
            ],
            [
                0x3fcb_8107_32da_47a4,
                0xbf8a_26a2_2b38_92ef,
                0x3fdc_8edb_5e15_3791,
            ],
        ] {
            let [a3, a0, root] = row.map(f64::from_bits);
            fn solve<T: Enclosed>(one: &T, a3: f64, a0: f64) -> Result<[T; 1], Stop<IodError>> {
                largest_root(&one.of(-1.0), &one.of(a3), &one.of(a0)).map(|root| [root])
            }
            let got = nearest(
                |one| solve(one, a3, a0),
                |one| solve(one, a3, a0),
                IodError::RootSolveFailed,
            )
            .expect("root");
            assert_eq!(got[0].to_bits(), root.to_bits(), "a3={a3:e}: {}", got[0]);
        }
    }

    #[test]
    fn gauss_velocity_form_equals_the_gibbs_form() {
        // Exactly coplanar positions r2 = c1 r1 + c3 r3 in 512 bits.
        let one = Ball::unit(512);
        let (r1, r3) = (
            [7_000.25, -1_200.5, 300.125],
            [5_100.75, 4_300.5, -2_000.25],
        );
        for (c1, c3) in [(0.625, 0.5), (0.25, 0.875), (1.5, -0.25), (-0.375, 1.25)] {
            let (r1, r3) = (r1.map(|x| one.of(x)), r3.map(|x| one.of(x)));
            let (c1, c3) = (one.of(c1), one.of(c3));
            let r = [r1.clone(), blend(&c1, &r1, &c3, &r3), r3];
            let k = c1.add(&c3).sub(&one);
            let short = gauss_gibbs_velocity(&r, &Triangle::new(&r), [&c1, &c3], &k);
            match (gibbs_velocity(&r), short) {
                (Ok(long), Ok(short)) => {
                    for (x, y) in long.iter().zip(&short) {
                        assert!(x.sub(y).below(400), "{} {}", x.hi(), y.hi());
                    }
                }
                (long, short) => assert!(long.is_err() && short.is_err()),
            }
        }
    }

    #[test]
    fn exact_zeros_need_no_more_than_double_double() {
        fn decided<const N: usize>(values: Result<[Dd; N], Stop<IodError>>) {
            let values = values.expect("decided without more bits");
            assert!(values.iter().all(|x| x.round().is_some()), "{values:?}");
        }
        let one = Dd::exact(1.0);
        let epoch = [
            [2_460_000.0, 0.0],
            [2_460_000.0, 0.007_812_5],
            [2_460_000.0, 0.015_625],
        ];
        let mirror = [
            [6_000.0, -4_000.0, 0.0],
            [7_200.0, 0.0, 0.0],
            [6_000.0, 4_000.0, 0.0],
        ];
        let still = still_axes(position_symmetry(&mirror));
        assert_eq!(still, [true, false, true]);
        assert!(has_equal_steps(&epoch));
        decided(gibbs_velocity(&exact3(&one, &mirror)).map(|v| with_zeros(v, still)));
        decided(Ok(with_zeros(hgibbs_state(&one, &mirror, &epoch), still)));
        let circle = [
            [5_000.0, 3_000.0, 0.0],
            [3_000.0, 5_000.0, 0.0],
            [-3_000.0, 5_000.0, 0.0],
        ];
        decided(gibbs_velocity(&exact3(&one, &circle)));

        // Sites and sights mirrored at the plane y = 0, and an observer on the pole.
        let sights = [
            Sightings {
                decl: [0.2, 0.1, 0.2],
                rtasc: [-0.25, 0.0, 0.25],
                epoch,
                site: [
                    [6_378.0, -40.0, 0.0],
                    [6_378.0, 0.0, 0.0],
                    [6_378.0, 40.0, 0.0],
                ],
            },
            Sightings {
                decl: [0.9, 1.0, 0.8],
                rtasc: [0.5, 0.6, 0.5],
                epoch,
                site: [[0.0, 0.0, 6_356.75]; 3],
            },
        ];
        for (sight, still) in sights.iter().zip([[true, false, true], [false; 3]]) {
            assert_eq!(sight.still_axes(), still);
            decided(gauss_state(&one, sight, still));
        }
    }

    #[test]
    fn mirrored_arcs_are_recognized_axis_by_axis() {
        let still_of = |a, b, c| still_axes(position_symmetry(&[a, b, c]));
        let (a, b) = ([1.0, -2.0, 3.0], [4.0, 0.0, 5.0]);
        assert_eq!(still_of(a, b, [1.0, 2.0, 3.0]), [true, false, true]);
        assert_eq!(still_of(a, b, [1.0, 2.5, 3.0]), [false; 3]);
        // A change of sign needs a middle position on the plane.
        assert_eq!(still_of(a, [4.0, 1.0, 5.0], [1.0, 2.0, 3.0]), [false; 3]);
        assert!(!has_equal_steps(&[
            [0.0, 0.0],
            [0.0, 1.0],
            [2.0, f64::EPSILON]
        ]));
    }

    #[test]
    fn fit_seed_is_close_to_the_herrick_gibbs_velocity() {
        let r1 = [3_419.855_64, 6_019.826_02, 2_784.600_22];
        let r2 = [2_935.911_95, 6_326.183_24, 2_660.595_84];
        let r3 = [2_434.952_02, 6_597.386_74, 2_521.523_11];
        let jd = [0.0, 76.48, 153.04].map(|t| 2_456_159.5 + t / SECONDS_PER_DAY);
        let seed = trust_region_seed_velocity(&r1, &r2, &r3, jd[0], jd[1], jd[2]).expect("seed");
        let (v2, ..) = hgibbs(&r1, &r2, &r3, jd[0], jd[1], jd[2]).expect("hgibbs");
        // The seed differs by the binary64 roundings of terms near 200 km/s.
        for (seed, v2) in seed.iter().zip(&v2) {
            assert!((seed - v2).abs() < 1.0e-13, "{seed} {v2}");
        }
        let above = [r1[0], r1[1], r1[2] + 2_000.0];
        assert_eq!(
            trust_region_seed_velocity(&above, &r2, &r3, jd[0], jd[1], jd[2]),
            Err(IodError::NotCoplanar)
        );
    }
}
