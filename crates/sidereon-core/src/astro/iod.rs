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
//!   radius method), solving the scaled eighth-degree polynomial with
//!   compensated double-double coefficients and bracketed Brent / Newton
//!   refinement (R. P. Brent, *Algorithms for Minimization without
//!   Derivatives*, 1973), then determining `v2` from the three reconstructed
//!   positions via [`gibbs`] (switching to [`hgibbs`] on short arcs).

use crate::astro::constants::time::SECONDS_PER_DAY;
use crate::astro::math::brent::brent_pq;
use core::f64::consts::PI;

/// EGM96 / JGM-3 geocentric gravitational parameter in km^3/s^2
/// (`3.986004415e14` m^3/s^2).
const EGM96_EARTH_GM_KM3_S2: f64 = 398_600.441_5;

/// Degrees-to-radians conversion factor (`pi / 180`).
const DEG_TO_RAD: f64 = PI / 180.0;

/// Coplanarity tolerance for [`gibbs`] and [`hgibbs`] (5 degrees).
const COPLANAR_THRESHOLD_RAD: f64 = 5.0 * DEG_TO_RAD;

/// Angular separation threshold below which [`gauss_angles`] switches from
/// [`gibbs`] to [`hgibbs`] for the middle-epoch velocity (`0.15` degrees).
///
/// In binary64, Gibbs velocity roundoff from position uncertainty scales as
/// `O(eps / theta^3)` whereas Herrick–Gibbs fifth-order truncation scales as
/// `O(theta^4 / 30)` (P. R. Escobal, *Methods of Orbit Determination*, 1965,
/// Herrick–Gibbs truncation error analysis). Balancing those terms on pure
/// double-precision positions gives `theta ~ 0.25–0.35 deg`; measured across
/// synthetic LEO, MEO, GEO, and HEO Gauss arcs, Herrick–Gibbs yields lower
/// velocity error below `~0.15 deg` while Gibbs reduces error by 2x–5x above.
const GAUSS_GIBBS_MIN_ANGLE_RAD: f64 = 0.15 * DEG_TO_RAD;

/// Upper bound on the larger inter-position angle when switching to
/// Herrick–Gibbs on an asymmetric short arc (`1.0` degree), ensuring the
/// fourth-order Taylor remainder stays negligible.
const GAUSS_HGIBBS_MAX_ANGLE_RAD: f64 = 1.0 * DEG_TO_RAD;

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
    assert!(EGM96_EARTH_GM_KM3_S2 >= MIN_GM_KM3_S2 && EGM96_EARTH_GM_KM3_S2 <= MAX_GM_KM3_S2);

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
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub(crate) fn v3_norm(v: [f64; 3]) -> f64 {
    libm::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

#[inline]
fn v3_unit(v: [f64; 3]) -> [f64; 3] {
    let n = v3_norm(v);
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Error-free TwoSum transformation: returns `(s, e)` with `s + e == a + b`
/// exactly.
#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Double-double scalar `(hi, lo)` representing `hi + lo` to ~106 bits using
/// Knuth TwoSum and portable `libm::fma` TwoProd.
#[derive(Clone, Copy)]
struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[inline]
    fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

#[inline]
fn dd_two_sum(a: f64, b: f64) -> Dd {
    let (hi, lo) = two_sum(a, b);
    Dd { hi, lo }
}

/// Exact error-free product `a * b = hi + lo` via portable `libm::fma`.
#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let hi = a * b;
    let lo = libm::fma(a, b, -hi);
    Dd { hi, lo }
}

#[inline]
fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = dd_two_sum(a.hi, b.hi);
    let t = dd_two_sum(a.lo, b.lo);
    let c = s.lo + t.hi;
    let v = dd_two_sum(s.hi, c);
    let w = t.lo + v.lo;
    dd_two_sum(v.hi, w)
}

#[inline]
fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, b.neg())
}

#[inline]
fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.hi, b.hi);
    let e = p.lo + libm::fma(a.hi, b.lo, a.lo * b.hi);
    dd_two_sum(p.hi, e)
}

#[inline]
fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    let p = two_prod(a.hi, b);
    let e = libm::fma(a.lo, b, p.lo);
    dd_two_sum(p.hi, e)
}

#[inline]
fn dd_div(a: Dd, b: Dd) -> Dd {
    let q1 = a.hi / b.hi;
    let r = dd_sub(a, dd_mul_f64(b, q1));
    let q2 = r.hi / b.hi;
    let r2 = dd_sub(r, dd_mul_f64(b, q2));
    let q3 = r2.hi / b.hi;
    let s = dd_two_sum(q1, q2);
    dd_add(s, Dd::from_f64(q3))
}

#[inline]
fn dd_sqrt(a: Dd) -> Dd {
    if a.hi <= 0.0 {
        return Dd::ZERO;
    }
    let x = libm::sqrt(a.hi);
    let rem = dd_sub(a, two_prod(x, x));
    let dx = (rem.hi + rem.lo) / (2.0 * x);
    dd_two_sum(x, dx)
}

#[inline]
fn dd_v3_dot(a: [Dd; 3], b: [Dd; 3]) -> Dd {
    dd_add(
        dd_add(dd_mul(a[0], b[0]), dd_mul(a[1], b[1])),
        dd_mul(a[2], b[2]),
    )
}

#[inline]
fn dd_v3_norm_sq(v: [Dd; 3]) -> Dd {
    dd_v3_dot(v, v)
}

#[inline]
fn dd_v3_norm(v: [Dd; 3]) -> Dd {
    dd_sqrt(dd_v3_norm_sq(v))
}

#[inline]
fn dd_v3_cross(a: [Dd; 3], b: [Dd; 3]) -> [Dd; 3] {
    [
        dd_sub(dd_mul(a[1], b[2]), dd_mul(a[2], b[1])),
        dd_sub(dd_mul(a[2], b[0]), dd_mul(a[0], b[2])),
        dd_sub(dd_mul(a[0], b[1]), dd_mul(a[1], b[0])),
    ]
}

/// Compensated two-term linear combination `a1 * b1 + a2 * b2` via error-free
/// products and double-double summation.
#[inline]
pub(crate) fn sum_prod2(a1: f64, b1: f64, a2: f64, b2: f64) -> f64 {
    dd_add(two_prod(a1, b1), two_prod(a2, b2)).hi
}

/// Compensated 3D dot product `a · b`.
#[inline]
pub(crate) fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    dd_add(
        dd_add(two_prod(a[0], b[0]), two_prod(a[1], b[1])),
        two_prod(a[2], b[2]),
    )
    .hi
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

/// Angle between two nonzero vectors in `[0, pi]` via `atan2(|a × b|, a · b)`.
#[inline]
fn v3_angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    libm::atan2(v3_norm(v3_cross(a, b)), v3_dot(a, b))
}

/// Compute `(theta12_rad, theta23_rad, copa_rad)` and verify coplanarity
/// against `coplanar_threshold_rad`.
///
/// The coplanarity angle is `asin(u_r1 · u_{23})` where `u_{23}` is the unit
/// normal along `r2 × r3`. Directions `r2` and `r3` closer than
/// [`SAME_DIRECTION_RAD`] count as collinear.
fn check_coplanarity_and_angles(
    r1: [f64; 3],
    r2: [f64; 3],
    r3: [f64; 3],
    coplanar_threshold_rad: f64,
) -> Result<(f64, f64, f64), IodError> {
    let n2 = v3_norm(r2);
    let n3 = v3_norm(r3);
    let z23 = v3_cross(r2, r3);
    let z23_norm = v3_norm(z23);
    if !z23_norm.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if z23_norm < SAME_DIRECTION_RAD * n2 * n3 {
        return Err(IodError::CollinearVectors);
    }
    let u1 = v3_unit(r1);
    let u_z23 = [z23[0] / z23_norm, z23[1] / z23_norm, z23[2] / z23_norm];
    let copa = libm::asin(v3_dot(u1, u_z23).clamp(-1.0, 1.0));
    if !copa.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if copa.abs() > coplanar_threshold_rad {
        return Err(IodError::NotCoplanar);
    }
    let theta12 = v3_angle(r1, r2);
    let theta23 = v3_angle(r2, r3);
    if !theta12.is_finite() || !theta23.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    Ok((theta12, theta23, copa))
}

#[inline]
fn pow3(x: f64) -> f64 {
    x * x * x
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
/// Evaluated in double-double arithmetic so large radius ratios, near-same-ray
/// triplets, and near-straight-line geometries preserve accuracy and reject
/// impossible conics (`D · N <= 0`) without cross-product cancellation.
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
    check_input_range(&[*r1, *r2, *r3], false, &[], &[], false, &[])
        .map_err(map_iod_range_error)?;
    let r1 = flush_tiny_components(*r1);
    let r2 = flush_tiny_components(*r2);
    let r3 = flush_tiny_components(*r3);
    gibbs_core_dd(
        r1.map(Dd::from_f64),
        r2.map(Dd::from_f64),
        r3.map(Dd::from_f64),
    )
}

/// Core double-double Gibbs evaluation after caller-side range validation.
fn gibbs_core_dd(
    r1d: [Dd; 3],
    r2d: [Dd; 3],
    r3d: [Dd; 3],
) -> Result<([f64; 3], f64, f64, f64), IodError> {
    let r1 = [r1d[0].hi, r1d[1].hi, r1d[2].hi];
    let r2 = [r2d[0].hi, r2d[1].hi, r2d[2].hi];
    let r3 = [r3d[0].hi, r3d[1].hi, r3d[2].hi];
    if !all_finite3(&r1) || !all_finite3(&r2) || !all_finite3(&r3) {
        return Err(IodError::NonFiniteValue);
    }
    let n1 = dd_v3_norm(r1d);
    let n2 = dd_v3_norm(r2d);
    let n3 = dd_v3_norm(r3d);
    if !n1.hi.is_finite() || !n2.hi.is_finite() || !n3.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if n1.hi == 0.0 || n2.hi == 0.0 || n3.hi == 0.0 {
        return Err(IodError::ZeroVector);
    }

    let (theta12, theta23, copa) =
        check_coplanarity_and_angles(r1, r2, r3, COPLANAR_THRESHOLD_RAD)?;

    // Reject pairs closer than SAME_DIRECTION_RAD on the same ray from the
    // focus (exact N = 0, so no conic with focus at the origin passes through
    // the triplet). Opposite rays (180 degrees apart) remain valid conics.
    let same_ray = |a: [f64; 3], na: f64, b: [f64; 3], nb: f64| -> bool {
        v3_dot(a, b) >= 0.0 && v3_norm(v3_cross(a, b)) < SAME_DIRECTION_RAD * na * nb
    };
    if same_ray(r1, n1.hi, r2, n2.hi) || same_ray(r3, n3.hi, r1, n1.hi) {
        return Err(IodError::OrbitNotPossible);
    }

    // Choose the cyclic permutation (p0, p1, p2) whose anchor p0 has the
    // smallest norm so D = (p1 - p0) × (p2 - p0) avoids cross-product
    // cancellation across large radius ratios and near-straight-line triplets.
    let (p0, p1, p2) = if n1.hi <= n2.hi && n1.hi <= n3.hi {
        (r1d, r2d, r3d)
    } else if n2.hi <= n3.hi {
        (r2d, r3d, r1d)
    } else {
        (r3d, r1d, r2d)
    };
    let u = [
        dd_sub(p1[0], p0[0]),
        dd_sub(p1[1], p0[1]),
        dd_sub(p1[2], p0[2]),
    ];
    let v = [
        dd_sub(p2[0], p0[0]),
        dd_sub(p2[1], p0[1]),
        dd_sub(p2[2], p0[2]),
    ];
    let d = dd_v3_cross(u, v);

    let c12 = dd_v3_cross(r1d, r2d);
    let c23 = dd_v3_cross(r2d, r3d);
    let c31 = dd_v3_cross(r3d, r1d);
    let n = [
        dd_add(
            dd_add(dd_mul(n1, c23[0]), dd_mul(n2, c31[0])),
            dd_mul(n3, c12[0]),
        ),
        dd_add(
            dd_add(dd_mul(n1, c23[1]), dd_mul(n2, c31[1])),
            dd_mul(n3, c12[1]),
        ),
        dd_add(
            dd_add(dd_mul(n1, c23[2]), dd_mul(n2, c31[2])),
            dd_mul(n3, c12[2]),
        ),
    ];

    let d_norm = dd_v3_norm(d);
    let n_norm = dd_v3_norm(n);
    if !d_norm.hi.is_finite() || !n_norm.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if d_norm.hi == 0.0 || n_norm.hi == 0.0 {
        return Err(IodError::OrbitNotPossible);
    }

    // On every conic with semi-latus rectum p > 0, N = p D, so D · N > 0.
    if dd_v3_dot(d, n).hi <= 0.0 {
        return Err(IodError::OrbitNotPossible);
    }

    let n2_m_n3 = dd_sub(n2, n3);
    let n3_m_n1 = dd_sub(n3, n1);
    let n1_m_n2 = dd_sub(n1, n2);
    let s = [
        dd_add(
            dd_add(dd_mul(r1d[0], n2_m_n3), dd_mul(r2d[0], n3_m_n1)),
            dd_mul(r3d[0], n1_m_n2),
        ),
        dd_add(
            dd_add(dd_mul(r1d[1], n2_m_n3), dd_mul(r2d[1], n3_m_n1)),
            dd_mul(r3d[1], n1_m_n2),
        ),
        dd_add(
            dd_add(dd_mul(r1d[2], n2_m_n3), dd_mul(r2d[2], n3_m_n1)),
            dd_mul(r3d[2], n1_m_n2),
        ),
    ];

    let b = dd_v3_cross(d, r2d);
    let nd = dd_mul(n_norm, d_norm);
    if !nd.hi.is_normal() {
        return Err(IodError::OrbitNotPossible);
    }
    let l = dd_sqrt(dd_div(Dd::from_f64(EGM96_EARTH_GM_KM3_S2), nd));
    if !l.hi.is_finite() {
        return Err(IodError::OrbitNotPossible);
    }
    let v2 = [
        dd_mul(l, dd_add(dd_div(b[0], n2), s[0])).hi,
        dd_mul(l, dd_add(dd_div(b[1], n2), s[1])).hi,
        dd_mul(l, dd_add(dd_div(b[2], n2), s[2])).hi,
    ];
    if !all_finite3(&v2) {
        return Err(IodError::NonFiniteValue);
    }
    Ok((v2, theta12, theta23, copa))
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
/// `dt31 = (jd3 - jd1) * 86400`.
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
    if !jd1.is_finite() || !jd2.is_finite() || !jd3.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    let dt32 = (jd3 - jd2) * SECONDS_PER_DAY;
    let dt31 = (jd3 - jd1) * SECONDS_PER_DAY;
    let dt21 = (jd2 - jd1) * SECONDS_PER_DAY;
    check_input_range(
        &[*r1, *r2, *r3],
        false,
        &[],
        &[dt21, dt32, dt31],
        false,
        &[],
    )
    .map_err(map_iod_range_error)?;

    let r1 = flush_tiny_components(*r1);
    let r2 = flush_tiny_components(*r2);
    let r3 = flush_tiny_components(*r3);
    let (theta12, theta23, copa) =
        check_coplanarity_and_angles(r1, r2, r3, COPLANAR_THRESHOLD_RAD)?;
    let v2 = hgibbs_from_dts(r1, r2, r3, dt21, dt32, dt31)?;
    Ok((v2, theta12, theta23, copa))
}

/// Core Herrick–Gibbs velocity evaluation from precomputed second intervals
/// `(dt21, dt32, dt31)`.
fn hgibbs_from_dts(
    r1: [f64; 3],
    r2: [f64; 3],
    r3: [f64; 3],
    dt21: f64,
    dt32: f64,
    dt31: f64,
) -> Result<[f64; 3], IodError> {
    if !dt21.is_finite() || !dt32.is_finite() || !dt31.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if dt21 == 0.0 || dt32 == 0.0 || dt31 == 0.0 {
        return Err(IodError::InvalidTimeGeometry);
    }

    let r1_norm = v3_norm(r1);
    let r2_norm = v3_norm(r2);
    let r3_norm = v3_norm(r3);
    if !r1_norm.is_finite() || !r2_norm.is_finite() || !r3_norm.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if r1_norm == 0.0 || r2_norm == 0.0 || r3_norm == 0.0 {
        return Err(IodError::ZeroVector);
    }

    let p21_31 = dt21 * dt31;
    let p21_32 = dt21 * dt32;
    let p32_31 = dt32 * dt31;
    let r1_cubed = pow3(r1_norm);
    let r2_cubed = pow3(r2_norm);
    let r3_cubed = pow3(r3_norm);
    if !p21_31.is_normal()
        || !p21_32.is_normal()
        || !p32_31.is_normal()
        || !r1_cubed.is_normal()
        || !r2_cubed.is_normal()
        || !r3_cubed.is_normal()
    {
        return Err(IodError::NonFiniteValue);
    }

    let mu_12 = EGM96_EARTH_GM_KM3_S2 / 12.0;
    let term1 = -dt32 * (1.0 / p21_31 + mu_12 / r1_cubed);
    let term2 = (dt32 - dt21) * (1.0 / p21_32 + mu_12 / r2_cubed);
    let term3 = dt21 * (1.0 / p32_31 + mu_12 / r3_cubed);
    let v2 = v3_add(
        v3_add(v3_scale(r1, term1), v3_scale(r2, term2)),
        v3_scale(r3, term3),
    );
    if !all_finite3(&v2) {
        return Err(IodError::NonFiniteValue);
    }
    Ok(v2)
}

/// Internal Herrick–Gibbs velocity seed for orbit-fit initialization.
pub(crate) fn trust_region_seed_velocity(
    r1: &[f64; 3],
    r2: &[f64; 3],
    r3: &[f64; 3],
    jd1: f64,
    jd2: f64,
    jd3: f64,
) -> Result<[f64; 3], IodError> {
    hgibbs(r1, r2, r3, jd1, jd2, jd3).map(|(v2, _, _, _)| v2)
}

/// Exact split Julian-date difference `((jd_a - jd_b) + (jdf_a - jdf_b)) * 86400`
/// in double-double arithmetic.
#[inline]
fn split_jd_diff_s(jd_a: f64, jdf_a: f64, jd_b: f64, jdf_b: f64) -> Dd {
    let d_jd = dd_two_sum(jd_a, -jd_b);
    let d_jdf = dd_two_sum(jdf_a, -jdf_b);
    dd_mul_f64(dd_add(d_jd, d_jdf), SECONDS_PER_DAY)
}

/// Polish a bracketed root of `eval_f` in double-double using safeguarded
/// Newton iterations with bracket bisection fallback.
fn polish_root_dd(
    u0: Dd,
    mut lo: Dd,
    mut hi: Dd,
    eval_f: impl Fn(Dd) -> Dd,
    eval_df: impl Fn(Dd) -> Dd,
) -> Dd {
    // If `u0` came from binary64 Brent, try tightening `[lo, hi]` to a few ULPs
    // around `u0` so any bisection fallback stays near the root.
    let pad = (16.0 * f64::EPSILON * u0.hi.abs()).max(16.0 * f64::EPSILON);
    let cand_lo = dd_sub(u0, Dd::from_f64(pad));
    let cand_hi = dd_add(u0, Dd::from_f64(pad));
    if dd_sub(cand_lo, lo).hi > 0.0 && dd_sub(hi, cand_hi).hi > 0.0 {
        let f_cl = eval_f(cand_lo);
        let f_ch = eval_f(cand_hi);
        if (f_cl.hi <= 0.0 && f_ch.hi >= 0.0) || (f_cl.hi >= 0.0 && f_ch.hi <= 0.0) {
            lo = cand_lo;
            hi = cand_hi;
        }
    }

    let mut flo = eval_f(lo);
    let mut u = u0;
    let mut fu = eval_f(u);
    let mut best_u = u;
    let mut best_abs_f = fu.hi.abs();

    for _ in 0..32 {
        if fu.hi == 0.0 && fu.lo == 0.0 {
            return u;
        }
        if (flo.hi < 0.0) == (fu.hi < 0.0) {
            lo = u;
            flo = fu;
        } else {
            hi = u;
        }
        let dfu = eval_df(u);
        let tol = 1.0e-30 * u.hi.abs().max(1.0);
        let mut next = if dfu.hi != 0.0 && dfu.hi.is_finite() {
            let delta = dd_div(fu, dfu);
            if delta.hi.abs() <= tol {
                return best_u;
            }
            dd_sub(u, delta)
        } else {
            dd_mul_f64(dd_add(lo, hi), 0.5)
        };
        let d_lo = dd_sub(next, lo);
        let d_hi = dd_sub(hi, next);
        if !(d_lo.hi > 0.0 && d_hi.hi > 0.0) {
            if dd_sub(hi, lo).hi <= tol {
                return best_u;
            }
            next = dd_mul_f64(dd_add(lo, hi), 0.5);
        }
        let step = dd_sub(next, u);
        u = next;
        fu = eval_f(u);
        if fu.hi.abs() < best_abs_f {
            best_abs_f = fu.hi.abs();
            best_u = u;
        }
        if step.hi.abs() <= tol {
            break;
        }
    }
    best_u
}

/// Solve the eighth-degree Gauss radius polynomial
/// `P(r) = r^8 - |w|^2 r^6 - 2 mu d2 (w · L2) r^3 - (mu d2)^2 = 0`
/// for its largest positive real root in double-double arithmetic, where
/// `w = d1 L2 + R2` and `|L2| = 1`.
///
/// With `scale = max(|w|, (mu |d2|)^(1/4))` and `r = scale * u`, the scaled
/// polynomial `p(u) = u^8 + a6 u^6 + a3 u^3 + a0` satisfies `a6 in [-1, 0]`,
/// `a0 in [-1, 0]`, `|a3| <= 2`, and `p(2) >= 175 > 0`, with every largest
/// positive root in `(0.4, 1.65)`. Because `q(u) = p'(u) / u^2 = 8 u^5 + 6 a6 u^3 + 3 a3`
/// has at most one positive local minimum at `u_min_q = sqrt(-9 a6 / 20)`, the
/// largest positive root of `p(u)` is uniquely bracketed, found by Brent's
/// `p / q` solver (R. P. Brent, *Algorithms for Minimization without
/// Derivatives*, 1973), and polished in double-double.
fn solve_gauss_poly_dd(w_sq: Dd, w_dot_l2: Dd, d2: Dd, mu: Dd) -> Result<Dd, IodError> {
    let w_norm = dd_sqrt(w_sq);
    let mu_d2 = dd_mul(mu, d2);
    if !w_norm.hi.is_finite() || !mu_d2.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if mu_d2.hi == 0.0 && mu_d2.lo == 0.0 {
        return if w_norm.hi > 0.0 {
            Ok(w_norm)
        } else {
            Err(IodError::NoPositiveRoot)
        };
    }

    let s1 = w_norm.hi;
    let s2 = libm::sqrt(libm::sqrt(mu_d2.hi.abs()));
    let scale_f = s1.max(s2);
    if !(scale_f > 0.0 && scale_f.is_finite()) {
        return Err(IodError::NoPositiveRoot);
    }

    let scale_dd = Dd::from_f64(scale_f);
    let s2_dd = two_prod(scale_f, scale_f);
    let s4_dd = dd_mul(s2_dd, s2_dd);
    let m_s = dd_div(mu_d2, s4_dd);
    let a6 = dd_div(w_sq, s2_dd).neg();
    let a3 = dd_mul_f64(dd_mul(dd_div(w_dot_l2, scale_dd), m_s), -2.0);
    let a0 = dd_mul(m_s, m_s).neg();
    if !a6.hi.is_finite() || !a3.hi.is_finite() || !a0.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }

    let eval_p = |u: Dd| -> Dd {
        let u2 = dd_mul(u, u);
        let u3 = dd_mul(u2, u);
        let u6 = dd_mul(u3, u3);
        let u8 = dd_mul(u6, u2);
        dd_add(dd_add(u8, dd_mul(a6, u6)), dd_add(dd_mul(a3, u3), a0))
    };
    let eval_dp = |u: Dd| -> Dd {
        let u2 = dd_mul(u, u);
        let u5 = dd_mul(dd_mul(u2, u2), u);
        let u7 = dd_mul(u5, u2);
        dd_add(
            dd_add(dd_mul_f64(u7, 8.0), dd_mul_f64(dd_mul(a6, u5), 6.0)),
            dd_mul_f64(dd_mul(a3, u2), 3.0),
        )
    };
    let eval_q = |u: Dd| -> Dd {
        let u2 = dd_mul(u, u);
        let u3 = dd_mul(u2, u);
        let u5 = dd_mul(u3, u2);
        dd_add(
            dd_add(dd_mul_f64(u5, 8.0), dd_mul_f64(dd_mul(a6, u3), 6.0)),
            dd_mul_f64(a3, 3.0),
        )
    };
    let eval_dq = |u: Dd| -> Dd {
        let u2 = dd_mul(u, u);
        let u4 = dd_mul(u2, u2);
        dd_add(dd_mul_f64(u4, 40.0), dd_mul_f64(dd_mul(a6, u2), 18.0))
    };

    let solve_monotone_dd = |lo_dd: Dd,
                             hi_dd: Dd,
                             eval_f: &dyn Fn(Dd) -> Dd,
                             eval_df: &dyn Fn(Dd) -> Dd|
     -> Result<Dd, IodError> {
        let lo_f = lo_dd.hi;
        let hi_f = hi_dd.hi;
        if eval_f(Dd::from_f64(lo_f)).hi <= 0.0 && eval_f(Dd::from_f64(hi_f)).hi >= 0.0 {
            let root_f = brent_pq(
                |x| eval_f(Dd::from_f64(x)).hi,
                lo_f,
                hi_f,
                0.0,
                2.0 * f64::EPSILON,
                128,
            )
            .ok_or(IodError::RootSolveFailed)?;
            return Ok(polish_root_dd(
                Dd::from_f64(root_f),
                lo_dd,
                hi_dd,
                eval_f,
                eval_df,
            ));
        }
        // Double-double lower endpoint sits within < 1 ULP of a local minimum
        // where f(lo_dd) < 0 while f(lo_dd.hi) > 0: check adjacent binary64.
        let right_f = if lo_dd.lo > 0.0 { lo_f.next_up() } else { lo_f };
        if eval_f(Dd::from_f64(right_f)).hi <= 0.0 && right_f < hi_f {
            let root_f = brent_pq(
                |x| eval_f(Dd::from_f64(x)).hi,
                right_f,
                hi_f,
                0.0,
                2.0 * f64::EPSILON,
                128,
            )
            .ok_or(IodError::RootSolveFailed)?;
            return Ok(polish_root_dd(
                Dd::from_f64(root_f),
                lo_dd,
                hi_dd,
                eval_f,
                eval_df,
            ));
        }
        let tight_hi = Dd::from_f64(right_f);
        let mid = dd_mul_f64(dd_add(lo_dd, tight_hi), 0.5);
        Ok(polish_root_dd(mid, lo_dd, tight_hi, eval_f, eval_df))
    };

    let upper_dd = Dd::from_f64(2.0);
    let u_sol = if a6.hi < 0.0 {
        let u_min_q = dd_sqrt(dd_mul_f64(a6, -9.0 / 20.0));
        if eval_q(u_min_q).hi < 0.0 {
            let u_r = solve_monotone_dd(u_min_q, upper_dd, &eval_q, &eval_dq)?;
            let p_ur = eval_p(u_r);
            if p_ur.hi == 0.0 && p_ur.lo == 0.0 {
                u_r
            } else if p_ur.hi < 0.0 {
                solve_monotone_dd(u_r, upper_dd, &eval_p, &eval_dp)?
            } else {
                // p(u) > 0 for all u >= u_min_q; unique positive root lies in (0, u_min_q).
                solve_monotone_dd(Dd::ZERO, u_min_q, &eval_p, &eval_dp)?
            }
        } else {
            // q(u) >= 0 everywhere on (0, inf); p(u) increases strictly on (0, 2].
            solve_monotone_dd(Dd::ZERO, upper_dd, &eval_p, &eval_dp)?
        }
    } else {
        solve_monotone_dd(Dd::ZERO, upper_dd, &eval_p, &eval_dp)?
    };

    let r2_root = dd_mul_f64(u_sol, scale_f);
    if r2_root.hi.is_finite() && r2_root.hi > 0.0 {
        Ok(r2_root)
    } else {
        Err(IodError::NonFiniteValue)
    }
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
/// 3. Form `L^-1` via the 3x3 cross-product cofactors and `M = L^-1 R` in
///    double-double arithmetic.
/// 4. Evaluate `w = d1 L_2 + R_2` in double-double arithmetic and solve the
///    cancellation-free eighth-degree Gauss polynomial
///    `r2^8 - |w|^2 r2^6 - 2 mu d2 (w · L_2) r2^3 - (mu d2)^2 = 0`
///    for its largest positive real root via scaled bracketing, Brent's `p / q`
///    method (R. P. Brent, *Algorithms for Minimization without Derivatives*,
///    1973), and double-double Newton polishing.
/// 5. Reconstruct the slant ranges `rho_1, rho_2, rho_3` and three geocentric
///    positions `r_i = rho_i L_i + R_i`, then determine `v2` via [`gibbs`]
///    (switching to [`hgibbs`] on short arcs below `0.15` degrees or when
///    gravitational curvature falls below binary64 resolution).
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
/// Inputs outside these bounds return a typed [`IodError`].
pub fn gauss_angles(
    decl: &[f64; 3],
    rtasc: &[f64; 3],
    jd: &[f64; 3],
    jdf: &[f64; 3],
    rseci: &[[f64; 3]; 3],
) -> Result<([f64; 3], [f64; 3]), IodError> {
    if !all_finite3(jd) || !all_finite3(jdf) {
        return Err(IodError::NonFiniteValue);
    }

    let tau1 = split_jd_diff_s(jd[0], jdf[0], jd[1], jdf[1]);
    let tau3 = split_jd_diff_s(jd[2], jdf[2], jd[1], jdf[1]);
    let tau = split_jd_diff_s(jd[2], jdf[2], jd[0], jdf[0]);
    check_input_range(
        rseci,
        true,
        &[],
        &[tau1.hi, tau3.hi, tau.hi],
        false,
        &[decl[0], decl[1], decl[2], rtasc[0], rtasc[1], rtasc[2]],
    )
    .map_err(map_iod_range_error)?;

    let decl = [
        flush_tiny_angle(decl[0]),
        flush_tiny_angle(decl[1]),
        flush_tiny_angle(decl[2]),
    ];
    let rtasc = [
        flush_tiny_angle(rtasc[0]),
        flush_tiny_angle(rtasc[1]),
        flush_tiny_angle(rtasc[2]),
    ];
    let rseci = [
        flush_tiny_components(rseci[0]),
        flush_tiny_components(rseci[1]),
        flush_tiny_components(rseci[2]),
    ];

    // First-order Lagrange ratios in factored cancellation-free form:
    //   tau^2 - tau3^2 = (-tau1)(tau + tau3),
    //   tau^2 - tau1^2 = tau3(tau - tau1).
    let a1 = dd_div(tau3, tau);
    let a3 = dd_div(tau1.neg(), tau);
    let neg_tau1_tau3 = dd_mul(tau1.neg(), tau3);
    let six_tau = dd_mul_f64(tau, 6.0);
    let a1u = dd_div(dd_mul(neg_tau1_tau3, dd_add(tau, tau3)), six_tau);
    let a3u = dd_div(dd_mul(neg_tau1_tau3, dd_sub(tau, tau1)), six_tau);
    if !a1.hi.is_finite() || !a3.hi.is_finite() || !a1u.hi.is_finite() || !a3u.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }

    // Normalized unit line-of-sight vectors in double-double so |L_i| = 1 to ~106 bits.
    let mut los = [[Dd::ZERO; 3]; 3];
    for i in 0..3 {
        let sin_d = libm::sin(decl[i]);
        let cos_d = libm::cos(decl[i]);
        let sin_a = libm::sin(rtasc[i]);
        let cos_a = libm::cos(rtasc[i]);
        let raw = [
            two_prod(cos_d, cos_a),
            two_prod(cos_d, sin_a),
            Dd::from_f64(sin_d),
        ];
        let n = dd_v3_norm(raw);
        los[i] = [dd_div(raw[0], n), dd_div(raw[1], n), dd_div(raw[2], n)];
    }

    // Cofactor inversion of L = [L_1 | L_2 | L_3] and M = L^-1 R in double-double.
    let p = [
        dd_v3_cross(los[1], los[2]),
        dd_v3_cross(los[2], los[0]),
        dd_v3_cross(los[0], los[1]),
    ];
    let p_norms = [
        dd_v3_norm(p[0]).hi,
        dd_v3_norm(p[1]).hi,
        dd_v3_norm(p[2]).hi,
    ];
    let p_min = p_norms[0].min(p_norms[1]).min(p_norms[2]);
    let p_max = p_norms[0].max(p_norms[1]).max(p_norms[2]);
    let d0 = dd_v3_dot(los[0], p[0]);
    if !d0.hi.is_finite() || !p_max.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if p_min < SAME_DIRECTION_RAD || d0.hi.abs() < LOS_SINGULARITY_THRESHOLD * p_max {
        return Err(IodError::DeterminantTooSmall);
    }

    let mut m_mat = [[Dd::ZERO; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let rj = rseci[j].map(Dd::from_f64);
            m_mat[i][j] = dd_div(dd_v3_dot(p[i], rj), d0);
        }
    }

    // Cancellation-free Gauss polynomial formulation via w = d1 L_2 + R_2:
    //   r2 = w + (d2 u) L_2  =>  r2^2 = |w|^2 + 2 (w · L_2) (d2 u) + (d2 u)^2.
    let d1 = dd_sub(
        dd_add(dd_mul(m_mat[1][0], a1), dd_mul(m_mat[1][2], a3)),
        m_mat[1][1],
    );
    let d2 = dd_add(dd_mul(m_mat[1][0], a1u), dd_mul(m_mat[1][2], a3u));
    if !d1.hi.is_finite() || !d2.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    let w = [
        dd_add(dd_mul(d1, los[1][0]), Dd::from_f64(rseci[1][0])),
        dd_add(dd_mul(d1, los[1][1]), Dd::from_f64(rseci[1][1])),
        dd_add(dd_mul(d1, los[1][2]), Dd::from_f64(rseci[1][2])),
    ];
    let w_sq = dd_v3_norm_sq(w);
    let w_dot_l2 = dd_v3_dot(w, los[1]);

    let mu_dd = Dd::from_f64(EGM96_EARTH_GM_KM3_S2);
    let r2_root = solve_gauss_poly_dd(w_sq, w_dot_l2, d2, mu_dd)?;

    // Reconstruct slant ranges and the three geocentric positions in double-double.
    let r2_cubed = dd_mul(dd_mul(r2_root, r2_root), r2_root);
    if !r2_cubed.hi.is_normal() {
        return Err(IodError::NonFiniteValue);
    }
    let u = dd_div(mu_dd, r2_cubed);
    let c1 = dd_add(a1, dd_mul(a1u, u));
    let c3 = dd_add(a3, dd_mul(a3u, u));
    if !c1.hi.is_finite() || !c3.hi.is_finite() {
        return Err(IodError::NonFiniteValue);
    }
    if c1.hi == 0.0 || c3.hi == 0.0 {
        return Err(IodError::InvalidTimeGeometry);
    }

    let mut rhs = [Dd::ZERO; 3];
    for i in 0..3 {
        rhs[i] = dd_sub(
            m_mat[i][1],
            dd_add(dd_mul(m_mat[i][0], c1), dd_mul(m_mat[i][2], c3)),
        );
    }
    let rho = [dd_div(rhs[0], c1), rhs[1].neg(), dd_div(rhs[2], c3)];

    let mut pos_dd = [[Dd::ZERO; 3]; 3];
    let mut pos = [[0.0; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            pos_dd[i][k] = dd_add(dd_mul(rho[i], los[i][k]), Dd::from_f64(rseci[i][k]));
            pos[i][k] = pos_dd[i][k].hi;
        }
    }
    if !all_finite3(&pos[1]) {
        return Err(IodError::NonFiniteValue);
    }
    if max_abs3(&pos[1]) == 0.0 {
        return Err(IodError::ZeroVector);
    }
    let r2_vec = pos[1];

    // Middle-epoch velocity from the three Gauss positions via Gibbs
    // (J. W. Gibbs, On the Determination of Elliptic Orbits from Three
    // Complete Observations, 1889; P. R. Escobal, Methods of Orbit
    // Determination, 1965; R. R. Bate, D. D. Mueller, and J. E. White,
    // Fundamentals of Astrodynamics, 1971), switching to Herrick–Gibbs
    // (S. Herrick, Astrodynamics, 1971; P. R. Escobal, Methods of Orbit
    // Determination, 1965) on short arcs below GAUSS_GIBBS_MIN_ANGLE_RAD
    // (0.15 deg) or when the net dimensionless gravitational curvature
    // `|1 - c1 - c3| = |0.5 * tau1 * tau3 * u|` drops below
    // `1e-10 * (1 + |c1| + |c3|)` (where `D = (1 - c1 - c3)(r3 x r1)` loses
    // precision while Herrick–Gibbs remains well-conditioned).
    let net_curv = (0.5 * tau1.hi * tau3.hi).abs() * u.hi;
    let c_scale = 1.0 + c1.hi.abs() + c3.hi.abs();
    let use_hgibbs =
        net_curv < 1.0e-10 * c_scale || max_abs3(&pos[0]) == 0.0 || max_abs3(&pos[2]) == 0.0 || {
            let theta12 = v3_angle(pos[0], pos[1]);
            let theta23 = v3_angle(pos[1], pos[2]);
            let theta31 = v3_angle(pos[2], pos[0]);
            let min_theta = theta12.min(theta23).min(theta31);
            let max_theta = theta12.max(theta23).max(theta31);
            min_theta < GAUSS_GIBBS_MIN_ANGLE_RAD && max_theta < GAUSS_HGIBBS_MAX_ANGLE_RAD
        };
    // Gibbs assumes forward progression r1 -> r2 -> r3; any odd permutation of
    // chronological order ((-tau1) * tau3 * tau < 0) reverses D, B, and S,
    // negating the velocity at r2.
    let odd_perm = ((-tau1.hi) < 0.0) ^ (tau3.hi < 0.0) ^ (tau.hi < 0.0);
    let v2_vec = if use_hgibbs {
        hgibbs_from_dts(pos[0], pos[1], pos[2], -tau1.hi, tau3.hi, tau.hi)?
    } else {
        match gibbs_core_dd(pos_dd[0], pos_dd[1], pos_dd[2]) {
            Ok((v2, _, _, _)) => {
                if odd_perm {
                    [-v2[0], -v2[1], -v2[2]]
                } else {
                    v2
                }
            }
            Err(_) => hgibbs_from_dts(pos[0], pos[1], pos[2], -tau1.hi, tau3.hi, tau.hi)?,
        }
    };
    if !all_finite3(&v2_vec) {
        return Err(IodError::NonFiniteValue);
    }

    Ok((r2_vec, v2_vec))
}
