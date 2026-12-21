//! Anomaly conversions and analytic two-body propagation for classical elements.
//!
//! The scalar conversion functions share one interface across all conic regimes.
//! The middle anomaly is eccentric anomaly `E` for elliptic orbits (`0 <= e < 1`),
//! Barker's parabolic anomaly `D = tan(nu/2)` on the parabolic boundary
//! (`|e - 1| < PARABOLIC_ECC_TOL`), and hyperbolic anomaly `H` for hyperbolic
//! orbits (`e > 1`).
//!
//! Equations follow published astrodynamics formulations evaluated with
//! portable `libm` and double-word arithmetic (Dekker, "A Floating-Point
//! Technique for Extending the Available Precision", 1971; Shewchuk, "Adaptive
//! Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates",
//! 1997) wherever cancellation or range reduction occurs:
//!
//! - Elliptic Kepler equation and anomaly conversions: Odell & Gooding,
//!   "Procedures for Solving Kepler's Equation" (1986) for the rational starter
//!   and Halley iteration; Battin, "An Introduction to the Mathematics and
//!   Methods of Astrodynamics" (1999) and Montenbruck & Gill, "Satellite
//!   Orbits" (2000) for Kepler's equation and the half-angle true/eccentric
//!   anomaly identity.
//! - Parabolic Barker equation: Battin (1999) and Montenbruck & Gill (2000) for
//!   Barker's cubic relation between parabolic mean anomaly and `D = tan(nu/2)`
//!   and its hyperbolic Cardano inversion.
//! - Hyperbolic Kepler equation and anomaly conversions: Gooding & Odell,
//!   "The Hyperbolic Kepler Equation (and the Trigonometric Equation Combined)"
//!   (1988) for the `sinh(H)`-form starter; Battin (1999) and Danby,
//!   "Fundamentals of Celestial Mechanics" (1988) for the hyperbolic Kepler
//!   equation and the half-angle identity.
//!
//! # Supported input range
//!
//! The anomaly, classical-element, and equinoctial conversions share one input
//! range, named by the constants below and checked at the entry of every
//! function. Inside it no intermediate of the formulas leaves the range of a
//! double; outside it a function refuses with its existing typed error.
//!
//! - Lengths `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), speeds
//!   `MIN_SPEED..=MAX_SPEED` (`1e-9..=1e9` km/s), time differences zero or
//!   `MIN_TIME..=MAX_TIME` (`1e-9..=1e15` s), and gravitational parameters
//!   `MIN_MU..=MAX_MU` (`1e-9..=1e15` km^3/s^2).
//! - Eccentricities up to `MAX_ECCENTRICITY` (`1e6`) and angles up to
//!   `MAX_ANGLE` (`1e9` rad).
//! - Parabolic and hyperbolic mean anomalies up to `MAX_OPEN_MEAN_ANOMALY`
//!   (`1e24`, the ratio of the longest to the shortest length; the radius of a
//!   hyperbola grows like `|a| M`), Barker anomalies up to `MAX_BARKER_ANOMALY`
//!   (`1e12`, where `1 + D^2` reaches that ratio), and hyperbolic anomalies up
//!   to `MAX_HYPERBOLIC_ANOMALY` (`56`, where `cosh(H)` just exceeds it).
//! - Open-orbit true anomalies with `1 + e cos(nu) >= 1 / MAX_LENGTH_RATIO`:
//!   the radius stays within `MAX_LENGTH_RATIO` (`1e9`) times the semi-latus
//!   rectum.
//! - A quantity that may be zero (a vector component, an eccentricity, an
//!   inclination, or an angle or anomaly) is zero or at least `ZERO_FRACTION`
//!   (`1e-20`) of its scale (the length of its vector, or 1 for a number
//!   without unit); each function documents whether a smaller one is treated as
//!   zero.
//! - Two directions closer than `SAME_DIRECTION_ANGLE` (`1e-15` rad) count as
//!   the same direction.

use core::f64::consts::{LN_2, PI, TAU};

use crate::astro::elements::{
    is_equatorial, normalize_angle_2pi, ClassicalElements, OrbitType, CIRCULAR_ECC_TOL,
    PARABOLIC_ECC_TOL,
};

/// Maximum iterations allowed by the elliptic Kepler solver.
const MAX_KEPLER_ITER: usize = 16;

/// Shortest accepted length (km).
pub(crate) const MIN_LENGTH: f64 = 1.0e-9;
/// Longest accepted length (km).
pub(crate) const MAX_LENGTH: f64 = 1.0e15;
/// Slowest accepted speed (km/s).
pub(crate) const MIN_SPEED: f64 = 1.0e-9;
/// Fastest accepted speed (km/s).
pub(crate) const MAX_SPEED: f64 = 1.0e9;
/// Shortest accepted nonzero time difference (s).
pub(crate) const MIN_TIME: f64 = 1.0e-9;
/// Longest accepted time difference (s).
pub(crate) const MAX_TIME: f64 = 1.0e15;
/// Smallest accepted gravitational parameter (km^3/s^2).
pub(crate) const MIN_MU: f64 = 1.0e-9;
/// Largest accepted gravitational parameter (km^3/s^2).
pub(crate) const MAX_MU: f64 = 1.0e15;
/// Largest accepted ratio of two lengths of one call: an open-orbit radius over
/// the semi-latus rectum.
pub(crate) const MAX_LENGTH_RATIO: f64 = 1.0e9;
/// Largest accepted eccentricity.
pub(crate) const MAX_ECCENTRICITY: f64 = 1.0e6;
/// Largest accepted angle magnitude (rad).
pub(crate) const MAX_ANGLE: f64 = 1.0e9;
/// Largest accepted magnitude of a parabolic or hyperbolic mean anomaly, the
/// ratio `MAX_LENGTH / MIN_LENGTH` of the longest to the shortest length.
pub(crate) const MAX_OPEN_MEAN_ANOMALY: f64 = 1.0e24;
/// Largest accepted magnitude of a hyperbolic anomaly: `cosh(56) ~ 1.05e24`
/// just exceeds `MAX_LENGTH / MIN_LENGTH`.
pub(crate) const MAX_HYPERBOLIC_ANOMALY: f64 = 56.0;
/// Largest accepted magnitude of Barker's parabolic anomaly `D`, where the
/// radius over the periapsis distance `1 + D^2` reaches `MAX_LENGTH / MIN_LENGTH`.
pub(crate) const MAX_BARKER_ANOMALY: f64 = 1.0e12;
/// Fraction of its scale below which a quantity that may be zero counts as zero.
pub(crate) const ZERO_FRACTION: f64 = 1.0e-20;
/// Angle (rad) below which two directions count as the same direction.
pub(crate) const SAME_DIRECTION_ANGLE: f64 = 1.0e-15;
/// Smallest accepted open-orbit `1 + e cos(nu)`, the semi-latus rectum over the
/// largest accepted radius.
pub(crate) const MIN_OPEN_ORBIT_DENOM: f64 = 1.0 / MAX_LENGTH_RATIO;

/// Kinds of input checked against the supported range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputRange {
    /// Length magnitude: `MIN_LENGTH..=MAX_LENGTH`.
    Length,
    /// Speed: `MIN_SPEED..=MAX_SPEED`.
    Speed,
    /// Time difference: zero or magnitude `MIN_TIME..=MAX_TIME`.
    Time,
    /// Gravitational parameter: `MIN_MU..=MAX_MU`.
    Mu,
    /// Eccentricity: `0..=MAX_ECCENTRICITY`.
    Eccentricity,
    /// Angle magnitude: at most `MAX_ANGLE`.
    Angle,
}

/// Shared range check called at the entry of the two-body conversions.
#[inline]
pub(crate) fn in_input_range(value: f64, kind: InputRange) -> bool {
    let x = value.abs();
    match kind {
        InputRange::Length => (MIN_LENGTH..=MAX_LENGTH).contains(&x),
        InputRange::Speed => (MIN_SPEED..=MAX_SPEED).contains(&x),
        InputRange::Time => value == 0.0 || (MIN_TIME..=MAX_TIME).contains(&x),
        InputRange::Mu => (MIN_MU..=MAX_MU).contains(&value),
        InputRange::Eccentricity => (0.0..=MAX_ECCENTRICITY).contains(&value),
        InputRange::Angle => x <= MAX_ANGLE,
    }
}

/// `value`, or zero when `scale` is finite and `|value| < ZERO_FRACTION * scale`.
#[inline]
pub(crate) fn zero_if_negligible(value: f64, scale: f64) -> f64 {
    if scale.is_finite() && value.abs() < ZERO_FRACTION * scale {
        0.0
    } else {
        value
    }
}

/// Rational-starter constants for the elliptic Kepler equation
/// (Odell & Gooding, "Procedures for Solving Kepler's Equation", 1986).
const ODELL_GOODING_K1: f64 = 3.0 * PI + 2.0;
const ODELL_GOODING_K2: f64 = PI - 1.0;
const ODELL_GOODING_K3: f64 = 6.0 * PI - 1.0;
const ODELL_GOODING_A: f64 = 3.0 * ODELL_GOODING_K2 * ODELL_GOODING_K2 / ODELL_GOODING_K1;
const ODELL_GOODING_B: f64 = ODELL_GOODING_K3 * ODELL_GOODING_K3 / (6.0 * ODELL_GOODING_K1);

/// Errors returned by the anomaly conversions, [`solve_kepler`], and
/// [`propagate_kepler`].
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum AnomalyError {
    /// A checked floating-point input was not finite.
    #[error("non-finite input {field}")]
    NonFinite {
        /// Names the input that was NaN or infinite.
        field: &'static str,
    },
    /// The supplied eccentricity was negative.
    #[error("eccentricity must be non-negative")]
    NegativeEccentricity,
    /// Propagation received a non-positive gravitational parameter.
    #[error("mu must be positive")]
    NonPositiveMu,
    /// Propagation received a non-positive semi-latus rectum.
    #[error("semi-latus rectum must be positive")]
    NonPositiveSemiLatus,
    /// A true anomaly was at or beyond the admissible open-orbit limit.
    #[error("true anomaly {nu} is beyond the open-orbit asymptote {limit}")]
    BeyondAsymptote {
        /// The original, unwrapped true anomaly that failed the domain check.
        nu: f64,
        /// The parabolic or hyperbolic open-orbit limit used by the check.
        limit: f64,
    },
    /// The supplied classical elements are inconsistent with their conic or orbit type.
    #[error("inconsistent element {field}")]
    InconsistentElements {
        /// Names the invalid semi-major-axis, eccentricity, or inclination field.
        field: &'static str,
    },
    /// The iterative elliptic or hyperbolic solve exhausted its iteration limit.
    #[error("Kepler solve did not converge in {iterations} iters (residual {residual})")]
    NonConvergent {
        /// The number of iterations attempted.
        iterations: usize,
        /// The residual from the final iteration.
        residual: f64,
    },
}

/// Middle-anomaly result and iteration count returned by [`solve_kepler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeplerSolution {
    /// Eccentric anomaly `E`, hyperbolic anomaly `H`, or Barker anomaly `D`.
    /// Elliptic results are normalized to `[0, 2*pi)`.
    pub anomaly: f64,
    /// The converged 1-based iteration count, or zero for the direct parabolic
    /// inversion and for an exact circular orbit (`ecc == 0`).
    pub iterations: usize,
}

// ---------------------------------------------------------------------------
// Double-word (`~106`-bit) arithmetic (Dekker 1971; Shewchuk 1997; Hida, Li &
// Bailey, "Algorithms for Quad-Double Precision Floating Point Arithmetic",
// 2001) shared across the two-body anomaly, classical-element, and
// equinoctial modules.
// ---------------------------------------------------------------------------

/// High/low split of `pi` to 106 bits (`PI_HI + PI_LO = pi`).
pub(crate) const PI_HI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
pub(crate) const PI_LO: f64 = f64::from_bits(0x3ca1_a626_3314_5c07);
/// Three-word split of `2*pi` to ~161 bits (`TAU_HI + TAU_LO + TAU_2 = 2*pi`).
pub(crate) const TAU_HI: f64 = f64::from_bits(0x4019_21fb_5444_2d18);
pub(crate) const TAU_LO: f64 = f64::from_bits(0x3cb1_a626_3314_5c07);
const TAU_2: f64 = f64::from_bits(0xb93f_1976_b7ed_8fbc);
/// High/low split of `pi/2` to 106 bits.
const FRAC_PI_2_HI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const FRAC_PI_2_LO: f64 = f64::from_bits(0x3c91_a626_3314_5c07);
/// High/low split of `ln(2)` to 106 bits (`LN2_HI + LN2_LO = ln(2)`).
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_39ef);
const LN2_LO: f64 = f64::from_bits(0x3c7a_bc9e_3b39_803f);

#[derive(Debug, Clone, Copy)]
pub(crate) struct Dd(pub(crate) f64, pub(crate) f64);

impl Dd {
    pub(crate) const ZERO: Self = Self(0.0, 0.0);
    pub(crate) const ONE: Self = Self(1.0, 0.0);
    pub(crate) const TWO: Self = Self(2.0, 0.0);
    pub(crate) const PI: Self = Self(PI_HI, PI_LO);
    pub(crate) const TAU: Self = Self(TAU_HI, TAU_LO);
    const FRAC_PI_2: Self = Self(FRAC_PI_2_HI, FRAC_PI_2_LO);

    #[inline]
    pub(crate) const fn from_f64(x: f64) -> Self {
        Self(x, 0.0)
    }

    #[inline]
    pub(crate) fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        let e = (a - (s - v)) + (b - v);
        Self(s, e)
    }

    #[inline]
    pub(crate) fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let e = b - (s - a);
        Self(s, e)
    }

    #[inline]
    pub(crate) fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        let e = libm::fma(a, b, -p);
        Self(p, e)
    }

    #[inline]
    pub(crate) fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }

    #[inline]
    pub(crate) fn abs(self) -> Self {
        if self.is_negative() {
            self.neg()
        } else {
            self
        }
    }

    #[inline]
    pub(crate) fn is_negative(self) -> bool {
        self.0 < 0.0 || (self.0 == 0.0 && self.1 < 0.0)
    }

    #[inline]
    pub(crate) fn is_zero(self) -> bool {
        self.0 == 0.0 && self.1 == 0.0
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        let s = Self::two_sum(self.0, rhs.0);
        let t = Self::two_sum(self.1, rhs.1);
        let c = Self::quick_two_sum(s.0, s.1 + t.0);
        Self::quick_two_sum(c.0, c.1 + t.1)
    }

    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        self.add(rhs.neg())
    }

    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        let p = Self::two_prod(self.0, rhs.0);
        let e = libm::fma(self.0, rhs.1, self.1 * rhs.0) + p.1;
        Self::quick_two_sum(p.0, e)
    }

    #[inline]
    pub(crate) fn mul_f64(self, rhs: f64) -> Self {
        let p = Self::two_prod(self.0, rhs);
        Self::quick_two_sum(p.0, libm::fma(self.1, rhs, p.1))
    }

    #[inline]
    pub(crate) fn div_f64(self, rhs: f64) -> Self {
        let q1 = self.0 / rhs;
        let r = self.sub(Self::two_prod(q1, rhs));
        let q2 = (r.0 + r.1) / rhs;
        Self::quick_two_sum(q1, q2)
    }

    #[inline]
    pub(crate) fn div(self, rhs: Self) -> Self {
        let q1 = self.0 / rhs.0;
        let r = self.sub(rhs.mul_f64(q1));
        let q2 = r.0 / rhs.0;
        let r2 = r.sub(rhs.mul_f64(q2));
        let q3 = r2.0 / rhs.0;
        let out = Self::quick_two_sum(q1, q2);
        out.add(Self::from_f64(q3))
    }

    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        if self.0 <= 0.0 {
            return Self::ZERO;
        }
        let x = libm::sqrt(self.0);
        let r = self.sub(Self::two_prod(x, x));
        Self::quick_two_sum(x, (r.0 + r.1) / (2.0 * x))
    }

    #[inline]
    fn half(self) -> Self {
        Self(0.5 * self.0, 0.5 * self.1)
    }

    #[inline]
    fn double(self) -> Self {
        Self(2.0 * self.0, 2.0 * self.1)
    }

    #[inline]
    pub(crate) fn to_f64(self) -> f64 {
        self.0 + self.1
    }
}

/// `angle - k * 2*pi` in double-word arithmetic using the three-word expansion
/// `TAU_HI + TAU_LO + TAU_2` (~161 bits), keeping `~105`-bit accuracy for
/// `|angle| <= MAX_ANGLE`.
#[inline]
pub(crate) fn sub_k_tau_dd(angle: f64, k: f64) -> Dd {
    let kt0 = Dd::two_prod(k, TAU_HI);
    let kt1 = Dd::two_prod(k, TAU_LO);
    // angle and kt0.0 are close, so two_sum(angle, -kt0.0) is their exact difference.
    Dd::two_sum(angle, -kt0.0)
        .sub(Dd::from_f64(kt0.1))
        .sub(kt1)
        .sub(Dd::from_f64(k * TAU_2))
}

/// Reduce `angle` (`|angle| <= MAX_ANGLE`) modulo exact `2*pi` into `[-pi, pi]`.
#[inline]
pub(crate) fn reduce_centered_dd(angle: f64) -> Dd {
    if angle.abs() <= PI {
        return Dd::from_f64(angle);
    }
    let r = sub_k_tau_dd(angle, libm::round(angle / TAU));
    if r.sub(Dd::PI).neg().is_negative() {
        r.sub(Dd::TAU)
    } else if r.add(Dd::PI).is_negative() {
        r.add(Dd::TAU)
    } else {
        r
    }
}

/// Reduce a double-word angle (`|a.0| <= MAX_ANGLE`) modulo exact `2*pi` into
/// `[-pi, pi]`.
#[inline]
fn reduce_dd_centered(a: Dd) -> Dd {
    let mut sum = reduce_centered_dd(a.0).add(reduce_centered_dd(a.1));
    while sum.sub(Dd::PI).neg().is_negative() {
        sum = sum.sub(Dd::TAU);
    }
    while sum.add(Dd::PI).is_negative() {
        sum = sum.add(Dd::TAU);
    }
    sum
}

/// Wrap a double-word angle in `[-pi, pi]` (or nearby) into `[0, 2*pi)`.
#[inline]
pub(crate) fn wrap_dd_2pi(mut a: Dd) -> f64 {
    while a.is_negative() {
        a = a.add(Dd::TAU);
    }
    while !a.sub(Dd::TAU).is_negative() {
        a = a.sub(Dd::TAU);
    }
    let out = a.to_f64();
    if out <= 0.0 || out >= TAU {
        0.0
    } else {
        out
    }
}

/// Evaluate `(sin(x), 1 - cos(x), x - sin(x))` to `~105` bits for `|x| <= pi/4`
/// via argument halving and Taylor polynomials, keeping `x - sin(x)` free of
/// cancellation through the doubling identity
/// `2x - sin(2x) = 2(x - sin(x)) + 2 sin(x) (1 - cos(x))`.
fn sin_u_and_x_minus_sin_small_dd(z: Dd) -> (Dd, Dd, Dd) {
    let mut x = z;
    let mut halvings = 0u32;
    while x.0.abs() > 2.441_406_25e-4 {
        x = x.half();
        halvings += 1;
    }
    let x2 = x.mul(x);
    // d(x) = x - sin(x) = x^3 * (1/6 - x^2/120 + x^4/5040 - x^6/362880)
    let mut dp = Dd::ONE.div_f64(362_880.0);
    dp = Dd::ONE.div_f64(5_040.0).sub(x2.mul(dp));
    dp = Dd::ONE.div_f64(120.0).sub(x2.mul(dp));
    dp = Dd::ONE.div_f64(6.0).sub(x2.mul(dp));
    let mut d = x.mul(x2).mul(dp);
    let mut s = x.sub(d);

    // u(x) = 1 - cos(x) = x^2 * (1/2 - x^2/24 + x^4/720 - x^6/40320)
    let mut up = Dd::ONE.div_f64(40_320.0);
    up = Dd::ONE.div_f64(720.0).sub(x2.mul(up));
    up = Dd::ONE.div_f64(24.0).sub(x2.mul(up));
    let mut u = x2.mul(Dd::from_f64(0.5).sub(x2.mul(up)));

    for _ in 0..halvings {
        let c = Dd::ONE.sub(u);
        d = d.double().add(s.mul(u).double());
        s = s.mul(c).double();
        u = u.mul(Dd::TWO.sub(u)).double();
    }
    (s, u, d)
}

/// Evaluate `(sin(z), cos(z))` to `~105` bits for `z in [-pi, pi]`, keeping
/// full relative accuracy near `0`, `±pi/2`, and `±pi`.
pub(crate) fn dd_sin_cos(z: Dd) -> (Dd, Dd) {
    let az = z.abs();
    let (sin_abs, cos_val) = if az.0 <= 0.25 * PI {
        let (s, u, _) = sin_u_and_x_minus_sin_small_dd(az);
        (s, Dd::ONE.sub(u))
    } else if az.0 <= 0.75 * PI {
        let (s, u, _) = sin_u_and_x_minus_sin_small_dd(Dd::FRAC_PI_2.sub(az));
        (Dd::ONE.sub(u), s)
    } else {
        let (s, u, _) = sin_u_and_x_minus_sin_small_dd(Dd::PI.sub(az));
        (s, Dd::ONE.sub(u).neg())
    };
    if z.is_negative() {
        (sin_abs.neg(), cos_val)
    } else {
        (sin_abs, cos_val)
    }
}

/// Evaluate `(sin(angle), cos(angle))` to `~105` bits for `|angle| <= MAX_ANGLE`.
#[inline]
pub(crate) fn dd_sin_cos_f64(angle: f64) -> (Dd, Dd) {
    dd_sin_cos(reduce_centered_dd(angle))
}

/// Evaluate `atan2(y, x)` to `~105` bits via one Newton step on
/// `y cos(a) - x sin(a) = 0` from `libm::atan2`.
pub(crate) fn dd_atan2(y: Dd, x: Dd) -> Dd {
    if y.is_zero() && x.is_zero() {
        return Dd::ZERO;
    }
    let a0 = Dd::from_f64(libm::atan2(y.0, x.0));
    let (s0, c0) = dd_sin_cos(a0);
    let num = y.mul(c0).sub(x.mul(s0));
    let den = x.mul(c0).add(y.mul(s0));
    a0.add(num.div(den))
}

/// Evaluate `exp(r)` to `~105` bits for `|r| <= 0.4` via Horner Taylor series.
fn dd_exp_small(r: Dd) -> Dd {
    // (0.4)^24 / 24! < 4.5e-34 << 2^-106.
    let mut sum = Dd::ONE;
    for k in (1..=24).rev() {
        sum = Dd::ONE.add(sum.mul(r).div_f64(k as f64));
    }
    sum
}

/// Evaluate `(sinh(h), cosh(h) - 1, sinh(h) - h)` to `~105` bits for `|h| <= 700`
/// without cancellation near `h = 0`.
pub(crate) fn dd_sinh_cosh_m1(h: Dd) -> (Dd, Dd, Dd) {
    let ah = h.abs();
    if ah.0 <= 0.4 {
        let h2 = h.mul(h);
        // sinh(h) - h = h^3 * sum_{k=1..=12} h^(2k-2) / (2k+1)!
        let mut sp = Dd::ONE.div_f64(25.0 * 24.0);
        for k in (1..=11).rev() {
            let d = (2 * k + 1) as f64;
            let num = (2 * k) as f64;
            sp = Dd::ONE.add(h2.mul(sp)).div_f64(num * d);
        }
        let sh_m_h = h.mul(h2).mul(sp);
        // cosh(h) - 1 = h^2 * sum_{k=1..=12} h^(2k-2) / (2k)!
        let mut cp = Dd::ONE.div_f64(24.0 * 23.0);
        for k in (1..=11).rev() {
            let d = (2 * k) as f64;
            let num = (2 * k - 1) as f64;
            cp = Dd::ONE.add(h2.mul(cp)).div_f64(num * d);
        }
        return (h.add(sh_m_h), h2.mul(cp), sh_m_h);
    }
    // exp(|h|) = 2^k exp(|h| - k ln 2) with |h| - k ln 2 in [-ln(2)/2, ln(2)/2].
    let k = libm::round(ah.0 / LN_2);
    let r = ah.sub(Dd::two_prod(k, LN2_HI)).sub(Dd::two_prod(k, LN2_LO));
    let ep = dd_exp_small(r);
    let ep = Dd(libm::ldexp(ep.0, k as i32), libm::ldexp(ep.1, k as i32));
    let em = Dd::ONE.div(ep);
    let sh_abs = ep.sub(em).half();
    let ch_m1 = ep.add(em).half().sub(Dd::ONE);
    let sh = if h.is_negative() {
        sh_abs.neg()
    } else {
        sh_abs
    };
    (sh, ch_m1, sh.sub(h))
}

/// Evaluate `asinh(x)` to `~105` bits via one Newton step on `sinh(h) = x`
/// from `libm::asinh`.
fn dd_asinh(x: Dd) -> Dd {
    let h0 = Dd::from_f64(libm::asinh(x.0));
    let (sh, ch_m1, _) = dd_sinh_cosh_m1(h0);
    h0.add(x.sub(sh).div(Dd::ONE.add(ch_m1)))
}

/// `true` on the parabolic boundary `|ecc - 1| < PARABOLIC_ECC_TOL`.
#[inline]
pub(crate) fn is_parabolic(ecc: f64) -> bool {
    (ecc - 1.0).abs() < PARABOLIC_ECC_TOL
}

/// `true` for a parabolic or hyperbolic orbit.
#[inline]
pub(crate) fn is_open_orbit(ecc: f64) -> bool {
    ecc > 1.0 || is_parabolic(ecc)
}

/// Check an eccentricity against the supported range, returning it with a
/// value below `ZERO_FRACTION` replaced by zero.
fn checked_ecc(ecc: f64) -> Result<f64, AnomalyError> {
    if !ecc.is_finite() {
        return Err(AnomalyError::NonFinite { field: "ecc" });
    }
    if ecc < 0.0 {
        return Err(AnomalyError::NegativeEccentricity);
    }
    if !in_input_range(ecc, InputRange::Eccentricity) {
        return Err(AnomalyError::InconsistentElements { field: "ecc" });
    }
    Ok(zero_if_negligible(ecc, 1.0))
}

/// Kind of anomaly passed to a scalar conversion.
#[derive(Clone, Copy, PartialEq, Eq)]
enum AnomalyKind {
    Mean,
    Middle,
    True,
}

/// Shared entry check of the scalar anomaly conversions. Returns the
/// eccentricity and the anomaly, each replaced by zero below `ZERO_FRACTION`.
///
/// Elliptic anomalies and all true anomalies are angles up to `MAX_ANGLE`.
/// Parabolic and hyperbolic mean anomalies are accepted up to
/// `MAX_OPEN_MEAN_ANOMALY`, Barker anomalies up to `MAX_BARKER_ANOMALY`, and
/// hyperbolic anomalies up to `MAX_HYPERBOLIC_ANOMALY`; every mean anomaly in
/// range has its parabolic or hyperbolic anomaly in range.
fn scalar_inputs(
    value: f64,
    field: &'static str,
    kind: AnomalyKind,
    ecc: f64,
) -> Result<(f64, f64), AnomalyError> {
    if !value.is_finite() {
        return Err(AnomalyError::NonFinite { field });
    }
    let ecc = checked_ecc(ecc)?;
    let value = zero_if_negligible(value, 1.0);
    let limit = match kind {
        _ if kind == AnomalyKind::True || !is_open_orbit(ecc) => MAX_ANGLE,
        AnomalyKind::Mean => MAX_OPEN_MEAN_ANOMALY,
        _ if is_parabolic(ecc) => MAX_BARKER_ANOMALY,
        _ => MAX_HYPERBOLIC_ANOMALY,
    };
    if value.abs() > limit {
        return Err(AnomalyError::InconsistentElements { field });
    }
    Ok((ecc, value))
}

/// Elliptic Kepler solver: rational starter (Odell & Gooding, "Procedures for
/// Solving Kepler's Equation", 1986) for moderate mean anomalies and
/// `min(|M| / (1 - e), cbrt(6 |M| / e))` from the linear and cubic terms of
/// Kepler's equation near periapsis, followed by third-order Halley iterations
/// in double-word arithmetic.
///
/// Expects `0 <= e < 1` and `m_dd` in `[-pi, pi]`. Returns `(E_dd, iterations)`
/// with `E_dd` in `[-pi, pi]` accurate to `~105` bits.
pub(crate) fn solve_elliptic_kepler_dd(e: f64, m_dd: Dd) -> (Dd, usize) {
    if e == 0.0 {
        return (m_dd, 0);
    }
    if m_dd.is_zero() {
        return (Dd::ZERO, 1);
    }

    let m = m_dd.to_f64();
    let am = m.abs();
    let e0 = if am < 1.0 / 6.0 {
        let start = (am / (1.0 - e)).min(libm::cbrt(6.0 * am / e));
        if m < 0.0 {
            -start
        } else {
            start
        }
    } else if m < 0.0 {
        let w = PI + m;
        m + e * (ODELL_GOODING_A * w / (ODELL_GOODING_B - w) - PI - m)
    } else {
        let w = PI - m;
        m + e * (PI - ODELL_GOODING_A * w / (ODELL_GOODING_B - w) - m)
    };

    let one_m_e = Dd::two_sum(1.0, -e);
    let mut ecc = Dd::from_f64(e0.clamp(-PI, PI));
    let mut iters = 0usize;
    for iter in 1..=MAX_KEPLER_ITER {
        iters = iter;
        let (f, fd, fdd) = if ecc.0.abs() <= PI * 0.25 {
            // E - e sin(E) - M = (1 - e) E + e (E - sin(E)) - M without
            // cancellation near E = 0.
            let (s_e, u_e, d_e) = sin_u_and_x_minus_sin_small_dd(ecc);
            let f = one_m_e.mul(ecc).add(d_e.mul_f64(e)).sub(m_dd);
            (f, one_m_e.add(u_e.mul_f64(e)), s_e.mul_f64(e))
        } else {
            let (s_e, c_e) = dd_sin_cos(ecc);
            let f = ecc.sub(s_e.mul_f64(e)).sub(m_dd);
            (f, Dd::ONE.sub(c_e.mul_f64(e)), s_e.mul_f64(e))
        };
        // Third-order Halley step (Battin 1999; Danby 1988), or Newton where
        // its denominator is not positive.
        let denom = fd.mul(fd).sub(f.mul(fdd).half());
        let step = if denom.0 > 0.0 {
            f.mul(fd).div(denom)
        } else {
            f.div(fd)
        };
        ecc = ecc.sub(step);
        if step.0.abs() <= 1.0e-26 * ecc.0.abs() {
            break;
        }
    }
    (ecc, iters)
}

/// Elliptic eccentric anomaly `E_dd` (in `[-pi, pi]`) to true anomaly via the
/// half-angle identity `tan(nu/2) = sqrt((1 + e) / (1 - e)) tan(E/2)`
/// (Battin, "An Introduction to the Mathematics and Methods of Astrodynamics",
/// 1999; Montenbruck & Gill, "Satellite Orbits", 2000).
#[inline]
pub(crate) fn elliptic_eccentric_to_true_dd(e: f64, e_dd: Dd) -> Dd {
    if e == 0.0 {
        return e_dd;
    }
    let (sh, ch) = dd_sin_cos(e_dd.half());
    let sp = Dd::two_sum(1.0, e).sqrt();
    let sm = Dd::two_sum(1.0, -e).sqrt();
    dd_atan2(sp.mul(sh), sm.mul(ch)).double()
}

/// Elliptic true anomaly `nu_dd` (in `[-pi, pi]`) to eccentric anomaly via the
/// half-angle identity `tan(E/2) = sqrt((1 - e) / (1 + e)) tan(nu/2)`
/// (Battin 1999; Montenbruck & Gill 2000).
#[inline]
pub(crate) fn elliptic_true_to_eccentric_dd(e: f64, nu_dd: Dd) -> Dd {
    if e == 0.0 {
        return nu_dd;
    }
    let (sh, ch) = dd_sin_cos(nu_dd.half());
    let sm = Dd::two_sum(1.0, -e).sqrt();
    let sp = Dd::two_sum(1.0, e).sqrt();
    dd_atan2(sm.mul(sh), sp.mul(ch)).double()
}

/// Elliptic eccentric anomaly `E_dd` to mean anomaly `M = E - e sin(E)`
/// (Battin 1999; Montenbruck & Gill 2000).
#[inline]
pub(crate) fn elliptic_eccentric_to_mean_dd(e: f64, e_dd: Dd) -> Dd {
    if e == 0.0 {
        return e_dd;
    }
    if e_dd.0.abs() <= PI * 0.25 {
        let (_, _, d_e) = sin_u_and_x_minus_sin_small_dd(e_dd);
        return Dd::two_sum(1.0, -e).mul(e_dd).add(d_e.mul_f64(e));
    }
    let (se, _) = dd_sin_cos(e_dd);
    e_dd.sub(se.mul_f64(e))
}

/// Hyperbolic anomaly to true anomaly in `(-pi, pi)` via the half-angle
/// identity `tan(nu/2) = sqrt((e + 1) / (e - 1)) tanh(H/2)` (Battin 1999;
/// Montenbruck & Gill 2000), for a double-word eccentricity `e > 1`.
pub(crate) fn hyperbolic_eccentric_to_true_dd(e: Dd, h: Dd) -> Dd {
    let (sh, ch_m1, _) = dd_sinh_cosh_m1(h.half());
    let sp = e.add(Dd::ONE).sqrt();
    let sm = e.sub(Dd::ONE).sqrt();
    dd_atan2(sp.mul(sh), sm.mul(Dd::ONE.add(ch_m1))).double()
}

/// Hyperbolic mean anomaly `M = e sinh(H) - H` from `sinh(H)` (Battin 1999).
pub(crate) fn hyperbolic_mean_from_sinh_dd(e: Dd, sinh_h: Dd) -> Dd {
    sinh_h.mul(e).sub(dd_asinh(sinh_h))
}

/// Hyperbolic Kepler starter and iteration in the `sinh(H)` variable (Gooding
/// & Odell, "The Hyperbolic Kepler Equation (and the Trigonometric Equation
/// Combined)", 1988), using exact `(e - 1) / e` to avoid `1 - 1/e`
/// cancellation near `e = 1`. Returns `(H, iterations)` for `M != 0`.
fn gooding_odell_hyperbolic(e: f64, mean_anom: f64) -> (f64, usize) {
    let l = mean_anom / e;
    let g1 = 1.0 / e;
    let g1_m1 = (e - 1.0) / e;

    let l2 = l * l;
    let sq = libm::sqrt(1.0 + l2);
    let asinh_l = libm::asinh(l);
    let c = g1 * g1 * asinh_l / (sq * sq * sq);
    let s0 = g1_m1 + g1 * (l2 / (sq * (sq + 1.0)));
    let mut s = l + g1 * asinh_l / libm::cbrt(s0 * s0 * s0 + c * l * (1.5 - (4.0 / 3.0) * g1));

    let mut iters = 0usize;
    for iter in 1..=8 {
        iters = iter;
        let s2 = s * s;
        let s2p1 = s2 + 1.0;
        let sq = libm::sqrt(s2p1);
        let sq3 = s2p1 * sq;
        let fdd = g1 * s / sq3;
        let fddd = g1 * (1.0 - 2.0 * s2) / (s2p1 * sq3);

        let (mut f, mut fd) = if s2 / 6.0 + g1_m1 >= 0.5 {
            (s - g1 * libm::asinh(s) - l, 1.0 - g1 / sq)
        } else {
            // Cancellation-free series for s - g1 * asinh(s) near e -> 1, s -> 0:
            // asinh(s) = 2 * atanh(w) where w = s / (1 + sqrt(1 + s^2)).
            let w = s / (1.0 + sq);
            let w2 = w * w;
            let mut sum = s * (g1_m1 + g1 * w2);
            let mut term = 2.0 * g1 * w;
            let mut denom = 1.0;
            loop {
                denom += 2.0;
                term *= w2;
                let prev = sum;
                sum -= term / denom;
                if sum == prev {
                    break;
                }
            }
            (sum - l, (s2 / (sq + 1.0) + g1_m1) / sq)
        };

        let ds = f * fd / (0.5 * f * fdd - fd * fd);
        let next = s + ds;
        if (next - s).abs() <= 2.0 * f64::EPSILON * next.abs() {
            s = next;
            break;
        }
        f += ds * (fd + 0.5 * ds * (fdd + (ds / 3.0) * fddd));
        fd += ds * (fdd + 0.5 * ds * fddd);
        let corrected = next - f / fd;
        let step = (corrected - s).abs();
        s = corrected;
        if step <= 2.0 * f64::EPSILON * s.abs() {
            break;
        }
    }
    (libm::asinh(s), iters)
}

/// Solve the hyperbolic Kepler equation `e sinh(H) - H = M` for a double-word
/// eccentricity `e > 1`: Gooding & Odell's (1988) starter polished by Newton
/// steps on `(e - 1) sinh(H) + (sinh(H) - H) - M` in double-word arithmetic.
/// Returns `(H, starter iterations)`.
pub(crate) fn solve_hyperbolic_kepler_dd(e: Dd, m: Dd) -> (Dd, usize) {
    if m.is_zero() {
        return (Dd::ZERO, 0);
    }
    let (h0, iterations) = gooding_odell_hyperbolic(e.to_f64(), m.to_f64());
    let e_m1 = e.sub(Dd::ONE);
    let mut h = Dd::from_f64(h0);
    for _ in 0..2 {
        let (sh, ch_m1, sh_m_h) = dd_sinh_cosh_m1(h);
        let f = e_m1.mul(sh).add(sh_m_h).sub(m);
        let fd = e_m1.add(e.mul(ch_m1));
        h = h.sub(f.div(fd));
    }
    (h, iterations)
}

/// Barker's equation inversion: solve `D + D^3 / 3 = M` from the hyperbolic
/// Cardano solution `D = 2 sinh(asinh(3 M / 2) / 3)` polished by Newton steps
/// in double-word arithmetic (Battin 1999; Montenbruck & Gill 2000).
fn solve_barker_dd(m: Dd) -> Dd {
    if m.is_zero() {
        return Dd::ZERO;
    }
    let mut d = Dd::from_f64(2.0 * libm::sinh(libm::asinh(1.5 * m.0) / 3.0));
    for _ in 0..2 {
        let d2 = d.mul(d);
        let f = d.add(d2.mul(d).div_f64(3.0)).sub(m);
        d = d.sub(f.div(Dd::ONE.add(d2)));
    }
    d
}

/// Wrap an open-orbit true anomaly within one turn into `(-pi, pi)` using
/// exact double-word subtraction or addition of `2*pi`. Values at `±pi` or
/// with `|nu| >= 2*pi` lie at or outside the single admissible branch of an
/// open conic and return `None`.
#[inline]
fn wrap_open_orbit_nu_dd(true_anom: f64) -> Option<Dd> {
    if true_anom > -PI && true_anom < PI {
        Some(Dd::from_f64(true_anom))
    } else if true_anom > PI && true_anom < TAU {
        Some(sub_k_tau_dd(true_anom, 1.0))
    } else if true_anom < -PI && true_anom > -TAU {
        Some(sub_k_tau_dd(true_anom, -1.0))
    } else {
        None
    }
}

/// Middle and mean anomaly of an open orbit from its true anomaly: Barker's
/// `D = tan(nu/2) = sin(nu) / (1 + cos(nu))` with `M = D + D^3 / 3` on the
/// parabolic boundary, and `sinh(H) = sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu))`
/// with `M = e sinh(H) - H` for a hyperbola (Battin 1999).
///
/// Refuses a true anomaly at or beyond the asymptote with
/// [`AnomalyError::BeyondAsymptote`], and one with
/// `1 + e cos(nu) < MIN_OPEN_ORBIT_DENOM` (a radius above `MAX_LENGTH_RATIO`
/// times the semi-latus rectum) with [`AnomalyError::InconsistentElements`].
pub(crate) fn open_true_to_middle_and_mean_dd(
    true_anom: f64,
    ecc: f64,
) -> Result<(Dd, Dd), AnomalyError> {
    let parabolic = is_parabolic(ecc);
    let limit = if parabolic {
        PI
    } else {
        libm::acos(-1.0 / ecc)
    };
    let beyond = AnomalyError::BeyondAsymptote {
        nu: true_anom,
        limit,
    };
    let (s, c) = dd_sin_cos(wrap_open_orbit_nu_dd(true_anom).ok_or(beyond)?);
    // 1 + e cos(nu) = p / r; on the parabolic boundary Barker's anomaly takes
    // e = 1, and 1 + cos(nu) differs from 1 + e cos(nu) by less than 1e-10.
    let w = Dd::ONE.add(c.mul_f64(ecc));
    if !parabolic && w.0 <= 0.0 {
        return Err(beyond);
    }
    if w.0 < MIN_OPEN_ORBIT_DENOM {
        return Err(AnomalyError::InconsistentElements { field: "true_anom" });
    }
    if parabolic {
        let d = s.div(Dd::ONE.add(c));
        return Ok((d, d.add(d.mul(d).mul(d).div_f64(3.0))));
    }
    let e_dd = Dd::from_f64(ecc);
    let sinh_h = e_dd
        .sub(Dd::ONE)
        .mul(e_dd.add(Dd::ONE))
        .sqrt()
        .mul(s)
        .div(w);
    let h = dd_asinh(sinh_h);
    Ok((h, sinh_h.mul_f64(ecc).sub(h)))
}

/// Mean anomaly from true anomaly for any conic: in `[-pi, pi]` for an
/// elliptic orbit, unreduced for an open orbit.
pub(crate) fn true_to_mean_dd(ecc: f64, true_anom: f64) -> Result<Dd, AnomalyError> {
    if !is_open_orbit(ecc) {
        let e_dd = elliptic_true_to_eccentric_dd(ecc, reduce_centered_dd(true_anom));
        return Ok(elliptic_eccentric_to_mean_dd(ecc, e_dd));
    }
    open_true_to_middle_and_mean_dd(true_anom, ecc).map(|(_, m)| m)
}

/// True anomaly in `[-pi, pi]` from mean anomaly for any conic.
fn mean_to_true_dd(ecc: f64, m: Dd) -> Dd {
    if is_parabolic(ecc) {
        dd_atan2(solve_barker_dd(m), Dd::ONE).double()
    } else if ecc < 1.0 {
        let (e_dd, _) = solve_elliptic_kepler_dd(ecc, reduce_dd_centered(m));
        elliptic_eccentric_to_true_dd(ecc, e_dd)
    } else {
        let e = Dd::from_f64(ecc);
        let (h, _) = solve_hyperbolic_kepler_dd(e, m);
        hyperbolic_eccentric_to_true_dd(e, h)
    }
}

/// Solve Kepler's equation for the conic regime selected by `ecc`.
///
/// Mean, eccentric, hyperbolic, and Barker anomalies are in radians; `ecc` is
/// dimensionless. Elliptic mean anomaly is reduced modulo exact `2*pi` before
/// solving with Odell & Gooding's (1986) rational starter (or the periapsis
/// starter) and double-word Halley iterations. Parabolic orbits
/// (`|ecc - 1| < PARABOLIC_ECC_TOL`) use Barker's cubic inversion
/// `D = 2 sinh(asinh(3 M / 2) / 3)` with Newton polish. Hyperbolic orbits use
/// Gooding & Odell's (1988) solver with double-word Newton polish.
///
/// # Input range
///
/// Accepts `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), elliptic `|mean_anom| <=
/// MAX_ANGLE` (`1e9` rad), and parabolic or hyperbolic `|mean_anom| <=
/// MAX_OPEN_MEAN_ANOMALY` (`1e24`). An `ecc` or `mean_anom` below
/// `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] for a non-finite input,
/// [`AnomalyError::NegativeEccentricity`] for negative `ecc`, or
/// [`AnomalyError::InconsistentElements`] for an input outside the supported
/// range.
pub fn solve_kepler(mean_anom: f64, ecc: f64) -> Result<KeplerSolution, AnomalyError> {
    let (ecc, mean_anom) = scalar_inputs(mean_anom, "mean_anom", AnomalyKind::Mean, ecc)?;
    if ecc == 0.0 {
        return Ok(KeplerSolution {
            anomaly: normalize_angle_2pi(mean_anom),
            iterations: 0,
        });
    }
    let m = Dd::from_f64(mean_anom);
    let (anomaly, iterations) = if is_parabolic(ecc) {
        (solve_barker_dd(m).to_f64(), 0)
    } else if ecc < 1.0 {
        let (e_dd, iterations) = solve_elliptic_kepler_dd(ecc, reduce_centered_dd(mean_anom));
        (wrap_dd_2pi(e_dd), iterations)
    } else {
        let (h, iterations) = solve_hyperbolic_kepler_dd(Dd::from_f64(ecc), m);
        (h.to_f64(), iterations)
    };
    Ok(KeplerSolution {
        anomaly,
        iterations,
    })
}

/// Convert mean anomaly to the middle anomaly for the selected conic regime.
///
/// Returns `E` in `[0, 2*pi)` for an elliptic orbit, Barker's `D` on the
/// parabolic boundary, or hyperbolic anomaly `H` for a hyperbolic orbit.
///
/// # Input range
///
/// As [`solve_kepler`].
///
/// # Errors
///
/// Propagates validation errors from [`solve_kepler`].
pub fn mean_to_eccentric(mean_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    solve_kepler(mean_anom, ecc).map(|sol| sol.anomaly)
}

/// Convert eccentric, hyperbolic, or Barker anomaly to mean anomaly.
///
/// - Elliptic (`0 <= ecc < 1`): `M = E - e sin(E)` normalized to `[0, 2*pi)`
///   (Battin 1999).
/// - Parabolic (`|ecc - 1| < PARABOLIC_ECC_TOL`): Barker's equation
///   `M = D + D^3 / 3` (Battin 1999).
/// - Hyperbolic (`ecc > 1`): `M = e sinh(H) - H = (e - 1) sinh(H) + (sinh(H) - H)`
///   (Battin 1999), free of cancellation near `(e, H) = (1, 0)`.
///
/// # Input range
///
/// Accepts `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), elliptic `|ecc_anom| <=
/// MAX_ANGLE` (`1e9` rad), Barker `|ecc_anom| <= MAX_BARKER_ANOMALY` (`1e12`),
/// and hyperbolic `|ecc_anom| <= MAX_HYPERBOLIC_ANOMALY` (`56`). An `ecc` or
/// `ecc_anom` below `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `ecc_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative, or
/// [`AnomalyError::InconsistentElements`] if an input lies outside the
/// supported range.
pub fn eccentric_to_mean(ecc_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    let (ecc, x) = scalar_inputs(ecc_anom, "ecc_anom", AnomalyKind::Middle, ecc)?;
    let x_dd = Dd::from_f64(x);
    Ok(if is_parabolic(ecc) {
        x_dd.add(x_dd.mul(x_dd).mul(x_dd).div_f64(3.0)).to_f64()
    } else if ecc < 1.0 {
        wrap_dd_2pi(elliptic_eccentric_to_mean_dd(ecc, reduce_centered_dd(x)))
    } else {
        let (sh, _, sh_m_h) = dd_sinh_cosh_m1(x_dd);
        Dd::two_sum(ecc, -1.0).mul(sh).add(sh_m_h).to_f64()
    })
}

/// Convert eccentric, Barker, or hyperbolic anomaly to true anomaly in `[0, 2*pi)`.
///
/// - Elliptic (`0 <= ecc < 1`): half-angle formula
///   `nu = 2 atan2(sqrt(1 + e) sin(E/2), sqrt(1 - e) cos(E/2))` (Battin 1999;
///   Montenbruck & Gill 2000).
/// - Parabolic (`|ecc - 1| < PARABOLIC_ECC_TOL`): `nu = 2 atan(D)` (Battin 1999).
/// - Hyperbolic (`ecc > 1`): `nu = 2 atan(sqrt((e + 1) / (e - 1)) tanh(H / 2))`
///   (Battin 1999; Montenbruck & Gill 2000).
///
/// # Input range
///
/// As [`eccentric_to_mean`].
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `ecc_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative, or
/// [`AnomalyError::InconsistentElements`] if an input lies outside the
/// supported range.
pub fn eccentric_to_true(ecc_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    let (ecc, x) = scalar_inputs(ecc_anom, "ecc_anom", AnomalyKind::Middle, ecc)?;
    let nu = if is_parabolic(ecc) {
        dd_atan2(Dd::from_f64(x), Dd::ONE).double()
    } else if ecc < 1.0 {
        elliptic_eccentric_to_true_dd(ecc, reduce_centered_dd(x))
    } else {
        hyperbolic_eccentric_to_true_dd(Dd::from_f64(ecc), Dd::from_f64(x))
    };
    Ok(wrap_dd_2pi(nu))
}

/// Convert true anomaly to eccentric, Barker, or hyperbolic anomaly.
///
/// - Elliptic (`0 <= ecc < 1`): half-angle formula
///   `E = 2 atan2(sqrt(1 - e) sin(nu/2), sqrt(1 + e) cos(nu/2))` returned in
///   `[0, 2*pi)` (Battin 1999; Montenbruck & Gill 2000).
/// - Parabolic (`|ecc - 1| < PARABOLIC_ECC_TOL`): `D = tan(nu / 2)` after
///   wrapping `nu` within one turn to `(-pi, pi)` (Battin 1999).
/// - Hyperbolic (`ecc > 1`): `H = asinh(sqrt(e^2 - 1) sin(nu) / (1 + e cos(nu)))`
///   (Battin 1999).
///
/// # Input range
///
/// Accepts `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`) and `|true_anom| <=
/// MAX_ANGLE` (`1e9` rad); an open-orbit true anomaly must lie within one turn
/// of `(-pi, pi)` with `1 + e cos(nu) >= 1 / MAX_LENGTH_RATIO` (`1e-9`). An
/// `ecc` or `true_anom` below `ZERO_FRACTION` (`1e-20`) is treated as zero.
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`] if `true_anom` or `ecc` is not finite,
/// [`AnomalyError::NegativeEccentricity`] if `ecc` is negative,
/// [`AnomalyError::BeyondAsymptote`] when an open-orbit true anomaly is at or
/// beyond its parabolic (`pi`) or hyperbolic (`acos(-1 / e)`) asymptote, or
/// [`AnomalyError::InconsistentElements`] if an input lies outside the
/// supported range.
pub fn true_to_eccentric(true_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    let (ecc, nu) = scalar_inputs(true_anom, "true_anom", AnomalyKind::True, ecc)?;
    if !is_open_orbit(ecc) {
        let e_dd = elliptic_true_to_eccentric_dd(ecc, reduce_centered_dd(nu));
        return Ok(wrap_dd_2pi(e_dd));
    }
    open_true_to_middle_and_mean_dd(nu, ecc).map(|(mid, _)| mid.to_f64())
}

/// Convert mean anomaly directly to normalized true anomaly in `[0, 2*pi)`.
///
/// Composes the Kepler solution of [`mean_to_eccentric`] and the conversion of
/// [`eccentric_to_true`] in double-word arithmetic.
///
/// # Input range
///
/// As [`solve_kepler`].
///
/// # Errors
///
/// Propagates validation errors from [`solve_kepler`].
pub fn mean_to_true(mean_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    let (ecc, m) = scalar_inputs(mean_anom, "mean_anom", AnomalyKind::Mean, ecc)?;
    Ok(wrap_dd_2pi(mean_to_true_dd(ecc, Dd::from_f64(m))))
}

/// Convert true anomaly directly to mean anomaly, in `[0, 2*pi)` for an
/// elliptic orbit.
///
/// Composes the conversions of [`true_to_eccentric`] and
/// [`eccentric_to_mean`] in double-word arithmetic.
///
/// # Input range
///
/// As [`true_to_eccentric`].
///
/// # Errors
///
/// Returns the validation and open-orbit asymptote errors of
/// [`true_to_eccentric`].
pub fn true_to_mean(true_anom: f64, ecc: f64) -> Result<f64, AnomalyError> {
    let (ecc, nu) = scalar_inputs(true_anom, "true_anom", AnomalyKind::True, ecc)?;
    let m = true_to_mean_dd(ecc, nu)?;
    Ok(if is_open_orbit(ecc) {
        m.to_f64()
    } else {
        wrap_dd_2pi(m)
    })
}

/// `sqrt(mu / length^3) * dt` in double-word arithmetic.
fn mean_motion_dt_dd(mu: f64, length: f64, dt: f64) -> Dd {
    let l = Dd::from_f64(length);
    Dd::from_f64(mu).div(l.mul(l).mul(l)).sqrt().mul_f64(dt)
}

/// Propagate classical elements for a two-body Keplerian orbit by `dt` seconds.
///
/// The input is copied before propagation. Circular inclined and circular
/// equatorial elements advance `arglat` and `truelon`, respectively, at mean
/// motion `n = sqrt(mu / a^3)` (Battin 1999). Eccentric orbit types advance
/// `nu` through mean anomaly:
///
/// - Elliptic: `n = sqrt(mu / a^3)` (Battin 1999).
/// - Parabolic: `n_p = 2 sqrt(mu / p^3)` for Barker's equation
///   `D + D^3 / 3 = M_0 + n_p dt` (Battin 1999; Montenbruck & Gill 2000).
/// - Hyperbolic: `n = sqrt(mu / (-a)^3)` (Battin 1999).
///
/// # Input range
///
/// Accepts `p` and the circular, elliptic, or hyperbolic `|a|` in
/// `MIN_LENGTH..=MAX_LENGTH` (`1e-9..=1e15` km), `mu` in `MIN_MU..=MAX_MU`
/// (`1e-9..=1e15` km^3/s^2), `dt` zero or with `|dt|` in `MIN_TIME..=MAX_TIME`
/// (`1e-9..=1e15` s), `0 <= ecc <= MAX_ECCENTRICITY` (`1e6`), `0 <= incl <= pi`,
/// angles up to `MAX_ANGLE` (`1e9` rad), and an open-orbit `nu` as
/// [`true_to_eccentric`]. The swept elliptic or circular mean anomaly
/// `|n * dt|` must not exceed `MAX_ANGLE`, and the propagated parabolic or
/// hyperbolic mean anomaly must not exceed `MAX_OPEN_MEAN_ANOMALY` (`1e24`).
/// An `ecc` or required angle below `ZERO_FRACTION` (`1e-20`) is treated as
/// zero (and an `incl` below `EQUATORIAL_INCL_TOL` is equatorial).
///
/// # Errors
///
/// Returns [`AnomalyError::NonFinite`], [`AnomalyError::NonPositiveMu`],
/// [`AnomalyError::NonPositiveSemiLatus`], [`AnomalyError::NegativeEccentricity`],
/// [`AnomalyError::InconsistentElements`], or [`AnomalyError::BeyondAsymptote`]
/// when inputs fail validation or fall outside the supported range.
pub fn propagate_kepler(
    elements: &ClassicalElements,
    mu: f64,
    dt: f64,
) -> Result<ClassicalElements, AnomalyError> {
    if !mu.is_finite() {
        return Err(AnomalyError::NonFinite { field: "mu" });
    }
    if mu <= 0.0 {
        return Err(AnomalyError::NonPositiveMu);
    }
    if !dt.is_finite() {
        return Err(AnomalyError::NonFinite { field: "dt" });
    }
    if !elements.p.is_finite() {
        return Err(AnomalyError::NonFinite { field: "p" });
    }
    if elements.p <= 0.0 {
        return Err(AnomalyError::NonPositiveSemiLatus);
    }
    for (value, kind, field) in [
        (mu, InputRange::Mu, "mu"),
        (dt, InputRange::Time, "dt"),
        (elements.p, InputRange::Length, "p"),
    ] {
        if !in_input_range(value, kind) {
            return Err(AnomalyError::InconsistentElements { field });
        }
    }
    let ecc = checked_ecc(elements.ecc)?;
    if !elements.incl.is_finite() {
        return Err(AnomalyError::NonFinite { field: "incl" });
    }
    if !(0.0..=PI).contains(&elements.incl) {
        return Err(AnomalyError::InconsistentElements { field: "incl" });
    }
    let angle = |value: f64, field: &'static str| {
        if !value.is_finite() {
            Err(AnomalyError::NonFinite { field })
        } else if !in_input_range(value, InputRange::Angle) {
            Err(AnomalyError::InconsistentElements { field })
        } else {
            Ok(zero_if_negligible(value, 1.0))
        }
    };
    let equatorial = is_equatorial(elements.incl);
    let circular = matches!(
        elements.orbit_type,
        OrbitType::CircularInclined | OrbitType::CircularEquatorial
    );
    if circular && ecc >= CIRCULAR_ECC_TOL {
        return Err(AnomalyError::InconsistentElements { field: "ecc" });
    }
    let start = match elements.orbit_type {
        OrbitType::CircularInclined => {
            if equatorial {
                return Err(AnomalyError::InconsistentElements { field: "incl" });
            }
            angle(elements.raan, "raan")?;
            angle(elements.arglat, "arglat")?
        }
        OrbitType::CircularEquatorial => {
            if !equatorial {
                return Err(AnomalyError::InconsistentElements { field: "incl" });
            }
            angle(elements.truelon, "truelon")?
        }
        OrbitType::EllipticalInclined => {
            angle(elements.raan, "raan")?;
            angle(elements.argp, "argp")?;
            angle(elements.nu, "nu")?
        }
        OrbitType::EllipticalEquatorial => {
            if !equatorial {
                return Err(AnomalyError::InconsistentElements { field: "incl" });
            }
            angle(elements.lonper, "lonper")?;
            angle(elements.nu, "nu")?
        }
    };

    let parabolic = !circular && is_parabolic(ecc);
    let elliptic = circular || !is_open_orbit(ecc);
    let a = elements.a;
    let a_ok = if parabolic {
        a.is_infinite()
    } else {
        in_input_range(a, InputRange::Length) && (a > 0.0) == elliptic
    };
    if !a_ok {
        return Err(AnomalyError::InconsistentElements { field: "a" });
    }
    let m0 = if circular {
        reduce_centered_dd(start)
    } else {
        true_to_mean_dd(ecc, start)?
    };

    let mut out = *elements;
    let target = match elements.orbit_type {
        OrbitType::CircularInclined => &mut out.arglat,
        OrbitType::CircularEquatorial => &mut out.truelon,
        _ => &mut out.nu,
    };
    if dt == 0.0 {
        *target = normalize_angle_2pi(start);
        return Ok(out);
    }
    let finish = if parabolic {
        let m1 = m0.add(mean_motion_dt_dd(mu, elements.p, dt).double());
        if m1.0.abs() > MAX_OPEN_MEAN_ANOMALY {
            return Err(AnomalyError::InconsistentElements { field: "dt" });
        }
        mean_to_true_dd(ecc, m1)
    } else if elliptic {
        let dm = mean_motion_dt_dd(mu, a, dt);
        if !in_input_range(dm.0, InputRange::Angle) {
            return Err(AnomalyError::InconsistentElements { field: "dt" });
        }
        let m1 = reduce_dd_centered(m0.add(reduce_dd_centered(dm)));
        if circular {
            m1
        } else {
            mean_to_true_dd(ecc, m1)
        }
    } else {
        let m1 = m0.add(mean_motion_dt_dd(mu, -a, dt));
        if m1.0.abs() > MAX_OPEN_MEAN_ANOMALY {
            return Err(AnomalyError::InconsistentElements { field: "dt" });
        }
        mean_to_true_dd(ecc, m1)
    };
    *target = wrap_dd_2pi(finish);
    Ok(out)
}
