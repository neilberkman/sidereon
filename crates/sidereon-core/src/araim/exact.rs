//! Real numbers with proven bounds: the arithmetic under the ARAIM equations.
//!
//! Two number types implement [`Real`]:
//!
//! - [`Enclosure`]: a double-double value and an upper bound of its absolute
//!   error. It decides almost every comparison and rounding.
//! - [`Interval`]: a lower and an upper bound with a chosen number of
//!   significant bits and an unbounded exponent, or with every bit kept
//!   ([`Digits::ALL`]), where sums and products of doubles are exact.
//!
//! Every operation returns a set that contains the exact result for all values
//! in the sets of its operands. A comparison or a rounding that the set leaves
//! open returns [`Undecided`], and the caller repeats the evaluation with a
//! wider type. No result depends on how an intermediate value was rounded.
//!
//! The position solutions only take [`Arithmetic`], which a third type without
//! bounds has as well: the residues of `residue` show which numbers are equal.
//!
//! Sum, product and quotient of double-double values are Algorithms 6, 12 and 17
//! (with the product of Algorithm 9) of M. Joldes, J.-M. Muller and V. Popescu,
//! "Tight and rigorous error bounds for basic building blocks of double-word
//! arithmetic", ACM Transactions on Mathematical Software 44(2), 2017. With
//! `u = 2^-53`, Theorems 3.1, 5.4 and 7.1 bound their relative errors by
//! `3 u^2 + 13 u^3`, `5 u^2` and `15 u^2 + 56 u^3`; the code uses `4 u^2`,
//! `8 u^2` and `32 u^2`. The square root is one Newton step from the rounded
//! root `s`. Its error, `(x - s)^2 / (2 s)` for the root `x` and the roundings of
//! the step, stays below `8 u^2`.

use std::cmp::Ordering;
use std::fmt::Debug;
use std::sync::OnceLock;

use num_bigint::{BigInt, Sign};
use num_traits::{Signed, ToPrimitive, Zero};

use crate::astro::math::dyadic::{binary64_integer, round_binary64, BINARY64_SHIFT};
use crate::astro::math::exact::Dd;
use crate::astro::math::portable::{fma_exact, powi};

/// A comparison or a rounding that the available digits do not settle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Undecided;

/// What the linear algebra of the position solutions takes.
pub(super) trait Arithmetic: Clone + Debug {
    /// The working precision.
    type Context: Copy + Debug;

    /// The double itself.
    fn from_f64(context: Self::Context, value: f64) -> Self;
    /// `(sin(angle), cos(angle))`.
    fn sin_cos(context: Self::Context, angle: f64) -> (Self, Self);

    fn add(&self, rhs: &Self) -> Self;
    fn sub(&self, rhs: &Self) -> Self;
    fn mul(&self, rhs: &Self) -> Self;
    fn div(&self, rhs: &Self) -> Self;
    /// All values divided by one.
    fn quotients<const N: usize>(values: [Self; N], divisor: &Self) -> [Self; N] {
        values.map(|value| value.div(divisor))
    }
    fn mul_f64(&self, rhs: f64) -> Self;
    fn neg(&self) -> Self;
    fn square(&self) -> Self {
        self.mul(self)
    }
}

/// A set of real numbers that contains one exact value.
pub(super) trait Real: Arithmetic {
    /// The number of correct bits up to which more root iterations bring
    /// something.
    fn precision(context: Self::Context) -> f64;
    /// The precision that keeps sums and products of doubles exact, where the
    /// type has one.
    fn all_digits(context: Self::Context) -> Self::Context;
    /// The same precision without the rule that close values count as equal.
    fn without_equals(context: Self::Context) -> Self::Context;
    /// Whether no higher precision is left.
    fn is_widest(context: Self::Context) -> bool;
    /// The value at another precision.
    fn in_context(&self, context: Self::Context) -> Self;
    /// The value in the type with any number of digits, and back; `None` for a
    /// type without them.
    fn as_interval(&self) -> Option<&Interval>;
    fn from_interval(context: Self::Context, value: &Interval) -> Option<Self>;

    /// The set `[0, 2^exponent]`.
    fn zero_to_exp2(context: Self::Context, exponent: f64) -> Self;

    fn abs(&self) -> Self;
    /// The square root of a value that is known not to be negative.
    fn sqrt(&self) -> Self;
    /// The normal tail `Q(x) = P(X > x)` and the density at `x`. The bounds need
    /// not be closer than about `2^-bits` relative to the values.
    fn normal_tail(&self, bits: f64) -> (Self, Self);

    /// The normal tail of any argument as `m exp(-e)`, returned as `(m, e)`, with
    /// an `m` that does not underflow.
    fn scaled_tail(&self) -> (Self, Self);
    /// `1/2 - Q(x)`, with small relative bounds also next to zero.
    fn half_minus_tail(&self) -> Self;
    /// `exp(-self)` for a value that is not below about -1.
    fn exp_of_negative(&self) -> Self;

    /// One value of the set, without a width.
    fn midpoint(&self) -> Self;
    /// The set of all `x (1 + r)` with `|r| <= relative`.
    fn widened(&self, relative: f64) -> Self;
    /// An upper bound of the half width.
    fn radius(&self) -> f64;
    /// About the logarithm to base 2 of the half width, also where it is no
    /// double; not below it.
    fn ln2_radius(&self) -> f64;
    /// An upper bound of the magnitude.
    fn magnitude(&self) -> f64;
    /// About the value, for starting points only.
    fn approx(&self) -> f64;
    /// About the natural logarithm of a positive value, for starting points
    /// and for the choice of negligible terms only.
    fn approx_ln(&self) -> f64;

    /// The order of the value and zero.
    fn sign(&self) -> Result<Ordering, Undecided>;
    /// The nearest double, ties to even.
    fn nearest(&self) -> Result<f64, Undecided>;
    /// The smallest double that is not below the value or, with `strict`, the
    /// smallest double above it.
    fn round_up(&self, strict: bool) -> Result<f64, Undecided>;

    /// The order of the value and `rhs`.
    fn compare(&self, rhs: &Self) -> Result<Ordering, Undecided> {
        self.sub(rhs).sign()
    }
}

/// The doubles and the midpoints of two doubles at which the rounding of a value
/// changes and that the set does not exclude, each as a sum of two doubles. None
/// is negative.
pub(super) fn rounding_boundaries<T: Real>(context: T::Context, value: &T) -> Vec<(f64, f64)> {
    let near = value.approx();
    if !near.is_finite() {
        return Vec::new();
    }
    let above = 0.5 * (near.next_up() - near);
    let below = -0.5 * (near - near.next_down());
    let is_open = |&(high, low): &(f64, f64)| {
        let difference = value.sub(&T::from_f64(context, high));
        high >= 0.0 && difference.compare(&T::from_f64(context, low)) == Err(Undecided)
    };
    let mut boundaries = vec![(0.0, 0.0), (near, 0.0), (near, above), (near, below)];
    boundaries.retain(is_open);
    boundaries
}

/// `2^n` for a normal result.
const fn exp2(n: i32) -> f64 {
    f64::from_bits(((1023 + n) as u64) << 52)
}

// ---------------------------------------------------------------------------
// Double-double enclosures
// ---------------------------------------------------------------------------

const SUM_ERROR: f64 = exp2(-104);
const PRODUCT_ERROR: f64 = exp2(-103);
const QUOTIENT_ERROR: f64 = exp2(-101);
/// More than every absolute error that underflow adds to one operation.
const UNDERFLOW_ERROR: f64 = exp2(-1000);
/// Covers the roundings of an error bound itself.
const INFLATION: f64 = 1.0 + exp2(-50);
/// Bound of the absolute error of [`Dd::sin_cos`] up to [`MAX_DD_ANGLE`], whose
/// relative error is below `28 u^2`.
const SIN_COS_ERROR: f64 = exp2(-96);
const MAX_DD_ANGLE: f64 = 100.0;

/// The value `hi + lo` with an absolute error of at most `err`.
#[derive(Debug, Clone, Copy)]
pub(super) struct Enclosure {
    hi: f64,
    lo: f64,
    err: f64,
}

/// Tails that need fewer correct bits are evaluated in doubles.
const COARSE_TAIL_BITS: f64 = 40.0;
/// Double-double tails up to an argument of 36 have this many correct bits.
const FINE_TAIL_BITS: f64 = 84.0;
/// An argument with fewer correct bits comes from double-double arithmetic.
const DOUBLE_DOUBLE_BITS: f64 = 112.0;

/// `ln 2`, `1 / sqrt(2 pi)` and the reciprocal factorials.
const LN_2: Enclosure = constant(0x3fe6_2e42_fefa_39ef, 0x3c7a_bc9e_3b39_803f);
const INV_SQRT_2PI: Enclosure = constant(0x3fd9_8845_33d4_3651, 0xbc7c_bc0d_30eb_fd15);
const INV_FACTORIAL: [Enclosure; 6] = [
    constant(0x3f56_c16c_16c1_6c17, 0xbbef_49f4_9f49_f49f),
    constant(0x3f81_1111_1111_1111, 0x3c01_1111_1111_1111),
    constant(0x3fa5_5555_5555_5555, 0x3c45_5555_5555_5555),
    constant(0x3fc5_5555_5555_5555, 0x3c65_5555_5555_5555),
    Enclosure::point(0.5),
    Enclosure::point(1.0),
];

/// A constant below one whose two words are the nearest ones.
const fn constant(hi: u64, lo: u64) -> Enclosure {
    Enclosure {
        hi: f64::from_bits(hi),
        lo: f64::from_bits(lo),
        err: exp2(-106),
    }
}

#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, fma_exact(a, b, -p))
}

impl Enclosure {
    /// A value that no computation can use.
    const UNBOUNDED: Self = Self {
        hi: 0.0,
        lo: 0.0,
        err: f64::INFINITY,
    };

    const fn point(value: f64) -> Self {
        Self {
            hi: value,
            lo: 0.0,
            err: 0.0,
        }
    }

    /// The double `value` with an absolute error of at most `err`.
    const fn around(value: f64, err: f64) -> Self {
        Self {
            hi: value,
            lo: 0.0,
            err,
        }
    }

    #[inline(always)]
    fn is_double(self) -> bool {
        self.lo == 0.0 && self.err == 0.0
    }

    /// Whether the value is exactly zero.
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.hi == 0.0 && self.is_double()
    }

    #[inline(always)]
    fn plus(self, rhs: Self) -> Self {
        if self.is_double() && rhs.is_double() {
            let s = Dd::sum(self.hi, rhs.hi);
            return Self {
                hi: s.hi,
                lo: s.lo,
                err: 0.0,
            };
        }
        let s = Dd::new(self.hi, self.lo) + Dd::new(rhs.hi, rhs.lo);
        Self {
            hi: s.hi,
            lo: s.lo,
            err: (self.err + rhs.err + s.hi.abs() * SUM_ERROR + UNDERFLOW_ERROR) * INFLATION,
        }
    }

    #[inline(always)]
    fn minus(self, rhs: Self) -> Self {
        self.plus(rhs.negated())
    }

    #[inline(always)]
    fn negated(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
            err: self.err,
        }
    }

    #[inline(always)]
    fn times(self, rhs: Self) -> Self {
        let (p, e) = two_prod(self.hi, rhs.hi);
        if self.is_double() && rhs.is_double() && (p.abs() > exp2(-900) || p == 0.0) {
            // A product that underflows to zero is no exact zero.
            let exact = p != 0.0 || self.hi == 0.0 || rhs.hi == 0.0;
            return Self {
                hi: p,
                lo: e,
                err: if exact { 0.0 } else { UNDERFLOW_ERROR },
            };
        }
        if p == 0.0 && (self.is_zero() || rhs.is_zero()) {
            return Self::point(0.0);
        }
        let cross = fma_exact(
            self.lo,
            rhs.hi,
            fma_exact(self.hi, rhs.lo, self.lo * rhs.lo),
        );
        let r = Dd::fast_sum(p, e + cross);
        Self {
            hi: r.hi,
            lo: r.lo,
            err: (self.hi.abs() * rhs.err
                + (rhs.hi.abs() + rhs.err) * self.err
                + p.abs() * PRODUCT_ERROR
                + UNDERFLOW_ERROR)
                * INFLATION,
        }
    }

    /// The product with a power of two whose result stays normal.
    #[inline(always)]
    fn scaled(self, power: f64) -> Self {
        Self {
            hi: self.hi * power,
            lo: self.lo * power,
            err: self.err * power.abs() + UNDERFLOW_ERROR,
        }
    }

    #[inline(always)]
    fn over(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        let (p, e) = two_prod(rhs.hi, q);
        let r = Dd::fast_sum(p, fma_exact(rhs.lo, q, e));
        let t = ((self.hi - r.hi) + (self.lo - r.lo)) / rhs.hi;
        let z = Dd::fast_sum(q, t);
        let smallest = rhs.hi.abs() * (1.0 - exp2(-50)) - rhs.err;
        let err = if smallest > 0.0 {
            ((self.err + z.hi.abs() * rhs.err + UNDERFLOW_ERROR) / smallest
                + z.hi.abs() * QUOTIENT_ERROR
                + UNDERFLOW_ERROR)
                * INFLATION
        } else {
            f64::INFINITY
        };
        Self {
            hi: z.hi,
            lo: z.lo,
            err,
        }
    }

    /// `exp(self)` for a value of at most 1. Values below `exp(-650)` only get
    /// an upper bound.
    fn exp(self) -> Self {
        if self.err.is_nan() || self.err > 1.0e-3 || self.hi > 1.0 {
            return Self::UNBOUNDED;
        }
        if self.hi < -650.0 {
            return Self::around(0.0, exp2(-936));
        }
        // exp(x) = 2^(k / 64) exp(z), |z| < 0.0055.
        let k = libm::rint(self.hi * (64.0 * core::f64::consts::LOG2_E));
        let z = self.minus(LN_2.times(Self::point(k)).scaled(exp2(-6)));
        // The terms from z^7 / 7! on, relative to z^6. One double is enough for
        // them; the bound covers its roundings, z.lo and the terms from z^12 on.
        let x = z.hi;
        let tail = x
            * (1.0 / 5040.0
                + x * (1.0 / 40_320.0
                    + x * (1.0 / 362_880.0 + x * (1.0 / 3_628_800.0 + x / 39_916_800.0))));
        let tail_error =
            tail.abs() * exp2(-48) + z.err + powi(x.abs(), 6) * 2.1e-9 + UNDERFLOW_ERROR;
        let mut p = Self::around(tail, tail_error);
        for coefficient in INV_FACTORIAL {
            p = p.plus(coefficient);
            p = p.times(z);
        }
        let k = k as i32;
        let root = roots_of_two()[k.rem_euclid(64) as usize];
        p.times(root).plus(root).scaled(exp2(k.div_euclid(64)))
    }

    /// The tail and the density at the double `x`, evaluated in doubles.
    fn tail_at_double(x: f64) -> (Self, Self) {
        // `libm::exp` stays within one unit in the last place, and its argument
        // within 2^-53 of its magnitude.
        let density = INV_SQRT_2PI.hi * libm::exp(-0.5 * x * x);
        let relative = exp2(-50) + x * x * exp2(-53);
        let density = Self::around(density, density * relative + UNDERFLOW_ERROR);
        let size = x.abs();
        if size <= 2.0 {
            let (series, error) = tail_series_double(x * x, 0);
            let value = 0.5 - density.hi * x * series;
            let error = density.magnitude() * size * (error + series * exp2(-49))
                + density.err * size * series
                + exp2(-52);
            (Self::around(value, error * INFLATION), density)
        } else {
            let steps = ((260.0 / size + 40.0) / size) as usize + 8;
            let (fraction, error) = mills_denominator_double(size, steps, 0);
            let value = density.hi / fraction;
            let relative = relative + error / fraction + exp2(-51);
            let upper = Self::around(value, value * relative + UNDERFLOW_ERROR);
            if x > 0.0 {
                (upper, density)
            } else {
                (Self::point(1.0).minus(upper), density)
            }
        }
    }

    /// The tail and the density at the double-double `x` itself, without the
    /// error of `x`.
    fn tail_at_point(x: Self) -> (Self, Self) {
        let density = x.times(x).scaled(-0.5).exp().times(INV_SQRT_2PI);
        let upper = density.times(mills_ratio(x.magnitude_of()));
        if x.hi > 0.0 {
            (upper, density)
        } else {
            (Self::point(1.0).minus(upper), density)
        }
    }

    #[inline(always)]
    fn magnitude_of(self) -> Self {
        if self.hi < 0.0 {
            self.negated()
        } else {
            self
        }
    }

    /// The error with the rounding of the low word included.
    #[inline(always)]
    fn margin(self) -> f64 {
        self.err * INFLATION + self.hi.abs() * SUM_ERROR
    }
}

/// `2^(j / 64)`.
fn roots_of_two() -> &'static [Enclosure; 64] {
    static TABLE: OnceLock<[Enclosure; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut root = Enclosure::point(2.0);
        let mut table = [Enclosure::point(1.0); 64];
        for bit in (0..6).rev() {
            root = Real::sqrt(&root);
            for j in (0..64).filter(|j| j >> bit & 1 == 1) {
                table[j] = table[j].times(root);
            }
        }
        table
    })
}

/// The ratio `Q(x) / density(x)` for `0 <= x <= 38`.
///
/// It is `M(x) = int_0^inf exp(-x t - t^2 / 2) dt`, with `M' = x M - 1`. So the
/// coefficients of its Taylor series around `c` are
///
/// ```text
/// m_1 = c m_0 - 1,    m_(k+1) = (c m_k + m_(k-1)) / (k + 1)
/// ```
///
/// The centers are the multiples of 1/4.
struct MillsSeries {
    /// `m_0` to `m_9`.
    leading: [Dd; Self::LEADING],
    /// The next coefficients, for which doubles are enough.
    others: [f64; Self::OTHERS],
    /// Bound of the absolute error of the evaluation within 1/8 of the center.
    error: f64,
}

impl MillsSeries {
    const LEADING: usize = 10;
    const OTHERS: usize = 12;
    const LAST: usize = 38 * 4;

    fn new(center: f64) -> Self {
        // A little more than 1/8, for the low word of the argument.
        const REACH: f64 = 0.125 * (1.0 + exp2(-40));
        let x = Enclosure::point(center);
        let one = Enclosure::point(1.0);
        let ratio = if center <= SERIES_LIMIT {
            let density = x.times(x).scaled(-0.5).exp().times(INV_SQRT_2PI);
            let series = x.times(tail_series(x.times(x)));
            Enclosure::point(0.5).over(density).minus(series)
        } else {
            one.over(mills_denominator(x))
        };
        let mut series = Self {
            leading: [Dd::new(0.0, 0.0); Self::LEADING],
            others: [0.0; Self::OTHERS],
            error: 0.0,
        };
        let (mut previous, mut current) = (one.negated(), ratio);
        let mut power = 1.0;
        for k in 0..Self::LEADING + Self::OTHERS {
            // The roundings of ten steps in double-double arithmetic, or of
            // twelve steps in doubles with the rounded distance.
            let rounding = if k < Self::LEADING {
                series.leading[k] = Dd::new(current.hi, current.lo);
                exp2(-98)
            } else {
                series.others[k - Self::LEADING] = current.hi;
                exp2(-47)
            };
            series.error += (current.err + current.magnitude() * rounding) * power;
            power *= REACH;
            let next = x.times(current).plus(previous);
            (previous, current) = (current, next.over(Enclosure::point((k + 1) as f64)));
        }
        // The terms alternate for a positive distance, and the derivatives
        // decrease in magnitude with x. With n = 22, that of order n over n! is
        // below 2^((n - 1) / 2) Gamma((n + 1) / 2) / n! at zero and 1 / x^(n + 1).
        let least = (center - REACH).max(0.0);
        let left_out = (1.0 / powi(least.max(1.0e-3), 23)).min(1.6e-11);
        series.error = (series.error + left_out * power) * (1.0 + exp2(-40));
        series
    }

    fn at(center: usize) -> &'static Self {
        static SERIES: [OnceLock<MillsSeries>; MillsSeries::LAST + 1] =
            [const { OnceLock::new() }; MillsSeries::LAST + 1];
        SERIES[center].get_or_init(|| Self::new(0.25 * center as f64))
    }
}

/// See [`MillsSeries`]. The error of `x` is not included.
fn mills_ratio(x: Enclosure) -> Enclosure {
    let center = libm::rint(4.0 * x.hi).min(MillsSeries::LAST as f64);
    let series = MillsSeries::at(center as usize);
    // The first difference is exact, because the two are close to each other.
    let distance = Dd::sum(x.hi - 0.25 * center, x.lo);
    if distance.hi.abs() > 0.125 * (1.0 + exp2(-45)) {
        return Enclosure::point(1.0).over(mills_denominator(x));
    }
    let mut others = 0.0;
    for coefficient in series.others.iter().rev() {
        others = others * distance.hi + coefficient;
    }
    let mut sum = Dd::new(others, 0.0);
    for coefficient in series.leading.iter().rev() {
        let (product, error) = two_prod(sum.hi, distance.hi);
        let cross = fma_exact(sum.lo, distance.hi, sum.hi * distance.lo);
        sum = Dd::fast_sum(product, error + cross) + *coefficient;
    }
    Enclosure {
        hi: sum.hi,
        lo: sum.lo,
        err: series.error,
    }
}

/// Up to this argument the tail comes from the series around zero, above it
/// from the continued fraction.
const SERIES_LIMIT: f64 = 4.0;
/// Above this argument [`Real::scaled_tail`] splits off the exponential.
const SCALED_TAIL_FROM: f64 = 20.0;
const SERIES_TERMS: usize = 72;

/// `1 / (1 3 5 ... (2 k + 1))`.
fn odd_factorial_reciprocals() -> &'static [Enclosure; SERIES_TERMS] {
    static TABLE: OnceLock<[Enclosure; SERIES_TERMS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [Enclosure::point(1.0); SERIES_TERMS];
        for k in 1..SERIES_TERMS {
            table[k] = table[k - 1].over(Enclosure::point((2 * k + 1) as f64));
        }
        table
    })
}

/// `sum z^k / (1 3 5 ... (2 k + 1))`, so that
/// `Q(x) = 1/2 - x density(x) tail_series(x^2)`, for `0 <= z <= 16`.
fn tail_series(z: Enclosure) -> Enclosure {
    let table = odd_factorial_reciprocals();
    let doubles_from = (15.0 + 1.75 * z.hi) as usize;
    let (rest, error) = tail_series_double(z.hi, doubles_from);
    let mut sum = Enclosure::around(rest, error);
    for k in (0..doubles_from).rev() {
        sum = sum.times(z).plus(table[k]);
    }
    sum
}

/// `sum_{k >= from} z^(k - from) / (1 3 5 ... (2 k + 1))` in doubles, with a
/// bound of its absolute error.
fn tail_series_double(z: f64, from: usize) -> (f64, f64) {
    let table = odd_factorial_reciprocals();
    let terms = ((26.0 + 2.7 * z) as usize).min(SERIES_TERMS - 2);
    // Every term is positive, and the ratio of the terms left out is below 1/2.
    let left_out = 2.0 * powi(z, (terms + 1 - from) as i32) * table[terms + 1].hi;
    let mut sum = table[terms].hi;
    for k in (from..terms).rev() {
        sum = sum * z + table[k].hi;
    }
    (
        sum,
        sum * (3 * SERIES_TERMS) as f64 * exp2(-52) + left_out * INFLATION,
    )
}

/// `density(x) / Q(x) = x + 1/(x + 2/(x + 3/(x + ...)))` for `x > 4`. The numbers of
/// steps leave a relative error of about `1e-31`, and of about `1e-16` where the
/// steps in doubles end.
fn mills_denominator(x: Enclosure) -> Enclosure {
    let inverse = 1.0 / x.hi;
    let steps = ((1250.0 * inverse + 90.0) * inverse) as usize + 10;
    let wide_steps = ((350.0 * inverse + 45.0) * inverse) as usize + 5;
    let (center, error) = mills_denominator_double(x.hi, steps, wide_steps);
    let mut k = Enclosure::around(center, error);
    for n in (1..=wide_steps).rev() {
        k = x.plus(Enclosure::point(n as f64).over(k));
    }
    k
}

/// `x + (last + 1)/(x + (last + 2)/(x + ...))` in doubles, with a bound of its
/// absolute error, from `first` levels down.
fn mills_denominator_double(x: f64, first: usize, last: usize) -> (f64, f64) {
    // The value at any level n lies in [x, x + (n + 1) / x].
    let (mut low, mut high) = (x, x + (first + 1) as f64 / x);
    for n in ((last + 1)..=first).rev() {
        let n = n as f64;
        (low, high) = (x + n / high, x + n / low);
    }
    let center = 0.5 * (low + high);
    // One step adds two roundings and passes on at most the share
    // 1 - x / k of the relative error of the level k above it.
    let amplification = 1.0 + (first + 1) as f64 / (x * x);
    let error = 0.5 * (high - low).abs() + center * amplification * exp2(-50);
    (center, error * INFLATION)
}

impl Arithmetic for Enclosure {
    type Context = ();

    #[inline(always)]
    fn from_f64((): (), value: f64) -> Self {
        Self::point(value)
    }

    fn sin_cos((): (), angle: f64) -> (Self, Self) {
        if angle == 0.0 {
            return (Self::point(0.0), Self::point(1.0));
        }
        if angle.is_nan() || angle.abs() > MAX_DD_ANGLE {
            return (Self::UNBOUNDED, Self::UNBOUNDED);
        }
        let (sin, cos) = Dd::from(angle).sin_cos();
        [sin, cos]
            .map(|value| Self {
                hi: value.hi,
                lo: value.lo,
                err: SIN_COS_ERROR,
            })
            .into()
    }

    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        self.plus(*rhs)
    }

    #[inline(always)]
    fn sub(&self, rhs: &Self) -> Self {
        self.minus(*rhs)
    }

    #[inline(always)]
    fn mul(&self, rhs: &Self) -> Self {
        self.times(*rhs)
    }

    #[inline(always)]
    fn div(&self, rhs: &Self) -> Self {
        self.over(*rhs)
    }

    #[inline(always)]
    fn mul_f64(&self, rhs: f64) -> Self {
        self.times(Self::point(rhs))
    }

    #[inline(always)]
    fn neg(&self) -> Self {
        self.negated()
    }

    #[inline(always)]
    fn square(&self) -> Self {
        self.times(*self)
    }
}

impl Real for Enclosure {
    fn precision((): ()) -> f64 {
        80.0
    }

    fn all_digits((): ()) {}

    fn without_equals((): ()) {}

    fn is_widest((): ()) -> bool {
        false
    }

    #[inline(always)]
    fn in_context(&self, (): ()) -> Self {
        *self
    }

    fn as_interval(&self) -> Option<&Interval> {
        None
    }

    fn from_interval((): (), _: &Interval) -> Option<Self> {
        None
    }

    fn zero_to_exp2((): (), exponent: f64) -> Self {
        if exponent.is_nan() || exponent > 1000.0 {
            Self::UNBOUNDED
        } else {
            Self::around(0.0, exp2(libm::ceil(exponent).max(-990.0) as i32))
        }
    }

    #[inline(always)]
    fn abs(&self) -> Self {
        self.magnitude_of()
    }

    fn sqrt(&self) -> Self {
        if self.hi == 0.0 && self.err == 0.0 {
            return *self;
        }
        if self.hi * (1.0 - exp2(-50)) <= self.err || self.err.is_nan() {
            // The set reaches zero.
            let top = (self.hi.abs() + self.err).sqrt() * INFLATION;
            return Self::around(0.5 * top, 0.5 * top * INFLATION);
        }
        let x = self.hi.sqrt();
        let correction = (fma_exact(-x, x, self.hi) + self.lo) / (2.0 * x);
        let r = Dd::fast_sum(x, correction);
        Self {
            hi: r.hi,
            lo: r.lo,
            err: ((self.err + UNDERFLOW_ERROR) / x + x * PRODUCT_ERROR) * INFLATION,
        }
    }

    fn normal_tail(&self, bits: f64) -> (Self, Self) {
        let coarse = bits < COARSE_TAIL_BITS;
        let x = self.hi;
        if x - self.err > 38.0 {
            // Both are below exp(-38^2 / 2) < 2^-1041.
            let tiny = Self::around(0.0, UNDERFLOW_ERROR);
            return (tiny, tiny);
        }
        if x + self.err < -38.0 {
            let tiny = Self::around(0.0, UNDERFLOW_ERROR);
            return (Self::point(1.0).plus(tiny), tiny);
        }
        // In doubles the low word counts as error.
        let distance = if coarse {
            self.err + self.lo.abs()
        } else {
            self.err
        };
        // How much the density changes over the set, relative.
        let spread = 2.0 * (x.abs() + 1.0) * distance;
        if spread.is_nan() || spread > 1.0e-3 {
            // The tail decreases, so its ends are those of the set.
            let width = (self.err + self.lo.abs()) * INFLATION;
            let end = |at: f64| Self::point(at).normal_tail(bits).0;
            let (low, high) = ((x + width).next_up(), (x - width).next_down());
            let tail = if low.is_finite() && high.is_finite() {
                let (low, high) = (end(low), end(high));
                let middle = low.plus(high).scaled(0.5);
                let half = (high.hi - low.hi).abs() * 0.5 + (high.lo - low.lo).abs();
                let error = (middle.err + half + low.err + high.err) * INFLATION;
                Self {
                    err: error,
                    ..middle
                }
            } else {
                Self::around(0.5, 0.5)
            };
            return (tail, Self::around(0.25, 0.25));
        }
        let (mut tail, mut density) = if coarse {
            Self::tail_at_double(x)
        } else {
            Self::tail_at_point(Self { err: 0.0, ..*self })
        };
        let largest = density.magnitude();
        tail.err = (tail.err + largest * distance * 1.001) * INFLATION;
        density.err = (density.err + largest * spread) * INFLATION;
        (tail, density)
    }

    fn scaled_tail(&self) -> (Self, Self) {
        if self.hi - self.err <= SCALED_TAIL_FROM {
            return (self.normal_tail(f64::INFINITY).0, Self::point(0.0));
        }
        // The fraction changes less than its argument.
        let mut fraction = mills_denominator(Self { err: 0.0, ..*self });
        fraction.err = (fraction.err + self.err) * INFLATION;
        (INV_SQRT_2PI.over(fraction), self.square().scaled(0.5))
    }

    fn half_minus_tail(&self) -> Self {
        let point = Self { err: 0.0, ..*self };
        if self.hi.abs() > SERIES_LIMIT {
            return Self::point(0.5).minus(self.normal_tail(f64::INFINITY).0);
        }
        let density = point.times(point).scaled(-0.5).exp().times(INV_SQRT_2PI);
        let mut value = density.times(point.times(tail_series(point.times(point))));
        value.err = (value.err + 0.4 * self.err) * INFLATION;
        value
    }

    fn exp_of_negative(&self) -> Self {
        self.negated().exp()
    }

    #[inline(always)]
    fn midpoint(&self) -> Self {
        Self { err: 0.0, ..*self }
    }

    #[inline(always)]
    fn widened(&self, relative: f64) -> Self {
        Self {
            err: (self.err + (self.hi.abs() * INFLATION + self.err) * relative) * INFLATION,
            ..*self
        }
    }

    #[inline(always)]
    fn radius(&self) -> f64 {
        self.err
    }

    fn ln2_radius(&self) -> f64 {
        libm::log2(self.err)
    }

    #[inline(always)]
    fn magnitude(&self) -> f64 {
        (self.hi.abs() + self.err) * INFLATION
    }

    #[inline(always)]
    fn approx(&self) -> f64 {
        self.hi
    }

    fn approx_ln(&self) -> f64 {
        libm::log(self.hi)
    }

    #[inline(always)]
    fn sign(&self) -> Result<Ordering, Undecided> {
        if self.hi.abs() * (1.0 - exp2(-50)) > self.err {
            Ok(if self.hi > 0.0 {
                Ordering::Greater
            } else {
                Ordering::Less
            })
        } else if self.hi == 0.0 && self.err == 0.0 {
            Ok(Ordering::Equal)
        } else {
            Err(Undecided)
        }
    }

    #[inline(always)]
    fn nearest(&self) -> Result<f64, Undecided> {
        if self.err == 0.0 {
            return Ok(self.hi + self.lo);
        }
        let margin = self.margin();
        let low = self.hi + (self.lo - margin);
        let high = self.hi + (self.lo + margin);
        if low == high {
            Ok(low)
        } else {
            Err(Undecided)
        }
    }

    fn round_up(&self, strict: bool) -> Result<f64, Undecided> {
        if self.err == 0.0 {
            return Ok(if self.lo > 0.0 || (self.lo == 0.0 && strict) {
                self.hi.next_up()
            } else {
                self.hi
            });
        }
        let margin = self.margin();
        // Below this the neighbors of `hi` stay out of the set.
        if margin < self.hi.abs() * exp2(-56) {
            if self.lo + margin < 0.0 {
                return Ok(self.hi);
            }
            if self.lo - margin > 0.0 {
                return Ok(self.hi.next_up());
            }
        }
        Err(Undecided)
    }
}

// ---------------------------------------------------------------------------
// Intervals of any precision
// ---------------------------------------------------------------------------

/// The precision of an [`Interval`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Digits {
    /// Significant bits of both bounds; `None` keeps every bit.
    bits: Option<u64>,
    /// The number of bits to which two values have to agree to count as equal if
    /// the bounds do not separate them. The precision is at least 1,096 bits
    /// higher, for the digits that the linear algebra may lose (see `mhss`).
    /// `None` leaves their order open.
    equal_bits: Option<i64>,
}

impl Digits {
    /// Sums and products are exact. No other operation is available.
    pub(super) const ALL: Self = Self {
        bits: None,
        equal_bits: None,
    };
    /// The precisions to try, in this order, where [`Enclosure`] leaves a
    /// question open. The last two take values as equal that they do not
    /// separate; before that, 4096 bits are tried without this rule. The very
    /// last one is for numbers of the geometry that differ by so little that
    /// 4096 bits do not show it.
    pub(super) const WIDER: [Self; 7] = [
        Self::of(256),
        Self::of(512),
        Self::of(1024),
        Self::of(2048),
        Self::of(4096),
        Self {
            equal_bits: Some(3000),
            ..Self::of(4096)
        },
        Self::WIDEST,
    ];
    const WIDEST: Self = Self {
        equal_bits: Some(15_000),
        ..Self::of(16_384)
    };
    /// For the order of two numbers of the geometry that are known to differ.
    pub(super) const FINEST: Self = Self::of(65_536);

    const fn of(bits: u64) -> Self {
        Self {
            bits: Some(bits),
            equal_bits: None,
        }
    }

    /// Whether values may count as equal here although a higher precision is left.
    pub(super) fn may_equate_too_early(self) -> bool {
        self.equal_bits.is_some() && self != Self::WIDEST
    }

    fn count(self) -> u64 {
        self.bits.expect("a finite precision")
    }
}

/// `digits * 2^exponent`.
#[derive(Debug, Clone)]
struct Float {
    digits: BigInt,
    exponent: i64,
}

impl Float {
    fn zero() -> Self {
        Self {
            digits: BigInt::ZERO,
            exponent: 0,
        }
    }

    fn integer(value: i64) -> Self {
        Self {
            digits: BigInt::from(value),
            exponent: 0,
        }
    }

    fn power_of_two(exponent: i64) -> Self {
        Self {
            digits: BigInt::from(1),
            exponent,
        }
    }

    fn from_f64(value: f64) -> Self {
        let (digits, shift) = binary64_integer(value).expect("a finite double");
        Self {
            digits: BigInt::from(digits),
            exponent: shift as i64 - BINARY64_SHIFT as i64,
        }
    }

    fn is_zero(&self) -> bool {
        self.digits.is_zero()
    }

    /// The exponent of the power of two just above the magnitude.
    fn top(&self) -> i64 {
        self.digits.bits() as i64 + self.exponent
    }

    /// Whether the magnitude is below `2^exponent`.
    fn is_below_exp2(&self, exponent: i64) -> bool {
        self.is_zero() || self.top() <= exponent
    }

    /// Round to `digits` toward plus or minus infinity.
    fn rounded(mut self, digits: Digits, up: bool) -> Self {
        let Some(bits) = digits.bits else {
            // Exact values keep only their significant bits.
            if let Some(zeros) = self.digits.trailing_zeros().filter(|&zeros| zeros > 0) {
                self.digits >>= zeros;
                self.exponent += zeros as i64;
            }
            return self;
        };
        let excess = self.digits.bits().saturating_sub(bits);
        if excess > 0 {
            let (sign, magnitude) = self.digits.into_parts();
            let inexact = magnitude
                .trailing_zeros()
                .is_some_and(|zeros| zeros < excess);
            let mut kept = magnitude >> excess;
            if inexact && up == (sign == Sign::Plus) {
                kept += 1_u32;
            }
            self.digits = BigInt::from_biguint(sign, kept);
            self.exponent += excess as i64;
        }
        self
    }

    fn negated(&self) -> Self {
        Self {
            digits: -&self.digits,
            exponent: self.exponent,
        }
    }

    fn scaled(&self, power: i64) -> Self {
        Self {
            digits: self.digits.clone(),
            exponent: self.exponent + power,
        }
    }

    fn sum(&self, rhs: &Self, digits: Digits, up: bool) -> Self {
        if self.is_zero() {
            return rhs.clone().rounded(digits, up);
        }
        if rhs.is_zero() {
            return self.clone().rounded(digits, up);
        }
        let (large, small) = if self.top() >= rhs.top() {
            (self, rhs)
        } else {
            (rhs, self)
        };
        if let Some(bits) = digits.bits {
            let gap = large.top() - small.top();
            if gap > 2 * bits as i64 + 8 {
                // `small` only moves the result to the next representable value.
                if up != small.digits.is_positive() {
                    return large.clone().rounded(digits, up);
                }
                let step = Self {
                    digits: BigInt::from(if up { 1 } else { -1 }),
                    exponent: large.top() - 2 * bits as i64 - 4,
                };
                return large.sum(&step, digits, up);
            }
        }
        let exponent = large.exponent.min(small.exponent);
        let digits_sum = (&large.digits << (large.exponent - exponent) as u64)
            + (&small.digits << (small.exponent - exponent) as u64);
        Self {
            digits: digits_sum,
            exponent,
        }
        .rounded(digits, up)
    }

    fn product(&self, rhs: &Self) -> Self {
        Self {
            digits: &self.digits * &rhs.digits,
            exponent: self.exponent + rhs.exponent,
        }
    }

    fn quotient(&self, rhs: &Self, digits: Digits, up: bool) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let wanted = digits.count() + 2 + rhs.digits.bits();
        let shift = wanted.saturating_sub(self.digits.bits());
        let numerator = &self.digits << shift;
        let mut quotient = &numerator / &rhs.digits;
        let remainder = numerator - &quotient * &rhs.digits;
        if !remainder.is_zero() {
            // The quotient is truncated toward zero; add the lost part back as
            // one more bit.
            let positive = self.digits.is_positive() == rhs.digits.is_positive();
            quotient = (quotient << 1) + if positive { 1 } else { -1 };
            return Self {
                digits: quotient,
                exponent: self.exponent - shift as i64 - rhs.exponent - 1,
            }
            .rounded(digits, up);
        }
        Self {
            digits: quotient,
            exponent: self.exponent - shift as i64 - rhs.exponent,
        }
        .rounded(digits, up)
    }

    /// The square root of a value that is not negative.
    fn root(&self, digits: Digits, up: bool) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let mut shift = (2 * digits.count() + 4).saturating_sub(self.digits.bits());
        if (self.exponent - shift as i64).rem_euclid(2) == 1 {
            shift += 1;
        }
        let radicand = &self.digits << shift;
        let mut root = radicand.sqrt();
        let mut exponent = (self.exponent - shift as i64) / 2;
        if &root * &root != radicand {
            root = (root << 1) + 1;
            exponent -= 1;
        }
        Self {
            digits: root,
            exponent,
        }
        .rounded(digits, up)
    }

    fn order(&self, rhs: &Self) -> Ordering {
        let sign = |value: &Self| value.digits.signum().to_i32().unwrap_or(0);
        sign(self).cmp(&sign(rhs)).then_with(|| {
            if self.is_zero() {
                return Ordering::Equal;
            }
            let magnitude = self.top().cmp(&rhs.top()).then_with(|| {
                let exponent = self.exponent.min(rhs.exponent);
                (self.digits.magnitude() << (self.exponent - exponent) as u64)
                    .cmp(&(rhs.digits.magnitude() << (rhs.exponent - exponent) as u64))
            });
            if self.digits.is_positive() {
                magnitude
            } else {
                magnitude.reverse()
            }
        })
    }

    /// The nearest double, ties to even.
    fn nearest(&self) -> f64 {
        let sign = if self.digits.is_negative() { -1.0 } else { 1.0 };
        if self.is_zero() || self.top() < -1080 {
            0.0
        } else if self.top() > 1024 {
            sign * f64::INFINITY
        } else if self.exponent <= 0 {
            round_binary64(&self.digits, (-self.exponent) as usize)
        } else {
            round_binary64(&(&self.digits << self.exponent as u64), 0)
        }
    }

    /// The smallest double not below the value or, with `strict`, above it.
    fn double_above(&self, strict: bool) -> f64 {
        let nearest = self.nearest();
        if !nearest.is_finite() {
            return if nearest > 0.0 { nearest } else { f64::MIN };
        }
        match Self::from_f64(nearest).order(self) {
            Ordering::Less => nearest.next_up(),
            Ordering::Equal if strict => nearest.next_up(),
            _ => nearest,
        }
    }

    /// `(m, e)` with the value close to `m 2^e` and `1/2 <= |m| < 1`.
    fn split(&self) -> (f64, i64) {
        if self.is_zero() {
            return (0.0, 0);
        }
        let top = self.top();
        (self.scaled(-top).nearest(), top)
    }
}

/// All real numbers from `low` to `high`, or every real number where a bound is
/// missing.
#[derive(Debug, Clone)]
pub(super) struct Interval {
    bounds: Option<(Float, Float)>,
    digits: Digits,
}

/// `pi` and `ln 2` to a number of bits.
#[derive(Debug, Clone)]
struct Constants {
    pi: Interval,
    ln_2: Interval,
}

impl Constants {
    fn new(digits: Digits) -> Self {
        // Machin's formula, and its counterpart for ln 2.
        let pi = Interval::arctangent(5, digits, true)
            .times_integer(16)
            .sub(&Interval::arctangent(239, digits, true).times_integer(4));
        let ln_2 = Interval::arctangent(26, digits, false)
            .times_integer(18)
            .sub(&Interval::arctangent(4801, digits, false).times_integer(2))
            .add(&Interval::arctangent(8749, digits, false).times_integer(8));
        Self { pi, ln_2 }
    }

    /// The constants, computed once for each precision in [`Digits::WIDER`] and
    /// for [`Digits::FINEST`].
    fn at(digits: Digits) -> Self {
        const COUNT: usize = Digits::WIDER.len();
        static CACHE: [OnceLock<Constants>; COUNT + 1] = [const { OnceLock::new() }; COUNT + 1];
        let mut wider = Digits::WIDER.iter();
        let index = wider.position(|wider| wider.bits >= digits.bits);
        let (index, wider) = index.map_or((COUNT, Digits::FINEST), |i| (i, Digits::WIDER[i]));
        let known = CACHE[index].get_or_init(|| Self::new(wider));
        Self {
            pi: known.pi.in_context(digits),
            ln_2: known.ln_2.in_context(digits),
        }
    }
}

impl Interval {
    const fn unbounded(digits: Digits) -> Self {
        Self {
            bounds: None,
            digits,
        }
    }

    fn point(value: Float, digits: Digits) -> Self {
        Self::between(value.clone(), value, digits)
    }

    fn between(low: Float, high: Float, digits: Digits) -> Self {
        Self {
            bounds: Some((low.rounded(digits, false), high.rounded(digits, true))),
            digits,
        }
    }

    fn integer(value: i64, digits: Digits) -> Self {
        Self::point(Float::integer(value), digits)
    }

    fn map2(
        &self,
        rhs: &Self,
        f: impl Fn(&(Float, Float), &(Float, Float)) -> (Float, Float),
    ) -> Self {
        Self {
            bounds: self
                .bounds
                .as_ref()
                .zip(rhs.bounds.as_ref())
                .map(|(a, b)| f(a, b)),
            digits: self.digits,
        }
    }

    fn times_integer(&self, factor: i64) -> Self {
        self.mul(&Self::integer(factor, self.digits))
    }

    fn over_integer(&self, divisor: i64) -> Self {
        self.div(&Self::integer(divisor, self.digits))
    }

    fn scaled(&self, power: i64) -> Self {
        Self {
            bounds: self
                .bounds
                .as_ref()
                .map(|(low, high)| (low.scaled(power), high.scaled(power))),
            digits: self.digits,
        }
    }

    /// The set `[-m, m]` with `m` the largest magnitude of the value.
    fn symmetric(&self) -> Self {
        let digits = self.digits;
        self.map2(self, |(low, high), _| {
            let top = if low.negated().order(high) == Ordering::Greater {
                low.negated()
            } else {
                high.clone()
            };
            (top.negated().rounded(digits, false), top)
        })
    }

    /// The exponent of a power of two that is not below the magnitude.
    fn top(&self) -> i64 {
        self.bounds.as_ref().map_or(i64::MAX, |(low, high)| {
            [low, high]
                .into_iter()
                .filter(|bound| !bound.is_zero())
                .map(Float::top)
                .max()
                .unwrap_or(i64::MIN / 4)
        })
    }

    /// `arctan(1 / n)` or, without `alternating`, `artanh(1 / n)`.
    fn arctangent(n: i64, digits: Digits, alternating: bool) -> Self {
        let limit = -(digits.count() as i64) - 8;
        let mut power = Self::integer(1, digits).over_integer(n);
        let mut sum = power.clone();
        let mut k = 1;
        while power.top() > limit {
            power = power.over_integer(n * n);
            let term = power.over_integer(2 * k + 1);
            sum = if alternating && k % 2 == 1 {
                sum.sub(&term)
            } else {
                sum.add(&term)
            };
            k += 1;
        }
        // The terms left out are together smaller than the last one.
        sum.add(&power.symmetric())
    }

    /// `exp(self)`.
    fn exp(&self) -> Self {
        let digits = self.digits;
        let k = libm::rint(self.approx() * core::f64::consts::LOG2_E);
        if self.bounds.is_none() || k.is_nan() || k.abs() > exp2(50) {
            return Self::unbounded(digits);
        }
        let k = k as i64;
        let halvings = 8 + digits.count() as i64 / 32;
        let z = self
            .sub(&Constants::at(digits).ln_2.times_integer(k))
            .scaled(-halvings);
        let limit = -(digits.count() as i64) - 8 - halvings;
        let mut term = z.clone();
        let mut sum = z.clone();
        let mut n = 2;
        while term.top() > limit {
            term = term.mul(&z).over_integer(n);
            sum = sum.add(&term);
            n += 1;
        }
        sum = sum.add(&term.symmetric());
        let two = Self::integer(2, digits);
        for _ in 0..halvings {
            sum = sum.mul(&sum.add(&two));
        }
        sum.add(&Self::integer(1, digits)).scaled(k)
    }

    /// `(sin(self), cos(self))` for a magnitude below 1.
    fn sin_cos_small(&self) -> (Self, Self) {
        let digits = self.digits;
        let limit = -(digits.count() as i64) - 8;
        let mut sums = [Self::integer(1, digits), self.clone()];
        let mut term = self.clone();
        let mut n = 1;
        while term.top() > limit {
            n += 1;
            term = term.mul(self).over_integer(n);
            let index = (n % 2) as usize;
            sums[index] = if n % 4 < 2 {
                sums[index].add(&term)
            } else {
                sums[index].sub(&term)
            };
        }
        let rest = term.symmetric();
        (sums[1].add(&rest), sums[0].add(&rest))
    }

    /// The normal density.
    fn density(&self) -> Self {
        let two_pi = Constants::at(self.digits).pi.scaled(1);
        self.square().scaled(-1).neg().exp().div(&two_pi.sqrt())
    }

    /// `1/2 - Q(x)` for `|x| <= 8` from the series around zero, whose terms are
    /// all positive.
    fn series_near_zero(&self, density: &Self) -> Self {
        let digits = self.digits;
        let z = self.square();
        let limit = -(digits.count() as i64) - 8;
        let mut term = Self::integer(1, digits);
        let mut sum = term.clone();
        let mut k = 1;
        // From 2 k + 1 > 128 on the terms at least halve.
        while term.top() > limit || k < 64 {
            term = term.mul(&z).over_integer(2 * k + 1);
            sum = sum.add(&term);
            k += 1;
        }
        sum = sum.add(&term.symmetric());
        density.mul(self).mul(&sum)
    }

    fn tail_near_zero(&self, density: &Self) -> Self {
        let half = Self::integer(1, self.digits).scaled(-1);
        half.sub(&self.series_near_zero(density))
    }

    /// The tail for `x > 8` from its continued fraction.
    fn tail_far(&self, density: &Self) -> Self {
        let digits = self.digits;
        // About where the relative error exp(-2 x sqrt(steps)) reaches the
        // precision; more steps where that was too few.
        let root = digits.count() as f64 * core::f64::consts::LN_2 / (2.0 * self.approx());
        let mut steps = (root * root) as i64 + 16;
        let k = loop {
            // The fraction from any level n on lies in [x, x + (n + 1) / x].
            let rest = Self::integer(steps + 1, digits).div(self);
            let mut k = self.map2(&self.add(&rest), |(low, _), (_, high)| {
                (low.clone(), high.clone())
            });
            for n in (1..=steps).rev() {
                k = self.add(&Self::integer(n, digits).div(&k));
            }
            let wanted = libm::log2(k.magnitude()) - Self::precision(digits);
            if k.ln2_radius() <= wanted.max(1.0 + self.ln2_radius()) || steps > 100_000 {
                break k;
            }
            steps *= 2;
        };
        density.div(&k)
    }

    /// The value as a double-double enclosure, for magnitudes that a double can
    /// hold.
    pub(super) fn enclosed(&self) -> Enclosure {
        let hi = self.approx();
        let rest = self.sub(&Self::from_f64(self.digits, hi));
        let lo = rest.approx();
        let err = rest.sub(&Self::from_f64(self.digits, lo)).magnitude();
        let Dd { hi, lo } = Dd::sum(hi, lo);
        Enclosure { hi, lo, err }
    }

    pub(super) fn from_enclosure(digits: Digits, value: Enclosure) -> Self {
        if !(value.hi.is_finite() && value.lo.is_finite() && value.err.is_finite()) {
            return Self::unbounded(digits);
        }
        let error = Self::from_f64(digits, value.err).symmetric();
        Self::from_f64(digits, value.hi)
            .add(&Self::from_f64(digits, value.lo))
            .add(&error)
    }

    /// Whether the relative width is below about `2^-bits`.
    pub(super) fn has_bits(&self, bits: i64) -> bool {
        self.bounds.as_ref().is_some_and(|(low, high)| {
            let width = high.sum(&low.negated(), self.digits, true);
            width.is_below_exp2(self.top().saturating_sub(bits))
        })
    }

    /// Whether the bounds agree so far that the value counts as equal to a
    /// number between them. They are taken relative to `magnitude`.
    fn counts_as_equal(&self, magnitude: i64) -> bool {
        let Some(((low, high), bits)) = self.bounds.as_ref().zip(self.digits.equal_bits) else {
            return false;
        };
        let width = high.sum(&low.negated(), self.digits, true);
        width.is_below_exp2(magnitude - bits)
    }

    fn decide(&self, low: f64, high: f64, if_equal: impl Fn() -> f64) -> Result<f64, Undecided> {
        if low == high {
            Ok(low)
        } else if self.counts_as_equal(self.top().max(0)) {
            Ok(if_equal())
        } else {
            Err(Undecided)
        }
    }
}

impl Arithmetic for Interval {
    type Context = Digits;

    fn from_f64(digits: Digits, value: f64) -> Self {
        Self::point(Float::from_f64(value), digits)
    }

    fn sin_cos(digits: Digits, angle: f64) -> (Self, Self) {
        if angle == 0.0 {
            return (Self::integer(0, digits), Self::integer(1, digits));
        }
        // The multiple of pi/2 to take off needs as many more bits as the angle
        // has in front of the binary point.
        let extra = (libm::ilogb(angle).max(0)) as u64;
        let wide = Digits {
            bits: Some(digits.count() + extra + 8),
            equal_bits: None,
        };
        let half_pi = if extra == 0 {
            Constants::at(digits).pi.in_context(wide)
        } else {
            Constants::new(wide).pi
        }
        .scaled(-1);
        let x = Self::from_f64(wide, angle);
        let turns = match &x.div(&half_pi).bounds {
            Some((low, _)) => {
                // Round to an integer; either neighbor of a tie is as good.
                let half = Float::power_of_two(-1);
                let shifted = low.sum(&half, wide, false);
                if shifted.exponent >= 0 {
                    shifted.digits << shifted.exponent as u64
                } else {
                    let below = (-shifted.exponent) as u64;
                    let (sign, magnitude) = shifted.digits.into_parts();
                    let whole = &magnitude >> below;
                    if sign == Sign::Minus && (&whole << below) != magnitude {
                        -BigInt::from(whole + 1_u32)
                    } else {
                        BigInt::from_biguint(sign, whole)
                    }
                }
            }
            None => return (Self::unbounded(digits), Self::unbounded(digits)),
        };
        let quadrant = ((&turns % 4_i32 + 4_i32) % 4_i32).to_i32().unwrap_or(0);
        let multiple = Self::between(
            Float {
                digits: turns.clone(),
                exponent: 0,
            },
            Float {
                digits: turns,
                exponent: 0,
            },
            Digits::ALL,
        );
        let multiple = Self {
            digits: wide,
            ..multiple
        };
        let rest = x.sub(&multiple.mul(&half_pi)).in_context(digits);
        let (sin, cos) = rest.sin_cos_small();
        match quadrant {
            0 => (sin, cos),
            1 => (cos, sin.neg()),
            2 => (sin.neg(), cos.neg()),
            _ => (cos.neg(), sin),
        }
    }

    fn add(&self, rhs: &Self) -> Self {
        let digits = self.digits;
        self.map2(rhs, |a, b| {
            (a.0.sum(&b.0, digits, false), a.1.sum(&b.1, digits, true))
        })
    }

    fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    fn mul(&self, rhs: &Self) -> Self {
        let digits = self.digits;
        self.map2(rhs, |a, b| {
            if digits.bits.is_none() {
                let product = a.0.product(&b.0).rounded(digits, false);
                return (product.clone(), product);
            }
            let (low, high) = if !a.0.digits.is_negative() && !b.0.digits.is_negative() {
                (a.0.product(&b.0), a.1.product(&b.1))
            } else {
                let mut products = [
                    a.0.product(&b.0),
                    a.0.product(&b.1),
                    a.1.product(&b.0),
                    a.1.product(&b.1),
                ];
                products.sort_by(Float::order);
                let [low, _, _, high] = products;
                (low, high)
            };
            (low.rounded(digits, false), high.rounded(digits, true))
        })
    }

    fn div(&self, rhs: &Self) -> Self {
        let digits = self.digits;
        let Some((low, high)) = &rhs.bounds else {
            return Self::unbounded(digits);
        };
        if high.digits.is_negative() {
            return self.neg().div(&rhs.neg());
        }
        if !low.digits.is_positive() {
            return Self::unbounded(digits);
        }
        // The divisor is positive, so the signs of the bounds of the dividend
        // tell which quotient is the smallest and which the largest.
        self.map2(rhs, |a, b| {
            let below = if a.0.digits.is_negative() { &b.0 } else { &b.1 };
            let above = if a.1.digits.is_negative() { &b.1 } else { &b.0 };
            (
                a.0.quotient(below, digits, false),
                a.1.quotient(above, digits, true),
            )
        })
    }

    fn mul_f64(&self, rhs: f64) -> Self {
        self.mul(&Self::from_f64(self.digits, rhs))
    }

    fn neg(&self) -> Self {
        Self {
            bounds: self
                .bounds
                .as_ref()
                .map(|(low, high)| (high.negated(), low.negated())),
            digits: self.digits,
        }
    }

    fn square(&self) -> Self {
        let magnitude = self.abs();
        magnitude.mul(&magnitude)
    }
}

impl Real for Interval {
    fn precision(digits: Digits) -> f64 {
        digits.count() as f64 - 48.0
    }

    fn all_digits(_: Digits) -> Digits {
        Digits::ALL
    }

    fn without_equals(digits: Digits) -> Digits {
        Digits {
            equal_bits: None,
            ..digits
        }
    }

    fn is_widest(digits: Digits) -> bool {
        digits == Digits::WIDEST
    }

    fn as_interval(&self) -> Option<&Interval> {
        Some(self)
    }

    fn from_interval(digits: Digits, value: &Interval) -> Option<Self> {
        Some(value.in_context(digits))
    }

    fn in_context(&self, digits: Digits) -> Self {
        match &self.bounds {
            Some((low, high)) => Self::between(low.clone(), high.clone(), digits),
            None => Self::unbounded(digits),
        }
    }

    fn zero_to_exp2(digits: Digits, exponent: f64) -> Self {
        let exponent = libm::ceil(exponent).max(-exp2(60)) as i64;
        Self::between(Float::zero(), Float::power_of_two(exponent), digits)
    }

    fn compare(&self, rhs: &Self) -> Result<Ordering, Undecided> {
        let difference = self.sub(rhs);
        difference.sign().or_else(|Undecided| {
            if self.top() > i64::MIN / 4 && difference.counts_as_equal(self.top()) {
                Ok(Ordering::Equal)
            } else {
                Err(Undecided)
            }
        })
    }

    fn abs(&self) -> Self {
        match &self.bounds {
            Some((low, _)) if !low.digits.is_negative() => self.clone(),
            Some((_, high)) if !high.digits.is_positive() => self.neg(),
            Some(_) => self
                .symmetric()
                .map2(self, |(_, high), _| (Float::zero(), high.clone())),
            None => self.clone(),
        }
    }

    fn sqrt(&self) -> Self {
        let digits = self.digits;
        self.map2(self, |(low, high), _| {
            let low = if low.digits.is_negative() {
                Float::zero()
            } else {
                low.root(digits, false)
            };
            (low, high.root(digits, true))
        })
    }

    fn normal_tail(&self, bits: f64) -> (Self, Self) {
        let digits = self.digits;
        let radius = self.radius();
        let least = self.approx() - radius;
        if least > 2000.0 {
            // Both are below exp(-x^2 / 2) < 2^-2_880_000. What a target leaves
            // for the tails is a sum of products of the given doubles and thus
            // far larger, so no caller needs more digits.
            let exponent = -0.5 * least * least * 0.999 * core::f64::consts::LOG2_E;
            let bound = Self::zero_to_exp2(digits, exponent);
            return (bound.clone(), bound);
        }
        if self.bounds.is_none() || radius.is_nan() || radius * (self.magnitude() + 1.0) > 1.0e-3 {
            let one = |exponent| Self::zero_to_exp2(digits, exponent);
            return (one(0.0), one(-1.0));
        }
        // More digits than the argument has do not help, and for an argument from
        // double-double arithmetic its tails are close enough.
        let own = 8.0 - self.ln2_radius() - libm::log2(self.magnitude() + 1.0);
        let bits = if own < DOUBLE_DOUBLE_BITS {
            bits.min(FINE_TAIL_BITS)
        } else {
            bits.min(own)
        };
        if bits <= FINE_TAIL_BITS && self.magnitude() < 36.0 {
            let (tail, density) = self.enclosed().normal_tail(bits);
            return (
                Self::from_enclosure(digits, tail),
                Self::from_enclosure(digits, density),
            );
        }
        let fewer = libm::ceil((bits + 80.0) / 64.0) * 64.0;
        if fewer < digits.count() as f64 {
            let fewer = Digits {
                bits: Some(fewer.max(128.0) as u64),
                equal_bits: None,
            };
            let (tail, density) = self.in_context(fewer).normal_tail(f64::INFINITY);
            return (tail.in_context(digits), density.in_context(digits));
        }
        let density = self.density();
        let x = self.approx();
        let tail = if x.abs() <= 8.0 {
            self.tail_near_zero(&density)
        } else if x > 0.0 {
            self.tail_far(&density)
        } else {
            Self::integer(1, digits).sub(&self.neg().tail_far(&density))
        };
        (tail, density)
    }

    fn scaled_tail(&self) -> (Self, Self) {
        let digits = self.digits;
        let least = self.approx() - self.radius();
        if least.is_nan() || least <= SCALED_TAIL_FROM {
            let tail = self.normal_tail(f64::INFINITY).0;
            return (tail, Self::integer(0, digits));
        }
        let two_pi = Constants::at(digits).pi.scaled(1);
        let inverse = Self::integer(1, digits).div(&two_pi.sqrt());
        (self.tail_far(&inverse), self.square().scaled(-1))
    }

    fn half_minus_tail(&self) -> Self {
        let digits = self.digits;
        if self.magnitude() > 8.0 {
            let half = Self::integer(1, digits).scaled(-1);
            return half.sub(&self.normal_tail(f64::INFINITY).0);
        }
        self.series_near_zero(&self.density())
    }

    fn exp_of_negative(&self) -> Self {
        // Far beyond every other number.
        const NOTHING: f64 = exp2(49);
        if self.approx() - self.radius() > NOTHING {
            return Self::zero_to_exp2(self.digits, -NOTHING);
        }
        self.neg().exp()
    }

    fn midpoint(&self) -> Self {
        match &self.bounds {
            Some((low, high)) => {
                let middle = low.sum(high, self.digits, false).scaled(-1);
                Self::point(middle, self.digits)
            }
            None => self.clone(),
        }
    }

    fn widened(&self, relative: f64) -> Self {
        if !relative.is_finite() {
            return Self::unbounded(self.digits);
        }
        let slack = self.mul_f64(relative).symmetric();
        self.add(&slack)
    }

    fn ln2_radius(&self) -> f64 {
        match &self.bounds {
            Some((low, high)) => {
                let width = high.sum(&low.negated(), self.digits, true);
                if width.is_zero() {
                    f64::NEG_INFINITY
                } else {
                    (width.top() - 1) as f64
                }
            }
            None => f64::INFINITY,
        }
    }

    fn radius(&self) -> f64 {
        match &self.bounds {
            Some((low, high)) => {
                let width = high.sum(&low.negated(), self.digits, true);
                width.scaled(-1).double_above(false)
            }
            None => f64::INFINITY,
        }
    }

    fn magnitude(&self) -> f64 {
        match &self.symmetric().bounds {
            Some((_, high)) => high.double_above(false),
            None => f64::INFINITY,
        }
    }

    fn approx(&self) -> f64 {
        match &self.midpoint().bounds {
            Some((middle, _)) => middle.nearest(),
            None => f64::NAN,
        }
    }

    fn approx_ln(&self) -> f64 {
        match &self.midpoint().bounds {
            Some((middle, _)) => {
                let (mantissa, exponent) = middle.split();
                libm::log(mantissa) + exponent as f64 * core::f64::consts::LN_2
            }
            None => f64::NAN,
        }
    }

    fn sign(&self) -> Result<Ordering, Undecided> {
        let Some((low, high)) = &self.bounds else {
            return Err(Undecided);
        };
        if low.digits.is_positive() {
            Ok(Ordering::Greater)
        } else if high.digits.is_negative() {
            Ok(Ordering::Less)
        } else if low.is_zero() && high.is_zero() {
            Ok(Ordering::Equal)
        } else {
            Err(Undecided)
        }
    }

    fn nearest(&self) -> Result<f64, Undecided> {
        let Some((low, high)) = &self.bounds else {
            return Err(Undecided);
        };
        let (a, b) = (low.nearest(), high.nearest());
        self.decide(a, b, || {
            if !low.digits.is_positive() && !high.digits.is_negative() {
                0.0
            } else if a.to_bits() % 2 == 0 {
                // The midpoint of two neighbors goes to the even one.
                a
            } else {
                b
            }
        })
    }

    fn round_up(&self, strict: bool) -> Result<f64, Undecided> {
        let Some((low, high)) = &self.bounds else {
            return Err(Undecided);
        };
        let (a, b) = (low.double_above(strict), high.double_above(strict));
        self.decide(a, b, || {
            // The value counts as the double between the bounds.
            let between = low.double_above(false);
            if strict {
                between.next_up()
            } else {
                between
            }
        })
    }
}

/// The order of two products of probabilities `p` and complements `1 - p`:
/// `prod_a p prod_b (1 - p)` against `prod_b p prod_a (1 - p)`, exact.
pub(super) fn compare_odds(a: &[f64], b: &[f64]) -> Ordering {
    let one = Interval::from_f64(Digits::ALL, 1.0);
    let product = |faults: &[f64], others: &[f64]| {
        let mut product = one.clone();
        for &p in faults {
            product = product.mul(&Interval::from_f64(Digits::ALL, p));
        }
        for &p in others {
            product = product.mul(&one.sub(&Interval::from_f64(Digits::ALL, p)));
        }
        product
    };
    product(a, b)
        .compare(&product(b, a))
        .unwrap_or(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDE: Digits = Digits::WIDER[0];

    /// Deterministic doubles in `[0, 1)`.
    fn uniform(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 * exp2(-53)
    }

    fn widen(value: Enclosure) -> Interval {
        Interval::from_f64(WIDE, value.hi).add(&Interval::from_f64(WIDE, value.lo))
    }

    /// The distance of `value` from the exact number, which must be within its
    /// error bound, relative to that number.
    fn assert_encloses(value: Enclosure, exact: &Interval, relative: f64, label: &str) {
        let distance = widen(value).sub(exact).magnitude();
        assert!(
            distance <= value.err,
            "{label}: {distance:e} above {:e}",
            value.err
        );
        assert!(
            value.err <= relative * exact.magnitude(),
            "{label}: bound {:e} for {:e}",
            value.err,
            exact.magnitude()
        );
    }

    #[test]
    fn double_double_bounds_hold_against_256_bits() {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..4000 {
            let mut value = || {
                let hi =
                    (uniform(&mut state) - 0.5) * exp2((uniform(&mut state) * 60.0) as i32 - 30);
                let sum = Dd::sum(hi, hi * (uniform(&mut state) - 0.5) * exp2(-53));
                Enclosure {
                    hi: sum.hi,
                    lo: sum.lo,
                    err: 0.0,
                }
            };
            let (a, b) = (value(), value());
            let (wide_a, wide_b) = (widen(a), widen(b));
            let sum = a.plus(b);
            assert!(widen(sum).sub(&wide_a.add(&wide_b)).magnitude() <= sum.err);
            assert_encloses(a.times(b), &wide_a.mul(&wide_b), exp2(-102), "product");
            assert_encloses(a.over(b), &wide_a.div(&wide_b), exp2(-100), "quotient");
            let root = Real::sqrt(&a.magnitude_of());
            assert_encloses(root, &wide_a.abs().sqrt(), exp2(-102), "root");
        }
    }

    #[test]
    fn exponential_and_normal_tail_hold_against_256_bits() {
        let mut state = 0x2545_f491_4f6c_dd1d;
        for step in 0..3000 {
            let x = match step % 3 {
                0 => uniform(&mut state) * 8.0,
                // Beyond 34 the absolute error of an underflow shows.
                1 => uniform(&mut state) * 34.0,
                _ => uniform(&mut state) * 8.0 - 4.0,
            };
            let point = Enclosure::point(x);
            let wide = Interval::from_f64(WIDE, x);
            let (tail, density) = point.normal_tail(f64::INFINITY);
            let (wide_tail, wide_density) = wide.normal_tail(f64::INFINITY);
            assert!(wide_tail.radius() <= exp2(-190) * wide_tail.magnitude().max(exp2(-46)));
            assert_encloses(tail, &wide_tail, 1.0e-24, "tail");
            assert_encloses(density, &wide_density, 1.0e-27, "density");
            let (coarse_tail, coarse_density) = point.normal_tail(0.0);
            assert_encloses(coarse_tail, &wide_tail, 1.0e-11, "coarse tail");
            assert_encloses(coarse_density, &wide_density, 1.0e-12, "coarse density");

            // The bounds of an argument with a width hold at its ends.
            let around = Enclosure {
                err: 1.0e-9,
                ..point
            }
            .normal_tail(f64::INFINITY);
            for end in [x - 1.0e-9, x + 1.0e-9] {
                let (end_tail, end_density) =
                    Interval::from_f64(WIDE, end).normal_tail(f64::INFINITY);
                assert!(widen(around.0).sub(&end_tail).magnitude() <= around.0.err);
                assert!(widen(around.1).sub(&end_density).magnitude() <= around.1.err);
            }
        }
    }

    #[test]
    fn tails_of_arguments_with_large_widths_hold() {
        for (x, width) in [
            (0.0, 0.01),
            (3.0, 0.5),
            (-2.0, 5.0),
            (20.0, 30.0),
            (1.0e30, 1.0e14),
            (-1.0e30, 1.0e14),
        ] {
            let set = Enclosure::around(x, width);
            for bits in [30.0, f64::INFINITY] {
                let (tail, density) = set.normal_tail(bits);
                for end in [x - width, x, x + width] {
                    let end = Interval::from_f64(WIDE, end);
                    let (end_tail, end_density) = end.normal_tail(f64::INFINITY);
                    for (set, exact) in [(tail, end_tail), (density, end_density)] {
                        let distance = widen(set).sub(&exact).magnitude();
                        assert!(distance <= set.err + 2.0 * exact.radius());
                    }
                }
            }
        }
        // Far out nothing is lost to the width.
        let far = Enclosure::around(-1.0e30, 1.0e14).normal_tail(80.0).0;
        assert_eq!(far.nearest(), Ok(1.0));
        assert!(Enclosure::around(3.0, 0.01).normal_tail(80.0).0.err < 1.0e-4);
    }

    #[test]
    fn scaled_tails_and_what_a_tail_lacks_from_one_half() {
        let last = Digits::WIDER[2];
        let mut state = 0x2545_f491_4f6c_dd1d;
        for index in 0..60 {
            let x = uniform(&mut state) * [1.0e-9, 1.0, 30.0][index % 3];
            let wide = Interval::from_f64(last, x);
            let tail = wide.normal_tail(f64::INFINITY).0;
            let lack = Interval::from_f64(last, 0.5).sub(&tail);
            assert_encloses(
                Enclosure::point(x).half_minus_tail(),
                &lack,
                exp2(-85),
                "one half minus the tail",
            );
            let relative = |value: Interval, exact: &Interval, bits: i32| {
                assert!(value.sub(exact).magnitude() <= exp2(-bits) * exact.magnitude());
            };
            relative(wide.half_minus_tail(), &lack, 300);
            let (mantissa, exponent) = wide.scaled_tail();
            relative(mantissa.mul(&exponent.exp_of_negative()), &tail, 300);
            let (mantissa, exponent) = Enclosure::point(x).scaled_tail();
            let product = mantissa.times(exponent.exp_of_negative());
            assert_encloses(product, &tail, exp2(-78), "scaled tail");
        }
    }

    #[test]
    fn tails_with_fewer_digits_hold_against_all_digits() {
        let last = Digits::WIDER[2];
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for index in 0..120 {
            let x = uniform(&mut state) * [4.0, 9.0, 50.0][index % 3];
            let x = Interval::from_f64(last, if index % 7 == 0 { -x } else { x }).widened(1.0e-120);
            let (tail, density) = x.normal_tail(f64::INFINITY);
            for bits in [30.0, 80.0, 150.0, 400.0] {
                let (few_tail, few_density) = x.normal_tail(bits);
                for (few, all) in [(few_tail, &tail), (few_density, &density)] {
                    let difference = few.sub(all);
                    assert!(difference.magnitude() <= 2.0 * few.radius() + tail.radius());
                    // The width of the argument stays in both.
                    let own = few.radius() - 2.0 * all.radius();
                    assert!(own <= libm::exp2(6.0 - bits) * all.magnitude());
                }
            }
        }
    }

    #[test]
    fn the_two_forms_of_the_wide_tail_agree() {
        for x in [7.5, 8.0, 8.5] {
            let x = Interval::from_f64(WIDE, x);
            let density = x.normal_tail(f64::INFINITY).1;
            let difference = x.tail_near_zero(&density).sub(&x.tail_far(&density));
            assert!(difference.magnitude() < exp2(-190) * density.magnitude());
        }
    }

    #[test]
    fn wide_constants_and_angles_match_known_values() {
        let constants = Constants::at(WIDE);
        assert_encloses(LN_2, &constants.ln_2, exp2(-100), "ln 2");
        let two_pi = constants.pi.scaled(1);
        let inverse = Interval::integer(1, WIDE).div(&two_pi.sqrt());
        assert_encloses(INV_SQRT_2PI, &inverse, exp2(-100), "1 / sqrt(2 pi)");
        let mut factorial = 1;
        for (index, constant) in INV_FACTORIAL.iter().rev().enumerate() {
            factorial *= index as i64 + 1;
            let exact = Interval::integer(1, WIDE).over_integer(factorial);
            assert!(widen(*constant).sub(&exact).magnitude() <= constant.err);
        }

        let mut state = 0xda94_2042_e4dd_58b5;
        let mut angles: Vec<f64> = (0..2000)
            .map(|_| (uniform(&mut state) - 0.5) * 200.0)
            .collect();
        angles.extend([
            core::f64::consts::FRAC_PI_2,
            core::f64::consts::PI,
            -core::f64::consts::FRAC_PI_4,
            1.0e-300,
        ]);
        for angle in angles {
            let (sin, cos) = Enclosure::sin_cos((), angle);
            let (wide_sin, wide_cos) = Interval::sin_cos(WIDE, angle);
            assert!(widen(sin).sub(&wide_sin).magnitude() <= SIN_COS_ERROR * 0.25);
            assert!(widen(cos).sub(&wide_cos).magnitude() <= SIN_COS_ERROR * 0.25);
        }
        // An angle with 73 bits in front of the binary point.
        let (sin, _) = Interval::sin_cos(WIDE, 1.0e22);
        assert_eq!(sin.nearest(), Ok(-0.852_200_849_767_188_8));
    }

    #[test]
    fn roundings_and_comparisons_at_the_edge() {
        let half_way = Enclosure {
            hi: 1.0,
            lo: exp2(-54),
            err: 0.0,
        };
        assert_eq!(half_way.nearest(), Ok(1.0));
        let open = Enclosure {
            lo: exp2(-53) * (1.0 - exp2(-52)),
            err: exp2(-100),
            ..half_way
        };
        assert_eq!(open.nearest(), Err(Undecided));
        assert_eq!(open.round_up(false), Ok(1.0_f64.next_up()));
        let next_to_one = Enclosure::around(1.0, exp2(-100));
        assert_eq!(next_to_one.nearest(), Ok(1.0));
        assert_eq!(next_to_one.round_up(false), Err(Undecided));
        assert_eq!(Enclosure::point(1.0).round_up(false), Ok(1.0));
        assert_eq!(Enclosure::point(1.0).round_up(true), Ok(1.0_f64.next_up()));
        assert_eq!(
            Arithmetic::sub(&next_to_one, &Enclosure::point(1.0)).sign(),
            Err(Undecided)
        );

        // At the last precision, bounds this close count as equal.
        let scaled = Enclosure::around(3.0, exp2(-60)).scaled(-0.5);
        assert!(scaled.hi == -1.5 && scaled.err >= exp2(-61));
        let one = |digits| {
            let two = Interval::from_f64(digits, 2.0);
            two.sqrt().square().mul_f64(0.5)
        };
        let unit = |digits| Interval::from_f64(digits, 1.0);
        assert_eq!(one(WIDE).compare(&unit(WIDE)), Err(Undecided));
        assert_eq!(one(WIDE).round_up(false), Err(Undecided));
        let boundaries = rounding_boundaries(WIDE, &one(WIDE));
        assert_eq!(boundaries, [(1.0, 0.0)]);
        let last = Digits::WIDER[5];
        assert_eq!(one(last).compare(&unit(last)), Ok(Ordering::Equal));
        assert_eq!(one(last).round_up(false), Ok(1.0));
        assert_eq!(one(last).round_up(true), Ok(1.0_f64.next_up()));
        assert_eq!(one(last).nearest(), Ok(1.0));

        // Subnormal results are rounded once.
        let tiny = Interval::from_f64(Digits::ALL, 1.0e-200);
        let product = tiny.mul(&Interval::from_f64(Digits::ALL, 1.0e-120));
        assert_eq!(product.nearest(), Ok(1.0e-200 * 1.0e-120));
        assert_eq!(tiny.square().nearest(), Ok(0.0));
    }

    #[test]
    fn densities_of_exact_arguments_hold() {
        // The low words are close to half a unit in the last place, where the
        // products round most.
        for index in 0..4000 {
            let hi = 0.01 * f64::from(index) + 0.123_456_789;
            let unit = hi.next_up() - hi;
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            let x = Enclosure {
                hi,
                lo: sign * unit * (0.5 - 1.0e-4 * f64::from(index % 7)),
                err: 0.0,
            };
            let density = Enclosure::tail_at_point(x).1;
            let exact = Interval::from_enclosure(WIDE, x)
                .normal_tail(f64::INFINITY)
                .1;
            let error = Interval::from_enclosure(WIDE, density.midpoint()).sub(&exact);
            assert!(error.magnitude() <= density.err, "{hi:e}");
        }
    }

    #[test]
    fn exact_odds_order_equal_products() {
        // 2^-3 against 2^-1 2^-2, with the same complement on both sides.
        assert_eq!(compare_odds(&[0.25], &[0.25]), Ordering::Equal);
        assert_eq!(
            compare_odds(&[0.25_f64.next_up()], &[0.25]),
            Ordering::Greater
        );
        // p / (1 - p): 1/3 * 1 = 1 * 1/3.
        assert_eq!(compare_odds(&[0.25, 0.5], &[0.5, 0.25]), Ordering::Equal);
        // 1/7 * 7 = 3 * 1/3.
        assert_eq!(
            compare_odds(&[0.125, 0.875], &[0.75, 0.25]),
            Ordering::Equal
        );
    }
}
