//! Numbers with a bound of their absolute error, and the rounding test.
//!
//! Every operation returns the computed value `v` and a bound of the distance
//! from `v` to the result for the exact arguments. With `a`, `b` the computed
//! arguments, `da`, `db` their bounds and `d` what the operation itself adds:
//!
//! | Operation | Bound |
//! |---|---|
//! | sum | `da + db + d` |
//! | product | <code>&#124;a&#124; db + &#124;b&#124; da + da db + d</code> |
//! | quotient `q` | <code>da/(&#124;b&#124; - db) + &#124;q&#124; (db/(&#124;b&#124; - db)) + d</code> |
//! | square root | `da/sqrt(a) + d` |
//! | `exp`, `exp_m1` | `exp(a) (da + da^2) + d` for `da <= 1` |
//! | `ln`, `ln_1p` | `da/(a - da) + d`, and `da/(1 + a - da) + d` |
//! | `x^y` | that of `exp` for the exponent `y ln x` |
//! | `sin` | <code>da (&#124;cos a&#124; + da) + d</code>, `cos` alike |
//! | `atan2` | <code>1.001 (&#124;x&#124;/r dy + &#124;y&#124;/r dx)/r + d</code>, `r` the larger of <code>&#124;x&#124;</code>, <code>&#124;y&#124;</code> |
//! | `Q(x)` | density times `dx`, see [`Bounded::normal_tail`] |
//!
//! For a double-double `d` comes from the tables in `dd.rs` and
//! `elementary.rs`. For a wide number it is zero for an exact operation.
//!
//! Bounds are [`UpperBound`]s, whose operations round up and turn what is not
//! defined or overflows into infinity. A [`Bounded`] is made by
//! [`Bounded::new`] only, which turns a value that is not finite into an
//! undecided one. So no formula here can lose an error to rounding, underflow
//! or a comparison with NaN.
//!
//! What underflows even here, as `exp(-10^300)` does, is zero with a bound and a
//! [`Side`]. The wide numbers keep the side through sums, products and
//! quotients where the operation itself is exact, and then round upward, or
//! next to a midpoint, to the right double.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::bound::{times_power_of_two, Narrow, Scaled, Side, UpperBound};
use super::dd::{two_sum, Dd};
use super::tables::PI;
use super::wide::Wide;
use super::wide_elementary::{sin_cos_floor, EXP_LIMIT, FUNCTION_LOSS, TAIL_LIMIT};
use super::{Decimal, Real};

pub(crate) use carried::Bounded;

/// An assumed rounding needs an error below `2^-128` of the distance between the
/// two doubles in question.
const ASSUMED_BITS: i64 = 128;

/// `2^-900`.
const SMALL: f64 = f64::from_bits(0x07b0_0000_0000_0000);

/// How a value becomes a double.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rounding {
    /// To the nearest double, ties to even.
    Nearest,
    /// To the smallest double that is not below the value.
    Up,
}

impl Rounding {
    /// The double that every number within `error` of `value` rounds to. If there
    /// are several, or if a part is not finite, there is none.
    ///
    /// This is for a model that has its own bound; the driver calls it as well.
    /// An error that is NaN or infinite decides nothing.
    ///
    /// The ends of the interval are `hi + (lo - e)` and `hi + (lo + e)`. Their low
    /// parts are rounded to doubles, and `e` is `error` enlarged by four times that
    /// rounding error, so they do not fall inside the interval. Rounding is
    /// monotonic, so if both ends round to one double, so does everything between.
    /// With `error = 0` the value itself is rounded: one addition gives the
    /// nearest double, ties to even.
    #[inline(always)]
    pub(crate) fn decide(self, value: Dd, error: f64) -> Option<f64> {
        let error = error.abs();
        let e = if error == 0.0 {
            0.0
        } else {
            error + (value.lo.abs() + error) * (2.0 * f64::EPSILON)
        };
        let (low, high) = (value.lo - e, value.lo + e);
        let round = |lo: f64| match self {
            Self::Nearest => value.hi + lo,
            Self::Up => {
                let (s, rest) = two_sum(value.hi, lo);
                if rest > 0.0 {
                    s.next_up()
                } else {
                    s
                }
            }
        };
        let (a, b) = (round(low), round(high));
        // Neither comparison holds for NaN or two infinities.
        (a == b && a.is_finite()).then_some(if a == 0.0 { 0.0 } else { a })
    }
}

/// A value and a bound of its own rounding error.
type Raw<T> = (T, <T as Kernel>::Bound);

/// The operations of a plain number together with bounds of the errors they
/// add. What is outside the range of a function is NaN, whatever its bound.
pub(crate) trait Kernel: Real {
    type Bound: UpperBound;

    fn is_nan(self) -> bool;
    fn is_zero(self) -> bool;
    /// The magnitude of the value, as a size (see [`UpperBound`]).
    fn size(self) -> Self::Bound;
    /// The value, if it is an integer below `2^31` in magnitude.
    #[cfg(test)]
    fn integer(self) -> Option<i32>;
    fn round(self, error: Self::Bound, rounding: Rounding) -> Result<f64, f64>;

    fn raw_decimal(decimal: Decimal) -> Raw<Self>;
    fn raw_product(a: f64, b: f64) -> Raw<Self>;
    fn raw_pi() -> Raw<Self>;
    fn raw_add(self, rhs: Self) -> Raw<Self>;
    fn raw_add_f64(self, rhs: f64) -> Raw<Self>;
    fn raw_mul(self, rhs: Self) -> Raw<Self>;
    fn raw_mul_f64(self, rhs: f64) -> Raw<Self>;
    fn raw_div(self, rhs: Self) -> Raw<Self>;
    fn raw_div_f64(self, rhs: f64) -> Raw<Self>;
    fn raw_scale(self, power: i32) -> Raw<Self>;
    fn raw_sqrt(self) -> Raw<Self>;
    /// The root of a positive number with the error `d`, which changes it by at
    /// most `d` over the root.
    #[inline(always)]
    fn sqrt_with_error(self, d: Self::Bound) -> Raw<Self> {
        let (v, own) = self.raw_sqrt();
        (v, own.plus(d.over(v.size(), Self::Bound::ZERO)))
    }
    #[cfg(test)]
    fn raw_powi(self, n: i32) -> Raw<Self>;
    fn raw_normal_tail(self) -> Raw<Self>;
    #[cfg(test)]
    fn raw_ln_normal_tail(self) -> Raw<Self>;
    /// The sum, product and quotient of numbers with errors. The size of the
    /// quotient's own error is that of its value.
    #[inline(always)]
    fn sum((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let (v, own) = a.raw_add(b);
        (v, da.plus(db).plus(own))
    }
    #[inline(always)]
    fn times((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let (v, own) = a.raw_mul(b);
        let error = Self::Bound::of_product(own, (a.size(), da), (b.size(), db));
        (v, error)
    }
    #[inline(always)]
    fn over((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let (v, own) = a.raw_div(b);
        let error = Self::Bound::of_quotient(own, v.size(), da, (b.size(), db));
        (v, error)
    }
    /// The same with a double for the second number.
    #[inline(always)]
    fn sum_f64((a, da): Raw<Self>, b: f64) -> Raw<Self> {
        let (v, own) = a.raw_add_f64(b);
        (v, own.plus(da))
    }
    #[inline(always)]
    fn times_f64((a, da): Raw<Self>, b: f64) -> Raw<Self> {
        let (v, own) = a.raw_mul_f64(b);
        (v, own.plus(da.times(Self::Bound::of(b))))
    }
    #[inline(always)]
    fn over_f64((a, da): Raw<Self>, b: f64) -> Raw<Self> {
        let (v, own) = a.raw_div_f64(b);
        (v, own.plus(da.over(Self::Bound::of(b), Self::Bound::ZERO)))
    }
    #[inline(always)]
    fn scaled((a, da): Raw<Self>, power: i32) -> Raw<Self> {
        let (v, own) = a.raw_scale(power);
        (v, own.plus(da.scaled(power)))
    }
    /// The error of `|x|` for the value `self` of `x` with the error `d`.
    #[inline(always)]
    fn magnitude_error(self, d: Self::Bound) -> Self::Bound {
        d
    }
    /// Below this, `exp(x)` and `Q(-x)` are so small that the sum with 1 is better
    /// formed as a sum, which keeps the side.
    const FLAT: f64;

    /// The value of an elementary function with the bound of its error. It is
    /// zero only where the exact value is.
    fn with_function_error(self) -> Raw<Self>;
    /// That, and the error `inherited`.
    #[inline(always)]
    fn function(self, inherited: Self::Bound) -> Raw<Self> {
        let (v, own) = self.with_function_error();
        (v, own.plus(inherited))
    }
    /// The same for a function that changes by at most the factor `exp(d)`, or
    /// whose sum with 1 does (`more`): with the inherited error `|v| (d + d^2)`,
    /// or `(|v| + 1) (d + d^2)`, for `d <= 1`.
    #[inline(always)]
    fn growing_function(self, more: bool, d: Self::Bound) -> Raw<Self> {
        let (v, own) = self.with_function_error();
        let size = v.size().plus(own);
        let size = if more {
            size.plus(Self::Bound::of(1.0))
        } else {
            size
        };
        (v, own.plus(size.times(d.plus(d.times(d)))))
    }
    /// The sine and cosine of a number with the error `d`: it changes them by
    /// at most `d` times the other one, enlarged by `d`.
    fn sin_cos_with_errors(self, d: Self::Bound) -> (Raw<Self>, Raw<Self>);
    /// `x^y` in one step, if the number has such a function.
    #[cfg(test)]
    fn direct_pow(self, y: Self) -> Option<Self>;
    /// Below this, `exp(x)` is taken as zero with the second number as bound.
    fn exp_underflow() -> (f64, Self::Bound);
    /// Above this, `Q(x)` is taken as zero with the second number as bound.
    fn tail_underflow() -> (f64, Self::Bound);
}

/// Every operation of a double-double may lose a few multiples of `2^-1074` to
/// underflow, which the least bound covers. That includes a quotient whose
/// dividend is above [`SMALL`]: what its remainder loses is below `2^-170` of
/// the dividend. An overflow in any step makes the value infinite or NaN.
impl Kernel for Dd {
    type Bound = Narrow;
    const FLAT: f64 = f64::NEG_INFINITY;

    #[inline(always)]
    fn is_nan(self) -> bool {
        // The low part is finite where the high part and the bound are.
        !self.hi.is_finite()
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.hi == 0.0
    }
    #[inline(always)]
    fn size(self) -> Narrow {
        Narrow::of(self.hi)
    }
    #[inline(always)]
    #[cfg(test)]
    fn integer(self) -> Option<i32> {
        let n = self.hi as i32;
        (self.lo == 0.0 && f64::from(n) == self.hi && n.unsigned_abs() < 1 << 31).then_some(n)
    }
    #[inline(always)]
    fn round(self, error: Narrow, rounding: Rounding) -> Result<f64, f64> {
        rounding.decide(self, error.get()).ok_or(f64::NAN)
    }

    #[inline(always)]
    fn raw_decimal(decimal: Decimal) -> Raw<Self> {
        let v = decimal.value;
        (
            v,
            Narrow::rounding(if decimal.exact { 0.0 } else { 1.01 }, v.hi, !decimal.exact),
        )
    }
    #[inline(always)]
    fn raw_product(a: f64, b: f64) -> Raw<Self> {
        let v = Self::product(a, b);
        // Exact, unless the low part underflows.
        let inexact = v.hi.abs() < SMALL && a != 0.0 && b != 0.0;
        // Dekker's product of a factor from 2^996 has a low part that is NaN,
        // and then the bound is infinite.
        (v, Narrow::rounding(0.0, v.lo, inexact))
    }
    #[inline(always)]
    fn raw_pi() -> Raw<Self> {
        (PI, Narrow::rounding(1.0, PI.hi, true))
    }
    /// A sum is zero only if it is exact.
    #[inline(always)]
    fn raw_add(self, rhs: Self) -> Raw<Self> {
        let v = self + rhs;
        (v, Narrow::rounding(3.01, v.hi, v.hi != 0.0))
    }
    #[inline(always)]
    fn raw_add_f64(self, rhs: f64) -> Raw<Self> {
        let v = self + rhs;
        (v, Narrow::rounding(2.01, v.hi, v.hi != 0.0))
    }
    #[inline(always)]
    fn raw_mul(self, rhs: Self) -> Raw<Self> {
        let v = self * rhs;
        (
            v,
            Narrow::rounding(5.01, v.hi, self.hi != 0.0 && rhs.hi != 0.0),
        )
    }
    #[inline(always)]
    fn raw_mul_f64(self, rhs: f64) -> Raw<Self> {
        let v = self * rhs;
        (
            v,
            Narrow::rounding(3.01, v.hi, self.hi != 0.0 && rhs != 0.0),
        )
    }
    #[inline(always)]
    fn raw_div(self, rhs: Self) -> Raw<Self> {
        self.with_quotient_error(self / rhs, 15.01)
    }
    #[inline(always)]
    fn raw_div_f64(self, rhs: f64) -> Raw<Self> {
        self.with_quotient_error(self / rhs, 3.01)
    }
    /// The same as the general forms, rounded up once.
    #[inline(always)]
    fn sum((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let v = a + b;
        (v, Narrow::of_sum(3.01, v.hi, da, db))
    }
    #[inline(always)]
    fn times((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let v = a * b;
        let error = Narrow::of_rounded_product(5.01, v.hi, (a.hi, da), (b.hi, db));
        (v, error)
    }
    #[inline(always)]
    fn over((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let v = a / b;
        if a.hi.abs() < SMALL && a.hi != 0.0 {
            return (v, Narrow::INFINITE);
        }
        let error = Narrow::of_rounded_quotient(15.01, (v.hi, a.hi), da, (b.hi, db));
        (v, error)
    }
    #[inline(always)]
    fn raw_scale(self, power: i32) -> Raw<Self> {
        let v = Self::new(
            times_power_of_two(self.hi, power),
            times_power_of_two(self.lo, power),
        );
        let inexact = v.hi.abs() < SMALL && self.hi != 0.0;
        (v, Narrow::rounding(0.0, v.hi, inexact))
    }
    #[inline(always)]
    fn raw_sqrt(self) -> Raw<Self> {
        let v = self.square_root();
        (v, Narrow::rounding(3.13, v.hi, v.hi != 0.0))
    }
    #[inline(always)]
    fn sqrt_with_error(self, d: Narrow) -> Raw<Self> {
        let v = self.square_root();
        (v, Narrow::of_root(3.13, v.hi, d))
    }
    #[inline(always)]
    #[cfg(test)]
    fn raw_powi(self, n: i32) -> Raw<Self> {
        Self::powi(self, n).with_function_error()
    }
    #[inline(always)]
    fn sin_cos_with_errors(self, d: Narrow) -> (Raw<Self>, Raw<Self>) {
        let (s, c) = Self::sin_cos(self);
        (
            (s, Narrow::of_function_with_slope(64.0, s.hi, c.hi, d)),
            (c, Narrow::of_function_with_slope(64.0, c.hi, s.hi, d)),
        )
    }
    #[inline(always)]
    fn raw_normal_tail(self) -> Raw<Self> {
        Self::normal_tail(self).with_function_error()
    }
    #[inline(always)]
    #[cfg(test)]
    fn raw_ln_normal_tail(self) -> Raw<Self> {
        Self::ln_normal_tail(self).with_function_error()
    }
    #[inline(always)]
    fn with_function_error(self) -> Raw<Self> {
        (self, Narrow::rounding(64.0, self.hi, self.hi != 0.0))
    }
    #[inline(always)]
    fn function(self, inherited: Narrow) -> Raw<Self> {
        (self, Narrow::of_function(64.0, self.hi, inherited))
    }
    #[inline(always)]
    fn growing_function(self, more: bool, d: Narrow) -> Raw<Self> {
        let more = if more { 1.0 } else { 0.0 };
        (self, Narrow::of_growing_function(64.0, self.hi, more, d))
    }
    #[inline(always)]
    #[cfg(test)]
    fn direct_pow(self, y: Self) -> Option<Self> {
        let v = Self::pow(self, y);
        (!Kernel::is_nan(v)).then_some(v)
    }
    /// `exp(-620) < 2^-894`.
    #[inline(always)]
    fn exp_underflow() -> (f64, Narrow) {
        (-620.0, Narrow::power_of_two(-894))
    }
    /// `Q(35) < 2^-890`.
    #[inline(always)]
    fn tail_underflow() -> (f64, Narrow) {
        (35.0, Narrow::power_of_two(-890))
    }
}

impl Dd {
    /// The quotient `v` of `self` with its bound.
    #[inline(always)]
    fn with_quotient_error(self, v: Self, units: f64) -> Raw<Self> {
        if self.hi.abs() < SMALL && self.hi != 0.0 {
            return (v, Narrow::INFINITE);
        }
        (v, Narrow::rounding(units, v.hi, self.hi != 0.0))
    }
}

impl<const N: usize> Wide<N> {
    /// Whether the exact number is positive, for the value `self` with the error
    /// `d`; none if it may be zero or have either sign.
    fn is_positive(self, d: Scaled) -> Option<bool> {
        let positive = !Self::is_negative(self);
        match d.side() {
            Side::Above if self.is_zero() || positive => Some(true),
            Side::Below if self.is_zero() || !positive => Some(false),
            _ => d.is_exceeded_by(self.size()).then_some(positive),
        }
    }

    /// The error of a product, or of a quotient by a number that is not zero,
    /// with the side `side` of one factor, where the other one is positive or
    /// not.
    fn turned(error: Scaled, side: Side, positive: Option<bool>) -> Scaled {
        match (side, positive) {
            (Side::Above | Side::Below, Some(true)) => error.with_side(side),
            (Side::Above | Side::Below, Some(false)) => error.with_side(side.opposite()),
            _ => error,
        }
    }

    /// Zero for the result of an operation on `a` and `b` that is below the
    /// range of the exponents, and at most `size`. It is not zero itself, and has
    /// the sign of the product if both signs are certain.
    fn underflow(size: Scaled, a: Option<bool>, b: Option<bool>) -> Raw<Self> {
        let side = match (a, b) {
            (Some(a), Some(b)) if a == b => Side::Above,
            (Some(_), Some(_)) => Side::Below,
            _ => Side::Lost,
        };
        (Self::ZERO, size.with_side(side))
    }

    /// Whether the numbers are defined and not zero, and `exponent`, that of
    /// their product or quotient or one more, is below the range.
    fn underflows(a: Self, b: Self, exponent: i64) -> bool {
        let regular = |x: Self| !(Self::is_nan(x) || Self::is_zero(x));
        regular(a) && regular(b) && exponent < -Self::EXPONENT_LIMIT
    }

    /// The result of an operation with its bound: `units` units in the last
    /// place unless it is exact.
    fn with_error((value, exact): (Self, bool), units: u32) -> Raw<Self> {
        let error = if exact {
            Scaled::ZERO
        } else if value.is_zero() {
            // Does not happen: nothing underflows.
            Scaled::INFINITE
        } else {
            Scaled::new(f64::from(units), value.exponent() - 64 * N as i64)
        };
        (value, error)
    }

    /// `value` with the error of a function that contains `exp(-x^2/2)`, `x`
    /// being `self`. The rounding of the square counts beyond `x = 2^15`.
    fn with_tail_error(self, value: Self) -> Raw<Self> {
        let (value, error) = value.with_function_error();
        let square = self.size().times(self.size()).scaled(-30);
        (value, error.plus(error.times(square)))
    }
}

impl<const N: usize> Kernel for Wide<N> {
    type Bound = Scaled;
    /// The sum of 1 and `exp` of this loses all digits of the latter.
    const FLAT: f64 = -(64.0 * N as f64);

    fn is_nan(self) -> bool {
        Self::is_nan(self)
    }
    fn is_zero(self) -> bool {
        Self::is_zero(self)
    }
    fn size(self) -> Scaled {
        if Self::is_nan(self) {
            return Scaled::INFINITE;
        }
        if Self::is_zero(self) {
            return Scaled::ZERO;
        }
        let fraction = self.magnitude().scale(-self.exponent()).nearest_f64();
        Scaled::new(fraction, self.exponent())
    }
    #[cfg(test)]
    fn integer(self) -> Option<i32> {
        let double = self.nearest_f64();
        let equal = self.order(Self::from_f64(double)) == Some(Ordering::Equal);
        equal.then(|| Dd::from(double).integer()).flatten()
    }

    /// The ends of the interval are moved outward by what their own sums may
    /// lose. If they round to different doubles that are neighbors, the bound
    /// holds one midpoint, or for rounding upward one double, and the error
    /// value is the rounding of that: the neighbor with the even last bit, or
    /// that double. This is only for a bound far below their distance, and not
    /// for an error that is known not to be zero.
    ///
    /// Where the side of the exact value is known, the value itself is the end of
    /// the interval on the other side and does not belong to it.
    ///
    /// A number far below the least double needs only its sign, and is not moved:
    /// the ends of its interval may be too small for a wide number.
    fn round(self, error: Scaled, rounding: Rounding) -> Result<f64, f64> {
        let size = self.size().plus(error);
        if size.is_exceeded_by(Scaled::new(1.0, -1100)) {
            let zero = Self::is_zero(self) && error.is_zero();
            return match (rounding, self.is_positive(error)) {
                (Rounding::Nearest, _) | (_, Some(false)) => Ok(0.0),
                _ if zero => Ok(0.0),
                (_, Some(true)) => Ok(f64::from_bits(1)),
                (_, None) => {
                    let least = Scaled::new(1.0, -1074 - ASSUMED_BITS);
                    let assumed = error.side() == Side::Any && error.is_exceeded_by(least);
                    Err(if assumed { 0.0 } else { f64::NAN })
                }
            };
        }
        let round = |x: Self| {
            let double = match rounding {
                Rounding::Nearest => x.nearest_f64(),
                Rounding::Up => x.upper_f64(),
            };
            // No negative zero.
            double + 0.0
        };
        let side = error.side();
        let error: Self = error.to_wide();
        if Self::is_nan(self) || Self::is_nan(error) {
            return Err(f64::NAN);
        }
        let end = |error: Self| {
            let (sum, exact) = self.add_exact(error);
            if exact {
                return sum;
            }
            // Four units in the last place further.
            let margin = Self::power_of_two(sum.exponent() - 64 * N as i64 + 2);
            sum + if Self::is_negative(error) {
                -margin
            } else {
                margin
            }
        };
        let low = round(match side {
            Side::Above => self.beside(true),
            _ => end(-error),
        });
        let high = round(match side {
            Side::Below => self.beside(false),
            _ => end(error),
        });
        if low == high {
            return Ok(low);
        }
        // From the largest double to infinity it is that to 2^1024.
        let distance = if low.is_finite() && high.is_finite() {
            Self::from_f64(high) - Self::from_f64(low)
        } else {
            Self::power_of_two(971)
        };
        let close = error.scale(ASSUMED_BITS).order(distance) == Some(Ordering::Less);
        if side != Side::Any || !close || low.next_up() != high {
            Err(f64::NAN)
        } else if rounding == Rounding::Up || low.to_bits() & 1 == 0 {
            Err(low)
        } else {
            Err(high)
        }
    }

    fn raw_decimal(decimal: Decimal) -> Raw<Self> {
        // At most 56 steps, each with a relative error below two units of the
        // result.
        Self::with_error(Self::from_decimal(&decimal), 128)
    }
    fn raw_product(a: f64, b: f64) -> Raw<Self> {
        Self::with_error(Self::from_f64(a).mul_exact(Self::from_f64(b)), 1)
    }
    fn raw_pi() -> Raw<Self> {
        Self::with_error((Self::half_pi().scale(1), false), 1)
    }
    fn raw_add(self, rhs: Self) -> Raw<Self> {
        Self::with_error(self.add_exact(rhs), 1)
    }
    fn raw_add_f64(self, rhs: f64) -> Raw<Self> {
        self.raw_add(Self::from_f64(rhs))
    }
    fn raw_mul(self, rhs: Self) -> Raw<Self> {
        Self::with_error(self.mul_exact(rhs), 1)
    }
    fn raw_mul_f64(self, rhs: f64) -> Raw<Self> {
        self.raw_mul(Self::from_f64(rhs))
    }
    fn raw_div(self, rhs: Self) -> Raw<Self> {
        Self::with_error(self.div_exact(rhs), 1)
    }
    fn raw_div_f64(self, rhs: f64) -> Raw<Self> {
        self.raw_div(Self::from_f64(rhs))
    }
    /// A term too small to change the other one is the error of the sum, on its
    /// own side.
    fn sum((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let hides = |x: Self, y: Self| {
            let defined = !(Self::is_nan(x) || Self::is_nan(y));
            let zero = Self::is_zero(x) || Self::is_zero(y);
            defined && !zero && x.exponent() - y.exponent() > 64 * N as i64 + 1
        };
        let with_hidden = |(x, dx): Raw<Self>, (y, dy): Raw<Self>| {
            let hidden = y.size().plus(dy);
            let hidden = match y.is_positive(dy) {
                Some(true) => hidden.with_side(Side::Above),
                Some(false) => hidden.with_side(Side::Below),
                None => hidden,
            };
            (x, dx.plus(hidden))
        };
        if hides(a, b) {
            return with_hidden((a, da), (b, db));
        }
        if hides(b, a) {
            return with_hidden((b, db), (a, da));
        }
        let (v, own) = a.raw_add(b);
        (v, da.plus(db).plus(own))
    }
    fn sum_f64(a: Raw<Self>, b: f64) -> Raw<Self> {
        Self::sum(a, (Self::from_f64(b), Scaled::ZERO))
    }
    /// If the product of the values is exact, that of the numbers differs from it
    /// by `da B` for `a = 0`, and by `da b` for `db = 0`.
    fn times((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let (v, own) = a.raw_mul(b);
        if Self::is_nan(v) && Self::underflows(a, b, a.exponent() + b.exponent() - 1) {
            let size = a.size().plus(da).times(b.size().plus(db));
            return Self::underflow(size, a.is_positive(da), b.is_positive(db));
        }
        let error = Scaled::of_product(own, (a.size(), da), (b.size(), db));
        if !own.is_zero() {
            return (v, error);
        }
        let error = if Self::is_zero(a) || db.is_zero() {
            Self::turned(error, da.side(), b.is_positive(db))
        } else if Self::is_zero(b) || da.is_zero() {
            Self::turned(error, db.side(), a.is_positive(da))
        } else {
            error
        };
        (v, error)
    }
    fn times_f64(a: Raw<Self>, b: f64) -> Raw<Self> {
        Self::times(a, (Self::from_f64(b), Scaled::ZERO))
    }
    /// If the quotient of the values is exact, that of the numbers differs from
    /// it by `da/B` for `a = 0` or `db = 0`. For `da = 0` it falls with a divisor
    /// that grows.
    fn over((a, da): Raw<Self>, (b, db): Raw<Self>) -> Raw<Self> {
        let (v, own) = a.raw_div(b);
        if Self::is_nan(v) && Self::underflows(a, b, a.exponent() - b.exponent()) {
            let size = a.size().plus(da).over(b.size(), db);
            return Self::underflow(size, a.is_positive(da), b.is_positive(db));
        }
        let error = Scaled::of_quotient(own, v.size(), da, (b.size(), db));
        if !own.is_zero() || error.is_infinite() {
            return (v, error);
        }
        let error = if Self::is_zero(a) || db.is_zero() {
            Self::turned(error, da.side(), b.is_positive(db))
        } else if da.is_zero() {
            Self::turned(error, db.side().opposite(), a.is_positive(da))
        } else {
            error
        };
        (v, error)
    }
    fn over_f64(a: Raw<Self>, b: f64) -> Raw<Self> {
        Self::over(a, (Self::from_f64(b), Scaled::ZERO))
    }
    fn magnitude_error(self, d: Scaled) -> Scaled {
        match self.is_positive(d) {
            // |x| = x.
            Some(true) => d,
            Some(false) => d.with_side(d.side().opposite()),
            None if d.side() == Side::Any => d,
            None => d.with_side(Side::Lost),
        }
    }
    fn scaled((a, da): Raw<Self>, power: i32) -> Raw<Self> {
        let v = Wide::scale(a, i64::from(power));
        if Self::is_nan(v) && Self::underflows(a, a, a.exponent() + i64::from(power)) {
            let size = a.size().plus(da).scaled(power);
            return Self::underflow(size, a.is_positive(da), Some(true));
        }
        (v, da.scaled(power))
    }
    /// The root grows with its argument.
    fn sqrt_with_error(self, d: Scaled) -> Raw<Self> {
        let (v, own) = self.raw_sqrt();
        let error = own.plus(d.over(v.size(), Scaled::ZERO));
        if own.is_zero() {
            (v, error.with_side(d.side()))
        } else {
            (v, error)
        }
    }
    fn raw_scale(self, power: i32) -> Raw<Self> {
        (Wide::scale(self, i64::from(power)), Scaled::ZERO)
    }
    fn raw_sqrt(self) -> Raw<Self> {
        Self::with_error(self.sqrt_exact(), Self::ROOT_ERROR_UNITS)
    }
    #[cfg(test)]
    fn raw_powi(self, n: i32) -> Raw<Self> {
        let (value, exact) = self.integer_power(n);
        if exact {
            (value, Scaled::ZERO)
        } else {
            value.with_function_error()
        }
    }
    fn sin_cos_with_errors(self, d: Scaled) -> (Raw<Self>, Raw<Self>) {
        // No multiple of pi/2 is taken off below pi/4.
        let floor = if self.to_f64().abs() < 0.75 {
            Scaled::ZERO
        } else {
            Scaled::new(1.0, sin_cos_floor(N))
        };
        let (s, c) = Self::sin_cos(self);
        let bound = |value: Self, slope: Self| {
            let slope = slope.function(floor).1.plus(slope.size());
            value.function(floor.plus(d.times(slope.plus(d))))
        };
        (bound(s, c), bound(c, s))
    }
    fn raw_normal_tail(self) -> Raw<Self> {
        self.with_tail_error(Self::normal_tail(self))
    }
    #[cfg(test)]
    fn raw_ln_normal_tail(self) -> Raw<Self> {
        let value = Self::ln_normal_tail(self);
        if Self::is_negative(self) {
            self.with_tail_error(value)
        } else {
            value.with_function_error()
        }
    }
    fn with_function_error(self) -> Raw<Self> {
        let unit = Scaled::new(1.0, FUNCTION_LOSS - 64 * N as i64);
        (self, self.size().times(unit))
    }
    /// None: `exp(y ln x)` carries the errors for every size of the exponent.
    #[cfg(test)]
    fn direct_pow(self, _: Self) -> Option<Self> {
        None
    }
    /// `exp(-2^58) < 2^-2^58`.
    fn exp_underflow() -> (f64, Scaled) {
        let limit = libm::scalbn(1.0, EXP_LIMIT as i32);
        (-limit, Scaled::new(1.0, -(1 << EXP_LIMIT)))
    }
    /// `Q(2^28) < exp(-2^55) < 2^-2^55`.
    fn tail_underflow() -> (f64, Scaled) {
        let limit = libm::scalbn(1.0, TAIL_LIMIT as i32);
        (limit, Scaled::new(1.0, -(1 << (2 * TAIL_LIMIT - 1))))
    }
}

/// The type, with fields that only this module can write.
mod carried {
    use super::{Kernel, Raw, UpperBound};

    /// A number with a bound of its absolute error.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Bounded<T: Kernel> {
        value: T,
        error: T::Bound,
    }

    impl<T: Kernel> Bounded<T> {
        /// The number `value +- error`, undecided if the value is not finite.
        #[inline(always)]
        pub(in super::super) fn new((value, error): Raw<T>) -> Self {
            if value.is_nan() {
                return Self::open();
            }
            Self { value, error }
        }

        /// A number of which nothing is known.
        #[inline(always)]
        pub(super) fn open() -> Self {
            Self {
                value: T::undecided(),
                error: T::Bound::INFINITE,
            }
        }

        /// `-x`, with the same error.
        #[inline(always)]
        pub(super) fn negated(self) -> Self {
            Self {
                value: -self.value,
                error: self.error.with_side(self.error.side().opposite()),
            }
        }

        /// `|x|`, which is as close to the exact magnitude as `x` is to the exact
        /// number.
        #[inline(always)]
        pub(super) fn magnitude(self) -> Self {
            Self {
                value: self.value.abs(),
                error: self.value.magnitude_error(self.error),
            }
        }

        #[inline(always)]
        pub(in super::super) fn value(self) -> T {
            self.value
        }

        #[inline(always)]
        pub(in super::super) fn error(self) -> T::Bound {
            self.error
        }
    }
}

impl<T: Kernel> Bounded<T> {
    /// The result of an operation with the error `raw.1` of its own, for
    /// arguments whose errors change it by `inherited` at most.
    #[inline(always)]
    fn combine((value, own): Raw<T>, inherited: T::Bound) -> Self {
        Self::new((value, own.plus(inherited)))
    }

    #[inline(always)]
    fn is_exact(self) -> bool {
        self.error().is_zero()
    }

    #[inline(always)]
    fn is_exact_zero(self) -> bool {
        self.value().is_zero() && self.is_exact()
    }

    #[inline(always)]
    fn raw(self) -> Raw<T> {
        (self.value(), self.error())
    }

    /// The size of the value and the bound of its error.
    #[inline(always)]
    fn sizes(self) -> (T::Bound, T::Bound) {
        (self.value().size(), self.error())
    }

    /// The double that the exact value rounds to, or the assumed one of
    /// [`super::Undecided`].
    #[inline(always)]
    pub(super) fn round(self, rounding: Rounding) -> Result<f64, f64> {
        self.value().round(self.error(), rounding)
    }

    /// The double `value` up to three times `error`, but not that double itself.
    fn nearly(value: f64, error: T::Bound, side: Side) -> Self {
        let error = error.times(T::Bound::of(3.0)).with_side(side);
        Self::new((T::from(value), error))
    }

    /// [`Kernel::growing_function`]; a `d` above 1 leaves it undecided.
    #[inline(always)]
    fn grown(value: T, more: bool, d: T::Bound) -> Self {
        if !d.is_exceeded_by(T::Bound::of(1.0)) {
            return Self::open();
        }
        Self::new(value.growing_function(more, d))
    }
}

impl<T: Kernel> From<f64> for Bounded<T> {
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self::new((T::from(x), T::Bound::ZERO))
    }
}

impl<T: Kernel> From<Decimal> for Bounded<T> {
    #[inline(always)]
    fn from(decimal: Decimal) -> Self {
        Self::new(T::raw_decimal(decimal))
    }
}

impl<T: Kernel> Neg for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        self.negated()
    }
}

impl<T: Kernel> Add for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(T::sum(self.raw(), rhs.raw()))
    }
}

impl<T: Kernel> Add<f64> for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: f64) -> Self {
        Self::new(T::sum_f64(self.raw(), rhs))
    }
}

impl<T: Kernel> Sub for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl<T: Kernel> Sub<f64> for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: f64) -> Self {
        self + -rhs
    }
}

/// An exact zero times a finite number is an exact zero.
impl<T: Kernel> Mul for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::new(T::times(self.raw(), rhs.raw()))
    }
}

impl<T: Kernel> Mul<f64> for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: f64) -> Self {
        Self::new(T::times_f64(self.raw(), rhs))
    }
}

/// An exact zero divided by a number that is certainly not zero is an exact
/// zero.
impl<T: Kernel> Div for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self::new(T::over(self.raw(), rhs.raw()))
    }
}

impl<T: Kernel> Div<f64> for Bounded<T> {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: f64) -> Self {
        Self::new(T::over_f64(self.raw(), rhs))
    }
}

impl<T: Kernel> Real for Bounded<T> {
    const BITS: i32 = T::BITS;

    #[inline(always)]
    fn product(a: f64, b: f64) -> Self {
        Self::new(T::raw_product(a, b))
    }

    #[inline(always)]
    fn pi() -> Self {
        Self::new(T::raw_pi())
    }

    #[inline(always)]
    fn undecided() -> Self {
        Self::open()
    }

    #[inline(always)]
    fn with_remainder(self, bound: Self) -> Self {
        let (size, error) = bound.sizes();
        // The remainder may have either sign, or be zero.
        let error = error.with_side(Side::Any);
        Self::new((self.value(), self.error().plus(size).plus(error)))
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.value().to_f64()
    }

    #[inline(always)]
    fn is_negative(self) -> bool {
        self.value().is_negative()
    }

    #[inline(always)]
    fn compare(self, rhs: Self) -> Option<Ordering> {
        let difference = self - rhs;
        if difference.is_exact_zero() {
            return Some(Ordering::Equal);
        }
        let (size, error) = difference.sizes();
        if difference.value().is_zero() {
            match error.side() {
                Side::Above => return Some(Ordering::Greater),
                Side::Below => return Some(Ordering::Less),
                Side::Any | Side::Lost => {}
            }
        }
        if error.is_exceeded_by(size) {
            difference.value().compare(T::from(0.0))
        } else {
            None
        }
    }

    /// `|max(A, B) - max(a, b)|` is at most the larger of the two errors.
    fn max(self, rhs: Self) -> Self {
        match self.compare(rhs) {
            Some(Ordering::Less) => rhs,
            Some(_) => self,
            None => Self::new((
                Real::max(self.value(), rhs.value()),
                self.error().larger(rhs.error()),
            )),
        }
    }

    fn min(self, rhs: Self) -> Self {
        -(-self).max(-rhs)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.magnitude()
    }

    #[inline(always)]
    fn scale(self, power: i32) -> Self {
        Self::new(T::scaled(self.raw(), power))
    }

    /// With `A` the exact and `a > 0` the computed argument,
    /// `|sqrt A - sqrt a| = |A - a|/(sqrt A + sqrt a)`. For `a <= 0`, `A` is
    /// between zero and `da`, unless the bound or the side rules that out. A
    /// value too large for a size may be far below zero, whatever its bound.
    #[inline(always)]
    fn sqrt(self) -> Self {
        let (size, error) = self.sizes();
        if self.value().is_zero() || self.value().is_negative() {
            if error.is_exceeded_by(size) || size.is_infinite() || error.side() == Side::Below {
                // Negative, or that may be.
                return Self::open();
            }
            let root = error.root();
            let positive = self.value().is_zero() && error.side() == Side::Above;
            let root = if positive {
                root.with_side(Side::Above)
            } else {
                root
            };
            return Self::new((T::from(0.0), root));
        }
        Self::new(self.value().sqrt_with_error(error))
    }

    #[inline(always)]
    fn exp(self) -> Self {
        if self.is_exact_zero() {
            return Self::from(1.0);
        }
        let (limit, least) = T::exp_underflow();
        let one = T::Bound::of(1.0);
        if self.value().to_f64() < limit && self.error().is_exceeded_by(one) {
            // exp(x + d) <= e exp(limit).
            return Self::nearly(0.0, least, Side::Above);
        }
        Self::grown(self.value().exp(), false, self.error())
    }

    #[inline(always)]
    #[cfg(test)]
    fn exp_m1(self) -> Self {
        if self.is_exact_zero() {
            return self;
        }
        let (limit, least) = T::exp_underflow();
        let one = T::Bound::of(1.0);
        let a = self.value().to_f64();
        if a < T::FLAT {
            return self.exp() + -1.0;
        }
        if a < limit && self.error().is_exceeded_by(one) {
            return Self::nearly(-1.0, least, Side::Above);
        }
        Self::grown(self.value().exp_m1(), true, self.error())
    }

    /// `|ln A - ln a| <= da/(a - da)`.
    #[inline(always)]
    fn ln(self) -> Self {
        let (size, error) = self.sizes();
        Self::new(self.value().ln().function(error.over(size, error)))
    }

    /// As `ln`, for the number `1 + a`, whose size is that of a rounded sum.
    #[inline(always)]
    fn ln_1p(self) -> Self {
        let size = (self.value() + 1.0).size();
        let inherited = self.error().over(size, self.error());
        Self::new(self.value().ln_1p().function(inherited))
    }

    /// An exact integer exponent makes this [`Real::powi`]. Otherwise the exact
    /// exponent of `exp`, `B ln A`, differs from `b ln a` by at most
    /// `db (|ln a| + d) + |b| d`, where `d = da/(a - da)`. Outside the range of
    /// that function, and for a number without it, the result is
    /// `exp(y ln x)`.
    #[cfg(test)]
    fn pow(self, y: Self) -> Self {
        let integer = y.value().integer().filter(|_| y.is_exact());
        if integer == Some(0) {
            return self.powi(0);
        }
        if self.value().is_negative() {
            return Self::open();
        }
        if let Some(n) = integer {
            return self.powi(n);
        }
        if self.is_exact_zero() {
            let positive = y.compare(Self::from(0.0)) == Some(Ordering::Greater);
            return if positive { self } else { Self::open() };
        }
        let Some(value) = self.value().direct_pow(y.value()) else {
            return (y * self.ln()).exp();
        };
        let ((size, error), (exponent, exponent_error)) = (self.sizes(), y.sizes());
        let d = error.over(size, error);
        // The low part of a double-double changes the logarithm by less than
        // 2^-52, and one more term covers the error of the double.
        let logarithm = T::Bound::of(libm::log(self.value().to_f64()));
        let logarithm = logarithm.plus(T::Bound::of(4.0 * f64::EPSILON));
        let change = exponent_error
            .times(logarithm.plus(d))
            .plus(exponent.times(d));
        Self::grown(value, false, change)
    }

    /// `(1 + d)^|n| <= exp(|n| d)` for `d = da/|a|`. A negative power of an
    /// argument that is `1 - d` times the computed one grows as `(1 - d)^-|n|`,
    /// so `d = da/(|a| - da)` covers both. An argument that may be zero is
    /// multiplied out for `n > 0`. `x^0` is 1 for every number, but not for what
    /// may be none.
    #[cfg(test)]
    fn powi(self, n: i32) -> Self {
        match n {
            0 if self.error().is_infinite() => return Self::open(),
            0 => return Self::from(1.0),
            1 => return self,
            2 => return self * self,
            _ => {}
        }
        if self.is_exact_zero() {
            return if n > 0 { self } else { Self::open() };
        }
        let (size, error) = self.sizes();
        let d = error
            .over(size, error)
            .times(T::Bound::of(f64::from(n.unsigned_abs())));
        let multiplied = || {
            let half = self.powi(n / 2);
            let square = half * half;
            if n % 2 == 0 {
                square
            } else {
                square * self
            }
        };
        if n > 0 && !d.is_exceeded_by(T::Bound::of(1.0)) {
            return multiplied();
        }
        let (value, own) = self.value().raw_powi(n);
        if n > 0 && value.is_nan() && T::FLAT.is_finite() {
            // Below the range of the wide numbers, or above.
            return multiplied();
        }
        if own.is_zero() && d.is_zero() {
            return Self::new((value, own));
        }
        Self::grown(value, false, d)
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        if self.is_exact_zero() {
            return (self, Self::from(1.0));
        }
        let (sine, cosine) = self.value().sin_cos_with_errors(self.error());
        (Self::new(sine), Self::new(cosine))
    }

    /// Between the computed point `P` and the exact one `P + D`, the sine of
    /// the angle is `|P x D| / (|P| |P + D|)`, and `|P| >= r`. The bound
    /// requires `|D| <= 2^-20 r`, where the angle and `r/|P + D|` add less than
    /// the factor 1.001. If the exact point may lie across the negative
    /// horizontal axis, the angle is not decided.
    fn atan2(self, x: Self) -> Self {
        let ((across, dy), (along, dx)) = (self.sizes(), x.sizes());
        let origin = x.is_exact_zero();
        let right = !x.value().is_negative() && dx.is_exceeded_by(along);
        if self.is_exact_zero() && (origin || right) {
            return self;
        }
        let value = self.value().atan2(x.value());
        if self.is_exact() && x.is_exact() {
            return Self::new(value.with_function_error());
        }
        let r = across.larger(along);
        let moved = dx.plus(dy);
        // 2^20.
        if !moved.times(T::Bound::of(1_048_576.0)).is_exceeded_by(r) {
            return Self::open();
        }
        if x.value().is_negative() && !self.is_exact() && !dy.is_exceeded_by(across) {
            return Self::open();
        }
        let inherited = T::Bound::of_angle(r, (across, dy), (along, dx));
        Self::new(value.function(inherited))
    }

    /// The density at `a + t` is `phi(a) exp(-a t - t^2/2)`, at most
    /// `phi(a) exp(|a| |t|)`. For `a >= 0`, `phi(a) <= (a + 1) Q(a)`, because
    /// `Q(a)/phi(a) > 2/(a + sqrt(a^2 + 4))` (Birnbaum 1942). For `a < 0`,
    /// `phi <= 0.4`.
    fn normal_tail(self) -> Self {
        if self.is_exact_zero() {
            return Self::from(0.5);
        }
        let one = T::Bound::of(1.0);
        let (limit, least) = T::tail_underflow();
        let a = self.value().to_f64();
        if a < T::FLAT {
            // Q(x) = 1 - Q(-x).
            return -self.negated().normal_tail() + 1.0;
        }
        if a.abs() > limit && self.error().is_exceeded_by(T::Bound::of(1.0e-12)) {
            // Q(limit - 1e-12) <= 1.01 Q(limit).
            return if a > 0.0 {
                Self::nearly(0.0, least, Side::Above)
            } else {
                Self::nearly(1.0, least, Side::Below)
            };
        }
        let (value, own) = self.value().raw_normal_tail();
        let (size, error) = self.sizes();
        let growth = size.times(error);
        if !growth.is_exceeded_by(one) {
            return Self::open();
        }
        let density = if a < 0.0 {
            T::Bound::of(0.4)
        } else {
            value.size().plus(own).times(size.plus(one))
        };
        // exp(g) <= 1 + 2 g for g <= 1.
        let bend = one.plus(growth).plus(growth);
        Self::combine((value, own), density.times(error).times(bend))
    }

    /// The derivative of `ln Q` is `-phi/Q`. For `a >= 0` it is at most
    /// `a + 1` in magnitude, and it grows by at most `da` over the interval.
    /// For `a < 0`, `phi(a)/Q(a) <= 2 phi(a) <= 2 (|a| + 1) Q(|a|)`, and
    /// `Q(|a|) <= |ln Q(a)|`.
    #[cfg(test)]
    fn ln_normal_tail(self) -> Self {
        let one = T::Bound::of(1.0);
        let (limit, least) = T::tail_underflow();
        let a = self.value().to_f64();
        if a < -limit && self.error().is_exceeded_by(T::Bound::of(1.0e-12)) {
            return Self::nearly(0.0, least, Side::Below);
        }
        let (value, own) = self.value().raw_ln_normal_tail();
        let (size, error) = self.sizes();
        let slope = if a < 0.0 {
            let growth = size.times(error);
            if !growth.is_exceeded_by(one) {
                return Self::open();
            }
            let bend = one.plus(growth).plus(growth);
            let steepest = value.size().plus(own).times(size.plus(one)).times(bend);
            // Past zero the slope is at most 1 + da.
            let past_zero = if error.is_exceeded_by(size) {
                T::Bound::ZERO
            } else {
                one.plus(error)
            };
            steepest.scaled(1).plus(past_zero)
        } else {
            size.plus(one).plus(error)
        };
        Self::combine((value, own), error.times(slope))
    }

    /// With `m = min(p, 1 - p)`, the inverse changes per unit of `ln m` by
    /// `Q/phi` at `|x|`, at most 1.26 for `|x| >= 0`. An interval that reaches
    /// past `p = 1/2` stays above `|x| = -0.68`, where the ratio is 2.4, if
    /// `dp <= m/4`.
    fn normal_tail_inverse(self) -> Self {
        let raw = self.value().normal_tail_inverse().with_function_error();
        if self.is_exact() {
            return Self::new(raw);
        }
        let (p, error) = self.sizes();
        let complement = (-self.value() + 1.0).size();
        let m = if p.is_exceeded_by(complement) {
            p
        } else {
            complement
        };
        if !error.scaled(2).is_exceeded_by(m) {
            return Self::open();
        }
        Self::combine(raw, error.over(m, error).times(T::Bound::of(2.5)))
    }
}

/// [`Real`] for the plain numbers. Their functions are inherent methods.
macro_rules! plain_real {
    ([$($generics:tt)*] $type:ty, $bits:expr) => {
        impl $($generics)* Real for $type {
            const BITS: i32 = $bits;

            #[inline(always)]
            fn product(a: f64, b: f64) -> Self {
                Self::raw_product(a, b).0
            }
            #[inline(always)]
            fn pi() -> Self {
                Self::raw_pi().0
            }
            #[inline(always)]
            fn undecided() -> Self {
                Self::NAN
            }
            #[inline(always)]
            fn with_remainder(self, _: Self) -> Self {
                self
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self.nearest_f64()
            }
            #[inline(always)]
            fn is_negative(self) -> bool {
                Self::is_negative(self)
            }
            #[inline(always)]
            fn compare(self, rhs: Self) -> Option<Ordering> {
                Self::order(self, rhs)
            }
            #[inline(always)]
            fn max(self, rhs: Self) -> Self {
                match Self::order(self, rhs) {
                    Some(Ordering::Less) => rhs,
                    Some(_) => self,
                    None => Self::NAN,
                }
            }
            #[inline(always)]
            fn min(self, rhs: Self) -> Self {
                -Real::max(-self, -rhs)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                self.magnitude()
            }
            #[inline(always)]
            fn scale(self, power: i32) -> Self {
                self.raw_scale(power).0
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                self.square_root()
            }
            fn exp(self) -> Self {
                Self::exp(self)
            }
            #[cfg(test)]
            fn exp_m1(self) -> Self {
                Self::exp_m1(self)
            }
            fn ln(self) -> Self {
                Self::ln(self)
            }
            fn ln_1p(self) -> Self {
                Self::ln_1p(self)
            }
            #[cfg(test)]
            fn pow(self, y: Self) -> Self {
                Self::pow(self, y)
            }
            #[cfg(test)]
            fn powi(self, n: i32) -> Self {
                self.raw_powi(n).0
            }
            fn sin_cos(self) -> (Self, Self) {
                Self::sin_cos(self)
            }
            fn atan2(self, x: Self) -> Self {
                Self::atan2(self, x)
            }
            fn normal_tail(self) -> Self {
                Self::normal_tail(self)
            }
            #[cfg(test)]
            fn ln_normal_tail(self) -> Self {
                Self::ln_normal_tail(self)
            }
            fn normal_tail_inverse(self) -> Self {
                Self::normal_tail_inverse(self)
            }
        }
    };
}

plain_real!([] Dd, 100);
plain_real!([<const N: usize>] Wide<N>, 64 * N as i32 - FUNCTION_LOSS as i32);
