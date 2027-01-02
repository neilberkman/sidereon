//! Correctly rounded results: the exact value of an equation for the given
//! doubles, rounded once.
//!
//! A model writes its equations once, as a [`Formula`] over the number type
//! [`Real`], and calls [`nearest`]:
//!
//! ```text
//! struct Mapping { elevation: f64, a: f64 }
//!
//! impl Formula<1> for Mapping {
//!     fn evaluate<T: Real>(&self) -> [T; 1] {
//!         const B: Decimal = Decimal::new("0.0029");
//!         let sine = T::from(self.elevation).sin();
//!         let top = T::from(1.0) + T::from(self.a) / (T::from(B) + 1.0);
//!         [top / (sine + T::from(self.a) / (sine + T::from(B)))]
//!     }
//! }
//!
//! let [mapping] = nearest(&Mapping { elevation, a })?;
//! ```
//!
//! # Numbers
//!
//! - [`Dd`], a double-double with about 106 bits. Fast.
//! - [`BoundedLanes`], a double-double with bounds that take few operations and functions
//!   with some 74 bits, for several evaluations at a time, and [`Rough`], a double
//!   with a bound for decisions.
//! - [`Wide`], fixed-size numbers of 256 or more bits.
//! - [`Bounded`], one of these with a proven bound of its absolute error, which
//!   every operation carries along. The driver uses this one, so a model
//!   states no error bound of its own.
//! - [`Quick`], a double-double with one bound for a whole formula. It is not part
//!   of the driver here. The forms of `iod.rs` and `relative.rs` take it first.
//! - [`Decimal`], a constant given in decimal digits, for use in all of them.
//!
//! # Driver
//!
//! [`quickly`] first evaluates the formula with [`BoundedLanes`] numbers, whose functions have
//! fewer bits, and goes on with the others below where that decides nothing.
//!
//! The formula is evaluated with `Bounded<Dd>`. If every result has only one
//! possible rounding within its bound, that is the answer (Ziv's rounding test:
//! "Fast evaluation of elementary mathematical functions with correctly rounded
//! last bit", ACM TOMS 17(3), 1991). Otherwise it is evaluated again with 256
//! bits, and then with 2,304 bits. A function takes some 5 microseconds in the
//! second step and up to 2 milliseconds in the third, where a number has 328
//! bytes.
//!
//! On `wasm32` the step with 256 bits is left out, because every formula is compiled
//! once more for it. Formulas that need it for ordinary arguments keep it
//! ([`Formula::KEEPS_256_BITS`]). The results are the same wherever the exact value is
//! defined. They can differ for a formula that leaves the domain of a function by so
//! little that 256 bits do not show it, such as `asin(cosh(1e-323))`. Without the step,
//! arguments that it would decide take about 50 to 130 times as long, up to about 300
//! times.
//!
//! An operation of the wide numbers that loses no bits adds nothing to the
//! bound, so a value reached by exact operations has the bound zero and is
//! rounded as it is, ties to even. This decides sums, products, quotients and
//! square roots whose result is a double or a tie. With 2,304 bits every sum of
//! doubles is exact, and so is every sum of products of doubles with magnitudes
//! from `2^-500` to `2^500`. A difference that cancels completely after inexact
//! operations is rounded to the nearest double as zero, because its bound is
//! then below half of the least double.
//!
//! A result beyond the doubles is infinite, and a zero is positive.
//!
//! # Undecided results
//!
//! What remains is a value whose bound still holds a midpoint of two doubles
//! (for rounding upward: a double) in the last step, although it was not
//! reached by exact operations: `x/3*3`, or `sin^2 x + cos^2 x` rounded upward.
//! The driver returns [`Undecided`] with the rounding for the case that the
//! value is that midpoint or double, so ties go to even as everywhere else. A
//! model accepts it with
//!
//! ```text
//! let [mapping] = nearest(&formula).or_else(Undecided::assume)?;
//! ```
//!
//! This is an assumption, not a proof: a value whose bound is below `2^-128` of
//! the distance between the two doubles and holds the midpoint is taken for the
//! midpoint. The bound of plain operations is near `2^-2300` of their largest
//! intermediate result, and that of functions near `2^-2250`. It is larger where a
//! remainder was added with [`Real::with_remainder`]. A larger bound than that
//! gives no assumed value.
//!
//! What is too small for these numbers is not taken for zero. `exp(-10^300)`
//! rounded upward is the least double, and `1 - exp(-10^300)` rounded upward is 1.
//! Where such a number has gone through an operation after which its side is no
//! longer known, or the sign of the result, an undecided result has no assumed
//! value either.
//!
//! An undecided result outside of the domain of a function has no assumed
//! value. The same holds for a sine or cosine of an argument from `2^62`, and
//! for an exponential function or power above `exp(2^58)`. Below that, a result
//! beyond the doubles is infinite as usual.
//!
//! # Branches, series and iterations
//!
//! [`Real::compare`] gives no answer where the bounds leave the order open. A
//! branch that changes the result then returns [`Real::undecided`], and the
//! driver repeats the formula with more digits. [`Real::max`] and [`Real::min`]
//! need no such care. [`Real::to_f64`] may choose a starting value, or one of
//! several forms with the same exact value, but not between different results.
//!
//! A formula that stops a series or an iteration adds a bound of what it leaves
//! out with [`Real::with_remainder`]. [`Real::BITS`] says how far to go.
//!
//! Next to the end of a domain, as in `sqrt(1 - x^2)` for `x = 1`, a bound may
//! reach past it. The exact argument is taken to lie in the domain wherever the
//! bound allows that.

use std::cmp::Ordering;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

mod bound;
mod bounded;
mod bounded_lanes;
mod dd;
mod elementary;
mod lane;
mod quick;
mod rough;
mod tables;
mod wide;
mod wide_elementary;

#[cfg(test)]
mod tests;

pub(crate) use bounded::{Bounded, Rounding};
pub(crate) use bounded_lanes::{quickly, BoundedLanes};
pub(crate) use dd::Dd;
pub(crate) use lane::Lane;
pub(crate) use quick::{Quick, QuickTrig};
pub(crate) use rough::Rough;
pub(crate) use wide::Wide;

/// A constant given by decimal digits, read exactly.
///
/// `Decimal::new("398600.4415")` is evaluated at compile time where it
/// initializes a `const`.
///
/// A literal such as `0.0029` in a formula is not the decimal number but the
/// double next to it. Where the equation means the number, it takes a `Decimal`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Decimal {
    digits: u128,
    exponent: i32,
    negative: bool,
    value: Dd,
    exact: bool,
}

impl Decimal {
    /// Reads digits with an optional sign, decimal point and exponent, as in
    /// `-1.25e-3`. At most 38 digits.
    pub(crate) const fn new(text: &str) -> Self {
        let bytes = text.as_bytes();
        let mut i = 0;
        let negative = !bytes.is_empty() && bytes[0] == b'-';
        if negative {
            i = 1;
        }
        let (mut digits, mut count, mut after_point) = (0u128, 0, 0);
        let mut point = false;
        while i < bytes.len() && bytes[i] != b'e' && bytes[i] != b'E' {
            if bytes[i] == b'.' {
                assert!(!point, "two decimal points");
                point = true;
            } else {
                assert!(bytes[i].is_ascii_digit(), "not a decimal number");
                assert!(digits < 10u128.pow(37), "more than 38 digits");
                digits = 10 * digits + (bytes[i] - b'0') as u128;
                count += 1;
                after_point += point as i32;
            }
            i += 1;
        }
        assert!(count > 0, "no digits");
        let mut exponent = 0;
        if i < bytes.len() {
            i += 1;
            let minus = i < bytes.len() && bytes[i] == b'-';
            if minus || (i < bytes.len() && bytes[i] == b'+') {
                i += 1;
            }
            assert!(i < bytes.len(), "no exponent");
            while i < bytes.len() {
                assert!(bytes[i].is_ascii_digit(), "not a decimal exponent");
                exponent = 10 * exponent + (bytes[i] - b'0') as i32;
                assert!(exponent < 1000, "exponent out of range");
                i += 1;
            }
            if minus {
                exponent = -exponent;
            }
        }
        let mut decimal = Self {
            digits,
            exponent: exponent - after_point,
            negative,
            value: Dd::ZERO,
            exact: false,
        };
        let (wide, exact) = Wide::<4>::from_decimal(&decimal);
        decimal.value = wide.to_dd();
        decimal.exact = exact && decimal.value.lo == 0.0;
        decimal
    }
}

/// The nearest double-double, with a relative error below `2^-106` for
/// magnitudes above `2^-900`.
impl From<Decimal> for Dd {
    #[inline(always)]
    fn from(decimal: Decimal) -> Self {
        decimal.value
    }
}

impl<const N: usize> From<Decimal> for Wide<N> {
    fn from(decimal: Decimal) -> Self {
        Self::from_decimal(&decimal).0
    }
}

/// The numbers a formula is written in.
///
/// Doubles and [`Decimal`] constants convert with `T::from`. The right-hand
/// side of an operator may be a double, which is faster than converting it
/// first. The functions without a comment are the usual ones. The Rust
/// documentation of [`Dd`] and [`Wide`] states their ranges and bounds.
pub(crate) trait Real:
    Copy
    + Debug
    + From<f64>
    + From<Decimal>
    + Neg<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    /// The relative accuracy of the functions is `2^-BITS`.
    const BITS: i32;

    /// The product of two doubles, exactly.
    fn product(a: f64, b: f64) -> Self;
    fn pi() -> Self;
    /// A value without a decided rounding, for a branch that [`Real::compare`]
    /// leaves open.
    fn undecided() -> Self;

    /// The value, known to be off by at most the magnitude of `bound`. It
    /// should fall with [`Real::BITS`], or the result stays undecided.
    fn with_remainder(self, bound: Self) -> Self;

    /// A double near the value, for starting values and table indices. It is
    /// not the result of a formula.
    fn to_f64(self) -> f64;
    /// The sign of the computed value. [`Real::compare`] with zero tells whether
    /// it is that of the exact one.
    fn is_negative(self) -> bool;
    /// The order of the exact values, where it is certain.
    fn compare(self, rhs: Self) -> Option<Ordering>;
    fn max(self, rhs: Self) -> Self;
    fn min(self, rhs: Self) -> Self;
    fn abs(self) -> Self;

    /// The product with `2^power`, exactly.
    fn scale(self, power: i32) -> Self;

    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    /// `exp(x) - 1`.
    #[cfg(test)]
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    /// `ln(1 + x)`.
    fn ln_1p(self) -> Self;
    /// `x^y` for `x > 0`; also `0^y` for `y > 0`, and `x^0 = 1` for every number.
    #[cfg(test)]
    fn pow(self, y: Self) -> Self;
    #[cfg(test)]
    fn powi(self, n: i32) -> Self;
    fn sin_cos(self) -> (Self, Self);
    /// The angle of the point `(x, self)`, in `(-pi, pi]`; 0 for the origin.
    fn atan2(self, x: Self) -> Self;
    /// `Q(x)`, the integral of the standard normal density from `x` up.
    fn normal_tail(self) -> Self;
    /// `ln Q(x)`.
    #[cfg(test)]
    fn ln_normal_tail(self) -> Self;
    /// The `x` with `Q(x) = p` for `0 < p < 1`.
    fn normal_tail_inverse(self) -> Self;

    fn sin(self) -> Self {
        self.sin_cos().0
    }

    fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// `asin x`, the angle of `(sqrt(1 - x^2), x)`. In units of `u^2` for a
    /// [`Dd`], `(1 - x)(1 + x)` has 2 + 2 + 5, of which the root keeps half and
    /// adds 25/8: 7.7. A relative change of a coordinate changes an angle at
    /// most by the same relative amount, so this and the 42 of `atan2` add up.
    fn asin(self) -> Self {
        self.atan2(((-self + 1.0) * (self + 1.0)).sqrt())
    }

    /// `acos x`, the angle of `(x, sqrt(1 - x^2))`, as [`Real::asin`].
    #[cfg(test)]
    fn acos(self) -> Self {
        ((-self + 1.0) * (self + 1.0)).sqrt().atan2(self)
    }

    /// `sinh x`: with `m = exp(|x|) - 1`, half of `m + m/(m + 1)`, two terms of
    /// one sign. For a [`Dd`], in units of `u^2`: `m` has 21, the quotient, at
    /// most half of the sum, 2 + 15 more, and the sum 3: `21 + 17/2 + 3`.
    #[cfg(test)]
    fn sinh(self) -> Self {
        let m = self.abs().exp_m1();
        let result = (m + m / (m + 1.0)).scale(-1);
        if self.is_negative() {
            -result
        } else {
            result
        }
    }

    /// `cosh x`: half of `e + 1/e` for `e = exp(|x|)`. For a [`Dd`], in units of
    /// `u^2`: `4.1 tanh |x|` for `e`, `15/(e^2 + 1)` for the reciprocal and 3 for
    /// the sum, at most 10.5.
    #[cfg(test)]
    fn cosh(self) -> Self {
        let e = self.abs().exp();
        (e + Self::from(1.0) / e).scale(-1)
    }

    /// `tanh x`: `m/(m + 2)` for `m = exp(2|x|) - 1`, and above 1
    /// `1 - 2t/(1 + t)` for `t = exp(-2|x|)`, which does not overflow. For a
    /// [`Dd`], in units of `u^2`: 21 for `m`, counted `2/(m + 2)` times, 2 for
    /// the sum, 15 for the quotient. Above 1 the quotient is below 0.32 of the
    /// result, and the difference has 3.
    #[cfg(test)]
    fn tanh(self) -> Self {
        let a = self.abs();
        let result = if a.to_f64() > 1.0 {
            let t = (-a).scale(1).exp();
            Self::from(1.0) - t.scale(1) / (t + 1.0)
        } else {
            let m = a.scale(1).exp_m1();
            m / (m + 2.0)
        };
        if self.is_negative() {
            -result
        } else {
            result
        }
    }

    /// `asinh x`: `ln(1 + a + a^2/(1 + sqrt(1 + a^2)))` for `a = |x|`. For a
    /// [`Dd`], in units of `u^2`: the quotient, at most half of its sum with
    /// `a`, has 5 for the square, 8.7 for the denominator and 15; the sum has 3
    /// and the logarithm 2.
    fn asinh(self) -> Self {
        let a = self.abs();
        let square = a * a;
        let result = (a + square / ((square + 1.0).sqrt() + 1.0)).ln_1p();
        if self.is_negative() {
            -result
        } else {
            result
        }
    }

    /// `self * factor + addend`.
    #[cfg(test)]
    fn mul_add(self, factor: f64, addend: Self) -> Self {
        self * factor + addend
    }

    /// `c0 + x (c1 + x (c2 + ...))` for the coefficients `[c0, c1, ...]`.
    fn polynomial(self, coefficients: &[Self]) -> Self {
        let mut terms = coefficients.iter().rev();
        let Some(&last) = terms.next() else {
            return Self::from(0.0);
        };
        terms.fold(last, |sum, &c| sum * self + c)
    }

    /// The sum of the products of doubles `a[i] b[i]`, each formed exactly.
    fn dot(a: &[f64], b: &[f64]) -> Self {
        assert_eq!(a.len(), b.len(), "dot product of different lengths");
        a.iter()
            .zip(b)
            .fold(Self::from(0.0), |sum, (&a, &b)| sum + Self::product(a, b))
    }
}

/// Equations with `M` results.
pub(crate) trait Formula<const M: usize> {
    /// Whether the step with 256 bits is there on `wasm32` too. It has no effect on the
    /// results.
    const KEEPS_256_BITS: bool = false;

    fn evaluate<T: Real>(&self) -> [T; M];
}

/// No precision decided the rounding of a result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Undecided<const M: usize> {
    /// The results. Those not decided are rounded as if the exact value were the
    /// midpoint of two doubles that its last bound holds, to the double with the
    /// even last bit, or for rounding upward as if it were the double that its
    /// bound holds. NaN where the formula left the domain of a function, where the
    /// bound is not below `2^-128` of the distance between the two doubles, or
    /// where the exact value is known not to be that number.
    pub(crate) assumed: [f64; M],
}

impl<const M: usize> Undecided<M> {
    /// The assumed results, if there is one for each, for use as
    /// `nearest(&formula).or_else(Undecided::assume)`.
    ///
    /// This takes a value that its last bound, below `2^-128` of the distance
    /// between the two doubles, does not tell from a midpoint (or a double) for
    /// that number. The exact value could still differ from it.
    pub(crate) fn assume(self) -> Result<[f64; M], Self> {
        if self.assumed.iter().any(|x| x.is_nan()) {
            Err(self)
        } else {
            Ok(self.assumed)
        }
    }
}

/// The results of `formula`, each rounded once to the nearest double, ties to
/// even.
pub(crate) fn nearest<const M: usize>(formula: &impl Formula<M>) -> Result<[f64; M], Undecided<M>> {
    rounded(formula, Rounding::Nearest)
}

/// The smallest doubles that are not below the results of `formula`.
#[cfg(test)]
pub(crate) fn upward<const M: usize>(formula: &impl Formula<M>) -> Result<[f64; M], Undecided<M>> {
    rounded(formula, Rounding::Up)
}

fn rounded<const M: usize>(
    formula: &impl Formula<M>,
    rounding: Rounding,
) -> Result<[f64; M], Undecided<M>> {
    let mut results = [0.0; M];
    let values = formula.evaluate::<Bounded<Dd>>();
    for (result, value) in results.iter_mut().zip(values) {
        match value.round(rounding) {
            Ok(double) => *result = double,
            Err(_) => return rounded_wide(formula, rounding),
        }
    }
    Ok(results)
}

#[cold]
#[inline(never)]
fn rounded_wide<const M: usize, F: Formula<M>>(
    formula: &F,
    rounding: Rounding,
) -> Result<[f64; M], Undecided<M>> {
    // The step with 256 bits only saves time: where the exact value is defined, the
    // last step decides whatever it decides, in the same way. WebAssembly modules do
    // without its code for most formulas.
    if const { cfg!(not(target_arch = "wasm32")) || F::KEEPS_256_BITS } {
        if let Ok(results) = rounded_with::<M, 4>(formula, rounding) {
            return Ok(results);
        }
    }
    rounded_with::<M, 36>(formula, rounding)
}

/// The results of an evaluation with `N` limbs.
fn rounded_with<const M: usize, const N: usize>(
    formula: &impl Formula<M>,
    rounding: Rounding,
) -> Result<[f64; M], Undecided<M>> {
    let results = formula
        .evaluate::<Bounded<Wide<N>>>()
        .map(|value| value.round(rounding));
    let doubles = results.map(|result| result.unwrap_or_else(|assumed| assumed));
    if results.iter().all(Result::is_ok) {
        Ok(doubles)
    } else {
        Err(Undecided { assumed: doubles })
    }
}
