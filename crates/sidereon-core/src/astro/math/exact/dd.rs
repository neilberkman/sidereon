//! Double-double numbers: the unevaluated sum of two doubles.
//!
//! `u` is `2^-53`. Every bound below is a bound of the relative error, holds
//! for every pair of normalized arguments, cancellation included, and assumes
//! that nonzero magnitudes stay between `2^-900` and `2^900`, where the
//! error-free products are exact.
//!
//! | Operation | Bound | Source |
//! |---|---|---|
//! | `Dd + Dd` | `3u^2 + 13u^3` | JMP algorithm 6, theorem 3.1 |
//! | `Dd + f64` | `2u^2` | JMP algorithm 4, theorem 2.2 |
//! | `Dd * Dd` | `5u^2` | JMP algorithm 10; MR theorem 2.6 |
//! | `Dd * f64` | `3u^2` | JMP algorithm 8, theorem 4.2 |
//! | `Dd / f64` | `3u^2` | JMP algorithm 15, theorem 6.2 |
//! | `Dd / Dd` | `15u^2 + 56u^3` | JMP algorithm 17, theorem 7.1 |
//! | square root | `25/8 u^2` | LLMPR algorithm 8, theorem 3.6 |
//! | [`Dd::plus_smaller`], second term up to `s` times the first | `(1 + (2 + 2s)/(1 - s)) u^2` | below |
//!
//! JMP: Joldes, Muller, Popescu, "Tight and rigorous error bounds for basic
//! building blocks of double-word arithmetic", ACM TOMS 44(2), 2017. MR:
//! Muller, Rideau, "Formalization of double-word arithmetic, and comments on
//! ...", ACM TOMS 48(1), 2022. LLMPR: Lefevre, Louvet, Muller, Picot, Rideau,
//! "Accurate calculation of Euclidean norms using double-word arithmetic".
//! The algorithms go back to Dekker (1971), Knuth, and Hida, Li and Bailey
//! ("Quad-double arithmetic: algorithms, implementation, and application").
//!
//! `plus_smaller` adds the high parts exactly, `a + b = s + e`, and rounds
//! twice: `a.lo + b.lo` is below `u (|a| + |b|)`, so its rounding error is
//! below `u^2 (|a| + |b|)`; adding `e`, which is below `u |a + b|`, rounds by
//! at most `u^2 (|a + b| + (|a| + |b|))` up to terms in `u^3`. With
//! `|b| <= s |a|`, `|a| + |b|` is at most `(1 + s)/(1 - s)` times `|a + b|`.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// The sum of two doubles and its rounding error, exactly.
#[inline(always)]
pub(super) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// [`two_sum`] for `|a| >= |b|` or `a = 0`.
#[inline(always)]
pub(super) fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// The product of two doubles and its rounding error, exactly.
///
/// On `aarch64`, `fma_exact` is one instruction. Elsewhere it may be a long
/// software routine, and Dekker's product with Veltkamp's splitting gives the
/// same two doubles faster.
#[inline(always)]
pub(super) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let p = a * b;
        (p, super::super::fma_exact(a, b, -p))
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        two_prod_split(a, b)
    }
}

/// Dekker's product, for factors below `2^995` in magnitude.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline(always)]
pub(super) fn two_prod_split(a: f64, b: f64) -> (f64, f64) {
    // 2^27 + 1.
    const SPLITTER: f64 = 134_217_729.0;
    let split = |x: f64| {
        let c = SPLITTER * x;
        let high = c - (c - x);
        (high, x - high)
    };
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// A number held as `hi + lo`, where `hi` is the double nearest to the sum.
///
/// Comparison operators compare the values.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub(crate) struct Dd {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

impl Dd {
    pub(crate) const ZERO: Self = Self::new(0.0, 0.0);
    pub(crate) const ONE: Self = Self::new(1.0, 0.0);
    pub(crate) const NAN: Self = Self::new(f64::NAN, f64::NAN);

    /// The number `hi + lo`. `hi` has to be the double nearest to that sum, as
    /// it is where `lo` is the rounding error of a constant.
    #[inline(always)]
    pub(crate) const fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// The exact sum of two doubles.
    #[inline(always)]
    pub(crate) fn sum(a: f64, b: f64) -> Self {
        let (hi, lo) = two_sum(a, b);
        Self { hi, lo }
    }

    /// The exact product of two doubles.
    #[inline(always)]
    pub(crate) fn product(a: f64, b: f64) -> Self {
        let (hi, lo) = two_prod(a, b);
        Self { hi, lo }
    }

    #[inline(always)]
    pub(crate) fn fast_sum(a: f64, b: f64) -> Self {
        let (hi, lo) = fast_two_sum(a, b);
        Self { hi, lo }
    }

    /// `self + rhs` where `rhs` is the smaller term; see the module text.
    #[inline(always)]
    pub(super) fn plus_smaller(self, rhs: Self) -> Self {
        let (s, e) = fast_two_sum(self.hi, rhs.hi);
        Self::fast_sum(s, e + (self.lo + rhs.lo))
    }

    /// The product with a power of two, exactly.
    #[inline(always)]
    pub(super) fn scale(self, power: f64) -> Self {
        Self::new(self.hi * power, self.lo * power)
    }

    /// The double nearest to the value.
    #[inline(always)]
    pub(super) const fn nearest_f64(self) -> f64 {
        self.hi
    }

    #[inline(always)]
    pub(super) fn is_negative(self) -> bool {
        self.hi < 0.0
    }

    /// The order of the values; none for NaN.
    #[inline(always)]
    pub(super) fn order(self, rhs: Self) -> Option<std::cmp::Ordering> {
        self.partial_cmp(&rhs)
    }

    #[inline(always)]
    pub(super) fn magnitude(self) -> Self {
        if self.hi < 0.0 {
            -self
        } else {
            self
        }
    }

    /// The square root. Small numbers are scaled, so that it holds for every
    /// positive double.
    #[inline(always)]
    pub(super) fn square_root(self) -> Self {
        // 2^-900.
        if self.hi < f64::from_bits(0x07b0_0000_0000_0000) {
            if self.hi == 0.0 {
                return Self::ZERO;
            }
            if self.hi > 0.0 {
                // 2^400 and 2^-200.
                return self
                    .scale(f64::from_bits(0x58f0_0000_0000_0000))
                    .square_root_scaled()
                    .scale(f64::from_bits(0x3370_0000_0000_0000));
            }
        }
        self.square_root_scaled()
    }

    #[inline(always)]
    fn square_root_scaled(self) -> Self {
        let s = self.hi.sqrt();
        let (p, e) = two_prod(s, s);
        // `hi - s^2` is a double, so this difference is exact.
        let rho = (self.hi - p) - e;
        Self::fast_sum(s, (self.lo + rho) / (2.0 * s))
    }
}

impl From<f64> for Dd {
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self::new(x, 0.0)
    }
}

impl Neg for Dd {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self::new(-self.hi, -self.lo)
    }
}

impl Add for Dd {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (s, e) = two_sum(self.hi, rhs.hi);
        let (t, f) = two_sum(self.lo, rhs.lo);
        let (v, w) = fast_two_sum(s, e + t);
        Self::fast_sum(v, f + w)
    }
}

impl Add<f64> for Dd {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: f64) -> Self {
        let (s, e) = two_sum(self.hi, rhs);
        Self::fast_sum(s, self.lo + e)
    }
}

impl Sub for Dd {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl Sub<f64> for Dd {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: f64) -> Self {
        self + -rhs
    }
}

impl Mul for Dd {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let (p, e) = two_prod(self.hi, rhs.hi);
        Self::fast_sum(p, e + (self.hi * rhs.lo + self.lo * rhs.hi))
    }
}

impl Mul<f64> for Dd {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: f64) -> Self {
        let (p, e) = two_prod(self.hi, rhs);
        Self::fast_sum(p, e + self.lo * rhs)
    }
}

impl Div for Dd {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        // `rhs * q` by JMP algorithm 7.
        let (p, e) = two_prod(rhs.hi, q);
        let (t, f) = fast_two_sum(p, rhs.lo * q);
        let (r, s) = fast_two_sum(t, f + e);
        let d = (self.hi - r) + (self.lo - s);
        Self::fast_sum(q, d / rhs.hi)
    }
}

impl Div<f64> for Dd {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: f64) -> Self {
        let q = self.hi / rhs;
        let (p, e) = two_prod(q, rhs);
        Self::fast_sum(q, (((self.hi - p) - e) + self.lo) / rhs)
    }
}
