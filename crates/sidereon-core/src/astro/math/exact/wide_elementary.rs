//! Elementary functions of [`Wide`] numbers.
//!
//! The relative error of every function is below `2^(56 - 64 N)`, 200 bits
//! for `N = 4`, for arguments within the stated range; NaN outside it. Sine
//! and cosine have an absolute error of [`sin_cos_floor`] besides, which only
//! matters next to a multiple of `pi/2`.
//!
//! `e` is `2^(1 - 64 N)`, the largest relative error of one operation (eight
//! of them for a square root). The functions reduce the argument with the
//! constants `pi/2` and `ln 2`, halve it a few times, sum a Taylor series
//! until its terms fall below the last place, and undo the halving with
//! formulas that keep relative accuracy next to zero:
//!
//! - `exp(2s) - 1 = m (m + 2)` for `m = exp(s) - 1`,
//! - `sin 2s = 2 sin s (1 + c)`, `cos 2s - 1 = 2c (2 + c)` for `c = cos s - 1`,
//! - `atan q = 2 atan(q / (1 + sqrt(1 + q^2)))`.
//!
//! Each halving adds at most `20 e`, there are at most 40, and a series adds
//! a few `e`, so these stay below `2^10 e`. Larger factors have three causes:
//!
//! - `x^y` turns the absolute error `20 |y ln x| e` of the exponent into a
//!   relative one, so the bound holds for `|y ln x| <= 2^30` only. `x^n` by
//!   repeated squaring has at most `2 |n| e`.
//! - `exp(-x^2/2)` in the normal tail does the same with the error `x^2 e` of the
//!   square, below `2^31 e` for `|x| <= 2^15`. For larger `x` the bound grows
//!   by the factor `1 + x^2 2^-30`.
//! - `Q(x) exp(x^2/2)` is the difference of `exp(x^2/2)/2` and a series for
//!   small `x`, where at most 39 bits cancel, and a continued fraction of up to
//!   `2^15` steps, `3 e` each, above. With at most `2^12 e` in the series, this
//!   gives `2^52 e`. `ln Q` and the inverse at most double it.
//!
//! A square is taken as zero below `2^-2^58`, where it is only added to 1 or an
//! argument of a series that begins with 1.
//!
//! Every loop has a number of steps that is fixed before it starts. The two
//! that end by the size of their terms, the central series and the continued
//! fraction, give NaN if the steps do not suffice.

use super::elementary::normal_tail_inverse_estimate;
use super::tables::{HALF_PI_LIMBS, LN2_LIMBS};
use super::wide::Wide;
use super::Decimal;

/// Bits by which the functions fall short of `64 N`.
pub(super) const FUNCTION_LOSS: i64 = 56;

/// `exp x` is defined for `|x| < 2^59`, and `Q(x)` for `|x| < 2^29`. Beyond the
/// negative of `2^EXP_LIMIT` and beyond `2^TAIL_LIMIT` a [`super::Bounded`]
/// takes them as zero.
pub(super) const EXP_LIMIT: i64 = 58;
pub(super) const TAIL_LIMIT: i64 = 28;

/// The exponent of a bound of the absolute error of sine and cosine that comes
/// from `pi/2`, which is held in `min(2N - 1, 40)` limbs, for `|x| < 2^62`.
pub(super) const fn sin_cos_floor(limbs: usize) -> i64 {
    let held = if 2 * limbs - 1 < 40 {
        2 * limbs - 1
    } else {
        40
    };
    66 - 64 * held as i64
}

impl<const N: usize> Wide<N> {
    pub(super) fn one() -> Self {
        Self::from_integer(1)
    }

    pub(super) fn half_pi() -> Self {
        Self::from_limbs(&HALF_PI_LIMBS, 40, N, 1)
    }

    fn ln2() -> Self {
        Self::from_limbs(&LN2_LIMBS, 40, N, 0)
    }

    /// `|self| - k c` for the constant `c = f 2^exponent` whose fraction `f` has
    /// the limbs `source`, and `k < 2^63` near `|self| / c`.
    ///
    /// `c` is the sum of its first `N - 1` limbs and the limbs after them. The
    /// multiple of the first part is exact, and so is its difference from the
    /// argument, so the result keeps its relative accuracy until it reaches the
    /// end of the second part.
    fn reduced(self, k: u64, source: &[u64; 40], exponent: i64) -> Self {
        let first = Self::from_limbs(source, 40, N - 1, exponent);
        let left = 41 - N;
        let second = Self::from_limbs(source, left, N.min(left), exponent - 64 * (N as i64 - 1));
        self.magnitude() - first.mul_small(k).0 - second.mul_small(k).0
    }

    fn sqrt_two_pi() -> Self {
        Self::half_pi().scale(2).square_root()
    }

    pub(super) fn square_root(self) -> Self {
        self.sqrt_exact().0
    }

    /// The square, or zero where it is below `2^-2^58`: nothing beside 1, and
    /// maybe out of the range of the exponents.
    fn squared_beside_one(self) -> Self {
        if self.exponent() < -(1 << 57) {
            return Self::ZERO;
        }
        self * self
    }

    /// `|self| <= 2^bits`, false for NaN.
    fn within(self, bits: i64) -> bool {
        !self.is_nan() && (self.is_zero() || self.exponent() <= bits)
    }

    /// The decimal constant, and whether it is exact.
    pub(super) const fn from_decimal(decimal: &Decimal) -> (Self, bool) {
        let mut value = Self::from_integer(decimal.digits);
        let mut exact = true;
        let mut left = decimal.exponent.unsigned_abs();
        while left > 0 {
            // At most 10^19 at a time.
            let count = if left > 19 { 19 } else { left };
            let power = 10u64.pow(count);
            let (next, step) = if decimal.exponent > 0 {
                value.mul_small(power)
            } else {
                value.div_small(power)
            };
            value = next;
            exact &= step;
            left -= count;
        }
        (
            if decimal.negative {
                value.negate()
            } else {
                value
            },
            exact,
        )
    }

    /// `1 + z n1/d1 (1 + z n2/d2 (1 + ...))` for `(n_k, d_k) = divisor(k)`,
    /// `n_k <= d_k` and `|z| < 1/16`, with as many terms as the size of `z` calls
    /// for. Each term is below 1/16 of the one before.
    fn nested_series(z: Self, divisor: impl Fn(u64) -> (u64, u64)) -> Self {
        if z.is_zero() {
            return Self::one();
        }
        if z.is_nan() || z.exponent() > -4 {
            return Self::NAN;
        }
        // Each factor z n/d takes the terms down by at least these bits.
        let mut terms = 1;
        let mut bits = 0;
        while bits <= 64 * N as i64 + 8 {
            let (n, d) = divisor(terms);
            bits += -z.exponent() + i64::from((d / n).ilog2());
            terms += 1;
        }
        let mut sum = Self::one();
        for k in (1..terms).rev() {
            let (n, d) = divisor(k);
            sum = Self::one() + (z * sum).mul_small(n).0.div_small(d).0;
        }
        sum
    }

    /// `exp(r) - 1` for `|r| <= 1`.
    fn exp_m1_small(self) -> Self {
        let halvings = (6 + N as i64).min(40);
        let s = self.scale(-halvings);
        let mut m = s * Self::nested_series(s, |k| (1, k + 1));
        for _ in 0..halvings {
            m = m * (m + 2.0);
        }
        m
    }

    /// `k` and `x - k ln 2`, below 0.35 or so in magnitude, for `|x| < 2^59`.
    fn exp_reduce(self) -> (i64, Self) {
        let k = (self / Self::ln2()).nearest_i64();
        let r = self.reduced(k.unsigned_abs(), &LN2_LIMBS, 0);
        (k, if self.is_negative() { r.negate() } else { r })
    }

    /// `exp x` for `|x| < 2^59`.
    pub(super) fn exp(self) -> Self {
        if !self.within(59) {
            return Self::NAN;
        }
        let (k, r) = self.exp_reduce();
        (r.exp_m1_small() + 1.0).scale(k)
    }

    /// `exp(x) - 1` for `|x| < 2^59`.
    #[cfg(test)]
    pub(super) fn exp_m1(self) -> Self {
        if !self.within(59) {
            return Self::NAN;
        }
        let (k, r) = self.exp_reduce();
        if k == 0 {
            r.exp_m1_small()
        } else {
            (r.exp_m1_small() + 1.0).scale(k) - 1.0
        }
    }

    /// `ln((1 + s)/(1 - s)) = 2 (s + s^3/3 + s^5/5 + ...)` for `|s| < 0.18`.
    fn ln_from_ratio(s: Self) -> Self {
        // As nested factors: s^(2k+1)/(2k+1) = s^(2k-1)/(2k-1) z (2k-1)/(2k+1).
        (s * Self::nested_series(s.squared_beside_one(), |k| (2 * k - 1, 2 * k + 1))).scale(1)
    }

    /// `ln x` for `x > 0`.
    pub(super) fn ln(self) -> Self {
        if self.is_nan() || self.is_zero() || self.is_negative() {
            return Self::NAN;
        }
        // A fraction between about sqrt(1/2) and sqrt(2).
        let mut k = self.exponent();
        let mut m = self.scale(-k);
        if m.nearest_f64() < std::f64::consts::FRAC_1_SQRT_2 {
            m = m.scale(1);
            k -= 1;
        }
        // m - 1 is exact, so m next to 1 keeps its relative accuracy.
        let part = Self::ln_from_ratio((m - 1.0) / (m + 1.0));
        let multiple = Self::ln2().mul_small(k.unsigned_abs()).0;
        if k < 0 {
            part - multiple
        } else {
            part + multiple
        }
    }

    /// `ln(1 + x)` for `x > -1`.
    pub(super) fn ln_1p(self) -> Self {
        // Below 1/4 in magnitude. NaN is passed on by `ln`.
        if self.within(-2) {
            Self::ln_from_ratio(self / (self + 2.0))
        } else {
            (self + 1.0).ln()
        }
    }

    /// `x^y` for `x > 0` with `|y ln x| < 2^59`, `0^y` for `y > 0`, `x^0 = 1`.
    #[cfg(test)]
    pub(super) fn pow(self, y: Self) -> Self {
        if y.is_zero() && !self.is_nan() {
            return Self::one();
        }
        if self.is_zero() && !y.is_nan() && !y.is_negative() {
            return self;
        }
        (y * self.ln()).exp()
    }

    /// `x^n` by repeated squaring, and whether it is exact.
    #[cfg(test)]
    pub(super) fn integer_power(self, n: i32) -> (Self, bool) {
        if self.is_nan() {
            return (self, false);
        }
        let mut result = Self::one();
        let mut exact = true;
        let mut factor = self;
        let mut left = n.unsigned_abs();
        while left > 0 {
            if left & 1 != 0 {
                let (next, step) = result.mul_exact(factor);
                result = next;
                exact &= step;
            }
            left >>= 1;
            if left > 0 {
                let (next, step) = factor.mul_exact(factor);
                factor = next;
                exact &= step;
            }
        }
        if n < 0 {
            let (inverse, step) = Self::one().div_exact(result);
            return (inverse, exact && step);
        }
        (result, exact)
    }

    /// `sin x` and `cos x` for `|x| < 2^62`.
    pub(super) fn sin_cos(self) -> (Self, Self) {
        if !self.within(62) {
            return (Self::NAN, Self::NAN);
        }
        let k = (self / Self::half_pi()).nearest_i64();
        let r = self.reduced(k.unsigned_abs(), &HALF_PI_LIMBS, 1);
        let r = if self.is_negative() { r.negate() } else { r };

        let halvings = (4 + N as i64).min(40);
        let r = r.scale(-halvings);
        let z = r.squared_beside_one().negate();
        let mut sine = r * Self::nested_series(z, |k| (1, 2 * k * (2 * k + 1)));
        let mut cosine_m1 =
            z.scale(-1) * Self::nested_series(z, |k| (1, (2 * k + 1) * (2 * k + 2)));
        for _ in 0..halvings {
            sine = (sine * (cosine_m1 + 1.0)).scale(1);
            cosine_m1 = (cosine_m1 * (cosine_m1 + 2.0)).scale(1);
        }
        let cosine = cosine_m1 + 1.0;
        match k & 3 {
            0 => (sine, cosine),
            1 => (cosine, -sine),
            2 => (-sine, -cosine),
            _ => (-cosine, sine),
        }
    }

    /// The angle of the point `(x, y)`, with `self` as `y`, in `(-pi, pi]`; 0
    /// for the origin.
    pub(super) fn atan2(self, x: Self) -> Self {
        if self.is_nan() || x.is_nan() {
            return Self::NAN;
        }
        let (vertical, horizontal) = (self.magnitude(), x.magnitude());
        let swapped = vertical.order(horizontal) == Some(std::cmp::Ordering::Greater);
        let (small, large) = if swapped {
            (horizontal, vertical)
        } else {
            (vertical, horizontal)
        };
        if large.is_zero() {
            return Self::ZERO;
        }
        let halvings = 4 + N as i64 / 2;
        let mut q = small / large;
        for _ in 0..halvings {
            q = q / ((q.squared_beside_one() + 1.0).square_root() + 1.0);
        }
        let series =
            Self::nested_series(q.squared_beside_one().negate(), |k| (2 * k - 1, 2 * k + 1));
        let angle = (q * series).scale(halvings);
        let angle = match (swapped, x.is_negative()) {
            (false, false) => angle,
            (true, false) => Self::half_pi() - angle,
            (true, true) => Self::half_pi() + angle,
            (false, true) => Self::half_pi().scale(1) - angle,
        };
        if self.is_negative() {
            -angle
        } else {
            angle
        }
    }

    /// `x + x^3/3 + x^5/(3 5) + ...`, which is
    /// `sqrt(2 pi) exp(x^2/2) (1/2 - Q(x))`, for `|x| < 8`. The terms fall from
    /// the one with `2n + 1 > x^2` on. It takes 733 terms for 2,304 bits and `x = 8`,
    /// and the limit is `64 N + 256`.
    fn central_series(self) -> Self {
        if !self.within(3) {
            return Self::NAN;
        }
        // The second term is x^2/3 times the first.
        let steps = 64 * N as u64 + 256;
        if self.is_zero() || self.exponent() < -(steps as i64) {
            return self;
        }
        let square = self * self;
        let mut term = self;
        let mut sum = self;
        for n in 1..=steps {
            term = (term * square).div_small(2 * n + 1).0;
            sum = sum + term;
            if term.exponent() <= sum.exponent() - 64 * N as i64 - 4 {
                return sum;
            }
        }
        Self::NAN
    }

    /// `R(x) = Q(x) exp(x^2/2)` for `x >= 0`.
    ///
    /// Above the limit, `1/(x + 1/(x + 2/(x + 3/(x + ...)))) / sqrt(2 pi)`,
    /// Laplace's continued fraction. Its partial numerators and denominators
    /// are positive, so successive convergents `A_j/B_j` lie on opposite sides
    /// of the value and differ by `(j - 1)!/(B_j B_(j-1))`, which bounds the
    /// error. The recurrence for `A_j` and `B_j` adds positive terms only. It
    /// takes 13,500 steps for 2,304 bits next to the limit, and at most `2^15`.
    fn scaled_tail(self) -> Self {
        let limit = match N {
            0..=5 => 4.0,
            6..=15 => 6.0,
            _ => 7.0,
        };
        if self.is_nan() {
            return self;
        }
        if (self - limit).is_negative() {
            return self.squared_beside_one().scale(-1).exp().scale(-1)
                - self.central_series() / Self::sqrt_two_pi();
        }
        let (mut a, mut a_before) = (Self::one(), Self::ZERO);
        let (mut b, mut b_before) = (self, Self::one());
        let mut factorial = Self::one();
        for j in 1..=1 << 15 {
            if factorial.exponent() + 64 * N as i64 + 4 <= a.exponent() + b_before.exponent() {
                return a / (b * Self::sqrt_two_pi());
            }
            factorial = factorial.mul_small(j).0;
            let a_next = self * a + a_before.mul_small(j).0;
            let b_next = self * b + b_before.mul_small(j).0;
            (a_before, a) = (a, a_next);
            (b_before, b) = (b, b_next);
            if b.is_nan() {
                // The square of the argument is out of range.
                break;
            }
        }
        Self::NAN
    }

    /// The normal tail `Q(x)` for `|x| < 2^29`.
    pub(super) fn normal_tail(self) -> Self {
        if !self.within(29) {
            return Self::NAN;
        }
        let x = self.magnitude();
        let tail = x.squared_beside_one().scale(-1).negate().exp() * x.scaled_tail();
        if self.is_negative() {
            Self::one() - tail
        } else {
            tail
        }
    }

    /// `ln Q(x)` for `x > -2^29`, up to where `x^2` is out of range.
    pub(super) fn ln_normal_tail(self) -> Self {
        if self.is_nan() || self.is_negative() {
            return self.negate().normal_tail().negate().ln_1p();
        }
        self.scaled_tail().ln() - self.squared_beside_one().scale(-1)
    }

    /// The `x` with `Q(x) = p` for `0 < p < 1`.
    ///
    /// For `p <= 1/2`, steps `x + d + x d^2/2 + (2 x^2 + 1) d^3/6` with
    /// `d = (Q(x) - p)/phi(x)`, as for the double-double. The omitted part is
    /// near `x^3 d^4/4`; the last step is the one where that is below the last
    /// place.
    ///
    /// Where `exp(x^2/2)` is out of range, Newton steps on `ln Q(x) = ln p`,
    /// which omit about `d^2/(2x)`.
    pub(super) fn normal_tail_inverse(self) -> Self {
        let complement = self.negate() + 1.0;
        let inside = |p: Self| !(p.is_nan() || p.is_zero() || p.is_negative());
        if !inside(self) || !inside(complement) {
            return Self::NAN;
        }
        let half_minus_p = self.negate() + 0.5;
        if half_minus_p.is_negative() {
            return complement.normal_tail_inverse().negate();
        }
        if half_minus_p.is_zero() {
            return Self::ZERO;
        }
        let central = half_minus_p.nearest_f64() < 0.19;
        let ln_p = self.ln();
        let close = self.to_dd().normal_tail_inverse();
        let mut x = if close.hi > 0.0 {
            Self::from(close)
        } else {
            Self::from_f64(normal_tail_inverse_estimate(
                ln_p.nearest_f64(),
                half_minus_p.nearest_f64(),
            ))
        };
        let by_logarithm = self.exponent() < -(1 << 56);
        // A step from 2^-30 or better leaves the last place after six more.
        for _ in 0..16 {
            if x.is_nan() || x.is_zero() || x.is_negative() {
                break;
            }
            let bits = 64 * N as i64 + 8;
            if by_logarithm {
                let d = (x.ln_normal_tail() - ln_p) * x.scaled_tail() * Self::sqrt_two_pi();
                let relative = d.exponent() - x.exponent();
                x = x + d;
                if d.is_zero() || 2 * relative < -bits {
                    return x;
                }
                continue;
            }
            let square = x * x;
            let growth = square.scale(-1).exp();
            let d = if central {
                half_minus_p * Self::sqrt_two_pi() * growth - x.central_series()
            } else {
                (x.scaled_tail() - self * growth) * Self::sqrt_two_pi()
            };
            let d2 = d * d;
            let cubic = (square.scale(1) + 1.0) * d2 * d;
            let relative = d.exponent() - x.exponent();
            let size = x.exponent().max(1);
            x = x + d + (x * d2).scale(-1) + cubic.div_small(6).0;
            if d.is_zero() || 4 * relative + 6 * size < -bits {
                return x;
            }
        }
        Self::NAN
    }
}
