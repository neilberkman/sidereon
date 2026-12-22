//! Fixed-size binary floating-point numbers of `64 N` bits.
//!
//! The value is `+-f 2^exponent` with a fraction `f` in `[1/2, 1)` of `N`
//! 64-bit limbs. The methods named `*_exact` return the result with a flag
//! that says whether it is exact. Where it is not, the error is below one unit
//! in the last place of the result, `2^(exponent - 64 N)`, or below
//! [`Wide::ROOT_ERROR_UNITS`] of them for the square root.
//!
//! The exponent has 64 bits, so nothing overflows or underflows between the
//! doubles and the end of a computation. A result whose exponent leaves
//! `+-2^60` is NaN, as is one that is not defined.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::dd::Dd;

/// A number of `64 N` bits, `N >= 4`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wide<const N: usize> {
    /// The fraction, lowest limb first. The top bit is set, except for zero.
    limbs: [u64; N],
    exponent: i64,
    negative: bool,
    nan: bool,
}

impl<const N: usize> Wide<N> {
    /// The largest magnitude of an exponent.
    pub(super) const EXPONENT_LIMIT: i64 = 1 << 60;

    /// Bound of the error of an inexact square root, in units in the last
    /// place.
    pub(super) const ROOT_ERROR_UNITS: u32 = 8;

    pub(crate) const ZERO: Self = Self {
        limbs: [0; N],
        exponent: 0,
        negative: false,
        nan: false,
    };

    pub(crate) const NAN: Self = Self {
        limbs: [0; N],
        exponent: 0,
        negative: false,
        nan: true,
    };

    pub(crate) const fn is_zero(self) -> bool {
        !self.nan && self.limbs[N - 1] == 0
    }

    pub(crate) const fn is_nan(self) -> bool {
        self.nan
    }

    pub(super) const fn is_negative(self) -> bool {
        self.negative
    }

    /// The `e` with the magnitude in `[2^(e-1), 2^e)`. Zero has no such `e`.
    pub(super) const fn exponent(self) -> i64 {
        self.exponent
    }

    /// The number with the fraction `limbs`, `guard` and possibly more bits
    /// (`sticky`) below them, normalized and cut to `N` limbs.
    const fn normalized(
        limbs: [u64; N],
        guard: u64,
        sticky: bool,
        exponent: i64,
        negative: bool,
    ) -> (Self, bool) {
        let mut top = N;
        while top > 0 && limbs[top - 1] == 0 {
            top -= 1;
        }
        let (skipped, shift) = if top > 0 {
            (N - top, limbs[top - 1].leading_zeros())
        } else if guard != 0 {
            (N, guard.leading_zeros())
        } else {
            return (Self::ZERO, !sticky);
        };
        // Limb `i` of the shifted fraction takes its bits from the limbs
        // `i - skipped` and `i - skipped - 1`; limb -1 is the guard.
        let mut out = [0; N];
        let mut i = N;
        while i > 0 && i + 1 > skipped {
            i -= 1;
            let high = if i >= skipped {
                limbs[i - skipped]
            } else if i + 1 == skipped {
                guard
            } else {
                break;
            };
            let low = if i > skipped {
                limbs[i - skipped - 1]
            } else if i == skipped {
                guard
            } else {
                0
            };
            out[i] = if shift == 0 {
                high
            } else {
                (high << shift) | (low >> (64 - shift))
            };
        }
        let lost = skipped == 0 && (guard << shift) != 0;
        let exponent = exponent - 64 * skipped as i64 - shift as i64;
        if exponent.abs() > Self::EXPONENT_LIMIT {
            return (Self::NAN, false);
        }
        let value = Self {
            limbs: out,
            exponent,
            negative,
            nan: false,
        };
        (value, !(sticky || lost))
    }

    /// A finite double, exactly. Infinity and NaN give NaN.
    pub(crate) const fn from_f64(x: f64) -> Self {
        let bits = x.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i64;
        if biased == 0x7ff {
            return Self::NAN;
        }
        let fraction = bits & ((1 << 52) - 1);
        let (significand, biased) = if biased == 0 {
            (fraction, 1)
        } else {
            (fraction | (1 << 52), biased)
        };
        let mut limbs = [0; N];
        limbs[N - 1] = significand;
        // `significand 2^(biased - 1075)`, read as a fraction of 2^64.
        Self::normalized(limbs, 0, false, biased - 1075 + 64, bits >> 63 != 0).0
    }

    /// An integer, exactly.
    pub(super) const fn from_integer(value: u128) -> Self {
        let mut limbs = [0; N];
        limbs[N - 1] = (value >> 64) as u64;
        limbs[N - 2] = value as u64;
        Self::normalized(limbs, 0, false, 128, false).0
    }

    /// `2^exponent` times the fraction whose limbs are the `count` highest of
    /// `source[..end]`, lowest first.
    pub(super) const fn from_limbs(
        source: &[u64],
        end: usize,
        count: usize,
        exponent: i64,
    ) -> Self {
        let mut limbs = [0; N];
        let mut i = 0;
        while i < count {
            limbs[N - 1 - i] = source[end - 1 - i];
            i += 1;
        }
        Self::normalized(limbs, 0, false, exponent, false).0
    }

    #[cfg(test)]
    pub(super) fn fraction(self) -> [u64; N] {
        self.limbs
    }

    /// A number with fewer limbs, exactly.
    #[cfg(test)]
    pub(super) fn from_limbs_of<const K: usize>(x: Wide<K>) -> Self {
        if x.nan {
            return Self::NAN;
        }
        let magnitude = Self::from_limbs(&x.limbs, K, K, x.exponent);
        if x.negative {
            magnitude.negate()
        } else {
            magnitude
        }
    }

    /// The product with `2^shift`.
    pub(super) const fn scale(self, shift: i64) -> Self {
        if self.nan || self.is_zero() {
            return self;
        }
        let exponent = self.exponent.saturating_add(shift);
        if exponent.abs() > Self::EXPONENT_LIMIT {
            return Self::NAN;
        }
        Self { exponent, ..self }
    }

    /// `2^power`, or the least number of this kind if that is larger.
    pub(super) const fn power_of_two(power: i64) -> Self {
        let least = -Self::EXPONENT_LIMIT;
        Self::from_integer(1).scale(if power < least { least } else { power })
    }

    /// A number that rounds to a double as all numbers close enough above it
    /// do, or below it.
    ///
    /// Doubles and the midpoints between them have a lowest limb of zero. A
    /// number with another one lies between two of them, and will do itself. The
    /// next number of this kind does otherwise: its lowest limb is not zero.
    /// Between zero and the least double all numbers of one sign do the same, and
    /// there may be none next to this one.
    pub(super) fn beside(self, above: bool) -> Self {
        let tiny = !self.is_zero() && self.exponent < -1100;
        if tiny || self.limbs[0] != 0 {
            return self;
        }
        let unit = if self.is_zero() {
            Self::power_of_two(-Self::EXPONENT_LIMIT)
        } else {
            Self::power_of_two(self.exponent - 64 * N as i64)
        };
        self + if above { unit } else { unit.negate() }
    }

    pub(super) const fn negate(self) -> Self {
        if self.is_zero() {
            return self;
        }
        Self {
            negative: !self.negative,
            ..self
        }
    }

    pub(super) const fn magnitude(self) -> Self {
        Self {
            negative: false,
            ..self
        }
    }

    /// Whether the magnitude is below that of `rhs`, both being nonzero.
    const fn smaller_magnitude(self, rhs: Self) -> bool {
        if self.exponent != rhs.exponent {
            return self.exponent < rhs.exponent;
        }
        let mut i = N;
        while i > 0 {
            i -= 1;
            if self.limbs[i] != rhs.limbs[i] {
                return self.limbs[i] < rhs.limbs[i];
            }
        }
        false
    }

    /// `self + rhs`.
    ///
    /// The smaller term is shifted to the place of the larger one with 64 more
    /// bits and a flag for what falls below. Terms of one sign lose less than
    /// one unit by the shift and one bit by the carry. In a difference, the
    /// leading bits cancel by more than one place only where the exponents
    /// differ by at most one; the shift is then exact.
    pub(super) const fn add_exact(self, rhs: Self) -> (Self, bool) {
        if self.nan || rhs.nan {
            return (Self::NAN, false);
        }
        if self.is_zero() {
            return (rhs, true);
        }
        if rhs.is_zero() {
            return (self, true);
        }
        let (a, b) = if self.smaller_magnitude(rhs) {
            (rhs, self)
        } else {
            (self, rhs)
        };
        let distance = (a.exponent - b.exponent) as u64;
        if distance > 64 * N as u64 + 1 {
            return (a, false);
        }
        let (skipped, shift) = ((distance / 64) as usize, (distance % 64) as u32);
        // Limb `i` of the shifted term, limb -1 being the guard.
        let mut shifted = [0; N];
        let mut guard = 0;
        let mut sticky = false;
        let mut i = 0;
        while i < N {
            let (stay, fall) = if shift == 0 {
                (b.limbs[i], 0)
            } else {
                (b.limbs[i] >> shift, b.limbs[i] << (64 - shift))
            };
            // `stay` goes to limb i - skipped, `fall` to the one below.
            if i >= skipped {
                shifted[i - skipped] |= stay;
            } else if i + 1 == skipped {
                guard |= stay;
            } else if stay != 0 {
                sticky = true;
            }
            if i > skipped {
                shifted[i - skipped - 1] |= fall;
            } else if i == skipped {
                guard |= fall;
            } else if fall != 0 {
                sticky = true;
            }
            i += 1;
        }
        let mut limbs = [0; N];
        if a.negative == b.negative {
            let mut carry = false;
            let mut i = 0;
            while i < N {
                let (sum, c1) = a.limbs[i].overflowing_add(shifted[i]);
                let (sum, c2) = sum.overflowing_add(carry as u64);
                limbs[i] = sum;
                carry = c1 | c2;
                i += 1;
            }
            let mut exact = guard == 0 && !sticky;
            let mut exponent = a.exponent;
            if carry {
                exact &= limbs[0] & 1 == 0;
                let mut i = 0;
                while i < N {
                    let above = if i + 1 < N { limbs[i + 1] } else { 1 };
                    limbs[i] = (limbs[i] >> 1) | (above << 63);
                    i += 1;
                }
                exponent += 1;
                if exponent > Self::EXPONENT_LIMIT {
                    return (Self::NAN, false);
                }
            }
            let value = Self {
                limbs,
                exponent,
                ..a
            };
            return (value, exact);
        }
        // What falls below the guard is taken as one unit of it.
        let below = guard != 0 || sticky;
        let guard = 0u64.wrapping_sub(guard).wrapping_sub(sticky as u64);
        let mut borrow = below;
        let mut i = 0;
        while i < N {
            let (rest, b1) = a.limbs[i].overflowing_sub(shifted[i]);
            let (rest, b2) = rest.overflowing_sub(borrow as u64);
            limbs[i] = rest;
            borrow = b1 | b2;
            i += 1;
        }
        Self::normalized(limbs, guard, sticky, a.exponent, a.negative)
    }

    /// `self * rhs`, from all partial products.
    pub(super) const fn mul_exact(self, rhs: Self) -> (Self, bool) {
        if self.nan || rhs.nan {
            return (Self::NAN, false);
        }
        if self.is_zero() || rhs.is_zero() {
            return (Self::ZERO, true);
        }
        let mut low = [0u64; N];
        let mut high = [0u64; N];
        let mut i = 0;
        while i < N {
            let a = self.limbs[i] as u128;
            let mut carry = 0u64;
            if a != 0 {
                let mut j = 0;
                while j < N {
                    let k = i + j;
                    let held = if k < N { low[k] } else { high[k - N] };
                    let sum = a * rhs.limbs[j] as u128 + held as u128 + carry as u128;
                    if k < N {
                        low[k] = sum as u64;
                    } else {
                        high[k - N] = sum as u64;
                    }
                    carry = (sum >> 64) as u64;
                    j += 1;
                }
            }
            high[i] = carry;
            i += 1;
        }
        let mut sticky = false;
        let mut i = 0;
        while i + 1 < N {
            sticky |= low[i] != 0;
            i += 1;
        }
        Self::normalized(
            high,
            low[N - 1],
            sticky,
            self.exponent + rhs.exponent,
            self.negative != rhs.negative,
        )
    }

    /// `self * factor`.
    pub(super) const fn mul_small(self, factor: u64) -> (Self, bool) {
        if self.nan || self.is_zero() || factor == 0 {
            return (if self.nan { self } else { Self::ZERO }, true);
        }
        let mut limbs = [0; N];
        let mut carry = 0u64;
        let mut i = 0;
        while i < N {
            let product = self.limbs[i] as u128 * factor as u128 + carry as u128;
            limbs[i] = product as u64;
            carry = (product >> 64) as u64;
            i += 1;
        }
        // One limb up: the carry becomes the top limb.
        let guard = limbs[0];
        let mut i = 0;
        while i + 1 < N {
            limbs[i] = limbs[i + 1];
            i += 1;
        }
        limbs[N - 1] = carry;
        Self::normalized(limbs, guard, false, self.exponent + 64, self.negative)
    }

    /// `self / divisor`.
    pub(super) const fn div_small(self, divisor: u64) -> (Self, bool) {
        if self.nan || divisor == 0 {
            return (Self::NAN, false);
        }
        if self.is_zero() {
            return (self, true);
        }
        let mut limbs = [0; N];
        let mut rest = 0u64;
        let mut i = N;
        while i > 0 {
            i -= 1;
            let part = ((rest as u128) << 64) | self.limbs[i] as u128;
            limbs[i] = (part / divisor as u128) as u64;
            rest = (part % divisor as u128) as u64;
        }
        let part = (rest as u128) << 64;
        let guard = (part / divisor as u128) as u64;
        let sticky = !part.is_multiple_of(divisor as u128);
        Self::normalized(limbs, guard, sticky, self.exponent, self.negative)
    }

    /// `self / rhs` by long division with 64-bit digits (Knuth, "The Art of
    /// Computer Programming", volume 2, algorithm D).
    pub(super) fn div_exact(self, rhs: Self) -> (Self, bool) {
        if self.nan || rhs.nan || rhs.is_zero() {
            return (Self::NAN, false);
        }
        if self.is_zero() {
            return (Self::ZERO, true);
        }
        let divisor = &rhs.limbs;
        let mut rest = self.limbs;
        let mut exponent = self.exponent - rhs.exponent;
        let mut following = 0;
        // Keep the remainder below the divisor, so that every digit fits.
        if (0..N)
            .rev()
            .find(|&i| rest[i] != divisor[i])
            .is_none_or(|i| rest[i] > divisor[i])
        {
            following = rest[0] << 63;
            for i in 0..N {
                let above = if i + 1 < N { rest[i + 1] } else { 0 };
                rest[i] = (rest[i] >> 1) | (above << 63);
            }
            exponent += 1;
        }
        let (d1, d0) = (divisor[N - 1], divisor[N - 2]);
        let mut limbs = [0; N];
        for digit in limbs.iter_mut().rev() {
            // rest * 2^64 + following, divided by the divisor.
            let (r2, r1, r0) = (rest[N - 1], rest[N - 2], rest[N - 3]);
            let top = (u128::from(r2) << 64) | u128::from(r1);
            let (mut q, mut r) = if r2 >= d1 {
                (u64::MAX, top - u128::from(u64::MAX) * u128::from(d1))
            } else {
                ((top / u128::from(d1)) as u64, top % u128::from(d1))
            };
            while r >> 64 == 0 && u128::from(q) * u128::from(d0) > (r << 64 | u128::from(r0)) {
                q -= 1;
                r += u128::from(d1);
            }
            let mut carry = 0u64;
            let mut borrow = false;
            let mut below = following;
            for i in 0..N {
                let product = u128::from(q) * u128::from(divisor[i]) + u128::from(carry);
                carry = (product >> 64) as u64;
                let (part, b1) = below.overflowing_sub(product as u64);
                let (part, b2) = part.overflowing_sub(u64::from(borrow));
                borrow = b1 | b2;
                below = rest[i];
                rest[i] = part;
            }
            let (part, b1) = below.overflowing_sub(carry);
            let (_, b2) = part.overflowing_sub(u64::from(borrow));
            if b1 | b2 {
                // The digit was one too large.
                q -= 1;
                let mut carry = false;
                for i in 0..N {
                    let (sum, c1) = rest[i].overflowing_add(divisor[i]);
                    let (sum, c2) = sum.overflowing_add(u64::from(carry));
                    rest[i] = sum;
                    carry = c1 | c2;
                }
            }
            *digit = q;
            following = 0;
        }
        let sticky = rest.iter().any(|&limb| limb != 0);
        Self::normalized(limbs, 0, sticky, exponent, self.negative != rhs.negative)
    }

    /// The square root by Heron's iteration, which doubles the correct bits
    /// from the 52 of the first value. The last step has an error of one unit
    /// from the quotient, one from the sum and less than one from the
    /// iteration.
    ///
    /// The root of a number of `64 N` bits is either irrational or has at most
    /// `32 N` bits. The result, rounded to `64 N - 16` bits, is therefore the
    /// exact root if and only if its square is the argument.
    pub(super) fn sqrt_exact(self) -> (Self, bool) {
        if self.nan || self.negative {
            return (Self::NAN, false);
        }
        if self.is_zero() {
            return (self, true);
        }
        let half = self.exponent.div_euclid(2);
        let part = self.scale(-2 * half);
        let mut root = Self::from_f64(part.nearest_f64().sqrt());
        let mut bits = 50;
        while bits < 64 * N {
            root = (root + part / root).scale(-1);
            bits = 2 * bits - 2;
        }
        let mut unit = Self::from_integer(1);
        unit.exponent = root.exponent - 64 * N as i64 + 16;
        let mut short = root + unit;
        short.limbs[0] &= !0xffff;
        let (square, exact) = short.mul_exact(short);
        if exact && square.order(part) == Some(Ordering::Equal) {
            return (short.scale(half), true);
        }
        (root.scale(half), false)
    }

    /// The order of the values; none for NaN.
    pub(super) const fn order(self, rhs: Self) -> Option<Ordering> {
        if self.nan || rhs.nan {
            return None;
        }
        let (a, b) = (self.sign(), rhs.sign());
        if a != b {
            return Some(if a < b {
                Ordering::Less
            } else {
                Ordering::Greater
            });
        }
        if a == 0 {
            return Some(Ordering::Equal);
        }
        let (smaller, larger) = (self.smaller_magnitude(rhs), rhs.smaller_magnitude(self));
        Some(if !smaller && !larger {
            Ordering::Equal
        } else if smaller == (a > 0) {
            Ordering::Less
        } else {
            Ordering::Greater
        })
    }

    /// -1, 0 or 1.
    const fn sign(self) -> i32 {
        if self.is_zero() {
            0
        } else if self.negative {
            -1
        } else {
            1
        }
    }

    /// The nearest integer, for magnitudes below `2^62`.
    pub(super) const fn nearest_i64(self) -> i64 {
        if self.is_zero() || self.exponent < 0 {
            return 0;
        }
        let top = self.limbs[N - 1];
        let integer = if self.exponent == 0 {
            0
        } else {
            (top >> (64 - self.exponent)) as i64
        };
        let magnitude = integer + ((top >> (63 - self.exponent)) & 1) as i64;
        if self.negative {
            -magnitude
        } else {
            magnitude
        }
    }

    /// The nearest double, ties to even. Beyond the doubles it is infinite.
    pub(crate) const fn nearest_f64(self) -> f64 {
        self.to_f64(false)
    }

    /// The smallest double that is not below the value.
    pub(crate) const fn upper_f64(self) -> f64 {
        self.to_f64(true)
    }

    const fn to_f64(self, upward: bool) -> f64 {
        if self.nan {
            return f64::NAN;
        }
        if self.is_zero() {
            return 0.0;
        }
        let sign = (self.negative as u64) << 63;
        if self.exponent > 1024 {
            let magnitude = if upward && self.negative {
                f64::MAX
            } else {
                f64::INFINITY
            };
            return f64::from_bits(magnitude.to_bits() | sign);
        }
        // The bits that a double keeps: 53, or fewer below 2^-1022.
        let kept_bits = if self.exponent > -1022 {
            53
        } else {
            self.exponent + 1074
        };
        let (kept, half, rest) = if kept_bits < 0 {
            (0, false, true)
        } else {
            let top = self.limbs[N - 1];
            let kept = if kept_bits == 0 {
                0
            } else {
                top >> (64 - kept_bits)
            };
            let mut rest = top << kept_bits << 1 != 0;
            let mut i = 0;
            while i + 1 < N {
                rest |= self.limbs[i] != 0;
                i += 1;
            }
            (kept, (top >> (63 - kept_bits)) & 1 != 0, rest)
        };
        let up = if upward {
            !self.negative && (half || rest)
        } else {
            half && (rest || kept & 1 != 0)
        };
        // A carry out of the significand moves into the exponent field.
        let field = if kept_bits == 53 {
            ((self.exponent + 1021) as u64) << 52
        } else {
            0
        };
        f64::from_bits((field + kept + up as u64) | sign)
    }

    /// The nearest double-double, within the range of the doubles.
    pub(crate) const fn to_dd(self) -> Dd {
        let hi = self.nearest_f64();
        let rest = self.add_exact(Self::from_f64(hi).negate()).0;
        Dd::new(hi, rest.nearest_f64())
    }
}

impl<const N: usize> From<f64> for Wide<N> {
    fn from(x: f64) -> Self {
        Self::from_f64(x)
    }
}

/// Exact where the two parts are less than `64 N - 53` bits apart.
impl<const N: usize> From<Dd> for Wide<N> {
    fn from(x: Dd) -> Self {
        Self::from_f64(x.hi) + Self::from_f64(x.lo)
    }
}

impl<const N: usize> Neg for Wide<N> {
    type Output = Self;

    fn neg(self) -> Self {
        self.negate()
    }
}

macro_rules! operator {
    ($trait:ident, $method:ident, $x:ident, $y:ident, $result:expr) => {
        impl<const N: usize> $trait for Wide<N> {
            type Output = Self;

            fn $method(self, rhs: Self) -> Self {
                let ($x, $y) = (self, rhs);
                $result.0
            }
        }

        impl<const N: usize> $trait<f64> for Wide<N> {
            type Output = Self;

            fn $method(self, rhs: f64) -> Self {
                let ($x, $y) = (self, Self::from_f64(rhs));
                $result.0
            }
        }
    };
}

operator!(Add, add, x, y, x.add_exact(y));
operator!(Sub, sub, x, y, x.add_exact(y.negate()));
operator!(Mul, mul, x, y, x.mul_exact(y));
operator!(Div, div, x, y, x.div_exact(y));
