//! Hipparchus formulas written once for binary64 and for [`Wide`]: binary64
//! significands with an unbounded binary exponent.
//!
//! Every [`Wide`] operation rounds to 53 bits as binary64 does, but never
//! overflows or underflows. Where every binary64 intermediate of a formula is
//! zero or normal, each operation therefore has the same rounding in both, and
//! the two evaluations agree bit for bit. Scaling the inputs by powers of two
//! scales every [`Wide`] intermediate by powers of two exactly.

use std::cmp::Ordering;
use std::ops::{Add, Div, Mul, Neg, Sub};

use super::ad::ScaledF64;
use super::fast_math::{linear_combination_2, linear_combination_3, sqrt};

/// The arithmetic a formula is written in: binary64, or [`Wide`].
pub(crate) trait Real:
    Copy
    + From<f64>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Hipparchus `MathArrays.linearCombination(a1, b1, a2, b2)`.
    fn linear_combination(a1: Self, b1: Self, a2: Self, b2: Self) -> Self;

    /// Hipparchus `MathArrays.linearCombination(a1, b1, a2, b2, a3, b3)`.
    fn linear_combination_3(a1: Self, b1: Self, a2: Self, b2: Self, a3: Self, b3: Self) -> Self;

    /// `FastMath.sqrt`, correctly rounded.
    fn sqrt(self) -> Self;

    /// The binary64 rounding of the value.
    fn to_f64(self) -> f64;
}

impl Real for f64 {
    fn linear_combination(a1: Self, b1: Self, a2: Self, b2: Self) -> Self {
        linear_combination_2(a1, b1, a2, b2)
    }

    fn linear_combination_3(a1: Self, b1: Self, a2: Self, b2: Self, a3: Self, b3: Self) -> Self {
        linear_combination_3(a1, b1, a2, b2, a3, b3)
    }

    fn sqrt(self) -> Self {
        sqrt(self)
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// A binary64 significand with an unbounded binary exponent. Addition,
/// subtraction, multiplication, division and square root have binary64's
/// 53-bit rounding, with no overflow and no underflow, and zeros carry the
/// signs IEEE 754 gives them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wide(ScaledF64);

impl Wide {
    /// Products whose exponents differ by more than this are not aligned.
    /// Two products that far apart combine as the rounding of the larger
    /// product alone. That is Hipparchus' result wherever they differ by more
    /// than 110: with `2^e` the larger product's exponent, it is a multiple of
    /// `2^(e - 104)`, so it lies on a rounding tie or at least that far from
    /// one, and the smaller product, below `2^(e - 108)`, changes neither its
    /// rounding nor the resolution of a tie. Up to the gap, every intermediate
    /// of the binary64 algorithm on the aligned significands is a multiple of
    /// at least `2^-304` and exact, so the algorithm gives the same result as
    /// on the unscaled operands.
    pub(crate) const PRODUCT_EXPONENT_GAP: i32 = 200;

    pub(crate) fn is_zero(self) -> bool {
        self.0.is_zero()
    }

    pub(crate) fn abs(self) -> Self {
        if self.0.m.is_sign_negative() {
            -self
        } else {
            self
        }
    }

    /// The order of `f64::total_cmp`.
    pub(crate) fn total_cmp(&self, other: &Self) -> Ordering {
        let (a, b) = (self.0, other.0);
        let same_sign = a.m.is_sign_negative() == b.m.is_sign_negative();
        if !same_sign || [a, b].iter().any(|x| x.is_zero() || !x.is_finite()) {
            // The significand alone tells zeros, signs and infinities apart.
            a.m.total_cmp(&b.m)
        } else if a.m.is_sign_negative() {
            b.e.cmp(&a.e).then(a.m.total_cmp(&b.m))
        } else {
            a.e.cmp(&b.e).then(a.m.total_cmp(&b.m))
        }
    }

    /// The signed zero or non-finite value `m`.
    fn special(m: f64) -> Self {
        Self(ScaledF64 { m, e: 0 })
    }

    /// Whether the product `a * b` is a signed zero.
    fn zero_product(a: Self, b: Self) -> bool {
        a.is_zero() || b.is_zero()
    }
}

impl From<f64> for Wide {
    fn from(x: f64) -> Self {
        Self(ScaledF64::from_f64(x))
    }
}

impl Add for Wide {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        if self.is_zero() && rhs.is_zero() {
            Self::special(self.0.m + rhs.0.m)
        } else {
            Self(self.0.add(rhs.0))
        }
    }
}

impl Sub for Wide {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl Mul for Wide {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            Self::special(self.0.m * rhs.0.m)
        } else {
            Self(self.0.mul(rhs.0))
        }
    }
}

impl Div for Wide {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            Self::special(self.0.m / rhs.0.m)
        } else {
            Self(self.0.div(rhs.0))
        }
    }
}

impl Neg for Wide {
    type Output = Self;

    fn neg(self) -> Self {
        Self(self.0.negate())
    }
}

impl Real for Wide {
    fn linear_combination(a1: Self, b1: Self, a2: Self, b2: Self) -> Self {
        match (Self::zero_product(a1, b1), Self::zero_product(a2, b2)) {
            // Both products are signed zeros. So is Hipparchus' compensated
            // sum, and it returns `a1 * b1 + a2 * b2`, whose sign depends only
            // on the signs of the factors.
            (true, true) => Self::special(linear_combination_2(a1.0.m, b1.0.m, a2.0.m, b2.0.m)),
            // One product is a signed zero: Hipparchus returns the rounding of
            // the other one.
            (true, false) => a2 * b2,
            (false, true) => a1 * b1,
            (false, false) => {
                let e1 = a1.0.e + b1.0.e;
                let e2 = a2.0.e + b2.0.e;
                if e1 - e2 > Self::PRODUCT_EXPONENT_GAP {
                    return a1 * b1;
                }
                if e2 - e1 > Self::PRODUCT_EXPONENT_GAP {
                    return a2 * b2;
                }
                let e = e1.max(e2);
                let m = linear_combination_2(
                    a1.0.m,
                    libm::scalbn(b1.0.m, e1 - e),
                    a2.0.m,
                    libm::scalbn(b2.0.m, e2 - e),
                );
                Self(ScaledF64::from_scaled(m, e))
            }
        }
    }

    /// As for two products: with every product a signed zero, Hipparchus'
    /// fallback sum of the products; with one nonzero product, its rounding;
    /// otherwise the binary64 algorithm on significands aligned to the largest
    /// product, where every nonzero product lies within
    /// [`Wide::PRODUCT_EXPONENT_GAP`] of it. Beyond that gap a dropped product
    /// could still decide the result after the others cancel, so the result
    /// is NaN there and a finiteness check on the caller's output fails.
    fn linear_combination_3(a1: Self, b1: Self, a2: Self, b2: Self, a3: Self, b3: Self) -> Self {
        let terms = [(a1, b1), (a2, b2), (a3, b3)];
        let exponents = terms.map(|(a, b)| (!Self::zero_product(a, b)).then_some(a.0.e + b.0.e));
        let mut nonzero = exponents.iter().flatten().copied();
        let Some(first) = nonzero.next() else {
            return Self::special(linear_combination_3(
                a1.0.m, b1.0.m, a2.0.m, b2.0.m, a3.0.m, b3.0.m,
            ));
        };
        let (low, high) = nonzero.fold((first, first), |(low, high), e| (low.min(e), high.max(e)));
        if exponents.iter().flatten().count() == 1 {
            let (a, b) = terms
                .into_iter()
                .find(|&(a, b)| !Self::zero_product(a, b))
                .unwrap_or((a1, b1));
            return a * b;
        }
        if high - low > Self::PRODUCT_EXPONENT_GAP {
            return Self::special(f64::NAN);
        }
        // A zero product keeps its unscaled factors: its signed zeros, and the
        // split of its nonzero factor, are those of the unscaled operands.
        let [(x1, y1), (x2, y2), (x3, y3)] = std::array::from_fn(|k| {
            let (a, b) = terms[k];
            match exponents[k] {
                Some(e) => (a.0.m, libm::scalbn(b.0.m, e - high)),
                None => (a.0.m, b.0.m),
            }
        });
        Self(ScaledF64::from_scaled(
            linear_combination_3(x1, y1, x2, y2, x3, y3),
            high,
        ))
    }

    fn sqrt(self) -> Self {
        if self.is_zero() {
            Self::special(self.0.m.sqrt())
        } else {
            Self(self.0.sqrt())
        }
    }

    fn to_f64(self) -> f64 {
        self.0.to_f64()
    }
}

/// Hipparchus `Vector3D.crossProduct`.
///
/// Kept apart from `vec3::cross3`: each component is Hipparchus's compensated
/// `linearCombination`, where `vec3::cross3` rounds each product.
pub(crate) fn cross<T: Real>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        T::linear_combination(a[1], b[2], -a[2], b[1]),
        T::linear_combination(a[2], b[0], -a[0], b[2]),
        T::linear_combination(a[0], b[1], -a[1], b[0]),
    ]
}

/// Hipparchus `Vector3D.getNormSq`.
pub(crate) fn norm_sq<T: Real>([x, y, z]: [T; 3]) -> T {
    x * x + y * y + z * z
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SplitMix64.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A signed zero, a small integer, or a random significand times `2^k`
    /// with `|k| <= 100`.
    fn component(state: &mut u64) -> f64 {
        let draw = next(state);
        let sign = if draw & 1 == 0 { 1.0 } else { -1.0 };
        match (draw >> 1) % 6 {
            0 => sign * 0.0,
            1 => sign * ((draw >> 8) % 8) as f64,
            _ => {
                let significand = 1.0 + (next(state) >> 12) as f64 * f64::EPSILON;
                let k = (next(state) % 201) as i32 - 100;
                sign * libm::scalbn(significand, k)
            }
        }
    }

    #[test]
    fn order_is_that_of_binary64() {
        let mut state = 0x5157_0004;
        for _ in 0..20_000 {
            let (a, b) = (component(&mut state), component(&mut state));
            for (a, b) in [(a, b), (a, a), (a, -a), (a, 2.0 * a)] {
                assert_eq!(
                    Wide::from(a).total_cmp(&Wide::from(b)),
                    a.total_cmp(&b),
                    "{a:e} {b:e}"
                );
                assert_eq!(Wide::from(a).abs().to_f64().to_bits(), a.abs().to_bits());
            }
        }
    }

    /// Factors between `2^-100` and `2^101` in magnitude keep every binary64
    /// intermediate of the three-term combination, products and their split
    /// parts included, far from overflow and from the subnormal range, so the
    /// unbounded evaluation gives the same bits, signed zeros included.
    /// Scaling every product by `2^700`, past the binary64 range, scales the
    /// unbounded result exactly. Products up to `2^402` apart exceed
    /// [`Wide::PRODUCT_EXPONENT_GAP`], where the result is NaN.
    #[test]
    fn three_term_combination_matches_binary64_bits() {
        let mut state = 0x5157_0003;
        let (mut compared, mut beyond_gap) = (0, 0);
        for _ in 0..20_000 {
            let f: [f64; 6] = std::array::from_fn(|_| component(&mut state));
            let want = linear_combination_3(f[0], f[1], f[2], f[3], f[4], f[5]);
            let combine =
                |w: [Wide; 6]| Wide::linear_combination_3(w[0], w[1], w[2], w[3], w[4], w[5]);
            let got = combine(f.map(Wide::from));
            let exponents: Vec<i32> = (0..3)
                .filter(|&k| f[2 * k] != 0.0 && f[2 * k + 1] != 0.0)
                .map(|k| libm::ilogb(f[2 * k]) + libm::ilogb(f[2 * k + 1]))
                .collect();
            let (low, high) = (exponents.iter().min(), exponents.iter().max());
            if let (Some(low), Some(high)) = (low, high) {
                if high - low > Wide::PRODUCT_EXPONENT_GAP {
                    assert!(got.to_f64().is_nan(), "{f:?}");
                    beyond_gap += 1;
                    continue;
                }
            }
            assert_eq!(got.to_f64().to_bits(), want.to_bits(), "{f:?}");
            let shift = [350, 350, 700, 0, 0, 700];
            let scaled = combine(std::array::from_fn(|k| {
                Wide::from(libm::scalbn(f[k], shift[k]))
            }));
            let expected = ScaledF64::from_f64(want);
            let expected_exponent = expected.e + if want == 0.0 { 0 } else { 700 };
            assert_eq!(
                (scaled.0.m.to_bits(), scaled.0.e),
                (expected.m.to_bits(), expected_exponent),
                "{f:?}"
            );
            compared += 1;
        }
        assert!(
            compared > 15_000 && beyond_gap > 100,
            "{compared}, {beyond_gap}"
        );
    }
}
