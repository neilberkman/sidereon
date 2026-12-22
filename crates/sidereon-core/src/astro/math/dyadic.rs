use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::ToPrimitive;

// Every finite binary64 value is an integer multiple of 2^-1074.
pub(crate) const BINARY64_SHIFT: usize = 1074;

pub(crate) fn binary64_integer(value: f64) -> Option<(i64, usize)> {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    if exponent == 0x7ff {
        return None;
    }
    let fraction = (bits & ((1 << 52) - 1)) as i64;
    let significand = fraction | (i64::from(exponent != 0) << 52);
    let signed = if bits >> 63 == 0 {
        significand
    } else {
        -significand
    };
    Some((signed, exponent.saturating_sub(1)))
}

pub(crate) fn scale_exact(value: BigInt, factor: f64) -> Option<BigInt> {
    let (significand, shift) = binary64_integer(factor)?;
    Some((value * significand) << shift)
}

// Evaluate ((x1 - x) y0 + (x - x0) y1) / (x1 - x0) exactly before
// conversion. Both sums use the same 2^-2148 unit, including the span.
pub(crate) fn interpolate_exact(x0: f64, x1: f64, x: f64, y0: f64, y1: f64) -> Option<f64> {
    let numerator = sum_products([x1, -x, x, -x0], [y0, y0, y1, y1])?;
    let span = sum_products([x1, -x0], [1.0; 2])?;
    if span <= BigInt::ZERO {
        return None;
    }
    BigRational::new_raw(numerator, span).to_f64()
}

// Products of binary64 factors have units of 2^-2148.
pub(crate) fn sum_products<const N: usize>(left: [f64; N], right: [f64; N]) -> Option<BigInt> {
    left.into_iter()
        .zip(right)
        .try_fold(BigInt::ZERO, |sum, (a, b)| {
            let (a, a_shift) = binary64_integer(a)?;
            let (b, b_shift) = binary64_integer(b)?;
            Some(sum + (BigInt::from(i128::from(a) * i128::from(b)) << (a_shift + b_shift)))
        })
}

// Exact binary64 rounding of `base + (end - start) * sum_i(left[i] * right[i])`.
pub(crate) fn add_span_sum_products<const N: usize>(
    base: f64,
    start: f64,
    end: f64,
    left: [f64; N],
    right: [f64; N],
) -> Option<f64> {
    let rate = sum_products(left, right)?;
    let (start_m, start_s) = binary64_integer(start)?;
    let (end_m, end_s) = binary64_integer(end)?;
    let (base_m, base_s) = binary64_integer(base)?;
    let span = (BigInt::from(end_m) << end_s) - (BigInt::from(start_m) << start_s);
    let total = (BigInt::from(base_m) << (base_s + 2 * BINARY64_SHIFT)) + rate * span;
    Some(round_binary64(&total, 3 * BINARY64_SHIFT))
}

/// The binary64 value of `constant + linear·x + quadratic·x²`, with one final rounding.
pub(crate) fn evaluate_quadratic(
    x: f64,
    constant: f64,
    linear: f64,
    quadratic: f64,
) -> Option<f64> {
    // Horner's rule on integer multiples of 2^-1074, 2^-2148 and 2^-3222.
    let scaled = |value: f64, shift: usize| {
        binary64_integer(value)
            .map(|(significand, exponent)| BigInt::from(significand) << (exponent + shift))
    };
    let inner = scale_exact(scaled(quadratic, 0)?, x)? + scaled(linear, BINARY64_SHIFT)?;
    let sum = scale_exact(inner, x)? + scaled(constant, 2 * BINARY64_SHIFT)?;
    Some(round_binary64(&sum, 3 * BINARY64_SHIFT))
}

pub(crate) fn round_binary64(value: &BigInt, shift: usize) -> f64 {
    let magnitude = value.magnitude();
    let discarded = (magnitude.bits() as usize)
        .saturating_sub(53)
        .max(shift.saturating_sub(BINARY64_SHIFT));
    let mut significand = (magnitude >> discarded).to_u64().unwrap();
    if let Some(halfway_bit) = discarded.checked_sub(1).map(|bit| bit as u64) {
        if magnitude.bit(halfway_bit)
            && (significand & 1 != 0
                || magnitude
                    .trailing_zeros()
                    .is_some_and(|zeros| zeros < halfway_bit))
        {
            significand += 1;
        }
    }
    let rounded = libm::ldexp(significand as f64, discarded as i32 - shift as i32);
    if value.sign() == Sign::Minus {
        -rounded
    } else {
        rounded
    }
}

/// The exact mean of `values` with one final rounding. `None` without values or
/// where one is not finite.
pub(crate) fn mean(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    // Bits below the quotient's unit of 2^-1074. The sum is an integer, so a
    // nonzero quotient by a count below 2^64 has more than 64 bits.
    const GUARD_BITS: usize = 128;
    let mut sum = BigInt::ZERO;
    let mut count = 0_u64;
    for value in values {
        let (significand, shift) = binary64_integer(value)?;
        sum += BigInt::from(significand) << shift;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    let scaled = sum.magnitude() << GUARD_BITS;
    let mut quotient = &scaled / count;
    if &quotient * count != scaled {
        // A remainder decides only a tie.
        quotient.set_bit(0, true);
    }
    let quotient = BigInt::from_biguint(sum.sign(), quotient);
    Some(round_binary64(&quotient, BINARY64_SHIFT + GUARD_BITS))
}

pub(crate) fn squared_norm(values: &[f64]) -> Option<BigUint> {
    let mut sum = BigUint::ZERO;
    for &value in values {
        let (significand, shift) = binary64_integer(value)?;
        let square = u128::from(significand.unsigned_abs()).pow(2);
        sum += BigUint::from(square) << (2 * shift);
    }
    Some(sum)
}

pub(crate) fn root_mean_square(sum: &BigUint, count: usize) -> f64 {
    sqrt_ratio(sum, &BigUint::from(count))
}

// The ratio has units of 2^-2148. Compare it with the squared midpoint
// between successive binary64 square roots by cross multiplication.
pub(crate) fn sqrt_ratio(numerator: &BigUint, denominator: &BigUint) -> f64 {
    let root_floor = (numerator / denominator).sqrt();
    let discarded = (root_floor.bits() as usize).saturating_sub(53);
    let mut significand = (&root_floor >> discarded).to_u64().unwrap();
    let midpoint = 2 * u128::from(significand) + 1;
    let midpoint_sq = (BigUint::from(midpoint.pow(2)) * denominator) << (2 * discarded);
    let scaled = numerator << 2_usize;
    if scaled > midpoint_sq || (scaled == midpoint_sq && significand & 1 != 0) {
        significand += 1;
    }
    libm::ldexp(significand as f64, discarded as i32 - BINARY64_SHIFT as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_is_rounded_once() {
        let max = f64::MAX;
        assert_eq!(mean([max; 3]), Some(max));
        assert_eq!(mean([max, max, -max, -max, 1.0]), Some(0.2));
        assert_eq!(mean([-max, -max, 0.0]), Some(-max / 1.5));
        // Three quarters of the least subnormal, half of it, and one and a
        // half: to nearest, ties to even.
        let least = f64::from_bits(1);
        assert_eq!(mean([least, least, least, 0.0]), Some(least));
        assert_eq!(mean([least, 0.0]), Some(0.0));
        assert_eq!(mean([least, 2.0 * least]), Some(2.0 * least));
        assert_eq!(mean([]), None);
        assert_eq!(mean([1.0, f64::INFINITY]), None);
    }

    #[test]
    fn rms_rounds_subnormal_midpoints_to_even() {
        for (value, expected) in [(1, 0), (3, 2), (5, 2)] {
            let square = squared_norm(&[f64::from_bits(value)]).unwrap();
            assert_eq!(root_mean_square(&square, 4).to_bits(), expected);
        }
    }
}
