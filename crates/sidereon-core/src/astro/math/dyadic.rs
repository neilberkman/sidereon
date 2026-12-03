use num_bigint::{BigInt, BigUint, Sign};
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

pub(crate) fn dot(a: &[f64], b: &[f64]) -> Option<f64> {
    let mut sum = BigInt::ZERO;
    for (&a, &b) in a.iter().zip(b) {
        let (a, a_shift) = binary64_integer(a)?;
        let (b, b_shift) = binary64_integer(b)?;
        sum += BigInt::from(i128::from(a) * i128::from(b)) << (a_shift + b_shift);
    }
    Some(round_binary64(&sum, 2 * BINARY64_SHIFT))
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

// The sum has units of 2^-2148. Compare the exact mean square with
// the squared midpoint between successive binary64 square roots.
pub(crate) fn root_mean_square(sum: &BigUint, count: usize) -> f64 {
    let root_floor = (sum / count).sqrt();
    let discarded = (root_floor.bits() as usize).saturating_sub(53);
    let mut significand = (&root_floor >> discarded).to_u64().unwrap();
    let midpoint = 2 * u128::from(significand) + 1;
    let midpoint_sq = (BigUint::from(midpoint.pow(2)) * count) << (2 * discarded);
    let mean_sq = sum << 2_usize;
    if mean_sq > midpoint_sq || (mean_sq == midpoint_sq && significand & 1 != 0) {
        significand += 1;
    }
    libm::ldexp(significand as f64, discarded as i32 - BINARY64_SHIFT as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_rounds_subnormal_midpoints_to_even() {
        for (value, expected) in [(1, 0), (3, 2), (5, 2)] {
            let square = squared_norm(&[f64::from_bits(value)]).unwrap();
            assert_eq!(root_mean_square(&square, 4).to_bits(), expected);
        }
    }
}
