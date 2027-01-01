//! Fixed-point sine and cosine with an error bound.
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

/// Sine and cosine of `phase` with a common absolute error bound.
pub(crate) fn phase_sin_cos(
    phase: &BigRational,
    precision: usize,
) -> (BigRational, BigRational, BigRational) {
    let (sin, cos, error, bits) = fixed_sin_cos(phase, precision, 0);
    let rational = |v| BigRational::new(v, BigInt::from(1) << bits);
    (rational(sin), rational(cos), rational(error))
}

// Approximate exp(i*phase) in fixed point, returning sine, cosine, a common
// absolute error bound, and the number of fraction bits. Halve the angle until
// |x| <= 1 and `more` times, keeping one extra fraction bit per subsequent
// squaring.
pub(crate) fn fixed_sin_cos(
    phase: &BigRational,
    precision: usize,
    more: usize,
) -> (BigInt, BigInt, BigInt, usize) {
    let halvings = (phase.numer().bits() + 1).saturating_sub(phase.denom().bits()) as usize + more;
    let bits = precision + halvings;
    let unit = BigInt::from(1) << bits;
    let x = (phase.numer().abs() << precision) / phase.denom();
    let mut sin = BigInt::ZERO;
    let mut cos = unit.clone();
    let mut term = unit.clone();
    let mut k = 1_u64;
    loop {
        term = ((term * &x) >> bits) / k;
        if term.is_zero() {
            break;
        }
        match k % 4 {
            0 => cos += &term,
            1 => sin += &term,
            2 => cos -= &term,
            _ => sin -= &term,
        }
        k += 1;
    }

    // In units of 2^-bits, truncating x costs < 1 in exp(i*x).
    // For that x the error of term k is at most 1 + error(k-1)/k,
    // hence at most 2. The tail from the first zero term has norm at
    // most 2 by the integral Taylor remainder. Zero phase is exact.
    let mut error = if phase.is_zero() {
        BigInt::ZERO
    } else {
        BigInt::from(2 * k + 1)
    };
    for _ in 0..halvings {
        // Squaring a unit complex number with error e adds at most
        // 2e + e² in absolute error, plus < 2 units for both shifts.
        (sin, cos) = (
            (&sin * &cos) >> (bits - 1),
            ((&cos - &sin) * (&cos + &sin)) >> bits,
        );
        error = 2 * &error + ((&error * &error) >> bits) + 3;
    }
    if phase.is_negative() {
        sin = -sin;
    }
    (sin, cos, error, bits)
}
