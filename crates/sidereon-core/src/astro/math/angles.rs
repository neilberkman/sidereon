use num_bigint::BigInt;

use super::dyadic::{round_binary64, scale_exact, BINARY64_SHIFT};

/// Evaluate a polynomial in degrees or arcseconds and reduce it to within
/// half a turn before rounding. Reducing in the native angular unit makes
/// the period exact, even when the polynomial exceeds the binary64 range.
pub(crate) fn reduce_polynomial(t: f64, coefficients: &[f64], period: u32) -> f64 {
    let mut value = BigInt::ZERO;
    let mut shift = 0;
    for &coefficient in coefficients.iter().rev() {
        value = scale_exact(value, t).expect("finite polynomial argument");
        value += scale_exact(BigInt::from(1) << shift, coefficient)
            .expect("finite polynomial coefficient");
        shift += BINARY64_SHIFT;
    }
    let turn = BigInt::from(period) << shift;
    let mut reduced = value % &turn;
    let half_turn = &turn >> 1;
    if reduced > half_turn {
        reduced -= &turn;
    } else if reduced < -half_turn {
        reduced += &turn;
    }
    round_binary64(&reduced, shift)
}
