use num_bigint::BigInt;

use super::dyadic::{round_binary64, scale_exact, BINARY64_SHIFT};

pub(crate) const SMALL: f64 = 1.0e-8;
pub(crate) const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// Normalize an angle to the documented `[0, 2*pi)` range.
#[inline]
pub(crate) fn normalize_angle(x: f64) -> f64 {
    x.rem_euclid(TWO_PI)
}

/// Fold an angle to `(-pi, pi]`.
#[inline]
pub(crate) fn wrap_to_pi(x: f64) -> f64 {
    let wrapped = (x + std::f64::consts::PI).rem_euclid(TWO_PI) - std::f64::consts::PI;
    if wrapped <= -std::f64::consts::PI {
        std::f64::consts::PI
    } else {
        wrapped
    }
}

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
