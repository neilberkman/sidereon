//! Robust M-estimation primitives for iteratively reweighted least squares.
//!
//! These are the per-outer-iteration reweighting pieces of a Huber IRLS loop:
//! a median-absolute-deviation scale estimate and the Huber weight function.
//! They are deliberately pure `f64` arithmetic (abs, compare, divide, sort by
//! [`f64::total_cmp`]) with no fused-multiply-add and no contraction, so the
//! per-iteration weight vector is bit-reproducible against an explicit
//! outer-loop reference recipe. The trust-region linear-algebra step that
//! consumes the weights is BLAS-bound and is NOT a 0-ULP target.

use super::wide::{Real, Wide};

/// The default Huber tuning constant. Residuals scaled below this (in units of
/// the robust scale) keep full weight; larger ones are down-weighted as
/// `k / |u|`. `1.345` gives ~95% efficiency at the Gaussian model.
pub const HUBER_K: f64 = 1.345;

/// The MAD-to-sigma consistency constant for a normal distribution,
/// `1 / Phi^-1(3/4)`. Multiplying the median absolute deviation by this makes
/// it a consistent estimator of the standard deviation under normality.
pub const MAD_NORMAL_CONST: f64 = 1.4826;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
/// An input validation error from [`median`] or [`mad_scale`].
///
/// The solver callers map the contained field and reason into their public
/// input-error types.
pub enum RobustError {
    #[error("invalid robust statistic {field}: {reason}")]
    /// A robust-statistic input failed a finiteness or positivity check.
    ///
    /// [`median`] and [`mad_scale`] use this variant for invalid samples or an
    /// invalid scale floor.
    InvalidInput {
        /// The rejected argument: `"values"` for non-finite samples or
        /// `"scale_floor"` for an invalid scale floor.
        field: &'static str,
        /// The validation failure: `"not finite"` or `"not positive"`.
        reason: &'static str,
    },
}

impl RobustError {
    /// Returns the rejected input name from [`RobustError::InvalidInput`].
    ///
    /// The static and single-point positioning adapters use this value to
    /// distinguish the scale floor from the robust sample values.
    pub const fn field(&self) -> &'static str {
        match self {
            Self::InvalidInput { field, .. } => field,
        }
    }

    /// Returns the validation failure from [`RobustError::InvalidInput`].
    ///
    /// The static and single-point positioning adapters use this value to map
    /// non-finite and non-positive inputs to their public error kinds.
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::InvalidInput { reason, .. } => reason,
        }
    }
}

/// The median of `values`, computed on a `total_cmp` sort so the order (and
/// thus the result for an even count, which averages the two central values)
/// is deterministic. An empty slice yields `0.0`. The two central elements use
/// `(a + b) / 2.0` when its addition is finite, with `a / 2.0 + b / 2.0` only
/// as the overflow-safe fallback. Neither path uses FMA.
pub fn median(values: &[f64]) -> Result<f64, RobustError> {
    validate_finite_slice(values, "values")?;
    if values.is_empty() {
        return Ok(0.0);
    }
    let mut v: Vec<f64> = values.to_vec();
    Ok(median_sorting_in_place(&mut v).unwrap_or(0.0))
}

/// The shared median kernel: sorts `values` in place by `total_cmp` and
/// returns the middle element (odd count) or an overflow-safe average of the
/// two central elements (even count, no FMA). `None` for an empty slice. No
/// finiteness validation; callers own their input contracts.
pub(crate) fn median_sorting_in_place(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n % 2 == 1 {
        Some(values[n / 2])
    } else {
        let lower = values[n / 2 - 1];
        let upper = values[n / 2];
        let sum = lower + upper;
        Some(if sum.is_finite() {
            sum / 2.0
        } else {
            lower / 2.0 + upper / 2.0
        })
    }
}

/// [`median`] with an unbounded exponent range. `None` for no values.
pub(crate) fn median_wide(mut values: Vec<Wide>) -> Option<Wide> {
    values.sort_by(Wide::total_cmp);
    let n = values.len();
    let upper = *values.get(n / 2)?;
    Some(if n % 2 == 1 {
        upper
    } else {
        (values[n / 2 - 1] + upper) / Wide::from(2.0)
    })
}

/// The median absolute deviation of `values` from their median, with the
/// roundings of binary64 and no overflow. `None` for an empty slice.
pub(crate) fn median_absolute_deviation_wide(values: &[Wide]) -> Option<Wide> {
    let center = median_wide(values.to_vec())?;
    median_wide(values.iter().map(|&value| (value - center).abs()).collect())
}

/// The median-absolute-deviation scale of `residuals`, scaled to a normal-sigma
/// estimate and floored at `scale_floor`.
///
/// `s = max(scale_floor, MAD_NORMAL_CONST * median(|r_i - median(r)|))`. The
/// floor prevents a near-perfect fit (MAD approaching zero) from blowing up the
/// scaled residuals `u_i = r_i / s` and spuriously down-weighting every
/// observation. Both medians use [`median`]'s `total_cmp` sort. A deviation
/// beyond the range of binary64 does not limit the scale; a scale beyond it is
/// refused as `"values"` that are `"not finite"`.
pub fn mad_scale(residuals: &[f64], scale_floor: f64) -> Result<f64, RobustError> {
    validate_finite_positive(scale_floor, "scale_floor")?;
    let med = median(residuals)?;
    let mut abs_dev: Vec<f64> = residuals.iter().map(|r| (r - med).abs()).collect();
    let mad = median_sorting_in_place(&mut abs_dev).unwrap_or(0.0);
    let mut scaled = MAD_NORMAL_CONST * mad;
    if !scaled.is_finite() {
        let residuals: Vec<_> = residuals.iter().copied().map(Wide::from).collect();
        scaled = median_absolute_deviation_wide(&residuals)
            .map_or(scaled, |mad| (Wide::from(MAD_NORMAL_CONST) * mad).to_f64());
        validate_finite_slice(&[scaled], "values")?;
    }
    if scaled > scale_floor {
        Ok(scaled)
    } else {
        Ok(scale_floor)
    }
}

/// The Huber weight for a scaled residual `u = r / s`.
///
/// `w(u) = 1` for `|u| <= k` and `w(u) = k / |u|` otherwise (the Huber
/// `psi(u) / u` form, always in `(0, 1]`). At `u == 0` the weight is `1`. This
/// is the multiplier applied on top of any base (elevation) weight to obtain the
/// effective per-observation weight of the current outer iteration.
pub fn huber_weight(u: f64, k: f64) -> f64 {
    let a = u.abs();
    if a <= k {
        1.0
    } else {
        k / a
    }
}

fn validate_finite_slice(values: &[f64], field: &'static str) -> Result<(), RobustError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid_input(field, "not finite"))
    }
}

fn validate_finite_positive(value: f64, field: &'static str) -> Result<(), RobustError> {
    if !value.is_finite() {
        Err(invalid_input(field, "not finite"))
    } else if value <= 0.0 {
        Err(invalid_input(field, "not positive"))
    } else {
        Ok(())
    }
}

fn invalid_input(field: &'static str, reason: &'static str) -> RobustError {
    RobustError::InvalidInput { field, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_odd_even() {
        assert_eq!(median(&[3.0, 1.0, 2.0]).unwrap(), 2.0);
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]).unwrap(), 2.5);
        assert_eq!(median(&[]).unwrap(), 0.0);
    }

    #[test]
    fn median_does_not_overflow_for_finite_central_values() {
        assert_eq!(median(&[f64::MAX, f64::MAX]).unwrap(), f64::MAX);
        assert_eq!(median(&[-f64::MAX, -f64::MAX]).unwrap(), -f64::MAX);
    }

    #[test]
    fn median_rejects_nonfinite_sample() {
        assert_eq!(
            median(&[1.0, f64::NAN]),
            Err(RobustError::InvalidInput {
                field: "values",
                reason: "not finite"
            })
        );
    }

    #[test]
    fn huber_weight_breaks_at_k() {
        assert_eq!(huber_weight(0.0, HUBER_K), 1.0);
        assert_eq!(huber_weight(HUBER_K, HUBER_K), 1.0);
        let w = huber_weight(2.0 * HUBER_K, HUBER_K);
        assert!((w - 0.5).abs() < 1e-15);
    }

    #[test]
    fn mad_scale_floored() {
        // All-equal residuals give MAD 0, so the floor governs.
        assert_eq!(mad_scale(&[5.0, 5.0, 5.0], 0.25).unwrap(), 0.25);
    }

    #[test]
    fn mad_scale_is_finite_where_a_deviation_is_not() {
        // The median is 1e308 and the deviations are 0, 0, 0 and 2.7e308.
        let residuals = [1e308, 1e308, 1e308, -1.7e308];
        assert_eq!(mad_scale(&residuals, 0.25).unwrap(), 0.25);
        // 1.4826 times a deviation of 1.7e308 is beyond binary64.
        assert_eq!(
            mad_scale(&[1.7e308, -1.7e308], 0.25),
            Err(invalid_input("values", "not finite"))
        );
    }

    #[test]
    fn mad_scale_rejects_nonfinite_sample() {
        assert_eq!(
            mad_scale(&[5.0, f64::INFINITY], 0.25),
            Err(RobustError::InvalidInput {
                field: "values",
                reason: "not finite"
            })
        );
    }
}
