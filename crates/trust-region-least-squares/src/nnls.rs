//! Dense non-negative linear least squares.

use crate::lsq_linear::{recover_nonnegative, validate_design, LinearLeastSquaresError};
use crate::netlib::lawson_hanson;

/// Parameter estimates and residual norm from non-negative least squares.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NnlsResult {
    pub x: Vec<f64>,
    pub residual_norm: f64,
    /// Lower-bound (-1) and free (0) variables.
    pub active_mask: Vec<i8>,
    /// Number of active-set factorization updates or free-set factorizations.
    pub factorizations: usize,
}

/// Minimize `||A x - b||₂` for `x >= 0` with the Lawson–Hanson method.
///
/// `a` is an `m`-by-`n` row-major matrix. The default iteration limit is
/// `3 * n`. A supplied limit of zero uses that default. An empty observation
/// set returns zero parameters and zero residual norm.
///
/// Estimate a nonnegative zenith tropospheric delay from two range residuals
/// and their elevation-dependent mapping factors.
///
/// ```
/// use trust_region_least_squares::nnls::nnls;
///
/// let fit = nnls(&[1.0, 2.0], &[0.2, 0.4], 2, 1, None)?;
/// assert!((fit.x[0] - 0.2).abs() < 1e-15);
/// # Ok::<(), trust_region_least_squares::lsq_linear::LinearLeastSquaresError>(())
/// ```
pub fn nnls(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    max_iter: Option<usize>,
) -> Result<NnlsResult, LinearLeastSquaresError> {
    validate_design(a, b, m, n)?;
    let limit = match max_iter {
        None | Some(0) => n.saturating_mul(3),
        Some(limit) => limit,
    };
    let (x, residual_norm, factorizations) = match lawson_hanson(a, b, m, n, limit) {
        Err(LinearLeastSquaresError::NumericalFailure { .. }) => {
            recover_nonnegative(a, b, m, n, limit)?
        }
        fit => fit?,
    };
    let active_mask = x.iter().map(|&v| if v == 0.0 { -1 } else { 0 }).collect();
    Ok(NnlsResult {
        x,
        residual_norm,
        active_mask,
        factorizations,
    })
}
