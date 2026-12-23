//! Dense non-negative linear least squares.

use crate::lsq_linear::{
    certify_nonnegative, free_nonnegative, numerical, validate_design, LeastSquaresStart,
    LinearLeastSquaresError,
};
use crate::netlib::lawson_hanson;
use crate::trf::HostNumerics;
use crate::NetlibNumerics;

/// Parameter estimates and residual norm from non-negative least squares.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NnlsResult {
    pub x: Vec<f64>,
    pub residual_norm: f64,
    /// Lower-bound (-1) and free (0) variables. A variable is at its bound if
    /// the exact minimizer is zero.
    pub active_mask: Vec<i8>,
    /// Number of active-set factorization updates or free-set factorizations.
    pub factorizations: usize,
}

/// Optional starting data and iteration limit for non-negative least squares.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct NnlsOptions {
    pub max_iter: Option<usize>,
    pub start: Option<LeastSquaresStart>,
}

impl NnlsOptions {
    pub fn new(max_iter: Option<usize>, start: Option<LeastSquaresStart>) -> Self {
        Self { max_iter, start }
    }

    /// Set [`Self::max_iter`].
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: Option<usize>) -> Self {
        self.max_iter = max_iter;
        self
    }

    /// Set [`Self::start`].
    #[must_use]
    pub fn with_start(mut self, start: Option<LeastSquaresStart>) -> Self {
        self.start = start;
        self
    }
}

/// Minimize `||A x - b||₂` for `x >= 0` with the Lawson–Hanson method.
///
/// `a` is an `m`-by-`n` row-major matrix. A supplied iteration limit ends the
/// steps in `f64` with an error. Without one, or with zero, steps with exact
/// decisions follow where `3 * n` iterations do not suffice. An empty
/// observation set returns zero parameters and zero residual norm.
///
/// The result is that of the exact problem, as for
/// [`lsq_linear_bvls`](crate::lsq_linear::lsq_linear_bvls): the minimizer, of
/// least sum of squares if dependent columns leave a choice, and the residual
/// norm at the exact minimizer, each number rounded once. The times and the
/// memory stated there for large designs apply here too.
///
/// Estimate a nonnegative zenith tropospheric delay from two range residuals
/// and their elevation-dependent mapping factors.
///
/// ```
/// use trust_region_least_squares::nnls::nnls;
///
/// let fit = nnls(&[1.0, 2.0], &[0.2, 0.4], 2, 1, None)?;
/// assert_eq!(fit.x, [0.2]);
/// # Ok::<(), trust_region_least_squares::lsq_linear::LinearLeastSquaresError>(())
/// ```
pub fn nnls(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    max_iter: Option<usize>,
) -> Result<NnlsResult, LinearLeastSquaresError> {
    nnls_with_options(a, b, m, n, &NnlsOptions::new(max_iter, None))
}

/// Fit a non-negative linear model, optionally starting from a prior solution.
///
/// A start changes only the work, that is [`NnlsResult::factorizations`], and
/// whether a supplied iteration limit or the limit of work is reached. It
/// restricts the method to its free columns and tests the others afterwards.
/// Where one of them can lower the residual norm, the method runs again with
/// it. A start that would take more work than the solve without it is given up.
/// See [`LeastSquaresStart`] for projection and mask rules.
pub fn nnls_with_options(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    options: &NnlsOptions,
) -> Result<NnlsResult, LinearLeastSquaresError> {
    validate_design(a, b, m, n)?;
    let limit = match options.max_iter {
        None | Some(0) => n.saturating_mul(3),
        Some(limit) => limit,
    };
    let mut factorizations = 0;
    let certify = |x: Option<&[f64]>, count: &mut usize| certify_nonnegative(a, b, m, n, x, count);
    let mut fit = None;
    if let Some(start) = &options.start {
        let free = free_nonnegative(start, n)?;
        let warm = solve_warm(a, b, m, n, limit, free, &mut factorizations);
        fit = warm.and_then(|x| certify(Some(&x), &mut factorizations));
    }
    if fit.is_none() {
        match lawson_hanson(a, b, m, n, limit) {
            Ok((x, _, count)) => {
                factorizations += count;
                fit = certify(Some(&x), &mut factorizations);
            }
            Err(LinearLeastSquaresError::NumericalFailure { .. }) => {}
            Err(LinearLeastSquaresError::IterationLimit { .. })
                if matches!(options.max_iter, None | Some(0)) => {}
            Err(error) => return Err(error),
        }
    }
    let fit = fit
        .or_else(|| certify(None, &mut factorizations))
        .filter(|fit| fit.norm.is_finite() && fit.x.iter().all(|x| x.is_finite()))
        .ok_or_else(|| numerical("non-negative solution"))?;
    Ok(NnlsResult {
        x: fit.x,
        residual_norm: fit.norm,
        active_mask: fit.mask,
        factorizations,
    })
}

/// Solve on the free columns of the start, and again with the columns that
/// this solution leaves with a positive dual. The sets together have at most as
/// many columns as the design, which bounds the work by about that of the cold
/// solve.
fn solve_warm(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    limit: usize,
    mut set: Vec<usize>,
    factorizations: &mut usize,
) -> Option<Vec<f64>> {
    let mut columns = set.len();
    while m > 0 && columns < n {
        let part: Vec<_> = a
            .chunks_exact(n)
            .flat_map(|row| set.iter().map(|&j| row[j]))
            .collect();
        let (values, _, count) = lawson_hanson(&part, b, m, set.len(), limit).ok()?;
        *factorizations += count;
        let mut x = vec![0.0; n];
        for (&j, value) in set.iter().zip(values) {
            x[j] = value;
        }
        let product = |a: &[f64], v: &[f64], transpose| {
            NetlibNumerics
                .row_major_matvec(a, m, n, v, transpose)
                .ok()
                .flatten()
                .filter(|y| y.iter().all(|y| y.is_finite()))
        };
        let mut residual = product(a, &x, false)?;
        for (r, b) in residual.iter_mut().zip(b) {
            *r = b - *r;
        }
        let dual = product(a, &residual, true)?;
        let missing: Vec<_> = (0..n)
            .filter(|&j| dual[j] > 0.0 && set.binary_search(&j).is_err())
            .collect();
        if missing.is_empty() {
            return Some(x);
        }
        set.extend(missing);
        set.sort_unstable();
        columns += set.len();
    }
    None
}
