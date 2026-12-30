//! Weighted least squares with forward differences, trust-region reflective
//! iteration, and Gauss–Newton covariance. The caller supplies a residual
//! closure and optional diagonal weights. [`solve_trf`] uses [`NetlibNumerics`].
//! [`solve_trf_with`] selects an explicit Levenberg-damped solver.

use std::cell::RefCell;

use nalgebra::{DMatrix, DVector};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use trust_region_least_squares::loss::pairwise_sum;
use trust_region_least_squares::trf::{
    trf_no_bounds_with_options, BackendError, HostNumerics, JacobianLayout, TrfOptions,
};

use super::portable;

pub use trust_region_least_squares::trf::TrustRegionSubproblem;

pub use trust_region_least_squares::lsq_linear::{
    lsq_linear_bvls, BvlsOptions, BvlsResult, BvlsStatus, LeastSquaresStart,
    LinearLeastSquaresError,
};
pub use trust_region_least_squares::nnls::{nnls, nnls_with_options, NnlsOptions, NnlsResult};
pub use trust_region_least_squares::qp::{
    solve_dense_qp, QpConstraint, QpError, QpOptions, QpResult, QpStatus,
};

/// Crate-owned [`HostNumerics`] backend implementing the netlib Reference
/// BLAS/LAPACK 3.12.1 `DGESDD` thin-SVD path, BLAS reductions, and NumPy
/// power dispatch in portable Rust.
///
/// Every operation is that of [`trust_region_least_squares::NetlibNumerics`],
/// including the thin SVD's QR, LQ, blocked, and divide-and-conquer paths for
/// any matrix shape.
///
/// Non-finite operands return a [`BackendError`] before numerical evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub struct NetlibNumerics;

impl HostNumerics for NetlibNumerics {
    fn svd(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
        HostNumerics::svd(&trust_region_least_squares::NetlibNumerics, a, m, n)
    }

    fn singular_values(&self, a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, BackendError> {
        trust_region_least_squares::NetlibNumerics.singular_values(a, m, n)
    }

    fn singular_values_and_vt(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), BackendError> {
        trust_region_least_squares::NetlibNumerics.singular_values_and_vt(a, m, n)
    }

    fn dot(&self, a: &[f64], b: &[f64]) -> Result<Option<f64>, BackendError> {
        trust_region_least_squares::NetlibNumerics.dot(a, b)
    }

    fn fortran_matvec(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
        x: &[f64],
        transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        trust_region_least_squares::NetlibNumerics.fortran_matvec(a, m, n, x, transpose)
    }

    fn row_major_matvec(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
        x: &[f64],
        transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        trust_region_least_squares::NetlibNumerics.row_major_matvec(a, m, n, x, transpose)
    }

    fn power(&self, values: &[f64], exponent: f64) -> Result<Option<Vec<f64>>, BackendError> {
        trust_region_least_squares::NetlibNumerics.power(values, exponent)
    }

    fn power_scalar(&self, base: f64, exponent: f64) -> Result<Option<f64>, BackendError> {
        trust_region_least_squares::NetlibNumerics.power_scalar(base, exponent)
    }

    fn log1p(&self, x: f64) -> Result<Option<f64>, BackendError> {
        trust_region_least_squares::NetlibNumerics.log1p(x)
    }

    fn atan(&self, x: f64) -> Result<Option<f64>, BackendError> {
        trust_region_least_squares::NetlibNumerics.atan(x)
    }
}

/// Relative finite-difference step for a 2-point (forward) scheme: `sqrt(eps)`
/// for `f64`, i.e. `2^-26`. This matches scipy's `_eps_for_method` choice for
/// the `"2-point"` method.
pub const FD_REL_STEP_2POINT: f64 = 1.4901161193847656e-8; // 0x1.0p-26 == sqrt(2^-52)

/// Default first-order optimality tolerance (scipy `least_squares` `gtol`).
const TRF_DEFAULT_GTOL: f64 = 1e-10;
/// Default relative-cost-reduction tolerance (scipy `least_squares` `ftol`).
const TRF_DEFAULT_FTOL: f64 = 1e-8;
/// Default relative-step tolerance (scipy `least_squares` `xtol`).
const TRF_DEFAULT_XTOL: f64 = 1e-8;
/// Default maximum residual evaluations.
const TRF_DEFAULT_MAX_NFEV: usize = 300;
/// Initial Levenberg damping as a fraction of the largest Gauss-Newton normal
/// diagonal: `mu0 = TRF_INITIAL_DAMPING_SCALE * max_i (J^T J)_ii`.
const TRF_INITIAL_DAMPING_SCALE: f64 = 1e-3;

/// Per-parameter step pieces for a single forward-difference column, recorded
/// in evaluation order so they can be inspected or compared against a
/// reference trace.
#[derive(Debug, Clone, PartialEq)]
pub struct FdStep {
    /// Index of the perturbed parameter.
    pub param_index: usize,
    /// `+1.0` if `x0[i] >= 0`, else `-1.0` (the `(x0>=0)*2 - 1` convention;
    /// note `x0[i] == 0` yields `+1.0`).
    pub sign_x0: f64,
    /// Nominal step `rel_step * sign_x0 * max(1, |x0[i]|)`.
    pub h: f64,
    /// Effective step after rounding: `(x0[i] + h) - x0[i]`. This is the
    /// denominator actually used for the column, recomputed rather than reused
    /// from `h`.
    pub dx: f64,
    /// The perturbed parameter vector (only component `i` bumped by `h`).
    pub x_perturbed: DVector<f64>,
}

/// Compute the per-parameter forward-difference step pieces for `x0`.
///
/// `sign_x0[i] = +1 if x0[i] >= 0 else -1`, `h[i] = rel_step * sign_x0[i] *
/// max(1, |x0[i]|)`, and the effective step `dx[i] = (x0[i] + h[i]) - x0[i]`.
/// The post-rounding `dx` is the value used as the column denominator.
pub fn fd_steps(x0: &DVector<f64>, rel_step: f64) -> Result<Vec<FdStep>, SolveError> {
    let rel_step = crate::validate::positive_step(rel_step, "rel_step").map_err(map_field_error)?;
    fd_steps_checked(x0, rel_step)
}

fn fd_steps_checked(x0: &DVector<f64>, rel_step: f64) -> Result<Vec<FdStep>, SolveError> {
    fd_steps_checked_with_min_steps(x0, rel_step, None)
}

fn fd_steps_checked_with_min_steps(
    x0: &DVector<f64>,
    rel_step: f64,
    min_steps: Option<&DVector<f64>>,
) -> Result<Vec<FdStep>, SolveError> {
    validate_nonempty_vector(x0, "parameters")?;
    validate_vector(x0, "parameters")?;
    if let Some(min_steps) = min_steps {
        if min_steps.len() != x0.len() {
            return Err(invalid_input("fd_min_steps", "length mismatch"));
        }
        for &min_step in min_steps.iter() {
            crate::validate::finite_nonneg(min_step, "fd_min_steps").map_err(map_field_error)?;
        }
    }
    let steps = fd_steps_unchecked(x0, rel_step, min_steps);
    for step in &steps {
        validate_value(step.h, "fd_step")?;
        validate_value(step.dx, "fd_step")?;
        if step.dx == 0.0 {
            return Err(invalid_input("fd_step", "zero"));
        }
        validate_vector(&step.x_perturbed, "perturbed parameters")?;
    }
    Ok(steps)
}

fn fd_steps_unchecked(
    x0: &DVector<f64>,
    rel_step: f64,
    min_steps: Option<&DVector<f64>>,
) -> Vec<FdStep> {
    (0..x0.len())
        .map(|i| {
            let xi = x0[i];
            let sign_x0 = if xi >= 0.0 { 1.0 } else { -1.0 };
            let relative_h = rel_step * xi.abs().max(1.0);
            let min_h = min_steps.map_or(0.0, |steps| steps[i]);
            let h = sign_x0 * relative_h.max(min_h);
            let mut x_perturbed = x0.clone();
            x_perturbed[i] = xi + h;
            let dx = x_perturbed[i] - xi;
            FdStep {
                param_index: i,
                sign_x0,
                h,
                dx,
                x_perturbed,
            }
        })
        .collect()
}

/// Forward (2-point) finite-difference Jacobian of `residual` at `x0`, given a
/// precomputed `f0 = residual(x0)`.
///
/// Column `i` is `(residual(x0 + h_i e_i) - f0) / dx_i`, where `h_i` and `dx_i`
/// come from [`fd_steps`]. The arithmetic is plain `f64` (no fused multiply-add):
/// each entry is one subtraction followed by one division, matching scipy's
/// `approx_derivative` operation order.
///
/// `f0` is passed in (rather than recomputed) so the caller controls the base
/// evaluation and so the same `f0` used elsewhere is reused exactly.
pub fn jacobian_2point<F>(
    residual: F,
    x0: &DVector<f64>,
    f0: &DVector<f64>,
) -> Result<DMatrix<f64>, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    jacobian_2point_checked_with_min_steps(|x| Ok(residual(x)), x0, f0, None)
}

/// Forward finite-difference Jacobian with per-parameter absolute step floors.
///
/// This crate-private variant lets callers that use the same cancellation
/// protection as the solver derive an exactly matching covariance matrix.
pub(crate) fn jacobian_2point_with_min_steps<F>(
    residual: F,
    x0: &DVector<f64>,
    f0: &DVector<f64>,
    min_steps: &DVector<f64>,
) -> Result<DMatrix<f64>, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    jacobian_2point_checked_with_min_steps(|x| Ok(residual(x)), x0, f0, Some(min_steps))
}

fn jacobian_2point_checked_with_min_steps<F>(
    residual: F,
    x0: &DVector<f64>,
    f0: &DVector<f64>,
    min_steps: Option<&DVector<f64>>,
) -> Result<DMatrix<f64>, SolveError>
where
    F: Fn(&DVector<f64>) -> Result<DVector<f64>, SolveError>,
{
    validate_nonempty_vector(x0, "parameters")?;
    validate_vector(x0, "parameters")?;
    validate_nonempty_vector(f0, "residual")?;
    validate_vector(f0, "residual")?;
    let m = f0.len();
    let n = x0.len();
    let steps = fd_steps_checked_with_min_steps(x0, FD_REL_STEP_2POINT, min_steps)?;
    let mut jac = DMatrix::zeros(m, n);
    for step in &steps {
        let f1 = residual(&step.x_perturbed)?;
        validate_nonempty_vector(&f1, "residual")?;
        validate_vector(&f1, "residual")?;
        if f1.len() != m {
            return Err(invalid_input("residual", "length mismatch"));
        }
        let i = step.param_index;
        for row in 0..m {
            jac[(row, i)] = (f1[row] - f0[row]) / step.dx;
        }
    }
    validate_matrix(&jac, "jacobian")?;
    Ok(jac)
}

/// How a solve ended. The first four variants are the termination state of a
/// [`solve_trf`] run, mirroring the scipy `least_squares` status codes for the
/// conditions this solver detects; [`Self::SelectionSettled`],
/// [`Self::OuterBudgetExhausted`] and [`Self::OuterOscillation`] describe how a
/// positioning solve (SPP, the static solve), which runs several trust-region
/// solves and least-squares steps, ended as a whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// `||J^T r||_inf` fell below `gtol` (first-order optimality).
    GradientTolerance,
    /// The relative cost reduction fell below `ftol`.
    CostTolerance,
    /// The relative step size fell below `xtol`.
    StepTolerance,
    /// The maximum number of residual evaluations was reached.
    MaxEvaluations,
    /// A positioning solve (SPP, the static solve) ended with a least-squares
    /// step below its tolerance at a satellite selection that held, RTKLIB
    /// `estpos`'s `norm(dx) < 1E-4`; a robust-reweighted one whose position and
    /// selection then settled. The solve converged.
    SelectionSettled,
    /// A robust-reweighted positioning solve spent its outer solve budget before
    /// its position and selection settled. The position is where the last
    /// reweighted solve or step ended (the solve's optimum, or its last accepted
    /// iterate when a satellite's augmentation-grid coverage changed in it), not a
    /// fixed point of the reweighting; a last solve that spent its evaluations
    /// reports its own status instead. The solve did not converge.
    OuterBudgetExhausted,
    /// A robust-reweighted positioning solve returned to within its outer
    /// tolerance of a state it had reached two or more solves earlier, at the
    /// same satellite selection, with a step no smaller than the one that led
    /// to that earlier state: the reweighting is cycling (the MAD scale or the
    /// Huber weights alternating between states) rather than settling, so it
    /// stops there instead of spending the rest of its budget. The position is
    /// where the last reweighted solve ended. The solve did not converge.
    OuterOscillation,
}

/// Stopping tolerances and evaluation budget for [`solve_trf`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct SolveOptions {
    /// First-order optimality tolerance on `||J^T r||_inf`.
    pub gtol: f64,
    /// Relative-cost-reduction tolerance.
    pub ftol: f64,
    /// Relative-step tolerance.
    pub xtol: f64,
    /// Maximum number of residual evaluations.
    pub max_nfev: usize,
}

impl Default for SolveOptions {
    fn default() -> Self {
        // scipy's defaults for these tolerances.
        Self {
            gtol: TRF_DEFAULT_GTOL,
            ftol: TRF_DEFAULT_FTOL,
            xtol: TRF_DEFAULT_XTOL,
            max_nfev: TRF_DEFAULT_MAX_NFEV,
        }
    }
}

/// Result of a [`solve_trf`] run.
#[derive(Debug, Clone)]
pub struct LeastSquaresReport {
    /// Converged parameter vector.
    pub x: DVector<f64>,
    /// Residual at `x`.
    pub residual: DVector<f64>,
    /// Cost `0.5 * dot(r, r)` at `x`.
    pub cost: f64,
    /// Finite-difference Jacobian at `x`.
    pub jacobian: DMatrix<f64>,
    /// First-order optimality `||J^T r||_inf` at `x`.
    pub optimality_inf: f64,
    /// Number of accepted iterations.
    pub iterations: usize,
    /// Why the solve stopped.
    pub status: Status,
}

/// How the trust-region subproblem `(J^T J + mu I) dx = -J^T r` is solved at
/// each iterate. The legacy path retains nalgebra's dense operations. The
/// owned path uses fixed-order scalar arithmetic for both the subproblem
/// assembly and factorization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TrustRegionSolve {
    /// nalgebra LU factorization. This is the legacy SPP path: its last bit is
    /// BLAS/LAPACK-backend dependent, so its converged solution is reproducible
    /// only to a tight tolerance, not bit-for-bit across machines.
    NalgebraLu,
    /// Owned deterministic Gaussian elimination with partial pivoting and a
    /// fixed reduction order ([`crate::astro::math::linear::solve_linear_first_tie`])
    /// for the dense trust-region subproblem `(J^T J + mu I) dx = -J^T r`.
    /// The normal matrix, gradient, cost, norm, and optimality reductions are
    /// also fixed-order scalar operations, with no nalgebra LU or black-box
    /// BLAS in the solve path.
    #[default]
    OwnedGaussianFirstTie,
}

/// Error from [`solve_trf`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SolveError {
    /// The Jacobian is rank-deficient / the trust-region subproblem has no
    /// usable descent direction (degenerate geometry).
    #[error("singular or rank-deficient Jacobian: no usable descent direction")]
    SingularJacobian,
    /// A boundary input or derived least-squares quantity was malformed.
    #[error("invalid least-squares {field}: {reason}")]
    InvalidInput {
        /// Static label identifying the rejected input or derived quantity.
        /// Direct checks pass labels such as `fd_step`, `residual`,
        /// `jacobian`, `weights`, and `max_nfev`; mapped
        /// [`crate::validate::FieldError`] values preserve their `field()`.
        field: &'static str,
        /// Static condition paired with `field` in the formatted error.
        /// Direct checks use conditions such as `empty`, `zero`, and
        /// `length mismatch`; mapped [`crate::validate::FieldError`] values
        /// preserve their `reason()` string.
        reason: &'static str,
    },
}

/// Cost `0.5 * dot(r, r)` with the netlib dot product. If the dot product
/// overflows, the factor of one-half is applied before the reduction.
pub fn cost(residual: &DVector<f64>) -> Result<f64, SolveError> {
    validate_nonempty_vector(residual, "residual")?;
    validate_vector(residual, "residual")?;
    let values = residual.as_slice();
    let dot = netlib_dot(values, values);
    let value = if dot.is_infinite() {
        let half: Vec<_> = values.iter().map(|&v| 0.5 * v).collect();
        netlib_dot(values, &half)
    } else {
        0.5 * dot
    };
    validate_value(value, "cost")
}

fn netlib_dot(a: &[f64], b: &[f64]) -> f64 {
    NetlibNumerics
        .dot(a, b)
        .expect("equal-length dot operands")
        .expect("netlib dot product")
}

fn row_major(matrix: &DMatrix<f64>) -> Vec<f64> {
    matrix.transpose().as_slice().to_vec()
}

// --- Jacobian-derived geometry: covariance and Hessian-trace primitives -----

/// Parameter covariance from a design (Jacobian) matrix via the Gauss-Newton
/// normal equations: `sigma^2 (J^T J)^-1`.
///
/// `jacobian` is an `m x n` design matrix with `m >= n` (at least as many
/// residuals as parameters). `variance_scale` (`sigma^2`) multiplies the raw
/// inverse normal matrix: pass the post-fit reduced chi-square to get the fitted
/// parameter covariance, or `1.0` for the bare `(J^T J)^-1` cofactor.
///
/// The covariance is formed from the thin SVD of `J` directly, not from a
/// factorization of `J^T J`. With `J = U S V^T`, the normal-equation inverse is
/// `(J^T J)^-1 = V S^-2 V^T`, so the covariance is
/// `variance_scale * V diag(1/sigma_i^2) V^T`. Going through the SVD of `J`
/// rather than inverting `J^T J` avoids squaring the condition number: a
/// full-rank but near-collinear Jacobian (large `cond(J)`) would become
/// numerically singular under `cond(J^T J) = cond(J)^2`, whereas the SVD path
/// keeps the conditioning at `cond(J)`. A rank-deficient Jacobian yields
/// [`SolveError::SingularJacobian`]. Near the numerical rank threshold the
/// normal matrix is inverted with exact rational arithmetic.
///
/// This is the same quantity, and the same construction, that
/// `scipy.optimize.curve_fit` reports as `pcov` (`pcov = (J^T J)^-1 * s_sq`,
/// formed from the netlib SVD of `J`). When the unscaled calculation has a
/// non-finite intermediate, the variance is carried through the exact
/// calculation before rounding.
pub fn normal_covariance(
    jacobian: &DMatrix<f64>,
    variance_scale: f64,
) -> Result<DMatrix<f64>, SolveError> {
    covariance(&NetlibNumerics, jacobian, variance_scale, None)
}

/// [`normal_covariance`] with the supplied netlib arithmetic for the SVD
/// and the covariance product.
pub(crate) fn normal_covariance_with(
    numerics: &dyn HostNumerics,
    jacobian: &DMatrix<f64>,
    variance_scale: f64,
) -> Result<DMatrix<f64>, SolveError> {
    covariance(numerics, jacobian, variance_scale, None)
}

fn covariance(
    numerics: &dyn HostNumerics,
    jacobian: &DMatrix<f64>,
    variance_scale: f64,
    reduced_chi_square: Option<(f64, usize)>,
) -> Result<DMatrix<f64>, SolveError> {
    validate_matrix(jacobian, "jacobian")?;
    let m = jacobian.nrows();
    let n = jacobian.ncols();
    if n == 0 || m == 0 {
        return Err(invalid_input("jacobian", "empty"));
    }
    if m < n {
        return Err(invalid_input("jacobian", "fewer rows than columns"));
    }
    if reduced_chi_square.is_none() {
        crate::validate::finite_nonneg(variance_scale, "variance_scale")
            .map_err(map_field_error)?;
    }

    if variance_scale.is_finite() {
        if let Ok((singular, vt)) = numerics.singular_values_and_vt(&row_major(jacobian), m, n) {
            let threshold = f64::EPSILON * m as f64 * singular[0];
            if singular[n - 1] > threshold {
                if let Some(cov) = covariance_from_svd(numerics, &singular, &vt, n, variance_scale)
                {
                    return Ok(cov);
                }
            }
        }
    }

    let scale = if let Some((cost, dof)) = reduced_chi_square {
        BigRational::from_float(cost).unwrap() * BigRational::new(2.into(), dof.into())
    } else {
        BigRational::from_float(variance_scale).unwrap()
    };
    exact_covariance(jacobian, &scale)
}

/// SciPy's `curve_fit` product on the retained singular values and matching
/// rows of V^T. Each entry uses its own dot product, including below the diagonal.
pub(crate) fn covariance_from_svd(
    numerics: &dyn HostNumerics,
    singular: &[f64],
    vt: &[f64],
    n: usize,
    variance_scale: f64,
) -> Option<DMatrix<f64>> {
    let rank = singular.len();
    let vt = DMatrix::from_row_slice(rank, n, vt);
    let squared: Vec<_> = singular.iter().map(|s| s * s).collect();
    let scaled_vt = DMatrix::from_fn(rank, n, |i, j| vt[(i, j)] / squared[i]);
    if !squared.iter().all(|&s| s.is_finite() && s > 0.0)
        || !scaled_vt.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let cov = DMatrix::from_fn(n, n, |i, j| {
        numerics
            .dot(scaled_vt.column(i).as_slice(), vt.column(j).as_slice())
            .expect("equal-length dot operands")
            .expect("netlib dot product")
            * variance_scale
    });
    validate_matrix(&cov, "covariance").ok()?;
    Some(cov)
}

fn exact_covariance(
    jacobian: &DMatrix<f64>,
    scale: &BigRational,
) -> Result<DMatrix<f64>, SolveError> {
    covariance_from_exact_cofactor(&exact_normal_inverse(jacobian)?, scale)
}

pub(crate) fn covariance_from_exact_cofactor(
    inverse: &DMatrix<BigRational>,
    scale: &BigRational,
) -> Result<DMatrix<f64>, SolveError> {
    let cov = inverse.map(|entry| (entry * scale).to_f64().unwrap());
    validate_matrix(&cov, "covariance")?;
    Ok(cov)
}

/// Exact inverse of JᵀJ for a finite design, including designs for which
/// binary64 accumulation loses a pivot.
pub(crate) fn exact_normal_inverse(
    jacobian: &DMatrix<f64>,
) -> Result<DMatrix<BigRational>, SolveError> {
    validate_matrix(jacobian, "jacobian")?;
    let columns: Vec<Vec<_>> = jacobian
        .column_iter()
        .map(|column| {
            column
                .iter()
                .map(|&v| BigRational::from_float(v).unwrap())
                .collect()
        })
        .collect();
    cofactor_from_rational_columns(&columns)
}

pub(crate) fn cofactor_from_rational_columns(
    columns: &[Vec<BigRational>],
) -> Result<DMatrix<BigRational>, SolveError> {
    let n = columns.len();
    let mut normal = Vec::with_capacity(n);
    for (i, column) in columns.iter().enumerate() {
        let mut row = Vec::with_capacity(2 * n);
        for other in columns {
            row.push(column.iter().zip(other).map(|(a, b)| a * b).sum());
        }
        row.extend((0..n).map(|j| BigRational::from_integer(u8::from(i == j).into())));
        normal.push(row);
    }
    for i in 0..n {
        // A positive definite Gram matrix has strictly positive pivots.
        let pivot = normal[i][i].clone();
        if pivot.is_zero() {
            return Err(SolveError::SingularJacobian);
        }
        for entry in &mut normal[i][i..] {
            *entry /= &pivot;
        }
        let (before, current) = normal.split_at_mut(i);
        let (pivot_row, after) = current.split_first_mut().unwrap();
        for row in before.iter_mut().chain(after) {
            let factor = row[i].clone();
            if !factor.is_zero() {
                for (entry, source) in row[i..].iter_mut().zip(&pivot_row[i..]) {
                    *entry -= &factor * source;
                }
            }
        }
    }
    Ok(DMatrix::from_fn(n, n, |i, j| normal[i][n + j].clone()))
}

/// Trace of the Gauss-Newton Hessian approximation `J^T J`, i.e. the sum of the
/// squared column norms of `jacobian`.
///
/// Evaluates the diagonal of `J^T J` with netlib and sums it in NumPy order.
/// Non-finite entries give a non-finite trace.
pub fn hessian_trace(jacobian: &DMatrix<f64>) -> f64 {
    if !jacobian.iter().all(|v| v.is_finite()) {
        return jacobian.iter().map(|v| v * v).sum();
    }
    let diagonal: Vec<_> = jacobian
        .column_iter()
        .map(|column| netlib_dot(column.as_slice(), column.as_slice()))
        .collect();
    pairwise_sum(&diagonal)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SingularValueDiagnostics {
    pub(crate) rank: usize,
    pub(crate) condition_number: f64,
}

pub(crate) fn singular_value_diagnostics(
    singular_values: &[f64],
    rows: usize,
    cols: usize,
) -> SingularValueDiagnostics {
    singular_value_diagnostics_with_cutoff(singular_values, cols, |smax| {
        smax * rows.max(cols) as f64 * f64::EPSILON
    })
}

pub(crate) fn singular_value_diagnostics_with_cutoff(
    singular_values: &[f64],
    cols: usize,
    cutoff: impl FnOnce(f64) -> f64,
) -> SingularValueDiagnostics {
    let smax = singular_values.iter().copied().fold(0.0_f64, f64::max);
    if smax == 0.0 {
        return SingularValueDiagnostics {
            rank: 0,
            condition_number: f64::INFINITY,
        };
    }

    let threshold = cutoff(smax);
    let rank = singular_values.iter().filter(|&&s| s > threshold).count();
    let condition_number = if rank < cols {
        f64::INFINITY
    } else {
        let smin = singular_values
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        smax / smin
    };

    SingularValueDiagnostics {
        rank,
        condition_number,
    }
}

/// Fitted parameter covariance directly from a design (Jacobian) matrix and the
/// post-fit cost, with the redundancy taken from the Jacobian's own shape.
///
/// The degrees of freedom are `jacobian.nrows() - jacobian.ncols()`.
/// This scales `(J^T J)^-1`
/// by the post-fit reduced chi-square `s_sq = 2 * cost / (m - n)` (the residual
/// sum of squares over the redundancy), the same scale `scipy.optimize.curve_fit`
/// applies to its `pcov`. Requires positive redundancy `m > n`; otherwise
/// returns [`SolveError::InvalidInput`].
pub fn covariance_from_jacobian(
    jacobian: &DMatrix<f64>,
    cost: f64,
) -> Result<DMatrix<f64>, SolveError> {
    let m = jacobian.nrows();
    let n = jacobian.ncols();
    if m <= n {
        return Err(invalid_input("degrees_of_freedom", "not positive"));
    }
    validate_value(cost, "reduced_chi_square")?;
    crate::validate::finite_nonneg(cost, "variance_scale").map_err(map_field_error)?;
    let dof = m - n;
    let sum_squared = 2.0 * cost;
    let s_sq = if sum_squared.is_infinite() {
        cost / (0.5 * dof as f64)
    } else {
        sum_squared / dof as f64
    };
    let s_sq = if cost > 0.0 && s_sq == 0.0 {
        f64::INFINITY
    } else {
        s_sq
    };
    covariance(&NetlibNumerics, jacobian, s_sq, Some((cost, dof)))
}

/// Fitted parameter covariance from a converged [`LeastSquaresReport`].
///
/// Convenience over [`covariance_from_jacobian`] for real-report callers: it
/// validates that the report's Jacobian shape agrees with its residual / `x`
/// lengths, then delegates to [`covariance_from_jacobian`] so the report path
/// and the Jacobian path share a single reduced-chi-square scaling. Requires
/// positive redundancy `m > n`; otherwise returns [`SolveError::InvalidInput`].
pub fn covariance_from_report(report: &LeastSquaresReport) -> Result<DMatrix<f64>, SolveError> {
    let m = report.residual.len();
    let n = report.x.len();
    // `LeastSquaresReport`'s fields are public, so the residual/x lengths that
    // set the degrees of freedom and the Jacobian that sets the scale can be
    // inconsistent. Reject a Jacobian whose shape does not match (m x n) rather
    // than silently scaling a covariance of the Jacobian's dimensions by a
    // reduced chi-square derived from unrelated vectors.
    if report.jacobian.nrows() != m {
        return Err(invalid_input("jacobian", "rows must match residual length"));
    }
    if report.jacobian.ncols() != n {
        return Err(invalid_input(
            "jacobian",
            "columns must match parameter length",
        ));
    }
    covariance_from_jacobian(&report.jacobian, report.cost)
}

/// A nonlinear least-squares problem: a residual closure, optional diagonal
/// weights, and a starting point. The weighted form scales both the residual
/// and the Jacobian rows by `sqrt(weight)`; with all weights `1` it reduces to
/// the ordinary (unweighted) least-squares problem.
pub struct LeastSquaresProblem<F> {
    residual: F,
    /// `sqrt` of the diagonal weights, or `None` for the identity weighting.
    sqrt_weights: Option<DVector<f64>>,
    /// Optional per-parameter absolute floors for forward-difference steps.
    fd_min_steps: Option<DVector<f64>>,
    x0: DVector<f64>,
}

impl<F> LeastSquaresProblem<F>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    /// An unweighted problem (identity weighting).
    pub fn new(residual: F, x0: DVector<f64>) -> Self {
        Self {
            residual,
            sqrt_weights: None,
            fd_min_steps: None,
            x0,
        }
    }

    /// A problem with diagonal weights `W`; residual and Jacobian rows are
    /// scaled by `sqrt(W)`.
    pub fn with_weights(residual: F, x0: DVector<f64>, weights: DVector<f64>) -> Self {
        let sqrt_weights = weights.map(f64::sqrt);
        Self {
            residual,
            sqrt_weights: Some(sqrt_weights),
            fd_min_steps: None,
            x0,
        }
    }

    /// A weighted problem with per-parameter absolute floors for the
    /// forward-difference step. A zero floor keeps the relative step.
    pub fn with_weights_and_fd_min_steps(
        residual: F,
        x0: DVector<f64>,
        weights: DVector<f64>,
        fd_min_steps: DVector<f64>,
    ) -> Self {
        let sqrt_weights = weights.map(f64::sqrt);
        Self {
            residual,
            sqrt_weights: Some(sqrt_weights),
            fd_min_steps: Some(fd_min_steps),
            x0,
        }
    }

    /// Scale the largest square root into [0.5, 1) without squaring it
    /// again, so a light row retains its contribution to the residual.
    pub(crate) fn normalize_sqrt_weights(&mut self) -> bool {
        let Some(sw) = &mut self.sqrt_weights else {
            return false;
        };
        let largest = sw.amax();
        if !largest.is_finite() || largest == 0.0 {
            return false;
        }
        let shift = -libm::frexp(largest).1;
        sw.apply(|w| *w = libm::scalbn(*w, shift));
        shift != 0
    }

    /// Weighted residual at `x`.
    fn weighted_residual(&self, x: &DVector<f64>) -> Result<DVector<f64>, SolveError> {
        validate_nonempty_vector(x, "parameters")?;
        validate_vector(x, "parameters")?;
        let r = (self.residual)(x);
        validate_nonempty_vector(&r, "residual")?;
        validate_vector(&r, "residual")?;
        match &self.sqrt_weights {
            Some(sw) => {
                validate_nonempty_vector(sw, "weights")?;
                validate_vector(sw, "weights")?;
                if sw.len() != r.len() {
                    return Err(invalid_input("weights", "length mismatch"));
                }
                let weighted = r.component_mul(sw);
                validate_vector(&weighted, "weighted residual")?;
                Ok(weighted)
            }
            None => Ok(r),
        }
    }

    fn jacobian(&self, x: &DVector<f64>, f0: &DVector<f64>) -> Result<DMatrix<f64>, SolveError> {
        jacobian_2point_checked_with_min_steps(
            |p| self.weighted_residual(p),
            x,
            f0,
            self.fd_min_steps.as_ref(),
        )
    }
}

/// Dense trust-region reflective solve with netlib and forward differences.
///
/// Problems with fewer residuals than parameters use the thin SVD. If both
/// cost and step tolerances are met, the report uses [`Status::CostTolerance`].
///
/// The iteration, its tolerances and its arithmetic are those of SciPy's
/// `least_squares(method="trf")`, with the trust-region step of
/// [`TrustRegionSubproblem::MinpackLmpar`]. Where a step lies on the
/// trust-region boundary the path to the minimum therefore differs from
/// SciPy's; [`solve_trf_with_subproblem`] and [`TrustRegionSubproblem::SciPy`]
/// give SciPy's.
pub fn solve_trf<F>(
    problem: &LeastSquaresProblem<F>,
    opts: &SolveOptions,
) -> Result<LeastSquaresReport, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    solve_trf_with_subproblem(problem, opts, TrustRegionSubproblem::default())
}

/// [`solve_trf`] with an explicit method for the trust-region step.
pub fn solve_trf_with_subproblem<F>(
    problem: &LeastSquaresProblem<F>,
    opts: &SolveOptions,
    subproblem: TrustRegionSubproblem,
) -> Result<LeastSquaresReport, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    solve_trf_netlib_observed(problem, opts, subproblem, &NetlibNumerics, &mut |_| {})
}

/// The Jacobian is evaluated only at the initial and accepted states. Report
/// each before its probes, which can leave a correction grid's coverage.
pub(crate) fn solve_trf_netlib_observed<F>(
    problem: &LeastSquaresProblem<F>,
    opts: &SolveOptions,
    subproblem: TrustRegionSubproblem,
    numerics: &dyn HostNumerics,
    on_accept: &mut dyn FnMut(&[f64]),
) -> Result<LeastSquaresReport, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    validate_options(opts)?;
    validate_nonempty_vector(&problem.x0, "initial parameters")?;
    validate_vector(&problem.x0, "initial parameters")?;
    let initial = problem.weighted_residual(&problem.x0)?;
    let m = initial.len();
    let n = problem.x0.len();
    cost(&initial)?;
    let mut initial = Some(initial);
    let error = RefCell::new(None);
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        if let Some(r) = initial.take() {
            out.extend_from_slice(r.as_slice());
            return;
        }
        match problem.weighted_residual(&DVector::from_column_slice(x)) {
            Ok(r) => out.extend_from_slice(r.as_slice()),
            Err(SolveError::InvalidInput {
                field: "parameters" | "residual" | "weighted residual",
                reason: "not finite",
            }) => out.resize(m, f64::NAN),
            Err(err) => *error.borrow_mut() = Some(err),
        }
    };
    let mut jac = |x: &[f64], r: &[f64], out: &mut Vec<f64>| {
        on_accept(x);
        out.clear();
        match problem.jacobian(
            &DVector::from_column_slice(x),
            &DVector::from_column_slice(r),
        ) {
            Ok(matrix) => out.extend(row_major(&matrix)),
            Err(err) => *error.borrow_mut() = Some(err),
        }
    };
    let options = TrfOptions {
        gtol: opts.gtol,
        ftol: opts.ftol,
        xtol: opts.xtol,
        max_nfev: Some(opts.max_nfev),
        ..TrfOptions::default()
    }
    .with_subproblem(subproblem);
    let result = trf_no_bounds_with_options(
        &mut fun,
        &mut jac,
        problem.x0.as_slice(),
        numerics,
        &options,
        JacobianLayout::RowMajor,
    );
    if let Some(err) = error.into_inner() {
        return Err(err);
    }
    let result = result.map_err(|err| match err {
        trust_region_least_squares::trf::TrfError::InvalidResidualLength { .. } => {
            invalid_input("residual", "length mismatch")
        }
        _ => SolveError::SingularJacobian,
    })?;
    let status = match result.status {
        1 => Status::GradientTolerance,
        2 | 4 => Status::CostTolerance,
        3 => Status::StepTolerance,
        _ => Status::MaxEvaluations,
    };
    Ok(LeastSquaresReport {
        x: DVector::from_vec(result.x),
        residual: DVector::from_vec(result.fun),
        cost: validate_value(result.cost, "cost")?,
        jacobian: DMatrix::from_row_slice(m, n, &result.jac),
        optimality_inf: validate_value(result.optimality, "optimality")?,
        iterations: result.njev - 1,
        status,
    })
}

/// Solve the trust-region subproblem `(J^T J + mu I) dx = rhs` with the
/// selected factorization. The two arms produce the same algebra; they differ
/// only in the dense solve's operation order (see [`TrustRegionSolve`]).
fn solve_subproblem(
    lhs: &DMatrix<f64>,
    rhs: &DVector<f64>,
    linear_solve: TrustRegionSolve,
) -> Option<DVector<f64>> {
    match linear_solve {
        TrustRegionSolve::NalgebraLu => portable::solve_lu(lhs, rhs),
        TrustRegionSolve::OwnedGaussianFirstTie => {
            let n = rhs.len();
            let a: Vec<Vec<f64>> = (0..n)
                .map(|i| (0..n).map(|j| lhs[(i, j)]).collect())
                .collect();
            let b: Vec<f64> = rhs.iter().copied().collect();
            crate::astro::math::linear::solve_linear_first_tie(&a, &b).map(DVector::from_vec)
        }
    }
}

fn normal_matrix_scalar(jacobian: &DMatrix<f64>) -> DMatrix<f64> {
    let rows = jacobian.nrows();
    let cols = jacobian.ncols();
    let mut result = DMatrix::zeros(cols, cols);
    for column in 0..cols {
        for other_column in 0..cols {
            let mut sum = 0.0_f64;
            for row in 0..rows {
                sum += jacobian[(row, column)] * jacobian[(row, other_column)];
            }
            result[(column, other_column)] = sum;
        }
    }
    result
}

fn gradient_scalar(jacobian: &DMatrix<f64>, residual: &DVector<f64>) -> DVector<f64> {
    let rows = jacobian.nrows();
    let cols = jacobian.ncols();
    DVector::from_iterator(
        cols,
        (0..cols).map(|column| {
            let mut sum = 0.0_f64;
            for row in 0..rows {
                sum += jacobian[(row, column)] * residual[row];
            }
            sum
        }),
    )
}

fn dot_scalar(lhs: &DVector<f64>, rhs: &DVector<f64>) -> f64 {
    let mut sum = 0.0_f64;
    for index in 0..lhs.len() {
        sum += lhs[index] * rhs[index];
    }
    sum
}

fn norm_scalar(vector: &DVector<f64>) -> f64 {
    dot_scalar(vector, vector).sqrt()
}

fn amax_scalar(vector: &DVector<f64>) -> f64 {
    vector
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
}

fn add_scalar(lhs: &DVector<f64>, rhs: &DVector<f64>) -> DVector<f64> {
    DVector::from_iterator(
        lhs.len(),
        (0..lhs.len()).map(|index| lhs[index] + rhs[index]),
    )
}

/// Levenberg-damped solve with an explicit choice of subproblem factorization.
pub fn solve_trf_with<F>(
    problem: &LeastSquaresProblem<F>,
    opts: &SolveOptions,
    linear_solve: TrustRegionSolve,
) -> Result<LeastSquaresReport, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    solve_trf_observed(problem, opts, linear_solve, &mut |_| {})
}

/// [`solve_trf_with`], handing `on_accept` the initial parameters and then each
/// iterate the solve accepts, never a finite-difference probe or a rejected
/// trial point. The arithmetic is the same.
pub(crate) fn solve_trf_observed<F>(
    problem: &LeastSquaresProblem<F>,
    opts: &SolveOptions,
    linear_solve: TrustRegionSolve,
    on_accept: &mut dyn FnMut(&DVector<f64>),
) -> Result<LeastSquaresReport, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    validate_options(opts)?;
    validate_nonempty_vector(&problem.x0, "initial parameters")?;
    validate_vector(&problem.x0, "initial parameters")?;
    let initial = problem.weighted_residual(&problem.x0)?;
    solve_trf_damped(problem, opts, linear_solve, on_accept, initial)
}

fn solve_trf_damped<F>(
    problem: &LeastSquaresProblem<F>,
    opts: &SolveOptions,
    linear_solve: TrustRegionSolve,
    on_accept: &mut dyn FnMut(&DVector<f64>),
    initial: DVector<f64>,
) -> Result<LeastSquaresReport, SolveError>
where
    F: Fn(&DVector<f64>) -> DVector<f64>,
{
    let n = problem.x0.len();
    let mut x = problem.x0.clone();
    let mut r = initial;
    on_accept(&x);
    let mut f0 = r.clone();
    let mut jac = problem.jacobian(&x, &f0)?;
    let mut nfev = 1usize; // the f0 above
    let scalar_reductions = linear_solve == TrustRegionSolve::OwnedGaussianFirstTie;
    let mut cur_cost = validate_value(0.5 * dot_scalar(&r, &r), "cost")?;

    // Initial Levenberg damping scaled to the Gauss-Newton normal matrix.
    let jtj0 = if scalar_reductions {
        normal_matrix_scalar(&jac)
    } else {
        portable::product(&jac.transpose(), &jac)
    };
    validate_matrix(&jtj0, "normal matrix")?;
    let mut mu = TRF_INITIAL_DAMPING_SCALE
        * (0..n)
            .map(|i| jtj0[(i, i)])
            .fold(0.0_f64, f64::max)
            .max(1.0);

    let mut iterations = 0usize;

    loop {
        let grad = if scalar_reductions {
            gradient_scalar(&jac, &r)
        } else {
            let jt = jac.transpose();
            portable::product_vector(&jt, &r)
        };
        validate_vector(&grad, "gradient")?;
        let optimality_inf = validate_value(
            if scalar_reductions {
                amax_scalar(&grad)
            } else {
                grad.amax()
            },
            "optimality",
        )?;

        if optimality_inf < opts.gtol {
            return finish(
                x,
                r,
                cur_cost,
                jac,
                iterations,
                Status::GradientTolerance,
                scalar_reductions,
            );
        }
        if nfev >= opts.max_nfev {
            return finish(
                x,
                r,
                cur_cost,
                jac,
                iterations,
                Status::MaxEvaluations,
                scalar_reductions,
            );
        }

        let jtj = if scalar_reductions {
            normal_matrix_scalar(&jac)
        } else {
            let jt = jac.transpose();
            portable::product(&jt, &jac)
        };
        validate_matrix(&jtj, "normal matrix")?;

        // Levenberg-damped Gauss-Newton subproblem.
        let mut accepted = false;
        for _ in 0..30 {
            let mut lhs = jtj.clone();
            for i in 0..n {
                lhs[(i, i)] += mu;
            }
            let rhs = -&grad;
            validate_matrix(&lhs, "subproblem matrix")?;
            validate_vector(&rhs, "subproblem rhs")?;
            let step = match solve_subproblem(&lhs, &rhs, linear_solve) {
                Some(s) => s,
                None => return Err(SolveError::SingularJacobian),
            };
            validate_vector(&step, "step")?;

            let x_trial = if scalar_reductions {
                add_scalar(&x, &step)
            } else {
                &x + &step
            };
            let r_trial = problem.weighted_residual(&x_trial)?;
            nfev += 1;
            let cost_trial = validate_value(0.5 * dot_scalar(&r_trial, &r_trial), "cost")?;

            if cost_trial < cur_cost {
                // Accept; relative-cost and relative-step stopping checks.
                let cost_reduction = (cur_cost - cost_trial) / cur_cost.max(f64::MIN_POSITIVE);
                let step_norm = if scalar_reductions {
                    norm_scalar(&step)
                } else {
                    step.norm()
                };
                let x_norm = if scalar_reductions {
                    norm_scalar(&x)
                } else {
                    x.norm()
                };
                let rel_step = step_norm / x_norm.max(f64::MIN_POSITIVE);

                x = x_trial;
                on_accept(&x);
                r = r_trial;
                cur_cost = cost_trial;
                f0 = r.clone();
                jac = problem.jacobian(&x, &f0)?;
                nfev += n; // FD probes for the new Jacobian
                iterations += 1;
                mu *= 0.5;
                accepted = true;

                if cost_reduction < opts.ftol {
                    return finish(
                        x,
                        r,
                        cur_cost,
                        jac,
                        iterations,
                        Status::CostTolerance,
                        scalar_reductions,
                    );
                }
                if rel_step < opts.xtol {
                    return finish(
                        x,
                        r,
                        cur_cost,
                        jac,
                        iterations,
                        Status::StepTolerance,
                        scalar_reductions,
                    );
                }
                break;
            } else {
                // Reject: grow damping and retry the subproblem.
                mu *= 2.0;
            }
        }

        if !accepted {
            // Could not find an improving step within the damping sweep.
            return finish(
                x,
                r,
                cur_cost,
                jac,
                iterations,
                Status::StepTolerance,
                scalar_reductions,
            );
        }
    }
}

fn finish(
    x: DVector<f64>,
    residual: DVector<f64>,
    cost_value: f64,
    jacobian: DMatrix<f64>,
    iterations: usize,
    status: Status,
    scalar_reductions: bool,
) -> Result<LeastSquaresReport, SolveError> {
    validate_nonempty_vector(&x, "solution")?;
    validate_vector(&x, "solution")?;
    validate_nonempty_vector(&residual, "residual")?;
    validate_vector(&residual, "residual")?;
    validate_value(cost_value, "cost")?;
    validate_matrix(&jacobian, "jacobian")?;
    let optimality_inf = validate_value(
        if scalar_reductions {
            amax_scalar(&gradient_scalar(&jacobian, &residual))
        } else {
            portable::product_vector(&jacobian.transpose(), &residual).amax()
        },
        "optimality",
    )?;
    Ok(LeastSquaresReport {
        x,
        residual,
        cost: cost_value,
        jacobian,
        optimality_inf,
        iterations,
        status,
    })
}

fn validate_value(value: f64, field: &'static str) -> Result<f64, SolveError> {
    crate::validate::finite(value, field).map_err(map_field_error)
}

pub(crate) fn validate_options(opts: &SolveOptions) -> Result<(), SolveError> {
    crate::validate::positive_step(opts.gtol, "gtol").map_err(map_field_error)?;
    crate::validate::positive_step(opts.ftol, "ftol").map_err(map_field_error)?;
    crate::validate::positive_step(opts.xtol, "xtol").map_err(map_field_error)?;
    if opts.max_nfev == 0 {
        return Err(invalid_input("max_nfev", "not positive"));
    }
    Ok(())
}

fn validate_nonempty_vector(vector: &DVector<f64>, field: &'static str) -> Result<(), SolveError> {
    if vector.is_empty() {
        Err(invalid_input(field, "empty"))
    } else {
        Ok(())
    }
}

fn validate_vector(vector: &DVector<f64>, field: &'static str) -> Result<(), SolveError> {
    crate::validate::finite_slice(vector.as_slice(), field).map_err(map_field_error)
}

fn validate_matrix(matrix: &DMatrix<f64>, field: &'static str) -> Result<(), SolveError> {
    crate::validate::finite_slice(matrix.as_slice(), field).map_err(map_field_error)
}

fn map_field_error(error: crate::validate::FieldError) -> SolveError {
    invalid_input(error.field(), error.reason())
}

fn invalid_input(field: &'static str, reason: &'static str) -> SolveError {
    SolveError::InvalidInput { field, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn fd_rel_step_is_sqrt_eps() {
        assert_eq!(FD_REL_STEP_2POINT, (2.0_f64.powi(-52)).sqrt());
        assert_eq!(FD_REL_STEP_2POINT, 2.0_f64.powi(-26));
    }

    #[test]
    fn fd_step_sign_convention() {
        let x0 = DVector::from_vec(vec![5.0, -2.0, 0.0]);
        let steps = fd_steps(&x0, FD_REL_STEP_2POINT).unwrap();
        assert_eq!(steps[0].sign_x0, 1.0);
        assert_eq!(steps[1].sign_x0, -1.0);
        assert_eq!(steps[2].sign_x0, 1.0); // x == 0 -> +1
    }

    #[test]
    fn fd_steps_rejects_zero_relative_step() {
        let x0 = DVector::from_vec(vec![1.0]);
        assert_invalid_field(fd_steps(&x0, 0.0).unwrap_err(), "rel_step");
    }

    #[test]
    fn fd_steps_rejects_nonfinite_parameters() {
        let x0 = DVector::from_vec(vec![1.0, f64::NAN]);
        assert_invalid_field(fd_steps(&x0, FD_REL_STEP_2POINT).unwrap_err(), "parameters");
    }

    #[test]
    fn jacobian_rejects_residual_length_mismatch() {
        let x0 = DVector::from_vec(vec![1.0, 2.0]);
        let f0 = DVector::from_vec(vec![1.0, 2.0]);
        let residual = |_: &DVector<f64>| DVector::from_vec(vec![1.0]);
        assert_invalid_field(jacobian_2point(residual, &x0, &f0).unwrap_err(), "residual");
    }

    #[test]
    fn cost_rejects_nonfinite_residual() {
        assert_invalid_field(
            cost(&DVector::from_vec(vec![1.0, f64::INFINITY])).unwrap_err(),
            "residual",
        );
    }

    #[test]
    fn exp_fit_converges() {
        // a*exp(b*t) + c with a known minimum near the generated data.
        let t = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
        let y = vec![
            3.0123, 2.2083, 1.6889, 1.3713, 1.0903, 0.9302, 0.8104, 0.6303,
        ];
        let tt = t.clone();
        let yy = y.clone();
        let residual = move |p: &DVector<f64>| {
            let (a, b, c) = (p[0], p[1], p[2]);
            DVector::from_iterator(
                tt.len(),
                tt.iter()
                    .zip(&yy)
                    .map(|(&tk, &yk)| a * libm::exp(b * tk) + c - yk),
            )
        };
        let problem = LeastSquaresProblem::new(residual, DVector::from_vec(vec![5.0, -2.0, 2.0]));
        let report = solve_trf(&problem, &SolveOptions::default()).unwrap();
        assert!(report.cost < 1.0, "cost did not reduce: {}", report.cost);
    }

    #[test]
    fn solve_trf_rejects_nonfinite_initial_residual() {
        fn residual(_: &DVector<f64>) -> DVector<f64> {
            DVector::from_element(1, f64::NAN)
        }
        let problem = LeastSquaresProblem::new(residual, DVector::from_element(1, 0.0));
        assert_invalid_field(
            solve_trf(&problem, &SolveOptions::default()).unwrap_err(),
            "residual",
        );
    }

    #[test]
    fn solve_trf_rejects_nonfinite_initial_cost() {
        fn residual(_: &DVector<f64>) -> DVector<f64> {
            DVector::from_element(1, f64::MAX)
        }
        let problem = LeastSquaresProblem::new(residual, DVector::from_element(1, 0.0));
        assert_invalid_field(
            solve_trf(&problem, &SolveOptions::default()).unwrap_err(),
            "cost",
        );
    }

    #[test]
    fn damped_solve_rejects_nonfinite_trial_residual() {
        use std::cell::Cell;

        let calls = Cell::new(0usize);
        let residual = move |p: &DVector<f64>| {
            let call = calls.get();
            calls.set(call + 1);
            if call >= 2 {
                DVector::from_element(1, f64::NAN)
            } else {
                DVector::from_element(1, p[0])
            }
        };
        let problem = LeastSquaresProblem::new(residual, DVector::from_element(1, 1.0));
        assert_invalid_field(
            solve_trf_with(
                &problem,
                &SolveOptions::default(),
                TrustRegionSolve::NalgebraLu,
            )
            .unwrap_err(),
            "residual",
        );
    }

    #[test]
    fn solve_trf_rejects_invalid_options() {
        fn residual(p: &DVector<f64>) -> DVector<f64> {
            DVector::from_element(1, p[0])
        }
        let problem = LeastSquaresProblem::new(residual, DVector::from_element(1, 1.0));
        let opts = SolveOptions {
            gtol: f64::NAN,
            ..SolveOptions::default()
        };
        assert_invalid_field(solve_trf(&problem, &opts).unwrap_err(), "gtol");

        let opts = SolveOptions {
            max_nfev: 0,
            ..SolveOptions::default()
        };
        assert_invalid_field(solve_trf(&problem, &opts).unwrap_err(), "max_nfev");
    }

    #[test]
    fn solve_trf_rejects_weight_residual_dimension_mismatch() {
        fn residual(_: &DVector<f64>) -> DVector<f64> {
            DVector::from_vec(vec![1.0, 2.0])
        }
        let problem = LeastSquaresProblem::with_weights(
            residual,
            DVector::from_element(1, 0.0),
            DVector::from_vec(vec![1.0]),
        );
        assert_invalid_field(
            solve_trf(&problem, &SolveOptions::default()).unwrap_err(),
            "weights",
        );
    }

    fn assert_invalid_field(error: SolveError, expected: &'static str) {
        match error {
            SolveError::InvalidInput { field, .. } => assert_eq!(field, expected),
            other => panic!("expected invalid input for {expected}, got {other:?}"),
        }
    }

    /// The exp-fit residual used by the owned-solver tests.
    fn exp_fit_problem() -> LeastSquaresProblem<impl Fn(&DVector<f64>) -> DVector<f64>> {
        let t = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0];
        let y = [
            3.0123, 2.2083, 1.6889, 1.3713, 1.0903, 0.9302, 0.8104, 0.6303,
        ];
        let residual = move |p: &DVector<f64>| {
            let (a, b, c) = (p[0], p[1], p[2]);
            DVector::from_iterator(
                t.len(),
                t.iter()
                    .zip(&y)
                    .map(|(&tk, &yk)| a * libm::exp(b * tk) + c - yk),
            )
        };
        LeastSquaresProblem::new(residual, DVector::from_vec(vec![5.0, -2.0, 2.0]))
    }

    /// Regression lock for the explicitly selected fixed-order damped solver.
    #[test]
    fn damped_solver_regression_lock() {
        let problem = exp_fit_problem();
        let report = solve_trf_with(
            &problem,
            &SolveOptions::default(),
            TrustRegionSolve::OwnedGaussianFirstTie,
        )
        .unwrap();
        assert!(
            report.cost < 1.0,
            "owned cost did not reduce: {}",
            report.cost
        );
        assert_eq!(report.x[0].to_bits(), 0x4003c3674cd4b235);
        assert_eq!(report.x[1].to_bits(), 0xbfe799e0d1f674dc);
        assert_eq!(report.x[2].to_bits(), 0x3fe0d5c96e019945);

        // Determinism: a second run is bit-identical.
        let again = solve_trf_with(
            &problem,
            &SolveOptions::default(),
            TrustRegionSolve::OwnedGaussianFirstTie,
        )
        .unwrap();
        for i in 0..3 {
            assert_eq!(report.x[i].to_bits(), again.x[i].to_bits());
        }
    }

    /// Reference Jacobian for the covariance/trace primitives.
    fn covariance_fixture_jacobian() -> DMatrix<f64> {
        // J (m=5, n=2): a linear-fit design matrix [1, t].
        DMatrix::from_row_slice(5, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0])
    }

    #[test]
    fn normal_covariance_rejects_underdetermined_and_negative_scale() {
        let wide = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        assert!(matches!(
            normal_covariance(&wide, 1.0),
            Err(SolveError::InvalidInput {
                field: "jacobian",
                ..
            })
        ));
        assert!(matches!(
            normal_covariance(&covariance_fixture_jacobian(), -1.0),
            Err(SolveError::InvalidInput {
                field: "variance_scale",
                ..
            })
        ));
    }

    #[test]
    fn covariance_from_report_rejects_jacobian_dimension_mismatch() {
        // A report whose Jacobian shape disagrees with the residual/x lengths
        // (public fields let a caller build one) must be rejected, not used to
        // scale a covariance of the Jacobian's own dimensions.
        let jac = covariance_fixture_jacobian(); // 5 x 2
        let mismatched_rows = LeastSquaresReport {
            x: DVector::from_vec(vec![0.0, 0.0]),
            residual: DVector::from_vec(vec![0.1, -0.2, 0.15, 0.05]), // len 4 != 5 rows
            cost: 0.1,
            jacobian: jac.clone(),
            optimality_inf: 0.0,
            iterations: 0,
            status: Status::GradientTolerance,
        };
        assert_invalid_field(
            covariance_from_report(&mismatched_rows).unwrap_err(),
            "jacobian",
        );

        let mismatched_cols = LeastSquaresReport {
            x: DVector::from_vec(vec![0.0, 0.0, 0.0]), // len 3 != 2 cols
            residual: DVector::from_vec(vec![0.1, -0.2, 0.15, 0.05, -0.1]),
            cost: 0.1,
            jacobian: jac,
            optimality_inf: 0.0,
            iterations: 0,
            status: Status::GradientTolerance,
        };
        assert_invalid_field(
            covariance_from_report(&mismatched_cols).unwrap_err(),
            "jacobian",
        );
    }

    #[test]
    fn covariance_from_jacobian_matches_report_path_bit_for_bit() {
        // The Jacobian-only primitive must produce bit-identical covariance to
        // the report path on a matching report (same jacobian/cost, with
        // residual/x lengths chosen to match the Jacobian's m x n shape), and
        // must equal normal_covariance at the explicit reduced-chi-square scale.
        let jac = covariance_fixture_jacobian(); // 5 x 2
        let residual = DVector::from_vec(vec![0.1, -0.2, 0.15, 0.05, -0.1]);
        let cost = 0.5 * residual.dot(&residual);
        let report = LeastSquaresReport {
            x: DVector::from_vec(vec![0.0, 0.0]),
            cost,
            residual,
            jacobian: jac.clone(),
            optimality_inf: 0.0,
            iterations: 0,
            status: Status::GradientTolerance,
        };

        let from_jac = covariance_from_jacobian(&jac, cost).unwrap();
        let from_report = covariance_from_report(&report).unwrap();

        let m = jac.nrows();
        let n = jac.ncols();
        let explicit = normal_covariance(&jac, 2.0 * cost / ((m - n) as f64)).unwrap();

        assert_eq!(from_jac.shape(), from_report.shape());
        for (a, (b, c)) in from_jac.iter().zip(from_report.iter().zip(explicit.iter())) {
            assert_eq!(a.to_bits(), b.to_bits());
            assert_eq!(a.to_bits(), c.to_bits());
        }
    }

    #[test]
    fn covariance_from_jacobian_rejects_insufficient_dof() {
        // m <= n: a square (m == n) and an underdetermined (m < n) design both
        // have non-positive redundancy and must return the typed error, not a
        // panic or a NaN-laden covariance.
        let square = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 1.0, 1.0]);
        assert_invalid_field(
            covariance_from_jacobian(&square, 0.1).unwrap_err(),
            "degrees_of_freedom",
        );

        let wide = DMatrix::from_row_slice(2, 3, &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        assert_invalid_field(
            covariance_from_jacobian(&wide, 0.1).unwrap_err(),
            "degrees_of_freedom",
        );
    }

    #[test]
    fn normal_covariance_recovers_extreme_scale_jacobians() {
        let base = covariance_fixture_jacobian();
        let base_cov = normal_covariance(&base, 1.0).unwrap();

        // Scaling J by 2^k scales (J^T J)^-1 by 2^(-2k), including where s^2
        // leaves the binary64 range.
        for (exp, scale) in [
            (512_i32, 1.0_f64),
            (-500_i32, 1.0_f64),
            (700_i32, libm::scalbn(1.0, 1000)),
        ] {
            let scaled_jac = base.map(|v| libm::scalbn(v, exp));
            let cov = normal_covariance(&scaled_jac, scale)
                .unwrap_or_else(|err| panic!("exp={exp} failed: {err}"));
            let scale_exp = libm::frexp(scale).1 - 1;
            let expected_shift = scale_exp - 2 * exp;
            for i in 0..2 {
                for j in 0..2 {
                    let expected = libm::scalbn(base_cov[(i, j)], expected_shift);
                    let tol = 1.0e-12 * expected.abs();
                    assert!(
                        (cov[(i, j)] - expected).abs() <= tol,
                        "exp={exp} cov[{i}][{j}] = {:e}, want {:e}",
                        cov[(i, j)],
                        expected
                    );
                }
            }
        }

        // Genuine overflow when (J^T J)^-1 exceeds binary64 range must still error.
        let tiny_jac = base.map(|v| libm::scalbn(v, -600));
        assert!(normal_covariance(&tiny_jac, 1.0).is_err());
    }
}
