//! Dense unbounded trust-region reflective least-squares matching
//! `scipy.optimize._lsq.trf.trf_no_bounds` for arbitrary problem dimension `n`.
//!
//! The thin SVD, BLAS reductions, and selected power operations are injected
//! through [`HostNumerics`] so a pinned SciPy/NumPy runtime can provide the
//! exact numerical trajectory when required.

#[cfg(feature = "trace")]
use crate::parity::{TraceValue, TraceWriter};

use crate::loss::{pairwise_sum, Loss, LossError, LossFunction};
use crate::numdiff::{
    compute_absolute_step_2point_with_diff_step, compute_absolute_step_2point_with_x_scale,
    validate_diff_step,
};
pub use crate::numdiff::{DiffStep, FiniteDiffScaling};
use crate::NetlibNumerics;

const EPS: f64 = f64::EPSILON;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    Failed(String),
    BadDimensions {
        expected_m: usize,
        expected_n: usize,
        got: usize,
    },
}

impl std::fmt::Display for BackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendError::Failed(message) => {
                write!(f, "host numerics backend failed: {message}")
            }
            BackendError::BadDimensions {
                expected_m,
                expected_n,
                got,
            } => write!(
                f,
                "SVD input has length {got}, expected {expected_m}x{expected_n} = {}",
                expected_m.saturating_mul(*expected_n)
            ),
        }
    }
}

impl std::error::Error for BackendError {}

/// Host-runtime numerical operations that can affect bit-exact SciPy parity.
///
/// The required [`HostNumerics::svd`] operation supplies the thin SVD. The
/// defaulted hooks supply BLAS reductions, the NumPy power dispatch, and the
/// loss transcendental operations used at the specific solver sites where the
/// pinned runtime's last bits can differ from Rust arithmetic. `Ok(None)`
/// declines a defaulted hook and keeps the crate's pure-Rust computation.
pub trait HostNumerics {
    /// Return row-major U, singular values, and row-major VT for a row-major
    /// m-by-n input matrix. With `k = min(m, n)`, their dimensions are
    /// `m × k`, `k`, and `k × n`, as in SciPy's thin SVD.
    #[allow(clippy::type_complexity)]
    fn svd(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError>;

    /// The singular values of [`HostNumerics::svd`], with the same bits and the
    /// same errors. A backend can leave out the work for the vectors.
    fn singular_values(&self, a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, BackendError> {
        self.svd(a, m, n).map(|(_, s, _)| s)
    }

    /// The singular values and VT of [`HostNumerics::svd`], with the same bits and
    /// the same errors. A backend can leave out the work for U.
    fn singular_values_and_vt(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), BackendError> {
        self.svd(a, m, n).map(|(_, s, vt)| (s, vt))
    }

    fn dot(&self, _a: &[f64], _b: &[f64]) -> Result<Option<f64>, BackendError> {
        Ok(None)
    }

    fn fortran_matvec(
        &self,
        _a: &[f64],
        _m: usize,
        _n: usize,
        _x: &[f64],
        _transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        Ok(None)
    }

    fn row_major_matvec(
        &self,
        _a: &[f64],
        _m: usize,
        _n: usize,
        _x: &[f64],
        _transpose: bool,
    ) -> Result<Option<Vec<f64>>, BackendError> {
        Ok(None)
    }

    /// Elementwise power mirroring `np.power(values, scalar_exponent)` over a
    /// contiguous f64 array: NumPy's stride-0 ufunc dispatch.
    ///
    /// Before selecting an SVML or `npy_pow` kernel, that dispatch applies this
    /// table to the scalar exponent:
    ///
    /// - `-1.0`: `1.0 / value`
    /// - `0.0`: literal `1.0`
    /// - `0.5`: `sqrt(value)`
    /// - `1.0`: `value`
    /// - `2.0`: `value * value`
    ///
    /// Every other exponent falls through to the per-CPU kernel. The three
    /// exponents routed by the solver (`-0.5`, `-1.5`, and `3.0`) all take that
    /// fall-through path. At the robust-loss sites, SciPy's ndarray `**`
    /// operation reaches the ufunc without an outer shortcut, then the scalar
    /// exponent misses this inner-loop table.
    ///
    /// `Ok(None)` declines, and the solver keeps its portable [`libm::pow`]. A
    /// supplied `Some(values)` **must** have the same length as `values`; the
    /// solver rejects any other length with a typed error rather than
    /// iterating on a truncated array.
    ///
    /// The solver also reaches this hook with exponent `3.0` for
    /// `phi_and_derivative`'s `denom ** 3` expression.
    fn power(&self, _values: &[f64], _exponent: f64) -> Result<Option<Vec<f64>>, BackendError> {
        Ok(None)
    }

    /// Scalar `base ** exponent`, mirroring the scalar power of the reference
    /// runtime. NumPy scalars and Python floats both take the platform C `pow`;
    /// they do not enter the array ufunc's stride-0 table.
    ///
    /// The solver reaches this for the trust-region alpha seed, which SciPy
    /// writes as `(alpha_lower * alpha_upper) ** 0.5`. `Ok(None)` declines, and
    /// the solver keeps its own square root.
    fn power_scalar(&self, _base: f64, _exponent: f64) -> Result<Option<f64>, BackendError> {
        Ok(None)
    }

    /// Scalar natural logarithm of one plus `x` for the Cauchy loss.
    ///
    /// `Ok(None)` declines and leaves the portable [`libm::log1p`] calculation
    /// in place.
    fn log1p(&self, _x: f64) -> Result<Option<f64>, BackendError> {
        Ok(None)
    }

    /// Scalar arctangent for the Arctan loss.
    ///
    /// `Ok(None)` declines and leaves the portable [`libm::atan`] calculation
    /// in place.
    fn atan(&self, _x: f64) -> Result<Option<f64>, BackendError> {
        Ok(None)
    }
}

/// Explicit thin-SVD backend using nalgebra over portable binary64 scalars
/// and the default trait reductions.
#[derive(Debug, Clone, Copy, Default)]
pub struct NalgebraThinSvd;

impl HostNumerics for NalgebraThinSvd {
    fn svd(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
        crate::portable::thin_svd(a, m, n)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TrfError {
    /// The residual vector was empty (`m == 0`).
    EmptyResidual,
    /// The parameter vector `x0` was empty (`n == 0`).
    EmptyParameters,
    /// `x0` contained a non-finite (NaN or infinite) entry. SciPy rejects such
    /// starting points before iterating.
    NonFiniteParameters,
    /// The residual at the initial point contained a non-finite entry. Mirrors
    /// SciPy's "Residuals are not finite in the initial point." error.
    NonFiniteInitialResidual,
    /// Fewer residuals than parameters. The dense solver accepts such
    /// problems and does not return this error.
    InsufficientRows { m: usize, n: usize },
    /// `m * n` overflowed `usize`; the problem is too large to allocate.
    SizeOverflow { m: usize, n: usize },
    /// A polynomial `degree` was so large that the coefficient count
    /// `degree + 1` overflows `usize`; the problem cannot be represented.
    DegreeOverflow { degree: usize },
    /// `max_nfev` was `Some(0)`; SciPy requires a positive evaluation budget
    /// (`None` selects the default `100 * n`).
    InvalidMaxNfev,
    /// A robust loss was requested with an `f_scale` that is not finite and
    /// strictly positive. SciPy divides residuals by `f_scale`, so a zero or
    /// non-finite value yields NaN/Inf; this surfaces it as a typed error.
    InvalidFScale { f_scale: f64 },
    /// `XScale::Values` had the wrong length for the problem.
    InvalidXScaleLength { expected: usize, got: usize },
    /// `XScale::Values` contained a non-finite or non-positive entry; the
    /// per-parameter scale must be a positive finite number.
    InvalidXScaleValue { index: usize, value: f64 },
    /// The user Jacobian callback returned a buffer whose length is not `m * n`.
    InvalidJacobianLength { expected: usize, got: usize },
    /// The residual callback returned a vector whose length changed from the
    /// initial `m` on a later evaluation.
    InvalidResidualLength { expected: usize, got: usize },
    /// A slice argument to a public helper had the wrong length for the stated
    /// `m`/`n`.
    InvalidSliceLength {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// An injected [`HostNumerics`] returned a matrix/vector of unexpected shape.
    InvalidSvdOutput(String),
    /// The injected [`HostNumerics`] backend reported a failure, or a number of
    /// the solve is beyond the range of `f64`, see [`TrfError::out_of_range`].
    Backend(BackendError),
}

/// The number that ended a solve because it is beyond the range of `f64`, which
/// ends at about `1.8e308`. Squares leave it from about `1.3e154` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutOfRange {
    /// The cost, half the sum of the squared residuals or of their losses, at
    /// the initial parameters.
    InitialCost,
    /// The cost at a step from the initial parameters.
    StepCost,
    /// The gradient `Jᵀ f`.
    Gradient,
    /// The sum of the squares of the parameters or of a step, both as they are
    /// and divided by the scale of [`TrfOptions::x_scale`].
    ParameterNorm,
    /// Another number that a step is computed from, such as the scaled gradient,
    /// the scaled Jacobian or a power of the trust radius. Fourth and higher
    /// powers occur, so this happens for smaller numbers than the other limits,
    /// and also for numbers that are too small.
    Step,
}

impl OutOfRange {
    const ALL: [Self; 5] = [
        Self::InitialCost,
        Self::StepCost,
        Self::Gradient,
        Self::ParameterNorm,
        Self::Step,
    ];

    /// The texts of non-finite numbers inside a solve.
    const TEXTS: [&str; 7] = [
        "non-finite Netlib operand",
        "non-finite least-squares report",
        "non-finite norm operand",
        "non-finite gradient",
        "non-finite or negative SVD input",
        "non-finite loss derivatives or value",
        "trust radius must be finite and positive",
    ];

    const fn message(self) -> &'static str {
        match self {
            Self::InitialCost => {
                "the cost at the initial parameters is beyond the range of f64; \
                 scale the residuals down or start nearer to the minimum"
            }
            Self::StepCost => {
                "the cost at a step is beyond the range of f64; \
                 scale the residuals down or start nearer to the minimum"
            }
            Self::Gradient => {
                "the gradient is beyond the range of f64; \
                 scale the residuals or the parameters"
            }
            Self::ParameterNorm => {
                "the sum of the squares of the parameters or of a step, as they are \
                 or divided by x_scale, is beyond the range of f64; \
                 scale the parameters down or choose a larger x_scale"
            }
            Self::Step => {
                "a number inside a step is beyond the range of f64; \
                 scale the residuals and the parameters, or change x_scale or \
                 the initial parameters"
            }
        }
    }

    /// The error of a solve that met this limit first. Errors of a backend
    /// with other causes stay as they are.
    fn explain(limit: Option<Self>, error: TrfError) -> TrfError {
        match limit {
            Some(limit) if Self::is_non_finite(&error) => {
                BackendError::Failed(limit.message().to_string()).into()
            }
            _ => error,
        }
    }

    /// Whether the error is that of a non-finite number inside a solve.
    fn is_non_finite(error: &TrfError) -> bool {
        matches!(error, TrfError::Backend(BackendError::Failed(text))
            if Self::TEXTS.contains(&text.as_str()))
    }
}

impl TrfError {
    /// The number beyond the range of `f64` that ended the solve, if that is
    /// the cause of the error.
    ///
    /// ```
    /// use trust_region_least_squares::trf::{trf_solve, OutOfRange, TrfOptions};
    ///
    /// // The minimum has the cost zero, but the square of 1e160 is no `f64`.
    /// let error = trf_solve(
    ///     &mut |x, f| *f = vec![x[0] - 1e160, x[1] - 1e160, x[0] + x[1] - 2e160],
    ///     &mut |_, _, jac| *jac = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
    ///     &[0.0, 0.0],
    ///     &TrfOptions::default(),
    /// )
    /// .unwrap_err();
    /// assert_eq!(error.out_of_range(), Some(OutOfRange::InitialCost));
    /// ```
    pub fn out_of_range(&self) -> Option<OutOfRange> {
        let TrfError::Backend(BackendError::Failed(text)) = self else {
            return None;
        };
        (OutOfRange::ALL.into_iter()).find(|limit| limit.message() == text)
    }
}

impl std::fmt::Display for TrfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrfError::EmptyResidual => write!(f, "residual vector is empty (m == 0)"),
            TrfError::EmptyParameters => write!(f, "parameter vector x0 is empty (n == 0)"),
            TrfError::NonFiniteParameters => write!(f, "x0 contains a non-finite (NaN/Inf) entry"),
            TrfError::NonFiniteInitialResidual => {
                write!(f, "residuals are not finite at the initial point")
            }
            TrfError::InsufficientRows { m, n } => write!(
                f,
                "m < n: dense exact trust-region requires m >= n, got m={m}, n={n}"
            ),
            TrfError::SizeOverflow { m, n } => {
                write!(f, "problem size m*n overflows usize: m={m}, n={n}")
            }
            TrfError::DegreeOverflow { degree } => {
                write!(
                    f,
                    "polynomial coefficient count degree+1 overflows usize: degree={degree}"
                )
            }
            TrfError::InvalidMaxNfev => {
                write!(
                    f,
                    "max_nfev must be None or a positive integer, got Some(0)"
                )
            }
            TrfError::InvalidFScale { f_scale } => write!(
                f,
                "f_scale must be finite and > 0 for a robust loss, got {f_scale:?}"
            ),
            TrfError::InvalidXScaleLength { expected, got } => {
                write!(f, "x_scale has length {got}, expected {expected}")
            }
            TrfError::InvalidXScaleValue { index, value } => {
                write!(f, "x_scale[{index}] must be finite and > 0, got {value:?}")
            }
            TrfError::InvalidJacobianLength { expected, got } => {
                write!(f, "Jacobian has length {got}, expected m*n = {expected}")
            }
            TrfError::InvalidResidualLength { expected, got } => write!(
                f,
                "residual callback returned length {got}, expected m = {expected}"
            ),
            TrfError::InvalidSliceLength {
                what,
                expected,
                got,
            } => write!(f, "{what} has length {got}, expected {expected}"),
            TrfError::InvalidSvdOutput(message) => write!(f, "invalid SVD output: {message}"),
            TrfError::Backend(err) => match self.out_of_range() {
                Some(limit) => f.write_str(limit.message()),
                None => write!(f, "host numerics backend error: {err}"),
            },
        }
    }
}

impl std::error::Error for TrfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TrfError::Backend(err) if self.out_of_range().is_none() => Some(err),
            _ => None,
        }
    }
}

impl From<BackendError> for TrfError {
    fn from(value: BackendError) -> Self {
        TrfError::Backend(value)
    }
}

impl From<LossError> for TrfError {
    fn from(value: LossError) -> Self {
        match value {
            LossError::LengthMismatch {
                what,
                expected,
                got,
            } => TrfError::InvalidSliceLength {
                what,
                expected,
                got,
            },
            LossError::HostPowerLength { expected, got } => TrfError::InvalidSliceLength {
                what: "host power result",
                expected,
                got,
            },
            LossError::Backend(err) => TrfError::Backend(err),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum XScale {
    Unit,
    Values(Vec<f64>),
    Jac,
}

/// Memory order of the NumPy Jacobian whose column norms `x_scale='jac'`
/// reduces. NumPy sums `J**2` pairwise along a contiguous axis and row by row
/// along a strided axis. SciPy stores its two-point Jacobian column-major.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum JacobianLayout {
    /// C order, as a Jacobian callable that builds rows usually returns.
    RowMajor,
    /// Fortran order, as SciPy's two-point differences produce.
    ColumnMajor,
}

/// Trust-region subproblem algorithm used inside the TRF iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TrustRegionSubproblem {
    /// Reproduces `scipy.optimize._lsq.common.solve_lsq_trust_region` bit for
    /// bit. Select it for the iterates of SciPy's `least_squares`.
    ///
    /// Known defects inherited from SciPy:
    /// - On rank-deficient or underdetermined Jacobians (`m < n` or
    ///   `s[k - 1] <= f64::EPSILON * m * s[0]`), never tests the feasible
    ///   minimum-norm Gauss-Newton step and unconditionally rescales onto the
    ///   trust-region boundary `delta`. For `n = 2, m = 2, uf = [-1e-3, 0],
    ///   s = [1, 0], vt = I, delta = 1`, it returns `p = [1, 0]` and
    ///   `alpha = -0.9990000000000009` with model value `+0.499` (residual cost
    ///   `0.4990005` vs `5e-7` at `p = 0`), instead of `p = [1e-3, 0], alpha = 0`.
    /// - Checks `|phi| < 0.01 * delta` *after* updating `alpha`, so `p` is
    ///   built from an untested damping parameter that can fall below zero. For
    ///   `n = 2, m = 2, uf = [100, 1], s = [100, 1], vt = I, delta = sqrt(2)*(1 - 1e-8)`,
    ///   it returns `alpha = -3.760082058499106e-5` (exact `~1.9998e-8`) and
    ///   shifts `p` by `~1.9e-5`.
    ///
    /// [`TrustRegionSubproblem::MinpackLmpar`] has neither defect.
    SciPy,
    /// The default. Moré (1977) / MINPACK `lmpar` safeguarded subproblem solver.
    ///
    /// Tests the minimum-norm pseudoinverse step over singular values above
    /// `f64::EPSILON * max(m, n) * s_max` first (accepting it only when any
    /// dropped positive singular values carry negligible potential model
    /// reduction, otherwise retaining all positive singular values), evaluates
    /// and checks `|phi| <= 0.01 * delta` before updating the damping
    /// parameter, maintains `alpha >= 0`, avoids intermediate squaring
    /// overflow/underflow, and never upscales a step past its descent region
    /// (guaranteeing `||p||_2 <= delta` and quadratic model value
    /// `q(p) <= 0 = q(0)`).
    #[default]
    MinpackLmpar,
}

/// Core options for [`trf_solve`], [`trf_no_bounds`], and [`crate::model::solve_model`].
///
/// The iteration, its tolerances and its unscaled two-point finite-difference
/// step (`diff_step = None`, ignoring `x_scale`) are those of SciPy's
/// `least_squares(method='trf')`. The trust-region subproblem is
/// [`TrustRegionSubproblem::MinpackLmpar`], which SciPy does not have: a solve
/// reaches the same minimum by other steps wherever a step lies on the
/// trust-region boundary. To reproduce SciPy bit for bit, select
/// [`TrustRegionSubproblem::SciPy`]. For that, SciPy's relative `diff_step`, or
/// `x_scale`-scaled finite-difference steps, construct [`TrfSolveOptions`] via [`TrfOptions::with_subproblem`],
/// [`TrfOptions::with_diff_step`], or [`TrfOptions::with_diff_step_scaling`].
///
/// # Range
///
/// The steps take squares of residuals, parameters and steps, as SciPy does.
/// Residuals or parameters above about `1e154` have squares beyond the range of
/// `f64`. Other numbers of a step have higher powers, and can leave the range
/// for residuals of `1e70` with a start very close to zero, or for an extreme
/// [`TrfOptions::x_scale`]. A solve can still reach the minimum from there. Where
/// it does not, the error is a [`TrfError::Backend`] whose text and [`TrfError::out_of_range`] name the
/// number. Scale the residuals and the parameters of such a problem to ordinary
/// sizes.
#[derive(Debug, Clone)]
pub struct TrfOptions {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    /// None matches scipy's default max_nfev = 100 * n.
    pub max_nfev: Option<usize>,
    /// scipy least_squares default is x_scale=1.0, represented by Unit.
    pub x_scale: XScale,
    /// scipy `loss`; default `Loss::Linear` reproduces the ordinary
    /// least-squares trajectory (no robust reweighting).
    pub loss: Loss,
    /// scipy `f_scale`; only consulted when `loss != Loss::Linear`.
    pub f_scale: f64,
}

impl Default for TrfOptions {
    fn default() -> Self {
        Self {
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-10,
            max_nfev: None,
            x_scale: XScale::Unit,
            loss: Loss::Linear,
            f_scale: 1.0,
        }
    }
}

impl TrfOptions {
    /// Convert into [`TrfSolveOptions`] with default subproblem and
    /// finite-difference settings.
    pub fn into_solve_options(self) -> TrfSolveOptions {
        TrfSolveOptions::from_trf(self)
    }

    /// Convert into [`TrfSolveOptions`] selecting `subproblem`.
    pub fn with_subproblem(self, subproblem: TrustRegionSubproblem) -> TrfSolveOptions {
        TrfSolveOptions::from_trf(self).with_subproblem(subproblem)
    }

    /// Convert into [`TrfSolveOptions`] selecting `diff_step`.
    pub fn with_diff_step(self, diff_step: DiffStep) -> TrfSolveOptions {
        TrfSolveOptions::from_trf(self).with_diff_step(diff_step)
    }

    /// Convert into [`TrfSolveOptions`] selecting `diff_step_scaling`.
    pub fn with_diff_step_scaling(self, scaling: FiniteDiffScaling) -> TrfSolveOptions {
        TrfSolveOptions::from_trf(self).with_diff_step_scaling(scaling)
    }
}

/// Extended options for [`trf_solve_with_options`], [`trf_no_bounds_with_options`],
/// [`trf_solve_2point`], [`trf_no_bounds_2point`], and
/// [`crate::model::solve_model_with_options`].
///
/// Defaults match [`TrfOptions::default`] bit for bit (`TrustRegionSubproblem::MinpackLmpar`,
/// `DiffStep::Default`, `FiniteDiffScaling::Unscaled`).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct TrfSolveOptions {
    /// Core tolerances, budget, parameter scaling, and robust loss.
    pub trf: TrfOptions,
    /// Trust-region subproblem solver ([`TrustRegionSubproblem::MinpackLmpar`]
    /// by default).
    pub subproblem: TrustRegionSubproblem,
    /// Relative finite-difference step for two-point Jacobians
    /// ([`DiffStep::Default`] matches SciPy's `diff_step = None`).
    pub diff_step: DiffStep,
    /// Controls whether two-point finite-difference steps take their floor from
    /// [`TrfOptions::x_scale`]. Off ([`FiniteDiffScaling::Unscaled`]) by default.
    pub diff_step_scaling: FiniteDiffScaling,
}

impl TrfSolveOptions {
    /// Wrap `trf` with default subproblem and finite-difference settings.
    pub fn from_trf(trf: TrfOptions) -> Self {
        Self {
            trf,
            subproblem: TrustRegionSubproblem::default(),
            diff_step: DiffStep::Default,
            diff_step_scaling: FiniteDiffScaling::Unscaled,
        }
    }

    /// Select the trust-region subproblem solver.
    pub fn with_subproblem(mut self, subproblem: TrustRegionSubproblem) -> Self {
        self.subproblem = subproblem;
        self
    }

    /// Select SciPy-compatible relative finite-difference steps.
    pub fn with_diff_step(mut self, diff_step: DiffStep) -> Self {
        self.diff_step = diff_step;
        self
    }

    /// Select whether two-point finite-difference steps scale with `x_scale`.
    pub fn with_diff_step_scaling(mut self, scaling: FiniteDiffScaling) -> Self {
        self.diff_step_scaling = scaling;
        self
    }
}

impl From<TrfOptions> for TrfSolveOptions {
    fn from(trf: TrfOptions) -> Self {
        Self::from_trf(trf)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrfResult {
    /// Solution vector, length `n`.
    pub x: Vec<f64>,
    /// Final cost. It is finite: a solve that ends with a cost beyond the range
    /// of `f64` is an error, see [`TrfError::out_of_range`].
    pub cost: f64,
    pub fun: Vec<f64>,
    /// Row-major m-by-n Jacobian at the returned point.
    pub jac: Vec<f64>,
    /// Gradient `J^T f`, length `n`.
    pub grad: Vec<f64>,
    pub optimality: f64,
    pub nfev: usize,
    pub njev: usize,
    /// SciPy-compatible status: 0 max evaluations, 1 gtol, 2 ftol, 3 xtol,
    /// 4 both ftol and xtol.
    pub status: i32,
}

impl TrfResult {
    pub fn success(&self) -> bool {
        self.status > 0
    }
}

pub type ResidualFn<'a> = dyn FnMut(&[f64], &mut Vec<f64>) + 'a;
pub type JacobianFn<'a> = dyn FnMut(&[f64], &[f64], &mut Vec<f64>) + 'a;

/// scipy.optimize._numdiff dense 2-point Jacobian for unbounded f64 input.
///
/// Function evaluations made here are intentionally not counted in TRF's nfev,
/// matching scipy.optimize.least_squares for method='trf', jac='2-point'.
///
/// `f0` defines the residual length `m = f0.len()` and `x0` defines `n =
/// x0.len()`; on return `jac` is the row-major `m`-by-`n` Jacobian. `scratch` is
/// a reusable buffer the residual closure is expected to fill with exactly `m`
/// values per call.
///
/// Like SciPy with `diff_step = None`, this ignores `x_scale` and uses
/// `sqrt(EPS) * sign(x_j) * max(1.0, |x_j|)`. On parameters with characteristic
/// scale much smaller than `1` (for example `f(x) = [sin(1e9 * x[0]) - 0.5]` at
/// `x0 = [0.0]` with `x_scale = [1e-9]`), the step `~1.49e-8` is ~15× the
/// scale and corrupts the derivative from `1e9` to `~4.85e7`. Use
/// [`jacobian_2point_with_step`] for SciPy's `diff_step` or
/// [`jacobian_2point_with_x_scale`] to scale the step floor from `x_scale`.
///
/// # Errors
///
/// Returns [`TrfError::SizeOverflow`] if `m * n` overflows `usize`, or
/// [`TrfError::InvalidResidualLength`] if the closure writes a number of values
/// other than `m` on any evaluation.
pub fn jacobian_2point(
    fun: &mut ResidualFn<'_>,
    x0: &[f64],
    f0: &[f64],
    jac: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> Result<(), TrfError> {
    let m = f0.len();
    let n = x0.len();
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    jac.clear();
    jac.resize(mn, 0.0);

    for j in 0..n {
        let mut x = x0.to_vec();
        let h = finite_difference_step(x0[j]);
        x[j] += h;
        let dx = x[j] - x0[j];
        fun(&x, scratch);
        if scratch.len() != m {
            return Err(TrfError::InvalidResidualLength {
                expected: m,
                got: scratch.len(),
            });
        }

        for i in 0..m {
            jac[i * n + j] = (scratch[i] - f0[i]) / dx;
        }
    }
    Ok(())
}

fn jacobian_2point_from_steps(
    fun: &mut ResidualFn<'_>,
    x0: &[f64],
    f0: &[f64],
    steps: &[f64],
    jac: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> Result<(), TrfError> {
    let m = f0.len();
    let n = x0.len();
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    jac.clear();
    jac.resize(mn, 0.0);

    for j in 0..n {
        let mut x = x0.to_vec();
        x[j] += steps[j];
        let dx = x[j] - x0[j];
        if !x[j].is_finite() || !dx.is_finite() || dx == 0.0 {
            jac.clear();
            return Err(BackendError::Failed(
                "finite-difference perturbation produced a non-finite or zero step".to_string(),
            )
            .into());
        }
        fun(&x, scratch);
        if scratch.len() != m {
            jac.clear();
            return Err(TrfError::InvalidResidualLength {
                expected: m,
                got: scratch.len(),
            });
        }
        if !all_finite(scratch) {
            jac.clear();
            return Err(BackendError::Failed(
                "residual callback returned a non-finite value during finite differencing"
                    .to_string(),
            )
            .into());
        }

        for i in 0..m {
            let entry = (scratch[i] - f0[i]) / dx;
            if !entry.is_finite() {
                jac.clear();
                return Err(BackendError::Failed(
                    "non-finite Jacobian entry in finite difference".to_string(),
                )
                .into());
            }
            jac[i * n + j] = entry;
        }
    }
    Ok(())
}

/// Dense 2-point Jacobian matching SciPy's `diff_step` (`rel_step`) semantics
/// bit for bit on finite inputs.
///
/// With [`DiffStep::Default`], reproduces [`jacobian_2point`] bit for bit on
/// finite inputs whose perturbed evaluations remain finite.
///
/// # Errors
///
/// Returns [`TrfError::SizeOverflow`] if `m * n` overflows `usize`,
/// [`TrfError::NonFiniteParameters`] if `x0` contains a non-finite entry,
/// [`TrfError::NonFiniteInitialResidual`] if `f0` contains a non-finite entry,
/// [`TrfError::InvalidSliceLength`] if [`DiffStep::PerParameter`] length does
/// not match `x0.len()`, [`TrfError::InvalidResidualLength`] if `fun` changes
/// length, or [`TrfError::Backend`] if `diff_step`, a perturbed point, a
/// callback residual, or any computed Jacobian entry is non-finite.
pub fn jacobian_2point_with_step(
    fun: &mut ResidualFn<'_>,
    x0: &[f64],
    f0: &[f64],
    diff_step: &DiffStep,
    jac: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> Result<(), TrfError> {
    let steps = compute_absolute_step_2point_with_diff_step(diff_step, x0, f0)?;
    jacobian_2point_from_steps(fun, x0, f0, &steps, jac, scratch)
}

/// Dense 2-point Jacobian whose finite-difference step floor is taken from
/// `x_scale`: `h_j = rel_j * sign(x_j) * max(x_scale[j], |x_j|)`.
///
/// # Errors
///
/// Returns [`TrfError::SizeOverflow`] if `m * n` overflows `usize`,
/// [`TrfError::NonFiniteParameters`] if `x0` contains a non-finite entry,
/// [`TrfError::NonFiniteInitialResidual`] if `f0` contains a non-finite entry,
/// [`TrfError::InvalidSliceLength`] for a mismatched [`DiffStep::PerParameter`]
/// length, [`TrfError::InvalidXScaleLength`] or [`TrfError::InvalidXScaleValue`]
/// for an invalid `x_scale`, [`TrfError::InvalidResidualLength`] if `fun`
/// changes length, or [`TrfError::Backend`] if `diff_step`, a perturbed point,
/// a callback residual, or any computed Jacobian entry is non-finite.
pub fn jacobian_2point_with_x_scale(
    fun: &mut ResidualFn<'_>,
    x0: &[f64],
    f0: &[f64],
    diff_step: &DiffStep,
    x_scale: &[f64],
    jac: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> Result<(), TrfError> {
    let steps = compute_absolute_step_2point_with_x_scale(diff_step, x_scale, x0, f0)?;
    jacobian_2point_from_steps(fun, x0, f0, &steps, jac, scratch)
}

/// Solve a dense unbounded problem with the default [`NetlibNumerics`] backend.
///
/// The residual and Jacobian callbacks write into the supplied buffers.
/// The Jacobian is stored in row-major order. Uses the default
/// [`TrustRegionSubproblem::MinpackLmpar`]; see [`trf_solve_with_options`] and
/// [`trf_solve_2point`] for [`TrustRegionSubproblem::SciPy`], [`DiffStep`], and
/// [`FiniteDiffScaling::FromXScale`].
pub fn trf_solve(
    fun: &mut ResidualFn<'_>,
    jac: &mut JacobianFn<'_>,
    x0: &[f64],
    options: &TrfOptions,
) -> Result<TrfResult, TrfError> {
    trf_no_bounds(fun, jac, x0, &NetlibNumerics, options)
}

/// Solve a dense unbounded problem with the default [`NetlibNumerics`] backend
/// and extended [`TrfSolveOptions`] (such as [`TrustRegionSubproblem::SciPy`]).
pub fn trf_solve_with_options(
    fun: &mut ResidualFn<'_>,
    jac: &mut JacobianFn<'_>,
    x0: &[f64],
    options: &TrfSolveOptions,
) -> Result<TrfResult, TrfError> {
    trf_no_bounds_with_options(
        fun,
        jac,
        x0,
        &NetlibNumerics,
        options,
        JacobianLayout::RowMajor,
    )
}

/// Solve a dense unbounded problem using the crate's two-point finite-difference
/// Jacobian configured by [`TrfSolveOptions::diff_step`] and
/// [`TrfSolveOptions::diff_step_scaling`], with the default [`NetlibNumerics`]
/// backend.
pub fn trf_solve_2point(
    fun: &mut ResidualFn<'_>,
    x0: &[f64],
    options: &TrfSolveOptions,
) -> Result<TrfResult, TrfError> {
    trf_no_bounds_2point(fun, x0, &NetlibNumerics, options)
}

/// Solve a dense unbounded problem with the supplied backend. With
/// [`XScale::Jac`], column norms follow NumPy's reduction of a row-major
/// Jacobian.
pub fn trf_no_bounds(
    fun: &mut ResidualFn<'_>,
    jac: &mut JacobianFn<'_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfOptions,
) -> Result<TrfResult, TrfError> {
    trf_no_bounds_with_layout(fun, jac, x0, host, options, JacobianLayout::RowMajor)
}

/// [`trf_no_bounds`] with the NumPy memory order that [`XScale::Jac`] reduces.
pub fn trf_no_bounds_with_layout(
    fun: &mut ResidualFn<'_>,
    jac: &mut JacobianFn<'_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfOptions,
    layout: JacobianLayout,
) -> Result<TrfResult, TrfError> {
    let extended = TrfSolveOptions::from_trf(options.clone());
    trf_no_bounds_with_options(fun, jac, x0, host, &extended, layout)
}

/// [`trf_no_bounds_with_layout`] with extended [`TrfSolveOptions`].
///
/// # Errors
///
/// All numbers of a result are finite. Where the squares of the residuals of a
/// linear loss exceed the range of `f64` on the way, a solve with residuals in a
/// larger unit gives the start of another one, and each of the two can take
/// `max_nfev` evaluations. That is no help where squares of the parameters
/// exceed the range too, from about `1e154` on. A cost or another number out of
/// range is then a [`TrfError::Backend`], and [`TrfError::out_of_range`] tells
/// which it is.
pub fn trf_no_bounds_with_options(
    fun: &mut ResidualFn<'_>,
    jac: &mut JacobianFn<'_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfSolveOptions,
    layout: JacobianLayout,
) -> Result<TrfResult, TrfError> {
    trf_no_bounds_finite(
        fun,
        JacobianSource::Callback(jac),
        x0,
        host,
        options,
        layout,
    )
}

/// [`trf_no_bounds_with_options`] with an internal two-point finite-difference
/// Jacobian configured by [`TrfSolveOptions::diff_step`] and
/// [`TrfSolveOptions::diff_step_scaling`]. All numbers of a result are finite,
/// as for [`trf_no_bounds_with_options`].
///
/// Because SciPy stores its two-point Jacobian in column-major order,
/// [`XScale::Jac`] reduces column norms using [`JacobianLayout::ColumnMajor`].
/// When [`FiniteDiffScaling::FromXScale`] is selected with [`XScale::Values`],
/// the supplied scale vector is used starting at the initial point; with
/// [`XScale::Jac`], unit scale is used at the initial point and the updated
/// Jacobian scale is used on subsequent accepted states.
pub fn trf_no_bounds_2point(
    fun: &mut ResidualFn<'_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfSolveOptions,
) -> Result<TrfResult, TrfError> {
    trf_no_bounds_finite(
        fun,
        JacobianSource::TwoPoint,
        x0,
        host,
        options,
        JacobianLayout::ColumnMajor,
    )
}

enum JacobianSource<'a, 'b> {
    Callback(&'a mut JacobianFn<'b>),
    TwoPoint,
}

/// The solve with finite numbers only. Where the squares of the residuals
/// overflow, a solve with a power of two as their unit gives the start of
/// another one in their own unit.
fn trf_no_bounds_finite(
    fun: &mut ResidualFn<'_>,
    jac_source: JacobianSource<'_, '_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfSolveOptions,
    layout: JacobianLayout,
) -> Result<TrfResult, TrfError> {
    let mut limit = None;
    trf_no_bounds_rescued(fun, jac_source, x0, host, options, layout, &mut limit)
        .map_err(|error| OutOfRange::explain(limit, error))
}

/// [`trf_no_bounds_finite`] without the explanation of its errors. `limit` gets
/// the first number out of range.
fn trf_no_bounds_rescued(
    fun: &mut ResidualFn<'_>,
    mut jac_source: JacobianSource<'_, '_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfSolveOptions,
    layout: JacobianLayout,
    limit: &mut Option<OutOfRange>,
) -> Result<TrfResult, TrfError> {
    // Sixth powers of residuals below this exponent have room for their sum.
    const EXPONENT: i32 = 100;
    let is_finite = |fit: &TrfResult| fit.cost.is_finite() && fit.optimality.is_finite();
    let first = trf_no_bounds_core(fun, jac_source.borrow(), x0, host, options, layout, limit);
    match &first {
        Ok(fit) if is_finite(fit) => return first,
        Ok(_) | Err(TrfError::Backend(_)) => {}
        Err(_) => return first,
    }
    let failed = || BackendError::Failed("non-finite least-squares report".to_string()).into();
    let mut f = Vec::new();
    fun(x0, &mut f);
    let shift = libm::frexp(inf_norm(&f)).1 - EXPONENT;
    if options.trf.loss != Loss::Linear || !all_finite(&f) || shift <= 0 {
        return first.and_then(|_| Err(failed()));
    }
    let scale_all = |values: &mut [f64], shift: i32| {
        for value in values {
            *value = libm::scalbn(*value, shift);
        }
    };
    let mut scaled_options = options.clone();
    scaled_options.trf.gtol = libm::scalbn(options.trf.gtol, -2 * shift);
    let mut scaled_fun = |x: &[f64], out: &mut Vec<f64>| {
        fun(x, out);
        scale_all(out, -shift);
    };
    let run = |fun: &mut ResidualFn<'_>, source: JacobianSource<'_, '_>, limit: &mut _| {
        trf_no_bounds_core(fun, source, x0, host, &scaled_options, layout, limit)
    };
    let start = if let JacobianSource::Callback(jac) = &mut jac_source {
        // The callback gets the residuals in their own unit.
        let mut scaled_jac = |x: &[f64], f: &[f64], out: &mut Vec<f64>| {
            let mut f = f.to_vec();
            scale_all(&mut f, shift);
            jac(x, &f, out);
            scale_all(out, -shift);
        };
        let source = JacobianSource::Callback(&mut scaled_jac);
        run(&mut scaled_fun, source, limit)
    } else {
        let source = JacobianSource::TwoPoint;
        run(&mut scaled_fun, source, limit)
    }?;
    let next = trf_no_bounds_core(fun, jac_source, &start.x, host, options, layout, limit);
    let fit = match next {
        Ok(fit) if is_finite(&fit) => TrfResult {
            nfev: fit.nfev + start.nfev,
            njev: fit.njev + start.njev,
            ..fit
        },
        // The squares of a step can still overflow where the cost does not.
        _ => {
            let mut fit = start;
            fun(&fit.x, &mut fit.fun);
            scale_all(&mut fit.jac, shift);
            let (m, n) = (fit.fun.len(), fit.x.len());
            if !all_finite(&fit.fun) || !all_finite(&fit.jac) {
                return Err(failed());
            }
            fit.cost = half_squared_norm(host, &fit.fun)?;
            fit.grad = compute_grad_with_host(host, &fit.jac, &fit.fun, m, n)?;
            fit.optimality = inf_norm(&fit.grad);
            if !is_finite(&fit) || !all_finite(&fit.grad) {
                return Err(failed());
            }
            fit
        }
    };
    Ok(fit)
}

impl<'b> JacobianSource<'_, 'b> {
    fn borrow(&mut self) -> JacobianSource<'_, 'b> {
        match self {
            Self::Callback(jac) => JacobianSource::Callback(&mut **jac),
            Self::TwoPoint => JacobianSource::TwoPoint,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_jacobian_source(
    source: &mut JacobianSource<'_, '_>,
    fun: &mut ResidualFn<'_>,
    x: &[f64],
    f: &[f64],
    solve_options: &TrfSolveOptions,
    current_scale: &[f64],
    j_mat: &mut Vec<f64>,
    fd_scratch: &mut Vec<f64>,
) -> Result<(), TrfError> {
    match source {
        JacobianSource::Callback(jac) => {
            jac(x, f, j_mat);
            Ok(())
        }
        JacobianSource::TwoPoint => match solve_options.diff_step_scaling {
            FiniteDiffScaling::Unscaled => {
                jacobian_2point_with_step(fun, x, f, &solve_options.diff_step, j_mat, fd_scratch)
            }
            FiniteDiffScaling::FromXScale => jacobian_2point_with_x_scale(
                fun,
                x,
                f,
                &solve_options.diff_step,
                current_scale,
                j_mat,
                fd_scratch,
            ),
        },
    }
}

fn validate_x_scale_values(scale: &[f64], n: usize) -> Result<Vec<f64>, TrfError> {
    if scale.len() != n {
        return Err(TrfError::InvalidXScaleLength {
            expected: n,
            got: scale.len(),
        });
    }
    for (index, &value) in scale.iter().enumerate() {
        if !(value.is_finite() && value > 0.0) {
            return Err(TrfError::InvalidXScaleValue { index, value });
        }
    }
    Ok(scale.iter().map(|&v| 1.0 / v).collect())
}

/// The iteration. `limit` gets the first number beyond the range of `f64`.
#[allow(clippy::too_many_arguments)]
fn trf_no_bounds_core(
    fun: &mut ResidualFn<'_>,
    mut jac_source: JacobianSource<'_, '_>,
    x0: &[f64],
    host: &dyn HostNumerics,
    solve_options: &TrfSolveOptions,
    layout: JacobianLayout,
    limit: &mut Option<OutOfRange>,
) -> Result<TrfResult, TrfError> {
    #[cfg(feature = "trace")]
    let mut trace = TraceWriter::from_env("trf");
    let options = &solve_options.trf;
    let use_lmpar = matches!(
        solve_options.subproblem,
        TrustRegionSubproblem::MinpackLmpar
    );
    let n = x0.len();
    if n == 0 {
        return Err(TrfError::EmptyParameters);
    }
    if !all_finite(x0) {
        return Err(TrfError::NonFiniteParameters);
    }
    if options.max_nfev == Some(0) {
        return Err(TrfError::InvalidMaxNfev);
    }
    let robust = options.loss != Loss::Linear;
    // SciPy divides residuals by `f_scale` for robust losses; a zero or
    // non-finite scale produces NaN/Inf, so reject it up front (the `Linear`
    // path never consults `f_scale`, matching SciPy).
    if robust && !(options.f_scale.is_finite() && options.f_scale > 0.0) {
        return Err(TrfError::InvalidFScale {
            f_scale: options.f_scale,
        });
    }
    if matches!(jac_source, JacobianSource::TwoPoint) {
        validate_diff_step(&solve_options.diff_step, n)?;
        if let XScale::Values(scale) = &options.x_scale {
            validate_x_scale_values(scale, n)?;
        }
    }
    let mut x = x0.to_vec();
    let mut f = Vec::new();
    fun(&x, &mut f);
    #[cfg(feature = "trace")]
    trace.event(&[
        ("event", TraceValue::Str("initial_fun")),
        ("x", TraceValue::F64Slice(&x)),
        ("f", TraceValue::F64Slice(&f)),
    ]);
    if f.is_empty() {
        return Err(TrfError::EmptyResidual);
    }
    let m = f.len();
    // Guard the `m * n` allocations below against `usize` overflow on
    // pathological sizes before any buffer is sized from it.
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    if !all_finite(&f) {
        return Err(TrfError::NonFiniteInitialResidual);
    }
    let mut f_true = f.clone();
    let mut nfev = 1usize;

    let initial_fd_scale = match &options.x_scale {
        XScale::Values(scale) if scale.len() == n => scale.clone(),
        _ => vec![1.0; n],
    };
    let mut fd_scratch = Vec::new();
    let mut j_mat = Vec::new();
    eval_jacobian_source(
        &mut jac_source,
        fun,
        &x,
        &f,
        solve_options,
        &initial_fd_scale,
        &mut j_mat,
        &mut fd_scratch,
    )?;
    let mut njev = 1usize;
    validate_jacobian_len(&j_mat, mn)?;

    let loss_function = LossFunction::new(options.loss, options.f_scale);
    #[cfg(feature = "trace")]
    trace.event(&[
        ("event", TraceValue::Str("initial_jac")),
        ("x", TraceValue::F64Slice(&x)),
        ("f0", TraceValue::F64Slice(&f)),
        ("jac", TraceValue::F64Slice(&j_mat)),
    ]);

    // SciPy `trf_no_bounds`: when a robust loss is present, the cost is
    // `0.5 * sum(rho[0])` and the Jacobian/residual are reweighted in place
    // before the gradient and SVD; otherwise the ordinary `0.5 * f.f` path runs.
    let limit = std::cell::Cell::from_mut(limit);
    let meet = |met: bool, number: OutOfRange| {
        if met && limit.get().is_none() {
            limit.set(Some(number));
        }
    };
    // For an error of a computation inside a step whose inputs are finite.
    let inside = |inputs: &[&[f64]], error: TrfError| {
        let finite = inputs.iter().all(|values| all_finite(values));
        let met = finite && OutOfRange::is_non_finite(&error);
        meet(met, OutOfRange::Step);
        error
    };
    let mut cost = if robust {
        let linearized = loss_function.linearize_with(&mut j_mat, &mut f, n, host);
        if linearized.is_err() {
            let value = loss_function.trial_cost_with(&f_true, host);
            meet(value.is_ok_and(f64::is_infinite), OutOfRange::InitialCost);
        }
        linearized?
    } else {
        half_squared_norm(host, &f)?
    };
    meet(cost.is_infinite(), OutOfRange::InitialCost);
    let mut g = compute_grad_with_host(host, &j_mat, &f, m, n)?;
    meet(
        !all_finite(&g) && all_finite(&j_mat) && all_finite(&f),
        OutOfRange::Gradient,
    );
    #[cfg(feature = "trace")]
    trace.event(&[
        ("event", TraceValue::Str("initial_state")),
        ("cost", TraceValue::F64(cost)),
        ("grad", TraceValue::F64Slice(&g)),
    ]);

    let jac_scale = matches!(options.x_scale, XScale::Jac);
    let (mut scale, mut scale_inv) = match &options.x_scale {
        XScale::Unit => (vec![1.0; n], vec![1.0; n]),
        XScale::Values(scale) => {
            let scale_inv = validate_x_scale_values(scale, n)?;
            (scale.clone(), scale_inv)
        }
        XScale::Jac => compute_jac_scale_with_layout(&j_mat, m, n, layout, None)?,
    };

    let mut delta_vec = vec![0.0; n];
    for i in 0..n {
        delta_vec[i] = x0[i] * scale_inv[i];
    }
    let delta_finite = all_finite(&delta_vec);
    // A converged initial state needs no trust radius. An overflowing
    // Jacobian norm can otherwise yield 0 * infinity for a zero coordinate.
    let converged = jac_scale && !delta_finite && inf_norm(&g) < options.gtol;
    meet(!delta_finite && !converged, OutOfRange::ParameterNorm);
    let mut delta = if converged {
        1.0
    } else if use_lmpar {
        norm_with_host_overflow_safe(host, &delta_vec)?
    } else {
        norm_with_host(host, &delta_vec)?
    };
    meet(delta.is_infinite(), OutOfRange::ParameterNorm);
    if delta == 0.0 {
        delta = 1.0;
    } else if use_lmpar && delta.is_infinite() && delta > 0.0 {
        delta = f64::MAX;
    }
    #[cfg(feature = "trace")]
    trace.event(&[
        ("event", TraceValue::Str("initial_delta")),
        ("delta", TraceValue::F64(delta)),
        ("scale", TraceValue::F64Slice(&scale)),
        ("scale_inv", TraceValue::F64Slice(&scale_inv)),
    ]);

    let max_nfev = options.max_nfev.unwrap_or(100 * n);
    let mut alpha = 0.0;
    let mut termination_status: Option<i32> = None;
    #[cfg(feature = "trace")]
    let mut iteration = 0usize;
    let g_norm = loop {
        let current_g_norm = inf_norm(&g);
        #[cfg(feature = "trace")]
        trace.event(&[
            ("event", TraceValue::Str("iteration_start")),
            ("iteration", TraceValue::Usize(iteration)),
            ("nfev", TraceValue::Usize(nfev)),
            ("njev", TraceValue::Usize(njev)),
            ("cost", TraceValue::F64(cost)),
            ("g_norm", TraceValue::F64(current_g_norm)),
            ("delta", TraceValue::F64(delta)),
            ("alpha", TraceValue::F64(alpha)),
            ("x", TraceValue::F64Slice(&x)),
            ("f", TraceValue::F64Slice(&f)),
            ("grad", TraceValue::F64Slice(&g)),
        ]);
        if current_g_norm < options.gtol {
            termination_status = Some(1);
        }

        if termination_status.is_some() || nfev == max_nfev {
            break current_g_norm;
        }

        let d = &scale;
        let mut g_h = vec![0.0; n];
        for i in 0..n {
            g_h[i] = d[i] * g[i];
        }

        let mut j_h = vec![0.0; mn];
        for i in 0..m {
            for j in 0..n {
                j_h[i * n + j] = j_mat[i * n + j] * d[j];
            }
        }
        #[cfg(feature = "trace")]
        trace.event(&[
            ("event", TraceValue::Str("svd_input")),
            ("iteration", TraceValue::Usize(iteration)),
            ("g_h", TraceValue::F64Slice(&g_h)),
            ("j_h", TraceValue::F64Slice(&j_h)),
        ]);

        let scaled_finite = all_finite(&g_h) && all_finite(&j_h);
        meet(
            !scaled_finite && all_finite(&g) && all_finite(&j_mat) && all_finite(d),
            OutOfRange::Step,
        );

        let (u, s, vt) = host
            .svd(&j_h, m, n)
            .map_err(|error| inside(&[&j_h], error.into()))?;
        validate_svd_output(&u, &s, &vt, m, n)?;
        #[cfg(feature = "trace")]
        trace.event(&[
            ("event", TraceValue::Str("svd_output")),
            ("iteration", TraceValue::Usize(iteration)),
            ("u", TraceValue::F64Slice(&u)),
            ("s", TraceValue::F64Slice(&s)),
            ("vt", TraceValue::F64Slice(&vt)),
        ]);
        let uf = u_transpose_dot_f_with_host(host, &u, &f, m, m.min(n))
            .map_err(|error| inside(&[&u, &f], error))?;
        #[cfg(feature = "trace")]
        trace.event(&[
            ("event", TraceValue::Str("uf")),
            ("iteration", TraceValue::Usize(iteration)),
            ("uf", TraceValue::F64Slice(&uf)),
        ]);

        let mut actual_reduction = -1.0;
        let mut x_new = x.clone();
        let mut f_new = Vec::new();
        let mut cost_new = cost;
        let mut delta_new;
        let mut rejected_overflow_steps = 0usize;

        while actual_reduction <= 0.0 && nfev < max_nfev {
            let (step_h, solved_alpha) = match solve_options.subproblem {
                TrustRegionSubproblem::SciPy => {
                    solve_lsq_trust_region_with_host(host, n, m, &uf, &s, &vt, delta, alpha)
                }
                TrustRegionSubproblem::MinpackLmpar => {
                    solve_lsq_trust_region_lmpar_with_host(host, n, m, &uf, &s, &vt, delta, alpha)
                }
            }
            .map_err(|error| inside(&[&u, &f, &s, &vt, &[delta, alpha]], error))?;
            alpha = solved_alpha;
            let predicted_reduction =
                -evaluate_quadratic_with_host(host, &j_h, &g_h, &step_h, m, n)
                    .map_err(|error| inside(&[&j_h, &g_h, &[delta]], error))?;
            #[cfg(feature = "trace")]
            trace.event(&[
                ("event", TraceValue::Str("trust_step")),
                ("iteration", TraceValue::Usize(iteration)),
                ("delta", TraceValue::F64(delta)),
                ("alpha", TraceValue::F64(alpha)),
                ("step_h", TraceValue::F64Slice(&step_h)),
                ("predicted_reduction", TraceValue::F64(predicted_reduction)),
            ]);

            let mut step = vec![0.0; n];
            for i in 0..n {
                step[i] = d[i] * step_h[i];
                x_new[i] = x[i] + step[i];
            }

            if use_lmpar && !all_finite(&x_new) {
                let step_h_norm = norm_with_host_overflow_safe(host, &step_h)?;
                let next_delta = 0.25 * step_h_norm;
                rejected_overflow_steps += 1;
                if !next_delta.is_finite()
                    || next_delta <= 0.0
                    || next_delta >= delta
                    || rejected_overflow_steps > 1075
                {
                    termination_status = Some(3);
                    break;
                }
                delta = next_delta;
                continue;
            }

            fun(&x_new, &mut f_new);
            nfev += 1;
            if f_new.len() != m {
                return Err(TrfError::InvalidResidualLength {
                    expected: m,
                    got: f_new.len(),
                });
            }
            #[cfg(feature = "trace")]
            trace.event(&[
                ("event", TraceValue::Str("trial_fun")),
                ("iteration", TraceValue::Usize(iteration)),
                ("nfev", TraceValue::Usize(nfev)),
                ("step", TraceValue::F64Slice(&step)),
                ("x_new", TraceValue::F64Slice(&x_new)),
                ("f_new", TraceValue::F64Slice(&f_new)),
            ]);

            let step_h_norm = if use_lmpar {
                norm_with_host_overflow_safe(host, &step_h)?
            } else {
                norm_with_host(host, &step_h)?
            };
            meet(step_h_norm.is_infinite(), OutOfRange::ParameterNorm);
            if !all_finite(&f_new) {
                delta = 0.25 * step_h_norm;
                #[cfg(feature = "trace")]
                trace.event(&[
                    ("event", TraceValue::Str("nonfinite_trial")),
                    ("iteration", TraceValue::Usize(iteration)),
                    ("step_h_norm", TraceValue::F64(step_h_norm)),
                    ("delta", TraceValue::F64(delta)),
                ]);
                if use_lmpar && (!delta.is_finite() || delta <= 0.0) {
                    termination_status = Some(3);
                    break;
                }
                continue;
            }

            cost_new = if robust {
                loss_function.trial_cost_with(&f_new, host)?
            } else {
                half_squared_norm(host, &f_new)?
            };
            meet(cost_new.is_infinite(), OutOfRange::StepCost);
            actual_reduction = cost - cost_new;
            let updated = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );
            delta_new = updated.0;
            let ratio = updated.1;
            #[cfg(feature = "trace")]
            trace.event(&[
                ("event", TraceValue::Str("trial_quality")),
                ("iteration", TraceValue::Usize(iteration)),
                ("cost", TraceValue::F64(cost)),
                ("cost_new", TraceValue::F64(cost_new)),
                ("actual_reduction", TraceValue::F64(actual_reduction)),
                ("predicted_reduction", TraceValue::F64(predicted_reduction)),
                ("step_h_norm", TraceValue::F64(step_h_norm)),
                ("delta_new", TraceValue::F64(delta_new)),
                ("ratio", TraceValue::F64(ratio)),
            ]);

            meet(all_finite(&step_h) && !all_finite(&step), OutOfRange::Step);
            let (step_norm, x_norm) = if use_lmpar {
                let s_norm = norm_with_host_overflow_safe(host, &step)?;
                let cur_x_norm = norm_with_host_overflow_safe(host, &x)?.min(f64::MAX);
                (s_norm, cur_x_norm)
            } else {
                (norm_with_host(host, &step)?, norm_with_host(host, &x)?)
            };
            meet(
                step_norm.is_infinite() || x_norm.is_infinite(),
                OutOfRange::ParameterNorm,
            );
            termination_status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                x_norm,
                ratio,
                options.ftol,
                options.xtol,
            );
            #[cfg(feature = "trace")]
            trace.event(&[
                ("event", TraceValue::Str("termination_check")),
                ("iteration", TraceValue::Usize(iteration)),
                ("step_norm", TraceValue::F64(step_norm)),
                ("x_norm", TraceValue::F64(x_norm)),
                ("status", TraceValue::I32(termination_status.unwrap_or(-1))),
            ]);
            if termination_status.is_some() {
                break;
            }

            if use_lmpar {
                if delta_new.is_infinite() && delta_new > 0.0 {
                    delta_new = f64::MAX;
                } else if !delta_new.is_finite() || delta_new <= 0.0 {
                    termination_status = Some(3);
                    break;
                }
            }
            alpha *= delta / delta_new;
            if use_lmpar {
                if alpha.is_nan() || alpha < 0.0 {
                    alpha = 0.0;
                } else if alpha.is_infinite() {
                    alpha = f64::MAX;
                }
            }
            delta = delta_new;
        }

        if actual_reduction > 0.0 {
            x = x_new;
            std::mem::swap(&mut f, &mut f_new);
            f_true = f.clone();
            cost = cost_new;

            eval_jacobian_source(
                &mut jac_source,
                fun,
                &x,
                &f,
                solve_options,
                &scale,
                &mut j_mat,
                &mut fd_scratch,
            )?;
            validate_jacobian_len(&j_mat, mn)?;
            njev += 1;
            // The solve got past a limit that left nothing behind.
            if cost.is_finite() && delta.is_finite() && alpha.is_finite() {
                limit.set(None);
            }
            // SciPy reweights the freshly evaluated (unscaled) Jacobian and
            // residual here, before the gradient and the jac-scale update.
            if robust {
                loss_function.linearize_with(&mut j_mat, &mut f, n, host)?;
            }
            g = compute_grad_with_host(host, &j_mat, &f, m, n)?;
            meet(
                !all_finite(&g) && all_finite(&j_mat) && all_finite(&f),
                OutOfRange::Gradient,
            );
            #[cfg(feature = "trace")]
            trace.event(&[
                ("event", TraceValue::Str("accepted_state")),
                ("iteration", TraceValue::Usize(iteration)),
                ("x", TraceValue::F64Slice(&x)),
                ("f", TraceValue::F64Slice(&f)),
                ("cost", TraceValue::F64(cost)),
                ("jac", TraceValue::F64Slice(&j_mat)),
                ("grad", TraceValue::F64Slice(&g)),
            ]);

            if jac_scale {
                let scaled = compute_jac_scale_with_layout(&j_mat, m, n, layout, Some(&scale_inv))?;
                scale = scaled.0;
                scale_inv = scaled.1;
            }
        }
        #[cfg(feature = "trace")]
        {
            iteration += 1;
        }
    };

    let status = termination_status.unwrap_or(0);
    // A cost above the binary64 range is reported as infinity.
    if cost.is_nan()
        || g_norm.is_nan()
        || ![&x, &f_true, &j_mat, &g].into_iter().all(|v| all_finite(v))
    {
        return Err(BackendError::Failed("non-finite least-squares report".to_string()).into());
    }
    #[cfg(feature = "trace")]
    trace.event(&[
        ("event", TraceValue::Str("final")),
        ("status", TraceValue::I32(status)),
        ("x", TraceValue::F64Slice(&x)),
        ("cost", TraceValue::F64(cost)),
        ("fun", TraceValue::F64Slice(&f_true)),
        ("jac", TraceValue::F64Slice(&j_mat)),
        ("grad", TraceValue::F64Slice(&g)),
        ("optimality", TraceValue::F64(g_norm)),
        ("nfev", TraceValue::Usize(nfev)),
        ("njev", TraceValue::Usize(njev)),
    ]);
    Ok(TrfResult {
        x,
        cost,
        fun: f_true,
        jac: j_mat,
        grad: g,
        optimality: g_norm,
        nfev,
        njev,
        status,
    })
}

/// Compute `J^T f` with netlib for a row-major `m`-by-`n` Jacobian.
///
/// # Errors
///
/// Returns [`TrfError::SizeOverflow`] if `m * n` overflows `usize`, or
/// [`TrfError::InvalidSliceLength`] if `jac.len() != m * n` or `f.len() != m`.
pub fn compute_grad(jac: &[f64], f: &[f64], m: usize, n: usize) -> Result<Vec<f64>, TrfError> {
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    check_len("jac", jac.len(), mn)?;
    check_len("f", f.len(), m)?;
    let gradient = compute_grad_with_host(&NetlibNumerics, jac, f, m, n)?;
    if !all_finite(&gradient) {
        return Err(BackendError::Failed("non-finite gradient".to_string()).into());
    }
    Ok(gradient)
}

fn compute_grad_unchecked(jac: &[f64], f: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut g = vec![0.0; n];
    for (col, value) in g.iter_mut().enumerate().take(n) {
        *value = ddot_column_like_blas(jac, f, m, n, col);
    }
    g
}

fn compute_grad_with_host(
    host: &dyn HostNumerics,
    jac: &[f64],
    f: &[f64],
    m: usize,
    n: usize,
) -> Result<Vec<f64>, TrfError> {
    let mut gradient = if let Some(out) = host.fortran_matvec(jac, m, n, f, true)? {
        if out.len() != n {
            return Err(TrfError::InvalidSvdOutput(format!(
                "BLAS transpose matvec returned length {}, expected {}",
                out.len(),
                n
            )));
        }
        out
    } else {
        compute_grad_unchecked(jac, f, m, n)
    };
    if !all_finite(&gradient) && all_finite(jac) && all_finite(f) {
        for (column, value) in gradient.iter_mut().enumerate() {
            if !value.is_finite() {
                *value = exact_dot(
                    jac.chunks_exact(n)
                        .map(|row| row[column])
                        .zip(f.iter().copied()),
                );
            }
        }
    }
    Ok(gradient)
}

/// Accumulate binary64 products exactly in units of 2^-2148 and return the
/// nearest binary64 to the sum, ties to even.
pub(crate) fn exact_dot(terms: impl Iterator<Item = (f64, f64)>) -> f64 {
    let sum = exact_dot_accumulator(terms);
    let magnitude = sum.magnitude();
    let discarded = magnitude.bits().saturating_sub(53).max(1074);
    let mut significand = u64::try_from(magnitude >> discarded as usize).unwrap();
    let halfway = discarded - 1;
    if magnitude.bit(halfway)
        && (significand & 1 != 0 || magnitude.trailing_zeros().is_some_and(|z| z < halfway))
    {
        significand += 1;
    }
    let value = libm::scalbn(significand as f64, discarded as i32 - 2148);
    if sum.sign() == num_bigint::Sign::Minus {
        -value
    } else {
        value
    }
}

/// Exact dot product in units of 2^-2148, with no binary64 exponent limit.
fn exact_dot_accumulator(terms: impl Iterator<Item = (f64, f64)>) -> num_bigint::BigInt {
    use num_bigint::BigInt;
    let parts = |value: f64| {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1 << 52) - 1);
        let significand = fraction | (u64::from(exponent != 0) << 52);
        let signed = if value.is_sign_negative() {
            -i128::from(significand)
        } else {
            i128::from(significand)
        };
        (signed, exponent.saturating_sub(1))
    };
    let mut sum = BigInt::ZERO;
    for (a, b) in terms {
        let (a, a_shift) = parts(a);
        let (b, b_shift) = parts(b);
        sum += BigInt::from(a * b) << (a_shift + b_shift);
    }
    sum
}

fn ddot_column_like_blas(jac: &[f64], f: &[f64], m: usize, n: usize, col: usize) -> f64 {
    let mut lane0 = 0.0;
    let mut lane1 = 0.0;
    let mut i = 0usize;
    while i + 4 <= m {
        lane0 = libm::fma(jac[i * n + col], f[i], lane0);
        lane1 = libm::fma(jac[(i + 1) * n + col], f[i + 1], lane1);
        lane0 = libm::fma(jac[(i + 2) * n + col], f[i + 2], lane0);
        lane1 = libm::fma(jac[(i + 3) * n + col], f[i + 3], lane1);
        i += 4;
    }

    let mut acc = lane0 + lane1;
    while i < m {
        acc = libm::fma(jac[i * n + col], f[i], acc);
        i += 1;
    }
    acc
}

/// Mirrors `common.compute_jac_scale` for a row-major NumPy Jacobian:
/// `scale_inv = sum(J**2, axis=0)**0.5`, with the previous norm as a lower
/// bound when supplied.
///
/// # Errors
///
/// Returns [`TrfError::SizeOverflow`] if `m * n` overflows `usize`, or
/// [`TrfError::InvalidSliceLength`] if `jac.len() != m * n` or, when supplied,
/// `scale_inv_old.len() != n`.
pub fn compute_jac_scale(
    jac: &[f64],
    m: usize,
    n: usize,
    scale_inv_old: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), TrfError> {
    compute_jac_scale_with_layout(jac, m, n, JacobianLayout::RowMajor, scale_inv_old)
}

/// [`compute_jac_scale`] for a NumPy Jacobian stored in `layout`. The
/// row-major `jac` buffer supplies the values. A contiguous column is summed
/// pairwise and a strided column row by row. A column whose sum of squares
/// overflows takes its norm from successive hypotenuses.
///
/// # Errors
///
/// As for [`compute_jac_scale`].
pub fn compute_jac_scale_with_layout(
    jac: &[f64],
    m: usize,
    n: usize,
    layout: JacobianLayout,
    scale_inv_old: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), TrfError> {
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    check_len("jac", jac.len(), mn)?;
    if let Some(old) = scale_inv_old {
        check_len("scale_inv_old", old.len(), n)?;
    }
    let contiguous = n == 1 || layout == JacobianLayout::ColumnMajor;
    let mut scale_inv = vec![0.0; n];
    for (j, slot) in scale_inv.iter_mut().enumerate().take(n) {
        let column = (0..m).map(|i| jac[i * n + j]);
        let sum = if contiguous {
            pairwise_sum(&column.map(|v| v * v).collect::<Vec<_>>())
        } else {
            column.fold(0.0, |sum, v| sum + v * v)
        };
        *slot = if sum.is_infinite() {
            (0..m).map(|i| jac[i * n + j]).fold(0.0, libm::hypot)
        } else {
            sum.sqrt()
        };
    }

    match scale_inv_old {
        None => {
            for value in &mut scale_inv {
                if *value == 0.0 {
                    *value = 1.0;
                }
            }
        }
        Some(old) => {
            for (value, &o) in scale_inv.iter_mut().zip(old.iter()) {
                *value = crate::portable::f64_max(*value, o);
            }
        }
    }

    let scale = scale_inv.iter().map(|&v| 1.0 / v).collect();
    Ok((scale, scale_inv))
}

/// Solve the dense trust-region subproblem from a thin SVD of the scaled
/// Jacobian, matching SciPy's `solve_lsq_trust_region` using pure-Rust
/// reductions (no injected BLAS).
///
/// It reproduces SciPy's two known subproblem defects bit for bit:
/// - When the Jacobian is rank-deficient or underdetermined (`m < n` or
///   `s[k - 1] <= f64::EPSILON * m * s[0]`), it skips testing the feasible
///   minimum-norm Gauss-Newton step and rescales `p` onto `delta`. On
///   `n = 2, m = 2, uf = [-1e-3, 0], s = [1, 0], vt = I, delta = 1`, it returns
///   `p = [1, 0]` and `alpha = -0.9990000000000009` (model value `+0.499`,
///   residual cost `0.4990005` vs `5e-7` at `p = 0`), instead of the feasible
///   minimum-norm step `p = [1e-3, 0], alpha = 0`.
/// - It checks `|phi| < 0.01 * delta` *after* updating `alpha`, so `p` can be
///   built from an untested negative `alpha`. On `n = 2, m = 2, uf = [100, 1],
///   s = [100, 1], vt = I, delta = sqrt(2)*(1 - 1e-8)`, it returns
///   `alpha = -3.760082058499106e-5` (exact `~1.9998e-8`) and shifts `p` by
///   `~1.9e-5`.
///
/// The solver selects it with [`TrustRegionSubproblem::SciPy`]. Its default is
/// [`solve_lsq_trust_region_lmpar`], the safeguarded Moré (1977) / MINPACK
/// `lmpar` step, which has neither defect.
///
/// # Errors
///
/// Returns [`TrfError::EmptyParameters`] if `n == 0`, [`TrfError::SizeOverflow`]
/// if `n * n` overflows `usize`, or [`TrfError::InvalidSliceLength`] if
/// `uf.len() != n`, `s.len() != n`, or `vt.len() != n * n`.
pub fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    vt: &[f64],
    delta: f64,
    initial_alpha: f64,
) -> Result<(Vec<f64>, f64), TrfError> {
    if n == 0 {
        return Err(TrfError::EmptyParameters);
    }
    let nn = n.checked_mul(n).ok_or(TrfError::SizeOverflow { m: n, n })?;
    check_len("uf", uf.len(), n)?;
    check_len("s", s.len(), n)?;
    check_len("vt", vt.len(), nn)?;
    solve_lsq_trust_region_impl(None, n, m, uf, s, vt, delta, initial_alpha)
}

/// Solve the dense trust-region subproblem from a thin SVD of the scaled
/// Jacobian using Moré (1977) / MINPACK `lmpar` safeguarding.
///
/// Accepts both overdetermined (`m >= n`) and underdetermined (`m < n`) thin
/// SVDs with `k = min(m, n)`, `uf.len() == k`, `s.len() == k`, and
/// `vt.len() == k * n`.
///
/// Guarantees a finite step `p` with `||p||_2 <= delta`, finite `alpha >= 0`,
/// and quadratic model value `q(p) <= 0 = q(0)`, evaluated in binary64 without
/// overflow or underflow. The exact value can be above zero by the rounding of
/// that evaluation.
///
/// # Errors
///
/// Returns [`TrfError::EmptyParameters`] if `n == 0`,
/// [`TrfError::EmptyResidual`] if `m == 0`, [`TrfError::SizeOverflow`] if
/// `k * n` overflows `usize`, [`TrfError::InvalidSliceLength`] on mismatched
/// slice lengths, or [`TrfError::Backend`] if `delta` is not finite and
/// positive, or if `uf`, `s`, or `vt` contains non-finite values or negative
/// singular values.
pub fn solve_lsq_trust_region_lmpar(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    vt: &[f64],
    delta: f64,
    initial_alpha: f64,
) -> Result<(Vec<f64>, f64), TrfError> {
    if n == 0 {
        return Err(TrfError::EmptyParameters);
    }
    if m == 0 {
        return Err(TrfError::EmptyResidual);
    }
    let k = m.min(n);
    let kn = k.checked_mul(n).ok_or(TrfError::SizeOverflow { m: k, n })?;
    check_len("uf", uf.len(), k)?;
    check_len("s", s.len(), k)?;
    check_len("vt", vt.len(), kn)?;
    solve_lsq_trust_region_lmpar_impl(None, n, m, uf, s, vt, delta, initial_alpha)
}

#[allow(clippy::too_many_arguments)]
fn solve_lsq_trust_region_lmpar_with_host(
    host: &dyn HostNumerics,
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    vt: &[f64],
    delta: f64,
    initial_alpha: f64,
) -> Result<(Vec<f64>, f64), TrfError> {
    solve_lsq_trust_region_lmpar_impl(Some(host), n, m, uf, s, vt, delta, initial_alpha)
}

fn hypot_norm(values: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in values {
        let a = v.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || max_abs.is_infinite() {
        return max_abs;
    }
    let (_, exp) = libm::frexp(max_abs);
    let mut acc = 0.0_f64;
    for &v in values {
        let scaled = libm::scalbn(v, -exp);
        acc += scaled * scaled;
    }
    libm::scalbn(acc.sqrt(), exp)
}

fn norm_with_host_overflow_safe(host: &dyn HostNumerics, x: &[f64]) -> Result<f64, TrfError> {
    let norm = norm_with_host(host, x)?;
    if norm.is_finite() {
        Ok(norm)
    } else if all_finite(x) {
        Ok(hypot_norm(x))
    } else {
        Err(BackendError::Failed("non-finite norm operand".to_string()).into())
    }
}

/// Compute `sqrt(||s * uf||_2 / delta)` without intermediate overflow or underflow.
fn scaled_gnorm_over_delta_sqrt(s: &[f64], uf: &[f64], delta: f64) -> f64 {
    let mut max_exp = i32::MIN;
    let mut terms = Vec::with_capacity(s.len());
    for (&si, &ufi) in s.iter().zip(uf.iter()) {
        if si == 0.0 || ufi == 0.0 {
            continue;
        }
        let (ms, es) = libm::frexp(si.abs());
        let (mu, eu) = libm::frexp(ufi.abs());
        let e = es + eu;
        if e > max_exp {
            max_exp = e;
        }
        terms.push((ms * mu, e));
    }
    if terms.is_empty() {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for &(prod, e) in &terms {
        let shift = e - max_exp;
        if shift >= -1100 {
            let v = libm::scalbn(prod, shift);
            acc += v * v;
        }
    }
    let (md, ed) = libm::frexp(delta);
    let mut ratio_m = acc.sqrt() / md;
    let mut ratio_e = max_exp - ed;
    if ratio_e & 1 != 0 {
        ratio_m *= 2.0;
        ratio_e -= 1;
    }
    libm::scalbn(ratio_m.sqrt(), ratio_e / 2)
}

/// Scaled Cauchy steepest-descent step `p = -tau * V (s * uf) / ||s * uf||_2`
/// with `tau = min(delta, ||g||^3 / ||J g||^2)` computed in split exponent form
/// without overflow, guaranteeing `||p||_2 <= delta` and `q(p) <= 0`.
fn scaled_cauchy_step(
    host: Option<&dyn HostNumerics>,
    s: &[f64],
    uf: &[f64],
    vt: &[f64],
    n: usize,
    delta: f64,
) -> Result<Vec<f64>, TrfError> {
    let k = s.len();
    let mut max_g_exp = i32::MIN;
    let mut max_jg_exp = i32::MIN;
    let mut g_parts = Vec::with_capacity(k);
    let mut jg_parts = Vec::with_capacity(k);
    for (&si, &ufi) in s.iter().zip(uf.iter()) {
        if si == 0.0 || ufi == 0.0 {
            g_parts.push((0.0, 0));
            jg_parts.push((0.0, 0));
        } else {
            let (ms, es) = libm::frexp(si);
            let (mu, eu) = libm::frexp(ufi);
            let eg = es + eu;
            let ejg = 2 * es + eu;
            max_g_exp = max_g_exp.max(eg);
            max_jg_exp = max_jg_exp.max(ejg);
            g_parts.push((ms * mu, eg));
            jg_parts.push((ms * ms * mu, ejg));
        }
    }
    if max_g_exp == i32::MIN {
        return Ok(vec![0.0; n]);
    }
    let mut scaled_suf = vec![0.0; k];
    for (slot, &(prod, e)) in scaled_suf.iter_mut().zip(g_parts.iter()) {
        if prod != 0.0 {
            let shift = e - max_g_exp;
            if shift >= -1100 {
                *slot = libm::scalbn(prod, shift);
            }
        }
    }
    let g_norm_m = hypot_norm(&scaled_suf);
    if g_norm_m == 0.0 || !g_norm_m.is_finite() {
        return Ok(vec![0.0; n]);
    }
    let mut scaled_jg = vec![0.0; k];
    for (slot, &(prod, e)) in scaled_jg.iter_mut().zip(jg_parts.iter()) {
        if prod != 0.0 {
            let shift = e - max_jg_exp;
            if shift >= -1100 {
                *slot = libm::scalbn(prod, shift);
            }
        }
    }
    let jg_norm_m = hypot_norm(&scaled_jg);
    // ||g||^3 / ||J g||^2 = (g_norm_m^3 / jg_norm_m^2) * 2^(3*max_g_exp - 2*max_jg_exp)
    let tau = if jg_norm_m > 0.0 && jg_norm_m.is_finite() {
        let cauchy_m = (g_norm_m * g_norm_m * g_norm_m) / (jg_norm_m * jg_norm_m);
        let cauchy_e = 3 * max_g_exp - 2 * max_jg_exp;
        let cauchy = libm::scalbn(cauchy_m, cauchy_e);
        if cauchy.is_finite() && cauchy >= 0.0 {
            delta.min(cauchy)
        } else {
            delta
        }
    } else {
        delta
    };
    if tau == 0.0 {
        return Ok(vec![0.0; n]);
    }
    for value in &mut scaled_suf {
        *value = (*value / g_norm_m) * tau;
    }
    let mut p = neg_v_dot_maybe(host, &scaled_suf, vt, n)?;
    let p_norm = hypot_norm(&p);
    if p_norm > delta && p_norm.is_finite() {
        let factor = delta / p_norm;
        for value in &mut p {
            *value *= factor;
        }
    }
    Ok(p)
}

/// Compute `rhs_i = (s_i * uf_i) / (s_i^2 + lam^2)` and
/// `lam_over_d_i = lam / sqrt(s_i^2 + lam^2)` without intermediate overflow
/// or underflow when `hypot(s_i, lam)` exceeds `f64::MAX` or approaches
/// subnormal range.
fn lmpar_rhs_entry(si: f64, ufi: f64, lam: f64) -> (f64, f64) {
    if si == 0.0 {
        return (0.0, 1.0);
    }
    let m = si.max(lam);
    let (_, em) = libm::frexp(m);
    let s_hat = libm::scalbn(si, -em);
    let l_hat = libm::scalbn(lam, -em);
    let d_sq_hat = s_hat * s_hat + l_hat * l_hat;
    let d_hat = d_sq_hat.sqrt();

    let rhs = if ufi == 0.0 {
        0.0
    } else {
        let (ms, es) = libm::frexp(si);
        let (mu, eu) = libm::frexp(ufi);
        libm::scalbn((ms * mu) / d_sq_hat, es + eu - 2 * em)
    };

    let (ml, el) = libm::frexp(lam);
    let lam_over_d = libm::scalbn(ml / d_hat, el - em);
    (rhs, lam_over_d)
}

fn normalize_scaled(mantissa: f64, exp: i32) -> (f64, i32) {
    let (m, e) = libm::frexp(mantissa);
    (m, exp + e)
}

fn scaled_lt(a: (f64, i32), b: (f64, i32)) -> bool {
    a.1 < b.1 || (a.1 == b.1 && a.0 < b.0)
}

/// Check whether the maximum possible quadratic model reduction from dropped
/// positive singular values (`0 < s[i] <= threshold`) inside the trust ball
/// `||p||_2 <= delta` is negligible relative to the reduction
/// `0.5 * sum uf[i]^2` actually achieved by the truncated Gauss-Newton step
/// `rhs_gn`.
fn dropped_reduction_is_negligible(
    s: &[f64],
    uf: &[f64],
    rhs_gn: &[f64],
    threshold: f64,
    delta: f64,
) -> bool {
    const REL_TOL: f64 = 1e-8;

    let mut max_drop_u_exp = i32::MIN;
    let mut max_drop_g_exp = i32::MIN;
    for (&si, &ufi) in s.iter().zip(uf.iter()) {
        if si > 0.0 && si <= threshold && ufi != 0.0 {
            let (_, es) = libm::frexp(si);
            let (_, eu) = libm::frexp(ufi.abs());
            max_drop_u_exp = max_drop_u_exp.max(eu);
            max_drop_g_exp = max_drop_g_exp.max(es + eu);
        }
    }
    if max_drop_u_exp == i32::MIN {
        return true;
    }

    let mut max_kept_u_exp = i32::MIN;
    for ((&si, &ufi), &ri) in s.iter().zip(uf.iter()).zip(rhs_gn.iter()) {
        if si > threshold && ri != 0.0 && ufi != 0.0 {
            let (_, eu) = libm::frexp(ufi.abs());
            max_kept_u_exp = max_kept_u_exp.max(eu);
        }
    }
    if max_kept_u_exp == i32::MIN {
        return false;
    }
    let mut kept_acc = 0.0_f64;
    for ((&si, &ufi), &ri) in s.iter().zip(uf.iter()).zip(rhs_gn.iter()) {
        if si > threshold && ri != 0.0 && ufi != 0.0 {
            let (mu, eu) = libm::frexp(ufi.abs());
            let shift = eu - max_kept_u_exp;
            if shift >= -1100 {
                let v = libm::scalbn(mu, shift);
                kept_acc += v * v;
            }
        }
    }
    let r_kept = normalize_scaled(0.5 * kept_acc, 2 * max_kept_u_exp);

    let mut drop_u_acc = 0.0_f64;
    let mut drop_g_acc = 0.0_f64;
    for (&si, &ufi) in s.iter().zip(uf.iter()) {
        if si > 0.0 && si <= threshold && ufi != 0.0 {
            let (ms, es) = libm::frexp(si);
            let (mu, eu) = libm::frexp(ufi.abs());
            let shift_u = eu - max_drop_u_exp;
            if shift_u >= -1100 {
                let vu = libm::scalbn(mu, shift_u);
                drop_u_acc += vu * vu;
            }
            let shift_g = (es + eu) - max_drop_g_exp;
            if shift_g >= -1100 {
                let vg = libm::scalbn(ms * mu, shift_g);
                drop_g_acc += vg * vg;
            }
        }
    }
    let r_drop_quad = normalize_scaled(0.5 * drop_u_acc, 2 * max_drop_u_exp);
    let (md, ed) = libm::frexp(delta);
    let r_drop_lin = normalize_scaled(md * drop_g_acc.sqrt(), ed + max_drop_g_exp);
    let r_drop = if scaled_lt(r_drop_quad, r_drop_lin) {
        r_drop_quad
    } else {
        r_drop_lin
    };

    let exp_diff = r_drop.1 - r_kept.1;
    if exp_diff > -20 {
        false
    } else if exp_diff < -35 {
        true
    } else {
        libm::scalbn(r_drop.0 / r_kept.0, exp_diff) <= REL_TOL
    }
}

#[derive(Clone, Copy)]
struct SvdQuadratic {
    quad: f64,
    lin: f64,
    q_exp: i32,
}

impl SvdQuadratic {
    fn is_non_positive(&self) -> bool {
        self.quad + self.lin <= 0.0
    }

    fn is_strictly_better_than(&self, other: &Self) -> bool {
        let q1 = self.quad + self.lin;
        let q2 = other.quad + other.lin;
        if q1 == 0.0 {
            return q2 > 0.0;
        }
        if q2 == 0.0 {
            return q1 < 0.0;
        }
        if q1 < 0.0 && q2 > 0.0 {
            return true;
        }
        if q1 > 0.0 && q2 < 0.0 {
            return false;
        }
        let (m1, e1) = normalize_scaled(q1.abs(), self.q_exp);
        let (m2, e2) = normalize_scaled(q2.abs(), other.q_exp);
        if q1 < 0.0 {
            scaled_lt((m2, e2), (m1, e1))
        } else {
            scaled_lt((m1, e1), (m2, e2))
        }
    }
}

/// Evaluate the quadratic model `q(p) = 0.5 ||S V^T p||^2 + (S uf)^T (V^T p)`
/// in binary64 without intermediate overflow or underflow.
fn svd_quadratic_eval(s: &[f64], uf: &[f64], vt: &[f64], p: &[f64], n: usize) -> SvdQuadratic {
    let k = s.len();
    let p_max = p.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    if p_max == 0.0 || !p_max.is_finite() {
        return SvdQuadratic {
            quad: 0.0,
            lin: 0.0,
            q_exp: 0,
        };
    }
    let (_, ep) = libm::frexp(p_max);
    let p_scaled: Vec<f64> = p.iter().take(n).map(|&v| libm::scalbn(v, -ep)).collect();
    let y_scaled: Vec<f64> = vt
        .chunks_exact(n)
        .take(k)
        .map(|row| row.iter().zip(&p_scaled).map(|(&a, &b)| a * b).sum())
        .collect();

    let mut max_q_exp = i32::MIN;
    for ((&si, &yi), &ufi) in s.iter().zip(&y_scaled).zip(uf) {
        if si != 0.0 && yi != 0.0 {
            let (_, es) = libm::frexp(si.abs());
            let (_, ey) = libm::frexp(yi.abs());
            let e_sy = es + ey + ep;
            max_q_exp = max_q_exp.max(2 * e_sy);
            if ufi != 0.0 {
                let (_, eu) = libm::frexp(ufi.abs());
                max_q_exp = max_q_exp.max(e_sy + eu);
            }
        }
    }
    if max_q_exp == i32::MIN {
        return SvdQuadratic {
            quad: 0.0,
            lin: 0.0,
            q_exp: 0,
        };
    }

    let mut quad = 0.0;
    let mut lin = 0.0;
    for ((&si, &yi), &ufi) in s.iter().zip(&y_scaled).zip(uf) {
        if si == 0.0 || yi == 0.0 {
            continue;
        }
        let (ms, es) = libm::frexp(si);
        let (my, ey) = libm::frexp(yi);
        let e_sy = es + ey + ep;
        let m_sy = ms * my;
        let shift_q = 2 * e_sy - max_q_exp;
        if shift_q >= -1100 {
            quad += 0.5 * libm::scalbn(m_sy * m_sy, shift_q);
        }
        if ufi != 0.0 {
            let (mu, eu) = libm::frexp(ufi);
            let shift_l = (e_sy + eu) - max_q_exp;
            if shift_l >= -1100 {
                lin += libm::scalbn(m_sy * mu, shift_l);
            }
        }
    }
    SvdQuadratic {
        quad,
        lin,
        q_exp: max_q_exp,
    }
}

/// If `p` worsens the quadratic model (`q(p) > 0`) due to finite-precision
/// orthogonality leakage in `V^T p` under extreme ill-conditioning, line-search
/// along `p` (`c* = min(1, -lin / (2 * quad))`) to restore `q(c p) <= 0`.
fn line_search_if_ascent(
    s: &[f64],
    uf: &[f64],
    vt: &[f64],
    mut p: Vec<f64>,
    n: usize,
) -> (Vec<f64>, SvdQuadratic) {
    let q = svd_quadratic_eval(s, uf, vt, &p, n);
    if q.is_non_positive() {
        return (p, q);
    }
    if q.lin < 0.0 && q.quad > 0.0 {
        let c = (-q.lin / (2.0 * q.quad)).clamp(0.0, 1.0);
        if c > 0.0 && c < 1.0 {
            for value in &mut p {
                *value *= c;
            }
            let q_ls = svd_quadratic_eval(s, uf, vt, &p, n);
            if q_ls.is_strictly_better_than(&q) {
                return (p, q_ls);
            }
        }
    }
    (p, q)
}

fn safeguard_lambda(lambda_lower: f64, lambda_upper: f64) -> f64 {
    let geo = lambda_lower.sqrt() * lambda_upper.sqrt();
    let mut cand = if lambda_lower == 0.0 {
        (0.001_f64.sqrt() * lambda_upper).max(geo)
    } else {
        geo
    };
    if !(cand > lambda_lower && cand < lambda_upper) && lambda_upper > lambda_lower {
        cand = lambda_lower + 0.5 * (lambda_upper - lambda_lower);
    }
    if cand <= 0.0 || !cand.is_finite() {
        if lambda_upper > 0.0 && lambda_upper.is_finite() {
            lambda_upper
        } else {
            f64::MIN_POSITIVE
        }
    } else {
        cand
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_lsq_trust_region_lmpar_impl(
    host: Option<&dyn HostNumerics>,
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    vt: &[f64],
    delta: f64,
    initial_alpha: f64,
) -> Result<(Vec<f64>, f64), TrfError> {
    if !(delta.is_finite() && delta > 0.0) {
        return Err(
            BackendError::Failed("trust radius must be finite and positive".to_string()).into(),
        );
    }
    if !all_finite(uf) || !all_finite(s) || !all_finite(vt) || s.iter().any(|&v| v < 0.0) {
        return Err(BackendError::Failed("non-finite or negative SVD input".to_string()).into());
    }
    let k = s.len();
    let s_max = s.iter().copied().fold(0.0_f64, f64::max);
    if k == 0 || s_max == 0.0 {
        return Ok((vec![0.0; n], 0.0));
    }

    let threshold = EPS * (m.max(n) as f64) * s_max;
    let mut rhs_gn = vec![0.0; k];
    let mut has_dropped_nonzero = false;
    for i in 0..k {
        if s[i] > threshold {
            rhs_gn[i] = uf[i] / s[i];
        } else if s[i] > 0.0 {
            has_dropped_nonzero = true;
        }
    }
    let mut p_gn_norm = f64::INFINITY;
    let mut best_feasible_gn: Option<(Vec<f64>, SvdQuadratic)> = None;
    if all_finite(&rhs_gn) {
        let p_gn = neg_v_dot_maybe(host, &rhs_gn, vt, n)?;
        if all_finite(&p_gn) {
            p_gn_norm = hypot_norm(&p_gn);
            if p_gn_norm.is_finite() && p_gn_norm <= delta {
                let q_gn = svd_quadratic_eval(s, uf, vt, &p_gn, n);
                if q_gn.is_non_positive() {
                    if dropped_reduction_is_negligible(s, uf, &rhs_gn, threshold, delta) {
                        return Ok((p_gn, 0.0));
                    }
                    best_feasible_gn = Some((p_gn, q_gn));
                }
            }
        }
    }

    if has_dropped_nonzero {
        let rhs_full: Vec<f64> = s
            .iter()
            .zip(uf)
            .map(|(&si, &ufi)| if si > 0.0 { ufi / si } else { 0.0 })
            .collect();
        if all_finite(&rhs_full) {
            let p_full = neg_v_dot_maybe(host, &rhs_full, vt, n)?;
            if all_finite(&p_full) {
                let p_full_norm = hypot_norm(&p_full);
                if p_full_norm.is_finite() && p_full_norm <= delta {
                    let q_full = svd_quadratic_eval(s, uf, vt, &p_full, n);
                    if q_full.is_non_positive()
                        && best_feasible_gn
                            .as_ref()
                            .is_none_or(|(_, q_gn)| q_full.is_strictly_better_than(q_gn))
                    {
                        return Ok((p_full, 0.0));
                    }
                }
            }
        }
    }

    let mut lambda_upper = scaled_gnorm_over_delta_sqrt(s, uf, delta);
    if lambda_upper == 0.0 {
        return Ok((vec![0.0; n], 0.0));
    }
    if !lambda_upper.is_finite() {
        let p = scaled_cauchy_step(host, s, uf, vt, n, delta)?;
        let (mut best_step, mut best_q) = line_search_if_ascent(s, uf, vt, p, n);
        let mut alpha = f64::MAX;
        if let Some((p_gn, q_gn)) = best_feasible_gn {
            if q_gn.is_strictly_better_than(&best_q) {
                best_step = p_gn;
                best_q = q_gn;
                alpha = 0.0;
            }
        }
        if !best_q.is_non_positive() {
            best_step = vec![0.0; n];
            alpha = 0.0;
        }
        return Ok((best_step, alpha));
    }

    let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
    let full_rank = m >= n && k == n && s_min > threshold;
    let mut lambda_lower =
        if full_rank && all_finite(&rhs_gn) && p_gn_norm.is_finite() && p_gn_norm > delta {
            let (_, es_max) = libm::frexp(s_max);
            let mut wa1 = vec![0.0; k];
            for i in 0..k {
                let s_scaled = libm::scalbn(s[i], -es_max);
                wa1[i] = (rhs_gn[i] / p_gn_norm) / s_scaled;
            }
            let wa1_norm = hypot_norm(&wa1);
            let ratio = (p_gn_norm - delta) / delta;
            if wa1_norm > 0.0 && wa1_norm.is_finite() && ratio.is_finite() {
                let lb = libm::scalbn(ratio.sqrt() / wa1_norm, es_max);
                if lb.is_finite() {
                    lb.min(lambda_upper)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };

    // MINPACK `lmpar` initialization: clamp `initial_alpha` into `[parl, paru]`
    // (so full-rank problems with `initial_alpha = 0` start at the tight lower
    // bound `parl` rather than jumping to `sqrt(parl * paru)`). Only when the
    // clamped value is still zero (rank-deficient with `parl == 0`) seed a
    // positive value inside `(0, paru]`.
    let mut lam = if initial_alpha.is_finite() && initial_alpha > 0.0 {
        initial_alpha.sqrt()
    } else {
        0.0
    };
    lam = lam.clamp(lambda_lower, lambda_upper);
    if lam == 0.0 {
        lam = safeguard_lambda(lambda_lower, lambda_upper);
    }

    const MAX_IT: usize = 20;
    let mut best_p: Option<Vec<f64>> = None;
    let mut best_lam = lam;
    let mut rhs = vec![0.0; k];
    let mut lam_over_ds = vec![0.0; k];
    let mut w = vec![0.0; k];

    for it in 0..MAX_IT {
        if lam <= 0.0 || lam < lambda_lower || lam > lambda_upper {
            lam = safeguard_lambda(lambda_lower, lambda_upper);
        }

        for i in 0..k {
            let (entry, lam_over_d) = lmpar_rhs_entry(s[i], uf[i], lam);
            rhs[i] = entry;
            lam_over_ds[i] = lam_over_d;
        }
        if !all_finite(&rhs) {
            // `lam` is too small and `||p(lam)||` overflowed: raise `lambda_lower`.
            lambda_lower = lambda_lower.max(lam);
            lam = safeguard_lambda(lambda_lower, lambda_upper);
            continue;
        }
        let p = neg_v_dot_maybe(host, &rhs, vt, n)?;
        let p_norm = hypot_norm(&p);
        if !all_finite(&p) || !p_norm.is_finite() {
            lambda_lower = lambda_lower.max(lam);
            lam = safeguard_lambda(lambda_lower, lambda_upper);
            continue;
        }
        let phi = p_norm - delta;
        best_p = Some(p);
        best_lam = lam;

        // Evaluate stopping condition BEFORE applying the Newton update so the
        // returned step and damping parameter are always the tested values.
        if phi.abs() <= 0.01 * delta || it == MAX_IT - 1 {
            break;
        }
        if lambda_upper - lambda_lower <= 4.0 * EPS * lambda_upper {
            break;
        }

        if phi < 0.0 {
            lambda_upper = lambda_upper.min(lam);
        } else {
            lambda_lower = lambda_lower.max(lam);
        }

        if p_norm == 0.0 || !p_norm.is_finite() {
            lam = safeguard_lambda(lambda_lower, lambda_upper);
            continue;
        }

        for i in 0..k {
            w[i] = (rhs[i] / p_norm) * lam_over_ds[i];
        }
        let w_norm = hypot_norm(&w);
        if w_norm == 0.0 || !w_norm.is_finite() {
            lam = safeguard_lambda(lambda_lower, lambda_upper);
            continue;
        }

        let rel_step = (phi / delta) / (w_norm * w_norm);
        let factor = 1.0 + rel_step;
        let mut lam_next = if factor > 0.0 && factor.is_finite() {
            lam * factor.sqrt()
        } else {
            lambda_lower
        };

        if lam_next >= lambda_upper && lam < lambda_upper {
            lam_next = lambda_upper;
        } else if !(lam_next > lambda_lower && lam_next < lambda_upper)
            && lambda_upper > lambda_lower
        {
            lam_next = safeguard_lambda(lambda_lower, lambda_upper);
        } else if lam_next == lam {
            lam_next = lambda_lower + 0.5 * (lambda_upper - lambda_lower);
        }
        lam = lam_next;
    }

    let (mut p, mut alpha) = match best_p {
        Some(p) => (p, (best_lam * best_lam).min(f64::MAX)),
        None => (scaled_cauchy_step(host, s, uf, vt, n, delta)?, f64::MAX),
    };
    let p_norm = hypot_norm(&p);
    // Scale down only when `||p|| > delta` (a factor in (0, 1) preserves
    // `q(c p) <= 0 = q(0)`). Never upscale a step inside the trust ball.
    if p_norm > delta && p_norm.is_finite() {
        let factor = delta / p_norm;
        for value in &mut p {
            *value *= factor;
        }
    }

    // Guard against finite-precision orthogonality leakage in `V^T p` under
    // extreme ill-conditioning (condition number > 1 / EPS with huge `delta`):
    // ensure the returned step achieves `q(p) <= 0` and never trails a feasible
    // truncated Gauss-Newton step.
    let (mut best_step, mut best_q) = line_search_if_ascent(s, uf, vt, p, n);
    if let Some((p_gn, q_gn)) = best_feasible_gn {
        if q_gn.is_strictly_better_than(&best_q) {
            best_step = p_gn;
            best_q = q_gn;
            alpha = 0.0;
        }
    }
    if !best_q.is_non_positive() {
        let p_c = scaled_cauchy_step(host, s, uf, vt, n, delta)?;
        let (p_c, q_c) = line_search_if_ascent(s, uf, vt, p_c, n);
        if q_c.is_non_positive() {
            best_step = p_c;
        } else {
            best_step = vec![0.0; n];
            alpha = 0.0;
        }
    }
    Ok((best_step, alpha))
}

#[allow(clippy::too_many_arguments)]
fn solve_lsq_trust_region_with_host(
    host: &dyn HostNumerics,
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    vt: &[f64],
    delta: f64,
    initial_alpha: f64,
) -> Result<(Vec<f64>, f64), TrfError> {
    solve_lsq_trust_region_impl(Some(host), n, m, uf, s, vt, delta, initial_alpha)
}

#[allow(clippy::too_many_arguments)]
fn solve_lsq_trust_region_impl(
    host: Option<&dyn HostNumerics>,
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    vt: &[f64],
    delta: f64,
    initial_alpha: f64,
) -> Result<(Vec<f64>, f64), TrfError> {
    let k = s.len();
    let mut suf = vec![0.0; k];
    for i in 0..k {
        suf[i] = s[i] * uf[i];
    }

    let threshold = EPS * m as f64 * s[0];
    let full_rank = m >= n && s[k - 1] > threshold;

    if full_rank {
        let mut rhs = vec![0.0; n];
        for i in 0..n {
            rhs[i] = uf[i] / s[i];
        }
        let p = neg_v_dot_maybe(host, &rhs, vt, n)?;
        if norm_maybe(host, &p)? <= delta {
            return Ok((p, 0.0));
        }
    }

    let mut alpha_upper = norm_maybe(host, &suf)? / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(host, 0.0, &suf, s, delta, k)?;
        -phi / phi_prime
    } else {
        0.0
    };

    // SciPy seeds (and re-seeds) alpha with `(alpha_lower * alpha_upper) ** 0.5`
    // over NumPy scalars, which is the platform C `pow` and does not enter the
    // array ufunc's stride-0 table. The expression is mathematically a square
    // root, so the crate's own default stays `sqrt`; a host backend can supply
    // the exact scalar-power result its runtime produces instead.
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        (0.001 * alpha_upper).max(alpha_seed(host, alpha_lower, alpha_upper)?)
    } else {
        initial_alpha
    };
    let mut it = 0usize;
    while it < 10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max(alpha_seed(host, alpha_lower, alpha_upper)?);
        }

        let (phi, phi_prime) = phi_and_derivative(host, alpha, &suf, s, delta, k)?;
        if phi < 0.0 {
            alpha_upper = alpha;
        }

        let ratio = phi / phi_prime;
        alpha_lower = crate::portable::f64_max(alpha_lower, alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;

        if phi.abs() < 0.01 * delta {
            break;
        }
        it += 1;
    }

    let mut rhs = vec![0.0; k];
    for i in 0..k {
        rhs[i] = suf[i] / (s[i] * s[i] + alpha);
    }
    let mut p = neg_v_dot_maybe(host, &rhs, vt, n)?;
    let scale = delta / norm_maybe(host, &p)?;
    for value in &mut p {
        *value *= scale;
    }
    Ok((p, alpha))
}

/// Mirrors `common.evaluate_quadratic` (1-D step): `0.5 * (Js).(Js) + s.g`,
/// where `Js = J.dot(s)`.
///
/// # Errors
///
/// Returns [`TrfError::SizeOverflow`] if `m * n` overflows `usize`, or
/// [`TrfError::InvalidSliceLength`] if `jac.len() != m * n`, `g.len() != n`, or
/// `step.len() != n`.
pub fn evaluate_quadratic(
    jac: &[f64],
    g: &[f64],
    step: &[f64],
    m: usize,
    n: usize,
) -> Result<f64, TrfError> {
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    check_len("jac", jac.len(), mn)?;
    check_len("g", g.len(), n)?;
    check_len("step", step.len(), n)?;
    let mut q = 0.0;
    for i in 0..m {
        let row = i * n;
        let mut js = 0.0;
        for k in 0..n {
            js += jac[row + k] * step[k];
        }
        q += js * js;
    }
    let mut l = 0.0;
    for k in 0..n {
        l += step[k] * g[k];
    }
    Ok(0.5 * q + l)
}

fn evaluate_quadratic_with_host(
    host: &dyn HostNumerics,
    jac: &[f64],
    g: &[f64],
    step: &[f64],
    m: usize,
    n: usize,
) -> Result<f64, TrfError> {
    let js = match host.fortran_matvec(jac, m, n, step, false)? {
        Some(out) => {
            if out.len() != m {
                return Err(TrfError::InvalidSvdOutput(format!(
                    "BLAS matvec returned length {}, expected {}",
                    out.len(),
                    m
                )));
            }
            out
        }
        None => {
            let mut out = vec![0.0; m];
            for (i, value) in out.iter_mut().enumerate().take(m) {
                let row = i * n;
                let mut acc = 0.0;
                for k in 0..n {
                    acc += jac[row + k] * step[k];
                }
                *value = acc;
            }
            out
        }
    };

    let q = dot_with_host(host, &js, &js)?;
    let l = dot_with_host(host, step, g)?;
    Ok(0.5 * q + l)
}

pub fn update_tr_radius(
    mut delta: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == 0.0 && actual_reduction == 0.0 {
        1.0
    } else {
        0.0
    };

    if ratio < 0.25 {
        delta = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        delta *= 2.0;
    }

    (delta, ratio)
}

pub fn check_termination(
    d_f: f64,
    f_cost: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<i32> {
    let ftol_satisfied = d_f < ftol * f_cost && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);

    if ftol_satisfied && xtol_satisfied {
        Some(4)
    } else if ftol_satisfied {
        Some(2)
    } else if xtol_satisfied {
        Some(3)
    } else {
        None
    }
}

fn finite_difference_step(xi: f64) -> f64 {
    // SciPy's `_numdiff` writes the relative step as the scalar `EPS ** 0.5`,
    // which is a `pow` rather than a `sqrt`. It is deliberately not routed
    // through the host-numerics power seam: `EPS` is `2**-52`, so the result is
    // the exactly representable `2**-26` under either operation, and no
    // conforming runtime can disagree about it.
    let sign = if xi >= 0.0 { 1.0 } else { -1.0 };
    EPS.sqrt() * sign * xi.abs().max(1.0)
}

fn validate_jacobian_len(jac: &[f64], expected: usize) -> Result<(), TrfError> {
    if jac.len() != expected {
        return Err(TrfError::InvalidJacobianLength {
            expected,
            got: jac.len(),
        });
    }
    if !all_finite(jac) {
        return Err(BackendError::Failed("non-finite Jacobian".to_string()).into());
    }
    Ok(())
}

/// Validates that a slice argument has the expected length, returning a typed
/// error (rather than panicking on a later out-of-bounds index) when it does
/// not. Used to keep the public helpers total on malformed input.
fn check_len(what: &'static str, got: usize, expected: usize) -> Result<(), TrfError> {
    if got == expected {
        Ok(())
    } else {
        Err(TrfError::InvalidSliceLength {
            what,
            expected,
            got,
        })
    }
}

fn validate_svd_output(
    u: &[f64],
    s: &[f64],
    vt: &[f64],
    m: usize,
    n: usize,
) -> Result<(), TrfError> {
    let k = m.min(n);
    if u.len() != m * k {
        return Err(TrfError::InvalidSvdOutput(format!(
            "U has length {}, expected {}",
            u.len(),
            m * k
        )));
    }
    if s.len() != k {
        return Err(TrfError::InvalidSvdOutput(format!(
            "s has length {}, expected {}",
            s.len(),
            k
        )));
    }
    if vt.len() != k * n {
        return Err(TrfError::InvalidSvdOutput(format!(
            "VT has length {}, expected {}",
            vt.len(),
            k * n
        )));
    }
    Ok(())
}

fn half_squared_norm(host: &dyn HostNumerics, values: &[f64]) -> Result<f64, TrfError> {
    let dot = dot_with_host(host, values, values)?;
    if dot.is_infinite() {
        let half: Vec<_> = values.iter().map(|&v| 0.5 * v).collect();
        dot_with_host(host, values, &half)
    } else {
        Ok(0.5 * dot)
    }
}

fn dot_with_host(host: &dyn HostNumerics, a: &[f64], b: &[f64]) -> Result<f64, TrfError> {
    if a.len() != b.len() {
        return Err(TrfError::InvalidSvdOutput(format!(
            "BLAS dot length mismatch {} vs {}",
            a.len(),
            b.len()
        )));
    }
    if let Some(out) = host.dot(a, b)? {
        return Ok(out);
    }

    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    Ok(acc)
}

fn norm_slice(x: &[f64]) -> f64 {
    let mut acc = 0.0;
    for value in x {
        acc += *value * *value;
    }
    acc.sqrt()
}

fn norm_with_host(host: &dyn HostNumerics, x: &[f64]) -> Result<f64, TrfError> {
    Ok(dot_with_host(host, x, x)?.sqrt())
}

fn norm_maybe(host: Option<&dyn HostNumerics>, x: &[f64]) -> Result<f64, TrfError> {
    match host {
        Some(host) => norm_with_host(host, x),
        None => Ok(norm_slice(x)),
    }
}

/// `base ** exponent` through the host-numerics seam, falling back to
/// `rust_default` (the value the crate's own arithmetic produces for the same
/// expression) when no backend result is supplied.
fn scalar_power_maybe(
    host: Option<&dyn HostNumerics>,
    base: f64,
    exponent: f64,
    rust_default: f64,
) -> Result<f64, TrfError> {
    if let Some(host) = host {
        if let Some(out) = host.power_scalar(base, exponent)? {
            return Ok(out);
        }
    }
    Ok(rust_default)
}

/// SciPy's `(alpha_lower * alpha_upper) ** 0.5` alpha seed, shared by the
/// initialization and the in-loop re-entry site.
fn alpha_seed(
    host: Option<&dyn HostNumerics>,
    alpha_lower: f64,
    alpha_upper: f64,
) -> Result<f64, TrfError> {
    let product = alpha_lower * alpha_upper;
    scalar_power_maybe(host, product, 0.5, product.sqrt())
}

fn power_maybe(
    host: Option<&dyn HostNumerics>,
    values: &[f64],
    exponent: f64,
) -> Result<Vec<f64>, TrfError> {
    if let Some(host) = host {
        if let Some(out) = host.power(values, exponent)? {
            if out.len() != values.len() {
                return Err(TrfError::InvalidSliceLength {
                    what: "host power result",
                    expected: values.len(),
                    got: out.len(),
                });
            }
            return Ok(out);
        }
    }
    Ok(values
        .iter()
        .map(|&value| libm::pow(value, exponent))
        .collect())
}

fn inf_norm(x: &[f64]) -> f64 {
    let mut out = 0.0;
    for value in x {
        let abs = value.abs();
        if abs > out {
            out = abs;
        }
    }
    out
}

fn all_finite(x: &[f64]) -> bool {
    x.iter().all(|value| value.is_finite())
}

fn u_transpose_dot_f(u: &[f64], f: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (j, slot) in out.iter_mut().enumerate().take(n) {
        let mut acc = 0.0;
        for i in 0..m {
            acc += u[i * n + j] * f[i];
        }
        *slot = acc;
    }
    out
}

fn u_transpose_dot_f_with_host(
    host: &dyn HostNumerics,
    u: &[f64],
    f: &[f64],
    m: usize,
    n: usize,
) -> Result<Vec<f64>, TrfError> {
    // uf = U^T f. scipy's U (from SVD) is C-contiguous, so numpy's `U.T.dot(f)`
    // takes the row-major cblas path (RowMajor, Trans) - distinct from the
    // column-major Fortran path used for the F-contiguous Jacobian gradient.
    if let Some(out) = host.row_major_matvec(u, m, n, f, true)? {
        if out.len() != n {
            return Err(TrfError::InvalidSvdOutput(format!(
                "BLAS U transpose matvec returned length {}, expected {}",
                out.len(),
                n
            )));
        }
        return Ok(out);
    }

    Ok(u_transpose_dot_f(u, f, m, n))
}

fn neg_v_dot(rhs: &[f64], vt: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        let mut acc = 0.0;
        for k in 0..rhs.len() {
            acc += vt[k * n + i] * rhs[k];
        }
        *slot = -acc;
    }
    out
}

fn neg_v_dot_maybe(
    host: Option<&dyn HostNumerics>,
    rhs: &[f64],
    vt: &[f64],
    n: usize,
) -> Result<Vec<f64>, TrfError> {
    // SciPy multiplies the column-major V by rhs. Its storage is identical
    // to row-major VT with one row per retained singular value.
    if let Some(host) = host {
        if let Some(out) = host.row_major_matvec(vt, rhs.len(), n, rhs, true)? {
            if out.len() != n {
                return Err(TrfError::InvalidSvdOutput(format!(
                    "BLAS V matvec returned length {}, expected {}",
                    out.len(),
                    n
                )));
            }
            return Ok(out.into_iter().map(|value| -value).collect());
        }
    }

    Ok(neg_v_dot(rhs, vt, n))
}

fn phi_and_derivative(
    host: Option<&dyn HostNumerics>,
    alpha: f64,
    suf: &[f64],
    s: &[f64],
    delta: f64,
    n: usize,
) -> Result<(f64, f64), TrfError> {
    let mut quot = vec![0.0; n];
    let mut denom = vec![0.0; n];
    for i in 0..n {
        denom[i] = s[i] * s[i] + alpha;
        quot[i] = suf[i] / denom[i];
    }
    let denom3 = power_maybe(host, &denom, 3.0)?;
    // SciPy: `np.sum(suf ** 2 / denom ** 3)` over the `n` terms, which is
    // NumPy's pairwise summation (identical to a sequential add for `n < 8`).
    let mut terms = vec![0.0; n];
    for i in 0..n {
        terms[i] = suf[i] * suf[i] / denom3[i];
    }
    let derivative_sum = pairwise_sum(&terms);
    let p_norm = norm_maybe(host, &quot)?;
    let phi = p_norm - delta;
    let phi_prime = -derivative_sum / p_norm;
    Ok((phi, phi_prime))
}

#[cfg(test)]
mod tests {
    //! Site-level coverage for the two alpha seeds inside
    //! `solve_lsq_trust_region_impl`. They live here rather than in an
    //! integration test because each site needs its own hand-built rank
    //! deficient SVD and `initial_alpha`, which the public entry points do not
    //! expose.

    use super::*;
    use std::cell::RefCell;

    /// Records every scalar-power dispatch and answers with `outcome`.
    struct ScalarPowerBackend {
        calls: RefCell<Vec<(f64, f64)>>,
        outcome: Result<Option<f64>, BackendError>,
    }

    impl ScalarPowerBackend {
        fn answering(value: Option<f64>) -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
                outcome: Ok(value),
            }
        }

        fn failing() -> Self {
            Self {
                calls: RefCell::new(Vec::new()),
                outcome: Err(BackendError::Failed("no host scalar power".to_string())),
            }
        }

        fn calls(&self) -> Vec<(f64, f64)> {
            self.calls.borrow().clone()
        }
    }

    impl HostNumerics for ScalarPowerBackend {
        fn svd(
            &self,
            _a: &[f64],
            _m: usize,
            _n: usize,
        ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
            Err(BackendError::Failed(
                "solve_lsq_trust_region never calls host".to_string(),
            ))
        }

        fn power_scalar(&self, base: f64, exponent: f64) -> Result<Option<f64>, BackendError> {
            self.calls.borrow_mut().push((base, exponent));
            self.outcome.clone()
        }
    }

    /// A rank-deficient thin SVD: `s[n - 1] == 0` puts
    /// `solve_lsq_trust_region` on its alpha-seeding branch instead of the
    /// Gauss-Newton shortcut. `alpha_lower` is 0 and `alpha_upper` is
    /// `norm(s * uf) / delta = 10`, and `phi` has its root at `alpha = 9`,
    /// strictly inside that bracket.
    fn rank_deficient_inputs() -> (usize, usize, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let n = 2;
        let m = 3;
        let uf = vec![10.0, 1.0];
        let s = vec![1.0, 0.0];
        let vt = vec![1.0, 0.0, 0.0, 1.0];
        let delta = 1.0;
        (n, m, uf, s, vt, delta)
    }

    #[test]
    fn limits_explain_only_the_errors_of_non_finite_numbers() {
        let failed = |text: &str| TrfError::Backend(BackendError::Failed(text.to_string()));
        for limit in OutOfRange::ALL {
            let error = OutOfRange::explain(Some(limit), failed("non-finite Netlib operand"));
            assert_eq!(error.out_of_range(), Some(limit));
            assert_eq!(error.to_string(), limit.message());
            // An explained error keeps its cause.
            let again = OutOfRange::explain(Some(OutOfRange::Gradient), error.clone());
            assert_eq!(again, error);
            let other = failed("dbdsqr did not converge");
            assert_eq!(OutOfRange::explain(Some(limit), other.clone()), other);
        }
        let error = failed("non-finite Netlib operand");
        assert_eq!(OutOfRange::explain(None, error.clone()), error);
        assert_eq!(error.out_of_range(), None);
    }

    #[test]
    fn alpha_initialization_site_consults_the_scalar_power_hook() {
        let (n, m, uf, s, vt, delta) = rank_deficient_inputs();
        let backend = ScalarPowerBackend::failing();
        // `initial_alpha == 0.0` selects the initialization site.
        let err = solve_lsq_trust_region_impl(Some(&backend), n, m, &uf, &s, &vt, delta, 0.0)
            .expect_err("the failing hook must abort the solve at the seed");

        assert!(
            matches!(err, TrfError::Backend(BackendError::Failed(_))),
            "{err:?}"
        );
        // alpha_lower is 0 on the rank-deficient branch, so the seed base is
        // `alpha_lower * alpha_upper == 0.0` and the exponent is 0.5.
        assert_eq!(backend.calls(), vec![(0.0, 0.5)]);
    }

    #[test]
    fn alpha_reentry_site_consults_the_scalar_power_hook() {
        let (n, m, uf, s, vt, delta) = rank_deficient_inputs();
        let backend = ScalarPowerBackend::failing();
        // A non-zero `initial_alpha` skips the initialization site entirely, and
        // one far above `alpha_upper = 10.0` trips the in-loop re-entry site on
        // the first pass, so the single recorded call can only be that site.
        let err = solve_lsq_trust_region_impl(Some(&backend), n, m, &uf, &s, &vt, delta, 1.0e6)
            .expect_err("the failing hook must abort the solve at the re-entry");

        assert!(
            matches!(err, TrfError::Backend(BackendError::Failed(_))),
            "{err:?}"
        );
        assert_eq!(backend.calls(), vec![(0.0, 0.5)]);
    }

    #[test]
    fn declining_scalar_power_hook_keeps_the_rust_alpha() {
        let (n, m, uf, s, vt, delta) = rank_deficient_inputs();
        let backend = ScalarPowerBackend::answering(None);
        let (declined_step, declined_alpha) =
            solve_lsq_trust_region_impl(Some(&backend), n, m, &uf, &s, &vt, delta, 0.0)
                .expect("declining backend");
        let (rust_step, rust_alpha) =
            solve_lsq_trust_region_impl(None, n, m, &uf, &s, &vt, delta, 0.0).expect("rust path");

        assert!(!backend.calls().is_empty(), "the hook was never consulted");
        assert_eq!(declined_alpha.to_bits(), rust_alpha.to_bits());
        assert_eq!(declined_step, rust_step);
    }

    #[test]
    fn alpha_seed_returns_the_supplied_scalar_power() {
        // Both call sites route through `alpha_seed`, so this pins that the
        // backend's value is what they use -- a wrong-but-recognizable answer
        // comes straight back out instead of the crate's own square root.
        let backend = ScalarPowerBackend::answering(Some(42.0));
        assert_eq!(alpha_seed(Some(&backend), 3.0, 12.0).expect("seed"), 42.0);
        assert_eq!(backend.calls(), vec![(36.0, 0.5)]);
    }

    #[test]
    fn alpha_seed_falls_back_to_the_rust_square_root() {
        let expected = 36.0_f64.sqrt().to_bits();
        let declining = ScalarPowerBackend::answering(None);
        assert_eq!(
            alpha_seed(Some(&declining), 3.0, 12.0)
                .expect("seed")
                .to_bits(),
            expected
        );
        assert_eq!(
            alpha_seed(None, 3.0, 12.0).expect("seed").to_bits(),
            expected
        );
    }
}
