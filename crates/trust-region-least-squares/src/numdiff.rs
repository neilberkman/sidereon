//! Dense 2-point finite differences matching SciPy 1.11–1.18 `_numdiff`.
//!
//! The default [`compute_absolute_step_2point`] and [`approx_derivative_2point`]
//! match `scipy.optimize.least_squares` when it calls
//! `approx_derivative(..., method="2-point", rel_step=None, f0=f,
//! bounds=(-inf, inf), sparsity=None)`.
//!
//! [`DiffStep`] adds SciPy's `diff_step` / `rel_step` relative step per
//! parameter ([`compute_absolute_step_2point_with_diff_step`],
//! [`approx_derivative_2point_with_diff_step`]), and [`FiniteDiffScaling::FromXScale`]
//! scales the step floor by `x_scale`
//! ([`compute_absolute_step_2point_with_x_scale`],
//! [`approx_derivative_2point_with_x_scale`]).

use std::error::Error;
use std::fmt;

use crate::trf::{BackendError, TrfError};

const EPS_FOR_2POINT_F64: f64 = 1.490_116_119_384_765_6e-8;

/// Relative step specification for two-point finite differences, matching
/// SciPy's `diff_step` (`rel_step`) parameter.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum DiffStep {
    /// SciPy's `diff_step = None`: uses `sqrt(f64::EPSILON) * sign(x_j) * max(1.0, |x_j|)`.
    #[default]
    Default,
    /// Uniform relative step applied to every parameter coordinate.
    Scalar(f64),
    /// Per-parameter relative step (length must match `x0.len()`).
    PerParameter(Vec<f64>),
}

/// Controls whether two-point finite-difference steps take their floor from the
/// solver's `x_scale` parameter scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum FiniteDiffScaling {
    /// SciPy's default: ignores `x_scale`.
    #[default]
    Unscaled,
    /// Uses `max(scale_j, |x_j|)` as the characteristic coordinate magnitude
    /// when forming `h_j = rel_j * sign(x_j) * max(scale_j, |x_j|)`.
    FromXScale,
}

#[derive(Clone, Debug)]
pub struct ApproxDerivative2Point {
    pub m: usize,
    pub n: usize,
    /// Row-major `m x n` dense Jacobian, matching `np.atleast_2d(J)`.
    pub jacobian: Vec<f64>,
    /// The perturbed `x` vectors evaluated by SciPy, in column order.
    pub evaluation_points: Vec<Vec<f64>>,
    /// The requested absolute steps after unbounded scheme adjustment.
    pub h: Vec<f64>,
    /// Returned by SciPy's `_adjust_scheme_to_bounds`; true for this path.
    pub use_one_sided: Vec<bool>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum NumDiffError {
    OutputLength { expected: usize, actual: usize },
}

impl fmt::Display for NumDiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumDiffError::OutputLength { expected, actual } => write!(
                f,
                "finite-difference callback returned {actual} values, expected {expected}"
            ),
        }
    }
}

impl Error for NumDiffError {}

fn sign_x0(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

fn numpy_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        a
    } else if b.is_nan() || b > a {
        b
    } else {
        a
    }
}

pub(crate) fn validate_diff_step(diff_step: &DiffStep, n: usize) -> Result<(), TrfError> {
    match diff_step {
        DiffStep::Default => Ok(()),
        DiffStep::Scalar(value) => {
            if value.is_finite() {
                Ok(())
            } else {
                Err(BackendError::Failed("diff_step must be finite".to_string()).into())
            }
        }
        DiffStep::PerParameter(values) => {
            if values.len() != n {
                return Err(TrfError::InvalidSliceLength {
                    what: "diff_step",
                    expected: n,
                    got: values.len(),
                });
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(BackendError::Failed("diff_step must be finite".to_string()).into());
            }
            Ok(())
        }
    }
}

fn validate_x_scale_slice(x_scale: &[f64], n: usize) -> Result<(), TrfError> {
    if x_scale.len() != n {
        return Err(TrfError::InvalidXScaleLength {
            expected: n,
            got: x_scale.len(),
        });
    }
    for (index, &value) in x_scale.iter().enumerate() {
        if !(value.is_finite() && value > 0.0) {
            return Err(TrfError::InvalidXScaleValue { index, value });
        }
    }
    Ok(())
}

/// Port of SciPy `_compute_absolute_step(None, x0, f0, "2-point")` for f64.
///
/// The `f0` argument is present to mirror SciPy's signature. In this port both
/// `x0` and `f0` are f64, so `_eps_for_method` always selects f64 epsilon.
///
/// Because this default mirrors SciPy with `rel_step = None`, it floors the
/// step magnitude at `max(1.0, |x_j|)` and ignores any parameter scale
/// (`x_scale`). On a parameter whose characteristic scale is much smaller than
/// `1` (for example `f(x) = sin(1e9 * x) - 0.5` at `x0 = 0` with scale
/// `1e-9`), the step `sqrt(EPS) ≈ 1.49e-8` spans ~14.9 radians (15× the
/// characteristic scale) and degrades the initial derivative from `1e9` to
/// `~4.85e7`. Use [`compute_absolute_step_2point_with_diff_step`] for SciPy's
/// relative `diff_step` or [`compute_absolute_step_2point_with_x_scale`] to
/// take the characteristic floor from `x_scale`.
pub fn compute_absolute_step_2point(x0: &[f64], _f0: &[f64]) -> Vec<f64> {
    let mut h = Vec::with_capacity(x0.len());
    for &x in x0 {
        let signed = EPS_FOR_2POINT_F64 * sign_x0(x);
        let scale = numpy_maximum(1.0, x.abs());
        h.push(signed * scale);
    }
    h
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn validate_perturbations(x0: &[f64], h: &[f64]) -> Result<(), TrfError> {
    for (&x, &step) in x0.iter().zip(h.iter()) {
        if !step.is_finite() {
            return Err(BackendError::Failed(
                "finite-difference step overflowed to a non-finite value".to_string(),
            )
            .into());
        }
        let x_plus = x + step;
        let dx = x_plus - x;
        if !x_plus.is_finite() || !dx.is_finite() || dx == 0.0 {
            return Err(BackendError::Failed(
                "finite-difference perturbation produced a non-finite or zero step".to_string(),
            )
            .into());
        }
    }
    Ok(())
}

fn usable_x_scale_step(x: f64, step: f64) -> Option<f64> {
    if !step.is_finite() {
        return None;
    }
    let x_plus = x + step;
    if x_plus.is_finite() {
        let dx = x_plus - x;
        if dx.is_finite() && dx != 0.0 {
            return Some(step);
        }
        return None;
    }
    let x_minus = x - step;
    if x_minus.is_finite() {
        let dx = x_minus - x;
        if dx.is_finite() && dx != 0.0 {
            return Some(-step);
        }
    }
    None
}

/// Port of SciPy `_compute_absolute_step(rel_step, x0, f0, "2-point")` for f64.
///
/// Matches SciPy's `diff_step` semantics bit for bit on finite inputs whose
/// perturbed evaluation points remain finite:
/// - [`DiffStep::Default`] reproduces [`compute_absolute_step_2point`].
/// - [`DiffStep::Scalar`] and [`DiffStep::PerParameter`] form
///   `abs_step = (rel_step * sign(x0)) * |x0|` and substitute the default step
///   `sqrt(EPS) * sign(x0) * max(1.0, |x0|)` wherever `(x0 + abs_step) - x0 == 0`.
///
/// # Errors
///
/// Returns [`TrfError::InvalidSliceLength`] if [`DiffStep::PerParameter`] has a
/// length different from `x0.len()`, [`TrfError::NonFiniteParameters`] if `x0`
/// contains a non-finite entry, [`TrfError::NonFiniteInitialResidual`] if `f0`
/// contains a non-finite entry, or [`TrfError::Backend`] if any supplied
/// `diff_step`, computed step `h`, perturbed coordinate `x0 + h`, or effective
/// difference `(x0 + h) - x0` is non-finite or zero.
pub fn compute_absolute_step_2point_with_diff_step(
    diff_step: &DiffStep,
    x0: &[f64],
    f0: &[f64],
) -> Result<Vec<f64>, TrfError> {
    validate_diff_step(diff_step, x0.len())?;
    if !all_finite(x0) {
        return Err(TrfError::NonFiniteParameters);
    }
    if !all_finite(f0) {
        return Err(TrfError::NonFiniteInitialResidual);
    }
    let h = if matches!(diff_step, DiffStep::Default) {
        compute_absolute_step_2point(x0, f0)
    } else {
        let mut h = Vec::with_capacity(x0.len());
        for (j, &x) in x0.iter().enumerate() {
            let sign = sign_x0(x);
            let default_abs = (EPS_FOR_2POINT_F64 * sign) * numpy_maximum(1.0, x.abs());
            let rel = match diff_step {
                DiffStep::Default => EPS_FOR_2POINT_F64,
                DiffStep::Scalar(v) => *v,
                DiffStep::PerParameter(vs) => vs[j],
            };
            let abs_step = (rel * sign) * x.abs();
            let dx = (x + abs_step) - x;
            h.push(if dx == 0.0 { default_abs } else { abs_step });
        }
        h
    };
    validate_perturbations(x0, &h)?;
    Ok(h)
}

/// Computes two-point absolute steps using `x_scale` as the characteristic
/// coordinate floor: `h_j = (rel_j * sign(x_j)) * max(x_scale[j], |x_j|)`.
///
/// When `diff_step` is [`DiffStep::Default`], `rel_j = sqrt(f64::EPSILON)`. If
/// the candidate step is non-finite or produces `(x_j + h_j) - x_j == 0`, falls
/// back first to `sqrt(EPS) * sign(x_j) * max(x_scale[j], |x_j|)` and then to
/// SciPy's unscaled default step; if `x_j + h_j` overflows binary64 while
/// `x_j - h_j` is finite and distinct from `x_j`, flips the step direction.
///
/// # Errors
///
/// Returns [`TrfError::InvalidSliceLength`] for a mismatched [`DiffStep::PerParameter`]
/// length, [`TrfError::InvalidXScaleLength`] or [`TrfError::InvalidXScaleValue`]
/// for an invalid `x_scale`, [`TrfError::NonFiniteParameters`] if `x0` contains
/// a non-finite entry, [`TrfError::NonFiniteInitialResidual`] if `f0` contains
/// a non-finite entry, or [`TrfError::Backend`] for a non-finite `diff_step` or
/// if no finite nonzero perturbation can be formed.
pub fn compute_absolute_step_2point_with_x_scale(
    diff_step: &DiffStep,
    x_scale: &[f64],
    x0: &[f64],
    f0: &[f64],
) -> Result<Vec<f64>, TrfError> {
    let n = x0.len();
    validate_diff_step(diff_step, n)?;
    validate_x_scale_slice(x_scale, n)?;
    if !all_finite(x0) {
        return Err(TrfError::NonFiniteParameters);
    }
    if !all_finite(f0) {
        return Err(TrfError::NonFiniteInitialResidual);
    }
    let mut h = Vec::with_capacity(n);
    for (j, (&x, &scale)) in x0.iter().zip(x_scale.iter()).enumerate() {
        let sign = sign_x0(x);
        let default_abs = (EPS_FOR_2POINT_F64 * sign) * numpy_maximum(1.0, x.abs());
        let floor = numpy_maximum(scale, x.abs());
        let scaled_default = (EPS_FOR_2POINT_F64 * sign) * floor;
        let rel = match diff_step {
            DiffStep::Default => EPS_FOR_2POINT_F64,
            DiffStep::Scalar(v) => *v,
            DiffStep::PerParameter(vs) => vs[j],
        };
        let candidate = (rel * sign) * floor;
        let step = usable_x_scale_step(x, candidate)
            .or_else(|| usable_x_scale_step(x, scaled_default))
            .or_else(|| usable_x_scale_step(x, default_abs))
            .ok_or_else(|| {
                TrfError::from(BackendError::Failed(
                    "finite-difference perturbation produced a non-finite or zero step".to_string(),
                ))
            })?;
        h.push(step);
    }
    Ok(h)
}

/// Port of SciPy `_adjust_scheme_to_bounds` for the unbounded 1-sided path.
pub fn adjust_scheme_to_bounds_unbounded_1sided(h: &[f64]) -> (Vec<f64>, Vec<bool>) {
    (h.to_vec(), vec![true; h.len()])
}

/// Dense SciPy-compatible 2-point Jacobian with default (`None`) relative step.
///
/// The callback receives the candidate `x` slice and writes the residual vector
/// into the supplied output buffer.
///
/// Like SciPy's default `jac='2-point'`, this uses [`compute_absolute_step_2point`]
/// and ignores parameter scaling; see [`approx_derivative_2point_with_diff_step`]
/// for SciPy's relative `diff_step` and [`approx_derivative_2point_with_x_scale`]
/// for `x_scale`-scaled steps.
pub fn approx_derivative_2point<F>(
    x0: &[f64],
    f0: &[f64],
    mut fun: F,
) -> Result<ApproxDerivative2Point, NumDiffError>
where
    F: FnMut(&[f64], &mut Vec<f64>),
{
    let n = x0.len();
    let m = f0.len();
    let h0 = compute_absolute_step_2point(x0, f0);
    let (h, use_one_sided) = adjust_scheme_to_bounds_unbounded_1sided(&h0);

    let mut jacobian = vec![0.0; m * n];
    let mut evaluation_points = Vec::with_capacity(n);
    let mut f_eval = Vec::new();

    for j in 0..n {
        // Mirror scipy's `x = x0.copy(); x[j] += h[j]`: copy x0 verbatim so the
        // unperturbed coordinates keep their exact bits, then bump only j. Adding
        // 0.0 to the other coordinates (the old approach) would turn a stored
        // -0.0 into +0.0 (IEEE `-0.0 + 0.0 == +0.0`) and diverge from numpy/scipy,
        // which leave those entries untouched.
        let mut x = x0.to_vec();
        x[j] = x0[j] + h[j];
        let dx = x[j] - x0[j];

        f_eval.clear();
        fun(&x, &mut f_eval);
        if f_eval.len() != m {
            return Err(NumDiffError::OutputLength {
                expected: m,
                actual: f_eval.len(),
            });
        }

        evaluation_points.push(x);
        for i in 0..m {
            jacobian[i * n + j] = (f_eval[i] - f0[i]) / dx;
        }
    }

    Ok(ApproxDerivative2Point {
        m,
        n,
        jacobian,
        evaluation_points,
        h,
        use_one_sided,
    })
}

fn approx_derivative_2point_from_h<F>(
    x0: &[f64],
    f0: &[f64],
    h0: Vec<f64>,
    mut fun: F,
) -> Result<ApproxDerivative2Point, TrfError>
where
    F: FnMut(&[f64], &mut Vec<f64>),
{
    let n = x0.len();
    let m = f0.len();
    let mn = m.checked_mul(n).ok_or(TrfError::SizeOverflow { m, n })?;
    let (h, use_one_sided) = adjust_scheme_to_bounds_unbounded_1sided(&h0);

    let mut jacobian = vec![0.0; mn];
    let mut evaluation_points = Vec::with_capacity(n);
    let mut f_eval = Vec::new();

    for j in 0..n {
        let mut x = x0.to_vec();
        x[j] = x0[j] + h[j];
        let dx = x[j] - x0[j];
        if !x[j].is_finite() || !dx.is_finite() || dx == 0.0 {
            return Err(BackendError::Failed(
                "finite-difference perturbation produced a non-finite or zero step".to_string(),
            )
            .into());
        }

        f_eval.clear();
        fun(&x, &mut f_eval);
        if f_eval.len() != m {
            return Err(TrfError::InvalidResidualLength {
                expected: m,
                got: f_eval.len(),
            });
        }
        if !all_finite(&f_eval) {
            return Err(BackendError::Failed(
                "residual callback returned a non-finite value during finite differencing"
                    .to_string(),
            )
            .into());
        }

        evaluation_points.push(x);
        for i in 0..m {
            let entry = (f_eval[i] - f0[i]) / dx;
            if !entry.is_finite() {
                return Err(BackendError::Failed(
                    "non-finite Jacobian entry in finite difference".to_string(),
                )
                .into());
            }
            jacobian[i * n + j] = entry;
        }
    }

    Ok(ApproxDerivative2Point {
        m,
        n,
        jacobian,
        evaluation_points,
        h,
        use_one_sided,
    })
}

/// Dense SciPy-compatible 2-point Jacobian with an explicit [`DiffStep`].
///
/// Reproduces `scipy.optimize._numdiff.approx_derivative(..., method="2-point",
/// rel_step=diff_step, f0=f0, bounds=(-inf, inf))` bit for bit on finite inputs.
///
/// # Errors
///
/// Returns [`TrfError::NonFiniteParameters`] if `x0` contains a non-finite
/// entry, [`TrfError::NonFiniteInitialResidual`] if `f0` contains a non-finite
/// entry, [`TrfError::InvalidSliceLength`] if [`DiffStep::PerParameter`] has
/// the wrong length, [`TrfError::SizeOverflow`] if `m * n` overflows `usize`,
/// [`TrfError::InvalidResidualLength`] if `fun` writes a length other than
/// `f0.len()`, or [`TrfError::Backend`] if `diff_step`, a perturbed evaluation
/// point, a callback residual, or any computed Jacobian entry is non-finite.
pub fn approx_derivative_2point_with_diff_step<F>(
    x0: &[f64],
    f0: &[f64],
    diff_step: &DiffStep,
    fun: F,
) -> Result<ApproxDerivative2Point, TrfError>
where
    F: FnMut(&[f64], &mut Vec<f64>),
{
    let h0 = compute_absolute_step_2point_with_diff_step(diff_step, x0, f0)?;
    approx_derivative_2point_from_h(x0, f0, h0, fun)
}

/// Dense 2-point Jacobian whose step floor is taken from `x_scale`.
///
/// Uses [`compute_absolute_step_2point_with_x_scale`] to compute each column's
/// perturbation.
///
/// # Errors
///
/// Returns [`TrfError::NonFiniteParameters`] if `x0` contains a non-finite
/// entry, [`TrfError::NonFiniteInitialResidual`] if `f0` contains a non-finite
/// entry, [`TrfError::InvalidSliceLength`] if [`DiffStep::PerParameter`] has
/// the wrong length, [`TrfError::InvalidXScaleLength`] or
/// [`TrfError::InvalidXScaleValue`] for an invalid `x_scale`,
/// [`TrfError::SizeOverflow`] if `m * n` overflows `usize`,
/// [`TrfError::InvalidResidualLength`] if `fun` writes a length other than
/// `f0.len()`, or [`TrfError::Backend`] if `diff_step`, a perturbed evaluation
/// point, a callback residual, or any computed Jacobian entry is non-finite.
pub fn approx_derivative_2point_with_x_scale<F>(
    x0: &[f64],
    f0: &[f64],
    diff_step: &DiffStep,
    x_scale: &[f64],
    fun: F,
) -> Result<ApproxDerivative2Point, TrfError>
where
    F: FnMut(&[f64], &mut Vec<f64>),
{
    let h0 = compute_absolute_step_2point_with_x_scale(diff_step, x_scale, x0, f0)?;
    approx_derivative_2point_from_h(x0, f0, h0, fun)
}
