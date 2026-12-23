//! A Rust-side residual model, so the residual, its Jacobian, and any
//! per-evaluation corrections live in Rust instead of behind a closure boundary
//! supplied by the caller.
//!
//! [`ResidualModel`] is the trait a problem implements: it owns the residual and
//! optionally an analytic Jacobian (the default delegates to the same bit-exact
//! 2-point finite difference [`crate::trf`] uses). [`solve_model`] drives the
//! trust-region iteration through the default in-crate SVD; [`solve_model_with`]
//! takes an explicit [`HostNumerics`] backend.

use crate::trf::{
    jacobian_2point, trf_no_bounds_2point, trf_no_bounds_with_layout, trf_no_bounds_with_options,
    DiffStep, FiniteDiffScaling, HostNumerics, JacobianLayout, ResidualFn, TrfError, TrfOptions,
    TrfResult, TrfSolveOptions,
};
use crate::NetlibNumerics;

/// A residual `r: R^n -> R^m` whose evaluation (and any per-evaluation
/// corrections) lives entirely in Rust.
///
/// Implement [`residual`](ResidualModel::residual); the
/// [`jacobian`](ResidualModel::jacobian) default reproduces the crate's bit-exact
/// 2-point finite difference (the same path SciPy's `jac='2-point'` takes), so a
/// model only overrides it to supply an analytic Jacobian.
pub trait ResidualModel {
    /// Write the residual at `x` into `out` (which the implementation must clear
    /// and then fill with exactly `m` values; `m` is fixed by the first
    /// evaluation).
    fn residual(&self, x: &[f64], out: &mut Vec<f64>);

    /// Write the row-major `m`-by-`n` Jacobian at `x` into `out`, given the
    /// residual `f0 = residual(x)`.
    ///
    /// The default reproduces [`jacobian_2point`] exactly (ignoring `x_scale`
    /// with fixed relative step `sqrt(f64::EPSILON)`). To use SciPy's relative
    /// [`DiffStep`] or [`FiniteDiffScaling::FromXScale`], pass
    /// [`TrfSolveOptions`] to [`solve_model_with_options`]. On the (degenerate)
    /// event that the finite difference cannot be formed (a size overflow, or a
    /// residual whose length changes between evaluations), `out` is cleared so
    /// the solver surfaces a typed [`TrfError::InvalidJacobianLength`] rather
    /// than iterating on a malformed Jacobian.
    fn jacobian(&self, x: &[f64], f0: &[f64], out: &mut Vec<f64>) {
        let mut scratch = Vec::new();
        let mut fun = |xx: &[f64], o: &mut Vec<f64>| self.residual(xx, o);
        if jacobian_2point(&mut fun as &mut ResidualFn<'_>, x, f0, out, &mut scratch).is_err() {
            out.clear();
        }
    }

    /// NumPy memory order of the equivalent SciPy Jacobian, which sets the
    /// column-norm reduction for [`crate::trf::XScale::Jac`]. The default
    /// matches SciPy's column-major two-point Jacobian. A model that supplies
    /// a row-major analytic Jacobian returns [`JacobianLayout::RowMajor`].
    fn jacobian_layout(&self) -> JacobianLayout {
        JacobianLayout::ColumnMajor
    }
}

/// Solve `model` from `x0` using the supplied [`HostNumerics`] backend and
/// the default trust-region subproblem
/// ([`crate::trf::TrustRegionSubproblem::MinpackLmpar`]) and finite-difference
/// step.
///
/// See [`solve_model_with_host_and_options`] to select
/// [`crate::trf::TrustRegionSubproblem::SciPy`], [`DiffStep`], or
/// [`FiniteDiffScaling::FromXScale`].
pub fn solve_model_with<M: ResidualModel + ?Sized>(
    model: &M,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfOptions,
) -> Result<TrfResult, TrfError> {
    let mut fun = |x: &[f64], out: &mut Vec<f64>| model.residual(x, out);
    let mut jac = |x: &[f64], f0: &[f64], out: &mut Vec<f64>| model.jacobian(x, f0, out);
    trf_no_bounds_with_layout(
        &mut fun,
        &mut jac,
        x0,
        host,
        options,
        model.jacobian_layout(),
    )
}

/// Solve `model` from `x0` using the default [`NetlibNumerics`] backend and
/// the default trust-region subproblem
/// ([`crate::trf::TrustRegionSubproblem::MinpackLmpar`]) and finite-difference
/// step.
///
/// See [`solve_model_with_options`] to select
/// [`crate::trf::TrustRegionSubproblem::SciPy`], [`DiffStep`], or
/// [`FiniteDiffScaling::FromXScale`].
pub fn solve_model<M: ResidualModel + ?Sized>(
    model: &M,
    x0: &[f64],
    options: &TrfOptions,
) -> Result<TrfResult, TrfError> {
    solve_model_with(model, x0, &NetlibNumerics, options)
}

/// Solve `model` from `x0` using the supplied [`HostNumerics`] backend and
/// extended [`TrfSolveOptions`].
///
/// When both [`TrfSolveOptions::diff_step`] is [`DiffStep::Default`] and
/// [`TrfSolveOptions::diff_step_scaling`] is [`FiniteDiffScaling::Unscaled`],
/// this invokes [`ResidualModel::jacobian`] (preserving custom analytic
/// Jacobians). When a non-default `diff_step` or
/// [`FiniteDiffScaling::FromXScale`] is configured, this evaluates two-point
/// finite differences from [`ResidualModel::residual`] using those step options.
pub fn solve_model_with_host_and_options<M: ResidualModel + ?Sized>(
    model: &M,
    x0: &[f64],
    host: &dyn HostNumerics,
    options: &TrfSolveOptions,
) -> Result<TrfResult, TrfError> {
    let mut fun = |x: &[f64], out: &mut Vec<f64>| model.residual(x, out);
    if matches!(options.diff_step, DiffStep::Default)
        && matches!(options.diff_step_scaling, FiniteDiffScaling::Unscaled)
    {
        let mut jac = |x: &[f64], f0: &[f64], out: &mut Vec<f64>| model.jacobian(x, f0, out);
        trf_no_bounds_with_options(
            &mut fun,
            &mut jac,
            x0,
            host,
            options,
            model.jacobian_layout(),
        )
    } else {
        trf_no_bounds_2point(&mut fun, x0, host, options)
    }
}

/// Solve `model` from `x0` using the default [`NetlibNumerics`] backend and
/// extended [`TrfSolveOptions`].
pub fn solve_model_with_options<M: ResidualModel + ?Sized>(
    model: &M,
    x0: &[f64],
    options: &TrfSolveOptions,
) -> Result<TrfResult, TrfError> {
    solve_model_with_host_and_options(model, x0, &NetlibNumerics, options)
}
