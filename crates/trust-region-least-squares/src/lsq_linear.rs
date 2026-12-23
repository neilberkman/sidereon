//! Dense bounded-variable linear least squares.

#![allow(clippy::too_many_arguments)]

use std::cmp::Ordering;

use crate::exact::{dot, with_enough_limbs, Ldl, Lost, Number};
use crate::modular::{Field, Primes};
use crate::netlib::least_squares;
use crate::portable::{f64_max, f64_min};
use crate::trf::{exact_dot, HostNumerics};
use crate::NetlibNumerics;

mod certificate;

/// An invalid argument or numerical failure in dense linear least squares.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LinearLeastSquaresError {
    /// An argument's length or value is invalid.
    InvalidArgument {
        argument: &'static str,
        reason: &'static str,
    },
    /// A numerical intermediate or result could not be represented.
    NumericalFailure { operation: &'static str },
    /// The non-negative least-squares iteration budget was exhausted.
    IterationLimit { limit: usize },
}

impl std::fmt::Display for LinearLeastSquaresError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument { argument, reason } => write!(f, "{argument}: {reason}"),
            Self::NumericalFailure { operation } => write!(f, "{operation}: numerical failure"),
            Self::IterationLimit { limit } => write!(f, "iteration limit ({limit}) reached"),
        }
    }
}

impl std::error::Error for LinearLeastSquaresError {}

/// Stopping criteria for bounded-variable least squares.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BvlsOptions {
    /// Absolute optimality and relative cost tolerance of the steps in `f64`.
    /// It does not change the minimum. The default is 1e-10.
    pub tol: f64,
    /// Maximum main-loop iterations of the steps in `f64`. The iterations
    /// required to initialize a feasible active set are additional. Without a
    /// value, steps with exact decisions follow where `n` iterations do not
    /// suffice.
    pub max_iter: Option<usize>,
    /// Optional parameters or active bounds from a related solve. They change
    /// the work and not the minimum, see [`lsq_linear_bvls`].
    pub start: Option<LeastSquaresStart>,
}

impl BvlsOptions {
    /// Construct options with the supplied stopping criteria.
    pub fn new(tol: f64, max_iter: Option<usize>) -> Self {
        Self {
            tol,
            max_iter,
            start: None,
        }
    }

    /// Set [`Self::tol`].
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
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

/// Starting data for bounded or non-negative least squares.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LeastSquaresStart {
    /// Finite parameter values. The solver projects them onto the bounds, and
    /// the parameters that reach a bound are active.
    Parameters(Vec<f64>),
    /// The previous working set using -1 for lower bounds, 0 for free
    /// variables, and +1 for upper bounds. Active bounds must be finite.
    ActiveMask(Vec<i8>),
}

impl Default for BvlsOptions {
    fn default() -> Self {
        Self::new(1e-10, None)
    }
}

/// The stopping condition, with SciPy's numeric status codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum BvlsStatus {
    IterationLimit = 0,
    Optimality = 1,
    CostChange = 2,
    Unconstrained = 3,
}

/// Solution and diagnostics from bounded-variable least squares.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BvlsResult {
    /// Fitted parameters, each within its bounds.
    pub x: Vec<f64>,
    /// Half the sum of squares of the residuals.
    pub cost: f64,
    /// Residual vector `A x - b`.
    pub fun: Vec<f64>,
    /// Maximum violation of the first-order conditions. It is zero unless the
    /// iteration limit ended the solve.
    pub optimality: f64,
    /// Lower (-1), free (0), and upper (+1) variables. A variable is active if
    /// the exact minimizer equals its bound. A fixed variable is marked -1.
    pub active_mask: Vec<i8>,
    /// Iteration count, including initialization, with the SciPy convention.
    pub nit: usize,
    /// Number of least-squares factorizations.
    pub factorizations: usize,
    pub status: BvlsStatus,
}

impl BvlsResult {
    /// Whether the solver stopped before exhausting the iteration budget.
    pub fn success(&self) -> bool {
        self.status != BvlsStatus::IterationLimit
    }
}

/// Minimize `0.5 * ||A x - b||²` subject to the componentwise bounds.
///
/// `a` is an `m`-by-`n` row-major matrix. Use negative and positive infinity
/// for omitted lower and upper bounds. Equal finite bounds fix a parameter.
/// With no variables the residual is `-b` and optimality is zero.
///
/// # Accuracy
///
/// The result is that of the exact problem: each returned number is the exact
/// value for the given `f64` data, rounded once to the nearest `f64`, ties to
/// even. [`BvlsResult::x`] holds the minimizer. [`BvlsResult::fun`] and
/// [`BvlsResult::cost`] are the residual and the cost at the exact minimizer,
/// not at the rounded one. This holds for every condition number.
///
/// Dependent columns can give more than one minimizer. The one with the least
/// sum of squares `Σ xⱼ²` is returned, which is unique.
///
/// The first-order conditions hold without error at the exact minimizer, so
/// [`BvlsResult::optimality`] is zero. The status is
/// [`BvlsStatus::Unconstrained`] if no parameter is active and
/// [`BvlsStatus::Optimality`] if one is. SciPy's `lsq_linear` returns the same
/// values up to its own rounding errors, and its tolerances can end it above
/// the minimum.
///
/// The result is not the minimum if [`BvlsOptions::max_iter`] is given and the
/// steps in `f64` reach it. They end then with [`BvlsStatus::IterationLimit`]
/// and the values of the last step.
///
/// [`LinearLeastSquaresError::NumericalFailure`] is returned where a parameter,
/// the cost or a residual exceeds the range of `f64`, and where the exact solve
/// exceeds a fixed limit of work.
///
/// # Size
///
/// A design with independent columns takes a few times as long as its
/// factorizations in `f64`, on one core about 0.02 s for 100 parameters and 1 to
/// 3 s for 500. If columns depend on others up to rounding errors and the bounds
/// leave both free, 200 parameters can take 2 s and 400 can take 30 s. Such
/// designs, and numbers that differ in size by hundreds of orders of magnitude,
/// can reach the limit of work, which is a
/// [`LinearLeastSquaresError::NumericalFailure`]. The solve needs up to 8 times
/// the memory of a large design.
///
/// # Starting points
///
/// [`BvlsOptions::start`] continues from the working set of a related fit. It
/// changes only the work, that is [`BvlsResult::nit`] and
/// [`BvlsResult::factorizations`]. The exceptions are solves that end without
/// the minimum, by [`BvlsOptions::max_iter`] or by the limit of work, as a start
/// can reach the minimum within fewer steps. A start that needs more work than one
/// factorization of the whole design is given up, so that a poor one costs at
/// most about as much again as the solve without it.
///
/// ```
/// use trust_region_least_squares::lsq_linear::{lsq_linear_bvls, BvlsOptions};
///
/// let fit = lsq_linear_bvls(&[1.0, 0.0, 0.0, 1.0], &[4.0, -1.0], 2, 2,
///     &[0.0, 0.0], &[2.0, f64::INFINITY], &BvlsOptions::default())?;
/// assert_eq!(fit.x, [2.0, 0.0]);
/// # Ok::<(), trust_region_least_squares::lsq_linear::LinearLeastSquaresError>(())
/// ```
pub fn lsq_linear_bvls(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    lb: &[f64],
    ub: &[f64],
    options: &BvlsOptions,
) -> Result<BvlsResult, LinearLeastSquaresError> {
    validate_design(a, b, m, n)?;
    validate_bounds(lb, ub, n)?;
    if !options.tol.is_finite() || options.tol <= 0.0 {
        return Err(invalid("tol", "must be positive and finite"));
    }
    if options.max_iter == Some(0) {
        return Err(invalid("max_iter", "must be positive"));
    }
    let problem = Problem { a, b, m, n, lb, ub };
    let mut effort = Effort::default();
    if let Some(start) = &options.start {
        let (x, mask) = problem.start(start)?;
        effort.allowed = Some(1.0);
        let warm = problem.iterate(x, mask, options, &mut effort).ok();
        if let Some(fit) = warm.and_then(|fit| problem.finish(fit)) {
            return fit;
        }
        effort.allowed = None;
    }
    let cold = problem.solve_cold(options, &mut effort).ok();
    if let Some(fit) = &cold {
        if fit.status == BvlsStatus::IterationLimit && options.max_iter.is_some() {
            return result(fit.clone());
        }
    }
    if let Some(fit) = cold.and_then(|fit| problem.finish(fit)) {
        return fit;
    }
    let (fit, exact) = problem.solve_exact(&mut effort)?;
    problem.report(&fit, exact)
}

type Error = LinearLeastSquaresError;

pub(crate) fn invalid(argument: &'static str, reason: &'static str) -> Error {
    Error::InvalidArgument { argument, reason }
}

pub(crate) fn numerical(operation: &'static str) -> Error {
    Error::NumericalFailure { operation }
}

pub(crate) fn validate_design(a: &[f64], b: &[f64], m: usize, n: usize) -> Result<(), Error> {
    if n > isize::MAX as usize / size_of::<f64>() {
        return Err(invalid(
            "n",
            "parameter vector exceeds the maximum allocation size",
        ));
    }
    if m.checked_mul(n) != Some(a.len()) {
        return Err(invalid("a", "length must be m times n"));
    }
    if b.len() != m {
        return Err(invalid("b", "length must be m"));
    }
    if !a.iter().all(|x| x.is_finite()) {
        return Err(invalid("a", "entries must be finite"));
    }
    if !b.iter().all(|x| x.is_finite()) {
        return Err(invalid("b", "entries must be finite"));
    }
    Ok(())
}

pub(crate) fn validate_bounds(lb: &[f64], ub: &[f64], n: usize) -> Result<(), Error> {
    if lb.len() != n || lb.iter().any(|x| x.is_nan() || *x == f64::INFINITY) {
        return Err(invalid(
            "lb",
            "expected n finite values or negative infinities",
        ));
    }
    if ub.len() != n || ub.iter().any(|x| x.is_nan() || *x == f64::NEG_INFINITY) {
        return Err(invalid(
            "ub",
            "expected n finite values or positive infinities",
        ));
    }
    if lb.iter().zip(ub).any(|(l, u)| l > u) {
        return Err(invalid(
            "lb",
            "each lower bound must be at most its upper bound",
        ));
    }
    Ok(())
}

/// The exact minimum of a non-negative fit, if the free parameters of a
/// solution in binary64 are nearly those of the minimum. Without a solution they come
/// from active-set steps with exact decisions.
pub(crate) fn certify_nonnegative(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    x: Option<&[f64]>,
    factorizations: &mut usize,
) -> Option<certificate::Fit> {
    let (lb, ub) = (vec![0.0; n], vec![f64::INFINITY; n]);
    let problem = Problem {
        a,
        b,
        m,
        n,
        lb: &lb,
        ub: &ub,
    };
    let fit = if let Some(x) = x {
        let mask: Vec<_> = x.iter().map(|&x| -i8::from(x == 0.0)).collect();
        problem.settle(x, &mask)
    } else {
        let mut effort = Effort {
            factorizations: *factorizations,
            allowed: None,
        };
        let (_, fit) = problem.solve_exact(&mut effort).ok()?;
        *factorizations = effort.factorizations;
        Some(fit)
    };
    fit
}

/// The parameters that a starting point of a non-negative fit leaves free.
pub(crate) fn free_nonnegative(start: &LeastSquaresStart, n: usize) -> Result<Vec<usize>, Error> {
    let problem = Problem {
        a: &[],
        b: &[],
        m: 0,
        n,
        lb: &vec![0.0; n],
        ub: &vec![f64::INFINITY; n],
    };
    problem.start(start).map(|(_, mask)| free_indices(&mask))
}

fn half_square(values: &[f64]) -> f64 {
    let square = NetlibNumerics
        .dot(values, values)
        .expect("finite residual")
        .expect("dense dot product");
    if square.is_finite() {
        0.5 * square
    } else {
        exact_dot(values.iter().map(|&r| (0.5 * r, r)))
    }
}

/// The least-squares solution by modified Gram–Schmidt steps on the design with
/// the right-hand side as its last column. Nearly dependent columns have none.
fn independent_solution(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    const LEAST: f64 = 1e-10;
    if n == 0 || n > b.len() {
        return None;
    }
    let width = n + 1;
    let mut q = Vec::with_capacity(b.len() * width);
    for (row, &b) in a.chunks_exact(n).zip(b) {
        q.extend_from_slice(row);
        q.push(b);
    }
    let square = |q: &[f64], k: usize| q.chunks_exact(width).map(|q| q[k] * q[k]).sum::<f64>();
    let squares: Vec<_> = (0..n).map(|k| square(&q, k)).collect();
    let mut r = vec![0.0; n * width];
    for (k, r) in r.chunks_exact_mut(width).enumerate() {
        let size = square(&q, k);
        // A comparison with a NaN fails.
        if !(size.is_normal() && size > LEAST * LEAST * squares[k] && squares[k].is_finite()) {
            return None;
        }
        r[k] = size.sqrt();
        for q in q.chunks_exact(width) {
            let x = q[k] / r[k];
            for (r, q) in r[k + 1..].iter_mut().zip(&q[k + 1..]) {
                *r += x * q;
            }
        }
        for q in q.chunks_exact_mut(width) {
            let x = q[k] / r[k];
            for (q, r) in q[k + 1..].iter_mut().zip(&r[k + 1..]) {
                *q -= x * r;
            }
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let row = &r[k * width..(k + 1) * width];
        let sum = (k + 1..n).fold(row[n], |sum, j| sum - row[j] * x[j]);
        x[k] = sum / row[k];
    }
    x.iter().all(|x| x.is_finite()).then_some(x)
}

/// Those of the columns that Gram–Schmidt steps in `f64`, in the given order,
/// leave with a small part of their norm.
fn nearly_dependent_columns(
    a: impl Fn(usize, usize) -> f64,
    m: usize,
    columns: &[usize],
) -> Vec<usize> {
    const LEAST: f64 = 1e-12;
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut near = Vec::new();
    for &j in columns {
        let most = (0..m).fold(0.0, |max: f64, i| max.max(a(i, j).abs()));
        let mut column: Vec<_> = (0..m).map(|i| a(i, j) / most).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let whole = dot(&column, &column).sqrt();
        for q in &basis {
            let part = dot(q, &column);
            for (x, q) in column.iter_mut().zip(q) {
                *x -= part * q;
            }
        }
        let rest = dot(&column, &column).sqrt();
        if rest > LEAST * whole {
            column.iter_mut().for_each(|x| *x /= rest);
            basis.push(column);
        } else {
            near.push(j);
        }
    }
    near
}

/// Factorizations of a solve, and the work a warm start may spend on them.
#[derive(Default)]
struct Effort {
    factorizations: usize,
    /// Remaining work in units of one factorization of the whole design.
    allowed: Option<f64>,
}

struct Problem<'a> {
    a: &'a [f64],
    b: &'a [f64],
    m: usize,
    n: usize,
    lb: &'a [f64],
    ub: &'a [f64],
}

impl Problem<'_> {
    fn solve_cold(&self, options: &BvlsOptions, effort: &mut Effort) -> Result<BvlsResult, Error> {
        let (n, lb, ub) = (self.n, self.lb, self.ub);
        effort.factorizations += 1;
        let mut x = independent_solution(self.a, self.b, n)
            .map_or_else(|| least_squares(self.a, self.b, self.m, n, -1.0), Ok)
            .map_err(|_| numerical("unconstrained solve"))?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(numerical("unconstrained solve"));
        }
        let mut mask = vec![0; n];
        let fit = if (0..n).all(|i| lb[i] <= x[i] && x[i] <= ub[i] && lb[i] != ub[i]) {
            self.evaluate(x, mask, 0, effort.factorizations, BvlsStatus::Unconstrained)?
        } else {
            for i in 0..n {
                if x[i] <= lb[i] {
                    x[i] = lb[i];
                    mask[i] = -1;
                }
                if x[i] >= ub[i] && lb[i] != ub[i] {
                    x[i] = ub[i];
                    mask[i] = 1;
                } else if lb[i] == ub[i] {
                    x[i] = lb[i];
                    mask[i] = -1;
                }
            }
            self.iterate(x, mask, options, effort)?
        };
        Ok(fit)
    }

    /// The exact minimum, if the working set of a fit is that of the minimum or
    /// close to it.
    fn finish(&self, fit: BvlsResult) -> Option<Result<BvlsResult, Error>> {
        let exact = self.settle(&fit.x, &fit.active_mask)?;
        Some(self.report(&fit, exact))
    }

    /// The exact minimum with the counts of a fit.
    fn report(&self, fit: &BvlsResult, exact: certificate::Fit) -> Result<BvlsResult, Error> {
        let status = if exact.mask.iter().all(|&side| side == 0) {
            BvlsStatus::Unconstrained
        } else {
            BvlsStatus::Optimality
        };
        result(BvlsResult {
            x: exact.x,
            cost: exact.cost,
            fun: exact.fun,
            optimality: 0.0,
            active_mask: exact.mask,
            nit: fit.nit,
            factorizations: fit.factorizations,
            status,
        })
    }

    /// The minimum by active-set steps with exact decisions, starting from zero
    /// parameters.
    fn solve_exact(&self, effort: &mut Effort) -> Result<(BvlsResult, certificate::Fit), Error> {
        let (m, n) = (self.m as f64, self.n as f64);
        let work = m * n * n + 4.0 * n * n * n;
        let bounds = self.lb.iter().chain(self.ub);
        let primes = Primes::of_numbers(self.a.iter().chain(self.b).chain(bounds));
        let mut last = None;
        let solved = with_enough_limbs!(
            self.n,
            work,
            primes,
            solve_exactly(self, effort.factorizations, &mut last)
        );
        let (fit, exact) = (solved.ok().flatten()).ok_or_else(|| numerical("bounded solution"))?;
        effort.factorizations = fit.factorizations;
        Ok((fit, exact))
    }

    fn start(&self, start: &LeastSquaresStart) -> Result<(Vec<f64>, Vec<i8>), Error> {
        match start {
            LeastSquaresStart::Parameters(values) => {
                if values.len() != self.n || values.iter().any(|x| !x.is_finite()) {
                    return Err(invalid("start", "expected n finite parameter values"));
                }
                let mut mask = vec![0; self.n];
                let mut x = values.clone();
                for i in 0..self.n {
                    if x[i] <= self.lb[i] || self.lb[i] == self.ub[i] {
                        (x[i], mask[i]) = (self.lb[i], -1);
                    } else if x[i] >= self.ub[i] {
                        (x[i], mask[i]) = (self.ub[i], 1);
                    }
                }
                Ok((x, mask))
            }
            LeastSquaresStart::ActiveMask(active) => {
                if active.len() != self.n {
                    return Err(invalid("start", "active mask must have length n"));
                }
                let mut mask = active.clone();
                let mut x = vec![0.0; self.n];
                for i in 0..self.n {
                    x[i] = match active[i] {
                        -1 if self.lb[i].is_finite() => self.lb[i],
                        0 => f64_min(f64_max(0.0, self.lb[i]), self.ub[i]),
                        1 if self.ub[i].is_finite() => self.ub[i],
                        _ => {
                            return Err(invalid(
                                "start",
                                "mask selects an absent bound or an invalid side",
                            ))
                        }
                    };
                    if self.lb[i] == self.ub[i] {
                        mask[i] = -1;
                    }
                }
                Ok((x, mask))
            }
        }
    }

    fn free_solution(
        &self,
        x: &[f64],
        mask: &[i8],
        free: &[usize],
        effort: &mut Effort,
    ) -> Result<Vec<f64>, Error> {
        if let Some(allowed) = &mut effort.allowed {
            let work = |n: usize| {
                let (short, long) = (self.m.min(n) as f64, self.m.max(n) as f64);
                short * short * long
            };
            *allowed -= work(free.len()) / work(self.n);
            if *allowed < 0.0 || free.len() == self.n {
                return Err(numerical("warm start"));
            }
        }
        effort.factorizations += 1;
        let mut a_free = Vec::with_capacity(self.m * free.len());
        for i in 0..self.m {
            for &j in free {
                a_free.push(self.a[i * self.n + j]);
            }
        }
        let active: Vec<_> = x
            .iter()
            .zip(mask)
            .map(|(&x, &s)| x * f64::from(s != 0))
            .collect();
        let rhs = self.residual(&active, true)?;
        let rcond = f64::EPSILON * self.m.max(free.len()) as f64;
        let solution = independent_solution(&a_free, &rhs, free.len())
            .map_or_else(
                || least_squares(&a_free, &rhs, self.m, free.len(), rcond),
                Ok,
            )
            .map_err(|_| numerical("free-set solve"))?;
        if solution.iter().any(|v| !v.is_finite()) {
            return Err(numerical("free-set solve"));
        }
        Ok(solution)
    }

    fn residual(&self, x: &[f64], reverse: bool) -> Result<Vec<f64>, Error> {
        if !x.iter().all(|x| x.is_finite()) {
            return Err(numerical("residual"));
        }
        let mut y = if self.n == 0 || self.m == 0 {
            vec![0.0; self.m]
        } else {
            NetlibNumerics
                .row_major_matvec(self.a, self.m, self.n, x, false)
                .expect("validated matrix and parameter lengths")
                .expect("dense matrix product")
        };
        for (i, (value, &b)) in y.iter_mut().zip(self.b).enumerate() {
            *value = if reverse { b - *value } else { *value - b };
            if !value.is_finite() {
                let row = &self.a[i * self.n..(i + 1) * self.n];
                let residual = exact_dot(
                    row.iter()
                        .copied()
                        .zip(x.iter().copied())
                        .chain([(-b, 1.0)]),
                );
                *value = if reverse { -residual } else { residual };
            }
        }
        if y.iter().all(|y| y.is_finite()) {
            Ok(y)
        } else {
            Err(numerical("residual"))
        }
    }

    fn measure(&self, x: &[f64]) -> Result<(Vec<f64>, f64, Vec<f64>), Error> {
        let fun = self.residual(x, false)?;
        let cost = half_square(&fun);
        let mut g = if self.m == 0 || self.n == 0 {
            vec![0.0; self.n]
        } else {
            NetlibNumerics
                .row_major_matvec(self.a, self.m, self.n, &fun, true)
                .expect("validated matrix and residual lengths")
                .expect("dense matrix product")
        };
        for (j, value) in g.iter_mut().enumerate() {
            if !value.is_finite() {
                *value = exact_dot((0..self.m).map(|i| (self.a[i * self.n + j], fun[i])));
            }
        }
        Ok((fun, cost, g))
    }

    fn optimality(&self, g: &[f64], mask: &[i8]) -> f64 {
        (0..self.n)
            .filter(|&i| self.lb[i] != self.ub[i])
            .map(|i| match mask[i] {
                0 => g[i].abs(),
                side => f64::from(side) * g[i],
            })
            .reduce(f64_max)
            .unwrap_or(0.0)
    }

    fn evaluate(
        &self,
        x: Vec<f64>,
        mask: Vec<i8>,
        nit: usize,
        factorizations: usize,
        status: BvlsStatus,
    ) -> Result<BvlsResult, Error> {
        let (fun, cost, g) = self.measure(&x)?;
        Ok(BvlsResult {
            optimality: self.optimality(&g, &mask),
            x,
            cost,
            fun,
            active_mask: mask,
            nit,
            factorizations,
            status,
        })
    }

    fn iterate(
        &self,
        mut x: Vec<f64>,
        mut mask: Vec<i8>,
        options: &BvlsOptions,
        effort: &mut Effort,
    ) -> Result<BvlsResult, Error> {
        let mut iteration = 0usize;
        let mut metrics = self.measure(&x);
        loop {
            let free = free_indices(&mask);
            if free.is_empty() {
                break;
            }
            iteration += 1;
            let z = self.free_solution(&x, &mask, &free, effort)?;
            let mut hit = false;
            for (&i, value) in free.iter().zip(z) {
                if value < self.lb[i] {
                    (x[i], mask[i], hit) = (self.lb[i], -1, true);
                } else if value > self.ub[i] {
                    (x[i], mask[i], hit) = (self.ub[i], 1, true);
                } else {
                    x[i] = value;
                }
            }
            metrics = self.measure(&x);
            if !hit {
                break;
            }
        }
        let (mut fun, mut cost, mut g) = metrics?;
        let mut status = BvlsStatus::IterationLimit;
        let limit = options.max_iter.unwrap_or(self.n);
        let mut optimality = self.optimality(&g, &mask);
        let mut nit = iteration.saturating_add(1);
        for step in 0..limit {
            nit = iteration.saturating_add(step).saturating_add(1);
            if optimality < options.tol {
                status = BvlsStatus::Optimality;
            }
            if status != BvlsStatus::IterationLimit {
                break;
            }
            let mut largest = f64::NEG_INFINITY;
            let mut release = None;
            for i in 0..self.n {
                if self.lb[i] != self.ub[i] {
                    let value = if mask[i] == 0 {
                        0.0
                    } else {
                        g[i] * f64::from(mask[i])
                    };
                    if value > largest {
                        (largest, release) = (value, Some(i));
                    }
                }
            }
            let Some(release) = release else {
                break;
            };
            if effort.allowed.is_some() && largest <= 0.0 {
                status = BvlsStatus::Optimality;
                break;
            }
            mask[release] = 0;
            self.feasible_step(&mut x, &mut mask, effort)?;
            let next = self.measure(&x)?;
            if cost.is_finite() && cost - next.1 < options.tol * cost {
                status = BvlsStatus::CostChange;
            }
            (fun, cost, g) = next;
            optimality = self.optimality(&g, &mask);
        }
        // Interpolated steps can end one rounding error away from a bound.
        if self.confine(&mut x, &mask) {
            (fun, cost, g) = self.measure(&x)?;
            optimality = self.optimality(&g, &mask);
        }
        Ok(BvlsResult {
            x,
            cost,
            fun,
            optimality,
            active_mask: mask,
            nit,
            factorizations: effort.factorizations,
            status,
        })
    }

    /// Set active parameters to their bounds and move free ones outside their
    /// bounds onto the nearer bound. Returns whether a value changed.
    fn confine(&self, x: &mut [f64], mask: &[i8]) -> bool {
        let mut changed = false;
        for (i, x) in x.iter_mut().enumerate() {
            let (lb, ub) = (self.lb[i], self.ub[i]);
            let value = if mask[i] < 0 || *x < lb {
                lb
            } else if mask[i] > 0 || *x > ub {
                ub
            } else {
                *x
            };
            changed |= value != *x;
            *x = value;
        }
        changed
    }

    fn feasible_step(
        &self,
        x: &mut [f64],
        mask: &mut [i8],
        effort: &mut Effort,
    ) -> Result<(), Error> {
        loop {
            let free = free_indices(mask);
            let z = self.free_solution(x, mask, &free, effort)?;
            let mut hit = None;
            let mut alpha = f64::INFINITY;
            // SciPy concatenates lower-bound hits before upper-bound hits.
            for (side, bounds) in [(-1, self.lb), (1, self.ub)] {
                for (&i, &value) in free.iter().zip(&z) {
                    if (side == -1 && value < bounds[i]) || (side == 1 && value > bounds[i]) {
                        let delta = value - x[i];
                        let ratio = if delta.is_finite() {
                            (bounds[i] - x[i]) / delta
                        } else {
                            (0.5 * bounds[i] - 0.5 * x[i]) / (0.5 * value - 0.5 * x[i])
                        };
                        if ratio < alpha {
                            (alpha, hit) = (ratio, Some((i, side)));
                        }
                    }
                }
            }
            if let Some((index, side)) = hit {
                for (&i, value) in free.iter().zip(z) {
                    // The next step divides by the distance to a solution
                    // outside of the bounds, which is zero for a parameter that
                    // rounding moved there.
                    let next = x[i] * (1.0 - alpha) + alpha * value;
                    x[i] = f64_min(f64_max(next, self.lb[i]), self.ub[i]);
                }
                mask[index] = side;
                x[index] = if side < 0 {
                    self.lb[index]
                } else {
                    self.ub[index]
                };
            } else {
                for (&i, value) in free.iter().zip(z) {
                    x[i] = value;
                }
                return Ok(());
            }
        }
    }
}

/// A working set with the proof that it is that of the minimum. A set without
/// proof is `last`, and more limbs can lead to another one. If they do not, the
/// proof exceeds the limit of work, and there is no result.
fn solve_exactly<N: Number>(
    field: Field,
    problem: &Problem<'_>,
    factorizations: usize,
    last: &mut Option<(Vec<f64>, Vec<i8>)>,
) -> Result<Option<(BvlsResult, certificate::Fit)>, Lost> {
    let fit = ExactSolver::<N>::new(field, problem)?.solve(factorizations)?;
    let set = (fit.x.clone(), fit.active_mask.clone());
    if last.as_ref() == Some(&set) {
        return Ok(None);
    }
    if let Some(exact) = problem.confirm(&fit.x, &fit.active_mask) {
        return Ok(Some((fit, exact)));
    }
    *last = Some(set);
    Err(Lost)
}

/// A primal active-set method on the normal equations.
struct ExactSolver<N: Number> {
    field: Field,
    /// `AᵀA` and `Aᵀb`.
    normal: Vec<Vec<N>>,
    target: Vec<N>,
    /// The bounds that exist and differ from each other, with their sides.
    bounds: Vec<Vec<(i8, f64)>>,
    /// The last bound of each parameter, or the value that it started with.
    given: Vec<f64>,
    x: Vec<N>,
    mask: Vec<i8>,
    /// Free parameters with independent columns, the factor of their part of
    /// `AᵀA`, and the free parameters whose columns depend on them. The latter
    /// keep their values.
    basis: Vec<usize>,
    factor: Ldl<N>,
    dependent: Vec<usize>,
}

impl<N: Number> ExactSolver<N> {
    fn new(field: Field, problem: &Problem<'_>) -> Result<Self, Lost> {
        let (m, n) = (problem.m, problem.n);
        let numbers = |values: &[f64]| -> Vec<_> {
            values.iter().map(|&value| N::new(value, &field)).collect()
        };
        let a: Vec<_> = (0..m)
            .map(|i| numbers(&problem.a[i * n..(i + 1) * n]))
            .collect();
        let b = numbers(problem.b);
        let mut normal = vec![vec![N::zero(); n]; n];
        let mut target = vec![N::zero(); n];
        for (row, b) in a.iter().zip(&b) {
            for (i, x) in row.iter().enumerate().filter(|(_, x)| !x.is_exact_zero()) {
                target[i] = target[i].add(&x.mul(b));
                for (value, y) in normal[i].iter_mut().zip(&row[..=i]) {
                    *value = value.add(&x.mul(y));
                }
            }
        }
        for i in 0..n {
            for j in 0..i {
                normal[j][i] = normal[i][j].clone();
            }
        }
        let (mut x, mut mask) = (vec![0.0; n], vec![0; n]);
        let mut bounds = vec![Vec::new(); n];
        for i in 0..n {
            let (lb, ub) = (problem.lb[i], problem.ub[i]);
            if lb >= 0.0 || lb == ub {
                (x[i], mask[i]) = (lb, -1);
            } else if ub <= 0.0 {
                (x[i], mask[i]) = (ub, 1);
            }
            if lb != ub {
                bounds[i] = [(-1, lb), (1, ub)]
                    .into_iter()
                    .filter(|(_, bound)| bound.is_finite())
                    .collect();
            }
        }
        let mut solver = Self {
            field,
            normal,
            target,
            bounds,
            x: numbers(&x),
            given: x,
            basis: Vec::new(),
            factor: Ldl::new(),
            dependent: Vec::new(),
            mask,
        };
        for i in 0..n {
            if solver.mask[i] == 0 {
                solver.admit(i)?;
            }
        }
        Ok(solver)
    }

    /// Add a free parameter.
    fn admit(&mut self, i: usize) -> Result<(), Lost> {
        let row = &self.normal[i];
        let column = self.basis.iter().map(|&j| row[j].clone()).collect();
        let border = self.factor.border(column, row[i].clone());
        if border.pivot.sign()? == Ordering::Equal {
            self.dependent.push(i);
        } else {
            self.factor.push(border)?;
            self.basis.push(i);
        }
        Ok(())
    }

    /// Fix a parameter of the basis at a bound.
    fn fix(&mut self, at: usize, side: i8, bound: f64) -> Result<(), Lost> {
        let i = self.basis.remove(at);
        self.factor.remove(at)?;
        if self.factor.first_loose().is_some() {
            self.factor = Ldl::new();
            for (k, &i) in self.basis.iter().enumerate() {
                let row = &self.normal[i];
                let column = self.basis[..k].iter().map(|&j| row[j].clone()).collect();
                self.factor
                    .push(self.factor.border(column, row[i].clone()))?;
            }
        }
        (self.x[i], self.mask[i], self.given[i]) = (N::new(bound, &self.field), side, bound);
        for j in std::mem::take(&mut self.dependent) {
            self.admit(j)?;
        }
        Ok(())
    }

    fn slope(&self, i: usize) -> N {
        dot(&self.normal[i], &self.x).sub(&self.target[i])
    }

    /// Minimize over the free parameters within the bounds. Each step that a
    /// bound cuts short fixes a parameter.
    fn descend(&mut self, factorizations: &mut usize) -> Result<(), Lost> {
        while !self.basis.is_empty() {
            *factorizations += 1;
            // The minimizer over the basis, which takes nothing from the error
            // bounds of its parameters so far.
            let mut fixed = self.x.clone();
            for &i in &self.basis {
                fixed[i] = N::zero();
            }
            let mut minimizer: Vec<_> = self
                .basis
                .iter()
                .map(|&i| self.target[i].sub(&dot(&self.normal[i], &fixed)))
                .collect();
            self.factor.solve(&mut minimizer);
            let step: Vec<_> = self
                .basis
                .iter()
                .zip(&minimizer)
                .map(|(&i, value)| value.sub(&self.x[i]))
                .collect();
            let mut share = N::new(1.0, &self.field);
            let mut hit: Option<(usize, i8, f64)> = None;
            for (k, &i) in self.basis.iter().enumerate() {
                let direction = match step[k].sign()? {
                    Ordering::Equal => continue,
                    Ordering::Less => -1,
                    Ordering::Greater => 1,
                };
                let Some((side, bound)) = self.bounds[i].iter().find(|(s, _)| *s == direction)
                else {
                    continue;
                };
                let room = N::new(*bound, &self.field).sub(&self.x[i]);
                let excess = room.sub(&step[k].mul(&share)).sign()?;
                let earlier = hit.as_ref().is_some_and(|(j, ..)| i < self.basis[*j]);
                if (excess != Ordering::Equal && (excess == Ordering::Less) == (direction == 1))
                    || (excess == Ordering::Equal && earlier)
                {
                    share = room.mul(&step[k].recip()?);
                    hit = Some((k, *side, *bound));
                }
            }
            let Some((at, side, bound)) = hit else {
                for (&i, value) in self.basis.iter().zip(&minimizer) {
                    self.x[i] = value.clone();
                }
                break;
            };
            for (&i, step) in self.basis.iter().zip(&step) {
                self.x[i] = self.x[i].add(&share.mul(step));
            }
            self.fix(at, side, bound)?;
        }
        Ok(())
    }

    /// Between two releases the cost decreases, so no free set returns.
    fn solve(mut self, mut factorizations: usize) -> Result<BvlsResult, Lost> {
        let n = self.x.len();
        let mut iteration = 0usize;
        loop {
            self.descend(&mut factorizations)?;
            let slopes: Vec<_> = (0..n).map(|i| self.slope(i)).collect();
            let mut largest = N::zero();
            let mut release = None;
            for (i, slope) in slopes.iter().enumerate() {
                if self.mask[i] != 0 && !self.bounds[i].is_empty() {
                    let violation = if self.mask[i] < 0 {
                        slope.clone().neg()
                    } else {
                        slope.clone()
                    };
                    if violation.order(&largest)? == Ordering::Greater {
                        (largest, release) = (violation, Some(i));
                    }
                }
            }
            if let Some(i) = release {
                self.mask[i] = 0;
                self.admit(i)?;
                iteration += 1;
                continue;
            }
            // Dependent parameters keep the values that they started with, and
            // the others follow from them and the mask.
            let mut x = vec![0.0; n];
            for &i in &self.dependent {
                x[i] = self.given[i];
            }
            return Ok(BvlsResult {
                x,
                cost: 0.0,
                fun: Vec::new(),
                optimality: 0.0,
                active_mask: self.mask,
                nit: iteration.saturating_add(1),
                factorizations,
                status: BvlsStatus::Optimality,
            });
        }
    }
}

fn free_indices(mask: &[i8]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &s)| (s == 0).then_some(i))
        .collect()
}

/// Refuse results out of the range of binary64.
fn result(fit: BvlsResult) -> Result<BvlsResult, Error> {
    let mut numbers = fit.x.iter().chain(&fit.fun);
    if fit.cost.is_finite() && fit.optimality.is_finite() && numbers.all(|v| v.is_finite()) {
        Ok(fit)
    } else {
        Err(numerical("bounded solution"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exact::Wide;

    #[test]
    fn a_wrong_zero_never_becomes_a_result() {
        // The first two rows differ by a multiple of the prime 2^63 - 25.
        let a = [
            1.0,
            -2.0,
            1.0295115178936058e-84,
            1.0,
            -2.0,
            1.0,
            -2.0,
            2.7904965607477417e-102,
            1.0,
            -2.0,
            2.0,
            3.0,
            -2.0,
            3.0,
            -3.0,
        ];
        let (low, high) = (f64::NEG_INFINITY, f64::INFINITY);
        let problem = Problem {
            a: &a,
            b: &[-1.0, -3.0, -2.0],
            m: 3,
            n: 5,
            lb: &[-3.0, -1.0, low, -1.0, low],
            ub: &[3.0, -1.0, high, 1.0, 1.0],
        };
        let expected = [-3.0, -1.0, -3.5, 1.0, 1.0];
        let field = Field::new((1 << 63) - 25);
        let mut last = None;
        for fit in [
            solve_exactly::<Wide<4>>(field, &problem, 0, &mut last),
            solve_exactly::<Wide<8>>(field, &problem, 0, &mut last),
            solve_exactly::<Wide<16>>(field, &problem, 0, &mut last),
        ] {
            if let Ok(Some((_, fit))) = fit {
                assert_eq!(fit.x, expected);
            }
        }
        let fit = problem.solve_exact(&mut Effort::default());
        assert!(fit.is_ok_and(|(_, fit)| fit.x == expected));
    }
}
