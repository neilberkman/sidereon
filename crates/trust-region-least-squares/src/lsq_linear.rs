//! Dense bounded-variable linear least squares.

#![allow(clippy::too_many_arguments)]

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::netlib::{least_squares, reference_norm};
use crate::portable::{f64_max, f64_min};
use crate::rational::{self as exact, rational, Rational};
use crate::trf::{exact_dot, exact_dot_accumulator, HostNumerics};
use crate::NetlibNumerics;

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
    /// Absolute optimality and relative cost tolerance without a starting point.
    /// The default is 1e-10.
    /// With a starting point, the solver reoptimizes the free variables and
    /// uses exact gradient signs when deciding which active bounds to release.
    pub tol: f64,
    /// Maximum main-loop iterations. By default this is the number of variables.
    /// The iterations required to initialize a feasible active set are additional.
    pub max_iter: Option<usize>,
    /// Optional parameters or active bounds from a related solve.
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
}

/// Starting data for bounded or non-negative least squares.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum LeastSquaresStart {
    /// Finite parameter values. The solver projects them onto the bounds.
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
    /// Maximum violation of the first-order conditions.
    pub optimality: f64,
    /// Lower (-1), free (0), and upper (+1) variables. An active variable
    /// equals its bound. A fixed variable is marked -1. The unconstrained
    /// shortcut reports an all-zero mask.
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
/// No returned parameter lies outside its bounds, and a parameter that
/// [`BvlsResult::active_mask`] marks active equals its bound exactly. This rule
/// comes before agreement with SciPy's `lsq_linear`, whose interpolated steps
/// can end one rounding error away from a bound. Where a bound cuts a step
/// short without lowering the cost and the slope at an active bound still
/// favors its release, the solve continues in exact arithmetic instead of
/// stopping there as SciPy does.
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
    if let Some(start) = &options.start {
        let (x, mask) = problem.start(start)?;
        return problem.solve_warm(x, mask, options.max_iter.unwrap_or(n));
    }
    let Ok(mut x) = least_squares(a, b, m, n, -1.0) else {
        return problem.recover(options);
    };
    if x.iter().any(|v| !v.is_finite()) {
        return problem.recover(options);
    }
    if (0..n).all(|i| lb[i] <= x[i] && x[i] <= ub[i] && lb[i] != ub[i]) {
        if !problem.resolves(&x) {
            return problem.recover(options);
        }
        return match problem.evaluate(x, vec![0; n], 0, 1, BvlsStatus::Unconstrained) {
            Err(Error::NumericalFailure { .. }) => problem.recover(options),
            fit => fit,
        };
    }

    let mut mask = vec![0; n];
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
    match problem.iterate(x, mask, options) {
        Err(Error::NumericalFailure { .. }) => problem.recover(options),
        fit => fit,
    }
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

pub(crate) fn recover_nonnegative(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    limit: usize,
) -> Result<(Vec<f64>, f64, usize), Error> {
    let lb = vec![0.0; n];
    let ub = vec![f64::INFINITY; n];
    let problem = Problem {
        a,
        b,
        m,
        n,
        lb: &lb,
        ub: &ub,
    };
    let fit = problem.recover_from_zero(limit)?;
    if fit.status == BvlsStatus::IterationLimit {
        return Err(Error::IterationLimit { limit });
    }
    let fun: Vec<_> = (0..m)
        .map(|i| {
            let residual = a[i * n..(i + 1) * n]
                .iter()
                .zip(&fit.x)
                .map(|(&a, x)| rational(a) * x)
                .sum::<Rational>()
                - rational(b[i]);
            residual.to_f64().unwrap()
        })
        .collect();
    let x = fit.parameters()?;
    let norm = reference_norm(&fun);
    if norm.is_finite() {
        Ok((x, norm, fit.factorizations))
    } else {
        Err(numerical("residual norm"))
    }
}

struct Problem<'a> {
    a: &'a [f64],
    b: &'a [f64],
    m: usize,
    n: usize,
    lb: &'a [f64],
    ub: &'a [f64],
}

struct ExactFit {
    x: Vec<Rational>,
    gradient: Vec<Rational>,
    mask: Vec<i8>,
    nit: usize,
    factorizations: usize,
    status: BvlsStatus,
}

impl ExactFit {
    fn parameters(&self) -> Result<Vec<f64>, Error> {
        let x: Vec<_> = self.x.iter().map(|v| v.to_f64().unwrap()).collect();
        if x.iter().all(|x| x.is_finite()) {
            Ok(x)
        } else {
            Err(numerical("bounded solution"))
        }
    }
}

impl Problem<'_> {
    fn recover(&self, options: &BvlsOptions) -> Result<BvlsResult, Error> {
        let limit = options.max_iter.unwrap_or_else(|| self.n.saturating_mul(3));
        self.finish_exact(self.recover_from_zero(limit)?)
    }

    fn finish_exact(&self, fit: ExactFit) -> Result<BvlsResult, Error> {
        let mut x = fit.parameters()?;
        self.confine(&mut x, &fit.mask);
        let (fun, cost, _) = self.measure(&x)?;
        let optimality = (0..self.n)
            .filter(|&i| self.lb[i] != self.ub[i])
            .map(|i| match fit.mask[i] {
                -1 => -&fit.gradient[i],
                1 => fit.gradient[i].clone(),
                _ => fit.gradient[i].abs(),
            })
            .max()
            .unwrap_or_default()
            .to_f64()
            .unwrap();
        result(
            x,
            cost,
            fun,
            optimality,
            fit.mask,
            fit.nit,
            fit.factorizations,
            fit.status,
        )
    }

    fn recover_from_zero(&self, limit: usize) -> Result<ExactFit, Error> {
        let (x, mask) = self.start(&LeastSquaresStart::Parameters(vec![0.0; self.n]))?;
        self.solve_exact(x, mask, limit, 1)
    }

    fn solve_warm(&self, x: Vec<f64>, mask: Vec<i8>, limit: usize) -> Result<BvlsResult, Error> {
        let mut factorizations = 0;
        // An interior solution needs only a free solve. With active bounds,
        // exact slopes on the free minimizer distinguish genuine descent
        // from cancellation in the residual or a nearly dependent column.
        if mask.iter().all(|&side| side == 0) {
            factorizations = usize::from(self.n > 0);
            if let Ok(z) = least_squares(self.a, self.b, self.m, self.n, -1.0) {
                if (0..self.n).all(|i| self.lb[i] < z[i] && z[i] < self.ub[i]) && self.resolves(&z)
                {
                    if let Ok(fit) = self.evaluate(
                        z,
                        mask.clone(),
                        1 + factorizations,
                        factorizations,
                        BvlsStatus::Optimality,
                    ) {
                        return Ok(fit);
                    }
                }
            }
        }
        self.finish_exact(self.solve_exact(x, mask, limit, factorizations)?)
    }

    fn solve_exact(
        &self,
        x: Vec<f64>,
        mut mask: Vec<i8>,
        limit: usize,
        mut factorizations: usize,
    ) -> Result<ExactFit, Error> {
        let columns: Vec<Vec<_>> = (0..self.n)
            .map(|j| (0..self.m).map(|i| self.a[i * self.n + j]).collect())
            .collect();
        // The common denominator is the unit of the exact dot accumulator.
        let unit: BigInt = BigInt::from(1) << 2148;
        let dot = |a: &[f64], b: &[f64]| {
            Rational::new(
                exact_dot_accumulator(a.iter().copied().zip(b.iter().copied())),
                unit.clone(),
            )
        };
        let mut normal = vec![vec![Rational::zero(); self.n]; self.n];
        for (i, column) in columns.iter().enumerate() {
            for (j, other) in columns[..=i].iter().enumerate() {
                let value = dot(column, other);
                normal[j][i] = value.clone();
                normal[i][j] = value;
            }
        }
        let target: Vec<_> = columns.iter().map(|col| dot(col, self.b)).collect();
        let mut x: Vec<_> = x.into_iter().map(rational).collect();
        let lower: Vec<_> = self.lb.iter().map(|&v| Rational::from_float(v)).collect();
        let upper: Vec<_> = self.ub.iter().map(|&v| Rational::from_float(v)).collect();
        let one = rational(1.0);
        for iteration in 0..=limit {
            loop {
                let free = free_indices(&mask);
                if free.is_empty() {
                    break;
                }
                // Solve for the step so that nonpivot coordinates keep their
                // current values. Form the entire slope before converting to
                // binary64 so that cancellations preserve small derivatives.
                let rows = free
                    .iter()
                    .map(|&i| {
                        let rhs = &target[i] - exact::dot(&normal[i], &x);
                        free.iter()
                            .map(|&j| normal[i][j].clone())
                            .chain([rhs])
                            .collect()
                    })
                    .collect();
                let step = exact::solve(rows, free.len())
                    .ok_or_else(|| numerical("exact free-set solve"))?;
                let z: Vec<_> = free.iter().zip(step).map(|(&i, d)| &x[i] + d).collect();
                factorizations += 1;
                let mut alpha = one.clone();
                let mut hit = None;
                for (&i, value) in free.iter().zip(&z) {
                    for (side, bound) in [(-1, &lower[i]), (1, &upper[i])] {
                        if let Some(bound) = bound {
                            if (side == -1 && value < bound) || (side == 1 && value > bound) {
                                let step = (bound - &x[i]) / (value - &x[i]);
                                if step < alpha {
                                    (alpha, hit) = (step, Some((i, side)));
                                }
                            }
                        }
                    }
                }
                for (&i, value) in free.iter().zip(z) {
                    x[i] = &x[i] + &alpha * (value - &x[i]);
                }
                if let Some((i, side)) = hit {
                    mask[i] = side;
                } else {
                    break;
                }
            }
            let g: Vec<_> = normal
                .iter()
                .zip(&target)
                .map(|(row, rhs)| exact::dot(row, &x) - rhs)
                .collect();
            let mut largest = Rational::zero();
            let mut release = None;
            for (i, slope) in g.iter().enumerate() {
                if mask[i] != 0 && self.lb[i] != self.ub[i] {
                    let violation = if mask[i] < 0 { -slope } else { slope.clone() };
                    if violation > largest {
                        (largest, release) = (violation, Some(i));
                    }
                }
            }
            if let Some(i) = release.filter(|_| iteration < limit) {
                mask[i] = 0;
                continue;
            }
            let status = if release.is_some() {
                BvlsStatus::IterationLimit
            } else {
                BvlsStatus::Optimality
            };
            return Ok(ExactFit {
                x,
                gradient: g,
                mask,
                nit: iteration.saturating_add(1),
                factorizations,
                status,
            });
        }
        unreachable!("the last recovery iteration returns a result")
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

    fn free_solution(&self, x: &[f64], mask: &[i8], free: &[usize]) -> Result<Vec<f64>, Error> {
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
        let rhs = self.residual(&active, true);
        if !rhs.iter().all(|v| v.is_finite()) {
            return Err(numerical("free-set right-hand side"));
        }
        let rcond = f64::EPSILON * self.m.max(free.len()) as f64;
        let solution = least_squares(&a_free, &rhs, self.m, free.len(), rcond)
            .map_err(|_| numerical("free-set solve"))?;
        if solution.iter().any(|v| !v.is_finite()) {
            return Err(numerical("free-set solve"));
        }
        Ok(solution)
    }

    fn residual(&self, x: &[f64], reverse: bool) -> Vec<f64> {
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
        y
    }

    fn measure(&self, x: &[f64]) -> Result<(Vec<f64>, f64, Vec<f64>), Error> {
        let fun = self.residual(x, false);
        if fun.iter().any(|v| !v.is_finite()) {
            return Err(numerical("residual"));
        }
        let norm2 = NetlibNumerics
            .dot(&fun, &fun)
            .expect("finite residual")
            .expect("dense dot product");
        let cost = if norm2.is_finite() {
            0.5 * norm2
        } else {
            exact_dot(fun.iter().map(|&r| (0.5 * r, r)))
        };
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
        let optimality = self.optimality(&g, &mask);
        result(x, cost, fun, optimality, mask, nit, factorizations, status)
    }

    fn iterate(
        &self,
        mut x: Vec<f64>,
        mut mask: Vec<i8>,
        options: &BvlsOptions,
    ) -> Result<BvlsResult, Error> {
        let mut factorizations = 1;
        let mut iteration = 0usize;
        let mut metrics = self.measure(&x);
        loop {
            let free = free_indices(&mask);
            if free.is_empty() {
                break;
            }
            iteration += 1;
            factorizations += 1;
            let z = self.free_solution(&x, &mask, &free)?;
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
            mask[release] = 0;
            let solves = self.feasible_step(&mut x, &mut mask)?;
            factorizations += solves;
            let next = self.measure(&x)?;
            if cost.is_finite() && cost - next.1 < options.tol * cost {
                status = BvlsStatus::CostChange;
            }
            (fun, cost, g) = next;
            optimality = self.optimality(&g, &mask);
            // A step that a bound cut short gains nothing without being at a
            // minimum of its working set.
            if status == BvlsStatus::CostChange
                && solves > 1
                && optimality >= options.tol
                && self.releasable(&x, &g, &mask)
            {
                return Err(numerical("active-set progress"));
            }
        }
        // Interpolated steps can end one rounding error away from a bound.
        if self.confine(&mut x, &mask) {
            (fun, cost, g) = self.measure(&x)?;
            optimality = self.optimality(&g, &mask);
        }
        result(x, cost, fun, optimality, mask, nit, factorizations, status)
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

    /// Whether the terms of the residual are small enough for their rounding
    /// errors to be negligible next to the data. The rank test can keep a
    /// singular value that is only rounding error, which gives huge parameters.
    fn resolves(&self, x: &[f64]) -> bool {
        let limit = reference_norm(self.b) / f64::EPSILON.sqrt();
        (0..self.n).all(|j| {
            let column: Vec<_> = (0..self.m).map(|i| self.a[i * self.n + j]).collect();
            x[j].abs() * reference_norm(&column) <= limit
        })
    }

    /// Whether an active bound has a slope that favors its release by more
    /// than the rounding error of the gradient.
    fn releasable(&self, x: &[f64], g: &[f64], mask: &[i8]) -> bool {
        let size: Vec<f64> = (0..self.m)
            .map(|i| {
                let row = &self.a[i * self.n..(i + 1) * self.n];
                row.iter()
                    .zip(x)
                    .fold(self.b[i].abs(), |sum, (a, x)| sum + (a * x).abs())
            })
            .collect();
        let unit = 4.0 * f64::EPSILON * (self.m + self.n) as f64;
        (0..self.n).any(|j| {
            let error =
                (0..self.m).fold(0.0, |sum, i| sum + self.a[i * self.n + j].abs() * size[i]);
            mask[j] != 0 && self.lb[j] != self.ub[j] && f64::from(mask[j]) * g[j] > unit * error
        })
    }

    fn feasible_step(&self, x: &mut [f64], mask: &mut [i8]) -> Result<usize, Error> {
        let mut factorizations = 0;
        loop {
            let free = free_indices(mask);
            factorizations += 1;
            let z = self.free_solution(x, mask, &free)?;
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
                    x[i] = x[i] * (1.0 - alpha) + alpha * value;
                }
                mask[index] = side;
            } else {
                for (&i, value) in free.iter().zip(z) {
                    x[i] = value;
                }
                return Ok(factorizations);
            }
        }
    }
}

fn free_indices(mask: &[i8]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter_map(|(i, &s)| (s == 0).then_some(i))
        .collect()
}

fn result(
    x: Vec<f64>,
    cost: f64,
    fun: Vec<f64>,
    optimality: f64,
    active_mask: Vec<i8>,
    nit: usize,
    factorizations: usize,
    status: BvlsStatus,
) -> Result<BvlsResult, Error> {
    if cost.is_finite() && optimality.is_finite() && x.iter().all(|v| v.is_finite()) {
        Ok(BvlsResult {
            x,
            cost,
            fun,
            optimality,
            active_mask,
            nit,
            factorizations,
            status,
        })
    } else {
        Err(numerical("bounded solution"))
    }
}
