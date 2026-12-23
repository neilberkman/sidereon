//! Goldfarb–Idnani active-set solver for small dense convex quadratic programs.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::BTreeSet;

use nalgebra::DMatrix;

use crate::lsq_linear::{validate_bounds, LinearLeastSquaresError};
use crate::portable::{f64_max, f64_min, Portable};
use crate::trf::exact_dot;

mod certificate;
mod recovery;

use recovery::Curvature;

/// Termination and validation errors for dense quadratic programming.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum QpError {
    InvalidArgument {
        argument: &'static str,
        reason: &'static str,
    },
    Infeasible,
    Unbounded,
    NonConvex,
    /// The Hessian is positive semidefinite and the problem has a finite minimum.
    SemidefiniteHessian,
    /// The active set repeated in finite precision. [`solve_dense_qp`] resolves
    /// such a repetition with exact decisions and does not return it.
    Cycling,
    /// The total number of active-set additions and deletions reached the limit.
    StepLimit {
        limit: usize,
    },
    /// The solution, its objective or a multiplier exceeds the range of `f64`,
    /// or the numbers differ too much in size for the limit of work.
    NumericalFailure,
}

impl std::fmt::Display for QpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgument { argument, reason } => write!(f, "{argument}: {reason}"),
            Self::Infeasible => f.write_str("constraints are infeasible"),
            Self::Unbounded => f.write_str("objective is unbounded below"),
            Self::NonConvex => f.write_str("Hessian is not positive semidefinite"),
            Self::SemidefiniteHessian => {
                f.write_str("a finite minimum with a singular Hessian is unsupported")
            }
            Self::Cycling => f.write_str("active set repeated in finite precision"),
            Self::StepLimit { limit } => write!(f, "active-set step limit ({limit}) reached"),
            Self::NumericalFailure => f.write_str("quadratic-program arithmetic failed"),
        }
    }
}

impl std::error::Error for QpError {}

/// Relative tolerance of the feasibility and rank tests of the steps in `f64`.
const STEP_TOLERANCE: f64 = 64.0 * f64::EPSILON;

/// Tolerances and work budget for a dense quadratic program.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct QpOptions {
    /// If the equalities, inequalities and bounds have no common point, the
    /// right-hand sides of all equalities and inequalities are relaxed by this
    /// tolerance, relative to the size of their numbers. Bounds stay as they
    /// are. It is at least zero and below one, and `64 * f64::EPSILON` by
    /// default. Zero refuses every contradiction. It changes no result of a
    /// feasible problem, see [`solve_dense_qp`].
    pub tolerance: f64,
    /// Maximum number of active-set changes across all phases, `10_000` by
    /// default. Nearly singular Hessians with hundreds of variables can take
    /// more, which is [`QpError::StepLimit`].
    pub max_steps: usize,
}

impl QpOptions {
    pub fn new(tolerance: f64, max_steps: usize) -> Self {
        Self {
            tolerance,
            max_steps,
        }
    }

    /// Set [`Self::tolerance`].
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Set [`Self::max_steps`].
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

impl Default for QpOptions {
    fn default() -> Self {
        Self::new(STEP_TOLERANCE, 10_000)
    }
}

/// Index of a constraint in its input block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QpConstraint {
    Equality(usize),
    Inequality(usize),
    LowerBound(usize),
    UpperBound(usize),
    FixedBound(usize),
}

impl QpConstraint {
    /// The variable of a bound.
    fn variable(self) -> Option<usize> {
        match self {
            Self::Equality(_) | Self::Inequality(_) => None,
            Self::LowerBound(j) | Self::UpperBound(j) | Self::FixedBound(j) => Some(j),
        }
    }
}

/// A finite optimal point of a strictly convex problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QpStatus {
    Optimal,
    /// The constraints have no common point. The result is optimal with all
    /// equalities and inequalities relaxed by [`QpOptions::tolerance`].
    Relaxed,
}

/// Solution and multipliers of a dense quadratic program.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct QpResult {
    pub x: Vec<f64>,
    pub objective: f64,
    pub equality_multipliers: Vec<f64>,
    pub inequality_multipliers: Vec<f64>,
    pub lower_multipliers: Vec<f64>,
    pub upper_multipliers: Vec<f64>,
    /// The constraints that hold as equations at the exact minimizer:
    /// equalities and fixed bounds first, then inequalities and bounds. Rows
    /// without a nonzero coefficient are left out.
    pub active_set: Vec<QpConstraint>,
    /// Active-set changes, including those of attempts in `f64` or with fewer
    /// bits that had to be continued with exact decisions.
    pub steps: usize,
    pub status: QpStatus,
}

/// Minimize `0.5 * xᵀ H x + cᵀ x` with linear constraints and bounds.
///
/// `h` is symmetric and row-major. Each constraint block is a row-major
/// matrix and a right-hand side. Equalities are `E x = e`; inequalities are
/// `G x >= g`. Bounds use infinity for an absent side. With multipliers
/// `(y, z, l, u)`, stationarity is `H x + c - Eᵀ y - Gᵀ z - l + u = 0`.
/// The equality multipliers are signed, the rest are nonnegative. A fixed
/// bound splits its signed multiplier across its lower and upper sides.
///
/// # Accuracy
///
/// The result is that of the exact problem: each returned number is the exact
/// value for the given `f64` data, rounded once to the nearest `f64`, ties to
/// even. The problem has one minimizer `x`, and
///
/// - [`QpResult::x`] holds its components, and [`QpResult::objective`] the
///   value of the objective at the exact minimizer, not at the rounded one;
/// - [`QpResult::active_set`] holds every constraint that is an equation at the
///   exact minimizer, except rows without a nonzero coefficient;
/// - the multipliers are those of the exact minimizer. If the coefficients of
///   the active constraints depend on each other, there is more than one
///   choice. The one with the least sum of squares over all active constraints
///   is returned, which is unique.
///
/// This holds for every condition number. A rounded component can equal a bound
/// that the exact one does not reach, and the constraint is then not active.
/// [`QpError::Infeasible`], [`QpError::NonConvex`],
/// [`QpError::SemidefiniteHessian`] and [`QpError::Unbounded`] are decisions on
/// the exact problem too, or on the relaxed one if the constraints contradict
/// each other.
///
/// # Contradictions by rounding
///
/// Equalities that follow from each other, and constraints that meet in a
/// single point, can contradict each other because their numbers are rounded:
/// `x = 0.1`, `y = 0.2` and `x + y = 0.3` have no common point in `f64`. If
/// the problem is infeasible and [`QpOptions::tolerance`] is not zero, each
/// equality `aᵀ x = b` is replaced by `b - d <= aᵀ x <= b + d` and each
/// inequality `aᵀ x >= b` by `aᵀ x >= b - d`, where
/// `d = tolerance * (|b| + maxⱼ |aⱼ| + Σⱼ |aⱼ| mⱼ)` and `mⱼ` is the least size
/// that the bounds of `xⱼ` admit: zero if they admit zero, and the size of the
/// value of a fixed variable. The new right-hand sides are computed in `f64`,
/// with `d` free of overflow on the way. Bounds stay as they are. The result is
/// the exact one of this problem, with the status [`QpStatus::Relaxed`]. If the
/// relaxed constraints still contradict each other, the error is
/// [`QpError::Infeasible`]. In the active set and the multipliers, each side of
/// a relaxed equality counts as that equality. A feasible problem is never
/// relaxed.
///
/// Rounding can also make bounds contradict a row, as with variables fixed at
/// `1000.1`, `2000.2` and `3000.3` and the row `x + y - z = 0`. The same
/// relaxation of the row resolves it. A product `Bᵀ B` with fewer rows than
/// columns often gets a slightly negative eigenvalue by rounding. That is
/// [`QpError::NonConvex`], which no tolerance changes. Add a small multiple of
/// the identity to such a matrix.
///
/// # Limits
///
/// [`QpError::NumericalFailure`] is returned where the objective, a component
/// or a multiplier exceeds the range of `f64`, and where the exact solve exceeds
/// a fixed limit of work. That can happen for numbers that differ in size by
/// hundreds of orders of magnitude, for hundreds of active constraints that
/// nearly depend on each other, for nearly singular matrices, and for programs
/// with hundreds of variables and thousands of rows whose equalities depend on
/// each other or whose constraints are relaxed.
///
/// On one core, a program with 100 variables and 200 rows takes about 0.02 s,
/// and one with 500 variables and 1000 rows about 2 s. Exact steps take longer:
/// with one equality that follows from others up to rounding, about 5 s for 300
/// variables and 40 s for 500. The limit of work ends a solve after one to two
/// minutes.
///
/// # Method
///
/// Goldfarb–Idnani steps in `f64` find a working set. The linear system of that
/// set is then solved with an error bound by corrections with exact residuals.
/// The solution is taken if the bound proves the signs of all multipliers and
/// slacks and leaves one rounding for each number. Ties are decided with the
/// solution in fractions. If the set is not that of the minimizer, or the steps
/// in `f64` fail, the steps are taken with exact decisions, with 256 to 32768
/// bits within the limit of work, and in fractions for up to six variables. Both
/// share the step budget.
///
/// Singular positive semidefinite objectives are supported for feasibility
/// and recession classification. A feasible singular problem with finite
/// minimum returns [`QpError::SemidefiniteHessian`].
///
/// ```
/// use trust_region_least_squares::qp::{solve_dense_qp, QpOptions};
///
/// let fit = solve_dense_qp(&[2.0, 0.0, 0.0, 2.0], &[-4.0, -2.0],
///     None, Some((&[-1.0, -1.0], &[-1.0])), &[0.0, 0.0],
///     &[f64::INFINITY; 2], &QpOptions::default())?;
/// assert_eq!(fit.x, [1.0, 0.0]);
/// # Ok::<(), trust_region_least_squares::qp::QpError>(())
/// ```
pub fn solve_dense_qp(
    h: &[f64],
    c: &[f64],
    eq: Option<(&[f64], &[f64])>,
    ineq: Option<(&[f64], &[f64])>,
    lb: &[f64],
    ub: &[f64],
    options: &QpOptions,
) -> Result<QpResult, QpError> {
    let n = c.len();
    if n.checked_mul(n) != Some(h.len()) || h.iter().any(|x| !x.is_finite()) {
        return Err(invalid("h", "expected n times n finite entries"));
    }
    if c.iter().any(|x| !x.is_finite()) {
        return Err(invalid("c", "entries must be finite"));
    }
    for i in 0..n {
        for j in 0..i {
            if h[i * n + j] != h[j * n + i] {
                return Err(invalid("h", "must be symmetric"));
            }
        }
    }
    validate_bounds(lb, ub, n).map_err(|e| match e {
        LinearLeastSquaresError::InvalidArgument { argument, reason } => invalid(argument, reason),
        _ => QpError::NumericalFailure,
    })?;
    if !options.tolerance.is_finite() || options.tolerance < 0.0 || options.tolerance >= 1.0 {
        return Err(invalid("tolerance", "must be at least zero and below one"));
    }
    if options.max_steps == 0 {
        return Err(invalid("max_steps", "must be positive"));
    }

    let eq = eq.unwrap_or((&[], &[]));
    let ineq = ineq.unwrap_or((&[], &[]));
    let rows = constraints(n, eq, ineq, lb, ub)?;
    let mut budget = Budget {
        used: 0,
        limit: options.max_steps,
    };
    let sizes = (eq.1.len(), ineq.1.len());
    match solve_rows(h, c, &rows, sizes, &mut budget) {
        Err(QpError::Infeasible) if options.tolerance > 0.0 => {
            let least: Vec<_> = (lb.iter().zip(ub))
                .map(|(&lb, &ub)| f64_max(f64_max(lb, -ub), 0.0))
                .collect();
            let rows = relaxed(&rows, &least, options.tolerance);
            let mut result = solve_rows(h, c, &rows, sizes, &mut budget)?;
            result.status = QpStatus::Relaxed;
            Ok(result)
        }
        result => result,
    }
}

/// The rows with the equalities and inequalities relaxed, for variables of at
/// least the sizes `least`. Bounds stay.
fn relaxed(rows: &[Row], least: &[f64], tolerance: f64) -> Vec<Row> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let change = relaxation(row, least, tolerance);
        let (low, high) = (row.b - change, row.b + change);
        if row.kind.variable().is_some() || low == high {
            out.push(row.clone());
            continue;
        }
        if low.is_finite() {
            out.push(Row {
                b: low,
                equality: false,
                ..row.clone()
            });
        }
        if row.equality && high.is_finite() {
            out.push(Row {
                a: row.a.iter().map(|a| -a).collect(),
                b: -high,
                equality: false,
                negated: true,
                ..*row
            });
        }
    }
    out.sort_by_key(|row| !row.equality);
    out
}

/// `tolerance * (|b| + maxⱼ |aⱼ| + Σⱼ |aⱼ| mⱼ)` for variables of at least the size
/// `mⱼ`. If the bounds of the variables contradict the row, no product of its
/// coefficients with the nearest point within the bounds exceeds
/// `|b| + Σⱼ |aⱼ| mⱼ`.
fn relaxation(row: &Row, least: &[f64], tolerance: f64) -> f64 {
    let size = |b: f64, a: f64, m: f64| {
        let first = row.b.abs() * b + max_abs(&row.a) * b;
        (row.a.iter().zip(least)).fold(first, |sum, (x, least)| sum + (x.abs() * a) * (least * m))
    };
    let plain = size(1.0, 1.0, 1.0);
    if plain.is_finite() {
        return tolerance * plain;
    }
    // In a unit that has room for the largest products.
    let half = libm::scalbn(1.0, -520);
    libm::scalbn(tolerance * size(half * half, half, half), 1040)
}

fn solve_rows(
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    (equalities, inequalities): (usize, usize),
    budget: &mut Budget,
) -> Result<QpResult, QpError> {
    let n = c.len();
    let scaling = Scaling::new(h, n);
    let scaled = scaling.apply(h, c, rows);
    let factor = scaled.as_ref().and_then(|(h, ..)| inverse_cholesky(h, n));
    // A completed factorization is that of a matrix within `n (n + 1) u |H|`
    // of H, so H is definite if its least eigenvalue exceeds that distance.
    let definite = (factor.iter().zip(&scaled)).any(|(j, (h, ..))| {
        let inverse: f64 = j.iter().map(|x| x * x).sum();
        inverse * (n * (n + 1)) as f64 * f64::EPSILON * max_abs(h) < 0.5
    });
    if !definite {
        match recovery::curvature(h, n)? {
            Curvature::Indefinite => return Err(QpError::NonConvex),
            Curvature::Semidefinite => {
                classify_singular(h, c, rows, budget)?;
                return Err(QpError::SemidefiniteHessian);
            }
            Curvature::Definite => {}
        }
    }
    let fit = match scaled {
        Some((h_scaled, c_scaled, scaled)) => {
            let near = || inverse_cholesky_nearby(&h_scaled, n);
            let steps = (factor.or_else(near)).map(|j| ActiveSet::new(j, &c_scaled));
            match steps {
                Some(steps) => solve_definite(h, c, rows, steps, &scaled, budget)?,
                None => recovery::solve(h, c, rows, &[], budget, recovery::LIMIT)?,
            }
        }
        None => recovery::solve(h, c, rows, &[], budget, recovery::LIMIT)?,
    };
    let mut result = QpResult {
        objective: fit.objective,
        x: fit.x,
        equality_multipliers: vec![0.0; equalities],
        inequality_multipliers: vec![0.0; inequalities],
        lower_multipliers: vec![0.0; n],
        upper_multipliers: vec![0.0; n],
        active_set: Vec::with_capacity(fit.active.len()),
        steps: budget.used,
        status: QpStatus::Optimal,
    };
    for (index, value) in fit.active.into_iter().zip(fit.dual) {
        let row = &rows[index];
        if !value.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        result.active_set.push(row.kind);
        // The difference keeps an exact zero positive.
        let value = if row.negated { 0.0 - value } else { value };
        match row.kind {
            QpConstraint::Equality(i) => result.equality_multipliers[i] = value,
            QpConstraint::Inequality(i) => result.inequality_multipliers[i] = value,
            QpConstraint::LowerBound(i) => result.lower_multipliers[i] = value,
            QpConstraint::UpperBound(i) => result.upper_multipliers[i] = value,
            QpConstraint::FixedBound(i) => {
                result.lower_multipliers[i] = f64_max(0.0, value);
                result.upper_multipliers[i] = f64_max(0.0, -value);
            }
        }
    }
    if result.objective.is_finite() && result.x.iter().all(|x| x.is_finite()) {
        Ok(result)
    } else {
        Err(QpError::NumericalFailure)
    }
}

/// Limit for the products of limbs of a trial of exact steps.
const TRIAL: u64 = recovery::LIMIT / 100;

/// The exact minimizer from steps in `f64`, which usually find its active rows.
fn solve_definite(
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    mut steps: ActiveSet,
    scaled: &[Row],
    budget: &mut Budget,
) -> Result<certificate::Fit, QpError> {
    let normalized: Vec<_> = scaled.iter().map(Row::normalized).collect();
    // Steps in f64 cost far less than exact ones and can be many without an
    // error. Half of the budget is more than rounding should take, so exact
    // steps get a short trial there.
    let mut pause = budget.used + (budget.limit - budget.used) / 2;
    loop {
        match steps.solve(&normalized, STEP_TOLERANCE, budget, pause) {
            Ok(true) => {
                if let Some(Ok(fit)) = certificate::certify(h, c, rows, &steps.active) {
                    return Ok(fit);
                }
            }
            Ok(false) => {
                let mut rest = *budget;
                match recovery::solve(h, c, rows, &steps.active, &mut rest, TRIAL) {
                    Err(QpError::NumericalFailure | QpError::StepLimit { .. }) => {}
                    result => {
                        *budget = rest;
                        return result;
                    }
                }
                pause = usize::MAX;
                continue;
            }
            Err(QpError::NumericalFailure | QpError::Infeasible | QpError::Cycling) => {}
            Err(error) => return Err(error),
        }
        if let Some(i) = steps.blocked {
            if recovery::contradicts(rows, &steps.active, i) {
                return Err(QpError::Infeasible);
            }
        }
        return recovery::solve(h, c, rows, &steps.active, budget, recovery::LIMIT);
    }
}

fn invalid(argument: &'static str, reason: &'static str) -> QpError {
    QpError::InvalidArgument { argument, reason }
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |max, x| f64_max(max, x.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let value = a.iter().zip(b).fold(0.0, |sum, (&x, &y)| sum + x * y);
    if value.is_finite() {
        value
    } else {
        exact_dot(a.iter().copied().zip(b.iter().copied()))
    }
}

#[derive(Clone)]
struct Row {
    a: Vec<f64>,
    b: f64,
    kind: QpConstraint,
    equality: bool,
    /// The negated side of a relaxed equality.
    negated: bool,
}

impl Row {
    fn normalized(&self) -> Self {
        let scale = max_abs(&self.a);
        Self {
            a: self.a.iter().map(|x| x / scale).collect(),
            b: self.b / scale,
            ..*self
        }
    }
}

fn constraints(
    n: usize,
    eq: (&[f64], &[f64]),
    ineq: (&[f64], &[f64]),
    lb: &[f64],
    ub: &[f64],
) -> Result<Vec<Row>, QpError> {
    let mut rows = Vec::new();
    for (block, name, equality) in [(eq, "eq", true), (ineq, "ineq", false)] {
        let (a, b) = block;
        if b.len().checked_mul(n) != Some(a.len()) || a.iter().chain(b).any(|v| !v.is_finite()) {
            return Err(invalid(
                name,
                "expected one row of n finite entries per finite right-hand side",
            ));
        }
        for (i, &rhs) in b.iter().enumerate() {
            let kind = if equality {
                QpConstraint::Equality(i)
            } else {
                QpConstraint::Inequality(i)
            };
            add_row(&mut rows, &a[i * n..(i + 1) * n], rhs, kind, equality)?;
        }
    }
    for i in 0..n {
        let mut axis = vec![0.0; n];
        axis[i] = 1.0;
        if lb[i] == ub[i] {
            add_row(&mut rows, &axis, lb[i], QpConstraint::FixedBound(i), true)?;
        } else {
            if lb[i].is_finite() {
                add_row(&mut rows, &axis, lb[i], QpConstraint::LowerBound(i), false)?;
            }
            if ub[i].is_finite() {
                axis[i] = -1.0;
                add_row(&mut rows, &axis, -ub[i], QpConstraint::UpperBound(i), false)?;
            }
        }
    }
    rows.sort_by_key(|row| !row.equality);
    Ok(rows)
}

fn add_row(
    rows: &mut Vec<Row>,
    a: &[f64],
    b: f64,
    kind: QpConstraint,
    equality: bool,
) -> Result<(), QpError> {
    let scale = max_abs(a);
    if scale == 0.0 {
        return if b > 0.0 || (equality && b < 0.0) {
            Err(QpError::Infeasible)
        } else {
            Ok(())
        };
    }
    rows.push(Row {
        a: a.to_vec(),
        b,
        kind,
        equality,
        negated: false,
    });
    Ok(())
}

/// Powers of two that bring a badly scaled problem to a size near one.
struct Scaling {
    /// Exponent of the unit of each variable.
    variables: Vec<i32>,
    /// Exponent of the unit of the objective.
    objective: i32,
}

impl Scaling {
    /// Diagonal entries of similar sizes need no units for the variables.
    fn new(h: &[f64], n: usize) -> Self {
        let exponents = (0..n).map(|j| libm::frexp(h[j * n + j]).1);
        let (low, high) = (exponents.clone().min(), exponents.clone().max());
        if high.zip(low).is_some_and(|(high, low)| high - low > 20) {
            return Self {
                variables: exponents.map(|e| -e.div_euclid(2)).collect(),
                objective: 0,
            };
        }
        let exponent = libm::frexp(max_abs(h)).1;
        Self {
            variables: vec![0; n],
            objective: if exponent.abs() > 250 { exponent } else { 0 },
        }
    }

    /// The scaled Hessian, linear term and rows, if no number loses bits.
    fn apply(&self, h: &[f64], c: &[f64], rows: &[Row]) -> Option<(Vec<f64>, Vec<f64>, Vec<Row>)> {
        let n = c.len();
        let units = &self.variables;
        let scale = |x: f64, exponent: i32| {
            let y = libm::scalbn(x, exponent);
            (y.is_finite() && libm::scalbn(y, -exponent) == x).then_some(y)
        };
        let h = (0..n * n)
            .map(|k| scale(h[k], units[k / n] + units[k % n] - self.objective))
            .collect::<Option<_>>()?;
        let c = (c.iter().zip(units))
            .map(|(&c, unit)| scale(c, unit - self.objective))
            .collect::<Option<_>>()?;
        let rows = rows
            .iter()
            .map(|row| {
                let mut row = row.clone();
                if let Some(j) = row.kind.variable() {
                    row.b = scale(row.b, -units[j])?;
                } else {
                    for (a, &unit) in row.a.iter_mut().zip(units) {
                        *a = scale(*a, unit)?;
                    }
                }
                (row.b / max_abs(&row.a)).is_finite().then_some(row)
            })
            .collect::<Option<_>>()?;
        Some((h, c, rows))
    }
}

#[derive(Clone, Copy)]
struct Budget {
    used: usize,
    limit: usize,
}

impl Budget {
    fn step(&mut self) -> Result<(), QpError> {
        if self.used == self.limit {
            return Err(QpError::StepLimit { limit: self.limit });
        }
        self.used += 1;
        Ok(())
    }
}

fn inverse_cholesky(h: &[f64], n: usize) -> Option<DMatrix<f64>> {
    let m = DMatrix::from_fn(n, n, |i, j| Portable(h[i * n + j]));
    let upper = m.cholesky()?.l().transpose();
    let inverse = upper.solve_upper_triangular(&DMatrix::identity(n, n))?;
    let inverse = inverse.map(|x| x.0);
    inverse.iter().all(|x| x.is_finite()).then_some(inverse)
}

/// The factor for the least of some multiples of the identity added to the
/// matrix that lets the factorization in `f64` complete. The steps with it give
/// rows to start from.
fn inverse_cholesky_nearby(h: &[f64], n: usize) -> Option<DMatrix<f64>> {
    let size = max_abs(h);
    (4..12).rev().find_map(|k| {
        let mut h = h.to_vec();
        for i in 0..n {
            h[i * n + i] += libm::scalbn(size, -4 * k);
        }
        inverse_cholesky(&h, n)
    })
}

struct ActiveSet {
    // J Jᵀ = H⁻¹ and Jᵀ A_activeᵀ = [R; 0], with upper triangular R.
    j: DMatrix<f64>,
    r: DMatrix<f64>,
    x: Vec<f64>,
    dual: Vec<f64>,
    active: Vec<usize>,
    /// A row that seems to contradict the active ones.
    blocked: Option<usize>,
    /// The working sets so far, in the order of their rows.
    seen: BTreeSet<Vec<usize>>,
}

impl ActiveSet {
    fn new(j: DMatrix<f64>, c: &[f64]) -> Self {
        let n = c.len();
        let projection: Vec<_> = (0..n).map(|i| -dot(j.column(i).as_slice(), c)).collect();
        let x = (0..n)
            .map(|i| (0..n).fold(0.0, |v, k| v + j[(i, k)] * projection[k]))
            .collect();
        Self {
            j,
            r: DMatrix::zeros(n, n),
            x,
            dual: Vec::new(),
            active: Vec::new(),
            blocked: None,
            seen: BTreeSet::new(),
        }
    }

    /// Whether the steps end before `pause` steps are used. They can go on after
    /// a pause.
    fn solve(
        &mut self,
        rows: &[Row],
        tolerance: f64,
        budget: &mut Budget,
        pause: usize,
    ) -> Result<bool, QpError> {
        if self.x.iter().any(|x| !x.is_finite()) {
            return Err(QpError::NumericalFailure);
        }
        for (i, row) in rows.iter().enumerate().take_while(|(_, row)| row.equality) {
            self.include(
                rows,
                i,
                violation(row, &self.x, tolerance, true)?,
                tolerance,
                budget,
            )?;
        }
        loop {
            let mut pending = None;
            let mut largest = 0.0;
            for (i, row) in rows.iter().enumerate().filter(|(_, row)| !row.equality) {
                if self.active.contains(&i) {
                    continue;
                }
                let slack = violation(row, &self.x, tolerance, false)?;
                if slack > largest {
                    (largest, pending) = (slack, Some(i));
                }
            }
            let Some(i) = pending else {
                return Ok(true);
            };
            if budget.used >= pause {
                return Ok(false);
            }
            // Normalized rows can read coordinates close to zero even when
            // the solve has errors on the scale of the whole point. Resolve
            // a small positive slack exactly before changing the working set.
            let coordinate_tolerance = (tolerance * (1 + self.x.len()) as f64) * max_abs(&self.x);
            if largest <= coordinate_tolerance {
                return Err(QpError::NumericalFailure);
            }
            let mut set = self.active.clone();
            set.sort_unstable();
            if !self.seen.insert(set) {
                return Err(QpError::Cycling);
            }
            self.include(rows, i, largest, tolerance, budget)?;
        }
    }

    fn include(
        &mut self,
        rows: &[Row],
        i: usize,
        initial_violation: f64,
        tolerance: f64,
        budget: &mut Budget,
    ) -> Result<(), QpError> {
        let row = &rows[i];
        let mut multiplier = 0.0;
        loop {
            let q = self.active.len();
            let n = self.x.len();
            let d: Vec<_> = (0..n)
                .map(|k| dot(self.j.column(k).as_slice(), &row.a))
                .collect();
            let mut r = d[..q].to_vec();
            for col in (0..q).rev() {
                r[col] /= self.r[(col, col)];
                for k in 0..col {
                    r[k] -= self.r[(k, col)] * r[col];
                }
            }
            let size = max_abs(&d);
            let independent = max_abs(&d[q..]) > tolerance * size;
            if !independent && row.equality && initial_violation == 0.0 {
                return Ok(());
            }
            let mut dual_step = f64::INFINITY;
            let mut leaving = 0;
            for k in 0..q {
                if !rows[self.active[k]].equality && r[k] > 0.0 {
                    let step = self.dual[k] / r[k];
                    if step < dual_step
                        || (step == dual_step && self.active[k] < self.active[leaving])
                    {
                        (dual_step, leaving) = (step, k);
                    }
                }
            }
            let mut z = vec![0.0; n];
            let primal_step = if independent {
                for k in 0..n {
                    z[k] = (q..n).fold(0.0, |value, l| value + self.j[(k, l)] * d[l]);
                }
                let s = (row.b - dot(&row.a, &self.x)) / dot(&d[q..], &d[q..]);
                if row.equality {
                    s
                } else {
                    f64_max(0.0, s)
                }
            } else {
                f64::INFINITY
            };
            let step = f64_min(primal_step, dual_step);
            if !step.is_finite() {
                return if independent {
                    Err(QpError::NumericalFailure)
                } else {
                    self.blocked = Some(i);
                    Err(QpError::Infeasible)
                };
            }
            budget.step()?;
            for k in 0..n {
                self.x[k] += step * z[k];
            }
            multiplier += step;
            for k in 0..q {
                let next = self.dual[k] - step * r[k];
                self.dual[k] = if rows[self.active[k]].equality {
                    next
                } else {
                    f64_max(0.0, next)
                };
            }
            if !multiplier.is_finite() || self.x.iter().chain(&self.dual).any(|x| !x.is_finite()) {
                return Err(QpError::NumericalFailure);
            }
            if primal_step <= dual_step {
                self.add(i, d, multiplier);
                return Ok(());
            }
            self.remove(leaving);
        }
    }

    fn add(&mut self, i: usize, mut d: Vec<f64>, multiplier: f64) {
        let q = self.active.len();
        for k in (q + 1..d.len()).rev() {
            let (c, s, radius) = rotation(d[k - 1], d[k]);
            d[k - 1] = radius;
            rotate_columns(&mut self.j, k - 1, c, s);
        }
        for k in 0..=q {
            self.r[(k, q)] = d[k];
        }
        self.active.push(i);
        self.dual.push(multiplier);
    }

    fn remove(&mut self, leaving: usize) {
        let q = self.active.len();
        for col in leaving..q - 1 {
            for row in 0..=col + 1 {
                self.r[(row, col)] = self.r[(row, col + 1)];
            }
            let (c, s, radius) = rotation(self.r[(col, col)], self.r[(col + 1, col)]);
            self.r[(col, col)] = radius;
            self.r[(col + 1, col)] = 0.0;
            for k in col + 1..q - 1 {
                let (a, b) = (self.r[(col, k + 1)], self.r[(col + 1, k + 1)]);
                self.r[(col, k + 1)] = c * a + s * b;
                self.r[(col + 1, k + 1)] = c * b - s * a;
            }
            rotate_columns(&mut self.j, col, c, s);
        }
        self.r.column_mut(q - 1).fill(0.0);
        self.active.remove(leaving);
        self.dual.remove(leaving);
    }
}

fn violation(row: &Row, x: &[f64], tolerance: f64, tight: bool) -> Result<f64, QpError> {
    let slack = row.b - dot(&row.a, x);
    let scale = x
        .iter()
        .zip(&row.a)
        .fold(row.b.abs(), |sum, (&v, &a)| f64_max(sum, (v * a).abs()));
    // The computed point can move by a few ulps in the coordinate norm
    // while satisfying a tight row, even if that row reads only zeros.
    let scale = if tight {
        f64_max(scale, max_abs(x))
    } else {
        scale
    };
    let threshold = (tolerance * (1 + x.len()) as f64) * scale;
    if !slack.is_finite() {
        Err(QpError::NumericalFailure)
    } else if slack.abs() <= threshold {
        Ok(0.0)
    } else {
        Ok(slack)
    }
}

fn rotation(a: f64, b: f64) -> (f64, f64, f64) {
    let radius = libm::hypot(a, b);
    if radius == 0.0 {
        (1.0, 0.0, 0.0)
    } else {
        (a / radius, b / radius, radius)
    }
}

fn rotate_columns(j: &mut DMatrix<f64>, k: usize, c: f64, s: f64) {
    for i in 0..j.nrows() {
        let (a, b) = (j[(i, k)], j[(i, k + 1)]);
        j[(i, k)] = c * a + s * b;
        j[(i, k + 1)] = c * b - s * a;
    }
}

fn classify_singular(
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    budget: &mut Budget,
) -> Result<(), QpError> {
    let n = c.len();
    let mut identity = vec![0.0; n * n];
    for i in 0..n {
        identity[i * n + i] = 1.0;
    }
    recovery::feasible(&identity, rows, budget)?;
    if max_abs(c) == 0.0 {
        return Ok(());
    }
    let mut directions = Vec::new();
    for i in 0..n {
        add_row(
            &mut directions,
            &h[i * n..(i + 1) * n],
            0.0,
            QpConstraint::Equality(i),
            true,
        )?;
    }
    add_row(
        &mut directions,
        c,
        -max_abs(c),
        QpConstraint::Equality(n),
        true,
    )?;
    directions.extend(rows.iter().cloned().map(|mut row| {
        row.b = 0.0;
        row
    }));
    match recovery::feasible(&identity, &directions, budget) {
        Ok(()) => Err(QpError::Unbounded),
        Err(QpError::Infeasible) => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn vec(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_f64().unwrap())
            .collect()
    }

    #[test]
    fn dense_qp_slsqp_and_kkt() {
        let fixtures: Value =
            serde_json::from_str(include_str!("../tests/fixtures/qp.json")).unwrap();
        for case in fixtures["cases"].as_array().unwrap() {
            let i = case["i"].as_u64().unwrap();
            let [h, c, e, er, g, gr, lb, ub, expected, objective] =
                ["h", "c", "e", "er", "g", "gr", "lb", "ub", "x", "objective"]
                    .map(|key| vec(&case[key]));
            let result = solve_dense_qp(
                &h,
                &c,
                Some((&e, &er)),
                Some((&g, &gr)),
                &lb,
                &ub,
                &QpOptions::default(),
            )
            .unwrap_or_else(|e| panic!("case {i}: {e}"));
            let n = c.len();
            for (x, expected) in result.x.iter().zip(expected) {
                assert!((x - expected).abs() <= 2e-6, "case {i}: {x} vs {expected}");
            }
            assert!((result.objective - objective[0]).abs() <= 1e-9, "case {i}");
            // Exact binary64 products and sums, rounded once. Allow one
            // gamma_k for each projection, triangular solve and rotation:
            // each pass uses at most 8n scalar operations per component,
            // and at most 8 passes per active-set change. The unit-scale
            // term also allows the solver's relative feasibility tolerance.
            let operations = 64 * n * (1 + result.steps);
            let u = f64::EPSILON / 2.0;
            let gamma = (operations as f64 * u) / (1.0 - operations as f64 * u);
            let x = &result.x;
            for j in 0..n {
                let terms: Vec<_> = h[j * n..(j + 1) * n]
                    .iter()
                    .copied()
                    .zip(x.iter().copied())
                    .chain((0..er.len()).map(|k| (-e[k * n + j], result.equality_multipliers[k])))
                    .chain((0..gr.len()).map(|k| (-g[k * n + j], result.inequality_multipliers[k])))
                    .chain([
                        (c[j], 1.0),
                        (-result.lower_multipliers[j], 1.0),
                        (result.upper_multipliers[j], 1.0),
                    ])
                    .collect();
                let scale = terms.iter().fold(1.0, |sum, (a, b)| sum + (a * b).abs());
                let stationarity = exact_dot(terms.into_iter());
                assert!(
                    stationarity.abs() <= gamma * scale,
                    "case {i}, stationarity[{j}] = {stationarity}"
                );
                assert!(result.lower_multipliers[j] >= 0.0 && result.upper_multipliers[j] >= 0.0);
                assert!(
                    x[j] >= lb[j] - gamma && x[j] <= ub[j] + gamma,
                    "case {i}, bounds[{j}]"
                );
                assert!(((x[j] - lb[j]) * result.lower_multipliers[j]).abs() <= gamma * scale);
                assert!(((ub[j] - x[j]) * result.upper_multipliers[j]).abs() <= gamma * scale);
            }
            for (a, b) in e.chunks_exact(n).zip(er) {
                let residual =
                    exact_dot(a.iter().copied().zip(x.iter().copied()).chain([(-b, 1.0)]));
                assert!(
                    residual.abs() <= gamma * (1.0 + b.abs()),
                    "case {i}, equality residual {residual}"
                );
            }
            for ((a, b), &z) in g
                .chunks_exact(n)
                .zip(gr)
                .zip(&result.inequality_multipliers)
            {
                let residual =
                    exact_dot(a.iter().copied().zip(x.iter().copied()).chain([(-b, 1.0)]));
                assert!(
                    z >= 0.0 && residual >= -gamma * (1.0 + b.abs()),
                    "case {i}, inequality residual {residual}"
                );
                assert!((residual * z).abs() <= gamma * (1.0 + (b * z).abs()));
            }
        }
    }

    #[test]
    fn dense_qp_classifies_singular_and_infeasible_problems() {
        let options = QpOptions::default();
        let free = ([f64::NEG_INFINITY], [f64::INFINITY]);
        let solve = |h, c, eq, lb, ub| solve_dense_qp(h, c, eq, None, lb, ub, &options);
        assert_eq!(
            solve(&[-1.0], &[0.0], None, &free.0, &free.1),
            Err(QpError::NonConvex)
        );
        assert_eq!(
            solve(&[0.0], &[-1.0], None, &free.0, &free.1),
            Err(QpError::Unbounded)
        );
        assert_eq!(
            solve(&[0.0], &[-1.0], None, &free.0, &[2.0]),
            Err(QpError::SemidefiniteHessian)
        );
        assert_eq!(
            solve(
                &[0.0],
                &[-1.0],
                Some((&[1.0, 1.0], &[1.0, 2.0])),
                &free.0,
                &free.1
            ),
            Err(QpError::Infeasible)
        );
        assert_eq!(
            solve(
                &[1.0],
                &[0.0],
                Some((&[1.0, 1.0], &[1.0, 2.0])),
                &free.0,
                &free.1
            ),
            Err(QpError::Infeasible)
        );
        let fixed = solve(&[1.0], &[-3.0], None, &[1.0], &[1.0]).unwrap();
        assert_eq!(fixed.x, [1.0]);
        assert_eq!(fixed.lower_multipliers, [0.0]);
        assert_eq!(fixed.upper_multipliers, [2.0]);
        let exhausted = solve_dense_qp(
            &[1.0, 0.0, 0.0, 1.0],
            &[-3.0, -2.0],
            None,
            None,
            &[0.0, 0.0],
            &[1.0, 1.0],
            &QpOptions::new(64.0 * f64::EPSILON, 1),
        );
        assert_eq!(exhausted, Err(QpError::StepLimit { limit: 1 }));
    }

    #[test]
    fn dense_qp_finds_recession_along_zero_bounds() {
        for v in [[2.0, -3.0, 5.0, -7.0], [11.0, -13.0, 17.0, -23.0]] {
            let h: Vec<_> = v
                .iter()
                .flat_map(|a| v.iter().map(move |b| a * b))
                .collect();
            // d = [-v[1], v[0], 0, 0] is nonnegative with H d = 0 and cᵀd < 0.
            assert_eq!(
                solve_dense_qp(
                    &h,
                    &[-1.0, -1.0, 3.0, 5.0],
                    None,
                    None,
                    &[0.0; 4],
                    &[f64::INFINITY; 4],
                    &QpOptions::default()
                ),
                Err(QpError::Unbounded)
            );
        }
    }

    #[test]
    fn dense_qp_accepts_dependent_zero_bounds() {
        let h = [2.0, 0.0, 0.0, 2.0];
        let lb = [0.0; 2];
        let ub = [f64::INFINITY; 2];
        let options = QpOptions::default();
        let e = [1.0, 3.0, 2.0, 7.0];
        let g = [-1.0, -3.0, -2.0, 7.0];
        for (c, eq, ineq, objective) in [
            ([0.0, 0.0], Some((&e[..], &[3.0, 7.0][..])), None, 1.0),
            ([-2.0, -4.0], None, Some((&g[..], &[-3.0, 7.0][..])), -3.0),
        ] {
            let fit = solve_dense_qp(&h, &c, eq, ineq, &lb, &ub, &options).unwrap();
            // Both pairs of tight rows meet at [0, 1]. Allow a gamma_k
            // bound for the projections and rotations in the 2-by-2 solve.
            let error = 64.0 * f64::EPSILON * (1 + fit.steps) as f64;
            assert!(fit.x[0].abs() <= error && (fit.x[1] - 1.0).abs() <= error);
            assert!((fit.objective - objective).abs() <= error);
            let (a, multipliers) = if eq.is_some() {
                (e, fit.equality_multipliers)
            } else {
                assert!(fit.inequality_multipliers.iter().all(|&z| z >= 0.0));
                (g, fit.inequality_multipliers)
            };
            for j in 0..2 {
                let gradient = exact_dot(
                    [
                        (2.0, fit.x[j]),
                        (c[j], 1.0),
                        (-a[j], multipliers[0]),
                        (-a[j + 2], multipliers[1]),
                        (-fit.lower_multipliers[j], 1.0),
                    ]
                    .into_iter(),
                );
                assert!(gradient.abs() <= error);
            }
        }

        // This smaller right-hand side implies x[0] < 0 exactly.
        assert_eq!(
            solve_dense_qp(
                &h,
                &[0.0; 2],
                Some((&e, &[3.0 - 16.0 * f64::EPSILON, 7.0])),
                None,
                &lb,
                &ub,
                &QpOptions::new(0.0, 100),
            ),
            Err(QpError::Infeasible)
        );
    }

    #[test]
    fn dense_qp_resolves_degenerate_homogeneous_inequalities() {
        let g = [
            [-1.0, -4.0, 2.0],
            [1.0, -1.0, 0.0],
            [0.0, -1.0, -2.0],
            [3.0, 4.0, 4.0],
            [-3.0, 0.0, 0.0],
            [3.0, 0.0, 3.0],
        ];
        let b = [2.0, 0.0, -2.0, 4.0, 0.0, 3.0];
        let fit = solve_dense_qp(
            &[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            &[1.0, -2.0, -1.0],
            None,
            Some((g.as_flattened(), &b)),
            &[0.0; 3],
            &[f64::INFINITY; 3],
            &QpOptions::default(),
        )
        .unwrap();

        // At [0, 0, 1] every inequality and two bounds are tight. The
        // multipliers with Gᵀ z + l = [1, -2, 1] of least norm.
        assert_eq!(fit.x, [0.0, 0.0, 1.0]);
        assert_eq!(fit.objective.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            fit.inequality_multipliers,
            [
                22.0 / 63.0,
                622.0 / 1953.0,
                556.0 / 1953.0,
                0.0,
                0.0,
                9.0 / 31.0
            ]
        );
        assert_eq!(fit.lower_multipliers, [312.0 / 1953.0, 0.0, 0.0]);
        assert_eq!(fit.active_set.len(), 8);
    }

    #[test]
    fn dense_qp_recovers_when_unconstrained_minimizer_overflows() {
        let fit = solve_dense_qp(
            &[1e-300],
            &[1e100],
            None,
            None,
            &[0.0],
            &[1.0],
            &QpOptions::default(),
        )
        .unwrap();
        // At x = 0 the gradient is the lower multiplier exactly.
        assert_eq!(fit.x, [0.0]);
        assert_eq!(fit.objective.to_bits(), 0.0_f64.to_bits());
        assert_eq!(fit.lower_multipliers, [1e100]);
        assert_eq!(fit.active_set, [QpConstraint::LowerBound(0)]);

        let fit = solve_dense_qp(
            &[2e-300, 1e-300, 1e-300, 2e-300],
            &[1e100, -1e100],
            None,
            None,
            &[0.0; 2],
            &[1.0; 2],
            &QpOptions::default(),
        )
        .unwrap();
        // The exact correction to each multiplier is smaller than half an ulp.
        assert_eq!(fit.x, [0.0, 1.0]);
        assert_eq!(fit.lower_multipliers, [1e100, 0.0]);
        assert_eq!(fit.upper_multipliers, [0.0, 1e100]);
        assert_eq!(fit.objective.to_bits(), (-1e100_f64).to_bits());
    }

    #[test]
    fn dense_qp_accepts_a_wide_inequality() {
        let fit = solve_dense_qp(
            &[2.0],
            &[-2.0],
            None,
            Some((&[1e-200], &[-1e200])),
            &[f64::NEG_INFINITY],
            &[f64::INFINITY],
            &QpOptions::default(),
        )
        .unwrap();
        assert_eq!(fit.x, [1.0]);
        assert_eq!(fit.objective.to_bits(), (-1.0_f64).to_bits());
        assert_eq!(fit.inequality_multipliers, [0.0]);
        assert!(fit.active_set.is_empty());
    }
}
