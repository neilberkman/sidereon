//! Goldfarb–Idnani active-set solver for small dense convex quadratic programs.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::BTreeSet;

use nalgebra::DMatrix;
use num_bigint::BigInt;

use crate::lsq_linear::{validate_bounds, LinearLeastSquaresError};
use crate::portable::{f64_max, f64_min, Portable};
use crate::trf::exact_dot;

mod recovery;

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
    /// The active set repeated in finite precision.
    Cycling,
    /// The total number of active-set additions and deletions reached the limit.
    StepLimit {
        limit: usize,
    },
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

/// Tolerances and work budget for a dense quadratic program.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct QpOptions {
    /// Relative feasibility tolerance for the constraints and rank tests.
    pub tolerance: f64,
    /// Maximum number of active-set changes across all phases.
    pub max_steps: usize,
}

impl QpOptions {
    pub fn new(tolerance: f64, max_steps: usize) -> Self {
        Self {
            tolerance,
            max_steps,
        }
    }
}

impl Default for QpOptions {
    fn default() -> Self {
        Self::new(64.0 * f64::EPSILON, 10_000)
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

/// A finite optimal point of a strictly convex problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QpStatus {
    Optimal,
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
    /// Working set at termination. Tight dependent rows can have zero
    /// multipliers and be absent from this set.
    pub active_set: Vec<QpConstraint>,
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
/// No returned parameter lies outside its bounds, and one whose bound is in
/// [`QpResult::active_set`] equals that bound exactly. The other constraints
/// hold within [`QpOptions::tolerance`].
///
/// Goldfarb–Idnani keeps the current violated constraint pending across all
/// dual steps. Each zero-length dual step removes an active inequality.
/// With a fixed working set the exact problem has one minimizer, and a full
/// step strictly increases the dual objective. Input-order tie breaking,
/// detection of repeated working sets, and a step budget bound the run.
/// Exact arithmetic resolves ambiguous violations and repeated working sets
/// from the floating-point solve within the same step budget.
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
/// assert!((fit.x[0] - 1.0).abs() < 1e-12);
/// assert!(fit.x[1].abs() < 1e-12);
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
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 || options.tolerance >= 1.0 {
        return Err(invalid(
            "tolerance",
            "must be finite and between zero and one",
        ));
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
    let h_size = max_abs(h);
    let c_size = max_abs(c);
    let h_exponent = libm::frexp(h_size).1;
    let scale = if h_exponent.abs() > 250 {
        h_exponent
    } else {
        0
    };
    let h_scaled: Vec<_> = h.iter().map(|&x| libm::scalbn(x, -scale)).collect();
    let c_scaled: Vec<_> = c.iter().map(|&x| libm::scalbn(x, -scale)).collect();
    let factor = inverse_cholesky(&h_scaled, n);
    let uncertain = factor.as_ref().is_none_or(|j| {
        let largest = max_abs(j.as_slice());
        n > 0 && largest > 1.0 / (f64::EPSILON * n as f64 * libm::scalbn(h_size, -scale)).sqrt()
    });
    if uncertain {
        match exact_curvature(h, n) {
            Curvature::Indefinite => return Err(QpError::NonConvex),
            Curvature::Semidefinite => {
                classify_singular(h, c, &rows, &mut budget)?;
                return Err(QpError::SemidefiniteHessian);
            }
            Curvature::Definite => {}
        }
    }
    let normalized: Vec<_> = rows.iter().map(Row::normalized).collect();
    let attempt = if let Some(j) = factor.filter(|_| {
        c_scaled.iter().all(|x| x.is_finite()) && normalized.iter().all(|row| row.b.is_finite())
    }) {
        let mut fit = ActiveSet::new(j, &c_scaled);
        fit.solve(&normalized, options.tolerance, &mut budget)
            .and_then(|()| {
                let value = objective(h, c, &fit.x, c_size);
                if value.is_finite() && fit.x.iter().all(|x| x.is_finite()) {
                    Ok((fit.x, value, fit.active, fit.dual))
                } else {
                    Err(QpError::NumericalFailure)
                }
            })
    } else {
        Err(QpError::NumericalFailure)
    };
    let (x, objective, active, dual, rows, scale) = match attempt {
        Ok((x, objective, active, dual)) => (x, objective, active, dual, normalized, scale),
        Err(QpError::NumericalFailure | QpError::Infeasible | QpError::Cycling) => {
            // Dependence and repeated sets in floating point cannot certify
            // infeasibility. Test the original constraints without tolerances.
            let fit = recovery::solve(h, c, &rows, &mut budget)?;
            (fit.x, fit.objective, fit.active, fit.dual, rows, 0)
        }
        Err(error) => return Err(error),
    };
    let mut result = QpResult {
        objective,
        x,
        equality_multipliers: vec![0.0; eq.1.len()],
        inequality_multipliers: vec![0.0; ineq.1.len()],
        lower_multipliers: vec![0.0; n],
        upper_multipliers: vec![0.0; n],
        active_set: Vec::with_capacity(active.len()),
        steps: budget.used,
        status: QpStatus::Optimal,
    };
    for (index, multiplier) in active.into_iter().zip(dual) {
        let row = &rows[index];
        let value = if scale == 0 {
            multiplier / row.scale
        } else {
            let (s, exp) = libm::frexp(row.scale);
            let (u, ue) = libm::frexp(multiplier);
            libm::scalbn(u / s, scale - exp + ue)
        };
        if !value.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        result.active_set.push(row.kind);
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

fn objective(h: &[f64], c: &[f64], x: &[f64], c_size: f64) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let n = x.len();
    let linearized: Vec<_> = (0..n)
        .map(|i| 0.5 * dot(&h[i * n..(i + 1) * n], x) + c[i])
        .collect();
    if linearized.iter().all(|v| v.is_finite()) {
        return dot(&linearized, x);
    }
    let (_, exp) = libm::frexp(f64_max(max_abs(h), c_size));
    let scaled: Vec<_> = (0..n)
        .map(|i| {
            exact_dot(
                h[i * n..(i + 1) * n]
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| (libm::scalbn(a, -exp), 0.5 * b))
                    .chain([(libm::scalbn(c[i], -exp), 1.0)]),
            )
        })
        .collect();
    if scaled.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    libm::scalbn(dot(&scaled, x), exp)
}

#[derive(Clone)]
struct Row {
    a: Vec<f64>,
    b: f64,
    scale: f64,
    kind: QpConstraint,
    equality: bool,
}

impl Row {
    fn normalized(&self) -> Self {
        let scale = max_abs(&self.a);
        Self {
            a: self.a.iter().map(|x| x / scale).collect(),
            b: self.b / scale,
            scale,
            kind: self.kind,
            equality: self.equality,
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
        scale: 1.0,
        kind,
        equality,
    });
    Ok(())
}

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

struct ActiveSet {
    // J Jᵀ = H⁻¹ and Jᵀ A_activeᵀ = [R; 0], with upper triangular R.
    j: DMatrix<f64>,
    r: DMatrix<f64>,
    x: Vec<f64>,
    dual: Vec<f64>,
    active: Vec<usize>,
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
        }
    }

    fn solve(&mut self, rows: &[Row], tolerance: f64, budget: &mut Budget) -> Result<(), QpError> {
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
        let mut seen = BTreeSet::new();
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
                for &i in &self.active {
                    let row = &rows[i];
                    if violation(row, &self.x, tolerance, true)? != 0.0 {
                        return Err(QpError::NumericalFailure);
                    }
                    match row.kind {
                        QpConstraint::LowerBound(j) => self.x[j] = row.b,
                        QpConstraint::UpperBound(j) => self.x[j] = -row.b,
                        _ => {}
                    }
                }
                // The tolerance admits small violations of other bounds.
                for row in rows {
                    match row.kind {
                        QpConstraint::FixedBound(j) => self.x[j] = row.b,
                        QpConstraint::LowerBound(j) if self.x[j] < row.b => self.x[j] = row.b,
                        QpConstraint::UpperBound(j) if self.x[j] > -row.b => self.x[j] = -row.b,
                        _ => {}
                    }
                }
                for (i, row) in rows.iter().enumerate() {
                    let tight = self.active.contains(&i) || row.equality;
                    let residual = violation(row, &self.x, tolerance, tight)?;
                    if residual > 0.0 || (tight && residual != 0.0) {
                        return Err(QpError::NumericalFailure);
                    }
                }
                return Ok(());
            };
            // Normalized rows can read coordinates close to zero even when
            // the solve has errors on the scale of the whole point. Resolve
            // a small positive slack exactly before changing the working set.
            let coordinate_tolerance = (tolerance * (1 + self.x.len()) as f64) * max_abs(&self.x);
            if largest <= coordinate_tolerance {
                return Err(QpError::NumericalFailure);
            }
            let mut set = self.active.clone();
            set.sort_unstable();
            if !seen.insert(set) {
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

enum Curvature {
    Definite,
    Semidefinite,
    Indefinite,
}

fn exact_curvature(h: &[f64], n: usize) -> Curvature {
    // Fraction-free symmetric elimination. The positive previous pivot
    // preserves the signs of the exact Schur complement.
    let mut a: Vec<_> = h
        .iter()
        .map(|x| {
            let bits = x.to_bits();
            let e = ((bits >> 52) & 0x7ff) as usize;
            let mantissa = (bits & ((1 << 52) - 1)) | (u64::from(e != 0) << 52);
            let v = BigInt::from(mantissa) << e.saturating_sub(1);
            if x.is_sign_negative() {
                -v
            } else {
                v
            }
        })
        .collect();
    let mut previous = BigInt::from(1);
    for k in 0..n {
        if (k..n).any(|i| a[i * n + i].sign() == num_bigint::Sign::Minus) {
            return Curvature::Indefinite;
        }
        let Some(p) = (k..n).find(|&i| a[i * n + i] != BigInt::ZERO) else {
            return if (k..n).all(|i| (k..n).all(|j| a[i * n + j] == BigInt::ZERO)) {
                Curvature::Semidefinite
            } else {
                Curvature::Indefinite
            };
        };
        if p != k {
            for i in 0..n {
                a.swap(p * n + i, k * n + i);
            }
            for i in 0..n {
                a.swap(i * n + p, i * n + k);
            }
        }
        let pivot = a[k * n + k].clone();
        for i in k + 1..n {
            for j in i..n {
                let v = (&a[i * n + j] * &pivot - &a[i * n + k] * &a[k * n + j]) / &previous;
                a[i * n + j] = v.clone();
                a[j * n + i] = v;
            }
        }
        previous = pivot;
    }
    Curvature::Definite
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
                &options,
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

        // At [0, 0, 1] every inequality is tight. Multipliers on rows 0, 2,
        // and 5 of 4/11, 6/11, and 5/11 satisfy Gᵀz = [1, -2, 1].
        assert_eq!(fit.x, [0.0, 0.0, 1.0]);
        assert_eq!(fit.objective.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            fit.inequality_multipliers,
            [4.0 / 11.0, 0.0, 6.0 / 11.0, 0.0, 0.0, 5.0 / 11.0]
        );
        assert_eq!(fit.lower_multipliers, [0.0; 3]);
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
