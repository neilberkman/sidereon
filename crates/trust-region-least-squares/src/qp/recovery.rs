//! Goldfarb–Idnani steps with exact decisions, for problems that binary64
//! does not resolve.

use std::cmp::Ordering;

use crate::exact::{dot, with_enough_limbs, Ldl, Lost, Meter, Number};
use crate::lifting::{combine, dependent, View};
use crate::modular::{Field, Primes};

use super::certificate::{certify, Fit};
use super::{Budget, QpError, Row};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Curvature {
    Definite,
    Semidefinite,
    Indefinite,
}

/// The number of variables up to which the steps are short from no rows at all.
const FEW: usize = 12;

/// Limit for the products of limbs of all exact steps of a solve, about a minute
/// of work.
pub(super) const LIMIT: u64 = 50_000_000_000;

/// The exact minimizer within `limit` products of limbs. Larger problems start
/// from the rows of `start` that keep nonnegative multipliers, and each higher
/// precision goes on from the rows that the one before it reached.
pub(super) fn solve(
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    start: &[usize],
    budget: &mut Budget,
    limit: u64,
) -> Result<Fit, QpError> {
    let mut set = if c.len() <= FEW {
        Vec::new()
    } else {
        start.to_vec()
    };
    let meter = Meter::new(limit);
    let numbers = rows.iter().flat_map(|row| row.a.iter().chain([&row.b]));
    let primes = Primes::of_numbers(h.iter().chain(c).chain(numbers));
    let solved = with_enough_limbs!(
        c.len(),
        // The meter counts what the steps take.
        0.0,
        primes,
        solve_with(h, c, rows, &mut set, budget, &meter)
    );
    solved.map_err(|Lost| QpError::NumericalFailure)?
}

pub(super) fn feasible(h: &[f64], rows: &[Row], budget: &mut Budget) -> Result<(), QpError> {
    solve(h, &vec![0.0; h.len().isqrt()], rows, &[], budget, LIMIT).map(|_| ())
}

/// Whether row `i` is proven to contradict the rows of `set`, which are
/// independent. With `aᵢ = Σ rₖ aₖ`, where no inequality of the set has a
/// positive `rₖ`, all points that satisfy the set have `aᵢ x <= Σ rₖ bₖ`.
pub(super) fn contradicts(rows: &[Row], set: &[usize], i: usize) -> bool {
    let variables: Vec<_> = (0..rows[i].a.len()).collect();
    let question = |rates: &View| {
        for (k, &row) in set.iter().enumerate() {
            let rate = rates.form([(k, 1.0)].into_iter(), 0.0).sign()?;
            if !rows[row].equality && rate == Ordering::Greater {
                return Some(false);
            }
        }
        let terms = set.iter().map(|&k| rows[k].b).enumerate();
        let excess = rates.form(terms, rows[i].b).sign()?;
        Some(excess == Ordering::Less || (rows[i].equality && excess == Ordering::Greater))
    };
    combine(|j, k| rows[k].a[j], &variables, set, i, question) == Some(true)
}

pub(super) fn curvature(h: &[f64], n: usize) -> Result<Curvature, QpError> {
    let primes = Primes::of_numbers(h);
    let meter = Meter::new(LIMIT);
    with_enough_limbs!(n, 0.0, primes, curvature_with(h, n, &meter))
        .map_err(|Lost| QpError::NumericalFailure)
}

/// The curvature with a proof.
fn curvature_with<N: Number>(
    field: Field,
    h: &[f64],
    n: usize,
    meter: &Meter,
) -> Result<Curvature, Lost> {
    let factor = factor::<N>(&field, h, n, meter)?;
    let definite = factor_of_definite::<N::Proven>(&field, h, n, &factor.basis, meter)?;
    match factor.curvature {
        Curvature::Definite => {}
        // The rank of the matrix is that of its definite part.
        Curvature::Semidefinite => {
            let all: Vec<_> = (0..n).collect();
            let entry = |i: usize, j: usize| h[i * n + j];
            if dependent(entry, &all, &factor.basis, &factor.dependent).contains(&false) {
                return Err(Lost);
            }
        }
        Curvature::Indefinite => {
            let (i, beside) = factor.negative.ok_or(Lost)?;
            let entry = |k: usize, l: usize| N::Proven::new(h[k * n + l], &field);
            let column = |i: usize| factor.basis.iter().map(|&k| entry(k, i)).collect();
            let border = definite.border(column(i), entry(i, i));
            if let Some(j) = beside {
                // The Schur complement of the definite part has a zero at `j`
                // and a nonzero number beside it.
                let mut rows = factor.basis.clone();
                rows.push(j);
                let zero = dependent(|k, l| h[k * n + l], &rows, &factor.basis, &[j]);
                let other = definite.border(column(j), entry(j, j));
                let number = entry(i, j).sub(&dot(&other.reduced, &border.row));
                if zero != [true] || number.sign()? == Ordering::Equal {
                    return Err(Lost);
                }
            } else if border.pivot.sign()? != Ordering::Less {
                return Err(Lost);
            }
        }
    }
    Ok(factor.curvature)
}

/// `L D Lᵀ` of a principal part that is definite.
fn factor_of_definite<N: Number>(
    field: &Field,
    h: &[f64],
    n: usize,
    part: &[usize],
    meter: &Meter,
) -> Result<Ldl<N>, Lost> {
    let mut factor = Ldl::new();
    for (k, &i) in part.iter().enumerate() {
        meter.check()?;
        let entry = |j: usize| N::new(h[i * n + j], field);
        let border = factor.border(part[..k].iter().map(|&j| entry(j)).collect(), entry(i));
        if border.pivot.sign()? != Ordering::Greater {
            return Err(Lost);
        }
        factor.push(border)?;
    }
    Ok(factor)
}

struct Factor<N: Number> {
    curvature: Curvature,
    ldl: Ldl<N>,
    /// The rows of the factor, and those that depend on them.
    basis: Vec<usize>,
    dependent: Vec<usize>,
    /// For an indefinite matrix, a row with a negative number on the diagonal of
    /// its Schur complement, or a row and a dependent one with a nonzero number
    /// where the two meet.
    negative: Option<(usize, Option<usize>)>,
}

/// `L D Lᵀ = H` without the rows that depend on earlier ones.
fn factor<N: Number>(field: &Field, h: &[f64], n: usize, meter: &Meter) -> Result<Factor<N>, Lost> {
    let mut out = Factor {
        curvature: Curvature::Indefinite,
        ldl: Ldl::new(),
        basis: Vec::with_capacity(n),
        dependent: Vec::new(),
        negative: None,
    };
    let mut zeros: Vec<Vec<N>> = Vec::new();
    for i in 0..n {
        meter.check()?;
        let entry = |j: usize| N::new(h[i * n + j], field);
        let column = out.basis.iter().map(|&j| entry(j)).collect();
        let border = out.ldl.border(column, entry(i));
        // A semidefinite matrix has zeros beside a zero on the diagonal of
        // each of its Schur complements.
        for (&j, reduced) in out.dependent.iter().zip(&zeros) {
            let beside = entry(j).sub(&dot(reduced, &border.row));
            if beside.sign()? != Ordering::Equal {
                out.negative = Some((i, Some(j)));
                return Ok(out);
            }
        }
        match border.pivot.sign()? {
            Ordering::Less => {
                out.negative = Some((i, None));
                return Ok(out);
            }
            Ordering::Equal => {
                out.dependent.push(i);
                zeros.push(border.reduced);
            }
            Ordering::Greater => {
                out.ldl.push(border)?;
                out.basis.push(i);
            }
        }
    }
    out.curvature = if out.dependent.is_empty() {
        Curvature::Definite
    } else {
        Curvature::Semidefinite
    };
    Ok(out)
}

enum Stop {
    Lost,
    /// The row seems to contradict the active ones.
    Blocked(usize),
    Qp(QpError),
}

impl From<Lost> for Stop {
    fn from(_: Lost) -> Self {
        Self::Lost
    }
}

impl From<QpError> for Stop {
    fn from(error: QpError) -> Self {
        Self::Qp(error)
    }
}

fn solve_with<N: Number>(
    field: Field,
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    set: &mut Vec<usize>,
    budget: &mut Budget,
    meter: &Meter,
) -> Result<Result<Fit, QpError>, Lost> {
    let factor = factor::<N>(&field, h, c.len(), meter)?;
    if factor.curvature != Curvature::Definite {
        return Err(Lost);
    }
    let mut solver = Solver::new(&field, factor.ldl, c, rows, meter);
    let end = solver.start(set, budget).and_then(|()| {
        let end = solver.solve(budget);
        set.clone_from(&solver.active);
        end
    });
    match end {
        // More limbs decide where a residue misled the steps.
        Ok(()) => match certify(h, c, rows, &solver.active) {
            Some(Ok(fit)) => Ok(Ok(fit)),
            _ => Err(Lost),
        },
        Err(Stop::Blocked(i)) if contradicts(rows, &solver.active, i) => {
            Ok(Err(QpError::Infeasible))
        }
        Err(Stop::Qp(error)) => Ok(Err(error)),
        Err(Stop::Lost | Stop::Blocked(_)) => Err(Lost),
    }
}

struct Solver<'a, N: Number> {
    rows: &'a [Row],
    /// The nonzero coefficients and the right-hand side of each row.
    a: Vec<Vec<(usize, N)>>,
    b: Vec<N>,
    hessian: Ldl<N>,
    /// The unconstrained minimizer.
    free: Vec<N>,
    x: Vec<N>,
    active: Vec<usize>,
    dual: Vec<N>,
    /// The active rows times `L⁻ᵀ`, and their Gram matrix `A H⁻¹ Aᵀ`.
    reduced: Vec<Vec<N>>,
    gram: Ldl<N>,
    meter: &'a Meter,
}

impl<'a, N: Number> Solver<'a, N> {
    fn new(field: &Field, hessian: Ldl<N>, c: &[f64], rows: &'a [Row], meter: &'a Meter) -> Self {
        let mut free: Vec<_> = c.iter().map(|&c| N::new(-c, field)).collect();
        hessian.solve(&mut free);
        Self {
            rows,
            a: rows
                .iter()
                .map(|row| {
                    let entries = row.a.iter().enumerate().filter(|(_, &a)| a != 0.0);
                    entries.map(|(j, &a)| (j, N::new(a, field))).collect()
                })
                .collect(),
            b: rows.iter().map(|row| N::new(row.b, field)).collect(),
            hessian,
            x: free.clone(),
            free,
            active: Vec::new(),
            dual: Vec::new(),
            reduced: Vec::new(),
            gram: Ldl::new(),
            meter,
        }
    }

    fn slack(&self, i: usize) -> N {
        self.a[i].iter().fold(self.b[i].clone(), |slack, (j, a)| {
            slack.sub(&a.mul(&self.x[*j]))
        })
    }

    /// Row `i` times `L⁻ᵀ`, and that times `D⁻¹`.
    fn reduce(&self, i: usize) -> (Vec<N>, Vec<N>) {
        let mut reduced = vec![N::zero(); self.x.len()];
        for (j, a) in &self.a[i] {
            reduced[*j] = a.clone();
        }
        self.hessian.forward(&mut reduced);
        let mut scaled = reduced.clone();
        self.hessian.scale(&mut scaled);
        (reduced, scaled)
    }

    /// `H⁻¹` times a vector that is already multiplied by `L⁻¹`.
    fn expand(&self, mut reduced: Vec<N>) -> Vec<N> {
        self.hessian.scale(&mut reduced);
        self.hessian.backward(&mut reduced);
        reduced
    }

    /// Append a row to the working set unless it depends on the set.
    fn push(&mut self, i: usize) -> Result<bool, Lost> {
        self.meter.check()?;
        let (reduced, scaled) = self.reduce(i);
        let column = self.reduced.iter().map(|row| dot(row, &scaled)).collect();
        let border = self.gram.border(column, dot(&reduced, &scaled));
        if border.pivot.sign()? == Ordering::Equal {
            return Ok(false);
        }
        self.gram.push(border)?;
        self.active.push(i);
        self.reduced.push(reduced);
        self.dual.push(N::zero());
        Ok(true)
    }

    fn remove(&mut self, at: usize) -> Result<(), Lost> {
        self.meter.check()?;
        self.active.remove(at);
        self.dual.remove(at);
        self.reduced.remove(at);
        self.gram.remove(at)?;
        if let Some(loose) = self.gram.first_loose() {
            self.gram.truncate(loose);
            for (k, row) in self.reduced.iter().enumerate().skip(loose) {
                let mut scaled = row.clone();
                self.hessian.scale(&mut scaled);
                let column = self.reduced[..k]
                    .iter()
                    .map(|row| dot(row, &scaled))
                    .collect();
                self.gram
                    .push(self.gram.border(column, dot(row, &scaled)))?;
            }
        }
        Ok(())
    }

    /// Move to the minimizer over the working set.
    fn minimize(&mut self) {
        self.x.clone_from(&self.free);
        self.dual = self.active.iter().map(|&i| self.slack(i)).collect();
        self.gram.solve(&mut self.dual);
        let mut step = vec![N::zero(); self.x.len()];
        for (row, dual) in self.reduced.iter().zip(&self.dual) {
            for (step, a) in step.iter_mut().zip(row) {
                *step = step.add(&a.mul(dual));
            }
        }
        let step = self.expand(step);
        for (x, step) in self.x.iter_mut().zip(&step) {
            *x = x.add(step);
        }
    }

    /// Take over the equalities and those other rows of a working set that
    /// have nonnegative multipliers together.
    fn start(&mut self, set: &[usize], budget: &mut Budget) -> Result<(), Stop> {
        let rows = self.rows;
        let mut redundant = Vec::new();
        for (i, _) in rows.iter().enumerate().take_while(|(_, row)| row.equality) {
            if !self.push(i)? {
                redundant.push(i);
            } else if !set.contains(&i) {
                budget.step()?;
            }
        }
        self.minimize();
        for i in redundant {
            if self.slack(i).sign()? != Ordering::Equal {
                return Err(Stop::Blocked(i));
            }
        }
        for &i in set.iter().filter(|&&i| !rows[i].equality) {
            self.push(i)?;
        }
        if self.active.iter().all(|&i| rows[i].equality) {
            return Ok(());
        }
        loop {
            self.minimize();
            let mut dropped = false;
            for k in (0..self.active.len()).rev() {
                if !rows[self.active[k]].equality && self.dual[k].sign()? == Ordering::Less {
                    self.remove(k)?;
                    dropped = true;
                }
            }
            if !dropped {
                return Ok(());
            }
        }
    }

    /// Every full step increases the dual objective, and the partial steps
    /// between two full steps only remove rows. No working set returns, so
    /// the number of steps is finite.
    fn solve(&mut self, budget: &mut Budget) -> Result<(), Stop> {
        loop {
            let mut largest = N::zero();
            let mut pending = None;
            for i in 0..self.rows.len() {
                if self.rows[i].equality || self.active.contains(&i) {
                    continue;
                }
                let slack = self.slack(i);
                // Any violated row will do where the largest is uncertain.
                let larger = slack.order(&largest).unwrap_or(Ordering::Equal);
                if slack.sign()? == Ordering::Greater && larger == Ordering::Greater {
                    (largest, pending) = (slack, Some(i));
                }
            }
            let Some(i) = pending else {
                self.minimize();
                return Ok(());
            };
            self.include(i, budget)?;
        }
    }

    fn include(&mut self, i: usize, budget: &mut Budget) -> Result<(), Stop> {
        let (reduced, scaled) = self.reduce(i);
        let diagonal = dot(&reduced, &scaled);
        let mut multiplier = N::zero();
        loop {
            self.meter.check()?;
            let column = self.reduced.iter().map(|row| dot(row, &scaled)).collect();
            let border = self.gram.border(column, diagonal.clone());
            let mut rates = border.row.clone();
            self.gram.backward(&mut rates);
            let mut step = match border.pivot.sign()? {
                Ordering::Equal => None,
                _ => Some(self.slack(i).mul(&border.pivot.recip()?)),
            };
            let mut leaving = None;
            for (k, (rate, &row)) in rates.iter().zip(&self.active).enumerate() {
                if self.rows[row].equality || rate.sign()? != Ordering::Greater {
                    continue;
                }
                let bound = self.dual[k].mul(&rate.recip()?);
                let order = match &step {
                    None => Ordering::Less,
                    Some(step) => bound.order(step)?,
                };
                if order == Ordering::Less
                    || (order == Ordering::Equal
                        && leaving.is_some_and(|j: usize| row < self.active[j]))
                {
                    (step, leaving) = (Some(bound), Some(k));
                }
            }
            let step = step.ok_or(Stop::Blocked(i))?;
            budget.step()?;
            if border.pivot.sign()? != Ordering::Equal {
                let mut direction = reduced.clone();
                for (row, rate) in self.reduced.iter().zip(&rates) {
                    for (value, a) in direction.iter_mut().zip(row) {
                        *value = value.sub(&a.mul(rate));
                    }
                }
                let direction = self.expand(direction);
                for (x, z) in self.x.iter_mut().zip(&direction) {
                    *x = x.add(&step.mul(z));
                }
            }
            for (dual, rate) in self.dual.iter_mut().zip(&rates) {
                *dual = dual.sub(&step.mul(rate));
            }
            multiplier = multiplier.add(&step);
            if let Some(leaving) = leaving {
                self.remove(leaving)?;
            } else {
                self.gram.push(border)?;
                self.active.push(i);
                self.reduced.push(reduced);
                self.dual.push(multiplier);
                // The steps add up their error bounds.
                if self.x.iter().chain(&self.dual).any(N::is_loose) {
                    self.minimize();
                }
                return Ok(());
            }
        }
    }
}
