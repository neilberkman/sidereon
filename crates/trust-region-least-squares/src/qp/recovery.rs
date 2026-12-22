//! Exact Goldfarb–Idnani steps for resolving range and feasibility failures.

use std::collections::BTreeSet;

use num_traits::{Signed, ToPrimitive, Zero};

use crate::rational::{self as exact, rational, Rational};

use super::{Budget, QpError, Row};

pub(super) struct Fit {
    pub x: Vec<f64>,
    pub objective: f64,
    pub active: Vec<usize>,
    pub dual: Vec<f64>,
}

pub(super) fn solve(
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    budget: &mut Budget,
) -> Result<Fit, QpError> {
    let mut solver = Solver::new(h, c, rows);
    solver.solve(budget)?;
    let hx: Vec<_> = solver
        .h
        .iter()
        .map(|row| exact::dot(row, &solver.x))
        .collect();
    let objective = exact::dot(&hx, &solver.x) / rational(2.0) + exact::dot(&solver.c, &solver.x);
    Ok(Fit {
        x: solver.x.iter().map(|v| v.to_f64().unwrap()).collect(),
        objective: objective.to_f64().unwrap(),
        active: solver.active,
        dual: solver.dual.iter().map(|v| v.to_f64().unwrap()).collect(),
    })
}

pub(super) fn feasible(h: &[f64], rows: &[Row], budget: &mut Budget) -> Result<(), QpError> {
    let n = h.len().isqrt();
    Solver::new(h, &vec![0.0; n], rows).solve(budget)
}

struct Solver {
    h: Vec<Vec<Rational>>,
    c: Vec<Rational>,
    a: Vec<Vec<Rational>>,
    b: Vec<Rational>,
    equality: Vec<bool>,
    x: Vec<Rational>,
    active: Vec<usize>,
    dual: Vec<Rational>,
}

impl Solver {
    fn new(h: &[f64], c: &[f64], rows: &[Row]) -> Self {
        let vector = |row: &[f64]| row.iter().copied().map(rational).collect();
        Self {
            h: (0..c.len())
                .map(|i| vector(&h[i * c.len()..(i + 1) * c.len()]))
                .collect(),
            c: vector(c),
            a: rows.iter().map(|row| vector(&row.a)).collect(),
            b: rows.iter().map(|row| rational(row.b)).collect(),
            equality: rows.iter().map(|row| row.equality).collect(),
            x: Vec::new(),
            active: Vec::new(),
            dual: Vec::new(),
        }
    }

    fn solve(&mut self, budget: &mut Budget) -> Result<(), QpError> {
        self.x = self.kkt(&self.c.iter().map(|c| -c).collect::<Vec<_>>())?;
        for i in 0..self.equality.len() {
            if !self.equality[i] {
                break;
            }
            self.include(i, budget)?;
        }
        let mut seen = BTreeSet::new();
        loop {
            let mut largest = Rational::zero();
            let mut pending = None;
            for i in 0..self.b.len() {
                if self.equality[i] || self.active.contains(&i) {
                    continue;
                }
                let slack = &self.b[i] - exact::dot(&self.a[i], &self.x);
                if slack > largest {
                    (largest, pending) = (slack, Some(i));
                }
            }
            let Some(i) = pending else { return Ok(()) };
            let mut set = self.active.clone();
            set.sort_unstable();
            if !seen.insert(set) {
                return Err(QpError::Cycling);
            }
            self.include(i, budget)?;
        }
    }

    /// Solve for the direction with the current active rows held fixed.
    fn kkt(&self, rhs: &[Rational]) -> Result<Vec<Rational>, QpError> {
        let n = self.c.len();
        let k = self.active.len();
        let mut rows: Vec<Vec<_>> = (0..n)
            .map(|i| {
                self.h[i]
                    .iter()
                    .cloned()
                    .chain(self.active.iter().map(|&j| -&self.a[j][i]))
                    .chain([rhs[i].clone()])
                    .collect()
            })
            .collect();
        rows.extend(self.active.iter().map(|&i| {
            self.a[i]
                .iter()
                .cloned()
                .chain(vec![Rational::zero(); k + 1])
                .collect()
        }));
        exact::solve(rows, n + k).ok_or(QpError::NumericalFailure)
    }

    fn include(&mut self, i: usize, budget: &mut Budget) -> Result<(), QpError> {
        let mut multiplier = Rational::zero();
        loop {
            let direction = self.kkt(&self.a[i])?;
            let (z, dual_rate) = direction.split_at(self.x.len());
            let derivative = exact::dot(&self.a[i], z);
            let slack = &self.b[i] - exact::dot(&self.a[i], &self.x);
            if derivative.is_zero() && self.equality[i] && slack.is_zero() {
                return Ok(());
            }
            let primal = (!derivative.is_zero()).then(|| slack / derivative);
            let mut leaving = None;
            let mut step = primal;
            for (k, (rate, &row)) in dual_rate.iter().zip(&self.active).enumerate() {
                if !self.equality[row] && rate.is_negative() {
                    let bound = -&self.dual[k] / rate;
                    if step.as_ref().is_none_or(|t| &bound < t)
                        || (step.as_ref() == Some(&bound)
                            && leaving.is_some_and(|j| row < self.active[j]))
                    {
                        (step, leaving) = (Some(bound), Some(k));
                    }
                }
            }
            let step = step.ok_or(QpError::Infeasible)?;
            budget.step()?;
            for (x, rate) in self.x.iter_mut().zip(z) {
                *x += &step * rate;
            }
            for (dual, rate) in self.dual.iter_mut().zip(dual_rate) {
                *dual += &step * rate;
            }
            multiplier += step;
            if let Some(leaving) = leaving {
                self.active.remove(leaving);
                self.dual.remove(leaving);
            } else {
                self.active.push(i);
                self.dual.push(multiplier);
                return Ok(());
            }
        }
    }
}
