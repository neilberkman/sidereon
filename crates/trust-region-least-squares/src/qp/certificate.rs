//! The exact solution on a working set, with proof that it is the minimizer.

use std::cmp::Ordering;

use num_bigint::BigInt;

use crate::least_norm::least_norm;
use crate::lifting::{decide, decompose, independent, Ball, Exact, Square, View};

use super::{QpConstraint, Row};

/// The minimizer and its multipliers, each number rounded once.
pub(super) struct Fit {
    pub x: Vec<f64>,
    pub objective: f64,
    /// The rows that hold as equations, in their order, and their multipliers.
    pub active: Vec<usize>,
    pub dual: Vec<f64>,
}

struct Problem<'a> {
    h: &'a [f64],
    c: &'a [f64],
    rows: &'a [Row],
    set: &'a [usize],
    /// The value of each variable that a bound of the set fixes.
    fixed: Vec<Option<f64>>,
    /// The unknowns of the system: the free variables, then the multipliers of
    /// the rows of the set that are no bounds.
    free: Vec<usize>,
    general: Vec<usize>,
}

/// The minimizer over the rows of the set as equations, or `Err` if it
/// violates another row or has a multiplier of the wrong sign. Evaluates to
/// nothing if the rows of the set depend on each other or the numbers exceed
/// the limit of size.
#[allow(clippy::result_unit_err)]
pub(super) fn certify(
    h: &[f64],
    c: &[f64],
    rows: &[Row],
    set: &[usize],
) -> Option<Result<Fit, ()>> {
    let n = c.len();
    // An exact zero has a positive sign.
    let mut fixed = vec![None; n];
    let mut general = Vec::new();
    for &i in set {
        match rows[i].kind {
            QpConstraint::LowerBound(j) | QpConstraint::FixedBound(j) => {
                fixed[j] = Some(rows[i].b + 0.0);
            }
            QpConstraint::UpperBound(j) => fixed[j] = Some(-rows[i].b + 0.0),
            _ => general.push(i),
        }
    }
    let free: Vec<_> = (0..n).filter(|&j| fixed[j].is_none()).collect();
    let problem = Problem {
        h,
        c,
        rows,
        set,
        fixed,
        free,
        general,
    };
    decide(&problem.system(), |view| problem.answer(view))
}

impl Problem<'_> {
    /// `H x - Aᵀ u = -c` and `A x = b` for the unknowns.
    fn system(&self) -> Square {
        let (n, count) = (self.c.len(), self.free.len());
        let exponent = |x: f64| i64::from(libm::frexp(x).1);
        let mut units: Vec<_> = (self.free.iter())
            .map(|&j| -exponent(self.h[j * n + j]).div_euclid(2))
            .collect();
        for &i in &self.general {
            let row = &self.rows[i].a;
            let most = (self.free.iter().zip(&units))
                .filter(|(&j, _)| row[j] != 0.0)
                .map(|(&j, unit)| exponent(row[j]) + unit)
                .max();
            units.push(-most.unwrap_or(0));
        }
        let entry = |i: usize, j: usize| match (i < count, j < count) {
            (true, true) => self.h[self.free[i] * n + self.free[j]],
            (true, false) => -self.rows[self.general[j - count]].a[self.free[i]],
            (false, true) => self.rows[self.general[i - count]].a[self.free[j]],
            (false, false) => 0.0,
        };
        let fixed: Vec<_> = (self.fixed.iter().enumerate())
            .filter_map(|(j, value)| value.map(|value| (j, value)))
            .collect();
        let mut rhs: Vec<_> = self.free.iter().map(|&j| -self.c[j]).collect();
        rhs.extend(self.general.iter().map(|&i| self.rows[i].b));
        let known = |i: usize, j: usize| {
            if i < count {
                self.h[self.free[i] * n + j]
            } else {
                self.rows[self.general[i - count]].a[j]
            }
        };
        let rhs = Exact::residual(known, &rhs, &fixed);
        Square::new(entry, &rhs, &units, &units)
    }

    /// `Σ aⱼ xⱼ - b`.
    fn linear(&self, view: &View, a: &[f64], b: f64) -> Ball {
        let terms = self.free.iter().enumerate();
        let mut sum = view.form(terms.map(|(k, &j)| (k, a[j])), b);
        for (a, value) in a.iter().zip(&self.fixed) {
            if let Some(value) = value {
                let (m, e) = decompose(*value);
                sum.add(&view.constant(*a), m, e);
            }
        }
        sum
    }

    /// The multiplier of a bound of the set, `±(H x + c - Aᵀ u)ⱼ`.
    fn bound_multiplier(&self, view: &View, i: usize, j: usize) -> Ball {
        let n = self.c.len();
        let mut slope = self.linear(view, &self.h[j * n..(j + 1) * n], -self.c[j]);
        for (k, &i) in self.general.iter().enumerate() {
            let (m, e) = decompose(-self.rows[i].a[j]);
            slope.add(&view.get(self.free.len() + k), m, e);
        }
        if self.rows[i].a[j] < 0.0 {
            slope.mid = -slope.mid;
        }
        slope
    }

    /// The order of `aᵢ x` and `bᵢ`, for the rounded and the enclosed `x`.
    fn slack(&self, view: &View, i: usize, x: &[f64]) -> Option<Ordering> {
        let row = &self.rows[i];
        if let Some(j) = row.kind.variable() {
            // Rounding keeps the order.
            let bound = row.b * row.a[j];
            if x[j] != bound {
                return (x[j] * row.a[j]).partial_cmp(&row.b);
            }
        } else {
            let (mut sum, mut size, mut row_sum) = (-row.b, row.b.abs(), 0.0);
            for (a, x) in row.a.iter().zip(x) {
                sum += a * x;
                size += (a * x).abs();
                row_sum += a.abs();
            }
            // Each rounded number and operation errs by half an ulp. Below the
            // normal range half an ulp of a component is 2^-1075, which the
            // coefficient multiplies, and that of a product is 2^-1075 too.
            let error = f64::EPSILON * (x.len() + 4) as f64 * size
                + f64::MIN_POSITIVE * f64::EPSILON * (row_sum + x.len() as f64);
            if sum.abs() > 2.0 * error && size.is_finite() && row_sum.is_finite() {
                return sum.partial_cmp(&0.0);
            }
        }
        self.linear(view, &row.a, row.b).sign()
    }

    fn answer(&self, view: &View) -> Option<Result<Fit, ()>> {
        let count = self.free.len();
        // Multipliers of the rows of the set.
        let mut dual = Vec::with_capacity(self.set.len());
        for &i in self.set {
            let value = match self.rows[i].kind.variable() {
                Some(j) => self.bound_multiplier(view, i, j),
                None => {
                    let k = self.general.iter().position(|&k| k == i)?;
                    view.get(count + k)
                }
            };
            if !self.rows[i].equality && value.sign()? == Ordering::Less {
                return Some(Err(()));
            }
            dual.push(value);
        }
        let mut x: Vec<_> = self.fixed.iter().map(|x| x.unwrap_or(0.0)).collect();
        for (k, &j) in self.free.iter().enumerate() {
            x[j] = view.get(k).nearest(&view.den)?;
        }
        let mut tight = Vec::new();
        for (i, row) in self.rows.iter().enumerate() {
            if self.set.contains(&i) {
                continue;
            }
            match self.slack(view, i, &x)? {
                Ordering::Equal => tight.push(i),
                Ordering::Greater if !row.equality => {}
                _ => return Some(Err(())),
            }
        }
        // `xᵀ H x = -cᵀ x + bᵀ u`.
        let mut objective = self.linear(view, self.c, 0.0);
        for (&i, dual) in self.set.iter().zip(&dual) {
            let (m, e) = decompose(self.rows[i].b);
            objective.add(dual, m, e);
        }
        objective.exponent -= 1;
        let objective = objective.nearest(&view.den)?;

        let mut active: Vec<_> = self.set.iter().copied().zip(dual).collect();
        active.extend(tight.iter().map(|&i| (i, Ball::ZERO)));
        active.sort_by_key(|(i, _)| *i);
        let entry = |j: usize, k: usize| self.rows[active[k].0].a[j];
        let all: Vec<_> = (0..active.len()).collect();
        let unique =
            tight.is_empty() || independent(entry, self.c.len(), &all).len() == active.len();
        let dual = if unique {
            (active.iter())
                .map(|(_, dual)| dual.nearest(&view.den))
                .collect::<Option<_>>()?
        } else {
            if !view.is_exact() {
                return None;
            }
            let origin = View {
                mid: active.iter().map(|(_, dual)| dual.mid.clone()).collect(),
                rad: vec![BigInt::ZERO; active.len()],
                den: view.den.clone(),
                exponent: active.iter().map(|(_, dual)| dual.exponent).collect(),
            };
            let lower: Vec<_> = (active.iter())
                .map(|(i, _)| {
                    if self.rows[*i].equality {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    }
                })
                .collect();
            let upper = vec![f64::INFINITY; active.len()];
            least_norm(entry, self.c.len(), &origin, &lower, &upper, |least| {
                (0..active.len())
                    .map(|k| least.get(k).nearest(&least.den))
                    .collect::<Option<Vec<_>>>()
            })?
        };
        Some(Ok(Fit {
            x,
            objective,
            active: active.into_iter().map(|(i, _)| i).collect(),
            dual,
        }))
    }
}
