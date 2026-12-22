//! The exact solution on a set of free parameters, with proof that it is the
//! minimum.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BTreeSet;

use num_bigint::BigInt;

use crate::least_norm::least_norm;
use crate::lifting::{decide, decompose, dependent, independent, moments, Ball, Exact, Gram, View};

use super::{independent_solution, nearly_dependent_columns, Problem};
use crate::portable::{f64_max, f64_min};

/// The minimizer with its residual, each number rounded once.
pub(crate) struct Fit {
    pub(crate) x: Vec<f64>,
    pub(crate) fun: Vec<f64>,
    pub(crate) cost: f64,
    pub(crate) norm: f64,
    pub(crate) mask: Vec<i8>,
}

/// The difference between a working set and one with a smaller cost.
struct Changes {
    /// Parameters and their new sides.
    sides: Vec<(usize, i8)>,
    /// The solution on the working set, if it is within the bounds.
    values: Option<Vec<f64>>,
}

struct Set<'a> {
    problem: &'a Problem<'a>,
    mask: &'a [i8],
    /// Free parameters with independent columns.
    basis: Vec<usize>,
    /// The other free parameters, which keep the given values. Their columns
    /// depend on the basis.
    held: Vec<usize>,
    values: Vec<f64>,
    /// The data without the contributions of all other parameters.
    data: Exact,
    /// Columns that depend on the basis, among those whose slope the first
    /// enclosure leaves open.
    dependent: RefCell<Option<Vec<usize>>>,
}

impl Problem<'_> {
    fn entry(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }

    /// The minimum, from a working set that is that of the minimum or close to
    /// it. Evaluates to nothing where a few changes of the set do not suffice
    /// or the numbers exceed the limit of size.
    pub(crate) fn settle(&self, x: &[f64], mask: &[i8]) -> Option<Fit> {
        const CHANGES: usize = 40;
        let (mut x, mut mask) = (x.to_vec(), mask.to_vec());
        self.separate(&mut x, &mut mask);
        let mut seen = BTreeSet::new();
        for _ in 0..CHANGES {
            if !seen.insert(mask.clone()) {
                return None;
            }
            let changes = match self.certify(&x, &mask)? {
                Ok(fit) => return Some(fit),
                Err(changes) => changes,
            };
            if let Some(values) = changes.values {
                x = values;
            }
            for (j, side) in changes.sides {
                let old = std::mem::replace(&mut mask[j], side);
                if side != 0 {
                    x[j] = self.bound(j, side);
                    continue;
                }
                mask[j] = old;
                let free = self.free(&mask);
                let mut with = free.clone();
                with.push(j);
                mask[j] = 0;
                if with.len() <= self.m && !self.nearly_dependent(&with).is_empty() {
                    self.exchange(&mut x, &mut mask, &free, j, &[-f64::from(old)]);
                }
            }
        }
        None
    }

    /// The minimum, if the working set is that of the minimum.
    pub(crate) fn confirm(&self, x: &[f64], mask: &[i8]) -> Option<Fit> {
        self.certify(x, mask)?.ok()
    }

    fn bound(&self, j: usize, side: i8) -> f64 {
        if side < 0 {
            self.lb[j]
        } else {
            self.ub[j]
        }
    }

    fn free(&self, mask: &[i8]) -> Vec<usize> {
        (0..self.n)
            .filter(|&j| mask[j] == 0 && self.lb[j] != self.ub[j])
            .collect()
    }

    fn nearly_dependent(&self, columns: &[usize]) -> Vec<usize> {
        nearly_dependent_columns(|i, j| self.entry(i, j), self.m, columns)
    }

    /// Take one parameter to a bound for each free column that nearly depends on
    /// other free ones without doing so exactly. With all of them free, the
    /// solution mostly exceeds a bound, and its system takes long to solve.
    fn separate(&self, x: &mut [f64], mask: &mut [i8]) {
        let mut free = self.free(mask);
        if free.len() > self.m {
            return;
        }
        // The smallest contributions come last.
        let size = |j: usize| {
            let most = (0..self.m).fold(0.0, |max: f64, i| max.max(self.entry(i, j).abs()));
            x[j].abs() * most
        };
        let sizes: Vec<_> = (0..self.n).map(size).collect();
        free.sort_by(|&i, &j| sizes[j].total_cmp(&sizes[i]));
        let near = self.nearly_dependent(&free);
        if near.is_empty() {
            return;
        }
        let independent = independent(|i, j| self.entry(i, j), self.m, &free);
        for j in near.iter().copied().filter(|j| independent.contains(j)) {
            let others: Vec<_> = (free.iter().copied())
                .filter(|&k| mask[k] == 0 && k != j && !near.contains(&k))
                .collect();
            self.exchange(x, mask, &others, j, &[-1.0, 1.0]);
        }
    }

    /// Move the parameter `j` in one of the directions, with free parameters
    /// that keep the residual, until the first of them reaches a bound.
    fn exchange(
        &self,
        x: &mut [f64],
        mask: &mut [i8],
        free: &[usize],
        j: usize,
        directions: &[f64],
    ) {
        let part: Vec<_> = (0..self.m)
            .flat_map(|i| free.iter().map(move |&k| (i, k)))
            .map(|(i, k)| self.entry(i, k))
            .collect();
        let column: Vec<_> = (0..self.m).map(|i| self.entry(i, j)).collect();
        let Some(rates) = independent_solution(&part, &column, free.len()) else {
            return;
        };
        let mut rates: Vec<_> = free.iter().copied().zip(rates.iter().map(|r| -r)).collect();
        let most = rates.iter().fold(1.0, |max: f64, (_, r)| max.max(r.abs()));
        // Smaller rates are rounding errors.
        rates.retain(|(_, rate)| rate.abs() > 1e-9 * most);
        rates.push((j, 1.0));
        let mut first: Option<(f64, usize, i8, f64)> = None;
        for direction in directions {
            for &(k, rate) in &rates {
                let rate = rate * direction;
                let side = if rate < 0.0 { -1 } else { 1 };
                let length = f64_max((self.bound(k, side) - x[k]) / rate, 0.0);
                // A parameter does not return to the bound that it leaves.
                if length.is_finite() && first.is_none_or(|(least, ..)| length < least) {
                    first = Some((length, k, side, *direction));
                }
            }
        }
        if let Some((length, leaving, side, direction)) = first {
            for (k, rate) in rates {
                let value = x[k] + length * direction * rate;
                x[k] = f64_min(f64_max(value, self.lb[k]), self.ub[k]);
            }
            (x[leaving], mask[leaving]) = (self.bound(leaving, side), side);
        }
    }

    /// The minimizer over the parameters that the mask leaves free. If it
    /// exceeds bounds or bounds of the mask raise the cost, `Err` has the
    /// parameters and their better sides. The values of free parameters matter
    /// where their columns depend on others. Evaluates to nothing where the
    /// numbers exceed the limit of size.
    fn certify(&self, x: &[f64], mask: &[i8]) -> Option<Result<Fit, Changes>> {
        let free: Vec<_> = (0..self.n)
            .filter(|&j| mask[j] == 0 && self.lb[j] != self.ub[j])
            .collect();
        self.certify_with(x, mask, free.clone(), Vec::new())
            .or_else(|| {
                let basis = independent(|i, j| self.entry(i, j), self.m, &free);
                let held: Vec<_> = (free.iter().copied())
                    .filter(|j| basis.binary_search(j).is_err())
                    .collect();
                // The slope of a column that depends on the basis vanishes with
                // those of the basis.
                let rows: Vec<_> = (0..self.m).collect();
                let entry = |i: usize, j: usize| self.entry(i, j);
                if held.is_empty() || dependent(entry, &rows, &basis, &held).contains(&false) {
                    return None;
                }
                self.certify_with(x, mask, basis, held)
            })
    }

    fn certify_with(
        &self,
        x: &[f64],
        mask: &[i8],
        basis: Vec<usize>,
        held: Vec<usize>,
    ) -> Option<Result<Fit, Changes>> {
        let mut values: Vec<_> = (0..self.n)
            .map(|j| match mask[j] {
                _ if self.lb[j] == self.ub[j] => self.lb[j],
                0 => x[j],
                side if side < 0 => self.lb[j],
                _ => self.ub[j],
            })
            .collect();
        for &j in &basis {
            values[j] = 0.0;
        }
        // An exact zero has a positive sign.
        for x in &mut values {
            *x += 0.0;
        }
        let fixed: Vec<_> = (values.iter().copied().enumerate())
            .filter(|(_, x)| *x != 0.0)
            .collect();
        let data = Exact::residual(|i, j| self.entry(i, j), self.b, &fixed);
        let (rhs, exponent) = moments(|i, j| self.entry(i, j), self.m, &basis, &data);
        let units: Vec<_> = (basis.iter())
            .map(|&j| {
                let most = (0..self.m).fold(0.0, |max: f64, i| max.max(self.entry(i, j).abs()));
                -i64::from(libm::frexp(most).1)
            })
            .collect();
        let entry = |i: usize, k: usize| self.entry(i, basis[k]);
        let system = Gram::new(entry, self.m, &units, &rhs, exponent);
        let set = Set {
            problem: self,
            mask,
            basis: basis.clone(),
            held,
            values,
            data,
            dependent: RefCell::new(None),
        };
        decide(&system, |view| set.answer(view))
    }
}

impl Set<'_> {
    /// `Σ aᵢⱼ xⱼ - bᵢ`.
    fn residual(&self, view: &View, i: usize) -> Ball {
        // As many independent columns as rows fit the data exactly.
        if self.basis.len() == self.problem.m {
            return Ball::ZERO;
        }
        let terms = self.basis.iter().enumerate();
        let mut sum = view.form(terms.map(|(k, &j)| (k, self.problem.entry(i, j))), 0.0);
        let data = Ball {
            mid: self.data.get(i) * BigInt::from(view.den.clone()),
            rad: BigInt::ZERO,
            exponent: self.data.exponent,
        };
        sum.add(&data, -1, 0);
        sum
    }

    /// The order of the slope of the cost and zero.
    fn slope(&self, j: usize, residual: &[Ball], fun: &[f64]) -> Option<Ordering> {
        let (mut sum, mut size, mut column) = (0.0, 0.0, 0.0);
        for (i, r) in fun.iter().enumerate() {
            let a = self.problem.entry(i, j);
            sum += a * r;
            size += (a * r).abs();
            column += a.abs();
        }
        // Each rounded number and operation errs by half an ulp.
        let error = f64::EPSILON * (fun.len() + 4) as f64 * size
            + f64::MIN_POSITIVE * f64::EPSILON * (column + fun.len() as f64);
        if sum.abs() > 2.0 * error && size.is_finite() && column.is_finite() {
            return sum.partial_cmp(&0.0);
        }
        let mut sum = Ball::ZERO;
        for (i, r) in residual.iter().enumerate() {
            let (m, e) = decompose(self.problem.entry(i, j));
            sum.add(r, m, e);
        }
        sum.sign()
    }

    /// The side of the bound that a parameter equals, or in `Err` the side of a
    /// bound that it exceeds.
    fn side(&self, view: &View, k: usize, j: usize, x: f64) -> Option<Result<i8, i8>> {
        let (lb, ub) = (self.problem.lb[j], self.problem.ub[j]);
        // Rounding keeps the order.
        if x < lb || x > ub {
            return Some(Err(if x < lb { -1 } else { 1 }));
        }
        for (side, bound, outside) in [(-1, lb, Ordering::Less), (1, ub, Ordering::Greater)] {
            if x == bound && x.is_finite() {
                let order = view.form([(k, 1.0)].into_iter(), bound).sign()?;
                if order == Ordering::Equal {
                    return Some(Ok(side));
                } else if order == outside {
                    return Some(Err(side));
                }
            }
        }
        Some(Ok(0))
    }

    fn answer(&self, view: &View) -> Option<Result<Fit, Changes>> {
        let Problem { m, n, lb, ub, .. } = *self.problem;
        let mut x = self.values.clone();
        let mut mask: Vec<_> = (0..n)
            .map(|j| if lb[j] == ub[j] { -1 } else { self.mask[j] })
            .collect();
        let mut changes = Vec::new();
        for (k, &j) in self.basis.iter().enumerate() {
            x[j] = view.get(k).nearest(&view.den)?;
            match self.side(view, k, j, x[j])? {
                Ok(side) => mask[j] = side,
                Err(side) => changes.push((j, side)),
            }
        }
        if !changes.is_empty() {
            return Some(Err(Changes {
                sides: changes,
                values: None,
            }));
        }
        let residual: Vec<_> = (0..m).map(|i| self.residual(view, i)).collect();
        let fun: Vec<_> = (residual.iter())
            .map(|r| r.nearest(&view.den))
            .collect::<Option<_>>()?;
        let mut level = Vec::new();
        let mut slopes = Vec::new();
        for j in (0..n).filter(|&j| self.mask[j] != 0 && lb[j] != ub[j]) {
            slopes.push((j, self.slope(j, &residual, &fun)));
        }
        let open: Vec<_> = (slopes.iter())
            .filter(|(_, slope)| slope.is_none())
            .map(|(j, _)| *j)
            .collect();
        if !open.is_empty() {
            let mut known = self.dependent.borrow_mut();
            let dependent = known.get_or_insert_with(|| {
                let rows: Vec<_> = (0..m).collect();
                let entry = |i: usize, j: usize| self.problem.entry(i, j);
                let proven = dependent(entry, &rows, &self.basis, &open);
                (open.iter().zip(proven))
                    .filter(|(_, x)| *x)
                    .map(|(j, _)| *j)
                    .collect()
            });
            for (j, slope) in &mut slopes {
                if slope.is_none() && dependent.contains(j) {
                    *slope = Some(Ordering::Equal);
                }
            }
        }
        for (j, slope) in slopes {
            match (slope?, self.mask[j] < 0) {
                (Ordering::Equal, _) => level.push(j),
                (Ordering::Less, true) | (Ordering::Greater, false) => changes.push((j, 0)),
                _ => {}
            }
        }
        if !changes.is_empty() {
            return Some(Err(Changes {
                sides: changes,
                values: Some(x),
            }));
        }
        let entry = |i: usize, j: usize| self.problem.entry(i, j);
        let mut choice: Vec<_> = self.basis.iter().chain(&level).copied().collect();
        if !self.held.is_empty()
            || (!level.is_empty() && independent(entry, m, &choice).len() < choice.len())
        {
            // The slopes of these parameters vanish, so that each point with
            // the same residual within their bounds is a minimizer.
            choice.extend(&self.held);
            choice.sort_unstable();
            let mut origin = View {
                mid: Vec::with_capacity(choice.len()),
                rad: Vec::with_capacity(choice.len()),
                den: view.den.clone(),
                exponent: Vec::with_capacity(choice.len()),
            };
            for &j in &choice {
                let value = match self.basis.iter().position(|&k| k == j) {
                    Some(k) => view.get(k),
                    None => view.constant(self.values[j]),
                };
                origin.mid.push(value.mid);
                origin.rad.push(value.rad);
                origin.exponent.push(value.exponent);
            }
            let bounds = |bounds: &[f64]| choice.iter().map(|&j| bounds[j]).collect::<Vec<_>>();
            let (lower, upper) = (bounds(lb), bounds(ub));
            let entry = |i: usize, k: usize| entry(i, choice[k]);
            let least = least_norm(entry, m, &origin, &lower, &upper, |least| {
                (choice.iter().enumerate())
                    .map(|(k, &j)| {
                        let x = least.get(k).nearest(&least.den)?;
                        Some((x, self.side(least, k, j, x)?.ok()?))
                    })
                    .collect::<Option<Vec<_>>>()
            })?;
            for (&j, (value, side)) in choice.iter().zip(least) {
                (x[j], mask[j]) = (value, side);
            }
        }
        let mut square = Ball::ZERO;
        for r in &residual {
            square.add(&r.square(), 1, 0);
        }
        let den = &view.den * &view.den;
        let norm = square.round_root(&den)?;
        square.exponent -= 1;
        Some(Ok(Fit {
            x,
            fun,
            cost: square.nearest(&den)?,
            norm,
            mask,
        }))
    }
}
