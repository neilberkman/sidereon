//! The point of least Euclidean norm among those with the same image under a
//! matrix, within bounds. It is unique, and the solvers return it where their
//! own problem leaves a choice.

use std::cmp::Ordering;

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::ToPrimitive;

use crate::lifting::{complete, decide, decompose, independent, Ball, Exact, Gram, View, WORK};
use crate::portable::{f64_max, f64_min};

/// The number of parameters up to which steps in fractions are short enough.
const FEW: usize = 100;

struct Problem<'a, F> {
    /// The entries, and the rows that form a basis of all rows.
    a: F,
    basis: Vec<usize>,
    rows: usize,
    /// The image of this point is kept.
    origin: &'a View,
    lower: &'a [f64],
    upper: &'a [f64],
}

/// Minimize `Σ xⱼ²` with `M x = M x₀` and `lower <= x <= upper`, where `x₀`
/// satisfies the bounds, and evaluate the point. The evaluation
/// returns nothing where an enclosure is too wide.
pub(crate) fn least_norm<T>(
    a: impl Fn(usize, usize) -> f64,
    rows: usize,
    origin: &View,
    lower: &[f64],
    upper: &[f64],
    mut evaluate: impl FnMut(&View) -> Option<T>,
) -> Option<T> {
    let columns = lower.len();
    let all: Vec<_> = (0..rows).collect();
    let basis = independent(|j, i| a(i, j), columns, &all);
    if !complete(&a, rows, columns, basis.len()) {
        return None;
    }
    let problem = Problem {
        a,
        basis,
        rows,
        origin,
        lower,
        upper,
    };
    (problem.newton(vec![0; columns], 2, &mut evaluate))
        .or_else(|| problem.newton(problem.guess()?, 12, &mut evaluate))
        .or_else(|| problem.descend(false, &mut evaluate))
        .or_else(|| (columns <= FEW).then(|| problem.descend(true, &mut evaluate))?)
}

impl<F: Fn(usize, usize) -> f64> Problem<'_, F> {
    fn bound(&self, j: usize, side: i8) -> f64 {
        if side < 0 {
            self.lower[j]
        } else {
            self.upper[j]
        }
    }

    /// Decide a question about the point of least norm with the parameters of
    /// `sides` at their bounds, and about the point `Mᵀ y` whose projection onto
    /// the bounds it is at the solution.
    fn minimize<T>(
        &self,
        sides: &[i8],
        mut question: impl FnMut(&View, &View) -> Option<T>,
    ) -> Option<T> {
        let free: Vec<_> = (0..sides.len()).filter(|&j| sides[j] == 0).collect();
        let fixed: Vec<_> = (0..sides.len()).filter(|&j| sides[j] != 0).collect();
        let origin = self.origin;
        let image: Vec<Ball> = (self.basis.iter())
            .map(|&i| {
                let all = (0..sides.len()).map(|j| (j, (self.a)(i, j)));
                let mut image = origin.form(all, 0.0);
                for &j in &fixed {
                    let (m, e) = decompose(-self.bound(j, sides[j]));
                    image.add(&origin.constant((self.a)(i, j)), m, e);
                }
                image
            })
            .collect();
        let exponent = image.iter().map(|b| b.exponent).min().unwrap_or(0);
        let errors: Vec<_> = (image.iter())
            .map(|b| &b.rad << (b.exponent - exponent))
            .collect();
        let image: Vec<_> = (image.iter())
            .map(|b| &b.mid << (b.exponent - exponent))
            .collect();
        let units: Vec<_> = (self.basis.iter())
            .map(|&i| {
                let most = (free.iter()).fold(0.0, |max: f64, &j| max.max((self.a)(i, j).abs()));
                -i64::from(libm::frexp(most).1)
            })
            .collect();
        let entry = |j: usize, i: usize| (self.a)(self.basis[i], free[j]);
        let rhs = Exact::from_integers(&image, exponent);
        let system = Gram::new(entry, free.len(), &units, &rhs.limbs, exponent)
            .with_errors(&errors, exponent);
        decide(&system, |y| {
            let mut y = y.clone();
            y.den *= &origin.den;
            let mut target = View {
                mid: Vec::with_capacity(sides.len()),
                rad: Vec::with_capacity(sides.len()),
                den: y.den.clone(),
                exponent: Vec::with_capacity(sides.len()),
            };
            for j in 0..sides.len() {
                let terms = self.basis.iter().enumerate();
                let ball = y.form(terms.map(|(k, &i)| (k, (self.a)(i, j))), 0.0);
                target.mid.push(ball.mid);
                target.rad.push(ball.rad);
                target.exponent.push(ball.exponent);
            }
            let mut point = target.clone();
            for &j in &fixed {
                let ball = y.constant(self.bound(j, sides[j]));
                (point.mid[j], point.rad[j], point.exponent[j]) =
                    (ball.mid, ball.rad, ball.exponent);
            }
            question(&point, &target)
        })
    }

    /// The bounds that a point reaches or exceeds.
    fn sides(&self, target: &View) -> Option<Vec<i8>> {
        (0..self.lower.len())
            .map(|j| {
                let against = |bound: f64| target.form([(j, 1.0)].into_iter(), bound).sign();
                if self.lower[j].is_finite() && against(self.lower[j])? != Ordering::Greater {
                    return Some(-1);
                }
                let above = self.upper[j].is_finite() && against(self.upper[j])? != Ordering::Less;
                Some(i8::from(above))
            })
            .collect()
    }

    /// The evaluated point if `sides` are those of the solution, or the next
    /// sides.
    fn step<T>(
        &self,
        sides: &[i8],
        evaluate: &mut impl FnMut(&View) -> Option<T>,
    ) -> Option<Result<T, Vec<i8>>> {
        self.minimize(sides, |point, target| {
            let next = self.sides(target)?;
            for j in 0..sides.len() {
                if next[j] == sides[j] {
                    continue;
                }
                // A free parameter on its bound may count as either.
                let bound = self.bound(j, next[j]);
                if sides[j] != 0
                    || point.form([(j, 1.0)].into_iter(), bound).sign()? != Ordering::Equal
                {
                    let excess = |j: usize, side: i8| {
                        let ball = target.form([(j, 1.0)].into_iter(), self.bound(j, side));
                        ball.near(&target.den).abs()
                    };
                    return Some(Err(self.with_rank(next, excess)));
                }
            }
            evaluate(point).map(Ok)
        })
    }

    /// Newton's method for the dual problem, whose solution `y` gives the
    /// projection of `Mᵀ y` onto the bounds. It ends in a few steps or not at
    /// all, so that there are at most `steps`.
    fn newton<T>(
        &self,
        mut sides: Vec<i8>,
        steps: usize,
        evaluate: &mut impl FnMut(&View) -> Option<T>,
    ) -> Option<T> {
        for _ in 0..steps {
            match self.step(&sides, evaluate)? {
                Ok(result) => return Some(result),
                Err(next) => sides = next,
            }
        }
        None
    }

    /// The sides at the end of the same steps in `f64`, each shortened until the
    /// dual objective falls, so that they do not alternate between sets.
    fn guess(&self) -> Option<Vec<i8>> {
        const STEPS: usize = 100;
        let (m, n) = (self.basis.len(), self.lower.len());
        let mut a = Vec::with_capacity(m * n);
        for &i in &self.basis {
            let most = (0..n).fold(0.0, |max: f64, j| max.max((self.a)(i, j).abs()));
            a.extend((0..n).map(|j| (self.a)(i, j) / most));
        }
        let origin: Vec<_> = (0..n)
            .map(|j| self.origin.get(j).near(&self.origin.den))
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let image: Vec<_> = a.chunks_exact(n).map(|row| dot(row, &origin)).collect();
        // `Mᵀ y`, its projection onto the bounds, and the dual objective.
        let state = |y: &[f64]| {
            let mut z = vec![0.0; n];
            for (row, y) in a.chunks_exact(n).zip(y) {
                for (z, a) in z.iter_mut().zip(row) {
                    *z += a * y;
                }
            }
            let x: Vec<_> = (z.iter().enumerate())
                .map(|(j, z)| f64_min(f64_max(*z, self.lower[j]), self.upper[j]))
                .collect();
            let value = dot(&x, &z) - 0.5 * dot(&x, &x) - dot(y, &image);
            (z, x, value)
        };
        let mut y = vec![0.0; m];
        let (mut z, mut x, mut value) = state(&y);
        for _ in 0..STEPS {
            let gradient: Vec<_> = (a.chunks_exact(n).zip(&image))
                .map(|(row, b)| dot(row, &x) - b)
                .collect();
            let mut hessian = vec![0.0; m * m];
            for i in 0..m {
                let row: Vec<_> = (0..n)
                    .map(|j| if x[j] == z[j] { a[i * n + j] } else { 0.0 })
                    .collect();
                for k in 0..=i {
                    hessian[i * m + k] = dot(&row, &a[k * n..(k + 1) * n]);
                }
                // Free columns of a smaller rank leave directions open.
                hessian[i * m + i] += 1e-10 * n as f64;
            }
            let step = solve_definite(hessian, gradient.clone())?;
            let slope = dot(&step, &gradient);
            let mut length = 1.0;
            let next = loop {
                let next: Vec<_> = (y.iter().zip(&step)).map(|(y, s)| y - length * s).collect();
                let state = state(&next);
                if state.2 <= value - 1e-4 * length * slope {
                    break Some((next, state));
                }
                length *= 0.5;
                if length < 1e-9 {
                    break None;
                }
            };
            let Some((point, state)) = next else {
                break;
            };
            let same = (0..n).all(|j| (state.0[j] == state.1[j]) == (z[j] == x[j]));
            (y, (z, x, value)) = (point, state);
            if same && length == 1.0 {
                break;
            }
        }
        let sides: Vec<_> = (0..n)
            .map(|j| i8::from(z[j] >= self.upper[j]) - i8::from(z[j] <= self.lower[j]))
            .collect();
        let sides = self.with_rank(sides, |j, side| (z[j] - self.bound(j, side)).abs());
        Some(sides)
    }

    /// Free the parameters nearest to their bounds until the free columns have
    /// the rank of the matrix, without which `y` is not unique.
    fn with_rank(&self, mut sides: Vec<i8>, excess: impl Fn(usize, i8) -> f64) -> Vec<i8> {
        let mut order: Vec<_> = (sides.iter().enumerate())
            .map(|(j, &side)| {
                let excess = if side == 0 { -1.0 } else { excess(j, side) };
                (excess, j)
            })
            .collect();
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let order: Vec<_> = order.into_iter().map(|(_, j)| j).collect();
        for j in independent(&self.a, self.rows, &order) {
            sides[j] = 0;
        }
        sides
    }

    /// Active-set steps from the given point. The free columns always have the
    /// rank of the matrix, and the first index decides ties, so that no set
    /// returns. The steps with points in `f64` are short but can miss the set.
    fn descend<T>(&self, exact: bool, evaluate: &mut impl FnMut(&View) -> Option<T>) -> Option<T> {
        let columns = self.lower.len();
        let value = |view: &View, j: usize| {
            if exact {
                return Some(fraction(view, j));
            }
            BigRational::from_float(view.get(j).near(&view.den))
        };
        let mut x = (0..columns)
            .map(|j| value(self.origin, j))
            .collect::<Option<Vec<_>>>()?;
        let bound = |j: usize, side: i8| BigRational::from_float(self.bound(j, side));
        let mut sides: Vec<i8> = (0..columns)
            .map(|j| {
                if bound(j, -1).as_ref() == Some(&x[j]) {
                    -1
                } else {
                    i8::from(bound(j, 1).as_ref() == Some(&x[j]))
                }
            })
            .collect();
        // Parameters at bounds that complete the rank become free.
        let mut order: Vec<_> = (0..columns).filter(|&j| sides[j] == 0).collect();
        order.extend((0..columns).filter(|&j| sides[j] != 0));
        for j in independent(&self.a, self.rows, &order) {
            sides[j] = 0;
        }
        let most = if exact { 100 } else { 4 } * (columns + 1);
        // Each step takes a few products of the rows with each other.
        let work = 100.0 * (self.basis.len() * self.basis.len()) as f64 * columns as f64;
        for _ in 0..most.min((WORK / work) as usize) {
            let (next, wanted) = self.minimize(&sides, |point, target| {
                if exact && !point.is_exact() {
                    return None;
                }
                let next: Option<Vec<_>> = (0..columns).map(|j| value(point, j)).collect();
                let wanted = if exact {
                    self.sides(target)?
                } else {
                    let near = |j: usize| target.get(j).near(&target.den);
                    (0..columns)
                        .map(|j| {
                            i8::from(near(j) >= self.upper[j]) - i8::from(near(j) <= self.lower[j])
                        })
                        .collect()
                };
                Some((next, wanted))
            })?;
            let next: Vec<BigRational> = next?;
            let mut hit: Option<(BigRational, usize, i8)> = None;
            for j in (0..columns).filter(|&j| sides[j] == 0) {
                let step = &next[j] - &x[j];
                let side = match step.numer().sign() {
                    Sign::Minus => -1,
                    Sign::NoSign => continue,
                    Sign::Plus => 1,
                };
                let Some(bound) = bound(j, side) else {
                    continue;
                };
                let share = (bound - &x[j]) / step;
                if share < BigRational::from_integer(1.into())
                    && hit.as_ref().is_none_or(|(least, ..)| share < *least)
                {
                    hit = Some((share, j, side));
                }
            }
            if let Some((share, leaving, side)) = hit {
                for (x, next) in x.iter_mut().zip(next) {
                    let step = (next - &*x) * &share;
                    *x += step;
                    if !exact {
                        *x = BigRational::from_float(x.to_f64()?)?;
                    }
                }
                sides[leaving] = side;
                x[leaving] = bound(leaving, side)?;
                continue;
            }
            x = next;
            let release = (0..columns).find(|&j| {
                sides[j] != 0 && wanted[j] != sides[j] && self.lower[j] != self.upper[j]
            });
            match release {
                None => return self.step(&sides, evaluate)?.ok(),
                Some(j) => sides[j] = 0,
            }
        }
        None
    }
}

/// The solution of a positive definite system by Cholesky steps on the lower
/// triangle.
fn solve_definite(mut a: Vec<f64>, mut x: Vec<f64>) -> Option<Vec<f64>> {
    let n = x.len();
    for i in 0..n {
        let (above, row) = a.split_at_mut(i * n);
        for k in 0..i {
            let other = &above[k * n..=k * n + k];
            let sum = (0..k).fold(row[k], |sum, j| sum - row[j] * other[j]);
            row[k] = sum / other[k];
        }
        let square = (0..i).fold(row[i], |sum, j| sum - row[j] * row[j]);
        if square.is_nan() || square <= 0.0 {
            return None;
        }
        row[i] = square.sqrt();
        x[i] = (0..i).fold(x[i], |sum, j| sum - row[j] * x[j]) / row[i];
    }
    for i in (0..n).rev() {
        x[i] /= a[i * n + i];
        for j in 0..i {
            x[j] -= a[i * n + j] * x[i];
        }
    }
    x.iter().all(|x| x.is_finite()).then_some(x)
}

fn fraction(view: &View, j: usize) -> BigRational {
    let (mut num, mut den) = (view.mid[j].clone(), BigInt::from(view.den.clone()));
    if view.exponent[j] < 0 {
        den <<= -view.exponent[j];
    } else {
        num <<= view.exponent[j];
    }
    BigRational::new(num, den)
}
