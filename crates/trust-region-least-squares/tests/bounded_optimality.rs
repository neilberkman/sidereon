//! Bounded solutions compared with the exact minimum over all active sets.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use trust_region_least_squares::lsq_linear::{
    lsq_linear_bvls, BvlsOptions, BvlsResult, LeastSquaresStart,
};
use trust_region_least_squares::nnls::{nnls_with_options, NnlsOptions};
use trust_region_least_squares::qp::{solve_dense_qp, QpConstraint, QpOptions};

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> usize {
        (self.next() % n) as usize
    }

    /// Uniform between `-size` and `size`.
    fn real(&mut self, size: f64) -> f64 {
        size * (2.0 * (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 1.0)
    }
}

struct Minimum {
    square: BigRational,
    points: Vec<Vec<BigRational>>,
}

/// No neighbor of the number is nearer to the exact value, and none is as near
/// as an odd one.
fn assert_rounded(value: f64, distance: impl Fn(f64) -> BigRational, label: &str) {
    for other in [value.next_up(), value.next_down()] {
        let (here, there) = (distance(value), distance(other));
        assert!(
            here < there || (here == there && value.to_bits() & 1 == 0),
            "{label}: {value:e}"
        );
    }
}

struct Problem {
    a: Vec<f64>,
    b: Vec<f64>,
    m: usize,
    n: usize,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

impl Problem {
    /// A design with small integers or reals. Some have repeated, opposite or
    /// zero columns, or fewer rows than columns.
    fn random(random: &mut Random, nonnegative: bool) -> Self {
        let (m, n) = (1 + random.below(4), 1 + random.below(3));
        let integers = random.below(2) == 0;
        let mut a: Vec<f64> = (0..m * n)
            .map(|_| {
                if integers {
                    random.below(5) as f64 - 2.0
                } else {
                    random.real(1.0)
                }
            })
            .collect();
        if n > 1 && random.below(3) == 0 {
            let factor = [-1.0, 0.0, 1.0, 2.0][random.below(4)];
            for row in a.chunks_exact_mut(n) {
                row[n - 1] = factor * row[0];
            }
        }
        let b = (0..m).map(|_| random.real(3.0)).collect();
        let (mut lb, mut ub) = (vec![0.0; n], vec![f64::INFINITY; n]);
        if !nonnegative {
            for (lb, ub) in lb.iter_mut().zip(&mut ub) {
                let (u, v) = (random.real(1.0), random.real(1.0));
                (*lb, *ub) = match random.below(6) {
                    0 => (f64::NEG_INFINITY, u),
                    1 => (0.0, u.abs()),
                    2 => (f64::NEG_INFINITY, f64::INFINITY),
                    3 => (u, u),
                    _ => (u.min(v), u.max(v)),
                };
            }
        }
        Self { a, b, m, n, lb, ub }
    }

    fn cost(&self, x: &[BigRational]) -> BigRational {
        (0..self.m)
            .map(|i| {
                let r = self.a[i * self.n..(i + 1) * self.n]
                    .iter()
                    .zip(x)
                    .map(|(&a, x)| exact(a) * x)
                    .sum::<BigRational>()
                    - exact(self.b[i]);
                &r * &r
            })
            .sum()
    }

    /// The least sum of squares and the minimizers with linearly independent
    /// free columns and every other parameter at a bound or at zero. One of
    /// these always exists, and a single one has the least norm.
    fn minimum(&self) -> Minimum {
        let n = self.n;
        let mut best: Option<Minimum> = None;
        'sets: for code in 0..4usize.pow(n as u32) {
            let mut x = vec![BigRational::zero(); n];
            let mut free = Vec::new();
            for (i, x) in x.iter_mut().enumerate() {
                let value = match code / 4usize.pow(i as u32) % 4 {
                    0 => {
                        free.push(i);
                        continue;
                    }
                    1 => self.lb[i],
                    2 => self.ub[i],
                    _ => 0.0,
                };
                if !value.is_finite() || value < self.lb[i] || value > self.ub[i] {
                    continue 'sets;
                }
                *x = exact(value);
            }
            let column = |j: usize| (0..self.m).map(move |i| exact(self.a[i * n + j]));
            let residual: Vec<_> = (0..self.m)
                .map(|i| {
                    exact(self.b[i])
                        - (0..n)
                            .map(|j| exact(self.a[i * n + j]) * &x[j])
                            .sum::<BigRational>()
                })
                .collect();
            let mut rows: Vec<Vec<BigRational>> = free
                .iter()
                .map(|&i| {
                    free.iter()
                        .map(|&j| column(i).zip(column(j)).map(|(u, v)| u * v).sum())
                        .chain([column(i).zip(&residual).map(|(u, v)| u * v).sum()])
                        .collect()
                })
                .collect();
            let k = free.len();
            for col in 0..k {
                let Some(pivot) = (col..k).find(|&i| !rows[i][col].is_zero()) else {
                    continue 'sets;
                };
                rows.swap(col, pivot);
                let pivot = rows[col].clone();
                for (i, row) in rows.iter_mut().enumerate() {
                    if i != col {
                        let factor = &row[col] / &pivot[col];
                        for (value, p) in row.iter_mut().zip(&pivot) {
                            *value -= &factor * p;
                        }
                    }
                }
            }
            for (i, &j) in free.iter().enumerate() {
                x[j] = &rows[i][k] / &rows[i][i];
                if (self.lb[j].is_finite() && x[j] < exact(self.lb[j]))
                    || (self.ub[j].is_finite() && x[j] > exact(self.ub[j]))
                {
                    continue 'sets;
                }
            }
            let cost = self.cost(&x);
            match &mut best {
                Some(best) if cost > best.square => {}
                Some(best) if cost == best.square => {
                    if !best.points.contains(&x) {
                        best.points.push(x);
                    }
                }
                _ => {
                    best = Some(Minimum {
                        square: cost,
                        points: vec![x],
                    });
                }
            }
        }
        best.expect("the bounds admit a minimizer")
    }

    /// Parameters, the mask and the cost or norm are those of the exact
    /// minimum, rounded once.
    fn check(&self, x: &[f64], mask: &[i8], minimum: &Minimum, label: &str) {
        for (i, (&x, &side)) in x.iter().zip(mask).enumerate() {
            let (lb, ub) = (self.lb[i], self.ub[i]);
            assert!(
                lb <= x && x <= ub,
                "{label}: {x:e} outside [{lb:e}, {ub:e}]"
            );
            match side {
                -1 => assert_eq!(x, lb, "{label}, parameter {i}"),
                1 => assert_eq!(x, ub, "{label}, parameter {i}"),
                _ => {}
            }
        }
        if let [point] = &minimum.points[..] {
            for (i, (&value, x)) in x.iter().zip(point).enumerate() {
                assert_rounded(value, |v| (exact(v) - x).abs(), label);
                let at = |bound: f64| bound.is_finite() && *x == exact(bound);
                let side = if at(self.lb[i]) {
                    -1
                } else {
                    i8::from(at(self.ub[i]))
                };
                assert_eq!(mask[i], side, "{label}, parameter {i}");
            }
        } else {
            // Rounding of a point with the least cost.
            let x: Vec<_> = x.iter().copied().map(exact).collect();
            let excess = self.cost(&x) - &minimum.square;
            let size = self.b.iter().map(|b| b * b).sum::<f64>();
            assert!(!excess.is_negative() && excess.to_f64().unwrap() <= 1e-28 * size);
            let square = |x: &[BigRational]| x.iter().map(|x| x * x).sum::<BigRational>();
            let limit = square(&x) * exact(1.0 - 1e-15);
            for point in &minimum.points {
                assert!(square(point) >= limit, "{label}: norm");
            }
        }
    }

    fn bvls(&self, options: &BvlsOptions) -> BvlsResult {
        lsq_linear_bvls(
            &self.a, &self.b, self.m, self.n, &self.lb, &self.ub, options,
        )
        .unwrap()
    }
}

fn exact(value: f64) -> BigRational {
    BigRational::from_float(value).unwrap()
}

#[test]
fn bvls_active_parameters_equal_their_bounds() {
    let options = BvlsOptions::default();
    let fit = lsq_linear_bvls(
        &[-0.0, 1.0, 1.0, -1.0, 1.0, -1.0],
        &[2.4299367832665997, -1.8037264664722163, -1.3683275802943062],
        3,
        2,
        &[0.0, f64::NEG_INFINITY],
        &[0.11755394333226488, 0.2971715875335741],
        &options,
    )
    .unwrap();
    assert_eq!((fit.active_mask[0], fit.x[0]), (-1, 0.0));
    let lb = [0.0, -0.7263486657325002];
    let fit = lsq_linear_bvls(
        &[
            -0.5562261540786475,
            -0.7747134509921509,
            0.5791805590281283,
            0.28346903850529226,
        ],
        &[1e-20, -2.363280186963496],
        2,
        2,
        &lb,
        &[0.688075213296918, 0.8573894761421026],
        &options,
    )
    .unwrap();
    assert!(fit.x[1] >= lb[1], "{:e}", fit.x[1]);
}

#[test]
fn bvls_reaches_the_minimum_with_equal_columns() {
    // The rank test keeps a singular value of the unconstrained solve that is
    // only rounding error. That solve gives parameters near 2.5e15 and a cost
    // of 12.125.
    let a = [-2.0, -2.0, 2.0, 2.0, 1.0, 1.0, 3.0, 3.0];
    let b = [2.0, 1.0, 2.0, 1.0];
    let (lb, ub) = ([-0.0, f64::NEG_INFINITY], [f64::INFINITY; 2]);
    let fit = lsq_linear_bvls(&a, &b, 4, 2, &lb, &ub, &BvlsOptions::default()).unwrap();
    // Both columns are (-2, 2, 1, 3) with the square 18 and the product 3 with
    // the data, whose square is 10.
    // Equal parameters have the least norm.
    assert_eq!(fit.x, [1.0 / 12.0; 2]);
    assert_eq!(fit.cost.to_bits(), 4.75_f64.to_bits());
}

#[test]
fn units_of_columns_and_data_do_not_move_the_minimum() {
    let mut random = Random(4);
    for case in 0..1500 {
        let nonnegative = case % 2 == 0;
        let mut problem = Problem::random(&mut random, nonnegative);
        // Powers of two keep dependent columns dependent.
        let data = libm::scalbn(1.0, random.below(61) as i32 - 30);
        for j in 0..problem.n {
            let unit = libm::scalbn(1.0, random.below(41) as i32 - 20);
            for row in problem.a.chunks_exact_mut(problem.n) {
                row[j] *= unit;
            }
            problem.lb[j] *= data / unit;
            problem.ub[j] *= data / unit;
        }
        problem.b.iter_mut().for_each(|b| *b *= data);
        let minimum = problem.minimum();
        let mut mask = None;
        for start in ["cold", "warm"] {
            let label = format!("{start} {case}");
            let start = mask.take().map(LeastSquaresStart::ActiveMask);
            let (x, active) = if nonnegative {
                let options = NnlsOptions::new(Some(50), start);
                let fit = nnls_with_options(&problem.a, &problem.b, problem.m, problem.n, &options)
                    .unwrap_or_else(|e| panic!("{label}: {e}"));
                (fit.x, fit.active_mask)
            } else {
                let mut options = BvlsOptions::new(1e-10, Some(50));
                options.start = start;
                let fit = problem.bvls(&options);
                assert!(fit.success(), "{label}");
                (fit.x, fit.active_mask)
            };
            problem.check(&x, &active, &minimum, &label);
            mask = Some(active);
        }
    }
}

#[test]
fn bvls_reaches_the_exact_minimum_within_the_bounds() {
    let mut random = Random(1);
    let mut previous: Option<Vec<i8>> = None;
    for case in 0..1500 {
        let problem = Problem::random(&mut random, false);
        let minimum = problem.minimum();
        let mut options = BvlsOptions::new(1e-10, Some(50));
        let cold = problem.bvls(&options);
        assert!(cold.success());
        let half = &minimum.square / exact(2.0);
        assert_rounded(cold.cost, |v| (exact(v) - &half).abs(), "cost");
        problem.check(
            &cold.x,
            &cold.active_mask,
            &minimum,
            &format!("cold {case}"),
        );
        let parameters = (0..problem.n).map(|_| random.real(2.0)).collect();
        let mut starts = vec![
            LeastSquaresStart::ActiveMask(cold.active_mask.clone()),
            LeastSquaresStart::Parameters(cold.x.clone()),
            LeastSquaresStart::Parameters(parameters),
        ];
        // The working set of the problem before, where its bounds exist.
        if let Some(mask) = previous.filter(|mask| mask.len() == problem.n) {
            let mask = mask
                .iter()
                .enumerate()
                .map(|(i, &side)| match side {
                    -1 if problem.lb[i].is_finite() => -1,
                    1 if problem.ub[i].is_finite() => 1,
                    _ => 0,
                })
                .collect();
            starts.push(LeastSquaresStart::ActiveMask(mask));
        }
        for (i, start) in starts.into_iter().enumerate() {
            options.start = Some(start);
            let warm = problem.bvls(&options);
            assert_eq!(
                (
                    &warm.x,
                    &warm.fun,
                    warm.cost,
                    &warm.active_mask,
                    warm.status
                ),
                (
                    &cold.x,
                    &cold.fun,
                    cold.cost,
                    &cold.active_mask,
                    cold.status
                ),
                "warm {case}, start {i}"
            );
        }
        previous = Some(cold.active_mask);
    }
}

#[test]
fn nnls_reaches_the_exact_minimum_without_negative_parameters() {
    let mut random = Random(2);
    for case in 0..1500 {
        let problem = Problem::random(&mut random, true);
        let minimum = problem.minimum();
        let mut start = None;
        for label in ["cold", "warm mask", "warm parameters"] {
            let options = NnlsOptions::new(Some(50), start);
            let fit = nnls_with_options(&problem.a, &problem.b, problem.m, problem.n, &options)
                .unwrap_or_else(|e| panic!("{label} {case}: {e}"));
            let label = format!("{label} {case}");
            problem.check(&fit.x, &fit.active_mask, &minimum, &label);
            // The square root is monotonic, so squares can be compared.
            let norm = fit.residual_norm;
            for (other, side) in [(norm.next_up(), 1.0), (norm.next_down(), -1.0)] {
                let tie = (exact(norm) + exact(other)) / exact(2.0);
                let above = (&tie * &tie - &minimum.square) * exact(side);
                assert!(!above.is_negative() || other < 0.0, "{label}: norm");
            }
            start = Some(if label.starts_with("cold") {
                LeastSquaresStart::ActiveMask(fit.active_mask)
            } else {
                LeastSquaresStart::Parameters(fit.x)
            });
        }
    }
}

#[test]
fn qp_reaches_the_exact_minimum_within_the_bounds() {
    let mut random = Random(3);
    for case in 0..1500 {
        let mut problem = Problem::random(&mut random, false);
        // Quarters keep the normal equations exact. A row per parameter makes
        // the Hessian definite.
        let n = problem.n;
        for value in problem.a.iter_mut().chain(&mut problem.b) {
            *value = libm::round(4.0 * *value) / 4.0;
        }
        for i in 0..n {
            problem
                .a
                .extend((0..n).map(|j| if i == j { 0.25 } else { 0.0 }));
            problem.b.push(random.below(9) as f64 - 4.0);
        }
        problem.m += n;
        let entry = |i: usize, j: usize| problem.a[i * n + j];
        let h: Vec<f64> = (0..n * n)
            .map(|k| {
                (0..problem.m)
                    .map(|i| entry(i, k / n) * entry(i, k % n))
                    .sum()
            })
            .collect();
        let c: Vec<f64> = (0..n)
            .map(|j| {
                -(0..problem.m)
                    .map(|i| entry(i, j) * problem.b[i])
                    .sum::<f64>()
            })
            .collect();
        let fit = solve_dense_qp(
            &h,
            &c,
            None,
            None,
            &problem.lb,
            &problem.ub,
            &QpOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{case}: {e}"));
        let mut mask = vec![0; n];
        for row in &fit.active_set {
            match *row {
                QpConstraint::LowerBound(i) | QpConstraint::FixedBound(i) => mask[i] = -1,
                QpConstraint::UpperBound(i) => mask[i] = 1,
                _ => {}
            }
        }
        for (i, (&x, side)) in fit.x.iter().zip(mask).enumerate() {
            let (lb, ub) = (problem.lb[i], problem.ub[i]);
            assert!(lb <= x && x <= ub, "{case}, parameter {i}");
            assert!((side != -1 || x == lb) && (side != 1 || x == ub), "{case}");
        }
        let x: Vec<_> = fit.x.iter().copied().map(exact).collect();
        let excess = problem.cost(&x) - problem.minimum().square;
        let size = problem.b.iter().map(|b| b * b).sum::<f64>() + 1.0;
        assert!(
            !excess.is_negative() && excess.to_f64().unwrap() <= 1e-9 * size,
            "{case}"
        );
    }
}
