//! Dense quadratic programs against exact first-order conditions.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use trust_region_least_squares::lsq_linear::{lsq_linear_bvls, BvlsOptions, LeastSquaresStart};
use trust_region_least_squares::nnls::nnls;
use trust_region_least_squares::qp::{
    solve_dense_qp, QpConstraint, QpError, QpOptions, QpResult, QpStatus,
};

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

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Uniform between -1 and 1.
    fn real(&mut self) -> f64 {
        2.0 * (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 1.0
    }
}

fn exact(value: f64) -> BigRational {
    BigRational::from_float(value).unwrap()
}

/// No neighbor of the number is nearer to the exact value, and none is as near
/// as an odd one.
fn assert_rounded(value: f64, expected: &BigRational, label: &str) {
    let distance = |x: f64| (exact(x) - expected).abs();
    for other in [value.next_up(), value.next_down()] {
        let (here, there) = (distance(value), distance(other));
        assert!(
            here < there || (here == there && value.to_bits() & 1 == 0),
            "{label}: {value:e}"
        );
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[derive(Clone)]
struct Problem {
    n: usize,
    h: Vec<f64>,
    c: Vec<f64>,
    e: Vec<f64>,
    e_rhs: Vec<f64>,
    g: Vec<f64>,
    g_rhs: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
}

impl Problem {
    /// A Hessian with eigenvalues from one down to `1 / condition`, and rows
    /// and bounds around a feasible point.
    fn random(random: &mut Random, n: usize, condition: f64) -> Self {
        let mut basis: Vec<Vec<f64>> = Vec::new();
        while basis.len() < n {
            let mut v: Vec<f64> = (0..n).map(|_| random.real()).collect();
            for _ in 0..2 {
                for u in &basis {
                    let product = dot(u, &v);
                    v.iter_mut().zip(u).for_each(|(v, u)| *v -= product * u);
                }
            }
            let size = dot(&v, &v).sqrt();
            if size > 1e-3 {
                basis.push(v.iter().map(|v| v / size).collect());
            }
        }
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut value = 0.0;
                for (k, v) in basis.iter().enumerate() {
                    let share = k as f64 / (n.max(2) - 1) as f64;
                    value += v[i] * v[j] * libm::pow(condition, -share);
                }
                (h[i * n + j], h[j * n + i]) = (value, value);
            }
        }
        let point: Vec<f64> = (0..n).map(|_| random.real()).collect();
        let c = (0..n).map(|_| 4.0 * random.real()).collect();
        let (mut e, mut e_rhs, mut g, mut g_rhs) = (vec![], vec![], vec![], vec![]);
        for _ in 0..random.below(n.div_ceil(2)) {
            let row: Vec<f64> = (0..n).map(|_| random.real()).collect();
            e_rhs.push(dot(&row, &point));
            e.extend(row);
        }
        for _ in 0..random.below(2 * n + 1) {
            let row: Vec<f64> = (0..n).map(|_| random.real()).collect();
            g_rhs.push(dot(&row, &point) - 0.2 * (1.0 + random.real()));
            g.extend(row);
        }
        let (mut lb, mut ub) = (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]);
        for i in 0..n {
            if random.below(3) > 0 {
                lb[i] = point[i] - 0.1 * (1.0 + random.real());
            }
            if random.below(3) > 0 {
                ub[i] = point[i] + 0.1 * (1.0 + random.real());
            }
        }
        Self {
            n,
            h,
            c,
            e,
            e_rhs,
            g,
            g_rhs,
            lb,
            ub,
        }
    }

    fn solve(&self) -> Result<QpResult, QpError> {
        solve_dense_qp(
            &self.h,
            &self.c,
            Some((&self.e, &self.e_rhs)),
            Some((&self.g, &self.g_rhs)),
            &self.lb,
            &self.ub,
            &QpOptions::default(),
        )
    }

    /// Each row as `a x >= b`, or as an equality.
    fn rows(&self) -> Vec<(QpConstraint, Vec<f64>, f64)> {
        let n = self.n;
        let mut rows = Vec::new();
        for (i, (a, &b)) in self.e.chunks_exact(n).zip(&self.e_rhs).enumerate() {
            rows.push((QpConstraint::Equality(i), a.to_vec(), b));
        }
        for (i, (a, &b)) in self.g.chunks_exact(n).zip(&self.g_rhs).enumerate() {
            rows.push((QpConstraint::Inequality(i), a.to_vec(), b));
        }
        for i in 0..n {
            let axis = |sign: f64| (0..n).map(|j| if i == j { sign } else { 0.0 }).collect();
            if self.lb[i] == self.ub[i] {
                rows.push((QpConstraint::FixedBound(i), axis(1.0), self.lb[i]));
                continue;
            }
            if self.lb[i].is_finite() {
                rows.push((QpConstraint::LowerBound(i), axis(1.0), self.lb[i]));
            }
            if self.ub[i].is_finite() {
                rows.push((QpConstraint::UpperBound(i), axis(-1.0), -self.ub[i]));
            }
        }
        rows
    }

    /// Every number is that of the exact minimizer over the active rows,
    /// rounded once, and that point is the minimizer.
    fn check(&self, fit: &QpResult, label: &str) {
        let n = self.n;
        let rows = self.rows();
        let active: Vec<_> = (rows.iter())
            .filter(|(kind, ..)| fit.active_set.contains(kind))
            .collect();
        assert_eq!(active.len(), fit.active_set.len(), "{label}");
        // Columns of the unknowns x and u, then the right-hand side.
        let size = n + active.len();
        let mut system = vec![vec![BigRational::zero(); size + 1]; size];
        for i in 0..n {
            for j in 0..n {
                system[i][j] = exact(self.h[i * n + j]);
            }
            system[i][size] = -exact(self.c[i]);
            for (k, (_, a, _)) in active.iter().enumerate() {
                system[i][n + k] = -exact(a[i]);
                system[n + k][i] = exact(a[i]);
            }
        }
        for (k, (_, _, b)) in active.iter().enumerate() {
            system[n + k][size] = exact(*b);
        }
        let mut unique = true;
        for col in 0..size {
            let Some(pivot) = (col..size).find(|&i| !system[i][col].is_zero()) else {
                // The row depends on earlier ones. Its multiplier stays zero.
                assert!(system[col][size].is_zero(), "{label}");
                system[col][col] = exact(1.0);
                unique = false;
                continue;
            };
            system.swap(col, pivot);
            let pivot = system[col].clone();
            for (i, row) in system.iter_mut().enumerate() {
                if i != col && !row[col].is_zero() {
                    let factor = &row[col] / &pivot[col];
                    for (value, p) in row[col..].iter_mut().zip(&pivot[col..]) {
                        *value -= &factor * p;
                    }
                }
            }
        }
        let solution: Vec<_> = (0..size)
            .map(|i| &system[i][size] / &system[i][i])
            .collect();
        let (x, dual) = solution.split_at(n);
        for (value, x) in fit.x.iter().zip(x) {
            assert_rounded(*value, x, label);
        }
        let mut objective = BigRational::zero();
        for i in 0..n {
            let slope: BigRational = (0..n).map(|j| exact(self.h[i * n + j]) * &x[j]).sum();
            objective += (slope * exact(0.5) + exact(self.c[i])) * &x[i];
        }
        assert_rounded(fit.objective, &objective, label);
        let multiplier = |kind: &QpConstraint| match *kind {
            QpConstraint::Equality(i) => (fit.equality_multipliers[i], true),
            QpConstraint::Inequality(i) => (fit.inequality_multipliers[i], false),
            QpConstraint::LowerBound(i) => (fit.lower_multipliers[i], false),
            QpConstraint::UpperBound(i) => (fit.upper_multipliers[i], false),
            QpConstraint::FixedBound(i) => {
                (fit.lower_multipliers[i] - fit.upper_multipliers[i], true)
            }
            _ => unreachable!(),
        };
        for (kind, a, b) in &rows {
            let product: BigRational = a.iter().zip(x).map(|(&a, x)| exact(a) * x).sum();
            let (value, equality) = multiplier(kind);
            if fit.active_set.contains(kind) {
                assert_eq!(product, exact(*b), "{label}: {kind:?}");
            } else {
                assert!(!equality && product > exact(*b), "{label}: {kind:?}");
                assert_eq!(value.to_bits(), 0.0_f64.to_bits(), "{label}: {kind:?}");
            }
            assert!(equality || value >= 0.0, "{label}: {kind:?}");
        }
        if unique {
            for ((kind, ..), dual) in active.iter().zip(dual) {
                assert_rounded(multiplier(kind).0, dual, label);
            }
        }
    }
}

#[test]
fn a_distant_unconstrained_minimizer_leaves_no_error() {
    let free = f64::INFINITY;
    let solve = |h: &[f64], c: &[f64], lb: &[f64], ub: &[f64]| {
        solve_dense_qp(h, c, None, None, lb, ub, &QpOptions::default()).unwrap()
    };
    let fit = solve(
        &[1e-12, 5e-7, 5e-7, 1.0],
        &[1.0, -1.0],
        &[0.0, -free],
        &[free; 2],
    );
    assert_eq!(fit.x, [0.0, 1.0]);
    // With both bounds active the objective is that of the corner.
    let lb = [-1.782_006_415_782_931_4e-40, -1.541_479_371_732_576_5e38];
    let c = [2.222_700_822_933_111_5e70, 7_623_897_607.046_216];
    let coupling = 2.226_878_177_044_536_6e-84;
    let fit = solve(
        &[
            2.359_868_476_822_98e-133,
            coupling,
            coupling,
            2.101_382_540_649_466e-35,
        ],
        &c,
        &lb,
        &[free; 2],
    );
    assert_eq!(fit.x, lb);
    assert_eq!(
        fit.active_set,
        [QpConstraint::LowerBound(0), QpConstraint::LowerBound(1)]
    );
    let half = exact(0.5) * exact(2.101_382_540_649_466e-35);
    let expected = (half * exact(lb[1]) + exact(c[1])) * exact(lb[1]) + exact(c[0]) * exact(lb[0]);
    assert_rounded(fit.objective, &expected, "corner");
}

#[test]
fn small_programs_return_the_exact_minimizer() {
    let mut random = Random(1);
    for case in 0..1200 {
        let n = 1 + random.below(5);
        let condition = [1e1, 1e4, 1e8, 1e13][case % 4];
        let mut problem = Problem::random(&mut random, n, condition);
        match case / 4 % 4 {
            0 => {}
            // A distant unconstrained minimizer.
            1 => problem.c.iter_mut().for_each(|c| *c *= 1e8),
            // Units that differ by powers of two and of ten.
            2 => {
                let units: Vec<f64> = (0..n)
                    .map(|_| libm::scalbn(1.0, (40.0 * random.real()) as i32))
                    .collect();
                for i in 0..n {
                    for j in 0..n {
                        problem.h[i * n + j] *= units[i] * units[j];
                    }
                    problem.c[i] *= units[i];
                    problem.lb[i] /= units[i];
                    problem.ub[i] /= units[i];
                }
                for row in (problem.g.chunks_exact_mut(n)).chain(problem.e.chunks_exact_mut(n)) {
                    row.iter_mut().zip(&units).for_each(|(a, unit)| *a *= unit);
                }
            }
            // Equal bounds and rows that are multiples of others.
            _ => {
                let i = random.below(n);
                let value = (problem.lb[i].max(-2.0) + problem.ub[i].min(2.0)) / 2.0;
                if problem.e.is_empty() {
                    (problem.lb[i], problem.ub[i]) = (value, value);
                }
                let row: Vec<f64> = problem.g.iter().take(n).map(|a| 2.0 * a).collect();
                if !row.is_empty() {
                    problem.g.extend(row);
                    problem.g_rhs.push(2.0 * problem.g_rhs[0]);
                }
            }
        }
        let label = format!("case {case}");
        match problem.solve() {
            Ok(fit) => {
                problem.check(&fit, &label);
            }
            // The fixed value can cut the feasible point off.
            Err(QpError::Infeasible) if case / 4 % 4 == 3 => {}
            Err(error) => panic!("{label}: {error}"),
        }
    }
}

#[test]
fn larger_programs_return_the_exact_minimizer() {
    let mut random = Random(2);
    for (case, n) in [8, 8, 11, 11, 40, 40].into_iter().enumerate() {
        let mut problem = Problem::random(&mut random, n, [1e2, 1e8][case % 2]);
        let label = format!("case {case}");
        let fit = problem.solve().unwrap_or_else(|e| panic!("{label}: {e}"));
        if n < 40 {
            problem.check(&fit, &label);
        }
        // Two rows that contradict each other by a small amount.
        let row: Vec<f64> = (0..n).map(|_| random.real()).collect();
        problem.g.extend(&row);
        problem.g.extend(row.iter().map(|a| -a));
        problem.g_rhs.extend([1.0 + 1e-9, -1.0]);
        assert_eq!(problem.solve(), Err(QpError::Infeasible), "{label}");
    }
}

#[test]
fn large_singular_programs_are_classified() {
    let mut random = Random(3);
    let n = 40;
    for case in 0..6 {
        let factor: Vec<f64> = (0..(n - 2) * n)
            .map(|_| random.below(7) as f64 - 3.0)
            .collect();
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = factor.chunks_exact(n).map(|row| row[i] * row[j]).sum();
            }
        }
        // Powers of two as units of the variables keep the matrix singular.
        let units: Vec<f64> = (0..n)
            .map(|_| libm::scalbn(1.0, random.below(201) as i32 - 100))
            .collect();
        for (k, h) in h.iter_mut().enumerate() {
            *h *= units[k / n] * units[k % n];
        }
        let c: Vec<f64> = units.iter().map(|unit| random.real() * unit).collect();
        let solve = |h: &[f64], bound: f64| {
            let ub: Vec<_> = units.iter().map(|unit| bound / unit).collect();
            let lb: Vec<_> = ub.iter().map(|x| -x).collect();
            solve_dense_qp(h, &c, None, None, &lb, &ub, &QpOptions::default())
        };
        assert_eq!(solve(&h, 1.0), Err(QpError::SemidefiniteHessian), "{case}");
        assert_eq!(solve(&h, f64::INFINITY), Err(QpError::Unbounded), "{case}");
        // The least step below a semidefinite matrix.
        h[0] = h[0].next_down();
        assert_eq!(solve(&h, 1.0), Err(QpError::NonConvex), "{case}");
    }
}

#[test]
fn rounded_redundant_equalities_are_relaxed_by_the_tolerance() {
    let (h, c) = ([2.0, 0.5, 0.5, 1.0], [-1.0, 3.0]);
    let rows = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let free = ([f64::NEG_INFINITY; 2], [f64::INFINITY; 2]);
    let solve = |rhs: [f64; 3], tolerance: f64| {
        let options = QpOptions::new(tolerance, 100);
        solve_dense_qp(
            &h,
            &c,
            Some((&rows, &rhs)),
            None,
            &free.0,
            &free.1,
            &options,
        )
    };
    let tolerance = QpOptions::default().tolerance;
    // 0.1 + 0.2 differs from 0.3.
    let rhs = [0.1, 0.2, 0.3];
    assert_eq!(solve(rhs, 0.0), Err(QpError::Infeasible));
    let fit = solve(rhs, tolerance).unwrap();
    assert_eq!(fit.status, QpStatus::Relaxed);
    // The relaxed problem, stated with inequalities.
    let mut g = Vec::new();
    let mut g_rhs = Vec::new();
    for (row, b) in rows.as_chunks::<2>().0.iter().zip(rhs) {
        let change = tolerance * (b + 1.0);
        g.extend(row);
        g_rhs.push(b - change);
        g.extend(row.iter().map(|a| -a));
        g_rhs.push(-(b + change));
    }
    let options = QpOptions::new(0.0, 100);
    let stated =
        solve_dense_qp(&h, &c, None, Some((&g, &g_rhs)), &free.0, &free.1, &options).unwrap();
    assert_eq!(stated.status, QpStatus::Optimal);
    assert_eq!((&fit.x, fit.objective), (&stated.x, stated.objective));
    for (value, sides) in
        (fit.equality_multipliers.iter()).zip(stated.inequality_multipliers.chunks(2))
    {
        assert_eq!(*value, sides[0] - sides[1]);
    }
    // Consistent equalities stay as they are, and larger errors are refused.
    assert_eq!(
        solve([0.25, 0.5, 0.75], tolerance).unwrap().status,
        QpStatus::Optimal
    );
    assert_eq!(
        solve([0.25, 0.5, 0.75 + 1e-9], tolerance),
        Err(QpError::Infeasible)
    );
}

#[test]
fn small_designs_with_a_prime_determinant_are_solved() {
    let a = [4294967296.0, 5.0, 5.0, 2147483648.0, 0.0, 0.0];
    let free = ([f64::NEG_INFINITY; 2], [f64::INFINITY; 2]);
    let fit = lsq_linear_bvls(
        &a,
        &[1.0, 0.0, 0.0],
        3,
        2,
        &free.0,
        &free.1,
        &BvlsOptions::default(),
    )
    .unwrap();
    assert_eq!(fit.x, [2.3283064365386963e-10, -5.421010862427522e-19]);
    assert!(nnls(&a, &[3.0, 1.0, 0.0], 3, 2, None).is_ok());
    let options = QpOptions::default();
    let solve = |h: &[f64], c: &[f64], g: (&[f64], &[f64])| {
        solve_dense_qp(h, c, None, Some(g), &free.0, &free.1, &options).unwrap()
    };
    solve(&a[..4], &[-1.0, 0.0], (&a[..2], &[1.0]));
    let fit = solve(
        &identity(2),
        &[4294967295.0, 4.0],
        (&a[..4], &[4294967301.0, 2147483653.0]),
    );
    assert_eq!(fit.x, [1.0, 1.0]);
    assert_eq!(fit.inequality_multipliers, [1.0, 0.0]);
}

#[test]
fn determinants_divisible_by_a_large_prime_are_no_zeros() {
    // The determinants are 2^63 - 25 and 2^62 - 57, both primes.
    let two = |e: i32| libm::scalbn(1.0, e);
    for rows in [[two(32), 25.0, 1.0, two(31)], [two(31), 57.0, 1.0, two(31)]] {
        // The rows meet in (1, 2), which is also a corner of the bounds.
        let rhs = [rows[0] + 2.0 * rows[1], rows[2] + 2.0 * rows[3]];
        let fit = solve_dense_qp(
            &[1.0, 0.0, 0.0, 1.0],
            &[0.0; 2],
            Some((&rows, &rhs)),
            None,
            &[1.0, 2.0],
            &[5.0; 2],
            &QpOptions::default(),
        )
        .unwrap();
        assert_eq!((fit.x, fit.status), (vec![1.0, 2.0], QpStatus::Optimal));
        assert_eq!(fit.active_set.len(), 4);
        let fit = lsq_linear_bvls(
            &rows,
            &rhs,
            2,
            2,
            &[1.0, 0.0],
            &[5.0; 2],
            &BvlsOptions::default(),
        )
        .unwrap();
        assert_eq!((fit.x, fit.cost), (vec![1.0, 2.0], 0.0));
        assert_eq!(fit.active_mask, [-1, 0]);
    }
}

fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| f64::from(u8::from(k % (n + 1) == 0)))
        .collect()
}

#[test]
fn rows_count_the_rounding_of_subnormal_components() {
    // The minimizer over the row is 2^-1077, which rounds to zero.
    let two = |e: i32| libm::scalbn(1.0, e);
    let free = ([f64::NEG_INFINITY; 1], [f64::INFINITY; 1]);
    let options = QpOptions::default();
    let fit = solve_dense_qp(
        &[two(240)],
        &[two(-836)],
        None,
        Some((&[two(130)], &[-two(-947)])),
        &free.0,
        &free.1,
        &options,
    )
    .unwrap();
    assert_eq!(fit.active_set, [QpConstraint::Inequality(0)]);
    assert_eq!(fit.inequality_multipliers, [8.016673440035891e-292]);
    // The bounds that the rows give for the variable exclude each other.
    let options = QpOptions::new(0.0, 100);
    let result = solve_dense_qp(
        &[8.0],
        &[-6.3e-322],
        None,
        Some((
            &[
                -1.631371603070543e278,
                5.109351192408883e294,
                -9.516908214257812e285,
            ],
            &[
                5.299469827377981e-169,
                -6.083493012144512e-210,
                8.691694759794e-311,
            ],
        )),
        &free.0,
        &free.1,
        &options,
    );
    assert_eq!(result, Err(QpError::Infeasible));
}

#[test]
fn numbers_divisible_by_a_large_prime_are_no_zeros() {
    let two = |e: i32| libm::scalbn(1.0, e);
    let options = QpOptions::new(0.0, 1000);
    // The second row minus -2^-100 times the first is -(2^63 - 25) 2^-163.
    for e in [100, 137, 200] {
        let (x, y) = (two(-e), 25.0 * two(-e - 63));
        let rows = [1.0, 1.0, 0.0, -x, -y, 0.0, 1.0, 1.0, 0.0, -2.0, -2.0, 1.0];
        let (lb, ub) = free(3);
        let fit = solve_dense_qp(
            &identity(3),
            &[-x, -y, 1.0],
            None,
            Some((&rows, &[0.0; 4])),
            &lb,
            &ub,
            &options,
        )
        .unwrap();
        assert_eq!(fit.inequality_multipliers, [1.0; 4]);
    }
    let (x, y) = (two(-100), 25.0 * two(-163));
    let start = LeastSquaresStart::ActiveMask(vec![0, 1, 0, -1]);
    for start in [None, Some(start)] {
        let mut options = BvlsOptions::default();
        options.start = start;
        let fit = lsq_linear_bvls(
            &[1.0, x, 1.0, -2.0, 1.0, y, 1.0, -2.0],
            &[x, y],
            2,
            4,
            &[f64::NEG_INFINITY, 0.5, f64::NEG_INFINITY, 1.0],
            &[f64::INFINITY, 1.0, f64::INFINITY, 1.0],
            &options,
        )
        .unwrap();
        assert_eq!((fit.x, fit.active_mask), (vec![1.0; 4], vec![0, 1, 0, -1]));
    }

    // The squares of `d` add up to twice the prime 2^63 - 25.
    let d = [124_729_223.0, 4_254_342_654.0, 575_982_011.0].map(|d| d * two(-200));
    let rows = [1.0, 0.0, 0.0, 0.0, 1.0, d[0], d[1], d[2]];
    let (lb, ub) = free(4);
    let fit = solve_dense_qp(
        &identity(4),
        &[0.0; 4],
        Some((&rows, &[1.0, 2.0])),
        None,
        &lb,
        &ub,
        &options,
    )
    .unwrap();
    assert_eq!(fit.x[0], 1.0);
    assert!((fit.x[1] / 1.0865e49 - 1.0).abs() < 1e-4);
    let mut h = identity(5);
    for (i, value) in [1.0, d[0], d[1], d[2], 1.0].into_iter().enumerate() {
        (h[i * 5 + 4], h[20 + i]) = (value, value);
    }
    let (lb, ub) = free(5);
    assert_eq!(
        solve_dense_qp(&h, &[0.0; 5], None, None, &lb, &ub, &options),
        Err(QpError::NonConvex)
    );
}

#[test]
fn interpolated_steps_stay_within_the_bounds() {
    let a = [
        1.0, -2.0, 3.0, -3.0, -3.0, 2.0, 1.0, -3.0, -2.0, 2.0, 1.0, 1.0, 0.0, -1.0, 3.0, 3.0, -2.0,
        -1.0, -1.0, -3.0, -3.0, 2.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0, -3.0, -2.0, 2.0, 3.0, -2.0,
        -3.0, 3.0, 2.0, 2.0, -3.0, -3.0, 0.0, 1.0, 2.0, -2.0, 0.0, -1.0, 2.0, 3.0, 2.0, -2.0, -1.0,
        -3.0, 2.0, 2.0, 0.0, 2.0, -3.0,
    ];
    let b = [5.0, -4.0, -2.0, 3.0, 7.0, -2.0, -5.0, 1.0];
    let lb = [
        1.0,
        -1.0,
        1.0,
        -3.0,
        -2.0,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    let ub = [2.0, 1.0, f64::INFINITY, 2.0, 3.0, 1.0, 1.0];
    let solve = |start| {
        let mut options = BvlsOptions::default();
        options.start = start;
        lsq_linear_bvls(&a, &b, 8, 7, &lb, &ub, &options).unwrap()
    };
    let warm = solve(Some(LeastSquaresStart::ActiveMask(vec![
        -1, 1, 0, -1, 1, 0, 1,
    ])));
    let cold = solve(None);
    assert_eq!((warm.x, warm.active_mask), (cold.x, cold.active_mask));
}

#[test]
fn exact_steps_go_on_where_rounding_uses_up_the_steps() {
    // A nearly singular matrix, for which the steps in f64 do not end.
    let n = 60;
    let mut h: Vec<f64> = (0..n * n)
        .map(|k| 1.0 / (1 + k / n + k % n) as f64)
        .collect();
    for i in 0..n {
        h[i * n + i] += 1e-13;
    }
    let mut random = Random(9);
    let c: Vec<f64> = (0..n).map(|_| random.real()).collect();
    let g: Vec<f64> = (0..2 * n * n).map(|_| random.real()).collect();
    let fit = solve_dense_qp(
        &h,
        &c,
        None,
        Some((&g, &vec![-1.0; 2 * n])),
        &vec![0.0; n],
        &vec![f64::INFINITY; n],
        &QpOptions::default(),
    );
    assert!(fit.is_ok(), "{fit:?}");
}

#[test]
fn relaxed_equalities_with_a_zero_multiplier_have_a_positive_one() {
    let rows = [3.0, -2.0, 2.0, 2.0, 5.0, 0.0, 4.0, 4.0];
    let g = [
        -1.0, -3.0, 2.0, 1.0, -2.0, -1.0, 0.0, -2.0, 6.0, 3.0, -1.0, -0.5, -0.5, -0.25,
    ];
    let fit = solve_dense_qp(
        &[14.0, 10.0, 10.0, 9.0],
        &[-5.0, -6.5],
        Some((&rows, &[5.0, 0.0, 5.000000000000001, 0.0])),
        Some((&g, &[2.0, 1.0, -1.0, 2.0, 3.0, -0.5, -0.25])),
        &[f64::NEG_INFINITY, -2.0],
        &[f64::INFINITY, 2.0],
        &QpOptions::default(),
    )
    .unwrap();
    assert_eq!(fit.status, QpStatus::Relaxed);
    let negative = |x: &f64| *x == 0.0 && x.is_sign_negative();
    assert!(!fit.equality_multipliers.iter().any(negative), "{fit:?}");
}

/// Unbounded variables.
fn free(n: usize) -> (Vec<f64>, Vec<f64>) {
    (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
}

#[test]
fn indefinite_matrices_of_any_range_are_nonconvex() {
    let options = QpOptions::default();
    for (beside, corner) in [(1e-300, 1e300), (f64::from_bits(1), 1.0), (1e-155, 1e155)] {
        for n in [2, 5, 9, 14] {
            for swap in [false, true] {
                // A definite part, and a zero on the diagonal beside `corner`.
                let mut h = identity(n);
                if n > 3 {
                    (h[1], h[n]) = (0.5, 0.5);
                }
                let (i, j) = if swap { (n - 1, n - 2) } else { (n - 2, n - 1) };
                (h[i * n + i], h[j * n + j]) = (0.0, corner);
                (h[i * n + j], h[j * n + i]) = (beside, beside);
                let (lb, ub) = free(n);
                assert_eq!(
                    solve_dense_qp(&h, &vec![0.0; n], None, None, &lb, &ub, &options),
                    Err(QpError::NonConvex),
                    "{beside:e} {n} {swap}"
                );
            }
        }
    }
}

#[test]
fn determinants_divisible_by_two_large_primes_are_no_zeros() {
    // The blocks have the determinants 2^63 - 25 and 2^62 - 57.
    let two = |e: i32| libm::scalbn(1.0, e);
    let a = [
        two(32),
        5.0,
        0.0,
        0.0,
        5.0,
        two(31),
        0.0,
        0.0,
        0.0,
        0.0,
        two(31),
        3.0,
        0.0,
        0.0,
        19.0,
        two(31),
    ];
    let (lb, ub) = free(4);
    let options = BvlsOptions::default();
    let tall = [&a[..], &[0.0; 4]].concat();
    let rhs = [1.0, 1.0, 1.0, 1.0, 0.0];
    let fit = lsq_linear_bvls(&tall, &rhs, 5, 4, &lb, &ub, &options).unwrap();
    let positive = nnls(&tall, &rhs, 5, 4, None).unwrap();
    assert_eq!((&fit.x, fit.cost), (&positive.x, 0.0));
    let solution = |a: f64, b: f64, c: f64, d: f64| {
        let det = exact(a) * exact(d) - exact(b) * exact(c);
        [(exact(d) - exact(b)) / &det, (exact(a) - exact(c)) / &det]
    };
    let expected = [
        solution(two(32), 5.0, 5.0, two(31)),
        solution(two(31), 3.0, 19.0, two(31)),
    ];
    for (x, expected) in fit.x.iter().zip(expected.as_flattened()) {
        assert_rounded(*x, expected, "two blocks");
    }

    let sums: Vec<f64> = a.chunks(4).map(|row| row.iter().sum()).collect();
    let fit = lsq_linear_bvls(&a, &sums, 4, 4, &[0.0; 4], &[1.0; 4], &options).unwrap();
    assert_eq!((fit.x, fit.active_mask), (vec![1.0; 4], vec![1; 4]));

    let options = QpOptions::default();
    let c = [-1.0, 0.0, 0.0, 0.0];
    let rows = Some((&a[..], &[0.0; 4][..]));
    let fit = solve_dense_qp(&identity(4), &c, rows, None, &lb, &ub, &options).unwrap();
    assert_eq!(fit.x, [0.0; 4]);
    assert!(fit.equality_multipliers[0] < 0.0 && fit.equality_multipliers[1] > 0.0);

    // The sum of the rows with another right-hand side.
    let sum: Vec<f64> = (0..4).map(|j| (0..4).map(|i| a[i * 4 + j]).sum()).collect();
    let rows = [&a[..], &sum].concat();
    let rows = Some((&rows[..], &[1.0, 1.0, 1.0, 1.0, 5.0][..]));
    let strict = QpOptions::new(0.0, 100);
    assert_eq!(
        solve_dense_qp(&identity(4), &[0.0; 4], rows, None, &lb, &ub, &strict),
        Err(QpError::Infeasible)
    );

    // A semidefinite matrix whose last row is the sum of the first two.
    let m = [
        [two(32), 5.0, 0.0, 0.0],
        [5.0, two(31), 0.0, 0.0],
        [0.0, 0.0, 4969489243995032.0, 43.0],
        [0.0, 0.0, 43.0, 928.0],
    ];
    let entry = |i: usize, j: usize| match (i, j) {
        (4, 4) => m[0][0] + 2.0 * m[0][1] + m[1][1],
        (4, j) | (j, 4) => m[0][j] + m[1][j],
        (i, j) => m[i][j],
    };
    let h: Vec<f64> = (0..25).map(|k| entry(k / 5, k % 5)).collect();
    let (lb, ub) = free(5);
    assert_eq!(
        solve_dense_qp(&h, &[1.0; 5], None, None, &lb, &ub, &options),
        Err(QpError::Unbounded)
    );
}

#[test]
fn rows_equal_but_for_a_multiple_of_a_large_prime_are_solved() {
    // The first coefficients differ by (2^63 - 25) 2^(-e - 63).
    let mut random = Random(3);
    for case in 0..80 {
        let n = [7, 8, 10, 13, 20][case % 5];
        let e = 60 + random.below(80) as i32;
        let small = |random: &mut Random, m: usize| random.below(2 * m + 1) as f64 - m as f64;
        let x: Vec<f64> = (0..n).map(|_| small(&mut random, 2)).collect();
        let mut g: Vec<f64> = (0..n * n).map(|_| small(&mut random, 3)).collect();
        let mut first: Vec<f64> = (0..n).map(|_| small(&mut random, 3)).collect();
        for value in [libm::scalbn(1.0, -e), libm::scalbn(25.0, -e - 63)] {
            first[0] = value;
            g.extend(&first);
        }
        let g_rhs: Vec<f64> = g.chunks(n).map(|row| dot(row, &x)).collect();
        let c: Vec<f64> = (0..n).map(|_| small(&mut random, 5)).collect();
        let (lb, ub) = free(n);
        let options = QpOptions::new(0.0, 10_000);
        let fit = solve_dense_qp(
            &identity(n),
            &c,
            None,
            Some((&g, &g_rhs)),
            &lb,
            &ub,
            &options,
        );
        assert!(
            matches!(fit, Ok(_) | Err(QpError::Infeasible)),
            "{case}: {fit:?}"
        );
    }
}

#[test]
fn a_design_of_extreme_range_is_solved() {
    let a = [
        -5e-324,
        -1.831551157781245e275,
        1.8504420710054275e157,
        0.0,
        0.0,
        0.0,
        3.3810849992682576e271,
        3.717542271194458e283,
        0.0,
    ];
    let b = [
        5.43166555960409e-309,
        3.008751615474093,
        -1.2897815701554327e266,
    ];
    let lb = [-3.89812560456e289, 0.0, 0.0];
    let ub = [-1.736907926572407e-309, 2e-323, f64::INFINITY];
    let fit = lsq_linear_bvls(&a, &b, 3, 3, &lb, &ub, &BvlsOptions::default()).unwrap();
    assert_eq!(fit.active_mask, [0, -1, 0]);
    // The third row gives the first parameter.
    assert_rounded(fit.x[0], &(exact(b[2]) / exact(a[6])), "first");
}

#[test]
fn the_tolerance_covers_rounded_bounds() {
    let options = QpOptions::default();
    let row = [1.0, 1.0, -1.0];
    let solve = |lb: &[f64], ub: &[f64], tolerance: f64| {
        let options = QpOptions::new(tolerance, 100);
        let rows = Some((&row[..], &[0.0][..]));
        solve_dense_qp(&identity(3), &[0.0; 3], rows, None, lb, ub, &options)
    };
    let values = [1000.1, 2000.2, 3000.3];
    let fit = solve(&values, &values, options.tolerance).unwrap();
    assert_eq!((fit.x, fit.status), (values.to_vec(), QpStatus::Relaxed));
    assert_eq!(solve(&values, &values, 0.0), Err(QpError::Infeasible));
    let far = [1000.1, 2000.2, 3000.3 + 1e-9];
    assert_eq!(
        solve(&far, &far, options.tolerance),
        Err(QpError::Infeasible)
    );
    // One side of each bound is enough.
    let (low, high) = (f64::NEG_INFINITY, f64::INFINITY);
    let lb = [low, low, 3000.3];
    let ub = [1000.1, 2000.2, high];
    let fit = solve(&lb, &ub, options.tolerance).unwrap();
    assert_eq!((fit.x[0], fit.x[2]), (values[0], values[2]));
    assert_eq!(fit.status, QpStatus::Relaxed);
    // Wide bounds around zero do not widen the tolerance.
    let g = [1.0, 0.0, -1.0, 0.0];
    let result = solve_dense_qp(
        &identity(2),
        &[0.0; 2],
        None,
        Some((&g, &[1.0, -1.0 + 1e-9])),
        &[-1e20; 2],
        &[1e20; 2],
        &options,
    );
    assert_eq!(result, Err(QpError::Infeasible));
    // The size of the row overflows, and its relaxation does not.
    let result = solve_dense_qp(
        &[1.0],
        &[0.0],
        Some((&[1e308, 1.0], &[1.7e308, 2.0])),
        None,
        &[low],
        &[high],
        &options,
    );
    assert_eq!(result, Err(QpError::Infeasible));
}

#[test]
fn programs_of_extreme_range_return_the_exact_minimizer() {
    let mut random = Random(5);
    let mut solved = 0;
    for case in 0..8 {
        let n = 7 + random.below(3);
        let two = |random: &mut Random, low: i32, high: i32| {
            let size = libm::scalbn(1.0, low + random.below((high - low) as usize) as i32);
            size * (0.75 + 0.25 * random.real())
        };
        // Diagonal entries of any size with smaller numbers beside them.
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            h[i * n + i] = two(&mut random, -1000, 1000);
            for j in 0..i {
                if random.below(2) == 0 {
                    let size: f64 = h[i * n + i].sqrt() * h[j * n + j].sqrt();
                    let value = 0.1 * random.real() * size;
                    (h[i * n + j], h[j * n + i]) = (value, value);
                }
            }
        }
        let rows = n + random.below(n);
        let g = (0..rows * n)
            .map(|_| match random.below(3) {
                0 => 0.0,
                1 => 4.0 * random.real(),
                _ => two(&mut random, -900, 900) * random.real().signum(),
            })
            .collect();
        let (lb, ub) = free(n);
        let problem = Problem {
            n,
            c: (0..n)
                .map(|i| 1e-290 * random.real() * h[i * n + i].min(1.0))
                .collect(),
            h,
            e: Vec::new(),
            e_rhs: Vec::new(),
            g,
            g_rhs: (0..rows).map(|_| -two(&mut random, -1000, -300)).collect(),
            lb,
            ub,
        };
        let fit = problem.solve().unwrap_or_else(|e| panic!("{case}: {e}"));
        problem.check(&fit, &format!("case {case}"));
        solved += usize::from(!fit.active_set.is_empty());
    }
    assert!(solved > 4, "{solved}");
}

#[test]
fn large_singular_and_dependent_programs_are_solved() {
    let mut random = Random(9);
    let infinite = f64::INFINITY;
    let options = QpOptions::default();
    // A singular Hessian with nothing to stop the first variable.
    let n = 500;
    let mut h = vec![0.0; n * n];
    (1..n).for_each(|i| h[i * n + i] = 1.0);
    let mut c = vec![0.0; n];
    c[0] = -1.0;
    let (lb, ub) = (vec![0.0; n], vec![infinite; n]);
    let error = solve_dense_qp(&h, &c, None, None, &lb, &ub, &options).unwrap_err();
    assert_eq!(error, QpError::Unbounded);

    // Equalities, and their sum with a right-hand side that is right up to
    // rounding.
    let n = 280;
    let mut h: Vec<_> = (0..n * n).map(|_| 0.0).collect();
    for i in 0..n {
        for j in 0..=i {
            let value = 0.1 * random.real() / n as f64 + f64::from(i == j);
            (h[i * n + j], h[j * n + i]) = (value, value);
        }
    }
    let c: Vec<_> = (0..n).map(|_| random.real()).collect();
    let count = n / 4;
    let mut e: Vec<_> = (0..count * n)
        .map(|_| libm::round(1024.0 * random.real()) / 1024.0)
        .collect();
    let mut e_rhs: Vec<_> = (0..count).map(|_| random.real()).collect();
    let sum: Vec<f64> = (0..n).map(|j| e.iter().skip(j).step_by(n).sum()).collect();
    e.extend(sum);
    let total: f64 = e_rhs.iter().sum();
    e_rhs.push(total.next_up().next_up());
    let rows = Some((&e[..], &e_rhs[..]));
    let (lb, ub) = (vec![-9.0; n], vec![9.0; n]);
    let fit = solve_dense_qp(&h, &c, rows, None, &lb, &ub, &options).unwrap();
    assert_eq!(fit.status, QpStatus::Relaxed);
}

#[test]
fn a_large_nearly_singular_program_is_solved() {
    let mut random = Random(9);
    // The steps in f64 are thousands, for which exact ones would take minutes.
    // The factorization in f64 fails for the smaller share of the identity.
    for (n, share) in [(140, 1e-13), (100, 1e-15)] {
        let mut h: Vec<_> = (0..n * n)
            .map(|k| 1.0 / (1 + k / n + k % n) as f64)
            .collect();
        (0..n).for_each(|i| h[i * n + i] += share);
        let g: Vec<_> = (0..2 * n * n).map(|_| random.real()).collect();
        let g_rhs: Vec<_> = (0..2 * n).map(|_| -random.real().abs()).collect();
        let rows = Some((&g[..], &g_rhs[..]));
        let (lb, ub) = (vec![0.0; n], vec![f64::INFINITY; n]);
        let fit = solve_dense_qp(
            &h,
            &vec![-1.0; n],
            None,
            rows,
            &lb,
            &ub,
            &QpOptions::default(),
        )
        .unwrap();
        assert_eq!(fit.status, QpStatus::Optimal);
    }
}
