use trust_region_least_squares::lsq_linear::{
    lsq_linear_bvls, BvlsOptions, LeastSquaresStart, LinearLeastSquaresError,
};
use trust_region_least_squares::nnls::{nnls, nnls_with_options, NnlsOptions};

#[test]
fn sliding_window_reuses_active_bounds() {
    let mut bvls_previous = None;
    let mut nnls_previous = None;
    let (mut bvls_cold_count, mut bvls_warm_count) = (0, 0);
    for first in 0..16 {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for row in first..first + 12 {
            let mut coefficients = [0.0; 3];
            let column = row % 3;
            coefficients[column] = 1.0 + row as f64 / 32.0;
            a.extend(coefficients);
            b.push(coefficients[column] * [-2.0, 1.0, 2.0][column] + (row % 4) as f64 / 128.0);
        }
        let lb = [0.0; 3];
        let ub = [f64::INFINITY; 3];
        let cold = lsq_linear_bvls(&a, &b, 12, 3, &lb, &ub, &BvlsOptions::default()).unwrap();
        let mut options = BvlsOptions::default();
        options.start = bvls_previous.map(LeastSquaresStart::ActiveMask);
        let warm = lsq_linear_bvls(&a, &b, 12, 3, &lb, &ub, &options).unwrap();
        assert!(warm.success() && warm.optimality <= 1e-10);
        assert_eq!((&warm.x, &warm.fun), (&cold.x, &cold.fun));
        bvls_previous = Some(warm.active_mask);
        bvls_cold_count += cold.factorizations;
        bvls_warm_count += warm.factorizations;

        let cold = nnls(&a, &b, 12, 3, None).unwrap();
        let options = NnlsOptions::new(None, nnls_previous.map(LeastSquaresStart::ActiveMask));
        let warm = nnls_with_options(&a, &b, 12, 3, &options).unwrap();
        assert_eq!(warm.x, cold.x);
        assert_eq!(warm.residual_norm.to_bits(), cold.residual_norm.to_bits());
        assert!(warm.factorizations <= cold.factorizations);
        nnls_previous = Some(warm.active_mask);
    }
    assert_eq!((bvls_cold_count, bvls_warm_count), (32, 17));
}

#[test]
fn parameter_start_is_projected_and_absent_active_bounds_are_rejected() {
    let mut options = BvlsOptions::default();
    options.start = Some(LeastSquaresStart::Parameters(vec![-100.]));
    let projected =
        lsq_linear_bvls(&[1.], &[-1.], 1, 1, &[0.], &[f64::INFINITY], &options).unwrap();
    assert_eq!(projected.x, [0.]);
    assert_eq!(projected.factorizations, 0);
    let options = NnlsOptions::new(None, Some(LeastSquaresStart::ActiveMask(vec![1])));
    assert!(matches!(
        nnls_with_options(&[1.], &[2.], 1, 1, &options),
        Err(LinearLeastSquaresError::InvalidArgument {
            argument: "start",
            ..
        })
    ));
}

#[test]
fn warm_start_checks_optimality_on_small_data() {
    let coefficient = libm::scalbn(1.0, -540);
    let options = NnlsOptions::new(None, Some(LeastSquaresStart::Parameters(vec![0.0])));
    let result = nnls_with_options(&[coefficient], &[coefficient], 1, 1, &options).unwrap();
    assert_eq!(result.x[0].to_bits(), 1.0_f64.to_bits());
    let mut options = BvlsOptions::default();
    options.start = Some(LeastSquaresStart::Parameters(vec![0.0]));
    let result = lsq_linear_bvls(
        &[coefficient],
        &[coefficient],
        1,
        1,
        &[0.0],
        &[f64::INFINITY],
        &options,
    )
    .unwrap();
    assert!(result.success());
    assert_eq!(result.x[0].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn warm_start_reoptimizes_free_parameters() {
    let options = NnlsOptions::new(
        None,
        Some(LeastSquaresStart::Parameters(vec![
            1.0 - 5e-11,
            1.0 + 5e-11,
        ])),
    );
    let fit = nnls_with_options(&[1.0, 0.0, 0.0, 1.0], &[1.0, 1.0], 2, 2, &options).unwrap();
    assert_eq!(fit.x, [1.0, 1.0]);
    assert_eq!(fit.residual_norm.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn warm_start_finishes_after_balancing_the_free_set() {
    let (lb, ub) = ([0.0; 2], [f64::INFINITY; 2]);
    for (scale, tol) in [(1e5, 1e-10), (1.0, 1e-16)] {
        let a = [1.0, 0.3, 0.7, 1.1, 0.2, -0.5].map(|v| v * scale);
        let b = [1.0, 2.0, -1.0].map(|v| v * scale);
        let mut options = BvlsOptions::new(tol, None);
        let cold = lsq_linear_bvls(&a, &b, 3, 2, &lb, &ub, &options).unwrap();
        for start in [
            LeastSquaresStart::Parameters(cold.x.clone()),
            LeastSquaresStart::ActiveMask(cold.active_mask.clone()),
        ] {
            options.start = Some(start.clone());
            let warm = lsq_linear_bvls(&a, &b, 3, 2, &lb, &ub, &options).unwrap();
            assert!(warm.success());
            assert_eq!(warm.x, cold.x);
            assert_eq!(warm.factorizations, 1);
            let warm =
                nnls_with_options(&a, &b, 3, 2, &NnlsOptions::new(None, Some(start))).unwrap();
            let nnls_cold = nnls(&a, &b, 3, 2, None).unwrap();
            assert_eq!(warm.x, nnls_cold.x);
        }
    }
}

#[test]
fn interior_warm_start_uses_the_unconstrained_rank_cutoff() {
    let weak = f64::EPSILON;
    let a = [1.0, 0.0, 0.0, weak];
    let b = [1.0, weak];
    let (lb, ub) = ([-1.0; 2], [2.0; 2]);
    let mut options = BvlsOptions::default();
    let cold = lsq_linear_bvls(&a, &b, 2, 2, &lb, &ub, &options).unwrap();
    assert_eq!(cold.x, [1.0, 1.0]);
    options.start = Some(LeastSquaresStart::Parameters(vec![0.0; 2]));
    let warm = lsq_linear_bvls(&a, &b, 2, 2, &lb, &ub, &options).unwrap();
    assert!(warm.success());
    assert_eq!(warm.x, cold.x);
    assert_eq!(warm.factorizations, 1);
}

/// Fit cold and from each start, and require the same bits.
fn equal_fits(
    (a, b, m, n): (&[f64], &[f64], usize, usize),
    (lb, ub): (&[f64], &[f64]),
    starts: &[LeastSquaresStart],
) -> Vec<f64> {
    let mut options = BvlsOptions::default();
    let cold = lsq_linear_bvls(a, b, m, n, lb, ub, &options).unwrap();
    let nonnegative = lb.iter().all(|&l| l == 0.0) && ub.iter().all(|&u| u == f64::INFINITY);
    for start in starts {
        options.start = Some(start.clone());
        let warm = lsq_linear_bvls(a, b, m, n, lb, ub, &options).unwrap();
        assert!(cold.success() && warm.success());
        assert_eq!((&warm.x, &warm.fun), (&cold.x, &cold.fun));
        assert_eq!(warm.active_mask, cold.active_mask);
        if nonnegative {
            let cold = nnls(a, b, m, n, None).unwrap();
            let options = NnlsOptions::new(None, Some(start.clone()));
            let warm = nnls_with_options(a, b, m, n, &options).unwrap();
            assert_eq!(warm.x, cold.x);
            assert_eq!(warm.residual_norm.to_bits(), cold.residual_norm.to_bits());
        }
    }
    cold.x
}

#[test]
fn warm_starts_release_small_components_of_large_fits() {
    let a = [1.0, 1.0, 1.0, -1.0];
    for (scale, delta) in [(1e7, 1e-7), (1e15, 10.0)] {
        let b = [scale + delta, scale - delta];
        let start = LeastSquaresStart::ActiveMask(vec![0, -1]);
        let x = equal_fits((&a, &b, 2, 2), (&[0.0; 2], &[f64::INFINITY; 2]), &[start]);
        // The orthogonal columns give the mean and half-difference exactly.
        assert_eq!(x, [b[1] + (b[0] - b[1]) * 0.5, (b[0] - b[1]) * 0.5]);
    }
}

#[test]
fn warm_starts_release_weak_orthogonal_columns() {
    let (m, n) = (200, 10);
    let mut a = Vec::with_capacity(m * n);
    let mut b = Vec::with_capacity(m);
    for i in 0..m {
        let mut target = 0.0;
        for j in 0..n - 1 {
            let coefficient = if (i / 2 + j) % 3 == 0 { 2.0 } else { 1.0 };
            a.push(coefficient);
            target += 10.0 * coefficient;
        }
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        a.push(sign);
        b.push(target + sign * 5e-12);
    }
    let mut mask = vec![0; n];
    mask[n - 1] = -1;
    let start = LeastSquaresStart::ActiveMask(mask);
    let x = equal_fits((&a, &b, m, n), (&[0.0; 10], &[f64::INFINITY; 10]), &[start]);
    // Each pair has the same first nine coefficients, so the half-difference
    // gives the uniquely determined last parameter even with dependent
    // columns.
    let expected = (b[0] - b[1]) * 0.5;
    assert_eq!(x[n - 1].to_bits(), expected.to_bits(), "{x:?}");
}

#[test]
fn warm_starts_agree_on_nearly_dependent_columns() {
    let a = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0 - 1e-7, 0.0, 1e-7];
    let s = 1e10 + 0.37;
    let b = [s, -s, 1.0, -1e-4];
    let x = equal_fits(
        (&a, &b, 4, 2),
        (&[0.0; 2], &[f64::INFINITY; 2]),
        &[
            LeastSquaresStart::ActiveMask(vec![-1, 0]),
            LeastSquaresStart::Parameters(vec![0.0, 1.0 / 3.0]),
        ],
    );
    // The first two observations cancel, and the others fix x[0] + x[1].
    assert!((x[0] + x[1] - 1.0 / 3.0).abs() <= 1e-5, "{x:?}");
}

#[test]
fn warm_start_resolves_small_slopes_with_a_large_fixed_bound() {
    let (fixed, weight) = (1e8, 1.0 + 2e-7);
    let a = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 + 1e-7, weight];
    let s = fixed + 0.13;
    let b = [s, s, s + 1e-3];
    let (lb, ub) = ([fixed, 0.0, 0.0], [fixed, f64::INFINITY, f64::INFINITY]);
    let mut options = BvlsOptions::default();
    let cold = lsq_linear_bvls(&a, &b, 3, 3, &lb, &ub, &options).unwrap();
    assert_eq!(cold.active_mask, [-1, -1, 0]);
    options.start = Some(LeastSquaresStart::ActiveMask(cold.active_mask));
    let fit = lsq_linear_bvls(&a, &b, 3, 3, &lb, &ub, &options).unwrap();
    // Subtracting the fixed contribution is exact. The one-column fit
    // gives a negative last residual, so the smaller weight has positive
    // slope at its lower bound. Four operations give an error below 4 ulps.
    let expected = (2.0 * (b[0] - fixed) + weight * (b[2] - fixed)) / (2.0 + weight * weight);
    assert!(fit.success(), "{fit:?}");
    assert_eq!(fit.active_mask, [-1, -1, 0]);
    assert_eq!(fit.x[..2], [fixed, 0.0]);
    assert!((fit.x[2] - expected).abs() <= 4.0 * f64::EPSILON * expected);
}

#[test]
fn warm_starts_agree_where_columns_differ_by_a_multiple_of_a_large_prime() {
    let a = [
        1.0,
        -2.0,
        1.0295115178936058e-84,
        1.0,
        -2.0,
        1.0,
        -2.0,
        2.7904965607477417e-102,
        1.0,
        -2.0,
        2.0,
        3.0,
        -2.0,
        3.0,
        -3.0,
    ];
    let (low, high) = (f64::NEG_INFINITY, f64::INFINITY);
    let x = equal_fits(
        (&a, &[-1.0, -3.0, -2.0], 3, 5),
        (&[-3.0, -1.0, low, -1.0, low], &[3.0, -1.0, high, 1.0, 1.0]),
        &[
            LeastSquaresStart::ActiveMask(vec![-1, -1, 0, 1, 1]),
            LeastSquaresStart::Parameters(vec![-3.0, -1.0, -3.5, 1.0, 1.0]),
        ],
    );
    assert_eq!(x, [-3.0, -1.0, -3.5, 1.0, 1.0]);
}
