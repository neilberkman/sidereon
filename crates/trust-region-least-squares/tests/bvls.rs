use serde_json::Value;
use trust_region_least_squares::lsq_linear::{
    lsq_linear_bvls, BvlsOptions, BvlsStatus, LinearLeastSquaresError,
};

fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f64::from_bits(u64::from_str_radix(x.as_str().unwrap(), 16).unwrap()))
        .collect()
}

/// SciPy's results have rounding errors, and its interpolated steps can end one
/// error away from a bound.
#[test]
fn bvls_agrees_with_scipy_within_its_errors() {
    let fixtures: Value = serde_json::from_str(include_str!("fixtures/bvls.json")).unwrap();
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let n = case["n"].as_u64().unwrap() as usize;
        let opts = BvlsOptions::new(1e-10, case["max_iter"].as_u64().map(|x| x as usize));
        let fit = lsq_linear_bvls(
            &values(&case["a"]),
            &values(&case["b"]),
            m,
            n,
            &values(&case["lb"]),
            &values(&case["ub"]),
            &opts,
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        // The rank test drops the second column, which is 110 orders of
        // magnitude smaller than the first. SciPy leaves its parameter at zero
        // with 38 times the least cost.
        if name == "scaled" {
            assert_eq!(fit.x, [4.5 / 7e110, 1.0]);
            assert_eq!(fit.cost.to_bits(), f64::to_bits(3.0 / 28.0));
            assert_eq!(fit.active_mask, [0, 1]);
            continue;
        }
        for (key, actual) in [("x", &fit.x), ("fun", &fit.fun), ("cost", &vec![fit.cost])] {
            for (i, (actual, expected)) in actual.iter().zip(values(&case[key])).enumerate() {
                assert!(
                    (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "{name}.{key}[{i}]: {actual:e} {expected:e}"
                );
            }
        }
        assert_eq!(fit.nit as u64, case["nit"].as_u64().unwrap(), "{name}");
        assert_eq!(fit.success(), case["status"] != 0, "{name}");
        let mask: Vec<_> = case["active_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i8)
            .collect();
        // SciPy marks no parameter of an unconstrained solution, even one that
        // equals its bound.
        for (i, (&side, expected)) in fit.active_mask.iter().zip(mask).enumerate() {
            let bound = values(&case[if side < 0 { "lb" } else { "ub" }])[i];
            assert!(
                side == expected || (expected == 0 && fit.x[i] == bound),
                "{name}: {i}"
            );
        }
    }
}

#[test]
fn bvls_fixed_bounds_and_empty_parameters() {
    let options = BvlsOptions::default();
    let fixed = lsq_linear_bvls(
        &[1., 0., 0., 1.],
        &[2., 4.],
        2,
        2,
        &[1., 0.],
        &[1., 6.],
        &options,
    )
    .unwrap();
    assert_eq!(fixed.x, [1., 4.]);
    assert_eq!(fixed.active_mask, [-1, 0]);
    assert_eq!(fixed.status, BvlsStatus::Optimality);
    let empty = lsq_linear_bvls(&[], &[2.], 1, 0, &[], &[], &options).unwrap();
    assert_eq!(empty.fun, [-2.]);
    assert_eq!(empty.optimality.to_bits(), 0.0_f64.to_bits());
    let err = lsq_linear_bvls(&[1.], &[2.], 1, 1, &[f64::NAN], &[1.], &options);
    assert!(matches!(
        err,
        Err(LinearLeastSquaresError::InvalidArgument { argument: "lb", .. })
    ));
}

#[test]
fn bvls_preserves_finite_cost_when_sum_of_squares_overflows() {
    let residual = libm::scalbn(1.0, 512);
    let fit = lsq_linear_bvls(
        &[0.0],
        &[residual],
        1,
        1,
        &[0.0],
        &[1.0],
        &BvlsOptions::default(),
    )
    .unwrap();
    assert_eq!(fit.cost.to_bits(), libm::scalbn(1.0, 1023).to_bits());
    assert_eq!(fit.fun[0].to_bits(), (-residual).to_bits());
}

#[test]
fn bvls_recovers_after_unconstrained_overflow() {
    let b = 1e108_f64;
    let fit = lsq_linear_bvls(
        &[1e-200, 1e-200, 2e-200, 1e-200],
        &[-b, b],
        2,
        2,
        &[0.0, f64::NEG_INFINITY],
        &[1.0, f64::INFINITY],
        &BvlsOptions::default(),
    )
    .unwrap();
    // The two residuals sum to zero when x₂ = -3x₁/2. Along this
    // line the cost decreases throughout 0 <= x₁ <= 1.
    assert!(fit.success());
    assert_eq!(fit.x, [1.0, -1.5]);
    assert_eq!(fit.active_mask, [1, 0]);
    assert_eq!(fit.fun, [b, -b]);
    assert_eq!(fit.cost.to_bits(), (b * b).to_bits());
}
