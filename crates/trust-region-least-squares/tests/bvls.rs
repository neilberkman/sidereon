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

#[test]
fn bvls_scipy_bits() {
    let fixtures: Value = serde_json::from_str(include_str!("fixtures/bvls.json")).unwrap();
    let mut mismatches = Vec::new();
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
        // SciPy's interpolated steps end one rounding error inside or outside
        // the bound in these cases. Here an active parameter equals its bound,
        // and the values computed from it move with it.
        if ["bounded_5_5", "mixed_3"].contains(&name) {
            let (lb, ub) = (values(&case["lb"]), values(&case["ub"]));
            let mut moved = 0;
            for (i, expected) in values(&case["x"]).into_iter().enumerate() {
                let bound = match fit.active_mask[i] {
                    -1 => lb[i],
                    1 => ub[i],
                    _ => expected,
                };
                moved += usize::from(bound != expected);
                assert_eq!(fit.x[i].to_bits(), bound.to_bits(), "{name}.x[{i}]");
            }
            assert_eq!(moved, 1, "{name}");
            let expected = values(&case["fun"])
                .into_iter()
                .chain(values(&case["cost"]));
            for (actual, expected) in fit.fun.iter().chain([&fit.cost]).zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-15,
                    "{name}: {actual} {expected}"
                );
            }
            assert!(fit.optimality <= 1e-14, "{name}: {}", fit.optimality);
            continue;
        }
        for (key, actual) in [
            ("x", fit.x),
            ("fun", fit.fun),
            ("cost", vec![fit.cost]),
            ("optimality", vec![fit.optimality]),
        ] {
            for (i, (got, expected)) in actual.iter().zip(values(&case[key])).enumerate() {
                if got.to_bits() != expected.to_bits() {
                    mismatches.push(format!("{name}.{key}[{i}]: {got:.17e} != {expected:.17e}"));
                    break;
                }
            }
        }
        for (key, actual) in [("nit", fit.nit), ("status", fit.status as usize)] {
            if actual != case[key].as_u64().unwrap() as usize {
                mismatches.push(format!("{name}.{key}: {actual} != {}", case[key]));
            }
        }
        let mask: Vec<_> = case["active_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i8)
            .collect();
        if fit.active_mask != mask {
            mismatches.push(format!(
                "{name}.active_mask: {:?} != {mask:?}",
                fit.active_mask
            ));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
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
