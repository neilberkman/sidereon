use serde_json::Value;
use trust_region_least_squares::lsq_linear::LinearLeastSquaresError;
use trust_region_least_squares::nnls::nnls;

fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| f64::from_bits(u64::from_str_radix(x.as_str().unwrap(), 16).unwrap()))
        .collect()
}

#[test]
fn nnls_scipy_bits_and_iteration_limit() {
    let fixtures: Value = serde_json::from_str(include_str!("fixtures/nnls.json")).unwrap();
    let mut differences = Vec::new();
    for case in fixtures["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let m = case["m"].as_u64().unwrap() as usize;
        let n = case["n"].as_u64().unwrap() as usize;
        let limit = case["limit"].as_u64().map(|x| x as usize);
        let fit = nnls(&values(&case["a"]), &values(&case["b"]), m, n, limit);
        if case["iteration_limit"].as_bool() == Some(true) {
            assert_eq!(
                fit,
                Err(LinearLeastSquaresError::IterationLimit {
                    limit: limit.unwrap()
                }),
                "{name}"
            );
            continue;
        }
        let fit = fit.unwrap_or_else(|err| panic!("{name}: {err}"));
        for (i, (got, expected)) in fit.x.into_iter().zip(values(&case["x"])).enumerate() {
            if got.to_bits() != expected.to_bits() {
                differences.push(format!("{name}.x[{i}]: {got:.17e} != {expected:.17e}"));
                break;
            }
        }
        let expected = values(&case["norm"])[0];
        if fit.residual_norm.to_bits() != expected.to_bits() {
            differences.push(format!(
                "{name}.norm: {:.17e} != {expected:.17e}",
                fit.residual_norm
            ));
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

#[test]
fn nnls_empty_observations() {
    let result = nnls(&[], &[], 0, 3, None).unwrap();
    assert_eq!(result.x, [0.0; 3]);
    assert_eq!(result.residual_norm.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn nnls_scaling_preserves_a_finite_solution_after_dual_overflow() {
    let coefficient = libm::scalbn(1.0, 1000);
    let result = nnls(&[coefficient], &[coefficient], 1, 1, None).unwrap();
    assert_eq!(result.x[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(result.residual_norm.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn nnls_recovers_after_reflector_overflow() {
    let a = [1.5e308; 2];
    let result = nnls(&a, &a, 2, 1, None).unwrap();
    assert_eq!(result.x, [1.0]);
    assert_eq!(result.residual_norm.to_bits(), 0.0_f64.to_bits());
}
