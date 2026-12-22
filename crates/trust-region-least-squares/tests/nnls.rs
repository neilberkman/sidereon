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
fn nnls_agrees_with_scipy_within_its_errors() {
    let fixtures: Value = serde_json::from_str(include_str!("fixtures/nnls.json")).unwrap();
    let mut differences = Vec::new();
    let mut shorter = 0;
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
        let expected = values(&case["x"]);
        let near = |(got, expected): (&f64, &f64)| {
            (got - expected).abs() <= 1e-13 * expected.abs().max(1.0)
        };
        if !fit.x.iter().zip(&expected).all(near) {
            // Dependent columns have more solutions, and SciPy's is not that of
            // least norm.
            let square = |x: &[f64]| x.iter().map(|x| x * x).sum::<f64>();
            let dependent = m < n || name == "rank_deficient";
            if dependent && square(&fit.x) < square(&expected) {
                shorter += 1;
            } else {
                differences.push(format!("{name}.x: {:?} != {expected:?}", fit.x));
            }
        }
        let expected = values(&case["norm"])[0];
        if (fit.residual_norm - expected).abs() > 1e-13 * expected.max(1.0) {
            differences.push(format!(
                "{name}.norm: {:.17e} != {expected:.17e}",
                fit.residual_norm
            ));
        }
    }
    assert!(differences.is_empty(), "{}", differences.join("\n"));
    assert!(shorter > 0, "no solution is shorter than that of SciPy");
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

#[test]
fn nearly_equal_columns_with_large_coefficients_are_fitted() {
    // Columns that differ by rounding fit the data with values near 5e15.
    let a = [
        -0.4232230596300247,
        -0.21083488179412546,
        -0.8450282214192881,
        -0.4218051617892634,
        1.7723384023132238,
        -0.927310180893936,
        -0.5751425161829181,
        -0.5636626453887329,
        -0.5462143570603805,
        -0.5942513888260154,
        -0.030588743437282614,
        1.5366622397560854,
        -0.9424108509300699,
        0.3231198250774662,
        1.5835809698101202,
        2.2353458620020037,
        1.586298331142694,
        0.002717361332573662,
        -1.4393026565662002,
        -0.14699567457649376,
        0.29508145932275814,
        -0.2109262083253598,
        0.6038766303282875,
        0.21478531423001967,
        0.4257115225553795,
        0.343520739955919,
        -0.5583060541859387,
        2.5688758233965343,
        1.0955436264889538,
        -0.9100600290269469,
        0.6845849582789639,
        -0.41095866820999,
        -0.9658805517594204,
        0.2812955934804565,
        0.39472370977827326,
    ];
    let b = [
        0.6700978327075946,
        1.0225296204873506,
        -0.37867849714966145,
        -1.3249934030730968,
        2.8237899536822693,
    ];
    let fit = nnls(&a, &b, 5, 7, None).unwrap();
    assert_eq!(fit.residual_norm, 0.0);
    assert_eq!(fit.active_mask, [0, -1, 0, -1, 0, 0, 0]);
    let expected = [
        6.5635784767918715,
        0.0,
        5236081623797783.0,
        0.0,
        5236081623797790.0,
        5236081623797790.0,
        0.7634069152959367,
    ];
    assert_eq!(fit.x, expected);
}
