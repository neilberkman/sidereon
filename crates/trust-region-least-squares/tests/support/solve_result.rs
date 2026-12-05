use serde_json::Value;
use trust_region_least_squares::trf::TrfResult;

pub fn bits(value: &Value) -> f64 {
    f64::from_bits(
        u64::from_str_radix(value.as_str().unwrap().trim_start_matches("0x"), 16).unwrap(),
    )
}

pub fn bits_vec(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(bits).collect()
}

pub fn assert_bits(label: &str, actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{label}: {actual:e} != {expected:e}"
    );
}

pub fn assert_slice(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_bits(&format!("{label}[{i}]"), a, b);
    }
}

pub fn assert_result(name: &str, actual: &TrfResult, expected: &Value) {
    for (field, values) in [
        ("x", &actual.x),
        ("fun", &actual.fun),
        ("jac", &actual.jac),
        ("grad", &actual.grad),
    ] {
        assert_slice(
            &format!("{name} {field}"),
            values,
            &bits_vec(&expected[field]),
        );
    }
    for (field, value) in [("cost", actual.cost), ("optimality", actual.optimality)] {
        assert_bits(&format!("{name} {field}"), value, bits(&expected[field]));
    }
    for (field, value) in [
        ("nfev", actual.nfev as i64),
        ("njev", actual.njev as i64),
        ("status", i64::from(actual.status)),
    ] {
        assert_eq!(value, expected[field].as_i64().unwrap(), "{name} {field}");
    }
}
