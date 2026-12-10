#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::estimation::mad_spread;

const SCIPY: &str = include_str!("fixtures/mad_spread_scipy.json");

fn binary64(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("binary64 bits"), 16).expect("hex"))
}

fn cases() -> Vec<(String, Vec<f64>, f64)> {
    let doc: Value = serde_json::from_str(SCIPY).expect("fixture");
    assert_eq!(doc["provenance"]["scipy_version"], "1.18.0");
    doc["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| {
            let values = case["values_bits"]
                .as_array()
                .expect("values")
                .iter()
                .map(binary64)
                .collect();
            (
                case["name"].as_str().expect("name").to_owned(),
                values,
                binary64(&case["mad_bits"]),
            )
        })
        .collect()
}

#[test]
fn mad_spread_matches_scipy_median_abs_deviation_bits() {
    // SciPy 1.18 median_abs_deviation(x, scale='normal'): odd and even
    // lengths, ties, signed zeros, subnormal and large samples.
    let cases = cases();
    assert!(cases.len() > 60);
    for (name, values, expected) in cases {
        let actual = mad_spread(&values, 0.0).expect("finite sample");
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{name}: actual={actual:e} expected={expected:e}"
        );
    }
}

#[test]
fn mad_spread_floor_keeps_scipy_value_at_or_above_it() {
    // The floor replaces the SciPy estimate only when the estimate is below
    // it; a zero estimate meets a floor of either signed zero and stays +0.
    for (name, values, expected) in cases() {
        let below = f64::from_bits(expected.to_bits().saturating_sub(1));
        let above = if expected == 0.0 {
            f64::from_bits(1)
        } else {
            f64::from_bits(expected.to_bits() + 1)
        };
        for floor in [0.0, -0.0, below, expected, above] {
            let wanted = if expected >= floor { expected } else { floor };
            let actual = mad_spread(&values, floor).expect("finite floor");
            assert_eq!(
                actual.to_bits(),
                wanted.to_bits(),
                "{name}, floor {floor:e}: actual={actual:e} expected={wanted:e}"
            );
        }
    }
}
