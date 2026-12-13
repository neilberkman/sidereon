use serde_json::Value;

pub(crate) fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../tests/fixtures/rtk/rtklib_measurements.json"
    ))
    .unwrap()
}

pub(crate) fn bits(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

pub(crate) fn number(value: &Value) -> f64 {
    f64::from_bits(bits(value))
}

pub(crate) fn numbers<const N: usize>(value: &Value) -> [f64; N] {
    assert_eq!(value.as_array().unwrap().len(), N);
    core::array::from_fn(|index| number(&value[index]))
}

pub(crate) fn assert_offset(fixture: &Value, frequencies: &Value, integer: i64, actual: f64) {
    let [f1, f2] = numbers(frequencies);
    let factor = if integer == -5 { -5 } else { 3 };
    let row = fixture["mpmath"]["offsets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["frequencies"] == *frequencies && row["integer"] == factor)
        .unwrap();
    // c f2 N / (f1² - f2²) is linear in N. The two extra operations to
    // rescale the mpmath value each cost at most one unit of relative error.
    let reference = number(&row["meters"]);
    let expected = if integer == factor {
        reference
    } else {
        reference * integer as f64 / factor as f64
    };
    let a = f1 * f1;
    let b = f2 * f2;
    // The difference of squares amplifies errors by (a+b)/|a-b|, and
    // subtracting one from gamma by a/b. Sixteen epsilons cover the
    // squares, difference, quotient, subtraction, wavelength, two products,
    // reference conversion and rescaling for these normal binary64 inputs.
    let bound =
        16.0 * f64::EPSILON * (1.0 + (a + b) / (a - b).abs()) * (1.0 + a / b) * expected.abs();
    assert!(
        (actual - expected).abs() <= bound,
        "{actual} versus {expected}"
    );
}
