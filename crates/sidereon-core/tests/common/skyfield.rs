use serde_json::Value;
use sidereon_core::astro::passes::UtcInstant;

pub(super) fn fixture() -> Value {
    let fixture: Value =
        serde_json::from_str(include_str!("../fixtures/bodies/observe_skyfield.json")).unwrap();
    assert_eq!(fixture["skyfield"], "1.54");
    fixture
}

pub(super) fn instant(row: &Value) -> UtcInstant {
    let part = |i| i32::try_from(row["utc"][i].as_i64().unwrap()).unwrap();
    UtcInstant::from_utc(part(0), part(1), part(2), part(3), part(4), part(5), 0).unwrap()
}

pub(super) fn bits(value: &Value) -> u64 {
    u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
}

pub(super) fn assert_bits<const N: usize>(actual: [f64; N], expected: &Value) {
    assert_eq!(
        actual.map(f64::to_bits),
        core::array::from_fn(|i| bits(&expected[i]))
    );
}
