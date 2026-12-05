use std::path::PathBuf;

use serde_json::Value;
use trust_region_least_squares::hostlapack::LapackSvd;
use trust_region_least_squares::trf::HostNumerics;

#[path = "support/bitexact.rs"]
mod bitexact;

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn bits(value: &Value) -> f64 {
    let text = value.as_str().expect("hex-bit string");
    f64::from_bits(u64::from_str_radix(text.trim_start_matches("0x"), 16).expect("f64 bits"))
}

fn assert_bits_eq(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label}[{i}]: {a:e} != {b:e}");
    }
}

fn bits_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("hex-bit array")
        .iter()
        .map(bits)
        .collect()
}

fn skip_if_lapack_unconfigured() -> bool {
    if std::env::var("TRUST_REGION_LEAST_SQUARES_LAPACK_PATH").is_err() {
        eprintln!(
            "skipping explicit LAPACK comparison: TRUST_REGION_LEAST_SQUARES_LAPACK_PATH not set"
        );
        true
    } else {
        false
    }
}

#[test]
fn scipy_lapack_svd_fixtures_are_bit_exact() {
    if bitexact::skip_platform_pinned_replay() {
        return;
    }
    if skip_if_lapack_unconfigured() {
        return;
    }

    let raw =
        std::fs::read_to_string(fixture_path("hostlapack_svd.json")).expect("read LAPACK fixture");
    let doc: Value = serde_json::from_str(&raw).expect("parse LAPACK fixture");
    assert_eq!(
        doc["schema"],
        "trust-region-least-squares-hostlapack-svd-v1"
    );
    assert_eq!(doc["scipy_version"], "1.18.0");
    assert_eq!(doc["numpy_version"], "2.5.0");

    let host = LapackSvd::from_env();
    let mut checked = 0usize;
    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let m = case["m"].as_u64().expect("m") as usize;
        let n = case["n"].as_u64().expect("n") as usize;
        let a = bits_vec(&case["a_bits"]);
        let (u, s, vt) = host.svd(&a, m, n).expect("LAPACK SVD");
        assert_bits_eq(&format!("{name} u"), &u, &bits_vec(&case["u_bits"]));
        assert_bits_eq(&format!("{name} s"), &s, &bits_vec(&case["s_bits"]));
        assert_bits_eq(&format!("{name} vt"), &vt, &bits_vec(&case["vt_bits"]));
        checked += 1;
    }
    assert!(checked > 0, "empty LAPACK fixture");
}
