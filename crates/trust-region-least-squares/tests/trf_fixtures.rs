use std::path::PathBuf;

use serde_json::Value;
use trust_region_least_squares::trf::{
    jacobian_2point, trf_solve_with_options, HostNumerics, TrfOptions, TrustRegionSubproblem,
};
use trust_region_least_squares::NetlibNumerics;

#[path = "support/solve_result.rs"]
mod solve_result;
use solve_result::{assert_result, assert_slice, bits_vec};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn bits3(value: &Value) -> [f64; 3] {
    let v = bits_vec(value);
    [v[0], v[1], v[2]]
}

#[path = "support/curved_residual.rs"]
mod curved_residual;
use curved_residual::residual_values;

#[test]
fn scipy_trf_small_dense_substrate_fixtures_are_bit_exact() {
    let raw =
        std::fs::read_to_string(fixture_path("trf_small_dense.json")).expect("read trf fixture");
    let doc: Value = serde_json::from_str(&raw).expect("parse trf fixture");
    assert_eq!(
        doc["schema"],
        "trust-region-least-squares-trf-small-dense-v1"
    );
    assert_eq!(doc["reference"]["scipy"], "1.18.0");
    assert_eq!(doc["reference"]["blas"], "netlib");

    let mut cases_checked = 0usize;
    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let m = case["m"].as_u64().expect("m") as usize;
        let matrix = bits_vec(&case["matrix"]);
        let target = bits_vec(&case["target"]);
        assert_eq!(matrix.len(), m * 3, "{name} matrix length");
        assert_eq!(target.len(), m, "{name} target length");

        for (idx, call) in case["fun_calls"]
            .as_array()
            .expect("fun calls")
            .iter()
            .enumerate()
        {
            let x = bits3(&call["x"]);
            let expected = bits_vec(&call["f"]);
            let actual = residual_values(&matrix, &target, &x);
            assert_slice(&format!("{name} fun call {idx}"), &actual, &expected);
        }

        for (idx, call) in case["jac_calls"]
            .as_array()
            .expect("jac calls")
            .iter()
            .enumerate()
        {
            let x = bits3(&call["x"]);
            let f0 = bits_vec(&call["f0"]);
            let mut actual = Vec::new();
            let mut scratch = Vec::new();
            let mut fun = |x: &[f64], out: &mut Vec<f64>| {
                out.clear();
                out.extend(residual_values(&matrix, &target, x));
            };
            jacobian_2point(&mut fun, &x, &f0, &mut actual, &mut scratch)
                .expect("2-point jacobian");
            let expected = bits_vec(&call["jac"]);
            assert_slice(&format!("{name} jac call {idx}"), &actual, &expected);
        }

        let svd_calls = case["svd_calls"].as_array().expect("svd calls");
        assert!(!svd_calls.is_empty(), "{name} expected recorded SVD calls");
        for (idx, call) in svd_calls.iter().enumerate() {
            let a = bits_vec(&call["a"]);
            let (u, s, vt) = NetlibNumerics.svd(&a, m, 3).expect("thin SVD");
            assert_slice(&format!("{name} SVD {idx} U"), &u, &bits_vec(&call["u"]));
            assert_slice(&format!("{name} SVD {idx} s"), &s, &bits_vec(&call["s"]));
            assert_slice(&format!("{name} SVD {idx} Vt"), &vt, &bits_vec(&call["vt"]));
        }

        let mut fun = |x: &[f64], out: &mut Vec<f64>| {
            *out = residual_values(&matrix, &target, x);
        };
        let mut jacobian = move |x: &[f64], f: &[f64], out: &mut Vec<f64>| {
            let mut evaluate = fun;
            jacobian_2point(&mut evaluate, x, f, out, &mut Vec::new()).unwrap();
        };
        let result = trf_solve_with_options(
            &mut fun,
            &mut jacobian,
            &bits3(&case["x0"]),
            &TrfOptions::default().with_subproblem(TrustRegionSubproblem::SciPy),
        )
        .expect("dense solve");
        assert_result(name, &result, &case["result"]);
        cases_checked += 1;
    }
    assert!(cases_checked > 0, "empty trf fixture");
}
