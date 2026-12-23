use std::collections::BTreeSet;
use std::path::PathBuf;

use serde_json::Value;
use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::model::{solve_model_with_options, ResidualModel};
use trust_region_least_squares::trf::{TrfOptions, TrustRegionSubproblem};

#[path = "support/solve_result.rs"]
mod solve_result;
use solve_result::{assert_result, bits, bits_vec};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn loss_from_str(name: &str) -> Loss {
    match name {
        "linear" => Loss::Linear,
        "soft_l1" => Loss::SoftL1,
        "huber" => Loss::Huber,
        "cauchy" => Loss::Cauchy,
        "arctan" => Loss::Arctan,
        other => panic!("unknown loss {other}"),
    }
}

fn residual_values(matrix: &[f64], target: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let m = target.len();
    let mut out = Vec::with_capacity(m);
    for i in 0..m {
        let mut acc = 0.0f64;
        let row = i * n;
        for j in 0..n {
            acc += matrix[row + j] * x[j];
        }
        let a = x[i % n];
        let b = x[(i + 1) % n];
        out.push((acc - target[i]) + libm::sin(0.25 * a) + 0.01 * b * b - 0.02 * a * b);
    }
    out
}

struct CurvedResidual<'a> {
    matrix: &'a [f64],
    target: &'a [f64],
}

impl ResidualModel for CurvedResidual<'_> {
    fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
        *out = residual_values(self.matrix, self.target, x);
    }
}

#[test]
fn scipy_trf_general_n_default_results_are_bit_exact() {
    let raw = std::fs::read_to_string(fixture_path("trf_general.json"))
        .expect("read trf general fixture");
    let doc: Value = serde_json::from_str(&raw).expect("parse trf general fixture");
    assert_eq!(doc["schema"], "trust-region-least-squares-trf-general-v1");
    assert_eq!(doc["reference"]["scipy"], "1.18.0");
    assert_eq!(doc["reference"]["blas"], "netlib");

    let mut checked = 0usize;
    let mut dims_seen = BTreeSet::new();
    let mut losses_seen = BTreeSet::new();

    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let n = case["n"].as_u64().expect("n") as usize;
        let m = case["m"].as_u64().expect("m") as usize;
        let loss = loss_from_str(case["loss"].as_str().expect("loss"));
        let f_scale = bits(&case["f_scale"]);
        let matrix = bits_vec(&case["matrix"]);
        let target = bits_vec(&case["target"]);
        let x0 = bits_vec(&case["x0"]);
        assert_eq!(matrix.len(), m * n, "{name} matrix length");
        assert_eq!(target.len(), m, "{name} target length");
        assert_eq!(x0.len(), n, "{name} x0 length");
        dims_seen.insert(n);
        losses_seen.insert(case["loss"].as_str().unwrap().to_string());

        let options = TrfOptions {
            loss,
            f_scale,
            ..TrfOptions::default()
        }
        .with_subproblem(TrustRegionSubproblem::SciPy);
        let model = CurvedResidual {
            matrix: &matrix,
            target: &target,
        };
        let result = solve_model_with_options(&model, &x0, &options).expect("dense model solve");
        assert_result(name, &result, &case["result"]);
        checked += 1;
    }

    assert!(checked > 0, "empty trf general fixture");
    assert_eq!(
        dims_seen,
        [2usize, 3, 4, 5, 6, 8].into_iter().collect::<BTreeSet<_>>(),
        "expected every dimension in the fixture"
    );
    assert_eq!(
        losses_seen,
        ["arctan", "cauchy", "huber", "linear", "soft_l1"]
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        "expected every loss in the fixture"
    );
}
