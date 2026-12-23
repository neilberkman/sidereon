use std::collections::BTreeSet;
use std::path::PathBuf;

use serde_json::Value;
use trust_region_least_squares::data::{BuiltinResidual, DataProblem};
use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::model::solve_model_with_options;
use trust_region_least_squares::trf::{TrustRegionSubproblem, XScale};

#[path = "support/solve_result.rs"]
mod solve_result;
use solve_result::{assert_result, assert_slice, bits, bits_vec};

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

fn builtin_from_case(case: &Value) -> BuiltinResidual {
    match case["kind"].as_str().expect("kind") {
        "linear" => BuiltinResidual::Linear {
            a: bits_vec(&case["a"]),
            b: bits_vec(&case["b"]),
            m: case["m"].as_u64().expect("m") as usize,
            n: case["n"].as_u64().expect("n") as usize,
        },
        "polynomial" => BuiltinResidual::Polynomial {
            degree: case["degree"].as_u64().expect("degree") as usize,
            t: bits_vec(&case["t"]),
            y: bits_vec(&case["y"]),
        },
        "exponential" => BuiltinResidual::Exponential {
            t: bits_vec(&case["t"]),
            y: bits_vec(&case["y"]),
        },
        other => panic!("unknown kind {other}"),
    }
}

#[test]
fn scipy_trf_data_problem_results_are_bit_exact() {
    let raw = std::fs::read_to_string(fixture_path("trf_data_problem.json"))
        .expect("read trf data-problem fixture");
    let doc: Value = serde_json::from_str(&raw).expect("parse trf data-problem fixture");
    assert_eq!(
        doc["schema"],
        "trust-region-least-squares-trf-data-problem-v1"
    );
    assert_eq!(doc["reference"]["scipy"], "1.18.0");
    assert_eq!(doc["reference"]["blas"], "netlib");

    let mut checked = 0usize;
    let mut kinds_seen = BTreeSet::new();
    let mut losses_seen = BTreeSet::new();

    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let kind = builtin_from_case(case);
        let loss = loss_from_str(case["loss"].as_str().expect("loss"));
        let f_scale = bits(&case["f_scale"]);
        let x0 = bits_vec(&case["x0"]);
        if let BuiltinResidual::Exponential { t, .. } = &kind {
            let mut jac = Vec::new();
            kind.eval_jacobian_analytic(&x0, &mut jac);
            let rows = jac.as_chunks::<3>().0;
            let exp: Vec<f64> = rows.iter().map(|row| row[0]).collect();
            assert_slice(name, &exp, &bits_vec(&case["exp"]));
            assert!(rows.iter().all(|row| row[2] == 1.0), "{name}");
            // x0 * t * exp(x1 * t) carries the rounding errors of x1 * t
            // (relative error |x1 t| u in the exponential), the exponential
            // (below 2u), and two products (u each), with u = 2^-53. The
            // nearest binary64 to the exact derivative adds u.
            let exact = bits_vec(&case["amplitude_derivative"]);
            for ((row, &ti), exact) in rows.iter().zip(t).zip(exact) {
                let bound = ((x0[1] * ti).abs() + 5.0) * 1.0001 * f64::EPSILON / 2.0;
                assert!(
                    (row[1] - exact).abs() <= bound * exact.abs(),
                    "{name}: {} differs from {exact:e}",
                    row[1]
                );
            }
        }
        kinds_seen.insert(case["kind"].as_str().unwrap().to_string());
        losses_seen.insert(case["loss"].as_str().unwrap().to_string());

        let x_scale = match case["x_scale"].as_str().expect("x_scale") {
            "1.0" => XScale::Unit,
            "jac" => XScale::Jac,
            other => panic!("unknown x_scale {other}"),
        };
        let problem = DataProblem {
            loss,
            f_scale,
            x_scale,
            ..DataProblem::new(kind, x0)
        };

        let options = problem
            .options()
            .with_subproblem(TrustRegionSubproblem::SciPy);
        let result = solve_model_with_options(&problem.kind, &problem.x0, &options)
            .expect("data problem solve");
        assert_result(name, &result, &case["result"]);
        checked += 1;
    }

    assert!(checked > 0, "empty trf data-problem fixture");
    assert_eq!(
        kinds_seen,
        ["exponential", "linear", "polynomial"]
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        "expected every kind in the fixture"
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
