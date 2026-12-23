use std::path::PathBuf;

use serde_json::Value;
use trust_region_least_squares::loss::{
    pairwise_sum, rho_for_loss_with, scale_for_robust_loss, Loss, LossFunction, Rho,
};

#[path = "support/solve_result.rs"]
mod solve_result;
use solve_result::{assert_bits, assert_result, assert_slice, bits, bits_vec};
use trust_region_least_squares::trf::{
    jacobian_2point, trf_solve_with_options, TrfOptions, TrustRegionSubproblem,
};
use trust_region_least_squares::NetlibNumerics;

#[path = "support/curved_residual.rs"]
mod curved_residual;
use curved_residual::residual_values;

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

#[test]
fn scipy_robust_loss_reweighting_is_bit_exact() {
    let raw =
        std::fs::read_to_string(fixture_path("trf_loss.json")).expect("read trf loss fixture");
    let doc: Value = serde_json::from_str(&raw).expect("parse trf loss fixture");
    assert_eq!(doc["schema"], "trust-region-least-squares-trf-loss-v1");
    assert_eq!(doc["reference"]["scipy"], "1.18.0");
    assert_eq!(doc["reference"]["blas"], "netlib");

    let mut losses_seen = std::collections::BTreeSet::new();
    let mut scale_checks = 0usize;
    let mut cost_only_checks = 0usize;

    for case in doc["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let loss = loss_from_str(case["loss"].as_str().expect("loss"));
        let f_scale = bits(&case["f_scale"]);
        let m = case["m"].as_u64().expect("m") as usize;
        losses_seen.insert(case["loss"].as_str().unwrap().to_string());
        let lf = LossFunction::new(loss, f_scale);
        let matrix = bits_vec(&case["matrix"]);
        let target = bits_vec(&case["target"]);
        let mut fun = |x: &[f64], out: &mut Vec<f64>| {
            *out = residual_values(&matrix, &target, x);
        };
        let mut jacobian = move |x: &[f64], f: &[f64], out: &mut Vec<f64>| {
            let mut evaluate = fun;
            jacobian_2point(&mut evaluate, x, f, out, &mut Vec::new()).unwrap();
        };
        let options = TrfOptions {
            loss,
            f_scale,
            ..TrfOptions::default()
        }
        .with_subproblem(TrustRegionSubproblem::SciPy);
        let x0 = bits_vec(&case["x0"]);
        let result = trf_solve_with_options(&mut fun, &mut jacobian, &x0, &options).unwrap();
        assert_result(name, &result, &case["result"]);

        for (idx, call) in case["scale_calls"]
            .as_array()
            .expect("scale calls")
            .iter()
            .enumerate()
        {
            let f_in = bits_vec(&call["f_in"]);
            let j_in = bits_vec(&call["j_in"]);
            assert_eq!(f_in.len(), m, "{name} scale {idx} f_in length");
            assert_eq!(j_in.len(), m * 3, "{name} scale {idx} j_in length");

            // Step 1: evaluate(f) must reproduce the rho SciPy handed to
            // scale_for_robust_loss_function (the f_scale-rescaled (3, m) array).
            let rho = lf.evaluate_with(&f_in, &NetlibNumerics).unwrap();
            assert_slice(
                &format!("{name} scale {idx} rho0"),
                &rho.rho0,
                &bits_vec(&call["rho0"]),
            );
            assert_slice(
                &format!("{name} scale {idx} rho1"),
                &rho.rho1,
                &bits_vec(&call["rho1"]),
            );
            assert_slice(
                &format!("{name} scale {idx} rho2"),
                &rho.rho2,
                &bits_vec(&call["rho2"]),
            );

            // Step 2: the trf cost 0.5 * sum(rho[0]) (NumPy pairwise sum).
            let cost = 0.5 * pairwise_sum(&rho.rho0);
            assert_bits(
                &format!("{name} scale {idx} cost"),
                cost,
                bits(&call["cost"]),
            );

            // Step 3: the in-place reweighting of residual and Jacobian rows.
            // Drive it from the recorded rho so this isolates the reweighting.
            let recorded_rho = Rho {
                rho0: bits_vec(&call["rho0"]),
                rho1: bits_vec(&call["rho1"]),
                rho2: bits_vec(&call["rho2"]),
            };
            let mut f_work = f_in.clone();
            let mut j_work = j_in.clone();
            scale_for_robust_loss(&mut j_work, &mut f_work, &recorded_rho, 3)
                .expect("scale_for_robust_loss");
            assert_slice(
                &format!("{name} scale {idx} f_out"),
                &f_work,
                &bits_vec(&call["f_out"]),
            );
            assert_slice(
                &format!("{name} scale {idx} j_out"),
                &j_work,
                &bits_vec(&call["j_out"]),
            );

            scale_checks += 1;
        }

        for (idx, call) in case["cost_only_calls"]
            .as_array()
            .expect("cost-only calls")
            .iter()
            .enumerate()
        {
            let f = bits_vec(&call["f"]);
            let cost = lf.cost_only_with(&f, &NetlibNumerics).unwrap();
            assert_bits(
                &format!("{name} cost_only {idx}"),
                cost,
                bits(&call["cost"]),
            );
            cost_only_checks += 1;
        }
    }

    assert_eq!(
        losses_seen,
        ["arctan", "cauchy", "huber", "soft_l1"]
            .iter()
            .map(|s| s.to_string())
            .collect::<std::collections::BTreeSet<_>>(),
        "expected every robust loss in the fixture"
    );
    assert!(
        scale_checks > 0,
        "no scale_for_robust_loss applications checked"
    );
    assert!(cost_only_checks > 0, "no cost_only loss calls checked");
}

#[test]
fn huber_mask_regression_lock() {
    // Directly pin the z<=1 and z>1 huber branches via rho_for_loss.
    let z = [0.25_f64, 4.0];
    let rho = rho_for_loss_with(Loss::Huber, &z, false, &NetlibNumerics).unwrap();
    // z<=1: rho0=z, rho1=1, rho2=0.
    assert_bits("huber lo rho0", rho.rho0[0], 0.25);
    assert_bits("huber lo rho1", rho.rho1[0], 1.0);
    assert_bits("huber lo rho2", rho.rho2[0], 0.0);
    // z>1: rho0=2*sqrt(z)-1, rho1=z**-0.5, rho2=-0.5*z**-1.5.
    assert_bits("huber hi rho0", rho.rho0[1], 3.0);
    assert_bits("huber hi rho1", rho.rho1[1], 0.5);
    assert_bits("huber hi rho2", rho.rho2[1], -0.0625);
}
