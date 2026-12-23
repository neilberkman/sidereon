//! Robust losses at the ends of the binary64 range.
//!
//! Where SciPy's squared ratio, squared scale, or derivative denominator
//! overflows, the values are checked against mpmath. Each takes at most twelve
//! roundings or elementary functions with errors below one ulp, and no
//! expression subtracts terms within a factor of two of each other, so its
//! relative error stays below 16ε. The checks allow 32ε, plus 2^-1074 for the
//! final rounding into the subnormal range.
//!
//! Where the squared ratio underflows, and in solves whose rejected trials
//! have a cost SciPy evaluates as infinity, the values match SciPy bit for
//! bit.

use serde_json::Value;
use trust_region_least_squares::loss::{Loss, LossFunction};
use trust_region_least_squares::trf::{trf_solve, OutOfRange, TrfOptions};
use trust_region_least_squares::NetlibNumerics;

#[path = "support/solve_result.rs"]
mod solve_result;
use solve_result::{assert_bits, assert_result, bits, bits_vec};

fn loss(name: &str) -> Loss {
    match name {
        "linear" => Loss::Linear,
        "soft_l1" => Loss::SoftL1,
        "huber" => Loss::Huber,
        "cauchy" => Loss::Cauchy,
        "arctan" => Loss::Arctan,
        other => panic!("unknown loss {other}"),
    }
}

fn expected(value: &Value) -> Option<f64> {
    (!value.is_null()).then(|| bits(value))
}

fn assert_close(label: &str, actual: f64, exact: f64) {
    let bound = 32.0 * f64::EPSILON * exact.abs() + f64::from_bits(1);
    assert!(
        (actual - exact).abs() <= bound,
        "{label}: {actual:e} differs from {exact:e}"
    );
}

fn document() -> Value {
    let document: Value =
        serde_json::from_str(include_str!("fixtures/loss_extremes.json")).unwrap();
    assert_eq!(document["reference"]["lapack"], "3.12.1");
    assert_eq!(document["reference"]["blas"], "netlib");
    document
}

#[test]
fn range_safe_losses_match_mpmath() {
    let document = document();
    let host = NetlibNumerics;
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 35);
    for case in cases {
        let name = case["loss"].as_str().unwrap();
        let f = bits(&case["f"]);
        let f_scale = bits(&case["f_scale"]);
        let label = format!("{name} f={f:e} f_scale={f_scale:e}");
        let function = LossFunction::new(loss(name), f_scale);

        let cost = function.cost_only_with(&[f], &host);
        match expected(&case["cost"]) {
            Some(exact) => assert_close(&format!("{label} cost"), cost.unwrap(), exact),
            None => assert!(cost.is_err(), "{label}: overflowed cost {cost:?}"),
        }

        let rho = function.evaluate_with(&[f], &host);
        let exact_rho: Option<Vec<f64>> = case["rho"]
            .as_array()
            .unwrap()
            .iter()
            .map(expected)
            .collect();
        match exact_rho {
            Some(exact) => {
                let rho = rho.unwrap();
                for (part, (actual, exact)) in [rho.rho0[0], rho.rho1[0], rho.rho2[0]]
                    .into_iter()
                    .zip(exact)
                    .enumerate()
                {
                    assert_close(&format!("{label} rho{part}"), actual, exact);
                }
            }
            None => assert!(rho.is_err(), "{label}: overflowed rho {rho:?}"),
        }

        // One residual with unit Jacobian. With one evaluation allowed, the
        // solver reports the reweighted problem at the starting point, and
        // refuses a cost above the binary64 range.
        let mut fun = |_: &[f64], out: &mut Vec<f64>| {
            out.clear();
            out.push(f);
        };
        let mut jac = |_: &[f64], _: &[f64], out: &mut Vec<f64>| {
            out.clear();
            out.push(1.0);
        };
        let options = TrfOptions {
            loss: loss(name),
            f_scale,
            max_nfev: Some(1),
            ..TrfOptions::default()
        };
        let result = trf_solve(&mut fun, &mut jac, &[0.0], &options);
        let Some(cost) = expected(&case["cost"]) else {
            let error = result.unwrap_err();
            assert_eq!(
                error.out_of_range(),
                Some(OutOfRange::InitialCost),
                "{label}"
            );
            continue;
        };
        let result = result.unwrap();
        assert_close(&format!("{label} solver cost"), result.cost, cost);
        assert_close(
            &format!("{label} weight"),
            result.jac[0],
            expected(&case["weight"]).unwrap(),
        );
        assert_close(
            &format!("{label} gradient"),
            result.grad[0],
            expected(&case["gradient"]).unwrap(),
        );
    }
}

#[test]
fn underflowed_losses_match_scipy() {
    let document = document();
    let host = NetlibNumerics;
    let cases = document["scipy_losses"].as_array().unwrap();
    assert_eq!(cases.len(), 12);
    for case in cases {
        let name = case["loss"].as_str().unwrap();
        let f = bits(&case["f"]);
        let f_scale = bits(&case["f_scale"]);
        let label = format!("{name} f={f:e} f_scale={f_scale:e}");
        let function = LossFunction::new(loss(name), f_scale);
        assert_bits(
            &format!("{label} cost"),
            function.cost_only_with(&[f], &host).unwrap(),
            bits(&case["cost"]),
        );
        let rho = function.evaluate_with(&[f], &host).unwrap();
        let expected = bits_vec(&case["rho"]);
        for (part, (actual, expected)) in [rho.rho0[0], rho.rho1[0], rho.rho2[0]]
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            assert_bits(&format!("{label} rho{part}"), actual, expected);
        }
    }
}

#[test]
fn overflowed_trial_costs_are_rejected_as_in_scipy() {
    let document = document();
    let cases = document["scipy_solves"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let name = case["loss"].as_str().unwrap();
        let far = bits(&case["far"]);
        let label = format!("{name} trial residual {far:e}");
        let mut fun = |x: &[f64], out: &mut Vec<f64>| {
            out.clear();
            out.push(if x[0] < 0.8 {
                x[0] * x[0] - 0.5625
            } else {
                far
            });
        };
        let mut jac = |x: &[f64], _: &[f64], out: &mut Vec<f64>| {
            out.clear();
            out.push(2.0 * x[0]);
        };
        let options = TrfOptions {
            loss: loss(name),
            f_scale: bits(&case["f_scale"]),
            ..TrfOptions::default()
        };
        let result = trf_solve(&mut fun, &mut jac, &bits_vec(&case["x0"]), &options).unwrap();
        assert_result(&label, &result, &case["result"]);
    }
}

#[test]
fn cost_only_reports_overflow_as_infinity() {
    let host = NetlibNumerics;
    let huber = LossFunction::new(Loss::Huber, libm::scalbn(1.0, 300));
    let far = [libm::scalbn(1.0, 1000)];
    assert_bits("cost_only", huber.cost_only(&far), f64::INFINITY);
    assert!(huber.cost_only_with(&far, &host).is_err());
}
