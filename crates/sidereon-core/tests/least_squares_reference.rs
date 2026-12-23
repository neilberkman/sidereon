#![cfg(sidereon_repo_tests)]

use nalgebra::{DMatrix, DVector};
use serde_json::Value;
use sidereon_core::astro::math::least_squares::{
    cost, covariance_from_jacobian, covariance_from_report, fd_steps, hessian_trace,
    jacobian_2point, normal_covariance, solve_trf, solve_trf_with_subproblem, LeastSquaresProblem,
    LeastSquaresReport, SolveError, SolveOptions, Status, TrustRegionSubproblem,
    FD_REL_STEP_2POINT,
};
use trust_region_least_squares::trf::compute_grad;

fn reference() -> Value {
    let doc: Value = serde_json::from_str(include_str!("fixtures/lsq_trace.json")).unwrap();
    assert_eq!(doc["reference"]["blas"], "netlib");
    doc
}

/// The solve with SciPy's trust-region step, which the traces come from.
fn scipy_solve<F: Fn(&DVector<f64>) -> DVector<f64>>(
    problem: &LeastSquaresProblem<F>,
) -> LeastSquaresReport {
    solve_trf_with_subproblem(
        problem,
        &SolveOptions::default(),
        TrustRegionSubproblem::SciPy,
    )
    .unwrap()
}

fn number(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
}

fn vector(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

fn assert_bits(actual: f64, expected: &Value, label: &str) {
    assert_eq!(actual.to_bits(), number(expected).to_bits(), "{label}");
}

fn assert_vector(actual: &[f64], expected: &Value, label: &str) {
    let expected = expected.as_array().unwrap();
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_bits(*a, b, &format!("{label}[{i}]"));
    }
}

fn assert_matrix(actual: &DMatrix<f64>, expected: &Value, label: &str) {
    assert_vector(actual.transpose().as_slice(), expected, label);
}

#[test]
fn least_squares_matches_scipy_trace() {
    let doc = reference();
    let trace = &doc["trace"];
    let t = vector(&trace["t"]);
    let y = vector(&trace["y"]);
    let residual = |x: &DVector<f64>| {
        DVector::from_iterator(
            t.len(),
            t.iter()
                .zip(&y)
                .map(|(&t, &y)| x[0] * libm::exp(x[1] * t) + x[2] - y),
        )
    };

    for state in trace["states"].as_array().unwrap() {
        let x = DVector::from_vec(vector(&state["x"]));
        let f = residual(&x);
        let steps = fd_steps(&x, FD_REL_STEP_2POINT).unwrap();
        let probes = state["probes"].as_array().unwrap();
        assert_eq!(steps.len(), probes.len());
        for (i, (step, probe)) in steps.iter().zip(probes).enumerate() {
            assert_eq!(step.param_index, i);
            assert_bits(step.h, &state["h"][i], "finite difference step");
            assert_vector(step.x_perturbed.as_slice(), &probe["x"], "probe parameters");
            let dx = number(&probe["x"][i]) - number(&state["x"][i]);
            assert_eq!(step.dx.to_bits(), dx.to_bits(), "representable step");
        }

        let jac = jacobian_2point(residual, &x, &f).unwrap();
        assert_matrix(&jac, &state["jacobian"], "Jacobian");
        let grad =
            compute_grad(jac.transpose().as_slice(), f.as_slice(), f.len(), x.len()).unwrap();
        assert_vector(&grad, &state["gradient"], "gradient");
        let norm = grad.iter().map(|g| g.abs()).fold(0.0, f64::max);
        assert_bits(norm, &state["optimality"], "gradient infinity norm");
    }

    for call in trace["calls"].as_array().unwrap() {
        let x = DVector::from_vec(vector(&call["x"]));
        let f = residual(&x);
        assert_vector(f.as_slice(), &call["residual"], "residual");
        assert_bits(cost(&f).unwrap(), &call["cost"], "cost");
    }

    let problem = LeastSquaresProblem::new(residual, DVector::from_vec(vector(&trace["x0"])));
    let report = scipy_solve(&problem);
    let result = &trace["result"];
    assert_vector(report.x.as_slice(), &result["x"], "solution");
    assert_vector(
        report.residual.as_slice(),
        &result["residual"],
        "final residual",
    );
    assert_matrix(&report.jacobian, &result["jacobian"], "final Jacobian");
    assert_bits(report.cost, &result["cost"], "final cost");
    assert_bits(
        report.optimality_inf,
        &result["optimality"],
        "final optimality",
    );
    assert_eq!(
        report.iterations + 1,
        result["njev"].as_u64().unwrap() as usize
    );
    let scipy_status = match report.status {
        Status::GradientTolerance => 1,
        Status::CostTolerance if result["status"] == 4 => 4,
        Status::CostTolerance => 2,
        Status::StepTolerance => 3,
        Status::MaxEvaluations => 0,
        status => panic!("unexpected status {status:?}"),
    };
    assert_eq!(scipy_status, result["status"].as_u64().unwrap());
}

#[test]
fn least_squares_geometry_matches_numpy_and_scipy() {
    let doc = reference();
    let reduction = &doc["trace_reduction"];
    let jac = DMatrix::from_row_slice(9, 9, &vector(&reduction["jacobian"]));
    assert_bits(
        hessian_trace(&jac),
        &reduction["hessian_trace"],
        "Hessian trace reduction",
    );
    for case in doc["covariance"].as_array().unwrap() {
        let rows = case["rows"].as_u64().unwrap() as usize;
        let columns = case["columns"].as_u64().unwrap() as usize;
        let jac = DMatrix::from_row_slice(rows, columns, &vector(&case["jacobian"]));
        let residual = DVector::from_vec(vector(&case["residual"]));
        assert_bits(hessian_trace(&jac), &case["hessian_trace"], "Hessian trace");
        assert_matrix(
            &normal_covariance(&jac, 1.0).unwrap(),
            &case["inverse_normal"],
            "inverse normal matrix",
        );
        assert_matrix(
            &normal_covariance(&jac, number(&case["variance_scale"])).unwrap(),
            &case["normal_covariance"],
            "normal covariance",
        );
        let cost_value = cost(&residual).unwrap();
        assert_bits(cost_value, &case["cost"], "covariance cost");
        let report = LeastSquaresReport {
            x: DVector::zeros(columns),
            residual,
            cost: cost_value,
            jacobian: jac,
            optimality_inf: 0.0,
            iterations: 0,
            status: Status::GradientTolerance,
        };
        assert_matrix(
            &covariance_from_report(&report).unwrap(),
            &case["report_covariance"],
            "report covariance",
        );
        assert_matrix(
            &covariance_from_jacobian(&report.jacobian, cost_value).unwrap(),
            &case["report_covariance"],
            "Jacobian covariance",
        );
    }
}

#[test]
fn overflowed_intermediates_match_mpmath() {
    let doc = reference();
    let case = &doc["overflow"];
    let residual = DVector::from_vec(vector(&case["residual"]));
    assert_bits(cost(&residual).unwrap(), &case["cost"], "scaled cost");
    // A constant residual has a zero gradient, so the solve stops at the
    // starting point and reports the same cost.
    let constant = residual.clone();
    let problem =
        LeastSquaresProblem::new(move |_: &DVector<f64>| constant.clone(), DVector::zeros(1));
    let report = solve_trf(&problem, &SolveOptions::default()).unwrap();
    assert_bits(report.cost, &case["cost"], "solve cost");
    let jac = DMatrix::from_row_slice(3, 2, &vector(&case["jacobian"]));
    let covariance = normal_covariance(&jac, number(&case["variance_scale"])).unwrap();
    assert_matrix(&covariance, &case["covariance"], "scaled covariance");

    let small = &case["small_singular_value"];
    let jac = DMatrix::from_row_slice(3, 2, &vector(&small["jacobian"]));
    assert_matrix(
        &normal_covariance(&jac, 1.0).unwrap(),
        &small["covariance"],
        "small singular value",
    );

    let large = &case["large_report_cost"];
    let report = LeastSquaresReport {
        x: DVector::zeros(1),
        residual: DVector::zeros(2),
        cost: number(&large["cost"]),
        jacobian: DMatrix::from_row_slice(2, 1, &vector(&large["jacobian"])),
        optimality_inf: 0.0,
        iterations: 0,
        status: Status::GradientTolerance,
    };
    assert_matrix(
        &covariance_from_report(&report).unwrap(),
        &large["covariance"],
        "scaled report covariance",
    );
}

#[test]
#[allow(clippy::disallowed_methods)] // literal exponents
fn covariance_recovers_overflowed_scaled_factors() {
    // J = diag(2^-500, 2^-532) has (J^T J)^-1 = diag(2^1000, 2^1064). The
    // second singular value clears the rank threshold, but dividing its unit
    // singular vector by s^2 = 2^-1064 overflows. Scaling by 2^-100 leaves
    // the exact covariance diag(2^900, 2^964).
    let jac = DMatrix::from_row_slice(2, 2, &[2f64.powi(-500), 0.0, 0.0, 2f64.powi(-532)]);
    let covariance = normal_covariance(&jac, 2f64.powi(-100)).unwrap();
    let expected = [2f64.powi(900), 0.0, 0.0, 2f64.powi(964)];
    for (actual, expected) in covariance.iter().zip(expected) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    // 2^1064 itself is not representable.
    assert!(normal_covariance(&jac, 1.0).is_err());
    assert!(hessian_trace(&DMatrix::from_element(1, 1, f64::NAN)).is_nan());
}

#[test]
fn exact_rank_deficiency_rejects_covariance() {
    let jac = DMatrix::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 6.0, 4.0, 8.0]);
    assert!(matches!(
        normal_covariance(&jac, 1.0),
        Err(SolveError::SingularJacobian)
    ));
}

#[test]
fn underdetermined_rank_deficient_and_nonfinite_trials_match_scipy() {
    let doc = reference();
    let underdetermined = LeastSquaresProblem::new(
        |x: &DVector<f64>| DVector::from_vec(vec![x[0] + x[1] - 1.0, x[2] + x[1] + 0.5]),
        DVector::zeros(3),
    );
    let rejected = std::cell::Cell::new(0);
    let nonfinite = LeastSquaresProblem::new(
        |x: &DVector<f64>| {
            let value = if x[0] < 0.8 {
                x[0] * x[0] - 0.5625
            } else {
                rejected.set(rejected.get() + 1);
                f64::INFINITY
            };
            DVector::from_element(1, value)
        },
        DVector::from_element(1, 0.25),
    );
    let rank_deficient = LeastSquaresProblem::new(
        |p: &DVector<f64>| {
            let s = p[0] + p[1];
            DVector::from_vec(vec![s - 1.0, 2.0 * s - 3.0, s + 0.5])
        },
        DVector::zeros(2),
    );
    for (name, report) in [
        ("underdetermined", scipy_solve(&underdetermined)),
        ("nonfinite_trial", scipy_solve(&nonfinite)),
        ("rank_deficient", scipy_solve(&rank_deficient)),
    ] {
        let expected = &doc["solve_cases"][name];
        assert_vector(report.x.as_slice(), &expected["x"], name);
        assert_vector(report.residual.as_slice(), &expected["residual"], name);
        assert_matrix(&report.jacobian, &expected["jacobian"], name);
        assert_bits(report.cost, &expected["cost"], name);
        assert_bits(report.optimality_inf, &expected["optimality"], name);
        assert_eq!(
            report.iterations + 1,
            expected["njev"].as_u64().unwrap() as usize
        );
        let status = match expected["status"].as_u64().unwrap() {
            1 => Status::GradientTolerance,
            2 | 4 => Status::CostTolerance,
            3 => Status::StepTolerance,
            _ => Status::MaxEvaluations,
        };
        assert_eq!(report.status, status, "{name}");
    }
    assert!(rejected.get() > 0);
}

#[test]
fn default_solve_takes_the_minimum_norm_step_of_a_rank_deficient_problem() {
    // r = [s - 1, 2 s - 3, s + 1/2] with s = p0 + p1 is least at s = 13/12. The
    // minimum-norm step from zero is p0 = p1 = 13/24, inside the initial trust
    // region of radius 1.
    let problem = LeastSquaresProblem::new(
        |p: &DVector<f64>| {
            let s = p[0] + p[1];
            DVector::from_vec(vec![s - 1.0, 2.0 * s - 3.0, s + 0.5])
        },
        DVector::zeros(2),
    );
    let report = solve_trf(&problem, &SolveOptions::default()).unwrap();
    for value in &report.x {
        assert!((value - 13.0 / 24.0).abs() < 1e-7, "{value}");
    }
    // The cost is quadratic in the forward-difference error of the step.
    let residuals = [1.0 / 12.0, -5.0 / 6.0, 19.0 / 12.0];
    let expected = 0.5 * residuals.iter().map(|r| r * r).sum::<f64>();
    assert!((report.cost - expected).abs() < 1e-13, "{}", report.cost);
    assert!(report.iterations <= scipy_solve(&problem).iterations);
}
