//! Input-validation coverage for the public API. These assert that malformed
//! input produces a typed [`TrfError`] instead of a panic, an out-of-bounds
//! index, or a silent NaN/Inf result. The native solves here use the pure-Rust
//! `nalgebra` SVD seam (see `tests/support/nalgebra_svd.rs`); they are not
//! bit-exact checks.

#[path = "support/nalgebra_svd.rs"]
mod nalgebra_svd;

use nalgebra_svd::NalgebraSvd;
use trust_region_least_squares::batch::{solve_drop_one, solve_drop_one_serial, solve_perturbed};
use trust_region_least_squares::loss::{scale_for_robust_loss, Loss, LossError, LossFunction, Rho};
use trust_region_least_squares::model::{solve_model, ResidualModel};
use trust_region_least_squares::trf::{
    compute_grad, compute_jac_scale, evaluate_quadratic, jacobian_2point, solve_lsq_trust_region,
    trf_no_bounds, trf_no_bounds_with_options, trf_solve, BackendError, HostNumerics, JacobianFn,
    JacobianLayout, OutOfRange, ResidualFn, TrfError, TrfOptions, TrustRegionSubproblem, XScale,
};
use trust_region_least_squares::NetlibNumerics;

#[test]
fn gradient_cancellation_survives_overflow() {
    let j = [f64::MAX, f64::MAX, 1.0];
    let f = [2.0, -2.0, f64::from_bits(1)];
    assert_eq!(
        compute_grad(&j[..2], &f[..2], 2, 1).unwrap()[0].to_bits(),
        0
    );
    assert_eq!(compute_grad(&j, &f, 3, 1).unwrap()[0].to_bits(), 1);
    assert!(compute_grad(&j[..1], &f[..1], 1, 1).is_err());
}

#[test]
fn robust_loss_validates_scale_and_recovers_large_cost_and_weights() {
    let host = NetlibNumerics;
    for scale in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let huber = LossFunction::new(Loss::Huber, scale);
        assert!(huber.cost_only_with(&[1.0], &host).is_err());
        assert!(huber.evaluate_with(&[1.0], &host).is_err());
    }
    let huber = LossFunction::new(Loss::Huber, 1.0);
    assert!(huber.cost_only_with(&[f64::NAN], &host).is_err());
    let large = libm::scalbn(1.0, 600);
    // Huber's cost is 2^600 - 1/2, whose nearest binary64 is 2^600.
    assert_eq!(
        huber.cost_only_with(&[large], &host).unwrap().to_bits(),
        large.to_bits()
    );
    let tiny_scale = LossFunction::new(Loss::Huber, libm::scalbn(1.0, -600));
    assert_eq!(
        tiny_scale
            .cost_only_with(&[large], &host)
            .unwrap()
            .to_bits(),
        1.0_f64.to_bits()
    );

    let mut fun = |_: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(large);
    };
    let mut jac = |_: &[f64], _: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(1.0);
    };
    let options = TrfOptions {
        loss: Loss::Huber,
        max_nfev: Some(1),
        ..TrfOptions::default()
    };
    let result = trf_solve(&mut fun, &mut jac, &[0.0], &options).unwrap();
    assert_eq!(result.cost.to_bits(), large.to_bits());
    assert_eq!(result.grad[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(result.jac[0].to_bits(), f64::EPSILON.sqrt().to_bits());
}

#[test]
fn converged_jacobian_scaling_ignores_non_finite_trust_radius() {
    // The column norm of [MAX, MAX] overflows, so x0 * scale_inv is 0 * inf.
    // The zero initial gradient meets gtol before the radius is used. SciPy
    // 1.18.0 returns status 1 at x = 0 with one evaluation of each function.
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend([f64::MAX * x[0]; 2]);
    };
    let mut jac = |_: &[f64], _: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend([f64::MAX; 2]);
    };
    let options = TrfOptions {
        x_scale: XScale::Jac,
        ..TrfOptions::default()
    };
    let result = trf_solve(&mut fun, &mut jac, &[0.0], &options).unwrap();
    assert_eq!(result.status, 1);
    assert_eq!(result.x[0].to_bits(), 0);
    assert_eq!((result.nfev, result.njev), (1, 1));
    assert_eq!(result.cost.to_bits(), 0);
}

/// Constant residuals whose cost exceeds the binary64 range with every row.
struct OverflowedCost;

impl ResidualModel for OverflowedCost {
    fn residual(&self, _: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend_from_slice(&[libm::scalbn(1.0, 600); 2]);
    }
}

#[test]
fn a_cost_beyond_the_range_is_an_error_of_every_entry_point() {
    let options = TrfOptions::default();
    let mut fun = |x: &[f64], out: &mut Vec<f64>| OverflowedCost.residual(x, out);
    let mut jac = |_: &[f64], _: &[f64], out: &mut Vec<f64>| *out = vec![0.0; 2];
    let mut errors = vec![
        solve_model(&OverflowedCost, &[0.0], &options).unwrap_err(),
        solve_drop_one(&OverflowedCost, &[0.0], &options).unwrap_err(),
        solve_drop_one_serial(&OverflowedCost, &[0.0], &options).unwrap_err(),
        solve_perturbed(&OverflowedCost, &[0.0], &[], &options).unwrap_err(),
        trf_solve(&mut fun, &mut jac, &[0.0], &options).unwrap_err(),
        trf_no_bounds(&mut fun, &mut jac, &[0.0], &NetlibNumerics, &options).unwrap_err(),
    ];
    let huber = TrfOptions {
        loss: Loss::Huber,
        f_scale: libm::scalbn(1.0, 500),
        ..TrfOptions::default()
    };
    errors.push(trf_solve(&mut fun, &mut jac, &[0.0], &huber).unwrap_err());
    for error in errors {
        assert_eq!(error.out_of_range(), Some(OutOfRange::InitialCost));
    }
}

#[test]
fn a_start_with_a_cost_beyond_the_range_can_still_reach_the_minimum() {
    // The squares of the first residuals overflow, those near x = 3 do not.
    let fit = trf_solve(
        &mut |x: &[f64], out: &mut Vec<f64>| {
            *out = vec![1e200 * (x[0] - 3.0), 2e200 * (x[0] - 3.0), 0.5];
        },
        &mut |_: &[f64], _: &[f64], out: &mut Vec<f64>| *out = vec![1e200, 2e200, 0.0],
        &[1.0],
        &TrfOptions::default(),
    )
    .unwrap();
    assert_eq!((fit.x[0], fit.cost), (3.0, 0.125));
}

/// A small well-posed `m=3`, `n=2` linear residual, used as the happy-path
/// substrate that several validation cases perturb.
fn linear_residual(x: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.push(x[0] - 1.0);
    out.push(x[1] - 2.0);
    out.push(x[0] + x[1] - 3.0);
}

fn linear_jac(x: &[f64], f0: &[f64], out: &mut Vec<f64>) {
    let mut scratch = Vec::new();
    jacobian_2point(&mut linear_residual, x, f0, out, &mut scratch).expect("jacobian");
}

fn solve_with(
    fun: &mut ResidualFn<'_>,
    jac: &mut JacobianFn<'_>,
    x0: &[f64],
    options: &TrfOptions,
) -> Result<trust_region_least_squares::trf::TrfResult, TrfError> {
    trf_no_bounds(fun, jac, x0, &NalgebraSvd, options)
}

#[test]
fn happy_path_native_solve_converges() {
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    let result =
        solve_with(&mut fun, &mut jac, &[0.0, 0.0], &TrfOptions::default()).expect("native solve");
    assert!(result.success(), "status was {}", result.status);
    // x -> [1, 2] for this consistent system.
    assert!((result.x[0] - 1.0).abs() < 1e-6, "x0 = {}", result.x[0]);
    assert!((result.x[1] - 2.0).abs() < 1e-6, "x1 = {}", result.x[1]);
}

#[test]
fn empty_parameters_error() {
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    let err = solve_with(&mut fun, &mut jac, &[], &TrfOptions::default()).unwrap_err();
    assert!(matches!(err, TrfError::EmptyParameters), "{err:?}");
}

#[test]
fn non_finite_parameters_error() {
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = solve_with(&mut fun, &mut jac, &[bad, 0.0], &TrfOptions::default()).unwrap_err();
        assert!(matches!(err, TrfError::NonFiniteParameters), "{err:?}");
    }
}

#[test]
fn empty_residual_error() {
    let mut fun = |_x: &[f64], out: &mut Vec<f64>| out.clear();
    let mut jac = linear_jac;
    let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &TrfOptions::default()).unwrap_err();
    assert!(matches!(err, TrfError::EmptyResidual), "{err:?}");
}

#[test]
fn non_finite_initial_residual_error() {
    let mut fun = |_x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend_from_slice(&[0.0, f64::NAN, 0.0]);
    };
    let mut jac = linear_jac;
    let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &TrfOptions::default()).unwrap_err();
    assert!(matches!(err, TrfError::NonFiniteInitialResidual), "{err:?}");
}

#[test]
fn invalid_jacobian_length_with_fewer_residuals_than_parameters() {
    // m = 2 residuals, n = 3 parameters.
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(x[0] - 1.0);
        out.push(x[1] + x[2]);
    };
    let mut jac = |_x: &[f64], _f0: &[f64], out: &mut Vec<f64>| out.clear();
    let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0, 0.0], &TrfOptions::default()).unwrap_err();
    assert!(
        matches!(
            err,
            TrfError::InvalidJacobianLength {
                expected: 6,
                got: 0
            }
        ),
        "{err:?}"
    );
}

#[test]
fn invalid_f_scale_for_robust_loss_error() {
    let mut jac = linear_jac;
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut fun = linear_residual;
        let options = TrfOptions {
            loss: Loss::SoftL1,
            f_scale: bad,
            ..TrfOptions::default()
        };
        let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &options).unwrap_err();
        assert!(
            matches!(err, TrfError::InvalidFScale { f_scale } if f_scale.to_bits() == bad.to_bits()),
            "expected InvalidFScale for {bad:?}, got {err:?}"
        );
    }
}

#[test]
fn zero_f_scale_with_linear_loss_is_accepted() {
    // SciPy ignores `f_scale` for the linear loss; so do we (no error).
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    let options = TrfOptions {
        loss: Loss::Linear,
        f_scale: 0.0,
        ..TrfOptions::default()
    };
    let result = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &options).expect("solve");
    assert!(result.success());
}

#[test]
fn invalid_jacobian_length_error() {
    let mut fun = linear_residual;
    // n=2, m=3 -> expected 6; return 5.
    let mut jac = |_x: &[f64], _f0: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend_from_slice(&[0.0; 5]);
    };
    let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &TrfOptions::default()).unwrap_err();
    assert!(
        matches!(
            err,
            TrfError::InvalidJacobianLength {
                expected: 6,
                got: 5
            }
        ),
        "{err:?}"
    );
}

#[test]
fn trial_residual_length_change_error() {
    // Correct length on the initial evaluation, wrong length on the trial step.
    let mut fun_calls = 0usize;
    let mut fun = move |x: &[f64], out: &mut Vec<f64>| {
        fun_calls += 1;
        out.clear();
        if fun_calls >= 2 {
            out.extend_from_slice(&[0.0, 0.0]); // length 2, not 3
        } else {
            out.push(x[0] - 1.0);
            out.push(x[1] - 2.0);
            out.push(x[0] + x[1] - 3.0);
        }
    };
    // Independent, always-correct Jacobian so the failure is isolated to the
    // trust-region trial evaluation, not the finite-difference step.
    let mut jac = linear_jac;
    let err = solve_with(&mut fun, &mut jac, &[5.0, -4.0], &TrfOptions::default()).unwrap_err();
    assert!(
        matches!(
            err,
            TrfError::InvalidResidualLength {
                expected: 3,
                got: 2
            }
        ),
        "{err:?}"
    );
}

#[test]
fn x_scale_wrong_length_error() {
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    let options = TrfOptions {
        x_scale: XScale::Values(vec![1.0]),
        ..TrfOptions::default()
    };
    let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &options).unwrap_err();
    assert!(
        matches!(
            err,
            TrfError::InvalidXScaleLength {
                expected: 2,
                got: 1
            }
        ),
        "{err:?}"
    );
}

#[test]
fn x_scale_non_positive_value_error() {
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    for (bad, idx) in [(0.0, 1usize), (-2.0, 1), (f64::NAN, 1)] {
        let options = TrfOptions {
            x_scale: XScale::Values(vec![1.0, bad]),
            ..TrfOptions::default()
        };
        let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &options).unwrap_err();
        assert!(
            matches!(err, TrfError::InvalidXScaleValue { index, value }
                if index == idx && value.to_bits() == bad.to_bits()),
            "expected InvalidXScaleValue for {bad:?}, got {err:?}"
        );
    }
}

// --- Public helper validation -------------------------------------------------

#[test]
fn compute_grad_validates_lengths() {
    // jac too short: expected m*n = 6.
    assert!(matches!(
        compute_grad(&[0.0; 5], &[0.0; 3], 3, 2),
        Err(TrfError::InvalidSliceLength {
            what: "jac",
            expected: 6,
            got: 5
        })
    ));
    // f wrong length: expected m = 3.
    assert!(matches!(
        compute_grad(&[0.0; 6], &[0.0; 2], 3, 2),
        Err(TrfError::InvalidSliceLength {
            what: "f",
            expected: 3,
            got: 2
        })
    ));
    // valid.
    assert!(compute_grad(&[0.0; 6], &[0.0; 3], 3, 2).is_ok());
}

#[test]
fn compute_grad_overflow_error() {
    assert!(matches!(
        compute_grad(&[], &[], usize::MAX, 2),
        Err(TrfError::SizeOverflow { .. })
    ));
}

#[test]
fn compute_jac_scale_validates_lengths() {
    assert!(matches!(
        compute_jac_scale(&[0.0; 5], 3, 2, None),
        Err(TrfError::InvalidSliceLength { what: "jac", .. })
    ));
    assert!(matches!(
        compute_jac_scale(&[0.0; 6], 3, 2, Some(&[1.0])),
        Err(TrfError::InvalidSliceLength {
            what: "scale_inv_old",
            expected: 2,
            got: 1
        })
    ));
    assert!(compute_jac_scale(&[1.0; 6], 3, 2, None).is_ok());
}

#[test]
fn evaluate_quadratic_validates_lengths() {
    assert!(matches!(
        evaluate_quadratic(&[0.0; 5], &[0.0; 2], &[0.0; 2], 3, 2),
        Err(TrfError::InvalidSliceLength { what: "jac", .. })
    ));
    assert!(matches!(
        evaluate_quadratic(&[0.0; 6], &[0.0; 1], &[0.0; 2], 3, 2),
        Err(TrfError::InvalidSliceLength { what: "g", .. })
    ));
    assert!(matches!(
        evaluate_quadratic(&[0.0; 6], &[0.0; 2], &[0.0; 1], 3, 2),
        Err(TrfError::InvalidSliceLength { what: "step", .. })
    ));
    assert!(evaluate_quadratic(&[0.0; 6], &[0.0; 2], &[0.0; 2], 3, 2).is_ok());
}

#[test]
fn solve_lsq_trust_region_validates_inputs() {
    assert!(matches!(
        solve_lsq_trust_region(0, 0, &[], &[], &[], 1.0, 0.0),
        Err(TrfError::EmptyParameters)
    ));
    // n = 2 requires uf.len()=2, s.len()=2, vt.len()=4.
    assert!(matches!(
        solve_lsq_trust_region(2, 3, &[1.0], &[1.0, 1.0], &[1.0; 4], 1.0, 0.0),
        Err(TrfError::InvalidSliceLength { what: "uf", .. })
    ));
    assert!(matches!(
        solve_lsq_trust_region(2, 3, &[1.0, 1.0], &[1.0, 1.0], &[1.0; 3], 1.0, 0.0),
        Err(TrfError::InvalidSliceLength { what: "vt", .. })
    ));
    // Well-formed (identity-ish) inputs solve without panicking.
    assert!(solve_lsq_trust_region(
        2,
        2,
        &[1.0, 1.0],
        &[2.0, 1.0],
        &[1.0, 0.0, 0.0, 1.0],
        10.0,
        0.0
    )
    .is_ok());
}

#[test]
fn jacobian_2point_validates_residual_length() {
    let x0 = [0.0, 0.0];
    let f0 = [0.0, 0.0, 0.0];
    let mut jac = Vec::new();
    let mut scratch = Vec::new();
    // Closure writes 2 values; f0 says m = 3.
    let mut bad = |_x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend_from_slice(&[1.0, 2.0]);
    };
    let err = jacobian_2point(&mut bad, &x0, &f0, &mut jac, &mut scratch).unwrap_err();
    assert!(
        matches!(
            err,
            TrfError::InvalidResidualLength {
                expected: 3,
                got: 2
            }
        ),
        "{err:?}"
    );
}

#[test]
fn zero_max_nfev_is_rejected() {
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    let options = TrfOptions {
        max_nfev: Some(0),
        ..TrfOptions::default()
    };
    let err = solve_with(&mut fun, &mut jac, &[0.0, 0.0], &options).unwrap_err();
    assert!(matches!(err, TrfError::InvalidMaxNfev), "{err:?}");
}

/// A backend that delegates the SVD to `nalgebra` but returns a wrong-length
/// exponent-3 power result, proving the unified hook is validated before use.
struct BadPower;
impl HostNumerics for BadPower {
    fn svd(
        &self,
        a: &[f64],
        m: usize,
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), BackendError> {
        NalgebraSvd.svd(a, m, n)
    }
    fn power(&self, values: &[f64], exponent: f64) -> Result<Option<Vec<f64>>, BackendError> {
        assert_eq!(exponent, 3.0);
        Ok(Some(vec![0.0; values.len() + 1]))
    }
}

#[test]
fn bad_exponent_three_power_output_length_is_rejected() {
    // x0 far from the solution [1, 2] forces a step past the trust radius, so the
    // alpha search of SciPy's method runs and the power hook is consulted with 3.0.
    let mut fun = linear_residual;
    let mut jac = linear_jac;
    let err = trf_no_bounds_with_options(
        &mut fun as &mut ResidualFn<'_>,
        &mut jac as &mut JacobianFn<'_>,
        &[0.0, 0.0],
        &BadPower,
        &TrfOptions::default().with_subproblem(TrustRegionSubproblem::SciPy),
        JacobianLayout::RowMajor,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TrfError::InvalidSliceLength {
            what: "host power result",
            ..
        }
    ));
}

#[test]
fn scale_for_robust_loss_validates_lengths() {
    // m = f.len() = 2, n = 2 -> jac must be length 4 and rho1/rho2 length 2.
    let rho_ok = Rho {
        rho0: vec![0.0; 2],
        rho1: vec![1.0; 2],
        rho2: vec![0.0; 2],
    };
    // rho1 too short.
    let mut jac = vec![1.0; 4];
    let mut f = vec![1.0; 2];
    let rho_bad = Rho {
        rho0: vec![0.0; 2],
        rho1: vec![1.0; 1],
        rho2: vec![0.0; 2],
    };
    assert!(matches!(
        scale_for_robust_loss(&mut jac, &mut f, &rho_bad, 2),
        Err(LossError::LengthMismatch { what: "rho1", .. })
    ));
    // jac wrong length.
    let mut jac = vec![1.0; 3];
    let mut f = vec![1.0; 2];
    assert!(matches!(
        scale_for_robust_loss(&mut jac, &mut f, &rho_ok, 2),
        Err(LossError::LengthMismatch {
            what: "jac",
            expected: 4,
            got: 3
        })
    ));
    // valid.
    let mut jac = vec![1.0; 4];
    let mut f = vec![1.0; 2];
    assert!(scale_for_robust_loss(&mut jac, &mut f, &rho_ok, 2).is_ok());
}

#[test]
fn error_display_is_nonempty() {
    // Smoke-test the Display impl so the error type is usable with `?`/anyhow.
    let err = TrfError::InsufficientRows { m: 1, n: 2 };
    let text = format!("{err}");
    assert!(text.contains("m < n"), "{text}");
    let _: &dyn std::error::Error = &err;
}
