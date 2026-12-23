//! Tests for the Moré (1977) / MINPACK `lmpar` trust-region subproblem option,
//! SciPy-compatible `diff_step`, and `x_scale`-scaled two-point finite
//! differences, alongside bit-exact checks proving the defaults did not change.

use trust_region_least_squares::model::{solve_model, solve_model_with_options, ResidualModel};
use trust_region_least_squares::numdiff::{
    approx_derivative_2point_with_diff_step, approx_derivative_2point_with_x_scale,
    compute_absolute_step_2point, compute_absolute_step_2point_with_diff_step,
    compute_absolute_step_2point_with_x_scale,
};
use trust_region_least_squares::trf::{
    evaluate_quadratic, jacobian_2point, jacobian_2point_with_step, jacobian_2point_with_x_scale,
    solve_lsq_trust_region, solve_lsq_trust_region_lmpar, trf_solve, trf_solve_2point,
    trf_solve_with_options, DiffStep, FiniteDiffScaling, JacobianFn, OutOfRange, ResidualFn,
    TrfError, TrfOptions, TrfSolveOptions, TrustRegionSubproblem, XScale,
};

#[test]
fn rank_deficient_subproblem_default_keeps_scipy_bits_and_lmpar_finds_min_norm_step() {
    let uf = [-1e-3, 0.0];
    let s = [1.0, 0.0];
    let vt = [1.0, 0.0, 0.0, 1.0];
    let delta = 1.0;

    // SciPy 1.18.1 `solve_lsq_trust_region` bit for bit:
    // skips the feasible minimum-norm step, rescales onto delta = 1, and returns
    // an unchecked negative damping parameter.
    let (p_default, alpha_default) =
        solve_lsq_trust_region(2, 2, &uf, &s, &vt, delta, 0.0).expect("default subproblem");
    assert_eq!(p_default[0].to_bits(), 0x3ff0_0000_0000_0000_u64);
    assert_eq!(p_default[1].to_bits(), 0x8000_0000_0000_0000_u64);
    assert_eq!(alpha_default.to_bits(), 0xbfeff7ced9168733_u64);
    assert!(alpha_default < 0.0);

    let j = [1.0, 0.0, 0.0, 0.0];
    let g = [-1e-3, 0.0];
    let q_default = evaluate_quadratic(&j, &g, &p_default, 2, 2).expect("q_default");
    assert!(q_default > 0.49, "default step worsens model: {q_default}");

    // Moré (1977) / MINPACK `lmpar` tests the feasible minimum-norm step first.
    let (p_lmpar, alpha_lmpar) =
        solve_lsq_trust_region_lmpar(2, 2, &uf, &s, &vt, delta, 0.0).expect("lmpar subproblem");
    assert_eq!(alpha_lmpar.to_bits(), 0x0000_0000_0000_0000_u64);
    assert_eq!(p_lmpar[0].to_bits(), 1e-3_f64.to_bits());
    assert_eq!(p_lmpar[1], 0.0);
    let q_lmpar = evaluate_quadratic(&j, &g, &p_lmpar, 2, 2).expect("q_lmpar");
    assert!((q_lmpar - (-5e-7)).abs() <= 1e-22, "q_lmpar={q_lmpar}");
}

#[test]
fn rank_deficient_trf_solve_lmpar_converges_in_one_step() {
    struct RankDeficientLinear;
    impl ResidualModel for RankDeficientLinear {
        fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
            out.clear();
            out.push(x[0] - 1e-3);
            out.push(0.0);
        }
        fn jacobian(&self, _x: &[f64], _f0: &[f64], out: &mut Vec<f64>) {
            out.clear();
            out.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }
    }

    let base_opts = TrfOptions {
        max_nfev: Some(10),
        ..TrfOptions::default()
    };

    let default_res = solve_model(&RankDeficientLinear, &[0.0, 0.0], &base_opts).expect("default");
    let default_via_opts = solve_model_with_options(
        &RankDeficientLinear,
        &[0.0, 0.0],
        &TrfSolveOptions::from_trf(base_opts.clone()),
    )
    .expect("default via options");
    assert_eq!(default_res, default_via_opts);

    // SciPy's method fails to accept the boundary step until delta contracts
    // across several trials.
    let scipy_opts = base_opts
        .clone()
        .with_subproblem(TrustRegionSubproblem::SciPy);
    let scipy_res =
        solve_model_with_options(&RankDeficientLinear, &[0.0, 0.0], &scipy_opts).expect("scipy");
    assert!(
        scipy_res.nfev > 2,
        "SciPy path wastes evaluations contracting delta: nfev={}",
        scipy_res.nfev
    );

    // MinpackLmpar reaches the exact minimum-norm solution in a single step.
    let lmpar_opts = base_opts.with_subproblem(TrustRegionSubproblem::MinpackLmpar);
    let lmpar_res =
        solve_model_with_options(&RankDeficientLinear, &[0.0, 0.0], &lmpar_opts).expect("lmpar");
    assert_eq!(lmpar_res, default_res);
    assert!(lmpar_res.success());
    assert_eq!(lmpar_res.nfev, 2);
    assert_eq!(lmpar_res.njev, 2);
    assert_eq!(lmpar_res.x[0].to_bits(), 1e-3_f64.to_bits());
    assert_eq!(lmpar_res.x[1], 0.0);
    assert_eq!(lmpar_res.cost, 0.0);
}

#[test]
fn near_boundary_full_rank_subproblem_keeps_scipy_bits_and_lmpar_matches_mpmath() {
    let uf = [100.0, 1.0];
    let s = [100.0, 1.0];
    let vt = [1.0, 0.0, 0.0, 1.0];
    let delta = 2.0_f64.sqrt() * (1.0 - 1e-8);

    // SciPy 1.18.1 bit for bit, including negative alpha.
    let (p_default, alpha_default) =
        solve_lsq_trust_region(2, 2, &uf, &s, &vt, delta, 0.0).expect("default subproblem");
    assert_eq!(p_default[0].to_bits(), 0xbfefffd88df67289_u64);
    assert_eq!(p_default[1].to_bits(), 0xbff00013b38e19f8_u64);
    assert_eq!(alpha_default.to_bits(), 0xbf03b6b25b93b200_u64);
    assert!(alpha_default < 0.0);

    // 50-digit mpmath solution of ||p(alpha)||_2 = delta:
    //   alpha* = 1.999800064937307961420233e-8
    //   p*     = [-0.9999999999980001999350667, -0.9999999800019997505469424]
    // Sensitivity at alpha*: |phi'(alpha*)| = 1/sqrt(2) * (1 + 1e-8) ~ 0.7071,
    // |dp_0/dalpha| = 1e-4, |dp_1/dalpha| = 1.0.
    // Because Moré's lower bound parl = 1.999800034952303e-8 already lies
    // within 3.0e-16 of alpha*, |phi(parl)| ~ 2.1e-16 << 0.01 * delta, so
    // `lmpar` achieves |alpha - alpha*| <= 1e-14 and |p_i - p*_i| <= 1e-14.
    let alpha_mp = 1.999_800_064_937_308e-8_f64;
    let p_mp = [-0.999_999_999_998_000_2_f64, -0.999_999_980_001_999_8_f64];

    let (p_lmpar, alpha_lmpar) =
        solve_lsq_trust_region_lmpar(2, 2, &uf, &s, &vt, delta, 0.0).expect("lmpar subproblem");
    assert!(alpha_lmpar > 0.0, "alpha must be positive: {alpha_lmpar}");
    assert!(
        (alpha_lmpar - alpha_mp).abs() <= 1e-14,
        "alpha={alpha_lmpar:.17e} vs mpmath={alpha_mp:.17e}"
    );
    for i in 0..2 {
        assert!(
            (p_lmpar[i] - p_mp[i]).abs() <= 1e-14,
            "p[{i}]={:.17e} vs mpmath={:.17e}",
            p_lmpar[i],
            p_mp[i]
        );
    }
    let p_norm = libm::hypot(p_lmpar[0], p_lmpar[1]);
    assert!(
        (p_norm - delta).abs() <= 4.0 * f64::EPSILON * delta,
        "||p||={p_norm:.17e} vs delta={delta:.17e}"
    );
}

#[test]
fn lmpar_handles_underdetermined_zero_jacobian_and_zero_gradient() {
    // Underdetermined feasible step (m = 1 < n = 3).
    let (p, alpha) =
        solve_lsq_trust_region_lmpar(3, 1, &[-0.25], &[2.0], &[1.0, 0.0, 0.0], 1.0, 0.0)
            .expect("underdetermined feasible");
    assert_eq!(alpha, 0.0);
    assert_eq!(p[0], 0.125);
    assert_eq!(p[1], 0.0);
    assert_eq!(p[2], 0.0);

    // Underdetermined boundary step (m = 1 < n = 3): exact alpha = 9, p = [1, 0, 0].
    let (p, alpha) =
        solve_lsq_trust_region_lmpar(3, 1, &[-10.0], &[1.0], &[1.0, 0.0, 0.0], 1.0, 0.0)
            .expect("underdetermined boundary");
    assert!((alpha - 9.0).abs() <= 0.1, "alpha={alpha}");
    assert!((p[0] - 1.0).abs() <= 0.01 && p[0] <= 1.0 + 4.0 * f64::EPSILON);
    assert_eq!(p[1], 0.0);
    assert_eq!(p[2], 0.0);

    // Zero Jacobian returns zero step with zero damping.
    let (p, alpha) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[5.0, -3.0],
        &[0.0, 0.0],
        &[1.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    )
    .expect("zero jacobian");
    assert_eq!(p, vec![0.0, 0.0]);
    assert_eq!(alpha, 0.0);

    // Zero gradient on a rank-deficient Jacobian returns zero step with zero damping.
    let (p, alpha) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[0.0, 5.0],
        &[1.0, 0.0],
        &[1.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    )
    .expect("zero gradient");
    assert_eq!(p[0], 0.0);
    assert_eq!(p[1], 0.0);
    assert_eq!(alpha, 0.0);
}

#[test]
fn diff_step_in_trf_solve_matches_scipy_bits() {
    // SciPy 1.18.1 `least_squares(lambda x: [x[0]**2 - 2.0], [1.5], jac='2-point', gtol=1e-10, diff_step=[1e-4])`:
    //   x    = 0x3ff6a09e667f3be6
    //   cost = 0x3a24400000000000
    //   fun  = 0x3d12000000000000
    //   jac  = 0x4006a0e88bc00965
    //   grad = 0x3d2975059d380a92
    //   nfev = 5, njev = 5, status = 1
    // Default (`gtol=1e-10`, `diff_step=None`):
    //   x    = 0x3ff6a09e667f5828
    //   cost = 0x3b29208a90000000
    struct SqrtTwo;
    impl ResidualModel for SqrtTwo {
        fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
            out.clear();
            out.push(x[0] * x[0] - 2.0);
        }
    }

    let default_res = solve_model(&SqrtTwo, &[1.5], &TrfOptions::default()).expect("default");
    assert_eq!(default_res.x[0].to_bits(), 0x3ff6a09e667f5828_u64);
    assert_eq!(default_res.cost.to_bits(), 0x3b29208a90000000_u64);
    assert_eq!(
        (default_res.nfev, default_res.njev, default_res.status),
        (4, 4, 1)
    );

    let opts = TrfOptions::default().with_diff_step(DiffStep::PerParameter(vec![1e-4]));
    let diff_res = solve_model_with_options(&SqrtTwo, &[1.5], &opts).expect("diff_step model");
    assert_eq!(diff_res.x[0].to_bits(), 0x3ff6a09e667f3be6_u64);
    assert_eq!(diff_res.cost.to_bits(), 0x3a24400000000000_u64);
    assert_eq!(diff_res.fun[0].to_bits(), 0x3d12000000000000_u64);
    assert_eq!(diff_res.jac[0].to_bits(), 0x4006a0e88bc00965_u64);
    assert_eq!(diff_res.grad[0].to_bits(), 0x3d2975059d380a92_u64);
    assert_eq!((diff_res.nfev, diff_res.njev, diff_res.status), (5, 5, 1));

    // Scalar form produces the exact same bits.
    let scalar_opts = TrfOptions::default().with_diff_step(DiffStep::Scalar(1e-4));
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(x[0] * x[0] - 2.0);
    };
    let scalar_res = trf_solve_2point(&mut fun, &[1.5], &scalar_opts).expect("scalar 2point");
    assert_eq!(scalar_res, diff_res);
}

#[test]
fn x_scale_finite_difference_option_resolves_small_scale_sin_problem() {
    struct HighFreqSin;
    impl ResidualModel for HighFreqSin {
        fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
            out.clear();
            out.push(libm::sin(1e9 * x[0]) - 0.5);
        }
    }

    let x0 = [0.0];
    let f0 = [-0.5];
    let scale = [1e-9];

    // Default ignores x_scale: step is sqrt(EPS) ≈ 1.49e-8 (~14.9 rad) and the
    // initial derivative is ~4.85e7 instead of 1e9.
    let default_h = compute_absolute_step_2point(&x0, &f0);
    assert_eq!(default_h[0].to_bits(), f64::EPSILON.sqrt().to_bits());
    let mut default_jac = Vec::new();
    let mut scratch = Vec::new();
    let mut fun = |x: &[f64], out: &mut Vec<f64>| HighFreqSin.residual(x, out);
    jacobian_2point(&mut fun, &x0, &f0, &mut default_jac, &mut scratch).expect("default jac");
    assert!(
        default_jac[0] < 1e8,
        "default 2-point derivative is corrupted by oversized step: {}",
        default_jac[0]
    );

    let default_opts = TrfOptions {
        x_scale: XScale::Values(scale.to_vec()),
        ..TrfOptions::default()
    };
    let default_res = solve_model(&HighFreqSin, &x0, &default_opts).expect("default solve");
    assert!(
        default_res.cost > 1e-2,
        "default solve stalls on corrupted Jacobian: cost={}",
        default_res.cost
    );

    // With FiniteDiffScaling::FromXScale, the initial step is sqrt(EPS) * 1e-9
    // (~1.49e-17), giving derivative 1e9 to within 1e-15 relative error.
    let scaled_h = compute_absolute_step_2point_with_x_scale(&DiffStep::Default, &scale, &x0, &f0)
        .expect("scaled step");
    assert_eq!(
        scaled_h[0].to_bits(),
        (f64::EPSILON.sqrt() * 1e-9).to_bits()
    );

    let scaled_ad =
        approx_derivative_2point_with_x_scale(&x0, &f0, &DiffStep::Default, &scale, |x, out| {
            HighFreqSin.residual(x, out)
        })
        .expect("scaled approx_derivative");
    assert!(
        (scaled_ad.jacobian[0] - 1e9).abs() <= 1e-6 * 1e9,
        "scaled derivative={}",
        scaled_ad.jacobian[0]
    );

    let scaled_opts = default_opts.with_diff_step_scaling(FiniteDiffScaling::FromXScale);
    let scaled_res =
        solve_model_with_options(&HighFreqSin, &x0, &scaled_opts).expect("scaled solve");
    assert!(scaled_res.success(), "status={}", scaled_res.status);
    // 50-digit mpmath root: asin(0.5) / 1e9 = pi / (6e9) = 5.235987755982988730771072e-10.
    // Derived bound: at x*, |f'(x*)| = 1e9 * sqrt(3)/2 ≈ 8.66e8, and with
    // ftol = xtol = 1e-8 and gtol = 1e-10, |f(x)| <= 1e-15 => |x - x*| <= 2e-24;
    // allowing for 2-point truncation O(1e-16) in the final step gives 1e-17.
    let expected_x = 5.235_987_755_982_989e-10_f64;
    assert!(
        (scaled_res.x[0] - expected_x).abs() <= 1e-17,
        "x={:.17e} vs expected={:.17e}",
        scaled_res.x[0],
        expected_x
    );
    assert!(scaled_res.cost < 1e-24, "cost={}", scaled_res.cost);
}

#[test]
fn x_scale_jac_with_from_x_scale_updates_step_dynamically() {
    // Two variables with 1e6 scale ratio: at iteration 0 unit scale is used;
    // XScale::Jac computes scale = [1, 1e-6], and subsequent finite-difference
    // evaluations use the live Jacobian scale.
    struct TwoScaleQuadratic;
    impl ResidualModel for TwoScaleQuadratic {
        fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
            out.clear();
            let a = x[0] - 2.0;
            let b = 1e6 * x[1] - 3.0;
            out.push(a + 0.01 * a * a);
            out.push(b + 0.01 * b * b);
        }
    }

    let opts = TrfOptions {
        x_scale: XScale::Jac,
        ..TrfOptions::default()
    }
    .with_diff_step_scaling(FiniteDiffScaling::FromXScale);

    let res = solve_model_with_options(&TwoScaleQuadratic, &[0.0, 0.0], &opts).expect("jac solve");
    assert!(res.success());
    assert!((res.x[0] - 2.0).abs() <= 1e-11, "x0={}", res.x[0]);
    assert!((res.x[1] - 3e-6).abs() <= 1e-17, "x1={}", res.x[1]);
}

#[test]
fn new_options_validate_invalid_inputs_with_typed_errors() {
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(x[0] - 1.0);
    };
    let mut jac = Vec::new();
    let mut scratch = Vec::new();

    // Per-parameter diff_step length mismatch.
    let err = jacobian_2point_with_step(
        &mut fun,
        &[1.0],
        &[0.0],
        &DiffStep::PerParameter(vec![1e-6, 1e-6]),
        &mut jac,
        &mut scratch,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        TrfError::InvalidSliceLength {
            what: "diff_step",
            expected: 1,
            got: 2
        }
    ));

    // Non-finite diff_step rejected.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = jacobian_2point_with_step(
            &mut fun,
            &[1.0],
            &[0.0],
            &DiffStep::Scalar(bad),
            &mut jac,
            &mut scratch,
        )
        .unwrap_err();
        assert!(matches!(err, TrfError::Backend(_)), "{err:?}");
    }

    // Invalid x_scale rejected in jacobian_2point_with_x_scale.
    let err = jacobian_2point_with_x_scale(
        &mut fun,
        &[1.0],
        &[0.0],
        &DiffStep::Default,
        &[0.0],
        &mut jac,
        &mut scratch,
    )
    .unwrap_err();
    assert!(matches!(err, TrfError::InvalidXScaleValue { index: 0, .. }));

    // Invalid delta and negative singular values rejected in lmpar.
    assert!(solve_lsq_trust_region_lmpar(1, 1, &[1.0], &[1.0], &[1.0], 0.0, 0.0).is_err());
    assert!(solve_lsq_trust_region_lmpar(1, 1, &[1.0], &[1.0], &[1.0], -1.0, 0.0).is_err());
    assert!(solve_lsq_trust_region_lmpar(1, 1, &[1.0], &[-1.0], &[1.0], 1.0, 0.0).is_err());
    assert!(solve_lsq_trust_region_lmpar(1, 1, &[f64::NAN], &[1.0], &[1.0], 1.0, 0.0).is_err());

    // Default trf_solve_with_options matches trf_solve bit for bit.
    let mut f1 = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(x[0] - 1.0);
        out.push(x[1] - 2.0);
    };
    let mut j1 = |_x: &[f64], _f: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
    };
    let r_default = trf_solve(
        &mut f1 as &mut ResidualFn<'_>,
        &mut j1 as &mut JacobianFn<'_>,
        &[0.0, 0.0],
        &TrfOptions::default(),
    )
    .expect("default");
    let r_opts = trf_solve_with_options(
        &mut f1 as &mut ResidualFn<'_>,
        &mut j1 as &mut JacobianFn<'_>,
        &[0.0, 0.0],
        &TrfSolveOptions::default(),
    )
    .expect("with_options");
    assert_eq!(r_default, r_opts);
}

#[test]
fn lmpar_preserves_dominant_singular_components_when_hypot_would_overflow() {
    // 60-digit mpmath solutions for inputs where sqrt(s_i^2 + lam^2) exceeds f64::MAX:
    // Case A: uf = [1.79e308, 1.0e308], s = [1.79e308, 1.0e308], delta = 1.3
    //   lam* = 3.7239821629181512e307
    //   p*   = [-0.9585134488072833, -0.8782095242341474], ||p*|| = 1.3
    //   Across the MINPACK |phi| <= 0.01 * delta band (downscaled to delta when
    //   ||p|| > delta), max_i |p_i - p*_i| <= 4.89e-3.
    let (p_a, alpha_a) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[1.79e308, 1.0e308],
        &[1.79e308, 1.0e308],
        &[1.0, 0.0, 0.0, 1.0],
        1.3,
        0.0,
    )
    .expect("lmpar near f64::MAX case A");
    assert!(p_a.iter().all(|v| v.is_finite()), "p_a={p_a:?}");
    assert!(alpha_a.is_finite() && alpha_a >= 0.0, "alpha_a={alpha_a}");
    let p_a_mp = [-0.958_513_448_807_283_3_f64, -0.878_209_524_234_147_4_f64];
    for i in 0..2 {
        assert!(
            (p_a[i] - p_a_mp[i]).abs() <= 5e-3,
            "case A p[{i}]={:.17e} vs mpmath={:.17e}",
            p_a[i],
            p_a_mp[i]
        );
    }
    let norm_a = libm::hypot(p_a[0], p_a[1]);
    assert!(
        (0.99 * 1.3..=1.3 * (1.0 + 4.0 * f64::EPSILON)).contains(&norm_a),
        "case A ||p||={norm_a:.17e}"
    );

    // Case B: uf = [1.0e308, 1.0e308], s = [1.7e308, 0.5e308], delta = 0.7
    //   lam* = 8.463076828094466e307
    //   p*   = [-0.4714055521748696, -0.5174715503085230], ||p*|| = 0.7
    //   Across |phi| <= 0.01 * delta, max_i |p_i - p*_i| <= 2.82e-3.
    let (p_b, alpha_b) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[1.0e308, 1.0e308],
        &[1.7e308, 0.5e308],
        &[1.0, 0.0, 0.0, 1.0],
        0.7,
        0.0,
    )
    .expect("lmpar near f64::MAX case B");
    assert!(p_b.iter().all(|v| v.is_finite()), "p_b={p_b:?}");
    assert!(alpha_b.is_finite() && alpha_b >= 0.0, "alpha_b={alpha_b}");
    let p_b_mp = [-0.471_405_552_174_869_6_f64, -0.517_471_550_308_523_f64];
    for i in 0..2 {
        assert!(
            (p_b[i] - p_b_mp[i]).abs() <= 3e-3,
            "case B p[{i}]={:.17e} vs mpmath={:.17e}",
            p_b[i],
            p_b_mp[i]
        );
    }
    let norm_b = libm::hypot(p_b[0], p_b[1]);
    assert!(
        (0.99 * 0.7..=0.7 * (1.0 + 4.0 * f64::EPSILON)).contains(&norm_b),
        "case B ||p||={norm_b:.17e}"
    );
}

#[test]
fn lmpar_retains_active_small_singular_values_with_large_gradient() {
    // Direct subproblem: s[1] = 1e-8 <= EPS * 2 * 1e9, yet s[1] * uf[1] = -1.0
    // carries the entire gradient. Exact solution (and SciPy): p = [0, 1], alpha = 1.
    let (p, alpha) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[0.0, -1e8],
        &[1e9, 1e-8],
        &[1.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    )
    .expect("lmpar badly scaled full-rank");
    assert!(p[0].abs() <= 1e-15, "p[0]={}", p[0]);
    assert!((p[1] - 1.0).abs() <= 0.01, "p[1]={}", p[1]);
    assert!((alpha - 1.0).abs() <= 0.02, "alpha={alpha}");
    let q = evaluate_quadratic(&[1e9, 0.0, 0.0, 1e-8], &[0.0, -1.0], &p, 2, 2).expect("q");
    assert!(q <= -0.99, "expected descent q <= -0.99, got {q}");

    // Feasible untruncated small-singular-value step: exact minimizer p = [0, 0.01], alpha = 0.
    let (p_feas, alpha_feas) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[0.0, -1e-10],
        &[1e9, 1e-8],
        &[1.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    )
    .expect("lmpar feasible small singular value");
    assert_eq!(alpha_feas, 0.0);
    assert_eq!(p_feas[0], 0.0);
    assert!((p_feas[1] - 0.01).abs() <= 1e-15, "p_feas={p_feas:?}");

    // Rank-deficient SVD roundoff noise where the dropped component carries
    // negligible gradient relative to the active step still returns the clean
    // minimum-norm step.
    let (p_rd, alpha_rd) = solve_lsq_trust_region_lmpar(
        2,
        2,
        &[-1e-3, 1.0],
        &[2.0, 2e-16],
        &[1.0, 0.0, 0.0, 1.0],
        1.0,
        0.0,
    )
    .expect("lmpar rank-deficient noise");
    assert_eq!(alpha_rd, 0.0);
    assert!((p_rd[0] - 5e-4).abs() <= 1e-18, "p_rd={p_rd:?}");
    assert_eq!(p_rd[1], 0.0);

    // Full TRF solve on the badly scaled linear system must descend rather than
    // falsely terminating at x0 with status = 3.
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(1e9 * x[0]);
        out.push(1e-8 * x[1] - 1e8);
    };
    let mut jac = |_x: &[f64], _f: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend_from_slice(&[1e9, 0.0, 0.0, 1e-8]);
    };
    let opts = TrfOptions {
        max_nfev: Some(6),
        x_scale: XScale::Unit,
        ..TrfOptions::default()
    }
    .with_subproblem(TrustRegionSubproblem::MinpackLmpar);
    let res = trf_solve_with_options(&mut fun, &mut jac, &[0.0, 0.0], &opts)
        .expect("lmpar badly scaled trf");
    assert_ne!(
        res.status, 3,
        "must not falsely converge via xtol on zero step: {res:?}"
    );
    assert!(
        res.x[1] >= 1.0,
        "must descend along active x[1] direction: x={:?}",
        res.x
    );
    assert!(res.cost < 5e15, "cost must decrease: cost={}", res.cost);
}

#[test]
fn lmpar_clamps_overflowing_trust_radius_expansion_instead_of_false_xtol_convergence() {
    let mut fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(1e-155 * (x[0] - 5e307));
    };
    let mut jac = |_x: &[f64], _f: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(1e-155);
    };
    let opts = TrfOptions {
        x_scale: XScale::Unit,
        ..TrfOptions::default()
    }
    .with_subproblem(TrustRegionSubproblem::MinpackLmpar);

    let res = trf_solve_with_options(&mut fun, &mut jac, &[-1e308], &opts)
        .expect("large-scale linear solve");
    assert!(res.success(), "status={}", res.status);
    assert_eq!(
        res.status, 1,
        "must converge via gtol, not premature xtol: {res:?}"
    );
    assert!(
        (res.x[0] - 5e307).abs() <= 1e-12 * 5e307,
        "x={:.17e} vs 5e307",
        res.x[0]
    );
    assert_eq!(res.cost, 0.0, "cost={}", res.cost);

    // Also verify initial delta overflow (||x0||_2 > f64::MAX with finite x0)
    // clamps cleanly and does not trigger false xtol convergence across multi-step
    // descent.
    let mut fun2 = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(1e-155 * x[0] + 1e153);
        out.push(1e-155 * x[1] + 1e153);
    };
    let mut jac2 = |_x: &[f64], _f: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend_from_slice(&[1e-155, 0.0, 0.0, 1e-155]);
    };
    let res2 = trf_solve_with_options(&mut fun2, &mut jac2, &[1.5e308, 1.5e308], &opts)
        .expect("large initial norm multi-step solve");
    assert!(res2.success(), "status={}", res2.status);
    assert_eq!(res2.status, 1, "res2={res2:?}");
    assert!(
        res2.nfev >= 3,
        "expected multi-step descent: nfev={}",
        res2.nfev
    );
    assert!((res2.x[0] + 1e308).abs() <= 1e-12 * 1e308);
    assert!((res2.x[1] + 1e308).abs() <= 1e-12 * 1e308);
}

#[test]
fn fallible_finite_difference_apis_reject_non_finite_inputs_and_overflowing_steps() {
    let mut linear_fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(x[0] - 1.0);
    };
    let mut nan_fun = |_x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(f64::NAN);
    };
    let mut inf_fun = |_x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(f64::INFINITY);
    };
    let mut huge_fun = |_x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.push(1e308);
    };
    let mut jac = Vec::new();
    let mut scratch = Vec::new();

    // 1. Non-finite x0 rejected by all six new public fallible APIs.
    for bad_x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for ds in [&DiffStep::Default, &DiffStep::Scalar(1e-6)] {
            assert_eq!(
                compute_absolute_step_2point_with_diff_step(ds, &[bad_x], &[0.0]).unwrap_err(),
                TrfError::NonFiniteParameters
            );
            assert_eq!(
                compute_absolute_step_2point_with_x_scale(ds, &[1.0], &[bad_x], &[0.0])
                    .unwrap_err(),
                TrfError::NonFiniteParameters
            );
            assert_eq!(
                approx_derivative_2point_with_diff_step(&[bad_x], &[0.0], ds, |x, out| {
                    linear_fun(x, out)
                })
                .unwrap_err(),
                TrfError::NonFiniteParameters
            );
            assert_eq!(
                approx_derivative_2point_with_x_scale(&[bad_x], &[0.0], ds, &[1.0], |x, out| {
                    linear_fun(x, out)
                })
                .unwrap_err(),
                TrfError::NonFiniteParameters
            );
            assert_eq!(
                jacobian_2point_with_step(
                    &mut linear_fun,
                    &[bad_x],
                    &[0.0],
                    ds,
                    &mut jac,
                    &mut scratch,
                )
                .unwrap_err(),
                TrfError::NonFiniteParameters
            );
            assert_eq!(
                jacobian_2point_with_x_scale(
                    &mut linear_fun,
                    &[bad_x],
                    &[0.0],
                    ds,
                    &[1.0],
                    &mut jac,
                    &mut scratch,
                )
                .unwrap_err(),
                TrfError::NonFiniteParameters
            );
        }
    }

    // 2. Non-finite f0 rejected by all six APIs.
    for bad_f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for ds in [&DiffStep::Default, &DiffStep::Scalar(1e-6)] {
            assert_eq!(
                compute_absolute_step_2point_with_diff_step(ds, &[1.0], &[bad_f]).unwrap_err(),
                TrfError::NonFiniteInitialResidual
            );
            assert_eq!(
                compute_absolute_step_2point_with_x_scale(ds, &[1.0], &[1.0], &[bad_f])
                    .unwrap_err(),
                TrfError::NonFiniteInitialResidual
            );
            assert_eq!(
                approx_derivative_2point_with_diff_step(&[1.0], &[bad_f], ds, |x, out| {
                    linear_fun(x, out)
                })
                .unwrap_err(),
                TrfError::NonFiniteInitialResidual
            );
            assert_eq!(
                approx_derivative_2point_with_x_scale(&[1.0], &[bad_f], ds, &[1.0], |x, out| {
                    linear_fun(x, out)
                })
                .unwrap_err(),
                TrfError::NonFiniteInitialResidual
            );
            assert_eq!(
                jacobian_2point_with_step(
                    &mut linear_fun,
                    &[1.0],
                    &[bad_f],
                    ds,
                    &mut jac,
                    &mut scratch,
                )
                .unwrap_err(),
                TrfError::NonFiniteInitialResidual
            );
            assert_eq!(
                jacobian_2point_with_x_scale(
                    &mut linear_fun,
                    &[1.0],
                    &[bad_f],
                    ds,
                    &[1.0],
                    &mut jac,
                    &mut scratch,
                )
                .unwrap_err(),
                TrfError::NonFiniteInitialResidual
            );
        }
    }

    // 3. Overflowing diff_step or x0 + h on finite inputs rejected instead of
    // returning Inf steps or NaN Jacobians inside Ok.
    let overflow_cases = [
        (&[1e308][..], DiffStep::Scalar(1e308)),
        (&[f64::MAX][..], DiffStep::Default),
        (&[f64::MAX][..], DiffStep::Scalar(1e-6)),
    ];
    for (x_bad, ds) in &overflow_cases {
        assert!(
            matches!(
                compute_absolute_step_2point_with_diff_step(ds, x_bad, &[0.0]),
                Err(TrfError::Backend(_))
            ),
            "expected Err for x={x_bad:?} ds={ds:?}"
        );
        assert!(
            matches!(
                approx_derivative_2point_with_diff_step(x_bad, &[0.0], ds, |x, out| {
                    linear_fun(x, out)
                }),
                Err(TrfError::Backend(_))
            ),
            "expected Err for approx_derivative x={x_bad:?} ds={ds:?}"
        );
        assert!(
            matches!(
                jacobian_2point_with_step(
                    &mut linear_fun,
                    x_bad,
                    &[0.0],
                    ds,
                    &mut jac,
                    &mut scratch,
                ),
                Err(TrfError::Backend(_))
            ),
            "expected Err for jacobian_2point_with_step x={x_bad:?} ds={ds:?}"
        );
    }

    // `with_x_scale` flips the step inward at f64::MAX so x0 + h stays finite.
    let flipped =
        compute_absolute_step_2point_with_x_scale(&DiffStep::Default, &[1.0], &[f64::MAX], &[0.0])
            .expect("x_scale flips step at f64::MAX");
    assert!(flipped[0].is_finite() && flipped[0] < 0.0);
    assert!((f64::MAX + flipped[0]).is_finite());

    // 4. Non-finite callback residuals and overflowing Jacobian entries rejected.
    for ds in [&DiffStep::Default, &DiffStep::Scalar(1e-6)] {
        assert!(matches!(
            approx_derivative_2point_with_diff_step(&[1.0], &[0.0], ds, |x, out| nan_fun(x, out)),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            approx_derivative_2point_with_diff_step(&[1.0], &[0.0], ds, |x, out| inf_fun(x, out)),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            approx_derivative_2point_with_diff_step(&[1.0], &[-1e308], ds, |x, out| {
                huge_fun(x, out)
            }),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            approx_derivative_2point_with_x_scale(&[1.0], &[0.0], ds, &[1.0], |x, out| {
                nan_fun(x, out)
            }),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            approx_derivative_2point_with_x_scale(&[1.0], &[-1e308], ds, &[1.0], |x, out| {
                huge_fun(x, out)
            }),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            jacobian_2point_with_step(&mut nan_fun, &[1.0], &[0.0], ds, &mut jac, &mut scratch),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            jacobian_2point_with_step(&mut inf_fun, &[1.0], &[0.0], ds, &mut jac, &mut scratch),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            jacobian_2point_with_step(&mut huge_fun, &[1.0], &[-1e308], ds, &mut jac, &mut scratch),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            jacobian_2point_with_x_scale(
                &mut nan_fun,
                &[1.0],
                &[0.0],
                ds,
                &[1.0],
                &mut jac,
                &mut scratch,
            ),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            jacobian_2point_with_x_scale(
                &mut inf_fun,
                &[1.0],
                &[0.0],
                ds,
                &[1.0],
                &mut jac,
                &mut scratch,
            ),
            Err(TrfError::Backend(_))
        ));
        assert!(matches!(
            jacobian_2point_with_x_scale(
                &mut huge_fun,
                &[1.0],
                &[-1e308],
                ds,
                &[1.0],
                &mut jac,
                &mut scratch,
            ),
            Err(TrfError::Backend(_))
        ));
    }
}

#[test]
fn extended_solves_return_finite_numbers_or_an_error() {
    // The squares of the first residuals overflow, those of the last do not.
    let residuals = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend([1e200 * (x[0] - 3.0), 2e200 * (x[0] - 3.0), 0.5]);
    };
    let mut jac = |_: &[f64], _: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend([1e200, 2e200, 0.0]);
    };
    for subproblem in [
        TrustRegionSubproblem::SciPy,
        TrustRegionSubproblem::MinpackLmpar,
    ] {
        let options = TrfSolveOptions::from_trf(TrfOptions::default()).with_subproblem(subproblem);
        let (mut first, mut second) = (residuals, residuals);
        for fit in [
            trf_solve_2point(&mut first, &[1.0], &options).unwrap(),
            trf_solve_with_options(&mut second, &mut jac, &[1.0], &options).unwrap(),
        ] {
            assert_eq!(fit.x, [3.0]);
            assert_eq!(fit.cost, 0.125);
            assert_eq!(fit.fun, [0.0, 0.0, 0.5]);
            assert!(fit.success());
        }
    }

    // No parameters bring this cost into the range.
    let data = [1.0, 1.6, 7.721288507819286e230, 4.4];
    let mut model = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        let value = |i: usize| x[0] * libm::exp(x[1] * i as f64);
        out.extend(data.iter().enumerate().map(|(i, y)| value(i) - y));
    };
    let trf = TrfOptions {
        max_nfev: Some(50),
        ..TrfOptions::default()
    };
    let fit = trf_solve_2point(&mut model, &[1.0, 0.5], &TrfSolveOptions::from_trf(trf));
    assert!(matches!(fit, Err(TrfError::Backend(_))), "{fit:?}");
}

/// The minimum is at `minimum` in both parameters with a cost of zero.
fn distant_residuals(minimum: f64) -> impl FnMut(&[f64], &mut Vec<f64>) {
    move |x, out| {
        out.clear();
        out.extend([x[0] - minimum, x[1] - minimum, x[0] + x[1] - 2.0 * minimum]);
    }
}

#[test]
fn a_number_out_of_range_is_named_in_the_error() {
    let mut jac = |_: &[f64], _: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.extend([1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    };
    let mut refused = 0;
    for x0 in [[0.0, 0.0], [1e160, 0.0], [2e160, 3e160]] {
        let mut fits = vec![trf_solve(
            &mut distant_residuals(1e160),
            &mut jac,
            &x0,
            &TrfOptions::default(),
        )];
        for subproblem in [
            TrustRegionSubproblem::SciPy,
            TrustRegionSubproblem::MinpackLmpar,
        ] {
            let options =
                TrfSolveOptions::from_trf(TrfOptions::default()).with_subproblem(subproblem);
            let mut fun = distant_residuals(1e160);
            fits.push(trf_solve_with_options(&mut fun, &mut jac, &x0, &options));
            fits.push(trf_solve_2point(&mut fun, &x0, &options));
        }
        for fit in fits {
            match fit {
                Ok(fit) => assert_eq!((&fit.x[..], fit.cost), (&[1e160; 2][..], 0.0)),
                Err(error) => {
                    refused += 1;
                    assert_eq!(error.out_of_range(), Some(OutOfRange::InitialCost));
                    let text = error.to_string();
                    assert!(text.starts_with("the cost at the initial parameters is beyond"));
                }
            }
        }
    }
    assert!(refused >= 5, "{refused}");

    // The gradient alone is out of range.
    let error = trf_solve(
        &mut |x: &[f64], out: &mut Vec<f64>| *out = vec![1e150 * x[0]],
        &mut |_: &[f64], _: &[f64], out: &mut Vec<f64>| *out = vec![1e200],
        &[1.0],
        &TrfOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.out_of_range(), Some(OutOfRange::Gradient));

    // The cost is small, but not the square of the parameters. The second one
    // has no influence, for which SciPy's method takes no full step.
    let options = TrfOptions {
        gtol: 0.0,
        ..TrfOptions::default()
    };
    let solve = |subproblem| {
        trf_solve_with_options(
            &mut |x: &[f64], out: &mut Vec<f64>| *out = vec![1e-160 * (x[0] - 1e160) - 3.0, -2.0],
            &mut |_: &[f64], _: &[f64], out: &mut Vec<f64>| *out = vec![1e-160, 0.0, 0.0, 0.0],
            &[1e160, 1.0],
            &options.clone().with_subproblem(subproblem),
        )
    };
    let error = solve(TrustRegionSubproblem::SciPy).unwrap_err();
    assert_eq!(error.out_of_range(), Some(OutOfRange::ParameterNorm));
    let fit = solve(TrustRegionSubproblem::MinpackLmpar).unwrap();
    assert_eq!((&fit.x[..], fit.cost), (&[4e160, 1.0][..], 2.0));

    // The squares of the parameters are small, but not those of the parameters
    // divided by their scale. The least cost is 1, on x0 + x1 = 7.
    for scale in [[1e-160, 1e-160], [1e-155, 1.0]] {
        let options = TrfOptions {
            x_scale: XScale::Values(scale.to_vec()),
            ..TrfOptions::default()
        };
        let solve = |subproblem| {
            trf_solve_with_options(
                &mut |x: &[f64], out: &mut Vec<f64>| {
                    *out = vec![x[0] + x[1] - 6.0, x[0] + x[1] - 8.0];
                },
                &mut |_: &[f64], _: &[f64], out: &mut Vec<f64>| *out = vec![1.0; 4],
                &[1.0, 1.0],
                &options.clone().with_subproblem(subproblem),
            )
        };
        let error = solve(TrustRegionSubproblem::SciPy).unwrap_err();
        assert_eq!(error.out_of_range(), Some(OutOfRange::ParameterNorm));
        assert!(error.to_string().contains("divided by x_scale"));
        let fit = solve(TrustRegionSubproblem::MinpackLmpar).unwrap();
        assert!((fit.x[0] + fit.x[1] - 7.0).abs() < 1e-14, "{:?}", fit.x);
        assert!((fit.cost - 1.0).abs() < 1e-14, "{}", fit.cost);
    }

    // Higher powers of a step, which SciPy's method takes, are out of range
    // before any square.
    for (minimum, start, scale) in [(1e60, 1.0, 1e100), (3.0, 1.0, 1e155)] {
        let options = TrfOptions {
            x_scale: XScale::Values(vec![scale]),
            ..TrfOptions::default()
        }
        .with_subproblem(TrustRegionSubproblem::SciPy);
        let error = trf_solve_with_options(
            &mut |x: &[f64], out: &mut Vec<f64>| *out = vec![x[0] - minimum],
            &mut |_: &[f64], _: &[f64], out: &mut Vec<f64>| *out = vec![1.0],
            &[start],
            &options,
        )
        .unwrap_err();
        assert_eq!(error.out_of_range(), Some(OutOfRange::Step));
    }

    // The solve gets past a cost out of range at the first step, and the
    // gradient at the next one is what ends it.
    let (mut calls, mut largest) = (0, 0.0_f64);
    let error = trf_solve(
        &mut |x: &[f64], out: &mut Vec<f64>| {
            let distance = if x[0] > 1.5 { 1e150 } else { 2.0 - x[0] };
            *out = vec![1e50 * distance];
            largest = largest.max(out[0]);
        },
        &mut |_: &[f64], _: &[f64], out: &mut Vec<f64>| {
            calls += 1;
            *out = vec![if calls == 1 { -1e50 } else { -1e270 }];
        },
        &[1.0],
        &TrfOptions::default(),
    )
    .unwrap_err();
    assert!(largest > 1e199);
    // Two in the solve and two in its repetition with scaled residuals.
    assert_eq!(calls, 4);
    assert_eq!(error.out_of_range(), Some(OutOfRange::Gradient));

    // Other errors have no such number.
    let options = TrfSolveOptions::from_trf(TrfOptions::default());
    let mut nothing = |_: &[f64], out: &mut Vec<f64>| out.clear();
    let error = trf_solve_2point(&mut nothing, &[1.0], &options).unwrap_err();
    assert_eq!(error.out_of_range(), None);
}
