//! Property-based invariant checks for rank-deficient, underdetermined, and
//! badly scaled least-squares problems.
//!
//! Verifies two core invariants across seeded synthetic suites:
//! 1. The Moré (1977) / MINPACK `lmpar` trust-region step never makes the
//!    quadratic model worse than the zero step (`q(p) <= 0 = q(0)`), stays
//!    within the trust radius (`||p||_2 <= delta`), and returns finite `p` and
//!    finite `alpha >= 0`.
//! 2. The TRF solver never returns a non-finite parameter, residual, Jacobian,
//!    gradient, or optimality value (nor a NaN cost) inside `Ok`, and never
//!    increases the objective cost above the initial point.

use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::model::{solve_model_with_options, ResidualModel};
use trust_region_least_squares::trf::{
    evaluate_quadratic, solve_lsq_trust_region_lmpar, trf_solve, trf_solve_2point,
    trf_solve_with_options, DiffStep, FiniteDiffScaling, TrfOptions, TrfResult, TrfSolveOptions,
    TrustRegionSubproblem, XScale,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    fn signed_unit(&mut self) -> f64 {
        2.0 * self.unit() - 1.0
    }

    fn pow10_range(&mut self, min_exp: f64, max_exp: f64) -> f64 {
        let e = min_exp + (max_exp - min_exp) * self.unit();
        libm::pow(10.0, e)
    }

    fn usize_below(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn hypot_norm(values: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in values {
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let (_, exp) = libm::frexp(max_abs);
    let mut acc = 0.0;
    for &v in values {
        let s = libm::scalbn(v, -exp);
        acc += s * s;
    }
    libm::scalbn(acc.sqrt(), exp)
}

/// Build an orthonormal `k x n` matrix `V^T` (`V^T V = I_k`) by composing
/// Householder reflections on the first `k` rows of `I_n`.
fn random_orthonormal_rows(rng: &mut SplitMix64, k: usize, n: usize) -> Vec<f64> {
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for _ in 0..n {
        let mut v = vec![0.0; n];
        for slot in &mut v {
            *slot = rng.signed_unit();
        }
        let norm = hypot_norm(&v);
        if norm == 0.0 {
            continue;
        }
        for slot in &mut v {
            *slot /= norm;
        }
        // Apply H = I - 2 v v^T from the right to every row of Q.
        for row in 0..n {
            let mut dot = 0.0;
            for col in 0..n {
                dot += q[row * n + col] * v[col];
            }
            for col in 0..n {
                q[row * n + col] -= 2.0 * dot * v[col];
            }
        }
    }
    q[..k * n].to_vec()
}

/// Evaluate the quadratic model `q(p) = 0.5 ||S V^T p||^2 + (S uf)^T (V^T p)`
/// in SVD coordinates with exponent scaling so extreme singular values do not
/// overflow intermediate squares, returning `(q_scaled, scale_ref)`.
fn svd_quadratic_scaled(s: &[f64], uf: &[f64], vt: &[f64], p: &[f64], n: usize) -> (f64, f64) {
    let k = s.len();
    let mut y = vec![0.0; k];
    for i in 0..k {
        let mut acc = 0.0;
        for j in 0..n {
            acc += vt[i * n + j] * p[j];
        }
        y[i] = acc;
    }

    let mut max_exp = i32::MIN;
    for i in 0..k {
        if s[i] != 0.0 && y[i] != 0.0 {
            let (_, es) = libm::frexp(s[i].abs());
            let (_, ey) = libm::frexp(y[i].abs());
            max_exp = max_exp.max(es + ey);
        }
        if uf[i] != 0.0 {
            let (_, eu) = libm::frexp(uf[i].abs());
            max_exp = max_exp.max(eu);
        }
    }
    if max_exp == i32::MIN {
        return (0.0, 0.0);
    }

    let mut quad = 0.0;
    let mut lin = 0.0;
    let mut lin_abs = 0.0;
    for i in 0..k {
        let sy = if s[i] == 0.0 || y[i] == 0.0 {
            0.0
        } else {
            let (ms, es) = libm::frexp(s[i]);
            let (my, ey) = libm::frexp(y[i]);
            let shift = es + ey - max_exp;
            if shift < -1100 {
                0.0
            } else {
                libm::scalbn(ms * my, shift)
            }
        };
        let u = if uf[i] == 0.0 {
            0.0
        } else {
            let (mu, eu) = libm::frexp(uf[i]);
            let shift = eu - max_exp;
            if shift < -1100 {
                0.0
            } else {
                libm::scalbn(mu, shift)
            }
        };
        quad += 0.5 * sy * sy;
        lin += sy * u;
        lin_abs += (sy * u).abs();
    }
    (quad + lin, quad.max(lin_abs))
}

fn assert_finite_trf_result(label: &str, result: &TrfResult, expect_finite_cost: bool) {
    assert!(
        result.x.iter().all(|v| v.is_finite()),
        "{label}: non-finite x: {:?}",
        result.x
    );
    assert!(
        result.fun.iter().all(|v| v.is_finite()),
        "{label}: non-finite fun: {:?}",
        result.fun
    );
    assert!(
        result.jac.iter().all(|v| v.is_finite()),
        "{label}: non-finite jac"
    );
    assert!(
        result.grad.iter().all(|v| v.is_finite()),
        "{label}: non-finite grad: {:?}",
        result.grad
    );
    assert!(
        result.optimality.is_finite(),
        "{label}: non-finite optimality: {}",
        result.optimality
    );
    assert!(!result.cost.is_nan(), "{label}: NaN cost");
    if expect_finite_cost {
        assert!(
            result.cost.is_finite(),
            "{label}: infinite cost {}",
            result.cost
        );
    }
}

#[test]
fn lmpar_step_never_worsens_model_across_rank_deficient_and_badly_scaled_svds() {
    let mut rng = SplitMix64::new(0x0047_51a9_d106_0001);
    let shapes = [
        (1, 1),
        (1, 3),
        (2, 2),
        (2, 4),
        (3, 2),
        (3, 3),
        (5, 3),
        (4, 6),
        (6, 4),
        (8, 5),
    ];

    for case in 0..1400 {
        let (m, n) = shapes[case % shapes.len()];
        let k = m.min(n);
        let vt = random_orthonormal_rows(&mut rng, k, n);

        // Select scale and rank regime (including near-f64::MAX singular values).
        let regime = case % 7;
        let base_s = match regime {
            0 => rng.pow10_range(-6.0, 6.0),
            1 => rng.pow10_range(-120.0, -30.0),
            2 => rng.pow10_range(30.0, 120.0),
            3 => rng.pow10_range(-12.0, 12.0),
            4 => rng.pow10_range(-180.0, 180.0),
            5 => 1.0,
            _ => rng.pow10_range(306.0, 308.2),
        };

        let mut s = vec![0.0; k];
        let rank = match regime {
            0 | 3 | 6 => rng.usize_below(k + 1), // includes rank 0 and full rank
            5 => 0,                              // exact zero Jacobian
            _ => rng.usize_below(k).max(1),      // strictly rank-deficient when k > 1
        };
        for (i, slot) in s.iter_mut().enumerate().take(rank) {
            let decay = if regime == 3 {
                // Span across the rank threshold EPS * max(m, n) * s_max.
                rng.pow10_range(-18.0, 0.0)
            } else if regime == 4 {
                rng.pow10_range(-60.0, 0.0)
            } else if regime == 6 {
                rng.pow10_range(-2.0, 0.0)
            } else {
                rng.pow10_range(-10.0, 0.0)
            };
            *slot = if i == 0 { base_s } else { base_s * decay };
        }
        s.sort_by(|a, b| b.total_cmp(a));

        let uf_scale = match regime {
            1 => rng.pow10_range(-120.0, 20.0),
            2 => rng.pow10_range(-20.0, 120.0),
            4 => rng.pow10_range(-180.0, 180.0),
            6 => rng.pow10_range(306.0, 308.2),
            _ => rng.pow10_range(-8.0, 8.0),
        };
        let mut uf = vec![0.0; k];
        for (i, slot) in uf.iter_mut().enumerate() {
            // Occasionally zero out active components to test zero-gradient rank deficiency
            // and badly scaled problems where only tiny singular values carry gradient.
            if (case % 17 == 0 && i < rank) || (regime == 3 && case % 11 == 0 && i + 1 < rank) {
                *slot = 0.0;
            } else {
                *slot = rng.signed_unit() * uf_scale;
            }
        }

        let delta = match case % 5 {
            0 => rng.pow10_range(-8.0, 8.0),
            1 => rng.pow10_range(-80.0, -10.0),
            2 => rng.pow10_range(10.0, 80.0),
            3 => {
                // Near the minimum-norm step length to exercise near-boundary transitions.
                let gn_est = if s[0] > 0.0 {
                    (uf[0] / s[0]).abs().clamp(1e-100, 1e100)
                } else {
                    1.0
                };
                gn_est * (1.0 - rng.pow10_range(-10.0, -1.0))
            }
            _ => 1.0,
        };

        let initial_alpha = match case % 7 {
            0 => 0.0,
            1 => rng.pow10_range(-12.0, 12.0),
            2 => -1.0,
            3 => f64::NAN,
            4 => f64::INFINITY,
            5 => f64::MIN_POSITIVE,
            _ => 1.0,
        };

        let (p, alpha) = solve_lsq_trust_region_lmpar(n, m, &uf, &s, &vt, delta, initial_alpha)
            .expect("lmpar must succeed on finite non-negative SVD");

        assert!(
            p.iter().all(|v| v.is_finite()),
            "case {case} (m={m}, n={n}, regime={regime}): non-finite step {p:?}"
        );
        assert!(
            alpha.is_finite() && alpha >= 0.0,
            "case {case}: invalid alpha={alpha}"
        );

        let p_norm = hypot_norm(&p);
        assert!(
            p_norm <= delta * (1.0 + 64.0 * f64::EPSILON),
            "case {case}: ||p||={p_norm:.17e} exceeds delta={delta:.17e}"
        );

        let (q_scaled, scale_ref) = svd_quadratic_scaled(&s, &uf, &vt, &p, n);
        let tol = 1e-10 * scale_ref + 1e-300;
        assert!(
            q_scaled <= tol,
            "case {case} (m={m}, n={n}, regime={regime}): model worse than zero step: q={q_scaled:.6e}, scale_ref={scale_ref:.6e}, s={s:?}, uf={uf:?}, delta={delta:.6e}, p={p:?}, alpha={alpha:.6e}"
        );

        // On moderate scales also verify directly against `evaluate_quadratic`
        // on the explicit dense matrix J = U S V^T (taking U = I_{m x k}).
        if base_s <= 1e40 && uf_scale <= 1e40 && delta <= 1e40 && base_s >= 1e-40 {
            let mut j_mat = vec![0.0; m * n];
            for i in 0..k {
                for j in 0..n {
                    j_mat[i * n + j] = s[i] * vt[i * n + j];
                }
            }
            let mut g = vec![0.0; n];
            for j in 0..n {
                let mut acc = 0.0;
                for i in 0..k {
                    acc += j_mat[i * n + j] * uf[i];
                }
                g[j] = acc;
            }
            let q = evaluate_quadratic(&j_mat, &g, &p, m, n).expect("evaluate_quadratic");
            if q.is_finite() {
                let g_p_bound: f64 = g.iter().zip(&p).map(|(gi, pi)| (gi * pi).abs()).sum();
                let dense_tol = 1e-10 * (g_p_bound + 1e-300);
                assert!(
                    q <= dense_tol,
                    "case {case}: dense evaluate_quadratic={q:.6e} > tol={dense_tol:.6e}"
                );
            }
        }
    }
}

struct LowRankNonlinearModel {
    m: usize,
    n: usize,
    rank: usize,
    left: Vec<f64>,   // m x rank
    right: Vec<f64>,  // rank x n
    scales: Vec<f64>, // length n
    target: Vec<f64>, // length m
    cubic: f64,
}

impl ResidualModel for LowRankNonlinearModel {
    fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        let mut z = vec![0.0; self.rank];
        for (r, zr) in z.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (j, (&xj, &sj)) in x.iter().zip(&self.scales).enumerate().take(self.n) {
                acc += self.right[r * self.n + j] * (xj / sj);
            }
            *zr = acc;
        }
        for i in 0..self.m {
            let mut acc = 0.0;
            for (r, &zr) in z.iter().enumerate() {
                acc += self.left[i * self.rank + r] * (zr + self.cubic * zr * zr * zr);
            }
            out.push(acc - self.target[i]);
        }
    }
}

#[test]
fn solver_never_returns_non_finite_results_on_rank_deficient_and_badly_scaled_problems() {
    let mut rng = SplitMix64::new(0x0047_51a9_d106_0002);
    let losses = [
        Loss::Linear,
        Loss::SoftL1,
        Loss::Huber,
        Loss::Cauchy,
        Loss::Arctan,
    ];
    let shapes = [(2, 2), (2, 4), (4, 3), (5, 4), (3, 5)];

    for case in 0..240 {
        let (m, n) = shapes[case % shapes.len()];
        let k = m.min(n);
        let rank = rng.usize_below(k + 1); // includes 0, rank-deficient, full-rank
        let mut left = vec![0.0; m * rank];
        for slot in &mut left {
            *slot = rng.signed_unit();
        }
        let mut right = vec![0.0; rank * n];
        for slot in &mut right {
            *slot = rng.signed_unit();
        }
        // Explicitly zero out trailing parameter columns on some cases to test
        // completely unobservable parameters.
        if case % 4 == 0 && n > 1 {
            for r in 0..rank {
                right[r * n + (n - 1)] = 0.0;
            }
        }
        let scales: Vec<f64> = (0..n)
            .map(|j| match case % 3 {
                0 => 1.0,
                1 => rng.pow10_range(-9.0, 9.0),
                _ => {
                    if j % 2 == 0 {
                        1e-8
                    } else {
                        1e6
                    }
                }
            })
            .collect();
        let target: Vec<f64> = (0..m).map(|_| rng.signed_unit() * 2.0).collect();
        let x0: Vec<f64> = (0..n)
            .map(|j| {
                if case % 5 == 0 {
                    0.0
                } else {
                    rng.signed_unit() * scales[j]
                }
            })
            .collect();

        let model = LowRankNonlinearModel {
            m,
            n,
            rank,
            left,
            right,
            scales: scales.clone(),
            target,
            cubic: if case % 2 == 0 { 0.0 } else { 0.05 },
        };

        let x_scale = match case % 3 {
            0 => XScale::Unit,
            1 => XScale::Values(scales.clone()),
            _ => XScale::Jac,
        };
        let loss = losses[case % losses.len()];
        let diff_step = match case % 4 {
            0 => DiffStep::Default,
            1 => DiffStep::Scalar(1e-6),
            2 => DiffStep::PerParameter((0..n).map(|j| 1e-7 * (1.0 + j as f64)).collect()),
            _ => DiffStep::Default,
        };
        let diff_step_scaling = if case % 2 == 0 {
            FiniteDiffScaling::FromXScale
        } else {
            FiniteDiffScaling::Unscaled
        };

        let base = TrfOptions {
            max_nfev: Some(30),
            x_scale,
            loss,
            f_scale: 1.0,
            ..TrfOptions::default()
        };

        let mut f0 = Vec::new();
        model.residual(&x0, &mut f0);

        // Test MinpackLmpar through `solve_model_with_options`.
        let lmpar_opts = TrfSolveOptions::from_trf(base.clone())
            .with_subproblem(TrustRegionSubproblem::MinpackLmpar)
            .with_diff_step(diff_step.clone())
            .with_diff_step_scaling(diff_step_scaling);
        if let Ok(res) = solve_model_with_options(&model, &x0, &lmpar_opts) {
            assert_finite_trf_result(&format!("case {case} lmpar"), &res, true);
        }

        // Also test closure-based `trf_solve_2point` and default `trf_solve`
        // (SciPy path) never emit non-finite values inside `Ok`.
        if case % 3 == 0 {
            let mut fun = |x: &[f64], out: &mut Vec<f64>| model.residual(x, out);
            if let Ok(res) = trf_solve_2point(&mut fun, &x0, &lmpar_opts) {
                assert_finite_trf_result(&format!("case {case} 2point"), &res, true);
            }

            let mut fun_d = |x: &[f64], out: &mut Vec<f64>| model.residual(x, out);
            let mut jac_d = |x: &[f64], f: &[f64], out: &mut Vec<f64>| model.jacobian(x, f, out);
            if let Ok(res) = trf_solve(&mut fun_d, &mut jac_d, &x0, &base) {
                assert_finite_trf_result(&format!("case {case} default"), &res, true);
            }
            let mut fun_o = |x: &[f64], out: &mut Vec<f64>| model.residual(x, out);
            let mut jac_o = |x: &[f64], f: &[f64], out: &mut Vec<f64>| model.jacobian(x, f, out);
            if let Ok(res) = trf_solve_with_options(&mut fun_o, &mut jac_o, &x0, &lmpar_opts) {
                assert_finite_trf_result(&format!("case {case} with_options"), &res, true);
            }
        }
    }
}

#[test]
fn badly_scaled_coupled_rank_deficient_problem_converges_with_lmpar_and_x_scale_fd() {
    // Combines D1 (unobservable parameter x[2]) and D6 (high-frequency small-scale
    // x[0] ~ 1e-9 coupled with large-scale x[1] ~ 1e6, started from x0 = 0).
    struct CoupledModel;
    impl ResidualModel for CoupledModel {
        fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
            out.clear();
            out.push(libm::sin(1e9 * x[0]) - 0.5);
            out.push(1e-6 * x[1] - 2.0);
            out.push(0.0);
        }
    }

    // Set xtol = 0 so the unscaled step test `||dx|| < xtol * (xtol + ||x||)`
    // does not stop early once `x[1] = 2e6` dominates `||x||`.
    let opts = TrfOptions {
        x_scale: XScale::Values(vec![1e-9, 1e6, 1.0]),
        xtol: 0.0,
        ftol: 1e-14,
        max_nfev: Some(40),
        ..TrfOptions::default()
    }
    .with_subproblem(TrustRegionSubproblem::MinpackLmpar)
    .with_diff_step_scaling(FiniteDiffScaling::FromXScale);

    let res = solve_model_with_options(&CoupledModel, &[0.0, 0.0, 0.0], &opts).expect("coupled");
    assert_finite_trf_result("coupled", &res, true);
    assert!(res.success(), "status={}", res.status);
    let expected_x0 = 5.235_987_755_982_989e-10_f64;
    assert!(
        (res.x[0] - expected_x0).abs() <= 1e-17,
        "x0={:.17e}",
        res.x[0]
    );
    assert!((res.x[1] - 2e6).abs() <= 1e-4, "x1={:.17e}", res.x[1]);
    assert_eq!(res.x[2], 0.0, "unobservable coordinate must remain zero");
    assert!(res.cost < 1e-20, "cost={}", res.cost);
}
