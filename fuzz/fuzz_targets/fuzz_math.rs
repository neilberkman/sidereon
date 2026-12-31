#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::*;
use libfuzzer_sys::fuzz_target;
use nalgebra::DVector;
use sidereon_core::astro::math::{
    least_squares::{
        cost, fd_steps, jacobian_2point, solve_trf, solve_trf_with, LeastSquaresProblem,
        NetlibNumerics, SolveOptions, TrustRegionSolve,
    },
    linear, mat3, robust, vec3,
};
use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::numdiff::{
    approx_derivative_2point_with_diff_step, approx_derivative_2point_with_x_scale,
    compute_absolute_step_2point_with_diff_step, compute_absolute_step_2point_with_x_scale,
};
use trust_region_least_squares::trf::{
    jacobian_2point as trf_jacobian_2point, jacobian_2point_with_step,
    jacobian_2point_with_x_scale, solve_lsq_trust_region_lmpar, trf_no_bounds, trf_solve,
    trf_solve_2point, trf_solve_with_options, DiffStep, FiniteDiffScaling, TrfOptions, TrfResult,
    TrfSolveOptions, TrustRegionSubproblem, XScale,
};

#[derive(Debug, Arbitrary)]
struct Input {
    scalars: [f64; 12],
    a3: [f64; 3],
    b3: [f64; 3],
    m3a: [[f64; 3]; 3],
    m3b: [[f64; 3]; 3],
    m3c: [[f64; 3]; 3],
    m4: [[f64; 4]; 4],
    values: Vec<f64>,
    rhs: Vec<f64>,
    weights: Vec<f64>,
    rows4: Vec<[f64; 4]>,
    dims: [u8; 4],
}

fn finite_clamped(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(-1.0e5, 1.0e5)
    } else {
        0.0
    }
}

fn finite_clamped3(values: [f64; 3]) -> [f64; 3] {
    values.map(finite_clamped)
}

fn finite_clamped_mat3(values: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    values.map(finite_clamped3)
}

fn finite_clamped4(values: [f64; 4]) -> [f64; 4] {
    values.map(finite_clamped)
}

fn finite_clamped_mat4(values: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    values.map(finite_clamped4)
}

fn assert_trf_result_finite(api: &str, result: &TrfResult) {
    assert_all_finite(api, result.x.iter().copied());
    assert_all_finite(api, result.fun.iter().copied());
    assert_all_finite(api, result.jac.iter().copied());
    assert_all_finite(api, result.grad.iter().copied());
    assert!(
        result.optimality.is_finite(),
        "ok-nonfinite {api} optimality"
    );
    assert!(result.cost.is_finite(), "ok-nonfinite {api} cost");
}

fn orthonormal_rows_from_slice(values: &[f64], k: usize, n: usize) -> Vec<f64> {
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for pass in 0..n {
        let mut v = vec![0.0; n];
        let mut norm_sq = 0.0;
        for j in 0..n {
            let raw = values.get(pass * n + j).copied().unwrap_or(0.0);
            let entry = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            v[j] = entry;
            norm_sq += entry * entry;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            continue;
        }
        for entry in &mut v {
            *entry /= norm;
        }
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

/// `m * 2^e` with `0.5 <= |m| < 1`, or zero: products and sums that neither
/// overflow nor underflow. Each operation rounds once, to `f64` precision.
#[derive(Debug, Clone, Copy)]
struct Wide {
    m: f64,
    e: i32,
}

impl Wide {
    const ZERO: Self = Self { m: 0.0, e: 0 };

    fn new(x: f64) -> Self {
        if x == 0.0 {
            return Self::ZERO;
        }
        // 2^54 makes a subnormal number normal.
        let (x, shift) = if x.abs() < f64::MIN_POSITIVE {
            (x * 18_014_398_509_481_984.0, -54)
        } else {
            (x, 0)
        };
        let bits = x.to_bits();
        Self {
            m: f64::from_bits(bits & !(0x7ff << 52) | (1022 << 52)),
            e: ((bits >> 52) & 0x7ff) as i32 - 1022 + shift,
        }
    }

    fn times(self, other: Self) -> Self {
        let m = Self::new(self.m * other.m);
        if m.m == 0.0 {
            return Self::ZERO;
        }
        Self {
            m: m.m,
            e: m.e + self.e + other.e,
        }
    }

    fn plus(self, other: Self) -> Self {
        let (hi, lo) = if other.m == 0.0 || (self.m != 0.0 && self.e >= other.e) {
            (self, other)
        } else {
            (other, self)
        };
        // Below 2^-60 of the larger term the smaller one is rounding.
        if lo.m == 0.0 || hi.e - lo.e > 60 {
            return hi;
        }
        let m = Self::new(hi.m + lo.m * 2.0_f64.powi(lo.e - hi.e));
        if m.m == 0.0 {
            return Self::ZERO;
        }
        Self {
            m: m.m,
            e: m.e + hi.e,
        }
    }

    fn abs(self) -> Self {
        Self {
            m: self.m.abs(),
            e: self.e,
        }
    }

    fn is_less_than(self, other: Self) -> bool {
        let difference = other.plus(Self {
            m: -self.m,
            e: self.e,
        });
        difference.m > 0.0
    }
}

/// The model `q(p) = sum (s_i y_i)^2 / 2 + s_i uf_i y_i`, `y = V^T p`, and the
/// largest value it may have where the solver found no ascent.
///
/// The solver returns a step only if its own value of `q` is not positive, so
/// the exact `q` is at most the error of that value, and the `q` formed here at
/// most that error plus its own. Both errors have the same bound: a scalar
/// product of `n` terms is off by `e_i <= n u sum |v_ij p_j|` to first order in
/// the unit roundoff `u`, and in the solver by the underflows. A term can underflow
/// twice, when the solver scales `p_j` and when it multiplies by `v_ij`, each time by
/// at most `2^-1074` of the largest `|p_j|`. That moves `q` by at most
/// `sum s_i e_i (|s_i y_i| + |uf_i|) + (s_i e_i)^2 / 2`. The products and the sum
/// add `(2 k + 4) u` of the sum of the absolute terms. The factor four for the
/// two errors leaves a factor of two for the terms of second order.
fn quadratic_model(s: &[f64], uf: &[f64], vt: &[f64], p: &[f64]) -> (Wide, Wide) {
    let (n, k) = (p.len(), s.len());
    let unit = f64::EPSILON / 2.0;
    let half = Wide::new(0.5);
    let p_max = Wide::new(p.iter().fold(0.0, |max: f64, v| max.max(v.abs())));
    let underflow = Wide {
        m: p_max.m * n as f64,
        e: p_max.e - 1073,
    };
    let (mut q, mut terms, mut shift) = (Wide::ZERO, Wide::ZERO, Wide::ZERO);
    for ((&si, &ufi), row) in s.iter().zip(uf).zip(vt.chunks_exact(n)) {
        let (mut y, mut y_abs) = (Wide::ZERO, Wide::ZERO);
        for (&v, &pj) in row.iter().zip(p) {
            let product = Wide::new(v).times(Wide::new(pj));
            y = y.plus(product);
            y_abs = y_abs.plus(product.abs());
        }
        let (si, ufi) = (Wide::new(si), Wide::new(ufi));
        let sy = si.times(y);
        let quad = half.times(sy).times(sy);
        let lin = sy.times(ufi);
        q = q.plus(quad).plus(lin);
        terms = terms.plus(quad).plus(lin.abs());
        let se = si.times(y_abs.times(Wide::new(n as f64 * unit)).plus(underflow));
        shift = shift
            .plus(se.times(sy.abs().plus(ufi.abs())))
            .plus(half.times(se).times(se));
    }
    let rounding = terms.times(Wide::new((2 * k + 4) as f64 * unit));
    (q, Wide::new(4.0).times(shift.plus(rounding)))
}

/// `|p|^2`, and the largest value it may have for a step within `delta`.
///
/// The solver compares a norm `N` with `delta`. The squares, their sum and the root
/// put `N` at most `(n / 2 + 1) u` of `|p|` below it, to first order in the unit
/// roundoff `u`. With `N > delta` the solver multiplies `p` by `delta / N`, which adds
/// `2 u`; the line search only shortens the step. So `|p|^2` is at most
/// `(1 + (n + 6) u) delta^2`. The sum formed here adds `(n + 1) u`, and `delta^2` and
/// its product with the factor `2 u`. Two more `u` stand for the terms of second order
/// and the underflows, which are below `2^-800` of a `delta` of `1e-60` or more.
fn squared_length(p: &[f64], delta: f64) -> (Wide, Wide) {
    let squared = p.iter().fold(Wide::ZERO, |sum, &pj| {
        sum.plus(Wide::new(pj).times(Wide::new(pj)))
    });
    // (2 n + 11) u, rounded up to a multiple of 2 u, so that the sum with 1 is exact.
    let factor = 1.0 + (p.len() + 6) as f64 * f64::EPSILON;
    let delta = Wide::new(delta);
    (squared, delta.times(delta).times(Wide::new(factor)))
}

fuzz_target!(|data: &[u8]| {
    let Some(input) = fuzz_input::<Input>(data) else {
        return;
    };

    let n = bounded_usize(input.dims[0], 1, MAX_MATRIX_DIM);
    let rows = bounded_usize(input.dims[1], 1, MAX_MATRIX_DIM);
    let cols = bounded_usize(input.dims[2], 1, MAX_MATRIX_DIM);
    let a = square_from_flat(&input.values, n);
    let bvec: Vec<f64> = (0..n)
        .map(|idx| {
            input
                .rhs
                .get(idx)
                .copied()
                .unwrap_or(input.scalars[idx % 12])
        })
        .collect();
    let bmat = matrix_from_flat(&input.rhs, n, cols);
    let rect_a = matrix_from_flat(&input.values, rows, cols);
    let rect_b = matrix_from_flat(&input.rhs, rows, cols);

    assert_ok_finite_or_err("vec3::checked_add3", vec3::checked_add3(input.a3, input.b3));
    let a3 = finite_clamped3(input.a3);
    let b3 = finite_clamped3(input.b3);
    let scale = finite_clamped(input.scalars[0]);
    assert_success("vec3::add3", vec3::add3(a3, b3));
    assert_success("vec3::sub3", vec3::sub3(a3, b3));
    assert_success("vec3::neg3", vec3::neg3(a3));
    assert_success("vec3::scale3", vec3::scale3(a3, scale));
    assert_success("vec3::dot3", vec3::dot3(a3, b3));
    assert_success("vec3::norm3", vec3::norm3(a3));
    assert_option_finite("vec3::unit3", vec3::unit3(a3));
    assert_success("vec3::cross3", vec3::cross3(a3, b3));

    let m3a = finite_clamped_mat3(input.m3a);
    let m3b = finite_clamped_mat3(input.m3b);
    let m3c = finite_clamped_mat3(input.m3c);
    assert_success("mat3::inline_rxr", mat3::inline_rxr(&m3a, &m3b));
    assert_success("mat3::inline_tr", mat3::inline_tr(&m3a));
    assert_success("mat3::inline_mxmxm", mat3::inline_mxmxm(&m3a, &m3b, &m3c));

    assert_option_finite(
        "linear::solve_linear_first_tie",
        linear::solve_linear_first_tie(&a, &bvec),
    );
    assert_option_finite(
        "linear::solve_linear_last_tie",
        linear::solve_linear_last_tie(a.clone(), bvec.clone()),
    );
    assert_option_finite(
        "linear::invert_matrix_first_tie",
        linear::invert_matrix_first_tie(&a),
    );
    assert_option_finite(
        "linear::invert_matrix_last_tie",
        linear::invert_matrix_last_tie(&a),
    );
    assert_option_finite(
        "linear::solve_matrix_last_tie",
        linear::solve_matrix_last_tie(&a, &bmat),
    );
    assert_option_finite("linear::matrix_sub", linear::matrix_sub(&rect_a, &rect_b));
    assert_option_finite("linear::matmul", linear::matmul(&a, &bmat));
    assert_option_finite("linear::transpose", linear::transpose(&rect_a));

    let normal_rows_owned: Vec<(Vec<f64>, f64, f64)> = (0..rows)
        .map(|idx| {
            let row = (0..n)
                .map(|j| input.values.get(idx * n + j).copied().unwrap_or(0.0))
                .collect::<Vec<_>>();
            let y = input.rhs.get(idx).copied().unwrap_or(0.0);
            let w = input.weights.get(idx).copied().unwrap_or(1.0);
            (row, y, w)
        })
        .collect();
    assert_option_finite(
        "linear::normal_equations_weighted",
        linear::normal_equations_weighted(
            normal_rows_owned
                .iter()
                .map(|(row, y, w)| (row.as_slice(), *y, *w)),
            n,
        ),
    );

    let flat = flat_square(&input.values, n);
    let rhs_flat: Vec<f64> = (0..(n * cols))
        .map(|idx| input.rhs.get(idx).copied().unwrap_or(0.0))
        .collect();
    let mut out = Vec::new();
    let mut scratch = linear::FlatLinearScratch::default();
    if linear::invert_flat_first_tie_into(&flat, n, &mut out, &mut scratch).is_some() {
        assert_success("linear::invert_flat_first_tie_into", out.clone());
    }
    if linear::solve_matrix_flat_first_tie_into(&flat, n, &rhs_flat, cols, &mut out, &mut scratch)
        .is_some()
    {
        assert_success("linear::solve_matrix_flat_first_tie_into", out.clone());
    }

    assert_option_finite(
        "linear::solve_flat_normal_first_tie",
        linear::solve_flat_normal_first_tie(&flat, &bvec),
    );
    let rows4: Vec<[f64; 4]> = cap_vec(input.rows4.clone(), MAX_VEC)
        .into_iter()
        .map(finite_clamped4)
        .collect();
    assert_success(
        "linear::normal_matrix_4_unweighted_row_outer",
        linear::normal_matrix_4_unweighted_row_outer(&rows4),
    );
    let weights4: Vec<f64> = (0..rows4.len())
        .map(|idx| finite_clamped(input.weights.get(idx).copied().unwrap_or(1.0)))
        .collect();
    assert_ok_finite_or_err(
        "linear::normal_matrix_4_weighted_column_outer",
        linear::normal_matrix_4_weighted_column_outer(&rows4, &weights4),
    );
    let m4 = finite_clamped_mat4(input.m4);
    assert_success(
        "linear::mat4_vec4",
        linear::mat4_vec4(&m4, &[finite_clamped(input.scalars[0]); 4]),
    );
    assert_success(
        "linear::dot4",
        linear::dot4(&m4[0], &[finite_clamped(input.scalars[1]); 4]),
    );
    assert_success("linear::det4_cofactor", linear::det4_cofactor(&m4));
    assert_success(
        "linear::minor3_of_4",
        linear::minor3_of_4(
            &m4,
            usize::from(input.dims[2] % 4),
            usize::from(input.dims[3] % 4),
        ),
    );
    assert_option_finite(
        "linear::invert_4x4_cofactor",
        linear::invert_4x4_cofactor(&m4),
    );
    assert_option_finite(
        "linear::invert_3x3_adjugate",
        linear::invert_3x3_adjugate(&m3a),
    );
    assert_option_finite(
        "linear::invert_symmetric_pd",
        linear::invert_symmetric_pd(&a),
    );

    let x0 = DVector::from_iterator(n, (0..n).map(|idx| bvec[idx]));
    assert_ok_finite_or_err("least_squares::fd_steps", fd_steps(&x0, input.scalars[2]));
    let f0 = DVector::from_iterator(rows, (0..rows).map(|idx| x0[idx % n] - input.scalars[3]));
    let residual = |x: &DVector<f64>| {
        DVector::from_iterator(
            rows,
            (0..rows).map(|idx| x[idx % n] * input.scalars[4] + input.scalars[5]),
        )
    };
    assert_ok_finite_or_err(
        "least_squares::jacobian_2point",
        jacobian_2point(residual, &x0, &f0),
    );
    assert_ok_finite_or_err("least_squares::cost", cost(&f0));
    let problem = LeastSquaresProblem::new(residual, x0.clone());
    let mut opts = SolveOptions::default();
    opts.gtol = input.scalars[6];
    opts.ftol = input.scalars[7];
    opts.xtol = input.scalars[8];
    opts.max_nfev = bounded_usize(input.dims[3], 1, 8);
    assert_ok_finite_or_err("least_squares::solve_trf", solve_trf(&problem, &opts));
    assert_ok_finite_or_err(
        "least_squares::solve_trf_with",
        solve_trf_with(&problem, &opts, TrustRegionSolve::OwnedGaussianFirstTie),
    );

    let trf_m = rows.max(n);
    let trf_x0: Vec<f64> = (0..n).map(|idx| bvec[idx]).collect();
    let loss = match input.dims[0] >> 4 & 7 {
        0 => Loss::Linear,
        1 => Loss::SoftL1,
        2 => Loss::Huber,
        3 => Loss::Cauchy,
        _ => Loss::Arctan,
    };
    let x_scale = match input.dims[1] >> 4 & 3 {
        0 => XScale::Unit,
        1 => XScale::Jac,
        _ => XScale::Values(
            (0..n)
                .map(|idx| {
                    input
                        .weights
                        .get(idx)
                        .copied()
                        .unwrap_or(input.scalars[idx % 12])
                })
                .collect(),
        ),
    };
    let trf_opts = TrfOptions {
        ftol: input.scalars[7],
        xtol: input.scalars[8],
        gtol: input.scalars[6],
        max_nfev: Some(bounded_usize(input.dims[3], 1, 8)),
        x_scale,
        loss,
        f_scale: input.scalars[11],
    };
    let trf_a: Vec<f64> = (0..trf_m * n)
        .map(|idx| {
            input
                .values
                .get(idx)
                .copied()
                .unwrap_or(input.scalars[idx % 12])
        })
        .collect();
    let trf_b: Vec<f64> = (0..trf_m)
        .map(|idx| {
            input
                .rhs
                .get(idx)
                .copied()
                .unwrap_or(input.scalars[(idx + 3) % 12])
        })
        .collect();
    let nonlinear = input.dims[2] & 16 != 0;
    let quad = input.scalars[4];
    let eval_residual = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        for i in 0..trf_m {
            let mut sum = trf_b[i];
            for (j, &xj) in x.iter().enumerate() {
                sum += trf_a[i * n + j] * xj;
                if nonlinear {
                    sum += quad * xj * xj;
                }
            }
            out.push(sum);
        }
    };
    let mut trf_fun = |x: &[f64], out: &mut Vec<f64>| eval_residual(x, out);
    let mut jac_scratch = Vec::new();
    let mut trf_jac = |x: &[f64], f: &[f64], out: &mut Vec<f64>| {
        let mut inner = |px: &[f64], pout: &mut Vec<f64>| eval_residual(px, pout);
        let _ = trf_jacobian_2point(&mut inner, x, f, out, &mut jac_scratch);
    };
    if let Ok(report) = trf_no_bounds(
        &mut trf_fun,
        &mut trf_jac,
        &trf_x0,
        &NetlibNumerics,
        &trf_opts,
    ) {
        assert_eq!(report.x.len(), n);
        assert_eq!(report.fun.len(), trf_m);
        assert_eq!(report.jac.len(), trf_m * n);
        assert_eq!(report.grad.len(), n);
        assert!((0..=4).contains(&report.status));
        assert!(report.nfev >= 1);
        assert!(report.cost >= 0.0 && report.cost.is_finite());
        assert!(report.optimality >= 0.0 && report.optimality.is_finite());
        assert_all_finite("trf_no_bounds::x", report.x.iter().copied());
        assert_all_finite("trf_no_bounds::fun", report.fun.iter().copied());
        assert_all_finite("trf_no_bounds::jac", report.jac.iter().copied());
        assert_all_finite("trf_no_bounds::grad", report.grad.iter().copied());
    }

    let residuals = cap_vec(input.values.clone(), MAX_VEC);
    assert_ok_finite_or_err("robust::median", robust::median(&residuals));
    assert_ok_finite_or_err(
        "robust::mad_scale",
        robust::mad_scale(&residuals, input.scalars[9]),
    );
    assert_success(
        "robust::huber_weight",
        robust::huber_weight(
            finite_clamped(input.scalars[10]),
            finite_clamped(input.scalars[11])
                .abs()
                .max(f64::MIN_POSITIVE),
        ),
    );

    // Rank-deficient and badly scaled trust-region subproblem and TRF solves.
    let k = rows.min(n);
    let vt = orthonormal_rows_from_slice(&input.values, k, n);
    let mut s: Vec<f64> = (0..k)
        .map(|i| {
            if i == k - 1 && input.dims[3] % 2 == 0 {
                0.0
            } else {
                let raw = input.scalars[i % 12];
                if raw.is_finite() {
                    raw.abs().min(1e100)
                } else {
                    0.0
                }
            }
        })
        .collect();
    s.sort_by(|a, b| b.total_cmp(a));
    let uf: Vec<f64> = (0..k)
        .map(|i| {
            let raw = input
                .rhs
                .get(i)
                .copied()
                .unwrap_or(input.scalars[(i + 4) % 12]);
            if raw.is_finite() {
                raw.clamp(-1e100, 1e100)
            } else {
                0.0
            }
        })
        .collect();
    let delta = if input.scalars[10].is_finite() && input.scalars[10].abs() > 0.0 {
        input.scalars[10].abs().clamp(1e-60, 1e60)
    } else {
        1.0
    };
    if let Ok((step, alpha)) =
        solve_lsq_trust_region_lmpar(n, rows, &uf, &s, &vt, delta, input.scalars[11])
    {
        assert_all_finite(
            "trf::solve_lsq_trust_region_lmpar step",
            step.iter().copied(),
        );
        assert!(
            alpha.is_finite() && alpha >= 0.0,
            "lmpar returned invalid alpha={alpha}"
        );
        // The step must not worsen the quadratic model.
        let (q, bound) = quadratic_model(&s, &uf, &vt, &step);
        assert!(
            !bound.is_less_than(q),
            "lmpar step worsened quadratic model: q={q:?} bound={bound:?}"
        );
        // The step must lie within the trust region.
        let (squared, largest) = squared_length(&step, delta);
        assert!(
            !largest.is_less_than(squared),
            "lmpar step is longer than delta={delta:e}: step={step:?}"
        );
    }

    let x0_slice: Vec<f64> = (0..n).map(|i| finite_clamped(bvec[i])).collect();
    let scales: Vec<f64> = (0..n)
        .map(|i| {
            let raw = input.scalars[(i + 1) % 12];
            if raw.is_finite() && raw.abs() > 0.0 {
                raw.abs().clamp(1e-9, 1e9)
            } else {
                1.0
            }
        })
        .collect();
    let x_scale = match input.dims[3] % 3 {
        0 => XScale::Unit,
        1 => XScale::Values(scales.clone()),
        _ => XScale::Jac,
    };
    let loss = match input.dims[2] % 5 {
        0 => Loss::Linear,
        1 => Loss::SoftL1,
        2 => Loss::Huber,
        3 => Loss::Cauchy,
        _ => Loss::Arctan,
    };
    let diff_step = match input.dims[1] % 3 {
        0 => DiffStep::Default,
        1 => DiffStep::Scalar(1e-6),
        _ => DiffStep::PerParameter(vec![1e-6; n]),
    };
    let scaling = if input.dims[0] % 2 == 0 {
        FiniteDiffScaling::FromXScale
    } else {
        FiniteDiffScaling::Unscaled
    };
    let trf_base = TrfOptions {
        max_nfev: Some(bounded_usize(input.dims[3], 1, 8)),
        x_scale,
        loss,
        f_scale: 1.0,
        ..TrfOptions::default()
    };
    let trf_ext = TrfSolveOptions::from_trf(trf_base.clone())
        .with_subproblem(TrustRegionSubproblem::SciPy)
        .with_diff_step(diff_step)
        .with_diff_step_scaling(scaling);
    let rank_mask = if n > 1 && input.dims[0] % 2 == 0 {
        n - 1
    } else {
        n
    };
    let eval_scaled_residual = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        for i in 0..rows {
            let mut acc = 0.0;
            for j in 0..rank_mask {
                let coeff = finite_clamped(input.values.get(i * n + j).copied().unwrap_or(0.0));
                acc += coeff * (x[j] / scales[j]);
            }
            let rhs_i = finite_clamped(input.rhs.get(i).copied().unwrap_or(0.0));
            out.push(acc - rhs_i);
        }
    };
    let mut fun_2p = |x: &[f64], out: &mut Vec<f64>| eval_scaled_residual(x, out);
    if let Ok(res) = trf_solve_2point(&mut fun_2p, &x0_slice, &trf_ext) {
        assert_trf_result_finite("trf::trf_solve_2point", &res);
    }
    let mut fun_ex = |x: &[f64], out: &mut Vec<f64>| eval_scaled_residual(x, out);
    let mut jac_ex = |_x: &[f64], _f: &[f64], out: &mut Vec<f64>| {
        out.clear();
        out.resize(rows * n, 0.0);
        for i in 0..rows {
            for j in 0..rank_mask {
                let coeff = finite_clamped(input.values.get(i * n + j).copied().unwrap_or(0.0));
                out[i * n + j] = coeff / scales[j];
            }
        }
    };
    if let Ok(res) = trf_solve_with_options(&mut fun_ex, &mut jac_ex, &x0_slice, &trf_ext) {
        assert_trf_result_finite("trf::trf_solve_with_options", &res);
    }
    let mut fun_def = |x: &[f64], out: &mut Vec<f64>| eval_scaled_residual(x, out);
    if let Ok(res) = trf_solve(&mut fun_def, &mut jac_ex, &x0_slice, &trf_base) {
        assert_trf_result_finite("trf::trf_solve", &res);
    }

    // Fallible finite-difference APIs must never emit NaN or Inf inside Ok.
    let raw_x0: Vec<f64> = (0..n).map(|i| bvec[i]).collect();
    let raw_f0: Vec<f64> = (0..rows)
        .map(|i| input.rhs.get(i).copied().unwrap_or(input.scalars[i % 12]))
        .collect();
    let raw_scale: Vec<f64> = (0..n).map(|i| input.scalars[(i + 2) % 12]).collect();
    let raw_ds = match input.dims[1] % 3 {
        0 => DiffStep::Default,
        1 => DiffStep::Scalar(input.scalars[3]),
        _ => DiffStep::PerParameter((0..n).map(|i| input.scalars[(i + 4) % 12]).collect()),
    };
    if let Ok(h) = compute_absolute_step_2point_with_diff_step(&raw_ds, &raw_x0, &raw_f0) {
        assert_all_finite("numdiff::compute_absolute_step_2point_with_diff_step", h);
    }
    if let Ok(h) = compute_absolute_step_2point_with_x_scale(&raw_ds, &raw_scale, &raw_x0, &raw_f0)
    {
        assert_all_finite("numdiff::compute_absolute_step_2point_with_x_scale", h);
    }
    let raw_fd_fun = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        for i in 0..rows {
            out.push(x[i % n] * input.scalars[5] - input.scalars[6]);
        }
    };
    if let Ok(ad) = approx_derivative_2point_with_diff_step(&raw_x0, &raw_f0, &raw_ds, raw_fd_fun) {
        assert_all_finite("numdiff::approx_derivative_2point_with_diff_step h", ad.h);
        assert_all_finite(
            "numdiff::approx_derivative_2point_with_diff_step jac",
            ad.jacobian,
        );
    }
    if let Ok(ad) =
        approx_derivative_2point_with_x_scale(&raw_x0, &raw_f0, &raw_ds, &raw_scale, raw_fd_fun)
    {
        assert_all_finite("numdiff::approx_derivative_2point_with_x_scale h", ad.h);
        assert_all_finite(
            "numdiff::approx_derivative_2point_with_x_scale jac",
            ad.jacobian,
        );
    }
    let mut fd_jac = Vec::new();
    let mut fd_scratch = Vec::new();
    let mut raw_fd_cb = |x: &[f64], out: &mut Vec<f64>| raw_fd_fun(x, out);
    if jacobian_2point_with_step(
        &mut raw_fd_cb,
        &raw_x0,
        &raw_f0,
        &raw_ds,
        &mut fd_jac,
        &mut fd_scratch,
    )
    .is_ok()
    {
        assert_all_finite("trf::jacobian_2point_with_step", fd_jac.iter().copied());
    }
    if jacobian_2point_with_x_scale(
        &mut raw_fd_cb,
        &raw_x0,
        &raw_f0,
        &raw_ds,
        &raw_scale,
        &mut fd_jac,
        &mut fd_scratch,
    )
    .is_ok()
    {
        assert_all_finite("trf::jacobian_2point_with_x_scale", fd_jac.iter().copied());
    }
});
