//! Netlib DGELSD for one right-hand side.

use super::{
    blocked, dbdsqr_upper_rhs, divide, dlacpy, dlange_max, dlascl_general, dlaset, dormbr, drot_in,
    rotate_bidiagonal, row_major_to_col_major, BackendError, DLAMCH_E, DLAMCH_P, DLAMCH_S,
};
use crate::portable::{f64_max, f64_min};

/// DGELSD's optimal LWORK leaves these budgets after reserving the
/// reflectors and, on path 2a, the square copy of the L factor.
fn reflector_workspaces(m: usize, n: usize, k: usize, tall: bool, wide: bool) -> (usize, usize) {
    let leaf = divide::SMALL + 1;
    // The query truncates log2(k / leaf) toward zero, even below one leaf.
    let levels = if k < leaf {
        usize::from(2 * k > leaf)
    } else {
        divide::split_levels(k) as usize
    };
    // The reduction and DLALSD dominate the other workspace requests for one RHS.
    let wlalsd = k * (10 + 2 * divide::SMALL + 8 * levels) + leaf * leaf;
    let reduction_dims = if tall || wide { 2 * k } else { m + n };
    let mut bidiagonal = wlalsd.max(reduction_dims * blocked::BLOCK);
    if wide {
        // The query also guarantees enough workspace to take path 2a.
        bidiagonal = bidiagonal.max(n.saturating_sub(3 * k));
    }
    let reserved = if wide { k * k + 4 * k } else { 3 * k };
    (bidiagonal + reserved - k, bidiagonal)
}

/// NumPy's one-right-hand-side least-squares solution, in column order.
#[allow(clippy::too_many_lines)]
pub(crate) fn least_squares(
    a: &[f64],
    rhs: &[f64],
    m: usize,
    n: usize,
    rcond: f64,
) -> Result<Vec<f64>, BackendError> {
    const CONTRACT: bool = true;
    let k = m.min(n);
    if k == 0 {
        return Ok(vec![0.0; n]);
    }
    let mut a = row_major_to_col_major(m, n, a);
    let mut b = rhs.to_vec();
    b.resize(m.max(n), 0.0);
    let anrm = dlange_max(m, n, &a, m);
    if anrm == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let bnrm = dlange_max(m, 1, &b, m);
    let smlnum = DLAMCH_S / DLAMCH_P;
    let bignum = smlnum.recip();
    let a_scale = f64_min(f64_max(anrm, smlnum), bignum);
    let b_scale = f64_min(f64_max(bnrm, smlnum), bignum);
    if a_scale != anrm {
        dlascl_general(anrm, a_scale, m, n, &mut a, m);
    }
    if bnrm != 0.0 && b_scale != bnrm {
        dlascl_general(bnrm, b_scale, m, 1, &mut b, m);
    }

    let mut d = vec![0.0; k];
    let mut e = vec![0.0; k];
    let mut tauq = vec![0.0; k];
    let mut taup = vec![0.0; k];
    let mut tau = vec![0.0; k];
    let mut work = vec![0.0; m.max(n)];
    let threshold = (1.6 * k as f64) as usize;
    let wide = m < n && n >= threshold;
    let tall = m >= n && m >= threshold;
    let (outer_workspace, bidiagonal_workspace) = reflector_workspaces(m, n, k, tall, wide);
    let mut l = Vec::new();
    if tall {
        blocked::factor::<CONTRACT>(false, m, n, &mut a, m, &mut tau, &mut work);
        blocked::apply::<CONTRACT>(
            false,
            true,
            true,
            m,
            1,
            n,
            &a,
            m,
            &tau,
            &mut b,
            m,
            outer_workspace,
            &mut work,
        );
        if n > 1 {
            dlaset('L', n - 1, n - 1, 0.0, 0.0, &mut a[1..], m);
        }
    } else if wide {
        blocked::factor::<CONTRACT>(true, m, n, &mut a, m, &mut tau, &mut work);
        l.resize(m * m, 0.0);
        dlacpy('L', m, m, &a, m, &mut l, m);
    }
    let (rows, cols, reduced) = if tall {
        (n, n, &mut a)
    } else if wide {
        (m, m, &mut l)
    } else {
        (m, n, &mut a)
    };
    blocked::bidiagonalize::<CONTRACT>(
        rows, cols, reduced, m, &mut d, &mut e, &mut tauq, &mut taup, &mut work,
    );
    dormbr::<CONTRACT>(
        true,
        true,
        true,
        rows,
        1,
        cols,
        reduced,
        m,
        &tauq,
        &mut b,
        m,
        bidiagonal_workspace,
        &mut work,
    );
    bidiagonal_solve::<CONTRACT>(rows < cols, &mut d, &mut e, &mut b[..k], rcond)?;
    dormbr::<CONTRACT>(
        false,
        true,
        false,
        cols,
        1,
        rows,
        reduced,
        m,
        &taup,
        &mut b,
        n,
        bidiagonal_workspace,
        &mut work,
    );
    if wide {
        blocked::apply::<CONTRACT>(
            true,
            true,
            true,
            n,
            1,
            m,
            &a,
            m,
            &tau,
            &mut b,
            n,
            outer_workspace,
            &mut work,
        );
    }
    b.truncate(n);
    if a_scale != anrm && bnrm != 0.0 && b_scale != bnrm {
        let scaled = b.clone();
        dlascl_general(anrm, a_scale, n, 1, &mut b, n);
        dlascl_general(b_scale, bnrm, n, 1, &mut b, n);
        for (value, original) in b.iter_mut().zip(scaled) {
            if !value.is_finite() {
                let (x, e) = libm::frexp(original);
                let (a, ea) = libm::frexp(a_scale);
                let (aa, eaa) = libm::frexp(anrm);
                let (bb, ebb) = libm::frexp(bnrm);
                let (bs, ebs) = libm::frexp(b_scale);
                *value = libm::scalbn(x * (a / aa) * (bb / bs), e + ea - eaa + ebb - ebs);
            }
        }
    } else if a_scale != anrm {
        dlascl_general(anrm, a_scale, n, 1, &mut b, n);
    } else if bnrm != 0.0 && b_scale != bnrm {
        dlascl_general(b_scale, bnrm, n, 1, &mut b, n);
    }
    Ok(b)
}

fn bidiagonal_solve<const CONTRACT: bool>(
    lower: bool,
    d: &mut [f64],
    e: &mut [f64],
    b: &mut [f64],
    rcond: f64,
) -> Result<(), BackendError> {
    let n = d.len();
    if n == 1 {
        if d[0] == 0.0 {
            b[0] = 0.0;
        } else {
            dlascl_general(d[0], 1.0, 1, 1, b, 1);
        }
        return Ok(());
    }
    if lower {
        let (cosines, sines) = rotate_bidiagonal::<CONTRACT>(n - 1, d, e);
        for i in 0..n - 1 {
            drot_in::<CONTRACT>(1, b, i, 1, i + 1, 1, cosines[i], sines[i]);
        }
    }
    let scale = d
        .iter()
        .chain(&e[..n - 1])
        .fold(0.0, |a, x| f64_max(a, x.abs()));
    if scale == 0.0 {
        b.fill(0.0);
        return Ok(());
    }
    dlascl_general(scale, 1.0, n, 1, d, n);
    dlascl_general(scale, 1.0, n - 1, 1, e, n - 1);

    let rcond = if rcond <= 0.0 || rcond >= 1.0 {
        DLAMCH_E
    } else {
        rcond
    };
    if n <= divide::SMALL {
        let mut vt = vec![0.0; n * n];
        small_svd::<CONTRACT>(d, e, b, &mut vt)?;
        inverse_singular_values(d, b, rcond);
        apply_right::<CONTRACT>(&vt, b);
    } else {
        divide_solve::<CONTRACT>(d, e, b, rcond)?;
    }
    dlascl_general(scale, 1.0, n, 1, b, n);
    Ok(())
}

fn inverse_singular_values(d: &[f64], b: &mut [f64], rcond: f64) {
    let cutoff = rcond * d.iter().fold(0.0, |a, x| f64_max(a, x.abs()));
    for (i, &s) in d.iter().enumerate() {
        if s.abs() <= cutoff {
            b[i] = 0.0;
        } else {
            dlascl_general(s, 1.0, 1, 1, &mut b[i..], 1);
        }
    }
}

fn apply_right<const CONTRACT: bool>(vt: &[f64], b: &mut [f64]) {
    let n = b.len();
    let mut x = vec![0.0; n];
    blocked::gemm::<CONTRACT>(true, false, n, 1, n, 1.0, vt, n, b, n, 0.0, &mut x, n);
    b.copy_from_slice(&x);
}

enum Vectors {
    Single,
    Explicit(Vec<f64>),
    Compact(Box<divide::BidiagonalVectors>),
}

fn divide_solve<const CONTRACT: bool>(
    d: &mut [f64],
    e: &mut [f64],
    b: &mut [f64],
    rcond: f64,
) -> Result<(), BackendError> {
    for value in d.iter_mut() {
        if value.abs() < DLAMCH_E {
            *value = super::copysign_lapack(DLAMCH_E, *value);
        }
    }
    let n = d.len();
    let mut ranges = Vec::new();
    let ends = (1..n)
        .filter(|&i| e[i - 1].abs() < DLAMCH_E)
        .chain([n])
        .collect::<Vec<_>>();
    let mut start = 0;
    for end in ends {
        let size = end - start;
        let range = start..end;
        let vectors = if size == 1 {
            Vectors::Single
        } else if size <= divide::SMALL {
            let mut vt = vec![0.0; size * size];
            small_svd::<CONTRACT>(
                &mut d[range.clone()],
                &mut e[range.clone()],
                &mut b[range.clone()],
                &mut vt,
            )?;
            Vectors::Explicit(vt)
        } else {
            let compact =
                divide::BidiagonalVectors::factor(&mut d[range.clone()], &mut e[range.clone()])?;
            compact.apply(true, &mut b[range.clone()]);
            Vectors::Compact(Box::new(compact))
        };
        ranges.push((range, vectors));
        start = end;
    }
    inverse_singular_values(d, b, rcond);
    for (range, vectors) in ranges {
        match vectors {
            Vectors::Single => (),
            Vectors::Explicit(vt) => apply_right::<CONTRACT>(&vt, &mut b[range]),
            Vectors::Compact(vectors) => vectors.apply(false, &mut b[range]),
        }
    }
    Ok(())
}

fn small_svd<const CONTRACT: bool>(
    d: &mut [f64],
    e: &mut [f64],
    b: &mut [f64],
    vt: &mut [f64],
) -> Result<(), BackendError> {
    let n = d.len();
    dlaset('A', n, n, 0.0, 1.0, vt, n);
    dbdsqr_upper_rhs::<CONTRACT>(n, n, 0, d, e, vt, n, &mut [], 1, b)?;
    // DLASDQ orders the singular values and the associated vectors upwards.
    for i in 0..n {
        let mut at = i;
        for j in i + 1..n {
            if d[j] < d[at] {
                at = j;
            }
        }
        if at != i {
            d.swap(i, at);
            b.swap(i, at);
            for column in vt.chunks_exact_mut(n) {
                column.swap(i, at);
            }
        }
    }
    Ok(())
}
