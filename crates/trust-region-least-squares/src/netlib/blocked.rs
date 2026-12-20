//! Blocked Householder transformations for the thin SVD.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use super::multiply_add;
use super::{dgelq2, dgemm_nn, dgeqr2, dorg2r, dorgl2, dorm2r, dorml2};

pub(super) const BLOCK: usize = 32;
const CROSSOVER: usize = 128;
const TRIANGULAR_WORKSPACE: usize = 65 * 64;

/// DGEMM with one or both operands transposed.
pub(super) fn gemm<const CONTRACT: bool>(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    if !trans_a && !trans_b {
        dgemm_nn::<CONTRACT>(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
        return;
    }
    if m == 0 || n == 0 || (k == 0 && beta == 1.0) {
        return;
    }
    for j in 0..n {
        let c = &mut c[j * ldc..j * ldc + m];
        if trans_a {
            for i in 0..m {
                let mut temp = 0.0;
                for l in 0..k {
                    let b = if trans_b {
                        b[j + l * ldb]
                    } else {
                        b[l + j * ldb]
                    };
                    temp = multiply_add::<CONTRACT>(a[l + i * lda], b, temp);
                }
                c[i] = if beta == 0.0 {
                    alpha * temp
                } else {
                    multiply_add::<CONTRACT>(alpha, temp, beta * c[i])
                };
            }
        } else {
            for l in 0..k {
                let temp = alpha * b[j + l * ldb];
                for i in 0..m {
                    c[i] = multiply_add::<CONTRACT>(temp, a[i + l * lda], c[i]);
                }
            }
        }
    }
}

fn trmm_left_upper<const CONTRACT: bool>(
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) {
    for j in 0..n {
        let b = &mut b[j * ldb..j * ldb + m];
        for k in 0..m {
            if b[k] != 0.0 {
                let temp = alpha * b[k];
                for i in 0..k {
                    b[i] = multiply_add::<CONTRACT>(temp, a[i + k * lda], b[i]);
                }
                b[k] = temp * a[k + k * lda];
            }
        }
    }
}

fn trmm_right<const CONTRACT: bool>(
    upper: bool,
    trans: bool,
    unit: bool,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) {
    let mut step = |j: usize| {
        let terms = if upper { 0..j } else { j + 1..n };
        let diagonal = if unit { 1.0 } else { a[j * (lda + 1)] };
        let update = |b: &mut [f64], k: usize| {
            let temp = a[k + j * lda];
            if temp != 0.0 {
                let (src, dest) = if trans { (j, k) } else { (k, j) };
                for i in 0..m {
                    b[i + dest * ldb] =
                        multiply_add::<CONTRACT>(temp, b[i + src * ldb], b[i + dest * ldb]);
                }
            }
        };
        if trans {
            for k in terms.clone() {
                update(b, k);
            }
        }
        if !trans || diagonal != 1.0 {
            for i in 0..m {
                b[i + j * ldb] *= diagonal;
            }
        }
        if !trans {
            for k in terms {
                update(b, k);
            }
        }
    };
    if upper == trans {
        for j in 0..n {
            step(j);
        }
    } else {
        for j in (0..n).rev() {
            step(j);
        }
    }
}

/// DLARFT forms the upper-triangular T for forward columnwise or rowwise V.
fn dlarft<const CONTRACT: bool>(
    rowwise: bool,
    n: usize,
    v: &[f64],
    ldv: usize,
    tau: &[f64],
    t: &mut [f64],
    ldt: usize,
) {
    let k = tau.len();
    if k == 1 {
        t[0] = tau[0];
        return;
    }
    let split = k / 2;
    let rest = k - split;
    let v2 = &v[split * (ldv + 1)..];
    let (t1, right) = t.split_at_mut(split * ldt);
    dlarft::<CONTRACT>(rowwise, n, v, ldv, &tau[..split], t1, ldt);
    dlarft::<CONTRACT>(
        rowwise,
        n - split,
        v2,
        ldv,
        &tau[split..],
        &mut right[split..],
        ldt,
    );

    for j in 0..rest {
        for i in 0..split {
            right[i + j * ldt] = if rowwise {
                v[i + (split + j) * ldv]
            } else {
                v[split + j + i * ldv]
            };
        }
    }
    trmm_right::<CONTRACT>(rowwise, rowwise, true, split, rest, v2, ldv, right, ldt);
    if n > k {
        let (first, second) = if rowwise {
            (k * ldv, k * ldv + split)
        } else {
            (k, k + split * ldv)
        };
        gemm::<CONTRACT>(
            !rowwise,
            rowwise,
            split,
            rest,
            n - k,
            1.0,
            &v[first..],
            ldv,
            &v[second..],
            ldv,
            1.0,
            right,
            ldt,
        );
    }
    trmm_left_upper::<CONTRACT>(split, rest, -1.0, t1, ldt, right, ldt);
    let bottom: Vec<_> = (0..rest)
        .flat_map(|j| {
            let start = split + j * ldt;
            right[start..start + rest].iter().copied()
        })
        .collect();
    trmm_right::<CONTRACT>(true, false, false, split, rest, &bottom, rest, right, ldt);
}

/// DLARFB applies a forward block reflector while keeping the triangular and
/// rectangular updates in the reference BLAS order.
fn dlarfb<const CONTRACT: bool>(
    rowwise: bool,
    left: bool,
    trans: bool,
    m: usize,
    n: usize,
    k: usize,
    v: &[f64],
    ldv: usize,
    t: &[f64],
    c: &mut [f64],
    ldc: usize,
) {
    let (rows, order) = if left { (n, m) } else { (m, n) };
    let mut w = vec![0.0; rows * k];
    for j in 0..k {
        for i in 0..rows {
            w[i + j * rows] = if left { c[j + i * ldc] } else { c[i + j * ldc] };
        }
    }
    trmm_right::<CONTRACT>(rowwise, rowwise, true, rows, k, v, ldv, &mut w, rows);
    let tail = if rowwise { k * ldv } else { k };
    let c_tail = if left { k } else { k * ldc };
    if order > k {
        gemm::<CONTRACT>(
            left,
            rowwise,
            rows,
            k,
            order - k,
            1.0,
            &c[c_tail..],
            ldc,
            &v[tail..],
            ldv,
            1.0,
            &mut w,
            rows,
        );
    }
    trmm_right::<CONTRACT>(true, trans ^ left, false, rows, k, t, k, &mut w, rows);
    if order > k {
        if left {
            gemm::<CONTRACT>(
                rowwise,
                true,
                m - k,
                n,
                k,
                -1.0,
                &v[tail..],
                ldv,
                &w,
                rows,
                1.0,
                &mut c[c_tail..],
                ldc,
            );
        } else {
            gemm::<CONTRACT>(
                false,
                !rowwise,
                m,
                n - k,
                k,
                -1.0,
                &w,
                rows,
                &v[tail..],
                ldv,
                1.0,
                &mut c[c_tail..],
                ldc,
            );
        }
    }
    trmm_right::<CONTRACT>(rowwise, !rowwise, true, rows, k, v, ldv, &mut w, rows);
    for j in 0..k {
        for i in 0..rows {
            let index = if left { j + i * ldc } else { i + j * ldc };
            c[index] -= w[i + j * rows];
        }
    }
}

fn apply_block<const CONTRACT: bool>(
    rowwise: bool,
    left: bool,
    trans: bool,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
) {
    let k = tau.len();
    let mut t = vec![0.0; k * k];
    dlarft::<CONTRACT>(rowwise, if left { m } else { n }, a, lda, tau, &mut t, k);
    dlarfb::<CONTRACT>(rowwise, left, trans, m, n, k, a, lda, &t, c, ldc);
}

/// DORMQR or DORMLQ with the workspace available to the caller.
pub(super) fn apply<const CONTRACT: bool>(
    rowwise: bool,
    left: bool,
    trans: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    workspace_budget: usize,
    work: &mut [f64],
) {
    let width = if left { n } else { m };
    let block = BLOCK.min(workspace_budget.saturating_sub(TRIANGULAR_WORKSPACE) / width);
    if block < 2 || k <= BLOCK {
        let unblocked = if rowwise {
            dorml2::<CONTRACT>
        } else {
            dorm2r::<CONTRACT>
        };
        unblocked(left, trans, m, n, k, a, lda, tau, c, ldc, work);
        return;
    }
    let order = (0..k).step_by(block);
    let mut step = |i| {
        let end = k.min(i + block);
        let (m, n, offset) = if left {
            (m - i, n, i)
        } else {
            (m, n - i, i * ldc)
        };
        apply_block::<CONTRACT>(
            rowwise,
            left,
            trans ^ rowwise,
            m,
            n,
            &a[i * (lda + 1)..],
            lda,
            &tau[i..end],
            &mut c[offset..],
            ldc,
        );
    };
    if left == (trans ^ rowwise) {
        order.for_each(&mut step);
    } else {
        order.rev().for_each(&mut step);
    }
}

/// DGEQRF or DGELQF with their common block size and crossover.
pub(super) fn factor<const CONTRACT: bool>(
    rowwise: bool,
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    tau: &mut [f64],
    work: &mut [f64],
) {
    let k = m.min(n);
    let unblocked = if rowwise {
        dgelq2::<CONTRACT>
    } else {
        dgeqr2::<CONTRACT>
    };
    let mut i = 0;
    while i < k.saturating_sub(CROSSOVER) {
        let ib = BLOCK.min(k - i);
        let diagonal = i * (lda + 1);
        if rowwise {
            unblocked(
                ib,
                n - i,
                &mut a[diagonal..],
                lda,
                &mut tau[i..i + ib],
                work,
            );
            let v = a[diagonal..].to_vec();
            apply_block::<CONTRACT>(
                true,
                false,
                false,
                m - i - ib,
                n - i,
                &v,
                lda,
                &tau[i..i + ib],
                &mut a[diagonal + ib..],
                lda,
            );
        } else {
            unblocked(
                m - i,
                ib,
                &mut a[diagonal..],
                lda,
                &mut tau[i..i + ib],
                work,
            );
            let (panel, trailing) = a.split_at_mut((i + ib) * lda);
            apply_block::<CONTRACT>(
                false,
                true,
                true,
                m - i,
                n - i - ib,
                &panel[diagonal..],
                lda,
                &tau[i..i + ib],
                &mut trailing[i..],
                lda,
            );
        }
        i += ib;
    }
    unblocked(
        m - i,
        n - i,
        &mut a[i * (lda + 1)..],
        lda,
        &mut tau[i..],
        work,
    );
}

/// DORGQR or DORGLQ generates the thin orthogonal factor.
pub(super) fn generate<const CONTRACT: bool>(
    rowwise: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    work: &mut [f64],
) {
    let unblocked = if rowwise {
        dorgl2::<CONTRACT>
    } else {
        dorg2r::<CONTRACT>
    };
    let first_unblocked = k.saturating_sub(CROSSOVER).div_ceil(BLOCK) * BLOCK;
    let i = first_unblocked;
    for col in 0..n {
        for row in 0..m {
            if (rowwise && row >= i && col < i) || (!rowwise && row < i && col >= i) {
                a[row + col * lda] = 0.0;
            }
        }
    }
    unblocked(
        m - i,
        n - i,
        k - i,
        &mut a[i * (lda + 1)..],
        lda,
        &tau[i..],
        work,
    );
    for i in (0..first_unblocked).step_by(BLOCK).rev() {
        let ib = BLOCK.min(k - i);
        let diagonal = i * (lda + 1);
        if rowwise {
            let v = a[diagonal..].to_vec();
            apply_block::<CONTRACT>(
                true,
                false,
                true,
                m - i - ib,
                n - i,
                &v,
                lda,
                &tau[i..i + ib],
                &mut a[diagonal + ib..],
                lda,
            );
            unblocked(
                ib,
                n - i,
                ib,
                &mut a[diagonal..],
                lda,
                &tau[i..i + ib],
                work,
            );
            for col in 0..i {
                a[col * lda + i..col * lda + i + ib].fill(0.0);
            }
        } else {
            let (panel, trailing) = a.split_at_mut((i + ib) * lda);
            apply_block::<CONTRACT>(
                false,
                true,
                false,
                m - i,
                n - i - ib,
                &panel[diagonal..],
                lda,
                &tau[i..i + ib],
                &mut trailing[i..],
                lda,
            );
            unblocked(
                m - i,
                ib,
                ib,
                &mut a[diagonal..],
                lda,
                &tau[i..i + ib],
                work,
            );
            for col in i..i + ib {
                a[col * lda..col * lda + i].fill(0.0);
            }
        }
    }
}

/// DGEBRD uses a DLABRD panel and two matrix products per block.
pub(super) fn bidiagonalize<const CONTRACT: bool>(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    d: &mut [f64],
    e: &mut [f64],
    tauq: &mut [f64],
    taup: &mut [f64],
    work: &mut [f64],
) {
    let k = m.min(n);
    let mut i = 0;
    while i < k.saturating_sub(CROSSOVER) {
        let mut panel =
            BidiagonalPanel::<CONTRACT>::new(m - i, n - i, &mut a[i * (lda + 1)..], lda);
        for j in 0..BLOCK {
            let (diag, off, q, p) = if m >= n {
                panel.upper(j)
            } else {
                panel.lower(j)
            };
            (d[i + j], e[i + j], tauq[i + j], taup[i + j]) = (diag, off, q, p);
        }
        panel.update_trailing();
        for j in 0..BLOCK {
            panel.a[j * (lda + 1)] = d[i + j];
            let offset = if m >= n { lda } else { 1 };
            panel.a[j * (lda + 1) + offset] = e[i + j];
        }
        i += BLOCK;
    }
    super::dgebd2::<CONTRACT>(
        m - i,
        n - i,
        &mut a[i * (lda + 1)..],
        lda,
        &mut d[i..],
        &mut e[i..],
        &mut tauq[i..],
        &mut taup[i..],
        work,
    );
}

struct BidiagonalPanel<'a, const CONTRACT: bool> {
    m: usize,
    n: usize,
    a: &'a mut [f64],
    lda: usize,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl<'a, const CONTRACT: bool> BidiagonalPanel<'a, CONTRACT> {
    fn new(m: usize, n: usize, a: &'a mut [f64], lda: usize) -> Self {
        Self {
            m,
            n,
            a,
            lda,
            x: vec![0.0; m * BLOCK],
            y: vec![0.0; n * BLOCK],
        }
    }

    fn update_trailing(&mut self) {
        let Self { m, n, a, lda, x, y } = self;
        let ld = *lda;
        let (panel, rest) = a.split_at_mut(BLOCK * ld);
        let mut row_panel = vec![0.0; BLOCK * (*n - BLOCK)];
        for j in 0..*n - BLOCK {
            row_panel[j * BLOCK..(j + 1) * BLOCK].copy_from_slice(&rest[j * ld..j * ld + BLOCK]);
        }
        gemm::<CONTRACT>(
            false,
            true,
            *m - BLOCK,
            *n - BLOCK,
            BLOCK,
            -1.0,
            &panel[BLOCK..],
            ld,
            &y[BLOCK..],
            *n,
            1.0,
            &mut rest[BLOCK..],
            ld,
        );
        dgemm_nn::<CONTRACT>(
            *m - BLOCK,
            *n - BLOCK,
            BLOCK,
            -1.0,
            &x[BLOCK..],
            *m,
            &row_panel,
            BLOCK,
            1.0,
            &mut rest[BLOCK..],
            ld,
        );
    }

    /// One column and one row of the upper bidiagonal reduction.
    fn upper(&mut self, i: usize) -> (f64, f64, f64, f64) {
        use super::{dgemv, dlarfg, dscal};
        let Self { m, n, a, lda, x, y } = self;
        let (m, n, ld) = (*m, *n, *lda);
        let (xp, xc) = x.split_at_mut(i * m);
        let (yp, yc) = y.split_at_mut(i * n);
        let (a_left, a_right) = a.split_at_mut(i * ld);
        let mut column = a_right[..m].to_vec();
        let (head, tail) = column.split_at_mut(i);
        dgemv::<CONTRACT>(
            false,
            m - i,
            i,
            -1.0,
            after(a_left, i),
            ld,
            after(yp, i),
            n,
            1.0,
            tail,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            m - i,
            i,
            -1.0,
            after(xp, i),
            m,
            head,
            1,
            1.0,
            tail,
            1,
        );
        let mut diagonal_value = column[i];
        let tauq = dlarfg::<CONTRACT>(m - i, &mut diagonal_value, &mut column[i + 1..], 1);
        column[i] = 1.0;
        a_right[..m].copy_from_slice(&column);
        let (a_column, a_tail) = a_right.split_at_mut(ld);
        let (y_head, y_tail) = yc[..n].split_at_mut(i + 1);
        dgemv::<CONTRACT>(
            true,
            m - i,
            n - i - 1,
            1.0,
            &a_tail[i..],
            ld,
            &column[i..],
            1,
            0.0,
            y_tail,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            m - i,
            i,
            1.0,
            after(a_left, i),
            ld,
            &column[i..],
            1,
            0.0,
            y_head,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            n - i - 1,
            i,
            -1.0,
            after(yp, i + 1),
            n,
            y_head,
            1,
            1.0,
            y_tail,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            m - i,
            i,
            1.0,
            after(xp, i),
            m,
            &column[i..],
            1,
            0.0,
            y_head,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            i,
            n - i - 1,
            -1.0,
            a_tail,
            ld,
            y_head,
            1,
            1.0,
            y_tail,
            1,
        );
        dscal(n - i - 1, tauq, y_tail, 1);
        let mut row: Vec<_> = (0..n - i - 1).map(|j| a_tail[i + j * ld]).collect();
        let mut row_head: Vec<_> = (0..i).map(|j| a_left[i + j * ld]).collect();
        row_head.push(a_column[i]);
        let mut y_panel = yp.to_vec();
        y_panel.extend_from_slice(&yc[..n]);
        dgemv::<CONTRACT>(
            false,
            n - i - 1,
            i + 1,
            -1.0,
            &y_panel[i + 1..],
            n,
            &row_head,
            1,
            1.0,
            &mut row,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            i,
            n - i - 1,
            -1.0,
            a_tail,
            ld,
            after(xp, i),
            m,
            1.0,
            &mut row,
            1,
        );
        let mut off_diagonal = row[0];
        let taup = dlarfg::<CONTRACT>(n - i - 1, &mut off_diagonal, &mut row[1..], 1);
        row[0] = 1.0;
        for (j, &value) in row.iter().enumerate() {
            a_tail[i + j * ld] = value;
        }

        let (x_head, x_tail) = xc[..m].split_at_mut(i + 1);
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            n - i - 1,
            1.0,
            &a_tail[i + 1..],
            ld,
            &row,
            1,
            0.0,
            x_tail,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            n - i - 1,
            i + 1,
            1.0,
            &y_panel[i + 1..],
            n,
            &row,
            1,
            0.0,
            x_head,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            i,
            -1.0,
            after(a_left, i + 1),
            ld,
            x_head,
            1,
            1.0,
            x_tail,
            1,
        );
        for j in 0..m - i - 1 {
            x_tail[j] = multiply_add::<CONTRACT>(-x_head[i], column[i + 1 + j], x_tail[j]);
        }
        dgemv::<CONTRACT>(
            false,
            i,
            n - i - 1,
            1.0,
            a_tail,
            ld,
            &row,
            1,
            0.0,
            x_head,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            i,
            -1.0,
            after(xp, i + 1),
            m,
            x_head,
            1,
            1.0,
            x_tail,
            1,
        );
        dscal(m - i - 1, taup, x_tail, 1);
        (diagonal_value, off_diagonal, tauq, taup)
    }

    /// One row and one column of the lower bidiagonal reduction.
    fn lower(&mut self, i: usize) -> (f64, f64, f64, f64) {
        use super::{dgemv, dlarfg, dscal};
        let Self { m, n, a, lda, x, y } = self;
        let (m, n, ld) = (*m, *n, *lda);
        let (xp, xc) = x.split_at_mut(i * m);
        let (yp, yc) = y.split_at_mut(i * n);
        let (a_left, a_right) = a.split_at_mut(i * ld);
        let mut row: Vec<_> = (0..n - i).map(|j| a_right[i + j * ld]).collect();
        dgemv::<CONTRACT>(
            false,
            n - i,
            i,
            -1.0,
            after(yp, i),
            n,
            after(a_left, i),
            ld,
            1.0,
            &mut row,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            i,
            n - i,
            -1.0,
            a_right,
            ld,
            after(xp, i),
            m,
            1.0,
            &mut row,
            1,
        );
        let mut diagonal = row[0];
        let taup = dlarfg::<CONTRACT>(n - i, &mut diagonal, &mut row[1..], 1);
        row[0] = 1.0;
        for (j, &value) in row.iter().enumerate() {
            a_right[i + j * ld] = value;
        }
        let (x_head, x_tail) = xc[..m].split_at_mut(i + 1);
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            n - i,
            1.0,
            &a_right[i + 1..],
            ld,
            &row,
            1,
            0.0,
            x_tail,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            n - i,
            i,
            1.0,
            after(yp, i),
            n,
            &row,
            1,
            0.0,
            x_head,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            i,
            -1.0,
            after(a_left, i + 1),
            ld,
            x_head,
            1,
            1.0,
            x_tail,
            1,
        );
        dgemv::<CONTRACT>(false, i, n - i, 1.0, a_right, ld, &row, 1, 0.0, x_head, 1);
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            i,
            -1.0,
            after(xp, i + 1),
            m,
            x_head,
            1,
            1.0,
            x_tail,
            1,
        );
        dscal(m - i - 1, taup, x_tail, 1);

        let (a_column, a_tail) = a_right.split_at_mut(ld);
        let mut column = a_column[..m].to_vec();
        let (col_head, col_tail) = column.split_at_mut(i + 1);
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            i,
            -1.0,
            after(a_left, i + 1),
            ld,
            after(yp, i),
            n,
            1.0,
            col_tail,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            m - i - 1,
            i,
            -1.0,
            after(xp, i + 1),
            m,
            col_head,
            1,
            1.0,
            col_tail,
            1,
        );
        for j in 0..m - i - 1 {
            col_tail[j] = multiply_add::<CONTRACT>(-col_head[i], x_tail[j], col_tail[j]);
        }
        let mut off_diagonal = col_tail[0];
        let tauq = dlarfg::<CONTRACT>(m - i - 1, &mut off_diagonal, &mut col_tail[1..], 1);
        col_tail[0] = 1.0;
        a_column[..m].copy_from_slice(&column);

        let (y_head, y_tail) = yc[..n].split_at_mut(i + 1);
        dgemv::<CONTRACT>(
            true,
            m - i - 1,
            n - i - 1,
            1.0,
            &a_tail[i + 1..],
            ld,
            &column[i + 1..],
            1,
            0.0,
            y_tail,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            m - i - 1,
            i,
            1.0,
            after(a_left, i + 1),
            ld,
            &column[i + 1..],
            1,
            0.0,
            y_head,
            1,
        );
        dgemv::<CONTRACT>(
            false,
            n - i - 1,
            i,
            -1.0,
            after(yp, i + 1),
            n,
            y_head,
            1,
            1.0,
            y_tail,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            m - i - 1,
            i,
            1.0,
            after(xp, i + 1),
            m,
            &column[i + 1..],
            1,
            0.0,
            y_head,
            1,
        );
        dgemv::<CONTRACT>(
            true,
            m - i - 1,
            1,
            1.0,
            x_tail,
            m,
            &column[i + 1..],
            1,
            0.0,
            &mut y_head[i..],
            1,
        );
        dgemv::<CONTRACT>(
            true,
            i + 1,
            n - i - 1,
            -1.0,
            a_tail,
            ld,
            y_head,
            1,
            1.0,
            y_tail,
            1,
        );
        dscal(n - i - 1, tauq, y_tail, 1);
        (diagonal, off_diagonal, tauq, taup)
    }
}

/// A zero-width panel has no storage, including for an offset into its rows.
fn after(values: &[f64], start: usize) -> &[f64] {
    &values[start.min(values.len())..]
}
