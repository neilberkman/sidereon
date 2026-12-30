//! Bidiagonal divide and conquer from LAPACK 3.12.1.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use super::{
    copysign_lapack, dbdsqr_upper, dgemm_nn, dlacpy, dlapy2, dlascl_general, dlasr_variable, dnrm2,
    drot_in, dswap_in, rotate_bidiagonal, BackendError, Vectors, DLAMCH_E,
};

mod compact;
mod secular;
pub(super) use compact::BidiagonalVectors;

pub(super) const SMALL: usize = 25;

/// DLASDQ for explicit singular vectors, returning singular values in ascending order.
/// The rotations of vectors that are not wanted are left out.
pub(super) fn dlasdq<const CONTRACT: bool>(
    extra_column: usize,
    d: &mut [f64],
    e: &mut [f64],
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
    vectors: Vectors,
) -> Result<(), BackendError> {
    let n = d.len();
    let m = n + extra_column;
    if extra_column != 0 {
        let (c, s) = rotate_bidiagonal::<CONTRACT>(n, d, e);
        dlasr_variable::<CONTRACT>(true, true, m, m, &c, &s, vt, ldvt);
        let (c, s) = rotate_bidiagonal::<CONTRACT>(n - 1, d, e);
        dlasr_variable::<CONTRACT>(false, true, n, n, &c, &s, u, ldu);
    }
    let rows = if vectors == Vectors::Both { n } else { 0 };
    let columns = if vectors == Vectors::Neither { 0 } else { m };
    dbdsqr_upper::<CONTRACT>(n, columns, rows, d, e, vt, ldvt, u, ldu)?;
    sort_vectors(d, u, ldu, vt, ldvt, m, false);
    Ok(())
}

/// DBDSDC scales and splits the matrix before calling DLASD0 on each block.
pub(super) fn divide_bidiagonal<const CONTRACT: bool>(
    d: &mut [f64],
    e: &mut [f64],
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
) -> Result<bool, BackendError> {
    let n = d.len();
    let scale = d
        .iter()
        .chain(&e[..n - 1])
        .fold(0.0_f64, |norm, v| norm.max(v.abs()));
    if scale == 0.0 {
        return Ok(false);
    }
    dlascl_general(scale, 1.0, n, 1, d, n);
    dlascl_general(scale, 1.0, n - 1, 1, e, n - 1);
    let epsilon = 0.9 * DLAMCH_E;
    for value in d.iter_mut() {
        if value.abs() < epsilon {
            *value = copysign_lapack(epsilon, *value);
        }
    }
    let mut start = 0;
    for i in 0..n - 1 {
        if e[i].abs() < epsilon || i == n - 2 {
            let mut end = i + 1;
            if i == n - 2 {
                if e[i].abs() >= epsilon {
                    end = n;
                } else {
                    u[(n - 1) * (ldu + 1)] = copysign_lapack(1.0, d[n - 1]);
                    vt[(n - 1) * (ldvt + 1)] = 1.0;
                    d[n - 1] = d[n - 1].abs();
                }
            }
            let size = end - start;
            let levels = split_levels(size);
            dlasd0::<CONTRACT>(
                levels,
                0,
                &mut d[start..end],
                &mut e[start..end],
                &mut u[start * (ldu + 1)..],
                ldu,
                &mut vt[start * (ldvt + 1)..],
                ldvt,
            )?;
            start = i + 1;
        }
    }
    dlascl_general(1.0, scale, n, 1, d, n);
    Ok(true)
}

pub(super) fn split_levels(size: usize) -> u32 {
    if size > SMALL {
        (size / (SMALL + 1)).ilog2() + 1
    } else {
        0
    }
}

pub(super) fn sort_vectors(
    d: &mut [f64],
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
    columns: usize,
    descending: bool,
) {
    let n = d.len();
    for i in 0..n {
        let mut best = i;
        for j in i + 1..n {
            if (descending && d[j] > d[best]) || (!descending && d[j] < d[best]) {
                best = j;
            }
        }
        if best != i {
            d.swap(i, best);
            dswap_in(n, u, i * ldu, 1, best * ldu, 1);
            dswap_in(columns, vt, i, ldvt, best, ldvt);
        }
    }
}

/// DLASD0 and the DLASDT split tree. The last child inherits SQRE from its
/// parent, while the first child always has one extra column.
fn dlasd0<const CONTRACT: bool>(
    levels: u32,
    extra_column: usize,
    d: &mut [f64],
    e: &mut [f64],
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
) -> Result<Vec<usize>, BackendError> {
    let n = d.len();
    if levels == 0 {
        dlasdq::<CONTRACT>(extra_column, d, e, u, ldu, vt, ldvt, Vectors::Both)?;
        return Ok((0..n).collect());
    }
    let left = n / 2;
    let right = left + 1;
    let (alpha, beta) = (d[left], e[left]);
    let left_order = dlasd0::<CONTRACT>(
        levels - 1,
        1,
        &mut d[..left],
        &mut e[..left],
        u,
        ldu,
        vt,
        ldvt,
    )?;
    let right_order = dlasd0::<CONTRACT>(
        levels - 1,
        extra_column,
        &mut d[right..],
        &mut e[right..],
        &mut u[right * (ldu + 1)..],
        ldu,
        &mut vt[right * (ldvt + 1)..],
        ldvt,
    )?;
    dlasd1::<CONTRACT>(
        left,
        extra_column,
        d,
        alpha,
        beta,
        u,
        ldu,
        vt,
        ldvt,
        left_order,
        right_order,
    )
}

fn merge_order(d: &[f64], split: usize, reverse_second: bool) -> Vec<usize> {
    let (mut left, mut right) = (0..split, split..d.len());
    let mut order = Vec::with_capacity(d.len());
    let right_head = |r: &std::ops::Range<usize>| {
        if reverse_second {
            r.end - 1
        } else {
            r.start
        }
    };
    while !left.is_empty() && !right.is_empty() {
        let r = right_head(&right);
        if d[left.start] <= d[r] {
            order.push(left.next().unwrap());
        } else if reverse_second {
            order.push(right.next_back().unwrap());
        } else {
            order.push(right.next().unwrap());
        }
    }
    order.extend(left);
    if reverse_second {
        order.extend(right.rev());
    } else {
        order.extend(right);
    }
    order
}

fn dlasd1<const CONTRACT: bool>(
    left: usize,
    extra_column: usize,
    d: &mut [f64],
    alpha: f64,
    beta: f64,
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
    left_order: Vec<usize>,
    right_order: Vec<usize>,
) -> Result<Vec<usize>, BackendError> {
    let n = d.len();
    d[left] = 0.0;
    let scale = d
        .iter()
        .fold(alpha.abs().max(beta.abs()), |norm, v| norm.max(v.abs()));
    dlascl_general(scale, 1.0, n, 1, d, n);
    let mut update = dlasd2::<CONTRACT>(
        left,
        extra_column,
        d,
        alpha / scale,
        beta / scale,
        u,
        ldu,
        vt,
        ldvt,
        left_order,
        right_order,
    );
    let k = update.z.len();
    dlasd3::<CONTRACT>(left, extra_column, d, u, ldu, vt, ldvt, &mut update)?;
    dlascl_general(1.0, scale, n, 1, d, n);
    Ok(merge_order(d, k, true))
}

struct SecularUpdate {
    z: Vec<f64>,
    poles: Vec<f64>,
    u2: Vec<f64>,
    vt2: Vec<f64>,
    grouped: Vec<usize>,
    counts: [usize; 4],
}

/// Deflate negligible updates and repeated poles, grouping the surviving
/// vectors by which half of the split has nonzero entries.
fn dlasd2<const CONTRACT: bool>(
    left: usize,
    extra_column: usize,
    d: &mut [f64],
    alpha: f64,
    beta: f64,
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
    left_order: Vec<usize>,
    right_order: Vec<usize>,
) -> SecularUpdate {
    let n = d.len();
    let m = n + extra_column;
    let right = left + 1;
    let first_update = alpha * vt[left + left * ldvt];
    let extra_update = if extra_column == 1 {
        beta * vt[n + right * ldvt]
    } else {
        0.0
    };
    let children: Vec<_> = left_order
        .into_iter()
        .chain(right_order.into_iter().map(|j| j + right))
        .collect();
    let child_poles: Vec<_> = children.iter().map(|&j| d[j]).collect();
    let order = merge_order(&child_poles, left, false);
    let order: Vec<_> = order.iter().map(|&j| children[j]).collect();

    let poles: Vec<_> = order.iter().map(|&j| d[j]).collect();
    let mut z: Vec<_> = order
        .iter()
        .map(|&j| {
            if j < left {
                alpha * vt[j + left * ldvt]
            } else {
                beta * vt[j + right * ldvt]
            }
        })
        .collect();
    let mut types: Vec<_> = order.iter().map(|&j| usize::from(j > left)).collect();
    let tol = (8.0 * DLAMCH_E) * poles[n - 2].abs().max(alpha.abs().max(beta.abs()));
    let (k, arranged) = deflate::<CONTRACT>(&poles, &mut z, tol, |prev, j, c, s| {
        let (p, q) = (order[prev], order[j]);
        drot_in::<CONTRACT>(n, u, p * ldu, 1, q * ldu, 1, c, s);
        drot_in::<CONTRACT>(m, vt, p, ldvt, q, ldvt, c, s);
        if types[j] != types[prev] {
            types[j] = 2;
        }
    });
    for &j in &arranged[k - 1..] {
        types[j] = 3;
    }
    let mut grouped = vec![0];
    let mut counts = [0; 4];
    for (kind, count) in counts.iter_mut().enumerate() {
        for (j, &position) in arranged.iter().enumerate() {
            if types[position] == kind {
                grouped.push(j + 1);
                *count += 1;
            }
        }
    }

    let mut u2 = vec![0.0; n * n];
    let mut vt2 = vec![0.0; m * m];
    u2[left] = 1.0;
    for j in 1..n {
        let source = order[arranged[grouped[j] - 1]];
        u2[j * n..(j + 1) * n].copy_from_slice(&u[source * ldu..source * ldu + n]);
        for col in 0..m {
            vt2[j + col * m] = vt[source + col * ldvt];
        }
    }
    let mut sigma = vec![0.0];
    sigma.extend(arranged.iter().map(|&j| poles[j]));
    if sigma[1].abs() <= tol / 2.0 {
        sigma[1] = tol / 2.0;
    }
    let head = if extra_column == 1 {
        let length = dlapy2::<CONTRACT>(first_update, extra_update);
        let (c, s, head) = if length <= tol {
            (1.0, 0.0, tol)
        } else {
            (first_update / length, extra_update / length, length)
        };
        for j in 0..right {
            vt[n + j * ldvt] = -s * vt[left + j * ldvt];
            vt2[j * m] = c * vt[left + j * ldvt];
        }
        for j in right..m {
            vt2[j * m] = s * vt[n + j * ldvt];
            vt[n + j * ldvt] *= c;
        }
        head
    } else {
        for j in 0..m {
            vt2[j * m] = vt[left + j * ldvt];
        }
        if first_update.abs() <= tol {
            tol
        } else {
            first_update
        }
    };

    if n > k {
        d[k..].copy_from_slice(&sigma[k..]);
        dlacpy('A', n, n - k, &u2[k * n..], n, &mut u[k * ldu..], ldu);
        dlacpy('A', n - k, m, &vt2[k..], m, &mut vt[k..], ldvt);
    }
    let mut update = vec![head];
    update.extend(arranged[..k - 1].iter().map(|&j| z[j]));
    sigma.truncate(k);
    SecularUpdate {
        z: update,
        poles: sigma,
        u2,
        vt2,
        grouped,
        counts,
    }
}

fn deflate<const CONTRACT: bool>(
    poles: &[f64],
    z: &mut [f64],
    tol: f64,
    mut rotate: impl FnMut(usize, usize, f64, f64),
) -> (usize, Vec<usize>) {
    let mut active = Vec::with_capacity(poles.len());
    let mut deflated = Vec::new();
    let mut previous: Option<usize> = None;
    for j in 0..poles.len() {
        if z[j].abs() <= tol {
            deflated.push(j);
            continue;
        }
        if let Some(prev) = previous {
            if (poles[j] - poles[prev]).abs() <= tol {
                let tau = dlapy2::<CONTRACT>(z[j], z[prev]);
                let c = z[j] / tau;
                let s = -z[prev] / tau;
                z[j] = tau;
                z[prev] = 0.0;
                rotate(prev, j, c, s);
                deflated.push(prev);
            } else {
                active.push(prev);
            }
        }
        previous = Some(j);
    }
    active.extend(previous);
    let k = 1 + active.len();
    active.extend(deflated.into_iter().rev());
    (k, active)
}

fn dlasd3<const CONTRACT: bool>(
    left: usize,
    extra_column: usize,
    d: &mut [f64],
    u: &mut [f64],
    ldu: usize,
    vt: &mut [f64],
    ldvt: usize,
    update: &mut SecularUpdate,
) -> Result<(), BackendError> {
    let SecularUpdate {
        z,
        poles,
        u2,
        vt2,
        grouped,
        counts,
    } = update;
    let n = d.len();
    let m = n + extra_column;
    let k = z.len();
    if k == 1 {
        d[0] = z[0].abs();
        for j in 0..m {
            vt[j * ldvt] = vt2[j * m];
        }
        for i in 0..n {
            u[i] = if z[0] > 0.0 { u2[i] } else { -u2[i] };
        }
        return Ok(());
    }

    let original = z.clone();
    let norm = dnrm2::<CONTRACT>(k, z, 1);
    dlascl_general(norm, 1.0, k, 1, z, k);
    let rho = norm * norm;
    for j in 0..k {
        d[j] = secular::dlasd4::<CONTRACT>(
            poles,
            z,
            j,
            rho,
            &mut u[j * ldu..j * ldu + k],
            &mut vt[j * ldvt..j * ldvt + k],
        )?;
    }
    for i in 0..k {
        let mut value = u[i + (k - 1) * ldu] * vt[i + (k - 1) * ldvt];
        for j in 0..k - 1 {
            let pole = poles[j + usize::from(j >= i)];
            value *= u[i + j * ldu] * vt[i + j * ldvt] / (poles[i] - pole) / (poles[i] + pole);
        }
        z[i] = copysign_lapack(value.abs().sqrt(), original[i]);
    }

    let mut q = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            vt[j + i * ldvt] = z[j] / u[j + i * ldu] / vt[j + i * ldvt];
            u[j + i * ldu] = if j == 0 {
                -1.0
            } else {
                poles[j] * vt[j + i * ldvt]
            };
        }
        let norm = dnrm2::<CONTRACT>(k, &u[i * ldu..], 1);
        for j in 0..k {
            q[j + i * k] = u[grouped[j] + i * ldu] / norm;
        }
    }
    let right = left + 1;
    let [left_count, right_count, both_count, _] = *counts;
    let both_start = 1 + left_count + right_count;
    if k == 2 {
        dgemm_nn::<CONTRACT>(n, k, k, 1.0, u2, n, &q, k, 0.0, u, ldu);
    } else {
        if left_count != 0 {
            dgemm_nn::<CONTRACT>(
                left,
                k,
                left_count,
                1.0,
                &u2[n..],
                n,
                &q[1..],
                k,
                0.0,
                u,
                ldu,
            );
        }
        if both_count != 0 {
            let beta = if left_count != 0 { 1.0 } else { 0.0 };
            dgemm_nn::<CONTRACT>(
                left,
                k,
                both_count,
                1.0,
                &u2[both_start * n..],
                n,
                &q[both_start..],
                k,
                beta,
                u,
                ldu,
            );
        } else if left_count == 0 {
            dlacpy('A', left, k, u2, n, u, ldu);
        }
        for j in 0..k {
            u[left + j * ldu] = q[j * k];
        }
        let start = 1 + left_count;
        dgemm_nn::<CONTRACT>(
            n - right,
            k,
            right_count + both_count,
            1.0,
            &u2[right + start * n..],
            n,
            &q[start..],
            k,
            0.0,
            &mut u[right..],
            ldu,
        );
    }

    for i in 0..k {
        let norm = dnrm2::<CONTRACT>(k, &vt[i * ldvt..], 1);
        for j in 0..k {
            q[i + j * k] = vt[grouped[j] + i * ldvt] / norm;
        }
    }
    if k == 2 {
        dgemm_nn::<CONTRACT>(k, m, k, 1.0, &q, k, vt2, m, 0.0, vt, ldvt);
    } else {
        dgemm_nn::<CONTRACT>(k, right, 1 + left_count, 1.0, &q, k, vt2, m, 0.0, vt, ldvt);
        if both_count != 0 {
            dgemm_nn::<CONTRACT>(
                k,
                right,
                both_count,
                1.0,
                &q[both_start * k..],
                k,
                &vt2[both_start..],
                m,
                1.0,
                vt,
                ldvt,
            );
        }
        if left_count != 0 {
            q.copy_within(..k, left_count * k);
            for j in right..m {
                vt2[left_count + j * m] = vt2[j * m];
            }
        }
        dgemm_nn::<CONTRACT>(
            k,
            m - right,
            1 + right_count + both_count,
            1.0,
            &q[left_count * k..],
            k,
            &vt2[right * m + left_count..],
            m,
            0.0,
            &mut vt[right * ldvt..],
            ldvt,
        );
    }
    Ok(())
}
