//! DLASDA compact singular vectors, with DLASD6–DLASD8 secular updates.

use super::{
    deflate, dlasdq, merge_order, secular, split_levels, BackendError, Vectors, DLAMCH_E, SMALL,
};
use crate::netlib::{copysign_lapack, ddot, dlapy2, dlascl_general, dlaset, dnrm2, drot_in};

pub(in crate::netlib) struct BidiagonalVectors {
    vectors: CompactVectors,
    n: usize,
    levels: usize,
}

impl BidiagonalVectors {
    pub(in crate::netlib) fn factor(d: &mut [f64], e: &mut [f64]) -> Result<Self, BackendError> {
        let n = d.len();
        Ok(Self {
            vectors: dlasda(d, e, 0)?,
            n,
            levels: split_levels(n) as usize,
        })
    }

    pub(in crate::netlib) fn apply(&self, transpose_left: bool, values: &mut [f64]) {
        self.apply_node(transpose_left, values, 0, 0, 1);
    }

    fn apply_node(
        &self,
        left: bool,
        values: &mut [f64],
        start: usize,
        position: usize,
        level: usize,
    ) {
        let stride = self.n;
        let extra = usize::from(!left && position + 1 != 1 << (level - 1));
        if level > self.levels {
            let matrix = if left {
                &self.vectors.u
            } else {
                &self.vectors.vt
            };
            let input = values.to_vec();
            for (i, output) in values.iter_mut().enumerate() {
                *output = ddot::<true>(input.len(), &matrix[start + i * stride..], 1, &input, 1);
            }
            return;
        }
        let n = values.len() - extra;
        let center = n / 2;
        let index = (1 << level) - 2 - position;
        let single = start + (level - 1) * stride;
        let double = start + (level - 1) * stride * 2;
        let children = |values: &mut [f64]| {
            self.apply_node(
                left,
                &mut values[..if left { center } else { center + 1 }],
                start,
                position * 2,
                level + 1,
            );
            self.apply_node(
                left,
                &mut values[center + 1..],
                start + center + 1,
                position * 2 + 1,
                level + 1,
            );
        };
        if left {
            children(values);
        }
        self.apply_merge(left, values, index, single, double, center, extra);
        if !left {
            children(values);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_merge(
        &self,
        left: bool,
        b: &mut [f64],
        node: usize,
        single: usize,
        double: usize,
        center: usize,
        extra: usize,
    ) {
        let v = &self.vectors;
        let stride = self.n;
        let n = b.len() - extra;
        let k = v.ranks[node];
        let z = &v.updates[single..single + k];
        let poles = &v.poles[double..double + k];
        let old = &v.poles[double + stride..double + stride + k];
        let dl = &v.left_distances[single..single + k];
        let dr = &v.right_distances[double..double + k];
        let norms = &v.right_distances[double + stride..double + stride + k];
        let perm = &v.permutations[single + 1..single + n];
        let rotate = |i: usize, reverse: bool, values: &mut [f64]| {
            let p = v.givens_columns[double + stride + i] - 1;
            let q = v.givens_columns[double + i] - 1;
            let c = v.givens_values[double + stride + i];
            let s = v.givens_values[double + i];
            drot_in::<true>(1, values, p, 1, q, 1, c, if reverse { -s } else { s });
        };
        let mut scratch = b.to_vec();
        let mut work = vec![0.0; k];
        if left {
            for i in 0..v.givens_counts[node] {
                rotate(i, false, b);
            }
            scratch[0] = b[center];
            for (i, &p) in perm.iter().enumerate() {
                scratch[i + 1] = b[p - 1];
            }
            if k == 1 {
                b[0] = if z[0] < 0.0 { -scratch[0] } else { scratch[0] };
            } else {
                for j in 0..k {
                    for i in 0..k {
                        work[i] = if z[i] == 0.0 || old[i] == 0.0 {
                            0.0
                        } else if i == j {
                            -old[i] * z[i] / dl[j] / (old[i] + poles[j])
                        } else if i < j {
                            old[i] * z[i] / ((old[i] - old[j]) - dl[j]) / (old[i] + poles[j])
                        } else {
                            old[i] * z[i] / ((old[i] - old[j + 1]) - dr[j]) / (old[i] + poles[j])
                        };
                    }
                    work[0] = -1.0;
                    let norm = dnrm2::<true>(k, &work, 1);
                    b[j] = ddot::<true>(k, &scratch, 1, &work, 1);
                    dlascl_general(norm, 1.0, 1, 1, &mut b[j..], 1);
                }
            }
            b[k..n].copy_from_slice(&scratch[k..n]);
        } else {
            if k > 1 {
                for j in 0..k {
                    for i in 0..k {
                        work[i] = if z[j] == 0.0 {
                            0.0
                        } else if i == j {
                            -z[j] / dl[j] / (old[j] + poles[i]) / norms[i]
                        } else if i < j {
                            z[j] / ((old[j] - old[i + 1]) - dr[i]) / (old[j] + poles[i]) / norms[i]
                        } else {
                            z[j] / ((old[j] - old[i]) - dl[i]) / (old[j] + poles[i]) / norms[i]
                        };
                    }
                    scratch[j] = ddot::<true>(k, b, 1, &work, 1);
                }
            }
            if extra == 1 {
                drot_in::<true>(
                    1,
                    &mut scratch,
                    0,
                    1,
                    n,
                    1,
                    v.null_cosines[node],
                    v.null_sines[node],
                );
                b[n] = scratch[n];
            }
            b[center] = scratch[0];
            for (i, &p) in perm.iter().enumerate() {
                b[p - 1] = scratch[i + 1];
            }
            for i in (0..v.givens_counts[node]).rev() {
                rotate(i, true, b);
            }
        }
    }
}

struct CompactVectors {
    u: Vec<f64>,
    vt: Vec<f64>,
    ranks: Vec<usize>,
    permutations: Vec<usize>,
    givens_counts: Vec<usize>,
    givens_columns: Vec<usize>,
    givens_values: Vec<f64>,
    null_cosines: Vec<f64>,
    null_sines: Vec<f64>,
    poles: Vec<f64>,
    left_distances: Vec<f64>,
    right_distances: Vec<f64>,
    updates: Vec<f64>,
}

struct Ends {
    first: Vec<f64>,
    last: Vec<f64>,
    order: Vec<usize>,
}

fn dlasda(
    d: &mut [f64],
    e: &mut [f64],
    extra_column: usize,
) -> Result<CompactVectors, BackendError> {
    let n = d.len();
    let m = n + extra_column;
    let levels = split_levels(n) as usize;
    let mut out = CompactVectors {
        u: vec![0.0; m * SMALL],
        vt: vec![0.0; m * (SMALL + 1)],
        ranks: vec![0; n],
        permutations: vec![0; n * levels],
        givens_counts: vec![0; n],
        givens_columns: vec![0; 2 * n * levels],
        givens_values: vec![0.0; 2 * m * levels],
        null_cosines: vec![0.0; n],
        null_sines: vec![0.0; n],
        poles: vec![0.0; 2 * m * levels],
        left_distances: vec![0.0; m * levels],
        right_distances: vec![0.0; 2 * m * levels],
        updates: vec![0.0; m * levels],
    };
    compact_node(d, e, extra_column, 0, 1, 0, levels, m, n, &mut out)?;
    Ok(out)
}

fn compact_node(
    d: &mut [f64],
    e: &mut [f64],
    extra_column: usize,
    start: usize,
    level: usize,
    position: usize,
    levels: usize,
    ldu: usize,
    ldi: usize,
    out: &mut CompactVectors,
) -> Result<Ends, BackendError> {
    let n = d.len();
    let m = n + extra_column;
    if level > levels {
        let u = &mut out.u[start..];
        let vt = &mut out.vt[start..];
        dlaset('A', n, n, 0.0, 1.0, u, ldu);
        dlaset('A', m, m, 0.0, 1.0, vt, ldu);
        dlasdq::<true>(extra_column, d, e, u, ldu, vt, ldu, Vectors::Both)?;
        return Ok(Ends {
            first: vt[..m].to_vec(),
            last: vt[(m - 1) * ldu..(m - 1) * ldu + m].to_vec(),
            order: (0..n).collect(),
        });
    }
    let left = n / 2;
    let right = left + 1;
    let alpha = d[left];
    let beta = e[left];
    let left_ends = compact_node(
        &mut d[..left],
        &mut e[..left],
        1,
        start,
        level + 1,
        position * 2,
        levels,
        ldu,
        ldi,
        out,
    )?;
    let right_ends = compact_node(
        &mut d[right..],
        &mut e[right..],
        extra_column,
        start + right,
        level + 1,
        position * 2 + 1,
        levels,
        ldu,
        ldi,
        out,
    )?;
    let node = (1 << level) - 2 - position;
    let one = start + (level - 1) * ldu;
    let two = start + (level - 1) * 2 * ldu;
    let ione = start + (level - 1) * ldi;
    let itwo = start + (level - 1) * 2 * ldi;
    let (mut ends, mut update, scale) = dlasd6(d, alpha, beta, left_ends, right_ends);
    let k = update.z.len();
    out.ranks[node] = k;
    out.permutations[ione + 1..ione + n].copy_from_slice(&update.permutation);
    out.givens_counts[node] = update.rotations.len();
    for (j, &(p, q, c, s)) in update.rotations.iter().enumerate() {
        out.givens_columns[itwo + j] = q + 1;
        out.givens_columns[itwo + ldi + j] = p + 1;
        out.givens_values[two + j] = s;
        out.givens_values[two + ldu + j] = c;
    }
    if let Some((cosine, sine)) = update
        .null_rotation
        .or_else(|| update.rotations.last().map(|&(_, _, c, s)| (c, s)))
    {
        out.null_cosines[node] = cosine;
        out.null_sines[node] = sine;
    }
    let (difl, difr, normalizers) = dlasd8(&mut d[..k], &mut update, &mut ends)?;
    out.left_distances[one..one + difl.len()].copy_from_slice(&difl);
    out.right_distances[two..two + difr.len()].copy_from_slice(&difr);
    out.right_distances[two + ldu..two + ldu + k].copy_from_slice(&normalizers);
    out.poles[two..two + k].copy_from_slice(&d[..k]);
    out.poles[two + ldu..two + ldu + k].copy_from_slice(&update.poles);
    out.updates[one..one + k].copy_from_slice(&update.z);
    out.updates[one + k..one + m].copy_from_slice(&update.deflated);
    dlascl_general(1.0, scale, n, 1, d, n);
    ends.order = merge_order(d, k, true);
    Ok(ends)
}

struct Update {
    poles: Vec<f64>,
    z: Vec<f64>,
    deflated: Vec<f64>,
    permutation: Vec<usize>,
    rotations: Vec<(usize, usize, f64, f64)>,
    null_rotation: Option<(f64, f64)>,
}

/// Scale the secular problem and deflate poles for the endpoint updates.
fn dlasd6(d: &mut [f64], alpha: f64, beta: f64, left: Ends, right: Ends) -> (Ends, Update, f64) {
    let n = d.len();
    let nl = left.order.len();
    d[nl] = 0.0;
    let scale = d
        .iter()
        .fold(alpha.abs().max(beta.abs()), |norm, v| norm.max(v.abs()));
    dlascl_general(scale, 1.0, n, 1, d, n);
    let (ends, update) = dlasd7(d, alpha / scale, beta / scale, left, right);
    (ends, update, scale)
}

fn dlasd7(d: &mut [f64], alpha: f64, beta: f64, left: Ends, right: Ends) -> (Ends, Update) {
    let nl = left.order.len();
    let nr = right.order.len();
    let n = d.len();
    let children: Vec<_> = left
        .order
        .iter()
        .copied()
        .chain(right.order.iter().map(|&i| i + nl + 1))
        .collect();
    let child_poles: Vec<_> = children.iter().map(|&i| d[i]).collect();
    let order: Vec<_> = merge_order(&child_poles, nl, false)
        .iter()
        .map(|&i| children[i])
        .collect();
    let poles: Vec<_> = order.iter().map(|&i| d[i]).collect();
    let mut z = Vec::with_capacity(n - 1);
    let mut first = Vec::with_capacity(n - 1);
    let mut last = Vec::with_capacity(n - 1);
    for &j in &order {
        if j < nl {
            z.push(alpha * left.last[j]);
            first.push(left.first[j]);
            last.push(0.0);
        } else {
            let j = j - nl - 1;
            z.push(beta * right.first[j]);
            first.push(0.0);
            last.push(right.last[j]);
        }
    }
    let tol = 64.0 * DLAMCH_E * poles[n - 2].abs().max(alpha.abs().max(beta.abs()));
    let mut rotations = Vec::new();
    let (k, arranged) = deflate::<true>(&poles, &mut z, tol, |p, q, c, s| {
        drot_in::<true>(1, &mut first, p, 1, q, 1, c, s);
        drot_in::<true>(1, &mut last, p, 1, q, 1, c, s);
        rotations.push((order[p], order[q], c, s));
    });
    let mut initial = alpha * left.last[nl];
    let mut edge_first = vec![left.first[nl]];
    let mut edge_last = vec![0.0];
    let mut null_rotation = None;
    let rectangular = right.first.len() > nr;
    let mut deflated = z[k - 1..].to_vec();
    if rectangular {
        let extra = beta * right.first[nr];
        deflated.push(extra);
        let norm = dlapy2::<true>(initial, extra);
        let (c, s) = if norm <= tol {
            (1.0, 0.0)
        } else {
            (initial / norm, -extra / norm)
        };
        initial = norm.max(tol);
        null_rotation = Some((c, s));
    } else if initial.abs() <= tol {
        initial = tol;
    }
    let mut sigma = vec![0.0];
    sigma.extend(arranged.iter().map(|&i| poles[i]));
    d[k..].copy_from_slice(&sigma[k..]);
    sigma[1] = sigma[1].max(tol / 2.0);
    sigma.truncate(k);
    let mut update = vec![initial];
    update.extend(arranged[..k - 1].iter().map(|&i| z[i]));
    edge_first.extend(arranged.iter().map(|&i| first[i]));
    edge_last.extend(arranged.iter().map(|&i| last[i]));
    if let Some((c, s)) = null_rotation {
        edge_first.push(0.0);
        edge_last.push(right.last[nr]);
        drot_in::<true>(1, &mut edge_first, n, 1, 0, 1, c, s);
        drot_in::<true>(1, &mut edge_last, n, 1, 0, 1, c, s);
    }
    (
        Ends {
            first: edge_first,
            last: edge_last,
            order: Vec::new(),
        },
        Update {
            poles: sigma,
            z: update,
            deflated,
            permutation: arranged.iter().map(|&i| order[i] + 1).collect(),
            rotations,
            null_rotation,
        },
    )
}

type PoleDistances = (Vec<f64>, Vec<f64>, Vec<f64>);

fn dlasd8(
    d: &mut [f64],
    update: &mut Update,
    ends: &mut Ends,
) -> Result<PoleDistances, BackendError> {
    let Update { poles, z, .. } = update;
    let k = z.len();
    if k == 1 {
        d[0] = z[0].abs();
        return Ok((vec![d[0], 1.0], Vec::new(), vec![1.0]));
    }
    let norm = dnrm2::<true>(k, z, 1);
    dlascl_general(norm, 1.0, k, 1, z, k);
    let rho = norm * norm;
    let mut minus = vec![0.0; k];
    let mut plus = vec![0.0; k];
    let mut product = vec![1.0; k];
    let mut left = vec![0.0; k];
    let mut right = vec![0.0; k];
    for j in 0..k {
        d[j] = secular::dlasd4::<true>(poles, z, j, rho, &mut minus, &mut plus)?;
        left[j] = -minus[j];
        right[j] = -minus.get(j + 1).copied().unwrap_or(plus[0]);
        for i in 0..k {
            let multiplied = product[i] * minus[i] * plus[i];
            product[i] = if i == j {
                multiplied
            } else {
                multiplied / (poles[i] - poles[j]) / (poles[i] + poles[j])
            };
        }
    }
    for (value, product) in z.iter_mut().zip(product) {
        *value = copysign_lapack(product.abs().sqrt(), *value);
    }

    let mut first = vec![0.0; k];
    let mut last = vec![0.0; k];
    let mut normalizers = vec![0.0; k];
    for j in 0..k {
        for i in 0..k {
            let sum = poles[i] + d[j];
            minus[i] = if i < j {
                z[i] / ((poles[i] - poles[j]) - left[j]) / sum
            } else if i == j {
                -z[i] / left[j] / sum
            } else {
                z[i] / ((poles[i] - poles[j + 1]) - right[j]) / sum
            };
        }
        let norm = dnrm2::<true>(k, &minus, 1);
        first[j] = ddot::<true>(k, &minus, 1, &ends.first, 1) / norm;
        last[j] = ddot::<true>(k, &minus, 1, &ends.last, 1) / norm;
        normalizers[j] = norm;
    }
    ends.first[..k].copy_from_slice(&first);
    ends.last[..k].copy_from_slice(&last);
    Ok((left, right, normalizers))
}

#[test]
fn compact_bidiagonal_vectors_match_netlib() {
    use serde_json::Value;
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/bidiagonal_compact.json"
    ))
    .unwrap();
    let floats = |row: &Value| {
        row.as_array()
            .unwrap()
            .iter()
            .map(|v| u64::from_str_radix(v.as_str().unwrap().trim_start_matches("0x"), 16).unwrap())
            .collect::<Vec<_>>()
    };
    for case in fixture["cases"].as_array().unwrap() {
        let extra = case["extra_column"].as_u64().unwrap() as usize;
        let mut d: Vec<_> = floats(&case["d"]).into_iter().map(f64::from_bits).collect();
        let mut e: Vec<_> = floats(&case["e"]).into_iter().map(f64::from_bits).collect();
        let actual = dlasda(&mut d, &mut e, extra).unwrap();
        for (field, actual) in [
            ("s", d),
            ("u", actual.u),
            ("vt", actual.vt),
            ("givens_values", actual.givens_values),
            ("null_cosines", actual.null_cosines),
            ("null_sines", actual.null_sines),
            ("poles", actual.poles),
            ("left_distances", actual.left_distances),
            ("right_distances", actual.right_distances),
            ("updates", actual.updates),
        ] {
            let expected = floats(&case[field]);
            assert_eq!(actual.len(), expected.len(), "{field}");
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b,
                    "{field}[{i}] with {} singular values",
                    case["d"].as_array().unwrap().len()
                );
            }
        }
        for (field, actual) in [
            ("ranks", actual.ranks),
            ("permutations", actual.permutations),
            ("givens_counts", actual.givens_counts),
            ("givens_columns", actual.givens_columns),
        ] {
            let expected: Vec<_> = case[field]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(actual, expected, "{field}");
        }
    }
}
