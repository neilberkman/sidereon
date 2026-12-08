//! Whitened least-squares step for pseudorange designs whose weights or
//! residuals span more binary exponents than binary64 normal equations hold.
//!
//! Each receiver clock is eliminated through its weighted mean, the exact Schur
//! complement of its column, leaving a three-parameter position problem. The
//! rank of that problem is decided tier by tier: rows within `2^28` of the
//! heaviest remaining row fix the directions they determine, a row whose
//! projection onto the remaining directions sits at the rounding floor of its
//! own line-of-sight scale counts as zero there, and the remaining directions
//! pass to lighter rows. The step then comes from one row- and column-pivoted
//! Householder QR over every row, in the basis those tiers adapt, with each
//! value carried as a binary64 significand and its own binary exponent. No
//! row's weight, residual or reflection update is dropped, shifted out of range
//! or rounded to zero or a subnormal on the way.

use core::cmp::Ordering;

use super::LineOfSight;

/// `m * 2^e` with `m` zero or `0.5 <= |m| < 1`: a binary64 significand whose
/// exponent never overflows or underflows.
#[derive(Clone, Copy, Debug)]
struct Wide {
    m: f64,
    e: i32,
}

impl Wide {
    const ZERO: Self = Self { m: 0.0, e: 0 };

    fn scaled(value: f64, exp: i32) -> Self {
        if value == 0.0 {
            return Self::ZERO;
        }
        let (m, e) = libm::frexp(value);
        Self { m, e: e + exp }
    }

    fn new(value: f64) -> Self {
        Self::scaled(value, 0)
    }

    fn is_zero(self) -> bool {
        self.m == 0.0
    }

    fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }

    fn abs(self) -> Self {
        Self {
            m: self.m.abs(),
            e: self.e,
        }
    }

    fn mul(self, other: Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::ZERO;
        }
        Self::scaled(self.m * other.m, self.e + other.e)
    }

    /// `self / other` for a nonzero `other`.
    fn div(self, other: Self) -> Self {
        if self.is_zero() {
            return Self::ZERO;
        }
        Self::scaled(self.m / other.m, self.e - other.e)
    }

    fn add(self, other: Self) -> Self {
        if other.is_zero() {
            return self;
        }
        if self.is_zero() {
            return other;
        }
        let hi = self.e.max(other.e);
        Self::scaled(
            libm::scalbn(self.m, self.e - hi) + libm::scalbn(other.m, other.e - hi),
            hi,
        )
    }

    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    fn to_f64(self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        libm::scalbn(self.m, self.e)
    }

    fn cmp_abs(self, other: Self) -> Ordering {
        match (self.is_zero(), other.is_zero()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self
                .e
                .cmp(&other.e)
                .then_with(|| self.m.abs().total_cmp(&other.m.abs())),
        }
    }

    fn max_abs(self, other: Self) -> Self {
        if self.cmp_abs(other) == Ordering::Less {
            other.abs()
        } else {
            self.abs()
        }
    }
}

/// Euclidean norm, scaled by the largest exponent so the squares stay in range.
fn norm(values: impl Iterator<Item = Wide> + Clone) -> Wide {
    let Some(max_e) = values.clone().filter(|v| !v.is_zero()).map(|v| v.e).max() else {
        return Wide::ZERO;
    };
    let sum: f64 = values
        .map(|v| {
            let s = libm::scalbn(v.m, v.e - max_e);
            s * s
        })
        .sum();
    Wide::scaled(sum.sqrt(), max_e)
}

/// One observation after its clock is eliminated: `d . dx_pos ~ dr`, with
/// standard deviation `sigma`.
struct PositionRow {
    /// `d / 2^d_exp`, the largest component in `[0.5, 1)`; zero when `d` is.
    d: [f64; 3],
    d_exp: i32,
    /// Rounding floor of the clock-centred row: `16 eps` times the larger of its
    /// own, its clock's mean and its centred line-of-sight scale.
    floor: Wide,
    dr: Wide,
    sigma: Wide,
}

impl PositionRow {
    fn has_direction(&self) -> bool {
        self.d.iter().any(|&v| v != 0.0)
    }
}

/// Weighted least-squares step `[dx, dy, dz, clocks..]` of the design row
/// `[-e, 0, .., 1, .., 0]` (the one in `columns[k]`) against `residuals_m[k]`
/// with standard deviation `sigmas[k]`. `None` when the design is singular at
/// the rounding floor of its rows or the step overflows binary64.
pub(super) fn whitened_step(
    lines_of_sight: &[LineOfSight],
    columns: &[usize],
    n_params: usize,
    sigmas: &[f64],
    residuals_m: &[f64],
) -> Option<Vec<f64>> {
    let n = lines_of_sight.len();
    if n_params < 4 || columns.len() != n || sigmas.len() != n || residuals_m.len() != n {
        return None;
    }
    if columns.iter().any(|&c| c < 3 || c >= n_params) {
        return None;
    }
    // Each clock is centred on its most precise row, the first with the
    // smallest sigma, so every weight relative to it is at most one.
    let mut anchor = vec![usize::MAX; n_params];
    for (idx, (&clock, &sigma)) in columns.iter().zip(sigmas).enumerate() {
        if anchor[clock] == usize::MAX || sigma < sigmas[anchor[clock]] {
            anchor[clock] = idx;
        }
    }
    if anchor[3..].contains(&usize::MAX) {
        return None;
    }
    let los = |idx: usize| {
        let l = lines_of_sight[idx];
        [Wide::new(l.e_x), Wide::new(l.e_y), Wide::new(l.e_z)]
    };
    let los_max = |e: &[Wide; 3]| e[0].max_abs(e[1]).max_abs(e[2]);

    let mut weight_sum = vec![Wide::ZERO; n_params];
    let mut scale_sum = vec![Wide::ZERO; n_params];
    let mut los_sum = vec![[Wide::ZERO; 3]; n_params];
    let mut residual_sum = vec![Wide::ZERO; n_params];
    for (idx, (&clock, &sigma)) in columns.iter().zip(sigmas).enumerate() {
        let a = anchor[clock];
        let ratio = Wide::new(sigmas[a]).div(Wide::new(sigma));
        let weight = ratio.mul(ratio);
        let e = los(idx);
        let e_a = los(a);
        weight_sum[clock] = weight_sum[clock].add(weight);
        scale_sum[clock] = scale_sum[clock].add(weight.mul(los_max(&e)));
        for k in 0..3 {
            los_sum[clock][k] = los_sum[clock][k].add(weight.mul(e[k].sub(e_a[k])));
        }
        let delta_r = Wide::new(residuals_m[idx]).sub(Wide::new(residuals_m[a]));
        residual_sum[clock] = residual_sum[clock].add(weight.mul(delta_r));
    }
    // Weighted means relative to the anchor row of each clock.
    let mut los_mean = vec![[Wide::ZERO; 3]; n_params];
    let mut residual_mean = vec![Wide::ZERO; n_params];
    let mut scale_mean = vec![Wide::ZERO; n_params];
    for c in 3..n_params {
        let w = weight_sum[c];
        if w.is_zero() {
            return None;
        }
        for k in 0..3 {
            los_mean[c][k] = los_sum[c][k].div(w);
        }
        residual_mean[c] = residual_sum[c].div(w);
        scale_mean[c] = scale_sum[c].div(w);
    }

    let mut rows = Vec::with_capacity(n);
    for (idx, (&clock, &sigma)) in columns.iter().zip(sigmas).enumerate() {
        let a = anchor[clock];
        let e = los(idx);
        let e_a = los(a);
        // d = e_bar - e and dr = r - r_bar, both taken from the anchor.
        let d: [Wide; 3] = core::array::from_fn(|k| los_mean[clock][k].sub(e[k].sub(e_a[k])));
        let dr = Wide::new(residuals_m[idx])
            .sub(Wide::new(residuals_m[a]))
            .sub(residual_mean[clock]);
        let d_max = los_max(&d);
        let scale = d_max.max_abs(los_max(&e)).max_abs(scale_mean[clock]);
        let (d_scaled, d_exp) = if d_max.is_zero() {
            ([0.0; 3], 0)
        } else {
            let d_exp = d_max.e;
            (
                core::array::from_fn(|k| {
                    if d[k].is_zero() {
                        0.0
                    } else {
                        libm::scalbn(d[k].m, d[k].e - d_exp)
                    }
                }),
                d_exp,
            )
        };
        rows.push(PositionRow {
            d: d_scaled,
            d_exp,
            floor: scale.mul(Wide::new(16.0 * f64::EPSILON)),
            dr,
            sigma: Wide::new(sigma),
        });
    }

    let (basis, blocks, dropped_at) = adapted_basis(&rows)?;
    let x = solve_in_basis(&rows, &basis, &blocks, &dropped_at)?;

    let mut step = Vec::with_capacity(n_params);
    step.extend(x.iter().map(|v| v.to_f64()));
    for c in 3..n_params {
        let a = anchor[c];
        let e_a = los(a);
        // clock = r_bar + e_bar . dx_pos
        let mut clock = Wide::new(residuals_m[a]).add(residual_mean[c]);
        for k in 0..3 {
            clock = clock.add(e_a[k].add(los_mean[c][k]).mul(x[k]));
        }
        step.push(clock.to_f64());
    }
    step.iter().all(|v| v.is_finite()).then_some(step)
}

/// The rows' projections onto `basis`, the largest at full scale.
fn project(row: &PositionRow, basis: &[f64; 3]) -> f64 {
    row.d[0] * basis[0] + row.d[1] * basis[1] + row.d[2] * basis[2]
}

/// An orthonormal basis of position space ordered by the weight tier that fixes
/// each direction, the tier (pass) of each basis vector, and for each row the
/// first pass whose remaining directions it reaches only at its rounding floor
/// (`usize::MAX` when it never does). `None` when a pass leaves directions no
/// row determines above its floor.
#[allow(clippy::type_complexity)]
fn adapted_basis(rows: &[PositionRow]) -> Option<(Vec<[f64; 3]>, Vec<usize>, Vec<usize>)> {
    let mut basis = vec![[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut adapted = Vec::with_capacity(3);
    let mut blocks = Vec::with_capacity(3);
    let mut dropped_at: Vec<usize> = rows
        .iter()
        .map(|row| if row.has_direction() { usize::MAX } else { 0 })
        .collect();
    let mut pass = 0usize;
    while !basis.is_empty() {
        let dim = basis.len();
        let mut projected = Vec::with_capacity(rows.len());
        let mut tier_max_exp = i32::MIN;
        for (idx, row) in rows.iter().enumerate() {
            if dropped_at[idx] <= pass {
                continue;
            }
            let mut p = [0.0_f64; 3];
            let mut row_max = 0.0_f64;
            for (slot, b_vec) in p.iter_mut().zip(&basis) {
                *slot = project(row, b_vec);
                row_max = row_max.max(slot.abs());
            }
            // A projection at the floating-point floor of the row's own
            // pre-centring line-of-sight scale is subtraction noise, so
            // clustered coplanar observations cannot appear full rank.
            if Wide::scaled(row_max, row.d_exp).cmp_abs(row.floor) != Ordering::Greater {
                dropped_at[idx] = pass;
                continue;
            }
            let eff_exp = libm::frexp(row_max).1 + row.d_exp - row.sigma.e;
            tier_max_exp = tier_max_exp.max(eff_exp);
            projected.push((idx, p, eff_exp));
        }
        if projected.is_empty() {
            return None;
        }
        // Keep a tier narrow enough that its rows stay well above the binary64
        // rank threshold (~2^-52) of the heaviest.
        let tier_cutoff = tier_max_exp.saturating_sub(28);
        let mut tier: Vec<_> = projected
            .into_iter()
            .filter(|&(_, _, eff_exp)| eff_exp >= tier_cutoff)
            .collect();
        // Heaviest rows first so reflectors never mix heavy rounding errors
        // into weaker rows.
        tier.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let to_tier = |value: Wide| libm::scalbn(value.m, value.e - tier_max_exp);
        let mut a: Vec<[f64; 3]> = Vec::with_capacity(tier.len());
        let mut noise_sq = 0.0_f64;
        for &(idx, p, _) in &tier {
            let row = &rows[idx];
            let mut entries = [0.0_f64; 3];
            for (slot, &p_val) in entries[..dim].iter_mut().zip(&p[..dim]) {
                *slot = to_tier(Wide::scaled(p_val, row.d_exp).div(row.sigma));
            }
            a.push(entries);
            let row_noise = to_tier(row.floor.div(row.sigma));
            noise_sq += row_noise * row_noise;
        }
        let (rank, r_rows, perm) = pivoted_rank(&mut a, dim, noise_sq.sqrt());
        if rank == 0 {
            return None;
        }
        if rank == dim {
            adapted.extend(basis.iter().copied());
            blocks.extend(core::iter::repeat_n(pass, dim));
            break;
        }
        let mut rows_r = [[0.0_f64; 3]; 2];
        for (dst, src) in rows_r[..rank].iter_mut().zip(&r_rows) {
            for (&col, &val) in perm[..dim].iter().zip(&src[..dim]) {
                dst[col] = val;
            }
        }
        let (row_space, null_space) = split_row_space(&rows_r[..rank], dim)?;
        let to_position = |coeffs: &[f64; 3]| -> Option<[f64; 3]> {
            let mut v = [0.0_f64; 3];
            for (&c, b_vec) in coeffs.iter().zip(&basis) {
                for (slot, &b) in v.iter_mut().zip(b_vec) {
                    *slot += c * b;
                }
            }
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            (len.is_finite() && len > 0.0).then(|| [v[0] / len, v[1] / len, v[2] / len])
        };
        for coeffs in &row_space {
            adapted.push(to_position(coeffs)?);
            blocks.push(pass);
        }
        basis = null_space
            .iter()
            .map(to_position)
            .collect::<Option<Vec<_>>>()?;
        pass += 1;
    }
    (adapted.len() == 3).then_some((adapted, blocks, dropped_at))
}

/// Numerical rank of the tier matrix `a` (columns `..dim`) by complete-pivoting
/// Householder QR, stopping at a pivot within the rounding of the first pivot
/// or the rows' combined floor `noise_floor`. Returns the rank, the first
/// `rank` rows of `R` in pivoted column order, and the column permutation.
fn pivoted_rank(
    a: &mut [[f64; 3]],
    dim: usize,
    noise_floor: f64,
) -> (usize, Vec<[f64; 3]>, [usize; 3]) {
    let n_rows = a.len();
    let mut perm = [0usize, 1, 2];
    let mut r_diag_max = 0.0_f64;
    let mut rank = 0usize;
    let mut v = vec![0.0_f64; n_rows];
    for k in 0..n_rows.min(dim) {
        let mut best_col = k;
        let mut best_norm = 0.0_f64;
        for col in k..dim {
            let norm = scaled_col_norm(&a[k..], col);
            if norm > best_norm {
                best_norm = norm;
                best_col = col;
            }
        }
        if !best_norm.is_finite() || best_norm == 0.0 {
            break;
        }
        if k == 0 {
            r_diag_max = best_norm;
        } else {
            let qr_tol = r_diag_max * (n_rows.max(dim) as f64) * f64::EPSILON;
            let threshold = qr_tol.max(noise_floor);
            if !threshold.is_finite() || best_norm <= threshold {
                break;
            }
        }
        if best_col != k {
            for row in a.iter_mut() {
                row.swap(k, best_col);
            }
            perm.swap(k, best_col);
        }
        let mut best_row = k;
        let mut best_abs = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > best_abs {
                best_abs = row[k].abs();
                best_row = i;
            }
        }
        a.swap(k, best_row);
        let x0 = a[k][k];
        let r_kk = if x0 >= 0.0 { -best_norm } else { best_norm };
        let v0 = x0 - r_kk;
        let mut tail_sq = 0.0_f64;
        for i in (k + 1)..n_rows {
            v[i] = a[i][k] / v0;
            tail_sq += v[i] * v[i];
        }
        let beta = 2.0 / (1.0 + tail_sq);
        a[k][k] = r_kk;
        for row in a.iter_mut().skip(k + 1) {
            row[k] = 0.0;
        }
        for col in (k + 1)..dim {
            let mut dot = a[k][col];
            for i in (k + 1)..n_rows {
                dot += v[i] * a[i][col];
            }
            let factor = beta * dot;
            a[k][col] -= factor;
            for i in (k + 1)..n_rows {
                a[i][col] -= factor * v[i];
            }
        }
        rank = k + 1;
    }
    (rank, a[..rank].to_vec(), perm)
}

fn scaled_col_norm(rows: &[[f64; 3]], col: usize) -> f64 {
    let max_abs = rows.iter().map(|r| r[col].abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = rows
        .iter()
        .map(|r| {
            let scaled = r[col] / max_abs;
            scaled * scaled
        })
        .sum();
    max_abs * sum_sq.sqrt()
}

fn vec_norm(v: &[f64; 3], dim: usize) -> f64 {
    let max_abs = v[..dim].iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return 0.0;
    }
    let sum_sq: f64 = v[..dim]
        .iter()
        .map(|&x| {
            let scaled = x / max_abs;
            scaled * scaled
        })
        .sum();
    max_abs * sum_sq.sqrt()
}

fn unit(v: [f64; 3], dim: usize) -> Option<[f64; 3]> {
    let len = vec_norm(&v, dim);
    (len.is_finite() && len > 0.0).then(|| [v[0] / len, v[1] / len, v[2] / len])
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Orthonormal bases of the row space and the null space of `rows`, a full
/// row rank `1 <= rows.len() < dim <= 3` system.
#[allow(clippy::type_complexity)]
fn split_row_space(rows: &[[f64; 3]], dim: usize) -> Option<(Vec<[f64; 3]>, Vec<[f64; 3]>)> {
    let q0 = unit(rows[0], dim)?;
    if rows.len() == 1 {
        if dim == 2 {
            return Some((vec![q0], vec![[-q0[1], q0[0], 0.0]]));
        }
        let mut axis = 0usize;
        if q0[1].abs() < q0[axis].abs() {
            axis = 1;
        }
        if q0[2].abs() < q0[axis].abs() {
            axis = 2;
        }
        let mut u = [0.0_f64; 3];
        u[axis] = 1.0;
        let proj = q0[axis];
        for (u_i, &q_i) in u.iter_mut().zip(&q0) {
            *u_i -= proj * q_i;
        }
        let n0 = unit(u, 3)?;
        let n1 = unit(cross3(q0, n0), 3)?;
        return Some((vec![q0], vec![n0, n1]));
    }
    // rank 2 of dim 3: Gram-Schmidt with one reorthogonalization.
    let r1 = rows[1];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let l10 = dot(r1, q0);
    let mut u1 = [
        r1[0] - l10 * q0[0],
        r1[1] - l10 * q0[1],
        r1[2] - l10 * q0[2],
    ];
    let corr = dot(u1, q0);
    for (u_i, &q_i) in u1.iter_mut().zip(&q0) {
        *u_i -= corr * q_i;
    }
    let q1 = unit(u1, 3)?;
    let n0 = unit(cross3(q0, q1), 3)?;
    Some((vec![q0, q1], vec![n0]))
}

/// Weighted least squares over every row with a direction, in the adapted
/// basis, by row- and column-pivoted Householder QR in extended exponents.
/// A row's coordinates on the directions of the pass that dropped it, and of
/// every later pass, are its rounding noise and are taken as zero.
fn solve_in_basis(
    rows: &[PositionRow],
    basis: &[[f64; 3]],
    blocks: &[usize],
    dropped_at: &[usize],
) -> Option<[Wide; 3]> {
    let mut a: Vec<[Wide; 3]> = Vec::with_capacity(rows.len());
    let mut b: Vec<Wide> = Vec::with_capacity(rows.len());
    for (row, &dropped) in rows.iter().zip(dropped_at) {
        let mut coeffs = [Wide::ZERO; 3];
        for ((slot, b_vec), &block) in coeffs.iter_mut().zip(basis).zip(blocks) {
            if block < dropped {
                *slot = Wide::scaled(project(row, b_vec), row.d_exp).div(row.sigma);
            }
        }
        if coeffs.iter().all(|c| c.is_zero()) {
            continue;
        }
        a.push(coeffs);
        b.push(row.dr.div(row.sigma));
    }
    let n_rows = a.len();
    if n_rows < 3 {
        return None;
    }
    let mut order = [0usize, 1, 2];
    for k in 0..3 {
        // Pivot columns only within the directions of the same tier, so each
        // tier's directions are reduced before any lighter tier's.
        let block_end = (k..3)
            .take_while(|&j| blocks[order[j]] == blocks[order[k]])
            .last()
            .map_or(k + 1, |j| j + 1);
        let mut best_col = k;
        let mut best_norm = Wide::ZERO;
        for col in k..block_end {
            let col_norm = norm(a[k..].iter().map(|row| row[col]));
            if col_norm.cmp_abs(best_norm) == Ordering::Greater {
                best_norm = col_norm;
                best_col = col;
            }
        }
        if best_norm.is_zero() {
            return None;
        }
        if best_col != k {
            for row in &mut a {
                row.swap(k, best_col);
            }
            order.swap(k, best_col);
        }
        let mut best_row = k;
        for i in (k + 1)..n_rows {
            if a[i][k].cmp_abs(a[best_row][k]) == Ordering::Greater {
                best_row = i;
            }
        }
        a.swap(k, best_row);
        b.swap(k, best_row);

        let x0 = a[k][k];
        let r_kk = if x0.m >= 0.0 {
            best_norm.neg()
        } else {
            best_norm
        };
        let v0 = x0.sub(r_kk);
        let v: Vec<Wide> = a[k + 1..].iter().map(|row| row[k].div(v0)).collect();
        let tail_sq: f64 = v.iter().map(|vi| vi.mul(*vi).to_f64()).sum();
        let beta = Wide::new(2.0 / (1.0 + tail_sq));
        for col in (k + 1)..3 {
            let mut dot = a[k][col];
            for (vi, row) in v.iter().zip(&a[k + 1..]) {
                dot = dot.add(vi.mul(row[col]));
            }
            let factor = beta.mul(dot);
            a[k][col] = a[k][col].sub(factor);
            for (vi, row) in v.iter().zip(a[k + 1..].iter_mut()) {
                row[col] = row[col].sub(factor.mul(*vi));
            }
        }
        let mut dot_b = b[k];
        for (vi, bi) in v.iter().zip(&b[k + 1..]) {
            dot_b = dot_b.add(vi.mul(*bi));
        }
        let factor_b = beta.mul(dot_b);
        b[k] = b[k].sub(factor_b);
        for (vi, bi) in v.iter().zip(b[k + 1..].iter_mut()) {
            *bi = bi.sub(factor_b.mul(*vi));
        }
        a[k][k] = r_kk;
        for row in &mut a[k + 1..] {
            row[k] = Wide::ZERO;
        }
    }
    let mut y = [Wide::ZERO; 3];
    for i in (0..3).rev() {
        let mut sum = b[i];
        for j in (i + 1)..3 {
            sum = sum.sub(a[i][j].mul(y[j]));
        }
        y[i] = sum.div(a[i][i]);
    }
    let mut x = [Wide::ZERO; 3];
    for (j, &col) in order.iter().enumerate() {
        for (slot, &u) in x.iter_mut().zip(&basis[col]) {
            *slot = slot.add(Wide::new(u).mul(y[j]));
        }
    }
    Some(x)
}
