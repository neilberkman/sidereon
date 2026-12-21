//! All-in-view and fault-tolerant subset weighted least-squares solutions.
//!
//! Computes the ENU gain matrices $S^{(k)}$, integrity standard deviations
//! $\sigma_q^{(k)}$, worst-case nominal bias bounds $b_q^{(k)}$, solution
//! separation standard deviations $\sigma_{\text{ss},q}^{(k)}$, and all-in-view
//! accuracy standard deviations $\sigma_{\text{acc},q}$ defined by:
//! - EU-US Working Group C, ARAIM Technical Subgroup, *WG-C Advanced RAIM
//!   Technical Subgroup Reference Airborne Algorithm Description Document*
//!   (ADD), Version 3.1, June 20, 2019:
//!   Section 4.5 Eqs. (11)–(13) (pp. 10–11), Section 4.6 "Filtering the
//!   subsets" Eq. (20) (pp. 12–13), Section 4.7 Eqs. (21)–(26) (pp. 13–14),
//!   and Section 4.10 Eq. (40) (p. 17).
//! - EU-U.S. Cooperation on Satellite Navigation, Working Group C – ARAIM
//!   Technical Subgroup, *Milestone 3 Report*, Final Version, February 25,
//!   2016, Annex A Sections A.III.7.1 & A.III.8 Eqs. (11)–(17) (pp. 81–82).
//!
//! Weighted least-squares gain matrices are solved directly from the square-root
//! weighted design `A = W^{1/2} G` via complete-pivoting Householder QR
//! ([`crate::astro::math::netlib::qr_pivoted_pseudoinverse`]) with rows ordered
//! ascending by integrity sigma (descending by weight) and power-of-two sigma
//! normalization. Working on `A` rather than normal equations `G^T W G` avoids
//! squaring the sigma ratio, preserving accuracy across the full documented
//! `1e15` sigma-ratio range even when the lower-sigma rows alone do not span
//! the full state space.

use std::collections::BTreeSet;

use crate::astro::math::netlib::qr_pivoted_pseudoinverse;
use crate::dop::ecef_to_enu_rotation;
use crate::id::GnssSystem;

use super::fault_modes::{neumaier_add, EnumeratedMode};
use super::ism::{EffectiveIsm, Ism};
use super::protection::{design_row, metric_bias, metric_sigma, separation_sigma, GainMatrix};
use super::{clock_system_for_row, AraimError, AraimGeometry, MAX_SIGMA_RATIO};

/// Upper bound on the dimensionless WLS projection residual
/// `||S_enu * G_enu - [I_3 | 0]||_inf` used to identify numerically
/// rank-deficient subsets even when a near-zero QR diagonal rounds slightly
/// nonzero.
const RANK_RESIDUAL_TOL: f64 = 1.0e-4;

/// Evaluated per-mode geometry metrics for an ARAIM snapshot.
#[derive(Debug, Clone)]
pub(crate) struct SubsetMetric {
    pub sigma_int_enu_m: [f64; 3],
    pub bias_enu_m: [f64; 3],
    pub sigma_ss_enu_m: [f64; 3],
    pub monitorable: bool,
}

/// Complete subset-solution evaluation for all enumerated fault modes.
#[derive(Debug, Clone)]
pub(crate) struct EvaluatedSubsets {
    pub metrics: Vec<SubsetMetric>,
    pub sigma_acc_h_m: f64,
    pub sigma_acc_v_m: f64,
    pub p_unobservable: f64,
}

/// Solve the all-in-view geometry and fault-tolerant subset solutions for
/// every enumerated mode from already-validated geometry and effective ISM
/// rows.
pub(crate) fn evaluate_subsets(
    geometry: &AraimGeometry,
    effective: &[EffectiveIsm],
    modes: &[EnumeratedMode],
) -> Result<EvaluatedSubsets, AraimError> {
    let sigmas_int: Vec<f64> = effective.iter().map(|e| e.sigma_int_m).collect();
    let sigmas_acc: Vec<f64> = effective.iter().map(|e| e.sigma_acc_m).collect();
    let biases: Vec<f64> = effective.iter().map(|e| e.b_nom_m).collect();

    let all_kept = vec![true; geometry.rows.len()];
    let full_gain = solve_subset_gain(geometry, &sigmas_int, &all_kept)
        .ok_or(AraimError::InsufficientGeometry)?;

    let full_sigma_int = gain_sigmas(&full_gain, &sigmas_int);
    let full_bias = gain_biases(&full_gain, &biases);
    if !all_positive_finite(&full_sigma_int) || !all_nonneg_finite(&full_bias) {
        return Err(AraimError::NumericalFailure);
    }

    let full_sigma_acc = gain_sigmas(&full_gain, &sigmas_acc);
    let sigma_acc_h_m = libm::hypot(full_sigma_acc[0], full_sigma_acc[1]);
    let sigma_acc_v_m = full_sigma_acc[2];
    if !sigma_acc_h_m.is_finite() || !sigma_acc_v_m.is_finite() {
        return Err(AraimError::NumericalFailure);
    }

    let mut metrics = Vec::with_capacity(modes.len());
    metrics.push(SubsetMetric {
        sigma_int_enu_m: full_sigma_int,
        bias_enu_m: full_bias,
        sigma_ss_enu_m: [0.0; 3],
        monitorable: true,
    });

    let mut unobs_sum = 0.0_f64;
    let mut unobs_comp = 0.0_f64;

    for mode in modes.iter().skip(1) {
        let kept: Vec<bool> = geometry
            .rows
            .iter()
            .map(|row| !mode.excludes_row(row.id, row.system))
            .collect();

        let Some(gain) = solve_subset_gain(geometry, &sigmas_int, &kept) else {
            neumaier_add(&mut unobs_sum, &mut unobs_comp, mode.hypothesis.prior);
            metrics.push(unmonitorable_metric());
            continue;
        };

        let sigma_int = gain_sigmas(&gain, &sigmas_int);
        let bias = gain_biases(&gain, &biases);
        let sigma_ss = separation_sigmas(&gain, &full_gain, &sigmas_acc);

        if all_positive_finite(&sigma_int)
            && all_nonneg_finite(&bias)
            && all_nonneg_finite(&sigma_ss)
        {
            metrics.push(SubsetMetric {
                sigma_int_enu_m: sigma_int,
                bias_enu_m: bias,
                sigma_ss_enu_m: sigma_ss,
                monitorable: true,
            });
        } else {
            neumaier_add(&mut unobs_sum, &mut unobs_comp, mode.hypothesis.prior);
            metrics.push(unmonitorable_metric());
        }
    }

    Ok(EvaluatedSubsets {
        metrics,
        sigma_acc_h_m,
        sigma_acc_v_m,
        p_unobservable: (unobs_sum + unobs_comp).max(0.0),
    })
}

fn unmonitorable_metric() -> SubsetMetric {
    SubsetMetric {
        sigma_int_enu_m: [f64::INFINITY; 3],
        bias_enu_m: [f64::INFINITY; 3],
        sigma_ss_enu_m: [f64::INFINITY; 3],
        monitorable: false,
    }
}

/// Validate geometry dimensions, receiver geodetic coordinates, unit
/// line-of-sight vectors, elevation bounds, satellite/constellation tagging,
/// and clock-system uniqueness before ISM evaluation.
pub(crate) fn validate_geometry(geometry: &AraimGeometry) -> Result<(), AraimError> {
    if geometry.clock_systems.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }
    for (idx, system) in geometry.clock_systems.iter().enumerate() {
        if geometry.clock_systems[..idx].contains(system) {
            return Err(AraimError::InsufficientGeometry);
        }
    }
    if geometry.rows.len() < 3 + geometry.clock_systems.len() {
        return Err(AraimError::InsufficientGeometry);
    }
    if !geometry.receiver.lat_rad.is_finite()
        || !geometry.receiver.lon_rad.is_finite()
        || !geometry.receiver.height_m.is_finite()
    {
        return Err(AraimError::InsufficientGeometry);
    }
    let mut seen_sats = BTreeSet::new();
    for row in &geometry.rows {
        if row.id.system != row.system || !seen_sats.insert(row.id) {
            return Err(AraimError::InsufficientGeometry);
        }
        let los = row.line_of_sight;
        if !los.e_x.is_finite() || !los.e_y.is_finite() || !los.e_z.is_finite() {
            return Err(AraimError::InsufficientGeometry);
        }
        let norm = libm::hypot(libm::hypot(los.e_x, los.e_y), los.e_z);
        if !norm.is_finite() || (norm - 1.0).abs() > 1.0e-3 {
            return Err(AraimError::InsufficientGeometry);
        }
        if !row.elevation_rad.is_finite() || row.elevation_rad.abs() > core::f64::consts::FRAC_PI_2
        {
            return Err(AraimError::InsufficientGeometry);
        }
        let _ = design_row(&geometry.clock_systems, row)?;
    }
    Ok(())
}

/// Resolve per-row effective range sigmas and enforce the geometry-wide
/// largest-to-smallest sigma ratio limit (`MAX_SIGMA_RATIO`) once at entry.
pub(crate) fn collect_effective_ism(
    geometry: &AraimGeometry,
    ism: &Ism,
) -> Result<Vec<EffectiveIsm>, AraimError> {
    let mut effective = Vec::with_capacity(geometry.rows.len());
    let mut min_int = f64::INFINITY;
    let mut max_int = 0.0_f64;
    let mut min_acc = f64::INFINITY;
    let mut max_acc = 0.0_f64;
    for row in &geometry.rows {
        let eff = ism.effective_for(row)?;
        min_int = min_int.min(eff.sigma_int_m);
        max_int = max_int.max(eff.sigma_int_m);
        min_acc = min_acc.min(eff.sigma_acc_m);
        max_acc = max_acc.max(eff.sigma_acc_m);
        effective.push(eff);
    }
    if max_int / min_int > MAX_SIGMA_RATIO || max_acc / min_acc > MAX_SIGMA_RATIO {
        return Err(AraimError::InvalidIsm);
    }
    Ok(effective)
}

/// Solve the WLS ENU gain matrix for the kept subset of satellites, removing
/// empty constellation clock columns per ADD v3.1 Section 4.7 Eq. (22) (p. 13).
///
/// Forms the power-of-two normalized square-root weighted design
/// `A = diag(1 / s_r) * G` (with rows sorted ascending by `sigma` and ties
/// broken by canonical satellite ID) and computes `A^+ = (A^T A)^{-1} A^T`
/// via complete-pivoting Householder QR so `S = A^+ * diag(1 / s_r)` retains
/// full binary64 precision across sigma ratios up to [`MAX_SIGMA_RATIO`].
fn solve_subset_gain(
    geometry: &AraimGeometry,
    sigmas_int: &[f64],
    kept: &[bool],
) -> Option<GainMatrix> {
    let mut active_clocks: Vec<GnssSystem> = geometry
        .clock_systems
        .iter()
        .copied()
        .filter(|&clock_sys| {
            geometry.rows.iter().zip(kept).any(|(row, &keep)| {
                keep && clock_system_for_row(row.system, &geometry.clock_systems) == clock_sys
            })
        })
        .collect();
    active_clocks.sort();

    if active_clocks.is_empty() {
        return None;
    }

    let mut kept_indices: Vec<usize> = kept
        .iter()
        .enumerate()
        .filter_map(|(idx, &keep)| keep.then_some(idx))
        .collect();
    let n_state = 3 + active_clocks.len();
    let m = kept_indices.len();
    if m < n_state {
        return None;
    }

    // Order rows ascending by sigma (descending by weight) with canonical
    // satellite-ID tie-breaking so the factorization is row-order invariant
    // and begins with the highest-weight rows at the top.
    kept_indices.sort_by(|&a, &b| {
        sigmas_int[a]
            .total_cmp(&sigmas_int[b])
            .then_with(|| geometry.rows[a].id.cmp(&geometry.rows[b].id))
    });

    let min_sigma = sigmas_int[kept_indices[0]];
    if !min_sigma.is_finite() || min_sigma <= 0.0 {
        return None;
    }
    let scale_exp = libm::frexp(min_sigma).1;

    let mut design_cm = vec![0.0_f64; m * n_state];
    let mut scaled_sigmas = Vec::with_capacity(m);
    for (local_row, &orig_idx) in kept_indices.iter().enumerate() {
        let sigma = sigmas_int[orig_idx];
        if !sigma.is_finite() || sigma <= 0.0 {
            return None;
        }
        let s = libm::scalbn(sigma, -scale_exp);
        if !s.is_finite() || s <= 0.0 {
            return None;
        }
        scaled_sigmas.push(s);
        let design = design_row(&active_clocks, &geometry.rows[orig_idx]).ok()?;
        for (col, &raw) in design.iter().enumerate() {
            let entry = raw / s;
            if !entry.is_finite() {
                return None;
            }
            design_cm[col * m + local_row] = entry;
        }
    }

    let pinv = qr_pivoted_pseudoinverse(m, n_state, &mut design_cm)?;

    let r = ecef_to_enu_rotation(geometry.receiver.lat_rad, geometry.receiver.lon_rad);
    let mut enu_rows = [
        vec![0.0_f64; geometry.rows.len()],
        vec![0.0_f64; geometry.rows.len()],
        vec![0.0_f64; geometry.rows.len()],
    ];
    for (local_row, (&orig_idx, &s)) in kept_indices.iter().zip(&scaled_sigmas).enumerate() {
        let sx = pinv[local_row] / s;
        let sy = pinv[m + local_row] / s;
        let sz = pinv[2 * m + local_row] / s;
        if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() {
            return None;
        }
        for (r_row, enu_row) in r.iter().zip(&mut enu_rows) {
            let value = r_row[0] * sx + r_row[1] * sy + r_row[2] * sz;
            if !value.is_finite() {
                return None;
            }
            enu_row[orig_idx] = value;
        }
    }

    let gain = GainMatrix { enu_rows };
    if !verify_gain_projection(geometry, &gain, kept, &active_clocks) {
        return None;
    }
    Some(gain)
}

/// Verify the dimensionless WLS projection identity `S_enu * G_enu = [I_3 | 0]`
/// over the kept rows and active clock columns.
fn verify_gain_projection(
    geometry: &AraimGeometry,
    gain: &GainMatrix,
    kept: &[bool],
    active_clocks: &[GnssSystem],
) -> bool {
    let r = ecef_to_enu_rotation(geometry.receiver.lat_rad, geometry.receiver.lon_rad);
    let n_cols = 3 + active_clocks.len();
    let mut product = vec![vec![0.0_f64; n_cols]; 3];

    for (row_idx, (row, &keep)) in geometry.rows.iter().zip(kept).enumerate() {
        if !keep {
            continue;
        }
        let los = row.line_of_sight;
        let g_ecef = [-los.e_x, -los.e_y, -los.e_z];
        let g_enu = [
            r[0][0] * g_ecef[0] + r[0][1] * g_ecef[1] + r[0][2] * g_ecef[2],
            r[1][0] * g_ecef[0] + r[1][1] * g_ecef[1] + r[1][2] * g_ecef[2],
            r[2][0] * g_ecef[0] + r[2][1] * g_ecef[1] + r[2][2] * g_ecef[2],
        ];
        let clock_sys = clock_system_for_row(row.system, active_clocks);
        let Some(clock_idx) = active_clocks.iter().position(|&sys| sys == clock_sys) else {
            return false;
        };
        for coord in 0..3 {
            let s = gain.enu_rows[coord][row_idx];
            if !s.is_finite() {
                return false;
            }
            product[coord][0] += s * g_enu[0];
            product[coord][1] += s * g_enu[1];
            product[coord][2] += s * g_enu[2];
            product[coord][3 + clock_idx] += s;
        }
    }

    for (coord, row) in product.iter().enumerate() {
        for (col, &value) in row.iter().enumerate() {
            let target = if coord == col { 1.0 } else { 0.0 };
            if !value.is_finite() || (value - target).abs() > RANK_RESIDUAL_TOL {
                return false;
            }
        }
    }
    true
}

/// Compute `[sigma_e, sigma_n, sigma_u]` per ADD v3.1 Section 4.7 Eq. (24) /
/// Section 4.10 Eq. (40).
fn gain_sigmas(gain: &GainMatrix, sigmas: &[f64]) -> [f64; 3] {
    [
        metric_sigma(&gain.enu_rows[0], sigmas),
        metric_sigma(&gain.enu_rows[1], sigmas),
        metric_sigma(&gain.enu_rows[2], sigmas),
    ]
}

/// Compute worst-case nominal bias bounds `[b_e, b_n, b_u]` per ADD v3.1
/// Section 4.7 Eq. (25) (p. 14).
fn gain_biases(gain: &GainMatrix, biases: &[f64]) -> [f64; 3] {
    [
        metric_bias(&gain.enu_rows[0], biases),
        metric_bias(&gain.enu_rows[1], biases),
        metric_bias(&gain.enu_rows[2], biases),
    ]
}

/// Compute solution-separation standard deviations `sigma_ss,q^(k)` per ADD
/// v3.1 Section 4.7 Eq. (26) (p. 14).
fn separation_sigmas(gain: &GainMatrix, full_gain: &GainMatrix, sigmas_acc: &[f64]) -> [f64; 3] {
    [
        separation_sigma(&gain.enu_rows[0], &full_gain.enu_rows[0], sigmas_acc),
        separation_sigma(&gain.enu_rows[1], &full_gain.enu_rows[1], sigmas_acc),
        separation_sigma(&gain.enu_rows[2], &full_gain.enu_rows[2], sigmas_acc),
    ]
}

fn all_positive_finite(values: &[f64; 3]) -> bool {
    values.iter().all(|&v| v.is_finite() && v > 0.0)
}

fn all_nonneg_finite(values: &[f64; 3]) -> bool {
    values.iter().all(|&v| v.is_finite() && v >= 0.0)
}
