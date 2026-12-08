use std::collections::BTreeSet;

use super::fault_modes::{enumerate_fault_modes_checked, FaultHypothesis};
use super::ism::Ism;
use super::protection::{
    gain_matrix_enu, gain_matrix_enu_for_clock_systems, k_false_alert, metric_bias, metric_sigma,
    separation_sigma, solve_protection_level, FalseAlertAxis, ProtectionEquationTerm,
    ProtectionLevelSolution,
};
use super::{
    clock_system_for_row, validate_probability, AraimError, AraimGeometry, IntegrityAllocation,
};
use crate::id::{GnssSatelliteId, GnssSystem};

// WG-C Reference ADD v3.0 Table 3 and Appendix B, Eq. (68): TOLPL is 5e-2 m.

/// Per-hypothesis ARAIM monitor data.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultMode {
    /// Satellites excluded by this mode.
    pub excluded: Vec<GnssSatelliteId>,
    /// Constellation excluded by this mode, if any.
    pub excluded_constellation: Option<GnssSystem>,
    /// Fault prior probability for this mode.
    pub prior: f64,
    /// Integrity sigma in local `[east, north, up]`, meters.
    pub sigma_int_enu_m: [f64; 3],
    /// Nominal bias bound in local `[east, north, up]`, meters.
    pub bias_enu_m: [f64; 3],
    /// Separation monitor threshold in local `[east, north, up]`, meters.
    pub threshold_enu_m: [f64; 3],
    /// True when the subset geometry is full-rank.
    pub monitorable: bool,
}

/// ARAIM protection-level result.
///
/// The MAAST protection-level search budgets its double-precision unmonitored
/// mass, which can be smaller than [`Self::p_unmonitored`] when `1 - p0` rounds.
#[derive(Debug, Clone, PartialEq)]
pub struct AraimResult {
    /// True when ARAIM met the allocation and all PL roots converged.
    pub available: bool,
    /// Horizontal protection level, meters. `+Inf` when `phmi_hor` is zero.
    pub hpl_m: f64,
    /// Vertical protection level, meters. `+Inf` when `phmi_vert` is zero.
    pub vpl_m: f64,
    /// All-in-view horizontal accuracy sigma, meters.
    pub sigma_acc_h_m: f64,
    /// All-in-view vertical accuracy sigma, meters.
    pub sigma_acc_v_m: f64,
    /// Effective monitor threshold, meters.
    pub emt_m: f64,
    /// Per-mode monitor data, including the fault-free mode first.
    pub fault_modes: Vec<FaultMode>,
    /// Unenumerated plus unmonitorable fault probability mass.
    ///
    /// The MAAST search uses its double-precision unmonitored mass. With five
    /// satellite priors of `2^-55`, a zero constellation prior, and
    /// `max_fault_order = 0`, `p0` rounds to `1.0`. The search budgets zero
    /// unmonitored mass while this field reports `5 * 2^-55`.
    pub p_unmonitored: f64,
    /// True when ARAIM met the allocation and all PL roots converged.
    ///
    /// Prefer [`AraimResult::available`]. This field is kept as an alias for
    /// existing callers.
    pub availability: bool,
}

/// Disposition of an enumerated ARAIM fault mode during the solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FaultModeStatus {
    /// Retained in the final protection-level and monitor-threshold calculation.
    Monitored,
    /// Excluded because the subset geometry is rank-deficient or non-finite.
    Unmonitorable,
    /// Full-rank subset removed in the second allocation pass.
    RemovedInAllocation,
}

/// Detailed ARAIM result pairing [`AraimResult`] with per-mode status.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AraimDetailedResult {
    /// Protection-level result with every enumerated mode in enumeration order.
    pub result: AraimResult,
    /// Per-mode disposition aligned by index with `result.fault_modes`.
    pub mode_statuses: Vec<FaultModeStatus>,
}

/// Algorithm for an ARAIM MHSS snapshot.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AraimAlgorithm {
    /// MAAST 0.4 baseline MHSS, the default of [`araim`].
    ///
    /// MAAST consolidates individual priors below the constellation threshold.
    /// ADD v3.0 applies the threshold to their sum. MAAST subtracts the
    /// excluded contributions from the full normal matrix, adds binary64
    /// epsilon to monitor thresholds, and repeats the allocation when modes
    /// are counted in full across the three axes. Coordinate PLs are the
    /// upper endpoints of log-risk bisection with a 0.05 m bracket or ten steps.
    ///
    /// Enumeration stops once the unmonitored mass is at most
    /// `p_threshold_unmonitored`, as in MAAST, or after
    /// [`IntegrityAllocation::max_fault_order`] simultaneous fault events,
    /// whichever comes first. MAAST has no order limit. Where it would
    /// enumerate past `max_fault_order`, the result is MAAST's with every
    /// subset above that order left out.
    #[default]
    Conservative,
    /// MAAST 0.4 baseline with fault order selected from the event probabilities
    /// and the unmonitored-risk threshold.
    MaastAutomatic,
    /// First-pass ADD v3.0 equations with a Brent bracketed search.
    ///
    /// The absolute tolerance is 5e-15 m and the relative tolerance is four
    /// times binary64 epsilon. At approach-scale PLs the result can sit about
    /// 1e-14 m below the exact root.
    AddFirstPass,
}

/// Run the ARAIM MHSS algorithm with conservative protection levels.
///
/// Uses [`AraimAlgorithm::Conservative`] for the MAAST 0.4 baseline.
pub fn araim(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
) -> Result<AraimResult, AraimError> {
    araim_with_algorithm(geometry, ism, allocation, AraimAlgorithm::default())
}

/// Return per-mode east, north, and up monitor thresholds and horizontal and
/// vertical protection levels in metres using the selected ARAIM MHSS algorithm.
/// Invalid geometry, integrity support data (`ism`), or allocation returns
/// an [`AraimError`].
pub fn araim_with_algorithm(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    algorithm: AraimAlgorithm,
) -> Result<AraimResult, AraimError> {
    araim_detailed(geometry, ism, allocation, algorithm).map(|detailed| detailed.result)
}

/// Run the selected ARAIM MHSS algorithm and report per-mode disposition.
pub fn araim_detailed(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    algorithm: AraimAlgorithm,
) -> Result<AraimDetailedResult, AraimError> {
    validate_geometry(geometry)?;
    validate_allocation(allocation)?;
    ism.validate()?;

    let effective = geometry
        .rows
        .iter()
        .map(|row| ism.effective_for(row))
        .collect::<Result<Vec<_>, _>>()?;
    let missing_false_alert = (allocation.phmi_vert > 0.0 && allocation.pfa_vert == 0.0)
        || (allocation.phmi_hor > 0.0 && allocation.pfa_hor == 0.0);
    if missing_false_alert
        && (effective.iter().any(|model| model.p_sat > 0.0)
            || geometry.rows.iter().any(|row| {
                ism.constellation(row.system)
                    .is_some_and(|model| model.p_const > 0.0)
            }))
    {
        return Err(AraimError::InvalidAllocation);
    }
    if algorithm != AraimAlgorithm::AddFirstPass {
        let max_order =
            (algorithm == AraimAlgorithm::Conservative).then_some(allocation.max_fault_order);
        return super::maast::solve(geometry, ism, allocation, &effective, max_order);
    }
    let sigma_int_m: Vec<f64> = effective.iter().map(|model| model.sigma_int_m).collect();
    let sigma_acc_m: Vec<f64> = effective.iter().map(|model| model.sigma_acc_m).collect();
    let bias_m: Vec<f64> = effective.iter().map(|model| model.b_nom_m).collect();
    let weights_int: Vec<f64> = sigma_int_m
        .iter()
        .map(|sigma| 1.0 / (sigma * sigma))
        .collect();

    let enumeration = enumerate_fault_modes_checked(geometry, ism, allocation)?;
    let fault_free_int = gain_matrix_enu(geometry, &weights_int)?;
    let sigma_acc_e = metric_sigma(&fault_free_int.enu_rows[0], &sigma_acc_m);
    let sigma_acc_n = metric_sigma(&fault_free_int.enu_rows[1], &sigma_acc_m);
    let sigma_acc_u = metric_sigma(&fault_free_int.enu_rows[2], &sigma_acc_m);

    let observable = enumeration
        .modes
        .iter()
        .skip(1)
        .filter(|hypothesis| {
            let weights = zeroed_weights(geometry, &weights_int, hypothesis);
            let clocks = active_clock_systems(geometry, hypothesis);
            gain_matrix_enu_for_clock_systems(geometry, &weights, &clocks).is_ok()
        })
        .count();
    let k_h = if allocation.pfa_hor == 0.0 || observable == 0 {
        0.0
    } else {
        k_false_alert(allocation.pfa_hor, observable, FalseAlertAxis::Horizontal)?
    };
    let k_v = if allocation.pfa_vert == 0.0 || observable == 0 {
        0.0
    } else {
        k_false_alert(allocation.pfa_vert, observable, FalseAlertAxis::Vertical)?
    };

    let mut p_unmonitored = enumeration.p_unenumerated;
    let mut fault_modes = Vec::with_capacity(enumeration.modes.len());
    for (mode_idx, hypothesis) in enumeration.modes.iter().enumerate() {
        let mode = if mode_idx == 0 {
            compute_monitorable_mode(
                hypothesis,
                MonitorInputs {
                    gain_int: &fault_free_int,
                    fault_free_int: &fault_free_int,
                    sigma_int_m: &sigma_int_m,
                    sigma_acc_m: &sigma_acc_m,
                    bias_m: &bias_m,
                    k: [0.0, 0.0, 0.0],
                },
            )
        } else {
            let weights_int_k = zeroed_weights(geometry, &weights_int, hypothesis);
            let clock_systems_k = active_clock_systems(geometry, hypothesis);
            match gain_matrix_enu_for_clock_systems(geometry, &weights_int_k, &clock_systems_k) {
                Ok(gain_int) => compute_monitorable_mode(
                    hypothesis,
                    MonitorInputs {
                        gain_int: &gain_int,
                        fault_free_int: &fault_free_int,
                        sigma_int_m: &sigma_int_m,
                        sigma_acc_m: &sigma_acc_m,
                        bias_m: &bias_m,
                        k: [k_h, k_h, k_v],
                    },
                ),
                _ => {
                    p_unmonitored += hypothesis.prior;
                    unmonitorable_mode(hypothesis)
                }
            }
        };
        fault_modes.push(mode);
    }
    let mode_statuses: Vec<_> = fault_modes
        .iter()
        .map(|mode| {
            if mode.monitorable {
                FaultModeStatus::Monitored
            } else {
                FaultModeStatus::Unmonitorable
            }
        })
        .collect();

    let budget_scale = match integrity_budget_scale(allocation, p_unmonitored) {
        Ok(scale) => scale,
        Err(AraimError::UnmonitorableFaultMass) => {
            return Ok(AraimDetailedResult {
                result: unavailable_result(
                    fault_modes,
                    p_unmonitored,
                    sigma_acc_e,
                    sigma_acc_n,
                    sigma_acc_u,
                    allocation,
                ),
                mode_statuses,
            });
        }
        Err(error) => return Err(error),
    };
    let solve = |axis, target| solve_optional_coord_pl(&fault_modes, axis, target * budget_scale);
    let pl_e = solve(0, 0.5 * allocation.phmi_hor)?;
    let pl_n = solve(1, 0.5 * allocation.phmi_hor)?;
    let pl_u = solve(2, allocation.phmi_vert)?;
    let roots_converged = pl_e.converged && pl_n.converged && pl_u.converged;
    let emt_m = fault_modes
        .iter()
        .filter(|mode| mode.monitorable)
        .filter(|mode| mode.prior >= allocation.p_emt)
        .map(|mode| mode.threshold_enu_m[2])
        .fold(0.0_f64, f64::max);
    let fault_free_full_rank = fault_modes
        .first()
        .map(|mode| mode.monitorable)
        .unwrap_or(false);

    let available = fault_free_full_rank && roots_converged;
    Ok(AraimDetailedResult {
        result: AraimResult {
            available,
            hpl_m: (pl_e.value_m * pl_e.value_m + pl_n.value_m * pl_n.value_m).sqrt(),
            vpl_m: pl_u.value_m,
            sigma_acc_h_m: (sigma_acc_e * sigma_acc_e + sigma_acc_n * sigma_acc_n).sqrt(),
            sigma_acc_v_m: sigma_acc_u,
            emt_m,
            fault_modes,
            p_unmonitored,
            availability: available,
        },
        mode_statuses,
    })
}

fn unavailable_result(
    fault_modes: Vec<FaultMode>,
    p_unmonitored: f64,
    sigma_acc_e: f64,
    sigma_acc_n: f64,
    sigma_acc_u: f64,
    allocation: &IntegrityAllocation,
) -> AraimResult {
    let emt_m = fault_modes
        .iter()
        .filter(|mode| mode.monitorable)
        .filter(|mode| mode.prior >= allocation.p_emt)
        .map(|mode| mode.threshold_enu_m[2])
        .fold(0.0_f64, f64::max);
    AraimResult {
        available: false,
        hpl_m: f64::INFINITY,
        vpl_m: f64::INFINITY,
        sigma_acc_h_m: (sigma_acc_e * sigma_acc_e + sigma_acc_n * sigma_acc_n).sqrt(),
        sigma_acc_v_m: sigma_acc_u,
        emt_m,
        fault_modes,
        p_unmonitored,
        availability: false,
    }
}

struct MonitorInputs<'a> {
    gain_int: &'a super::protection::GainMatrix,
    fault_free_int: &'a super::protection::GainMatrix,
    sigma_int_m: &'a [f64],
    sigma_acc_m: &'a [f64],
    bias_m: &'a [f64],
    k: [f64; 3],
}

fn compute_monitorable_mode(hypothesis: &FaultHypothesis, inputs: MonitorInputs<'_>) -> FaultMode {
    let mut sigma_int_enu_m = [0.0_f64; 3];
    let mut bias_enu_m = [0.0_f64; 3];
    let mut threshold_enu_m = [0.0_f64; 3];
    for coord in 0..3 {
        sigma_int_enu_m[coord] = metric_sigma(&inputs.gain_int.enu_rows[coord], inputs.sigma_int_m);
        bias_enu_m[coord] = metric_bias(&inputs.gain_int.enu_rows[coord], inputs.bias_m);
        threshold_enu_m[coord] = inputs.k[coord]
            * separation_sigma(
                &inputs.gain_int.enu_rows[coord],
                &inputs.fault_free_int.enu_rows[coord],
                inputs.sigma_acc_m,
            );
    }

    FaultMode {
        excluded: hypothesis.excluded.clone(),
        excluded_constellation: hypothesis.excluded_constellation,
        prior: hypothesis.prior,
        sigma_int_enu_m,
        bias_enu_m,
        threshold_enu_m,
        monitorable: true,
    }
}

fn unmonitorable_mode(hypothesis: &FaultHypothesis) -> FaultMode {
    FaultMode {
        excluded: hypothesis.excluded.clone(),
        excluded_constellation: hypothesis.excluded_constellation,
        prior: hypothesis.prior,
        sigma_int_enu_m: [f64::INFINITY; 3],
        bias_enu_m: [f64::INFINITY; 3],
        threshold_enu_m: [f64::INFINITY; 3],
        monitorable: false,
    }
}

fn zeroed_weights(
    geometry: &AraimGeometry,
    weights: &[f64],
    hypothesis: &FaultHypothesis,
) -> Vec<f64> {
    geometry
        .rows
        .iter()
        .zip(weights)
        .map(|(row, &weight)| {
            if hypothesis.excludes_satellite(row.id, row.system) {
                0.0
            } else {
                weight
            }
        })
        .collect()
}

fn active_clock_systems(geometry: &AraimGeometry, hypothesis: &FaultHypothesis) -> Vec<GnssSystem> {
    geometry
        .clock_systems
        .iter()
        .copied()
        .filter(|&clock_system| {
            geometry.rows.iter().any(|row| {
                !hypothesis.excludes_satellite(row.id, row.system)
                    && clock_system_for_row(row.system, &geometry.clock_systems) == clock_system
            })
        })
        .collect()
}

fn solve_coord_pl(
    modes: &[FaultMode],
    coord: usize,
    integrity_target: f64,
) -> Result<ProtectionLevelSolution, AraimError> {
    let fault_free = modes.first().ok_or(AraimError::NumericalFailure)?;
    if !fault_free.monitorable {
        return Err(AraimError::InsufficientGeometry);
    }
    let fault_free_term = ProtectionEquationTerm {
        prior: 1.0,
        sigma_m: fault_free.sigma_int_enu_m[coord],
        bias_m: fault_free.bias_enu_m[coord],
        threshold_m: 0.0,
    };
    let fault_terms: Vec<ProtectionEquationTerm> = modes
        .iter()
        .skip(1)
        .filter(|mode| mode.monitorable)
        .map(|mode| ProtectionEquationTerm {
            prior: mode.prior,
            sigma_m: mode.sigma_int_enu_m[coord],
            bias_m: mode.bias_enu_m[coord],
            threshold_m: mode.threshold_enu_m[coord],
        })
        .collect();
    solve_protection_level(fault_free_term, &fault_terms, integrity_target)
}

/// The protection level of one axis. An axis with no integrity allocation
/// has no finite level that bounds its error at zero risk, so its level is
/// `+Inf`, MAAST's `-norminv(0)`. It does not affect availability.
fn solve_optional_coord_pl(
    modes: &[FaultMode],
    coord: usize,
    integrity_target: f64,
) -> Result<ProtectionLevelSolution, AraimError> {
    if integrity_target == 0.0 {
        Ok(ProtectionLevelSolution {
            value_m: f64::INFINITY,
            converged: true,
        })
    } else {
        solve_coord_pl(modes, coord, integrity_target)
    }
}

fn integrity_budget_scale(
    allocation: &IntegrityAllocation,
    p_unmonitored: f64,
) -> Result<f64, AraimError> {
    let phmi_split = allocation.phmi_vert + allocation.phmi_hor;
    let scale = 1.0 - p_unmonitored / phmi_split;
    if scale > 0.0 && scale.is_finite() {
        Ok(scale)
    } else {
        Err(AraimError::UnmonitorableFaultMass)
    }
}

fn validate_geometry(geometry: &AraimGeometry) -> Result<(), AraimError> {
    if geometry.clock_systems.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }
    let n_state = 3 + geometry.clock_systems.len();
    if geometry.rows.len() < n_state {
        return Err(AraimError::InsufficientGeometry);
    }
    let mut clock_systems = BTreeSet::new();
    for &system in &geometry.clock_systems {
        if !clock_systems.insert(system) {
            return Err(AraimError::InsufficientGeometry);
        }
    }

    let mut ids = BTreeSet::new();
    for row in &geometry.rows {
        if row.id.system != row.system || !ids.insert(row.id) {
            return Err(AraimError::InsufficientGeometry);
        }
        if !(-core::f64::consts::FRAC_PI_2..=core::f64::consts::FRAC_PI_2)
            .contains(&row.elevation_rad)
        {
            return Err(AraimError::InsufficientGeometry);
        }
        let los = row.line_of_sight;
        let norm = (los.e_x * los.e_x + los.e_y * los.e_y + los.e_z * los.e_z).sqrt();
        if !norm.is_finite() || (norm - 1.0).abs() > 1.0e-3 {
            return Err(AraimError::InsufficientGeometry);
        }
    }
    Ok(())
}

fn validate_allocation(allocation: &IntegrityAllocation) -> Result<(), AraimError> {
    let phmi_split = allocation.phmi_vert + allocation.phmi_hor;
    let phmi_split_tolerance = allocation.phmi_total * 16.0 * f64::EPSILON;
    let valid = validate_probability(allocation.phmi_total, false)
        && validate_probability(allocation.phmi_vert, true)
        && validate_probability(allocation.phmi_hor, true)
        && validate_probability(allocation.pfa_vert, true)
        && validate_probability(allocation.pfa_hor, true)
        && validate_probability(allocation.p_threshold_unmonitored, true)
        && validate_probability(allocation.p_emt, false)
        && allocation.p_threshold_unmonitored < allocation.phmi_total
        && (allocation.phmi_vert > 0.0 || allocation.pfa_vert == 0.0)
        && (allocation.phmi_hor > 0.0 || allocation.pfa_hor == 0.0)
        && phmi_split <= allocation.phmi_total + phmi_split_tolerance;
    if valid {
        Ok(())
    } else {
        Err(AraimError::InvalidAllocation)
    }
}
