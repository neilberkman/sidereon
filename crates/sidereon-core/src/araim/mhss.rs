//! Multi-hypothesis solution-separation (MHSS) ARAIM snapshot solver.
//!
//! Orchestrates fault-mode enumeration ([`super::fault_modes`]), fault-tolerant
//! subset WLS solutions ([`super::subset_solutions`]), and protection-level
//! evaluation ([`super::integrity_solver`] and [`super::protection`]) according
//! to:
//! - EU-US Working Group C, ARAIM Technical Subgroup, *WG-C Advanced RAIM
//!   Technical Subgroup Reference Airborne Algorithm Description Document*
//!   (ADD), Version 3.1, June 20, 2019, Sections 3.1 & 4.3–4.10, Appendices
//!   B–D.
//! - EU-U.S. Cooperation on Satellite Navigation, Working Group C – ARAIM
//!   Technical Subgroup, *Milestone 3 Report*, Final Version, February 25,
//!   2016, Annex A Sections A.III & A.VII–A.IX (pp. 75–97).
//! - J. Blanch, T. Walter, P. Enge, Y. Lee, B. Pervan, M. Rippl, A. Spletter,
//!   and V. Kropp, "Baseline Advanced RAIM User Algorithm and Possible
//!   Improvements," *IEEE Transactions on Aerospace and Electronic Systems*,
//!   2015 (baseline MHSS user algorithm framework).

use crate::id::{GnssSatelliteId, GnssSystem};

use super::fault_modes::enumerate_fault_modes_validated;
use super::integrity_solver::{
    adjusted_axis_targets, build_axis_terms, compute_emt, compute_thresholds,
    solve_axis_protection_level_conservative, solve_two_pass,
};
use super::ism::Ism;
use super::protection::solve_protection_level;
use super::subset_solutions::{collect_effective_ism, evaluate_subsets, validate_geometry};
use super::{validate_input_probability, AraimError, AraimGeometry, IntegrityAllocation};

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
    /// Total unmonitored fault probability mass (unenumerated, geometrically
    /// unmonitorable, and any modes excluded during the second allocation pass).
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
    /// Two-pass WG-C Reference ADD v3.1 MHSS algorithm, the default of
    /// [`araim`].
    ///
    /// Enumerates fault modes up to [`IntegrityAllocation::max_fault_order`]
    /// in descending probability within each fault degree (breaking ties by
    /// canonical GNSS identity), consolidates same-constellation satellite
    /// modes per ADD v3.1 Eqs. (18)–(19) (`F_C = 0.01`), filters rank-deficient
    /// subsets (Eq. (20)), applies the second-pass double-counting exclusion
    /// (Eqs. (36)–(39)), and returns the conservative upper endpoint of a
    /// log-risk bracketed root search converged to `4 * f64::EPSILON`.
    #[default]
    Conservative,
    /// Two-pass WG-C Reference ADD v3.1 MHSS algorithm (Sections 4.6–4.10,
    /// Eqs. (14)–(20), (21)–(29), (33)–(40), (44)) with automatic maximum
    /// fault order selected from the exact Poisson-binomial tail probability
    /// of `r + 1` or more independent events against `p_threshold_unmonitored`
    /// (Milestone 3 Report Annex A Section A.III.7 Eq. (7) and Section A.VIII.2,
    /// pp. 80 & 93–94). Applies combined-mass fault consolidation (ADD v3.1
    /// Eqs. (18)–(19)), two-pass double-counting exclusion (Eqs. (36)–(39)),
    /// and conservative log-risk upper-endpoint root convergence to
    /// `4 * f64::EPSILON`.
    MaastAutomatic,
    /// Single-pass WG-C Reference ADD v3.1 / v3.0 equations (Sections 4.6–4.10)
    /// solved with a Brent bracketed search (`xtol = 5e-15 m`,
    /// `rtol = 4 * f64::EPSILON`), omitting the second-pass double-counting
    /// removal.
    AddFirstPass,
}

/// Run the ARAIM MHSS algorithm with conservative protection levels.
///
/// Uses [`AraimAlgorithm::Conservative`].
///
/// # Input range
///
/// - Effective integrity and accuracy range sigmas must lie in `[1e-30, 1e30]` m
///   (`sigma_ura_m <= 1e30` m), with the largest-to-smallest integrity sigma
///   ratio and largest-to-smallest accuracy sigma ratio across the geometry
///   each at most `1e15`, nominal biases `b_nom_m` in `[0, 1e30]` m, and fault
///   probabilities (`p_sat`, `p_const`) equal to `0` or in `[1e-100, 1)`;
///   inputs outside this range return [`AraimError::InvalidIsm`].
/// - Integrity and continuity budgets (`phmi_total`, `phmi_vert`, `phmi_hor`,
///   `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, `p_emt`) must be `0`
///   where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
///   `pfa` when no fault modes are monitored) or in `[1e-100, 1)`, with
///   `phmi_total` strictly positive; inputs outside this range return
///   [`AraimError::InvalidAllocation`].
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
///
/// # Input range
///
/// - Effective integrity and accuracy range sigmas must lie in `[1e-30, 1e30]` m
///   (`sigma_ura_m <= 1e30` m), with the largest-to-smallest integrity sigma
///   ratio and largest-to-smallest accuracy sigma ratio across the geometry
///   each at most `1e15`, nominal biases `b_nom_m` in `[0, 1e30]` m, and fault
///   probabilities (`p_sat`, `p_const`) equal to `0` or in `[1e-100, 1)`;
///   inputs outside this range return [`AraimError::InvalidIsm`].
/// - Integrity and continuity budgets (`phmi_total`, `phmi_vert`, `phmi_hor`,
///   `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, `p_emt`) must be `0`
///   where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
///   `pfa` when no fault modes are monitored) or in `[1e-100, 1)`, with
///   `phmi_total` strictly positive; inputs outside this range return
///   [`AraimError::InvalidAllocation`].
pub fn araim_with_algorithm(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    algorithm: AraimAlgorithm,
) -> Result<AraimResult, AraimError> {
    araim_detailed(geometry, ism, allocation, algorithm).map(|detailed| detailed.result)
}

/// Run the selected ARAIM MHSS algorithm and report per-mode disposition.
///
/// # Input range
///
/// - Effective integrity and accuracy range sigmas must lie in `[1e-30, 1e30]` m
///   (`sigma_ura_m <= 1e30` m), with the largest-to-smallest integrity sigma
///   ratio and largest-to-smallest accuracy sigma ratio across the geometry
///   each at most `1e15`, nominal biases `b_nom_m` in `[0, 1e30]` m, and fault
///   probabilities (`p_sat`, `p_const`) equal to `0` or in `[1e-100, 1)`;
///   inputs outside this range return [`AraimError::InvalidIsm`].
/// - Integrity and continuity budgets (`phmi_total`, `phmi_vert`, `phmi_hor`,
///   `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, `p_emt`) must be `0`
///   where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
///   `pfa` when no fault modes are monitored) or in `[1e-100, 1)`, with
///   `phmi_total` strictly positive; inputs outside this range return
///   [`AraimError::InvalidAllocation`].
pub fn araim_detailed(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    algorithm: AraimAlgorithm,
) -> Result<AraimDetailedResult, AraimError> {
    validate_geometry(geometry)?;
    ism.validate()?;
    let effective = collect_effective_ism(geometry, ism)?;
    validate_allocation(allocation)?;

    let automatic_order = matches!(algorithm, AraimAlgorithm::MaastAutomatic);
    let enumeration = enumerate_fault_modes_validated(geometry, ism, allocation, automatic_order)?;
    let evaluated = evaluate_subsets(geometry, &effective, &enumeration.modes)?;
    let p_unmonitored_initial = enumeration.p_unenumerated + evaluated.p_unobservable;

    let solved = match algorithm {
        AraimAlgorithm::Conservative | AraimAlgorithm::MaastAutomatic => solve_two_pass(
            &enumeration.modes,
            &evaluated.metrics,
            p_unmonitored_initial,
            allocation,
        )?,
        AraimAlgorithm::AddFirstPass => solve_first_pass_brent(
            &enumeration.modes,
            &evaluated.metrics,
            p_unmonitored_initial,
            allocation,
        )?,
    };

    let fault_modes: Vec<FaultMode> = enumeration
        .modes
        .into_iter()
        .zip(evaluated.metrics)
        .zip(solved.thresholds_enu_m)
        .map(|((mode, metric), threshold_enu_m)| FaultMode {
            excluded: mode.hypothesis.excluded,
            excluded_constellation: mode.hypothesis.excluded_constellation,
            prior: mode.hypothesis.prior,
            sigma_int_enu_m: metric.sigma_int_enu_m,
            bias_enu_m: metric.bias_enu_m,
            threshold_enu_m,
            monitorable: metric.monitorable,
        })
        .collect();

    let result = AraimResult {
        available: solved.available,
        hpl_m: solved.hpl_m,
        vpl_m: solved.vpl_m,
        sigma_acc_h_m: evaluated.sigma_acc_h_m,
        sigma_acc_v_m: evaluated.sigma_acc_v_m,
        emt_m: solved.emt_m,
        fault_modes,
        p_unmonitored: solved.p_unmonitored,
        availability: solved.available,
    };

    Ok(AraimDetailedResult {
        result,
        mode_statuses: solved.mode_statuses,
    })
}

fn solve_first_pass_brent(
    modes: &[super::fault_modes::EnumeratedMode],
    metrics: &[super::subset_solutions::SubsetMetric],
    p_unmonitored: f64,
    allocation: &IntegrityAllocation,
) -> Result<super::integrity_solver::IntegritySolveOutput, AraimError> {
    let mut statuses = Vec::with_capacity(modes.len());
    statuses.push(FaultModeStatus::Monitored);
    for metric in metrics.iter().skip(1) {
        statuses.push(if metric.monitorable {
            FaultModeStatus::Monitored
        } else {
            FaultModeStatus::Unmonitorable
        });
    }

    let thresholds = compute_thresholds(metrics, &statuses, allocation)?;
    let emt_m = compute_emt(modes, &thresholds, &statuses, allocation);
    let phmi_budget = allocation.phmi_vert + allocation.phmi_hor;

    if p_unmonitored >= phmi_budget {
        return Ok(super::integrity_solver::IntegritySolveOutput {
            available: false,
            hpl_m: f64::INFINITY,
            vpl_m: f64::INFINITY,
            emt_m,
            p_unmonitored,
            thresholds_enu_m: thresholds,
            mode_statuses: statuses,
        });
    }

    let (target_hor_axis, target_vert) = adjusted_axis_targets(allocation, p_unmonitored);
    let mut hor_ok = true;
    let mut vert_ok = true;

    let hpl_m = if let Some(target_h) = target_hor_axis {
        let (ff_e, terms_e) = build_axis_terms(modes, metrics, &thresholds, &statuses, 0);
        let (ff_n, terms_n) = build_axis_terms(modes, metrics, &thresholds, &statuses, 1);
        let (east, east_ok) = solve_brent_or_log_tail(ff_e, &terms_e, target_h)?;
        let (north, north_ok) = solve_brent_or_log_tail(ff_n, &terms_n, target_h)?;
        hor_ok = east_ok && north_ok && east.is_finite() && north.is_finite();
        let h = libm::hypot(east, north);
        if !h.is_finite() {
            return Err(AraimError::NumericalFailure);
        }
        h
    } else {
        f64::INFINITY
    };

    let vpl_m = if let Some(target_v) = target_vert {
        let (ff_v, terms_v) = build_axis_terms(modes, metrics, &thresholds, &statuses, 2);
        let (up, up_ok) = solve_brent_or_log_tail(ff_v, &terms_v, target_v)?;
        vert_ok = up_ok && up.is_finite();
        up
    } else {
        f64::INFINITY
    };

    Ok(super::integrity_solver::IntegritySolveOutput {
        available: hor_ok && vert_ok,
        hpl_m,
        vpl_m,
        emt_m,
        p_unmonitored,
        thresholds_enu_m: thresholds,
        mode_statuses: statuses,
    })
}

fn solve_brent_or_log_tail(
    fault_free: super::protection::ProtectionEquationTerm,
    fault_terms: &[super::protection::ProtectionEquationTerm],
    target_risk: f64,
) -> Result<(f64, bool), AraimError> {
    if fault_free.sigma_m < 1.0e-3 || fault_terms.iter().any(|term| term.sigma_m < 1.0e-3) {
        let value = solve_axis_protection_level_conservative(fault_free, fault_terms, target_risk)?;
        return Ok((value, value.is_finite()));
    }
    let solution = solve_protection_level(fault_free, fault_terms, target_risk)?;
    Ok((solution.value_m, solution.converged))
}

/// Validate all fields of [`IntegrityAllocation`] against ADD v3.1 Section 4.3
/// Eqs. (9)–(10) (p. 10) and the documented probability range.
fn validate_allocation(allocation: &IntegrityAllocation) -> Result<(), AraimError> {
    if !validate_input_probability(allocation.phmi_total, false)
        || !validate_input_probability(allocation.phmi_vert, true)
        || !validate_input_probability(allocation.phmi_hor, true)
        || !validate_input_probability(allocation.pfa_vert, true)
        || !validate_input_probability(allocation.pfa_hor, true)
        || !validate_input_probability(allocation.p_threshold_unmonitored, true)
        || !validate_input_probability(allocation.p_emt, true)
    {
        return Err(AraimError::InvalidAllocation);
    }
    let phmi_split = allocation.phmi_vert + allocation.phmi_hor;
    if !phmi_split.is_finite()
        || phmi_split <= 0.0
        || phmi_split > allocation.phmi_total + 16.0 * f64::EPSILON * allocation.phmi_total
    {
        return Err(AraimError::InvalidAllocation);
    }
    // ADD v3.1 Section 4.3 Eq. (10) (p. 10): P_THRES < P_HMI.
    if allocation.p_threshold_unmonitored >= allocation.phmi_total {
        return Err(AraimError::InvalidAllocation);
    }
    if (allocation.phmi_vert == 0.0 && allocation.pfa_vert > 0.0)
        || (allocation.phmi_hor == 0.0 && allocation.pfa_hor > 0.0)
    {
        return Err(AraimError::InvalidAllocation);
    }
    Ok(())
}
