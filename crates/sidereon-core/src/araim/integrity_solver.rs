//! ARAIM monitor thresholds, two-pass integrity-risk allocation, conservative
//! upper-endpoint protection-level root solver, and effective monitor threshold.
//!
//! Implements:
//! - EU-US Working Group C, ARAIM Technical Subgroup, *WG-C Advanced RAIM
//!   Technical Subgroup Reference Airborne Algorithm Description Document*
//!   (ADD), Version 3.1, June 20, 2019:
//!   Section 4.1 Eqs. (7)–(8) (p. 8), Section 4.8 Eqs. (27)–(29) (p. 14),
//!   Section 4.9 Eqs. (33)–(39) (pp. 15–17), Section 4.10 Eq. (44) (p. 18),
//!   and Appendix B Eqs. (68)–(73), (76) (pp. 27–29).
//! - EU-U.S. Cooperation on Satellite Navigation, Working Group C – ARAIM
//!   Technical Subgroup, *Milestone 3 Report*, Final Version, February 25,
//!   2016, Annex A Sections A.III.9–A.III.11 & A.VII Eqs. (18)–(34), (41)–(48)
//!   (pp. 83–86, 91–93).
//!
//! ## Numerical choices where the specification leaves freedom
//!
//! ADD v3.1 Section 4.9 requires each coordinate protection level to lie within
//! `TOL_PL = 0.05 m` of the solution of Eqs. (33)–(34) and Appendix B takes the
//! upper endpoint of a bracketed search so the returned level is conservative.
//! Rather than stopping at a coarse `0.05 m` bracket (which introduces
//! quantization jitter and can mask monotonicity in fault probabilities), this
//! solver works in log-risk space (`ln P_exceed(y) - ln target`) using
//! IEEE-754 bit-space bisection to collapse wide positive brackets and
//! safeguarded secant steps (exploiting the log-concavity noted in Appendix B
//! Eq. (76)) with linear bisection fallback once narrow, tightening the
//! bracket until `up - low <= 4 * f64::EPSILON * up` (or adjacent binary64
//! values), and returning the upper endpoint `up` where `P_exceed(up) <= target`.

use core::f64::consts::LN_2;

use crate::astro::math::cephes;
use crate::astro::math::special::portable_log;

use super::fault_modes::{neumaier_add, EnumeratedMode};
use super::mhss::FaultModeStatus;
use super::protection::{k_false_alert, FalseAlertAxis, ProtectionEquationTerm};
use super::subset_solutions::SubsetMetric;
use super::{AraimError, IntegrityAllocation};

/// Maximum safeguarded root-search iterations (exceeds binary64 bisection depth).
const MAX_ROOT_ITERATIONS: usize = 256;

/// Output of the two-pass integrity-risk solver.
#[derive(Debug, Clone)]
pub(crate) struct IntegritySolveOutput {
    pub available: bool,
    pub hpl_m: f64,
    pub vpl_m: f64,
    pub emt_m: f64,
    pub p_unmonitored: f64,
    pub thresholds_enu_m: Vec<[f64; 3]>,
    pub mode_statuses: Vec<FaultModeStatus>,
}

/// Run the full two-pass WG-C ADD v3.1 integrity-risk allocation:
/// Pass 1 solves the monitor thresholds and protection levels over all
/// full-rank subsets; if any monitored mode exceeds a unit sum of modified-Q
/// tails across the three axes (ADD v3.1 Eq. (37)), Pass 2 moves those modes
/// into `p_unmonitored` (Eq. (38)), recomputes thresholds for the smaller
/// monitored count (Eq. (39)), and re-solves the protection levels.
pub(crate) fn solve_two_pass(
    modes: &[EnumeratedMode],
    metrics: &[SubsetMetric],
    p_unmonitored_initial: f64,
    allocation: &IntegrityAllocation,
) -> Result<IntegritySolveOutput, AraimError> {
    let mut statuses = Vec::with_capacity(modes.len());
    statuses.push(FaultModeStatus::Monitored);
    for metric in metrics.iter().skip(1) {
        statuses.push(if metric.monitorable {
            FaultModeStatus::Monitored
        } else {
            FaultModeStatus::Unmonitorable
        });
    }

    let phmi_budget = allocation.phmi_vert + allocation.phmi_hor;
    if p_unmonitored_initial >= phmi_budget {
        let thresholds = compute_thresholds(metrics, &statuses, allocation)?;
        let emt_m = compute_emt(modes, &thresholds, &statuses, allocation);
        return Ok(IntegritySolveOutput {
            available: false,
            hpl_m: f64::INFINITY,
            vpl_m: f64::INFINITY,
            emt_m,
            p_unmonitored: p_unmonitored_initial,
            thresholds_enu_m: thresholds,
            mode_statuses: statuses,
        });
    }

    // Pass 1: all full-rank fault modes monitored.
    let pass1 = solve_single_pass_conservative(
        modes,
        metrics,
        &statuses,
        p_unmonitored_initial,
        allocation,
    )?;

    if !pass1.available {
        return Ok(IntegritySolveOutput {
            available: false,
            hpl_m: pass1.hpl_m,
            vpl_m: pass1.vpl_m,
            emt_m: pass1.emt_m,
            p_unmonitored: p_unmonitored_initial,
            thresholds_enu_m: pass1.thresholds_enu_m,
            mode_statuses: statuses,
        });
    }

    // Check double-counting criterion (ADD v3.1 Section 4.9 Eq. (37), p. 17;
    // Milestone 3 Report Annex A Section A.III.10.3 Eq. (28), p. 85).
    let mut excluded_indices = Vec::new();
    let mut excluded_mass_sum = 0.0_f64;
    let mut excluded_mass_comp = 0.0_f64;
    for k in 1..modes.len() {
        if statuses[k] != FaultModeStatus::Monitored {
            continue;
        }
        let triple_sum = modified_q_axis(
            pass1.axis_pl_m[0],
            pass1.thresholds_enu_m[k][0],
            metrics[k].bias_enu_m[0],
            metrics[k].sigma_int_enu_m[0],
        ) + modified_q_axis(
            pass1.axis_pl_m[1],
            pass1.thresholds_enu_m[k][1],
            metrics[k].bias_enu_m[1],
            metrics[k].sigma_int_enu_m[1],
        ) + modified_q_axis(
            pass1.axis_pl_m[2],
            pass1.thresholds_enu_m[k][2],
            metrics[k].bias_enu_m[2],
            metrics[k].sigma_int_enu_m[2],
        );
        if triple_sum >= 1.0 {
            excluded_indices.push(k);
            neumaier_add(
                &mut excluded_mass_sum,
                &mut excluded_mass_comp,
                modes[k].hypothesis.prior,
            );
        }
    }

    if excluded_indices.is_empty() {
        return Ok(IntegritySolveOutput {
            available: pass1.available,
            hpl_m: pass1.hpl_m,
            vpl_m: pass1.vpl_m,
            emt_m: pass1.emt_m,
            p_unmonitored: p_unmonitored_initial,
            thresholds_enu_m: pass1.thresholds_enu_m,
            mode_statuses: statuses,
        });
    }

    // Pass 2: move double-counted modes into unmonitored mass (Eqs. (38)-(39)).
    let p_unmonitored_new = p_unmonitored_initial + (excluded_mass_sum + excluded_mass_comp);
    for k in excluded_indices {
        statuses[k] = FaultModeStatus::RemovedInAllocation;
    }

    if p_unmonitored_new >= phmi_budget {
        let mut thresholds = compute_thresholds(metrics, &statuses, allocation)?;
        preserve_removed_thresholds(&mut thresholds, &pass1.thresholds_enu_m, &statuses);
        let emt_m = compute_emt(modes, &thresholds, &statuses, allocation);
        return Ok(IntegritySolveOutput {
            available: false,
            hpl_m: f64::INFINITY,
            vpl_m: f64::INFINITY,
            emt_m,
            p_unmonitored: p_unmonitored_new,
            thresholds_enu_m: thresholds,
            mode_statuses: statuses,
        });
    }

    let mut pass2 =
        solve_single_pass_conservative(modes, metrics, &statuses, p_unmonitored_new, allocation)?;
    preserve_removed_thresholds(
        &mut pass2.thresholds_enu_m,
        &pass1.thresholds_enu_m,
        &statuses,
    );

    Ok(IntegritySolveOutput {
        available: pass2.available,
        hpl_m: pass2.hpl_m,
        vpl_m: pass2.vpl_m,
        emt_m: pass2.emt_m,
        p_unmonitored: p_unmonitored_new,
        thresholds_enu_m: pass2.thresholds_enu_m,
        mode_statuses: statuses,
    })
}

fn preserve_removed_thresholds(
    thresholds: &mut [[f64; 3]],
    pass1_thresholds: &[[f64; 3]],
    statuses: &[FaultModeStatus],
) {
    for (k, &status) in statuses.iter().enumerate().skip(1) {
        if status == FaultModeStatus::RemovedInAllocation {
            thresholds[k] = pass1_thresholds[k];
        }
    }
}

struct SinglePassResult {
    available: bool,
    axis_pl_m: [f64; 3],
    hpl_m: f64,
    vpl_m: f64,
    emt_m: f64,
    thresholds_enu_m: Vec<[f64; 3]>,
}

fn solve_single_pass_conservative(
    modes: &[EnumeratedMode],
    metrics: &[SubsetMetric],
    statuses: &[FaultModeStatus],
    p_unmonitored: f64,
    allocation: &IntegrityAllocation,
) -> Result<SinglePassResult, AraimError> {
    let thresholds = compute_thresholds(metrics, statuses, allocation)?;
    let emt_m = compute_emt(modes, &thresholds, statuses, allocation);

    let (target_hor_axis, target_vert) = adjusted_axis_targets(allocation, p_unmonitored);

    let mut axis_pl_m = [f64::INFINITY; 3];
    let mut hor_ok = true;
    let mut vert_ok = true;

    if let Some(target_h) = target_hor_axis {
        let (ff_e, terms_e) = build_axis_terms(modes, metrics, &thresholds, statuses, 0);
        let (ff_n, terms_n) = build_axis_terms(modes, metrics, &thresholds, statuses, 1);
        let east = solve_axis_protection_level_conservative(ff_e, &terms_e, target_h)?;
        let north = solve_axis_protection_level_conservative(ff_n, &terms_n, target_h)?;
        axis_pl_m[0] = east;
        axis_pl_m[1] = north;
        hor_ok = east.is_finite() && north.is_finite();
    }

    if let Some(target_v) = target_vert {
        let (ff_v, terms_v) = build_axis_terms(modes, metrics, &thresholds, statuses, 2);
        let up = solve_axis_protection_level_conservative(ff_v, &terms_v, target_v)?;
        axis_pl_m[2] = up;
        vert_ok = up.is_finite();
    }

    let hpl_m = if target_hor_axis.is_some() {
        let h = libm::hypot(axis_pl_m[0], axis_pl_m[1]);
        if !h.is_finite() {
            return Err(AraimError::NumericalFailure);
        }
        h
    } else {
        f64::INFINITY
    };

    let vpl_m = if target_vert.is_some() {
        axis_pl_m[2]
    } else {
        f64::INFINITY
    };

    let available = hor_ok && vert_ok;
    Ok(SinglePassResult {
        available,
        axis_pl_m,
        hpl_m,
        vpl_m,
        emt_m,
        thresholds_enu_m: thresholds,
    })
}

/// Adjusted integrity-risk targets `(PHMI_HOR_ADJ / 2, PHMI_VERT_ADJ)` from
/// ADD v3.1 Section 4.9 Eqs. (33)–(34) (p. 16) and Appendix B Eq. (70) (p. 28).
/// Returns `None` for an axis whose integrity allocation is zero.
pub(crate) fn adjusted_axis_targets(
    allocation: &IntegrityAllocation,
    p_unmonitored: f64,
) -> (Option<f64>, Option<f64>) {
    let phmi_budget = allocation.phmi_vert + allocation.phmi_hor;
    let remaining = phmi_budget - p_unmonitored;
    if !remaining.is_finite() || remaining <= 0.0 {
        return (None, None);
    }

    let target_hor_axis = if allocation.phmi_hor > 0.0 {
        let adjusted = if allocation.phmi_vert == 0.0 {
            remaining
        } else if p_unmonitored == 0.0 {
            allocation.phmi_hor
        } else {
            allocation.phmi_hor * (remaining / phmi_budget)
        };
        Some(0.5 * adjusted)
    } else {
        None
    };

    let target_vert = if allocation.phmi_vert > 0.0 {
        let adjusted = if allocation.phmi_hor == 0.0 {
            remaining
        } else if p_unmonitored == 0.0 {
            allocation.phmi_vert
        } else {
            allocation.phmi_vert * (remaining / phmi_budget)
        };
        Some(adjusted)
    } else {
        None
    };

    (target_hor_axis, target_vert)
}

/// Compute solution-separation thresholds `T_{k,q} = K_{fa,q} * sigma_{ss,q}^(k)`
/// for every active monitored mode per ADD v3.1 Section 4.8 Eqs. (27)–(29) (p. 14).
///
/// Unmonitorable (rank-deficient) modes report `[+Inf; 3]` thresholds.
/// When at least one fault mode is monitored, every active axis (`phmi > 0`)
/// requires a strictly positive false-alert allocation (`pfa > 0`).
pub(crate) fn compute_thresholds(
    metrics: &[SubsetMetric],
    statuses: &[FaultModeStatus],
    allocation: &IntegrityAllocation,
) -> Result<Vec<[f64; 3]>, AraimError> {
    let n_monitored = statuses
        .iter()
        .skip(1)
        .filter(|&&status| status == FaultModeStatus::Monitored)
        .count();

    let (k_fa_h, k_fa_v) = if n_monitored == 0 {
        (0.0, 0.0)
    } else {
        let kh = if allocation.phmi_hor > 0.0 {
            if allocation.pfa_hor <= 0.0 {
                return Err(AraimError::InvalidAllocation);
            }
            k_false_alert(allocation.pfa_hor, n_monitored, FalseAlertAxis::Horizontal)?
        } else {
            0.0
        };
        let kv = if allocation.phmi_vert > 0.0 {
            if allocation.pfa_vert <= 0.0 {
                return Err(AraimError::InvalidAllocation);
            }
            k_false_alert(allocation.pfa_vert, n_monitored, FalseAlertAxis::Vertical)?
        } else {
            0.0
        };
        (kh, kv)
    };

    let mut thresholds = vec![[0.0_f64; 3]; metrics.len()];
    for (k, (metric, &status)) in metrics.iter().zip(statuses).enumerate().skip(1) {
        if status == FaultModeStatus::Unmonitorable {
            thresholds[k] = [f64::INFINITY; 3];
            continue;
        }
        if status != FaultModeStatus::Monitored {
            continue;
        }
        let te = k_fa_h * metric.sigma_ss_enu_m[0];
        let tn = k_fa_h * metric.sigma_ss_enu_m[1];
        let tu = k_fa_v * metric.sigma_ss_enu_m[2];
        if !te.is_finite() || !tn.is_finite() || !tu.is_finite() {
            return Err(AraimError::NumericalFailure);
        }
        thresholds[k] = [te, tn, tu];
    }
    Ok(thresholds)
}

/// Effective Monitor Threshold per ADD v3.1 Section 4.10 Eq. (44) (p. 18):
/// `EMT = max_{k monitored, p_fault,k >= P_EMT} T_{k,3}`.
pub(crate) fn compute_emt(
    modes: &[EnumeratedMode],
    thresholds: &[[f64; 3]],
    statuses: &[FaultModeStatus],
    allocation: &IntegrityAllocation,
) -> f64 {
    let mut emt = 0.0_f64;
    for k in 1..modes.len() {
        if statuses[k] == FaultModeStatus::Monitored
            && modes[k].hypothesis.prior >= allocation.p_emt
        {
            emt = emt.max(thresholds[k][2]);
        }
    }
    emt
}

pub(crate) fn build_axis_terms(
    modes: &[EnumeratedMode],
    metrics: &[SubsetMetric],
    thresholds: &[[f64; 3]],
    statuses: &[FaultModeStatus],
    axis: usize,
) -> (ProtectionEquationTerm, Vec<ProtectionEquationTerm>) {
    let fault_free = ProtectionEquationTerm {
        prior: 1.0,
        sigma_m: metrics[0].sigma_int_enu_m[axis],
        bias_m: metrics[0].bias_enu_m[axis],
        threshold_m: 0.0,
    };
    let mut fault_terms = Vec::new();
    for k in 1..modes.len() {
        if statuses[k] == FaultModeStatus::Monitored && modes[k].hypothesis.prior > 0.0 {
            fault_terms.push(ProtectionEquationTerm {
                prior: modes[k].hypothesis.prior,
                sigma_m: metrics[k].sigma_int_enu_m[axis],
                bias_m: metrics[k].bias_enu_m[axis],
                threshold_m: thresholds[k][axis],
            });
        }
    }
    (fault_free, fault_terms)
}

/// Solve `P_exceed(y) = target_risk` in log-risk space, returning the
/// conservative upper endpoint `y_up` satisfying `P_exceed(y_up) <= target_risk`
/// within `4 * f64::EPSILON * y_up` of the exact root.
pub(crate) fn solve_axis_protection_level_conservative(
    fault_free: ProtectionEquationTerm,
    fault_terms: &[ProtectionEquationTerm],
    target_risk: f64,
) -> Result<f64, AraimError> {
    if !target_risk.is_finite() || target_risk <= 0.0 || target_risk >= 1.0 {
        return Err(AraimError::InvalidAllocation);
    }
    let log_target = portable_log(target_risk);
    validate_term(fault_free)?;
    for &term in fault_terms {
        validate_term(term)?;
    }

    // Closed-form exact solution when no fault modes are monitored:
    // 2 * Q((y - b0) / sigma0) = target_risk.
    if fault_terms.is_empty() {
        let k = normal_q_inv_prob(0.5 * target_risk)?;
        let mut y = (k * fault_free.sigma_m + fault_free.bias_m).max(0.0);
        if !y.is_finite() {
            return Err(AraimError::NumericalFailure);
        }
        // Guarantee conservative upper bound P_exceed(y) <= target_risk even
        // when floating-point rounding places `y` one ULP below the root.
        for _ in 0..8 {
            let log_risk = LN_2 + log_normal_q((y - fault_free.bias_m) / fault_free.sigma_m);
            if log_risk <= log_target {
                break;
            }
            y = y.next_up();
            if !y.is_finite() {
                return Err(AraimError::NumericalFailure);
            }
        }
        return Ok(y);
    }

    let log_priors: Vec<f64> = fault_terms
        .iter()
        .map(|term| portable_log(term.prior))
        .collect();

    let log_residual = |y: f64| -> f64 {
        let log_risk = log_p_exceed(y, fault_free, fault_terms, &log_priors);
        log_risk - log_target
    };

    if log_residual(0.0) <= 0.0 {
        return Ok(0.0);
    }

    // Analytical initial bracket [low, up] from ADD v3.1 Appendix B Eqs. (71)-(72) (p. 28).
    let n_terms = (fault_terms.len() + 1) as f64;
    let k_ff_low = normal_q_inv_prob(0.5 * target_risk)?;
    let k_ff_up = normal_q_inv_prob(target_risk / (2.0 * n_terms))?;
    let mut low = k_ff_low * fault_free.sigma_m + fault_free.bias_m;
    let mut up = k_ff_up * fault_free.sigma_m + fault_free.bias_m;

    for term in fault_terms {
        let offset = term.threshold_m + term.bias_m;
        if term.prior > target_risk {
            let ratio = target_risk / term.prior;
            if ratio < 0.5 {
                let q = normal_q_inv_prob(ratio)?;
                low = low.max(q * term.sigma_m + offset);
            } else {
                // Since modified Q equals 1 for u <= 0 and drops to 0.5 at u = 0+,
                // any prior > target_risk forces the root to lie at least at `offset`.
                low = low.max(offset);
            }
        }

        let per_mode = target_risk / (term.prior * n_terms);
        if per_mode < 1.0 {
            if per_mode < 0.5 {
                let q = normal_q_inv_prob(per_mode)?;
                up = up.max(q * term.sigma_m + offset);
            } else {
                up = up.max(offset.next_up());
            }
        }
    }

    if !low.is_finite() || !up.is_finite() {
        return Err(AraimError::NumericalFailure);
    }
    low = low.max(0.0);
    up = up.max(low);

    // Verify strict sign-change bracket f(low) > 0 >= f(up).
    if log_residual(low) <= 0.0 {
        up = low;
        low *= 0.5;
        while low > 0.0 && log_residual(low) <= 0.0 {
            up = low;
            low *= 0.5;
        }
        if log_residual(low) <= 0.0 {
            return Ok(low);
        }
    }

    while log_residual(up) > 0.0 {
        low = up;
        up = if up == 0.0 { 1.0 } else { up * 2.0 };
        if !up.is_finite() {
            return Err(AraimError::NumericalFailure);
        }
    }

    let mut f_low = log_residual(low);
    let mut f_up = log_residual(up);
    let mut secant_stalls = 0u32;

    for _ in 0..MAX_ROOT_ITERATIONS {
        let width = up - low;
        let tol = 4.0 * f64::EPSILON * up.abs();
        if width <= tol || low.next_up() >= up {
            return Ok(up);
        }

        let wide_bracket = low == 0.0 || up > 16.0 * low;
        let probe = if wide_bracket {
            bit_midpoint_nonnegative(low, up)
        } else {
            let mid = low + 0.5 * width;
            if secant_stalls < 2 && f_low.is_finite() && f_up.is_finite() && f_low > f_up {
                // Log-concavity secant step (ADD v3.1 Appendix B Eq. (76)),
                // safeguarded to stay strictly inside the central 90% of [low, up].
                let frac = f_low / (f_low - f_up);
                let candidate = low + frac * width;
                if candidate > low + 0.05 * width && candidate < up - 0.05 * width {
                    candidate
                } else {
                    mid
                }
            } else {
                secant_stalls = 0;
                mid
            }
        };

        let f_probe = log_residual(probe);
        if f_probe.is_nan() {
            return Err(AraimError::NumericalFailure);
        }
        if f_probe > 0.0 {
            low = probe;
            f_low = f_probe;
        } else {
            up = probe;
            f_up = f_probe;
        }

        if wide_bracket {
            secant_stalls = 0;
        } else if up - low > 0.6 * width {
            secant_stalls += 1;
        } else {
            secant_stalls = 0;
        }
    }

    if up - low <= 4.0 * f64::EPSILON * up.abs() || low.next_up() >= up {
        Ok(up)
    } else {
        Err(AraimError::NumericalFailure)
    }
}

/// IEEE-754 bit-space midpoint of a non-negative finite bracket `0 <= low < up`.
fn bit_midpoint_nonnegative(low: f64, up: f64) -> f64 {
    let lo_bits = if low == 0.0 { 0 } else { low.to_bits() };
    let hi_bits = up.to_bits();
    f64::from_bits(lo_bits + (hi_bits - lo_bits) / 2)
}

/// Evaluate `ln P_exceed(y)` with `logsumexp` and Neumaier compensated
/// summation over all terms, avoiding underflow at arbitrary tail depth.
fn log_p_exceed(
    y_m: f64,
    fault_free: ProtectionEquationTerm,
    fault_terms: &[ProtectionEquationTerm],
    log_priors: &[f64],
) -> f64 {
    let l0 = LN_2 + log_normal_q((y_m - fault_free.bias_m) / fault_free.sigma_m);
    let mut log_max = l0;

    let mut term_logs = Vec::with_capacity(fault_terms.len() + 1);
    term_logs.push(l0);

    for (term, &log_prior) in fault_terms.iter().zip(log_priors) {
        let u = (y_m - term.threshold_m - term.bias_m) / term.sigma_m;
        let lk = if u <= 0.0 {
            log_prior
        } else {
            log_prior + log_normal_q(u)
        };
        if lk > log_max {
            log_max = lk;
        }
        term_logs.push(lk);
    }

    if !log_max.is_finite() {
        return log_max;
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &lk in &term_logs {
        if lk.is_finite() {
            let diff = lk - log_max;
            if diff > -745.0 {
                neumaier_add(&mut sum, &mut comp, libm::exp(diff));
            }
        }
    }
    log_max + portable_log(sum + comp)
}

/// Logarithm of the upper standard-normal tail `ln Q(x) = ln P(Z > x)` via
/// Cephes `normal_cdf(-x)`.
fn log_normal_q(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let q = cephes::normal_cdf(-x);
    if q > 0.0 {
        portable_log(q)
    } else {
        f64::NEG_INFINITY
    }
}

/// Inverse upper standard-normal tail `Q^-1(prob)` via Cephes `normal_isf`.
fn normal_q_inv_prob(prob: f64) -> Result<f64, AraimError> {
    cephes::normal_isf(prob).ok_or(AraimError::InvalidAllocation)
}

fn modified_q_axis(pl_m: f64, threshold_m: f64, bias_m: f64, sigma_m: f64) -> f64 {
    if pl_m.is_infinite() && pl_m.is_sign_positive() {
        return 0.0;
    }
    let u = (pl_m - threshold_m - bias_m) / sigma_m;
    if u <= 0.0 {
        1.0
    } else {
        cephes::normal_cdf(-u)
    }
}

fn validate_term(term: ProtectionEquationTerm) -> Result<(), AraimError> {
    if term.prior.is_finite()
        && term.prior >= 0.0
        && term.sigma_m.is_finite()
        && term.sigma_m > 0.0
        && term.bias_m.is_finite()
        && term.bias_m >= 0.0
        && term.threshold_m.is_finite()
        && term.threshold_m >= 0.0
    {
        Ok(())
    } else {
        Err(AraimError::NumericalFailure)
    }
}
