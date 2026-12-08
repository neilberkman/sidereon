//! MAAST 0.4 baseline MHSS.

use std::f64::consts::SQRT_2;

use super::fault_modes::order_masses;
use super::ism::{EffectiveIsm, Ism};
use super::maast_matrix::{dot, inverse, product, transpose, zeros, Matrix};
use super::{
    clock_system_for_row, AraimDetailedResult, AraimError, AraimGeometry, AraimResult, FaultMode,
    FaultModeStatus, IntegrityAllocation,
};
use crate::astro::math::{ad::ScaledF64, special::erfc_inv_from_log};
use crate::dop::ecef_to_enu_rotation;
use crate::id::GnssSystem;
use crate::quality::{log_add_exp, log_normal_cdf};

#[cfg(all(test, sidereon_repo_tests))]
use serde_json::Value;

struct Subset {
    excluded: Vec<bool>,
    constellation: Option<usize>,
    constellation_only: bool,
    prior: f64,
}

struct Enumeration {
    subsets: Vec<Subset>,
    allocation_tail: f64,
    unenumerated_mass: f64,
    p0: f64,
}

struct Monitor {
    index: usize,
    separation: [f64; 3],
    prior: f64,
    sigma_int_enu_m: [f64; 3],
    bias_enu_m: [f64; 3],
    threshold_enu_m: [f64; 3],
}

pub(super) fn solve(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    effective: &[EffectiveIsm],
    max_order: Option<usize>,
) -> Result<AraimDetailedResult, AraimError> {
    let mut systems: Vec<_> = geometry
        .clock_systems
        .iter()
        .copied()
        .filter(|system| geometry.rows.iter().any(|row| row.system == *system))
        .collect();
    for row in &geometry.rows {
        if !systems.contains(&row.system) {
            systems.push(row.system);
        }
    }
    let Enumeration {
        subsets,
        mut allocation_tail,
        unenumerated_mass,
        p0,
    } = determine_subsets(geometry, ism, allocation, effective, &systems, max_order)?;
    let design = local_design(geometry)?;
    let variance_int: Vec<_> = effective
        .iter()
        .map(|m| m.sigma_int_m * m.sigma_int_m)
        .collect();
    let variance_acc: Vec<_> = effective
        .iter()
        .map(|m| m.sigma_acc_m * m.sigma_acc_m)
        .collect();
    let sigma_int: Vec<_> = effective.iter().map(|m| m.sigma_int_m).collect();
    let sigma_acc: Vec<_> = effective.iter().map(|m| m.sigma_acc_m).collect();
    let bias: Vec<_> = effective.iter().map(|m| m.b_nom_m).collect();
    let mut weights: Vec<_> = variance_int.iter().map(|v| 1.0 / v).collect();
    let gt = transpose(&design);
    let weighted_design = |weights: &[f64]| {
        let gt_w: Matrix = design
            .iter()
            .zip(weights)
            .map(|(column, &weight)| column.iter().map(|v| v * weight).collect())
            .collect();
        let normal = product(&gt_w, &gt);
        let gain = subset_gain(&gt, &gt_w, &normal, weights, &[])?;
        gain.iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some((gt_w, normal, gain))
    };
    let ordinary = weights
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
        .then(|| weighted_design(&weights))
        .flatten();
    let (gt_w, normal, full_gain) = ordinary
        .or_else(|| {
            let minimum = sigma_int.iter().copied().fold(f64::INFINITY, f64::min);
            for (weight, &sigma) in weights.iter_mut().zip(&sigma_int) {
                let relative = minimum / sigma;
                *weight = relative * relative;
            }
            weighted_design(&weights)
        })
        .ok_or(AraimError::InsufficientGeometry)?;
    let [sigma_e, sigma_n, sigma_acc_v_m] =
        std::array::from_fn(|axis| weighted_sigma(&full_gain[axis], &variance_acc, &sigma_acc));
    let mut monitors = Vec::with_capacity(subsets.len());
    let mut fault_modes = Vec::with_capacity(subsets.len());
    let mut mode_statuses = vec![FaultModeStatus::Unmonitorable; subsets.len()];
    let total_priors: f64 = subsets.iter().map(|subset| subset.prior).sum();
    for (index, subset) in subsets.into_iter().enumerate() {
        let mut mode = fault_mode(
            geometry,
            &systems,
            &subset,
            if index == 0 { p0 } else { subset.prior },
        );
        let excluded: Vec<_> = subset
            .excluded
            .iter()
            .enumerate()
            .filter_map(|(i, &excluded)| excluded.then_some(i))
            .collect();
        let reduced_gain;
        let gain = if index == 0 {
            Some(&full_gain)
        } else {
            reduced_gain = subset_gain(&gt, &gt_w, &normal, &weights, &excluded);
            reduced_gain.as_ref()
        };
        if let Some(gain) = gain {
            let sigma =
                std::array::from_fn(|axis| weighted_sigma(&gain[axis], &variance_int, &sigma_int));
            if sigma.iter().all(|v| v.is_finite()) {
                let bias_enu_m = std::array::from_fn(|axis| {
                    gain[axis]
                        .iter()
                        .zip(&bias)
                        .fold(0.0, |sum, (&coefficient, &bias)| {
                            libm::fma(coefficient.abs(), bias, sum)
                        })
                });
                mode.sigma_int_enu_m = sigma;
                mode.bias_enu_m = bias_enu_m;
                mode.monitorable = true;
                mode_statuses[index] = FaultModeStatus::Monitored;
                let separation = std::array::from_fn(|axis| {
                    let difference: Vec<_> = gain[axis]
                        .iter()
                        .zip(&full_gain[axis])
                        .map(|(&coefficient, &full)| coefficient - full)
                        .collect();
                    weighted_sigma(&difference, &variance_acc, &sigma_acc)
                });
                monitors.push(Monitor {
                    index,
                    separation,
                    prior: subset.prior,
                    sigma_int_enu_m: sigma,
                    bias_enu_m,
                    threshold_enu_m: [f64::INFINITY; 3],
                });
            }
        }
        fault_modes.push(mode);
    }
    if monitors.first().is_none_or(|monitor| monitor.index != 0) {
        return Err(AraimError::InsufficientGeometry);
    }
    let monitored_priors: f64 = monitors.iter().map(|monitor| monitor.prior).sum();
    allocation_tail = (allocation_tail + total_priors) - monitored_priors;
    let p_unmonitored = fault_modes
        .iter()
        .filter(|mode| !mode.monitorable)
        .fold(unenumerated_mass, |mass, mode| mass + mode.prior);

    set_thresholds(&mut monitors, allocation);
    let mut levels = search(&monitors, allocation, allocation_tail, false);
    let mut retained = Vec::with_capacity(monitors.len());
    let mut removed_prior = 0.0;
    for (index, monitor) in monitors.into_iter().enumerate() {
        fault_modes[monitor.index].threshold_enu_m = monitor.threshold_enu_m;
        if (levels[2].allocations[index] + levels[1].allocations[index])
            + levels[0].allocations[index]
            >= 1.0
        {
            removed_prior += if index == 0 { 2.0 } else { monitor.prior };
            mode_statuses[monitor.index] = FaultModeStatus::RemovedInAllocation;
        } else {
            retained.push(monitor);
        }
    }
    if retained.is_empty() {
        return Err(AraimError::NumericalFailure);
    }
    if removed_prior > 0.0 {
        allocation_tail += removed_prior;
        set_thresholds(&mut retained, allocation);
        levels = search(&retained, allocation, allocation_tail, true);
        for monitor in &retained {
            fault_modes[monitor.index].threshold_enu_m = monitor.threshold_enu_m;
        }
    }

    let [east, north, up] = levels.map(|level| level.value);
    let emt_m = retained
        .iter()
        .filter(|monitor| monitor.prior >= allocation.p_emt)
        .map(|monitor| monitor.threshold_enu_m[2])
        .fold(0.0, f64::max);
    let hpl_m = horizontal_norm(east, north);
    // A zero allocation leaves an axis without a requirement; its level is
    // MAAST's -norminv(0) = +Inf.
    let met = |level: f64, target: f64| level.is_finite() || target == 0.0;
    let available = met(hpl_m, allocation.phmi_hor) && met(up, allocation.phmi_vert);
    Ok(AraimDetailedResult {
        result: AraimResult {
            available,
            hpl_m,
            vpl_m: up,
            sigma_acc_h_m: horizontal_norm(sigma_e, sigma_n),
            sigma_acc_v_m,
            emt_m,
            fault_modes,
            p_unmonitored,
            availability: available,
        },
        mode_statuses,
    })
}

fn compute_p_not_monitored(p_event: &[f64], mut r: isize) -> f64 {
    let mut remaining = Vec::with_capacity(p_event.len());
    for &p in p_event {
        if p == 1.0 {
            r -= 1;
        } else {
            remaining.push(p);
        }
    }
    if r <= 0 {
        return 1.0;
    }
    let p_no_fault: f64 = remaining.iter().map(|&p| 1.0 - p).product();
    if r == 1 {
        return 1.0 - p_no_fault;
    }
    if r == 2 {
        let sum_odds: f64 = remaining.iter().map(|&p| p / (1.0 - p)).sum();
        return 1.0 - p_no_fault * (1.0 + sum_odds);
    }
    if r == 3 {
        let sum_odds: f64 = remaining.iter().map(|&p| p / (1.0 - p)).sum();
        let sum_odds_sq: f64 = remaining
            .iter()
            .map(|&p| {
                let odd = p / (1.0 - p);
                odd * odd
            })
            .sum();
        return 1.0
            - p_no_fault * (1.0 + sum_odds)
            - 0.5 * p_no_fault * (sum_odds * sum_odds - sum_odds_sq);
    }
    let sum_p: f64 = remaining.iter().copied().sum();
    let factorial: f64 = (1..=r).map(|i| i as f64).product();
    libm::pow(sum_p, r as f64) / factorial
}

fn determine_nmax(p_event: &[f64], p_thres: f64) -> usize {
    let n = p_event.len() as isize;
    let mut p_not_monitored = 1.0;
    let mut r = 0_isize;
    while p_not_monitored > p_thres && r < n + 1 {
        r += 1;
        p_not_monitored = compute_p_not_monitored(p_event, r);
    }
    (r - 1).max(0) as usize
}

fn determine_subsets(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    effective: &[EffectiveIsm],
    systems: &[GnssSystem],
    max_order: Option<usize>,
) -> Result<Enumeration, AraimError> {
    let n = geometry.rows.len();
    let p_sat: Vec<_> = effective.iter().map(|model| model.p_sat).collect();
    let p_const: Vec<_> = systems
        .iter()
        .map(|&system| {
            ism.constellation(system)
                .map(|model| model.p_const)
                .ok_or(AraimError::InvalidIsm)
        })
        .collect::<Result<_, _>>()?;
    let no_fault = |probabilities: &[f64]| probabilities.iter().map(|p| 1.0 - p).product::<f64>();
    let p0 = no_fault(&p_sat) * no_fault(&p_const);
    let p_events: Vec<_> = p_sat.iter().chain(&p_const).copied().collect();
    let odds: Vec<_> = p_events.iter().map(|p| p / (1.0 - p)).collect();
    let nmax =
        max_order.unwrap_or_else(|| determine_nmax(&p_events, allocation.p_threshold_unmonitored));

    let mut p_unmonitored = 1.0 - p0;
    let mut unenumerated = order_masses(p_events.iter().copied());
    let mut subsets = vec![Subset {
        excluded: vec![false; n],
        constellation: None,
        constellation_only: false,
        prior: 1.0,
    }];
    let events: Vec<_> = (0..odds.len()).filter(|&i| odds[i] > 0.0).collect();
    let order_limit = nmax.min(if max_order.is_some() {
        events.len()
    } else {
        n + 1
    });
    for (order, mass) in unenumerated
        .iter_mut()
        .enumerate()
        .take(order_limit + 1)
        .skip(1)
    {
        if p_unmonitored <= allocation.p_threshold_unmonitored {
            break;
        }
        if order > events.len() {
            break;
        }
        let mut selected: Vec<_> = (0..order).collect();
        let mut candidates = Vec::new();
        loop {
            let prior = selected.iter().map(|&i| odds[events[i]]).product::<f64>() * p0;
            if prior > 0.0 {
                candidates.push((
                    prior,
                    selected.iter().map(|&i| events[i]).collect::<Vec<_>>(),
                ));
            }
            let Some(next) = (0..order).rfind(|&i| selected[i] < events.len() - order + i) else {
                break;
            };
            selected[next] += 1;
            for i in next + 1..order {
                selected[i] = selected[i - 1] + 1;
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut selected_all = true;
        for (prior, events) in candidates {
            if p_unmonitored <= allocation.p_threshold_unmonitored {
                selected_all = false;
                break;
            }
            p_unmonitored -= prior;
            *mass = (*mass - prior).max(0.0);
            let constellations: Vec<_> = events
                .iter()
                .copied()
                .filter(|&i| i >= n)
                .map(|i| i - n)
                .collect();
            let excluded = geometry
                .rows
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    events.contains(&i) || constellations.iter().any(|&j| row.system == systems[j])
                })
                .collect();
            let constellation = constellations.first().copied();
            subsets.push(Subset {
                excluded,
                constellation,
                constellation_only: order == 1 && constellation.is_some(),
                prior,
            });
        }
        if selected_all {
            *mass = 0.0;
        }
    }
    let mut remove = vec![false; subsets.len()];
    for (index, &system) in systems.iter().enumerate() {
        let Some(representative) = subsets
            .iter()
            .position(|subset| subset.constellation_only && subset.constellation == Some(index))
        else {
            continue;
        };
        let limit = 0.01 * subsets[representative].prior;
        let mut removed = 0.0;
        for (subset, remove) in subsets.iter().zip(&mut remove) {
            if subset.prior < limit
                && subset.excluded.iter().any(|&excluded| excluded)
                && subset
                    .excluded
                    .iter()
                    .zip(&geometry.rows)
                    .all(|(&excluded, row)| !excluded || row.system == system)
            {
                *remove = true;
                removed += subset.prior;
            }
        }
        subsets[representative].prior += removed;
    }
    let subsets = subsets
        .into_iter()
        .zip(remove)
        .filter_map(|(subset, remove)| (!remove).then_some(subset))
        .collect();
    Ok(Enumeration {
        subsets,
        allocation_tail: p_unmonitored,
        unenumerated_mass: unenumerated.into_iter().skip(1).sum(),
        p0,
    })
}

fn local_design(geometry: &AraimGeometry) -> Result<Matrix, AraimError> {
    let rotation = ecef_to_enu_rotation(geometry.receiver.lat_rad, geometry.receiver.lon_rad);
    geometry
        .rows
        .iter()
        .map(|row| {
            let los = row.line_of_sight;
            let ecef = [-los.e_x, -los.e_y, -los.e_z];
            let enu =
                rotation.map(|axis| (axis[0] * ecef[0] + axis[1] * ecef[1]) + axis[2] * ecef[2]);
            let system = clock_system_for_row(row.system, &geometry.clock_systems);
            if !geometry.clock_systems.contains(&system) {
                return Err(AraimError::InsufficientGeometry);
            }
            Ok(enu
                .into_iter()
                .chain(
                    geometry
                        .clock_systems
                        .iter()
                        .map(|&clock| if clock == system { 1.0 } else { 0.0 }),
                )
                .collect())
        })
        .collect()
}

fn subset_gain(
    design: &Matrix,
    gt_w: &Matrix,
    normal: &Matrix,
    weights: &[f64],
    excluded: &[usize],
) -> Option<[Vec<f64>; 3]> {
    let n = weights.len();
    let mut removed = zeros(normal.len(), n);
    for (column, value) in removed.iter_mut().enumerate() {
        if excluded.binary_search(&column).is_ok() {
            for (row, coefficient) in design.iter().enumerate() {
                value[row] = libm::fma(coefficient[column], weights[column], 0.0);
            }
        }
    }
    let removed_normal = product(&removed, design);
    let subset_normal: Matrix = normal
        .iter()
        .zip(removed_normal)
        .map(|(full, removed)| {
            full.iter()
                .zip(removed)
                .map(|(&full, removed)| full - removed)
                .collect()
        })
        .collect();
    let active: Vec<_> = subset_normal
        .iter()
        .enumerate()
        .filter_map(|(i, column)| column.iter().any(|&value| value != 0.0).then_some(i))
        .collect();
    if n - excluded.len() < active.len().max(4) || !active.starts_with(&[0, 1, 2]) {
        return None;
    }

    let cov = inverse(
        active
            .iter()
            .map(|&col| active.iter().map(|&row| subset_normal[col][row]).collect())
            .collect(),
    )?;
    let subset_gt_w = gt_w
        .iter()
        .zip(removed)
        .map(|(full, removed)| active.iter().map(|&row| full[row] - removed[row]).collect())
        .collect();
    let gain = transpose(&product(&cov, &subset_gt_w));
    Some(std::array::from_fn(|axis| gain[axis].clone()))
}

fn fault_mode(
    geometry: &AraimGeometry,
    systems: &[GnssSystem],
    subset: &Subset,
    prior: f64,
) -> FaultMode {
    let excluded_constellation = subset.constellation.map(|i| systems[i]);
    let mut excluded: Vec<_> = geometry
        .rows
        .iter()
        .zip(&subset.excluded)
        .filter_map(|(row, &excluded)| {
            (excluded && Some(row.system) != excluded_constellation).then_some(row.id)
        })
        .collect();
    excluded.sort_unstable();
    FaultMode {
        excluded,
        excluded_constellation,
        prior,
        sigma_int_enu_m: [f64::INFINITY; 3],
        bias_enu_m: [f64::INFINITY; 3],
        threshold_enu_m: [f64::INFINITY; 3],
        monitorable: false,
    }
}

fn weighted_sigma(coefficients: &[f64], variances: &[f64], sigmas: &[f64]) -> f64 {
    let squares: Vec<_> = coefficients.iter().map(|v| v * v).collect();
    let sum = dot(&squares, variances);
    if sum.is_finite()
        && variances.iter().all(|&v| v > 0.0)
        && squares
            .iter()
            .zip(coefficients)
            .all(|(&square, &coefficient)| square > 0.0 || coefficient == 0.0)
    {
        return sum.sqrt();
    }
    coefficients
        .iter()
        .zip(sigmas)
        .fold(ScaledF64::ZERO, |sum, (&c, &s)| {
            let term = ScaledF64::from_f64(c).mul(ScaledF64::from_f64(s));
            sum.add(term.mul(term))
        })
        .sqrt()
        .to_f64()
}

fn horizontal_norm(east: f64, north: f64) -> f64 {
    let variance = east * east + north * north;
    if variance.is_finite() && (variance != 0.0 || (east == 0.0 && north == 0.0)) {
        variance.sqrt()
    } else {
        libm::hypot(east, north)
    }
}

fn set_thresholds(monitors: &mut [Monitor], allocation: &IntegrityAllocation) {
    let n = (monitors.len() - 1) as f64;
    let quantile = |p, fraction| {
        if n > 0.0 && p > 0.0 {
            let probability = (fraction * p) / n;
            if probability < f64::MIN_POSITIVE {
                normal_isf_from_log(libm::log(p) - libm::log(n / fraction))
            } else {
                normal_isf(probability)
            }
        } else {
            0.0
        }
    };
    let horizontal = quantile(allocation.pfa_hor, 0.25);
    let vertical = quantile(allocation.pfa_vert, 0.5);
    let factors = [horizontal, horizontal, vertical];
    for monitor in monitors {
        monitor.threshold_enu_m =
            std::array::from_fn(|axis| factors[axis] * monitor.separation[axis] + f64::EPSILON);
    }
}

struct Level {
    value: f64,
    allocations: Vec<f64>,
}

fn search(
    monitors: &[Monitor],
    allocation: &IntegrityAllocation,
    p_unmonitored: f64,
    restrict: bool,
) -> [Level; 3] {
    let total = allocation.phmi_vert + allocation.phmi_hor;
    let solve = |axis: usize, target: f64, caps: &[f64]| {
        let risk = target - target / total * p_unmonitored;
        if target == 0.0 || risk <= 0.0 {
            return Level {
                value: f64::INFINITY,
                allocations: vec![0.0; monitors.len()],
            };
        }
        coordinate_protection_level(monitors, axis, risk, caps)
    };
    let mut caps = vec![1.0; monitors.len()];
    let up = solve(2, allocation.phmi_vert, &caps);
    if restrict {
        for (cap, &used) in caps.iter_mut().zip(&up.allocations) {
            *cap = 1.0 - used;
        }
    }
    let east = solve(0, 0.5 * allocation.phmi_hor, &caps);
    if restrict {
        for ((cap, &east), &up) in caps.iter_mut().zip(&east.allocations).zip(&up.allocations) {
            *cap = (1.0 - east) - up;
        }
    }
    let north = solve(1, 0.5 * allocation.phmi_hor, &caps);
    [east, north, up]
}

fn coordinate_protection_level(
    monitors: &[Monitor],
    axis: usize,
    risk: f64,
    caps: &[f64],
) -> Level {
    let n = monitors.len() as f64;
    let terms: Vec<_> = monitors
        .iter()
        .zip(caps)
        .enumerate()
        .map(|(index, (monitor, &cap))| {
            let prior = if index == 0 { 2.0 } else { monitor.prior };
            let sigma = monitor.sigma_int_enu_m[axis];
            let offset = monitor.bias_enu_m[axis] + monitor.threshold_enu_m[axis];
            (prior, sigma, offset, cap)
        })
        .collect();
    let mut lower = f64::NEG_INFINITY;
    let mut upper = f64::NEG_INFINITY;
    for &(prior, sigma, offset, cap) in &terms {
        let low = normal_isf_ratio(risk, prior * cap);
        let high = normal_isf_ratio(risk, n * prior).max(0.0);
        lower = lower.max(offset + low * sigma);
        upper = upper.max(offset + high * sigma);
    }
    let probability = |coordinate: f64, sigma: f64, offset: f64, cap: f64| {
        let cdf = 0.5 * libm::erfc(-((offset - coordinate) / sigma) / SQRT_2);
        (if cdf > 0.5 { 1.0 } else { cdf }).min(cap)
    };
    let logarithmic = risk < f64::MIN_POSITIVE;
    let log_risk = if logarithmic {
        libm::log(risk)
    } else {
        libm::log10(risk)
    };
    for _ in 0..10 {
        if upper - lower <= 0.05 {
            break;
        }
        let sum_of_bounds = lower + upper;
        let mid = if sum_of_bounds.is_finite() {
            sum_of_bounds / 2.0
        } else {
            lower.midpoint(upper)
        };
        let log_sum = if logarithmic {
            terms
                .iter()
                .fold(f64::NEG_INFINITY, |sum, &(prior, sigma, offset, cap)| {
                    let x = (offset - mid) / sigma;
                    let log_probability = if x > 0.0 {
                        0.0
                    } else {
                        log_normal_cdf(x).unwrap_or(f64::NEG_INFINITY)
                    };
                    log_add_exp(sum, libm::log(prior) + log_probability.min(libm::log(cap)))
                })
        } else {
            let sum: f64 = terms
                .iter()
                .map(|&(prior, sigma, offset, cap)| prior * probability(mid, sigma, offset, cap))
                .sum();
            libm::log10(sum)
        };
        if log_sum > log_risk {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    Level {
        value: upper,
        allocations: terms
            .iter()
            .map(|&(_, sigma, offset, cap)| probability(upper, sigma, offset, cap))
            .collect(),
    }
}

fn normal_isf_ratio(numerator: f64, denominator: f64) -> f64 {
    let probability = (numerator / denominator).min(1.0);
    if probability < f64::MIN_POSITIVE {
        normal_isf_from_log(libm::log(numerator) - libm::log(denominator))
    } else {
        normal_isf(probability)
    }
}

fn normal_isf_from_log(log_probability: f64) -> f64 {
    SQRT_2 * erfc_inv_from_log(core::f64::consts::LN_2 + log_probability).unwrap_or(f64::NAN)
}

// Acklam's normal approximation on the complementary error-function
// variable, with one Halley correction on erf.
fn normal_isf(p: f64) -> f64 {
    if p == 0.0 {
        return f64::INFINITY;
    }
    if p == 1.0 {
        return f64::NEG_INFINITY;
    }
    if !(0.0..1.0).contains(&p) {
        return f64::NAN;
    }
    const CENTRAL_P: [f64; 6] = [
        -28.069_897_887_304_39,
        156.232_484_472_688_8,
        -195.110_920_859_754_7,
        97.833_704_575_071_61,
        -21.683_286_656_288_78,
        1.772_453_852_905_383,
    ];
    const CENTRAL_Q: [f64; 6] = [
        -54.476_098_798_224_06,
        161.585_836_858_040_9,
        -155.698_979_859_886_6,
        66.801_311_887_719_72,
        -13.280_681_552_885_72,
        1.0,
    ];
    const TAIL_P: [f64; 6] = [
        -0.005_504_751_339_936_943,
        -0.227_968_721_711_411_8,
        -1.697_592_457_770_869,
        -1.802_933_168_781_95,
        3.093_354_679_843_505,
        2.077_595_676_404_383,
    ];
    const TAIL_Q: [f64; 5] = [
        0.007_784_695_709_041_462,
        0.322_467_129_070_039_8,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
        1.0,
    ];
    let polynomial = |coefficients: &[f64], x| {
        coefficients[1..]
            .iter()
            .fold(coefficients[0], |sum, &c| libm::fma(sum, x, c))
    };
    let complement = 2.0 * p;
    let erf_target = 1.0 - complement;
    let estimate = if (0.0485..=1.9515).contains(&complement) {
        let q = 0.5 * erf_target;
        let r = q * q;
        polynomial(&CENTRAL_P, r) * q / polynomial(&CENTRAL_Q, r)
    } else {
        let tail = if complement < 1.0 {
            0.5 * complement
        } else {
            0.5 * (2.0 - complement)
        };
        let z = (-2.0 * libm::log(tail)).sqrt();
        let ratio = polynomial(&TAIL_P, z) / polynomial(&TAIL_Q, z);
        if complement < 0.0485 {
            -ratio
        } else {
            ratio
        }
    };
    let error = (libm::erf(estimate) - erf_target)
        * 0.886_226_925_452_757_9
        * libm::exp(estimate * estimate);
    if error.is_finite() {
        SQRT_2 * (estimate - error / libm::fma(estimate, error, 1.0))
    } else {
        normal_isf_from_log(libm::log(p))
    }
}

#[cfg(sidereon_repo_tests)]
#[test]
fn octave_erfcinv_normal_quantiles_match_bits() {
    let matrix: Value =
        serde_json::from_str(include_str!("../../tests/fixtures/araim_maast_matrix.json")).unwrap();
    let quantiles = matrix["provenance"]["octave_erfcinv"]["quantiles"]
        .as_array()
        .unwrap();
    let bits = |value: &Value| u64::from_str_radix(value.as_str().unwrap(), 16).unwrap();
    for row in quantiles {
        let probability = f64::from_bits(bits(&row["probability_bits"]));
        assert_eq!(
            normal_isf(probability).to_bits(),
            bits(&row["quantile_bits"]),
            "{probability}"
        );
    }
}
