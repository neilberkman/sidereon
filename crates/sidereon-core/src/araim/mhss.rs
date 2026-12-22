//! Multi-hypothesis solution-separation (MHSS) ARAIM snapshot solver.
//!
//! Orchestrates fault-mode enumeration ([`super::fault_modes`]), fault-tolerant
//! subset WLS solutions ([`super::subset_solutions`]), and protection-level
//! evaluation ([`super::integrity_solver`]) according to:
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
//!
//! The input doubles are taken as exact numbers. Every intermediate quantity is
//! a [`Real`] with proven bounds, and each reported number is rounded once from
//! the exact result: the protection levels of the two-pass algorithms up, all
//! other numbers to the nearest double.
//!
//! Double-double arithmetic comes first. What its bounds leave open is evaluated
//! again with 256, 512, 1024, 2048, 4096 and rarely 16,384 bits, and only that:
//!
//! - Decisions on the priors, and sums of them, use exact sums and products of
//!   the given doubles.
//! - The numbers of a class of modes are rounded on their own.
//! - The levels need close numbers only for the modes that jump next to a level
//!   or whose uncertainty shows there. All others enter with the bounds of
//!   double-double arithmetic, which hold at every precision. If the level is
//!   still open, all modes are evaluated again.
//!
//! The order of two jumps that the bounds do not separate matters only where a
//! level lies at them. Elsewhere such a mode counts with 0 and with its full
//! weight, and if both answers agree, its order does not matter.
//!
//! ## Equal numbers
//!
//! No number of digits shows that two numbers are equal. Where a comparison or a
//! rounding stays open, [`super::residue`] tells whether two numbers of the
//! geometry are equal: the separations or biases of two classes, a separation
//! and zero, or a sigma or bias and a number at which its rounding changes. Two
//! different ones are then separated with more digits: the order of two jumps
//! comes from the differences of their separations and biases with up to 65,536
//! bits. A difference that is a product of line-of-sight components may be that
//! small, because doubles reach down to `2^-1074`: the product of four gives
//! `2^-4296`, and 65,536 bits hold products of 60. An answer that takes values as
//! equal at 4096 bits is not used if such a pair of jumps was met; what stays
//! open is evaluated with 16,384 bits.
//!
//! What remains are equations between the geometry and values of `Q^-1` or `Q`,
//! which are not known to have solutions: two jumps `K sigma_ss + b` that are
//! equal although their separations or biases are not, or tails that add up to
//! exactly the target. Here two values that agree to 3000 of 4096 bits count as
//! equal. After 16,384 bits it is 15,000 of them.
//!
//! ## Why these precisions are enough
//!
//! The accepted input bounds what rounding can cost. Sigma ratios of `1e15` give
//! weight ratios below `2^100`, and a subset with a position has a smallest
//! eigenvalue of its line-of-sight scatter above `2^-92`, so the eigenvalues of
//! the normal matrix differ by a factor below about `2^200`. Two of them
//! may be that small, so the elements of the inverse lose up to about 400 bits.
//! Biases of `1e30` m over sigmas of `1e-30` m cost 200 bits more in the
//! arguments of the tails. The 1,096 bits beyond the 3000, and the 1,384 beyond
//! the 15,000, cover both.

use std::cell::OnceCell;
use std::cmp::Ordering;

use smallvec::SmallVec;

use crate::id::{GnssSatelliteId, GnssSystem};

use super::exact::{rounding_boundaries, Arithmetic, Digits, Enclosure, Interval, Real, Undecided};
use super::fault_modes::{enumerate, no_memory, FaultEnumeration};
use super::integrity_solver::{p_unmonitored, solve_integrity, AxisLevel, Quantiles};
use super::ism::{EffectiveIsm, Ism};
use super::residue::Residue;
use super::subset_solutions::{
    collect_effective_ism, validate_geometry, Classes, Layout, Metrics, Quantity, SubsetMetric,
    View, Views,
};
use super::{
    listed, validate_input_probability, AraimError, AraimGeometry, IntegrityAllocation, Stop,
};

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
    /// True when the remaining satellites give a position; see
    /// [`FaultModeStatus::Unmonitorable`].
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
    /// Excluded because the remaining satellites give no position: along some
    /// direction, the line-of-sight components of the satellites of each clock
    /// deviate from their mean by at most `2^-46` (root sum of squares).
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
    /// subsets (Eq. (20)), and applies the second-pass double-counting exclusion
    /// (Eqs. (36)–(39)). VPL is the smallest double at which the integrity
    /// equation holds, and HPL the exact root of the sum of squares of both
    /// horizontal levels, rounded up.
    #[default]
    Conservative,
    /// Two-pass WG-C Reference ADD v3.1 MHSS algorithm (Sections 4.6–4.10,
    /// Eqs. (14)–(20), (21)–(29), (33)–(40), (44)) with automatic maximum
    /// fault order selected from the exact Poisson-binomial tail probability
    /// of `r + 1` or more independent events against `p_threshold_unmonitored`
    /// (Milestone 3 Report Annex A Section A.III.7 Eq. (7) and Section A.VIII.2,
    /// pp. 80 & 93–94). Applies combined-mass fault consolidation (ADD v3.1
    /// Eqs. (18)–(19)), two-pass double-counting exclusion (Eqs. (36)–(39)),
    /// and the rounding of the levels of [`AraimAlgorithm::Conservative`].
    MaastAutomatic,
    /// Single-pass WG-C Reference ADD v3.1 / v3.0 equations (Sections 4.6–4.10)
    /// without the second-pass double-counting removal. HPL and VPL are the
    /// exact levels rounded to the nearest double.
    AddFirstPass,
}

/// Run the ARAIM MHSS algorithm with conservative protection levels.
///
/// Uses [`AraimAlgorithm::Conservative`].
///
/// The input doubles are taken as exact numbers, and every result is the exact
/// one rounded once: `hpl_m` and `vpl_m` up, all other numbers to the nearest
/// double.
///
/// # Limits of exactness
///
/// Equal numbers of the geometry, such as the thresholds of satellites in
/// mirrored places, are recognized by their residues modulo three primes. Two
/// different numbers have the same residues by chance once in about `2^186`.
/// Two different numbers of the geometry are told apart even if they agree to
/// thousands of bits, as they do for line-of-sight components near the smallest
/// doubles. Two jumps of the risk whose separations and biases both differ, or the
/// risk and its target, count as equal if they agree to 3000 bits.
///
/// # Time
///
/// Time and memory grow with the number of fault modes: about 1 s and 0.1 GB for
/// 150,000. Lists of millions of modes take up to 4 kB for each.
///
/// Inputs for which double-double arithmetic is not enough take longer than
/// others: a level at the jump of a fault mode, mirrored satellites, and jumps
/// that differ by less than about `1e-25` of their value, up to about 50 ms for a
/// few modes. Line-of-sight components or nominal biases that are not zero but
/// below `1e-120` take up to 0.5 s. Range sigmas that differ by a factor of `1e5` or more take up to three
/// times as long as even ones, and nominal biases near `1e30` m up to 0.12 s for
/// 2,900 modes.
///
/// # Input range
///
/// - Effective integrity and accuracy range sigmas must lie in `[1e-30, 1e30]` m
///   (`sigma_ura_m <= 1e30` m), with the largest-to-smallest integrity sigma
///   ratio and largest-to-smallest accuracy sigma ratio across the geometry
///   each at most `1e15`, nominal biases `b_nom_m` in `[0, 1e30]` m, and fault
///   probabilities (`p_sat`, `p_const`) equal to `0` or in `[1e-100, 1)`;
///   inputs outside this range return [`AraimError::InvalidIsm`].
/// - An accuracy sigma above the integrity sigma of the same satellite returns
///   [`AraimError::InvalidIsm`].
/// - Integrity and continuity budgets (`phmi_total`, `phmi_vert`, `phmi_hor`,
///   `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, `p_emt`) must be `0`
///   where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
///   `pfa` when no fault modes are monitored) or in `[1e-100, 1)`, with
///   `phmi_total` strictly positive; inputs outside this range return
///   [`AraimError::InvalidAllocation`].
/// - A list of fault modes that no memory can be reserved for, or too little for
///   the numbers of its modes, returns [`AraimError::NumericalFailure`]. A system
///   that promises more memory than it has can still end the process. See
///   [`enumerate_fault_modes`](super::enumerate_fault_modes) for the length.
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
/// - An accuracy sigma above the integrity sigma of the same satellite returns
///   [`AraimError::InvalidIsm`].
/// - Integrity and continuity budgets (`phmi_total`, `phmi_vert`, `phmi_hor`,
///   `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, `p_emt`) must be `0`
///   where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
///   `pfa` when no fault modes are monitored) or in `[1e-100, 1)`, with
///   `phmi_total` strictly positive; inputs outside this range return
///   [`AraimError::InvalidAllocation`].
/// - A list of fault modes that no memory can be reserved for, or too little for
///   the numbers of its modes, returns [`AraimError::NumericalFailure`]. A system
///   that promises more memory than it has can still end the process. See
///   [`enumerate_fault_modes`](super::enumerate_fault_modes) for the length.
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
/// - An accuracy sigma above the integrity sigma of the same satellite returns
///   [`AraimError::InvalidIsm`].
/// - Integrity and continuity budgets (`phmi_total`, `phmi_vert`, `phmi_hor`,
///   `pfa_vert`, `pfa_hor`, `p_threshold_unmonitored`, `p_emt`) must be `0`
///   where allowed (disabled axis, zero unmonitored or EMT threshold, or zero
///   `pfa` when no fault modes are monitored) or in `[1e-100, 1)`, with
///   `phmi_total` strictly positive; inputs outside this range return
///   [`AraimError::InvalidAllocation`].
/// - A list of fault modes that no memory can be reserved for, or too little for
///   the numbers of its modes, returns [`AraimError::NumericalFailure`]. A system
///   that promises more memory than it has can still end the process. See
///   [`enumerate_fault_modes`](super::enumerate_fault_modes) for the length.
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

    solve(
        geometry,
        ism,
        &effective,
        allocation,
        algorithm,
        &Digits::WIDER,
    )
    .map_err(AraimError::from)
}

/// The attempts on the levels after double-double arithmetic: the index of the
/// precision, and the effect on the risk, `2^-bits` of the target, from which on
/// a mode is evaluated again, or `None` for all modes.
///
/// The first settles most roundings, and the next ones the levels at a jump or
/// where the risk is close to the target. There every mode counts that changes
/// the risk within the digits of the comparison.
const ATTEMPTS: [(usize, Option<f64>); 8] = [
    (0, Some(80.0)),
    (1, Some(80.0)),
    (1, Some(300.0)),
    (2, Some(700.0)),
    (3, Some(1700.0)),
    (5, Some(3700.0)),
    (2, None),
    (5, None),
];

/// The attempts that follow if different jumps are met that 4096 bits do not
/// separate, or if the others leave the level open. The first two take no values
/// as equal.
const LAST_ATTEMPTS: [(usize, Option<f64>); 4] =
    [(4, Some(3700.0)), (4, None), (6, Some(15_500.0)), (6, None)];

/// Evaluate the equations and round the results, with double-double numbers and,
/// for what they leave open, with the given wider precisions (module
/// documentation).
pub(super) fn solve(
    geometry: &AraimGeometry,
    ism: &Ism,
    effective: &[EffectiveIsm],
    allocation: &IntegrityAllocation,
    algorithm: AraimAlgorithm,
    precisions: &[Digits],
) -> Result<AraimDetailedResult, Stop> {
    let automatic_order = matches!(algorithm, AraimAlgorithm::MaastAutomatic);
    let two_passes = !matches!(algorithm, AraimAlgorithm::AddFirstPass);

    // The priors with all digits, where double-double numbers are not enough.
    let known_exactly: OnceCell<FaultEnumeration<Interval>> = OnceCell::new();
    let exactly = || -> Result<&FaultEnumeration<Interval>, Stop> {
        if let Some(enumeration) = known_exactly.get() {
            return Ok(enumeration);
        }
        if precisions.is_empty() {
            return Err(Stop::Undecided);
        }
        let enumeration = enumerate(Digits::ALL, geometry, ism, allocation, automatic_order)?;
        Ok(known_exactly.get_or_init(|| enumeration))
    };
    let enumeration = match enumerate::<Enclosure>((), geometry, ism, allocation, automatic_order) {
        Err(Stop::Undecided) => exactly()?.enclosed()?,
        outcome => outcome?,
    };

    let layout = Layout::new(geometry);
    let classes = Classes::new(geometry, &layout, &enumeration.modes)?;
    let views = Views::new(geometry, &layout, effective, &classes, precisions);
    let mut metrics = Metrics::new(&views.narrow, &classes)?;

    // The levels and the statuses.
    let quantiles = [OnceCell::new(), OnceCell::new()];
    let mut outcome = solve_levels(
        (),
        &enumeration,
        &views,
        &mut metrics,
        allocation,
        two_passes,
        &quantiles,
    );
    if outcome == Err(Stop::Undecided) && !precisions.is_empty() {
        let priors = exactly()?;
        let mut wide_metrics: SmallVec<[Option<Metrics<Interval>>; 7]> =
            precisions.iter().map(|_| None).collect();
        for (index, bits) in ATTEMPTS.into_iter().chain(LAST_ATTEMPTS) {
            if index >= precisions.len() {
                break;
            }
            let equates_too_early = precisions[index].may_equate_too_early();
            if equates_too_early && views.has_close_jumps() {
                continue;
            }
            if wide_metrics[index].is_none() {
                let (digits, view) = (precisions[index], views.wide(index));
                wide_metrics[index] = Some(Metrics::from_enclosures(digits, view, &metrics)?);
            }
            let Some(metrics) = &mut wide_metrics[index] else {
                break;
            };
            metrics.refine_to(bits);
            outcome = solve_levels(
                precisions[index],
                priors,
                &views,
                metrics,
                allocation,
                two_passes,
                &[OnceCell::new(), OnceCell::new()],
            );
            let holds = !(equates_too_early && views.has_close_jumps());
            if outcome != Err(Stop::Undecided) && holds {
                break;
            }
        }
    }
    let levels = outcome?;

    // Round a sigma in the first number type that settles it.
    let settle = |quantity: Quantity,
                  narrow: &Enclosure,
                  wide: fn(&View<Interval>) -> &Interval|
     -> Result<f64, Stop> {
        let is_exactly = |boundary| views.is_exactly(0, quantity, boundary);
        let mut rounded = round_nearest((), narrow, &is_exactly);
        for (index, &digits) in precisions.iter().enumerate() {
            if rounded.is_ok() {
                break;
            }
            rounded = round_nearest(digits, wide(views.wide(index)), &is_exactly);
        }
        finite(rounded?)
    };
    let sigma_acc_h_m = settle(Quantity::SigmaAccH, &views.narrow.sigma_acc_h, |view| {
        &view.sigma_acc_h
    })?;
    let sigma_acc_v_m = settle(Quantity::SigmaAccV, &views.narrow.sigma_acc_v, |view| {
        &view.sigma_acc_v
    })?;
    let p_unmonitored = p_unmonitored(&enumeration, &levels.statuses)
        .nearest()
        .map_err(Stop::from)
        .or_else(|_| Ok::<f64, Stop>(p_unmonitored(exactly()?, &levels.statuses).nearest()?))?;

    // The numbers of each class. The modes that the second pass removes report
    // their thresholds of the first pass.
    let mut pass_of_class: Vec<usize> = listed((0..classes.len()).map(|_| 1))?;
    for (&class, status) in classes.of_modes.iter().zip(&levels.statuses) {
        if *status == FaultModeStatus::RemovedInAllocation {
            pass_of_class[class] = 0;
        }
    }
    let quantiles = PassQuantiles {
        passes: quantiles,
        ..PassQuantiles::<Enclosure>::new((), levels.monitored, allocation)
    };
    let wide_quantiles: SmallVec<[PassQuantiles<Interval>; 7]> = precisions
        .iter()
        .map(|&digits| PassQuantiles::new(digits, levels.monitored, allocation))
        .collect();
    let numbers_of = |class: usize| -> Result<Option<ModeNumbers>, Stop> {
        let Some(metric) = metrics.get(class) else {
            return Ok(None);
        };
        let pass = pass_of_class[class];
        let is_exactly =
            |quantity: Quantity, boundary: (f64, f64)| views.is_exactly(class, quantity, boundary);
        let mut numbers = OpenNumbers::default();
        numbers.round(metric, &quantiles, pass, &is_exactly)?;
        for (index, quantiles) in wide_quantiles.iter().enumerate() {
            if numbers.known().is_some() {
                break;
            }
            let metric = views.wide(index).metric(&classes, class);
            let metric = metric.as_ref().ok_or(Stop::Undecided)?;
            numbers.round(metric, quantiles, pass, &is_exactly)?;
        }
        numbers.known().map(Some).ok_or(Stop::Undecided)
    };
    let mut numbers = Vec::new();
    numbers
        .try_reserve_exact(classes.len())
        .map_err(no_memory)?;
    for class in 0..classes.len() {
        numbers.push(numbers_of(class)?);
    }

    // ADD v3.1 Section 4.10 Eq. (44) (p. 18).
    let p_emt = Enclosure::from_f64((), allocation.p_emt);
    let mut emt_m = 0.0_f64;
    let mut fault_modes = Vec::new();
    fault_modes
        .try_reserve_exact(enumeration.modes.len())
        .map_err(no_memory)?;
    for (index, mode) in enumeration.modes.into_iter().enumerate() {
        let numbers = numbers[classes.of_modes[index]];
        if let Some(numbers) = numbers {
            if index > 0 && levels.statuses[index] == FaultModeStatus::Monitored {
                let order = mode.prior.compare(&p_emt).map_err(Stop::from);
                let order = order.or_else(|_| {
                    let p_emt = Interval::from_f64(Digits::ALL, allocation.p_emt);
                    Ok::<Ordering, Stop>(exactly()?.modes[index].prior.compare(&p_emt)?)
                })?;
                if order != Ordering::Less {
                    emt_m = emt_m.max(numbers.threshold[2]);
                }
            }
        }
        let prior = mode.prior.nearest().map_err(Stop::from);
        let prior = prior.or_else(|_| Ok::<f64, Stop>(exactly()?.modes[index].prior.nearest()?))?;
        let infinite = [f64::INFINITY; 3];
        fault_modes.push(FaultMode {
            excluded: mode.excluded,
            excluded_constellation: mode.excluded_constellation,
            prior,
            sigma_int_enu_m: numbers.map_or(infinite, |numbers| numbers.sigma_int),
            bias_enu_m: numbers.map_or(infinite, |numbers| numbers.bias),
            threshold_enu_m: numbers.map_or(infinite, |numbers| numbers.threshold),
            monitorable: numbers.is_some(),
        });
    }

    Ok(AraimDetailedResult {
        result: AraimResult {
            available: levels.available,
            hpl_m: levels.hpl_m,
            vpl_m: levels.vpl_m,
            sigma_acc_h_m,
            sigma_acc_v_m,
            emt_m,
            fault_modes,
            p_unmonitored,
            availability: levels.available,
        },
        mode_statuses: levels.statuses,
    })
}

/// The rounded levels and what the other results depend on.
#[derive(Debug, Clone, PartialEq)]
struct RoundedLevels {
    available: bool,
    hpl_m: f64,
    vpl_m: f64,
    monitored: [usize; 2],
    statuses: Vec<FaultModeStatus>,
}

/// The levels of one number type. The threshold factors go to `quantiles`, also
/// where the levels cannot be rounded.
fn solve_levels<T: Real>(
    context: T::Context,
    enumeration: &FaultEnumeration<T>,
    views: &Views,
    metrics: &mut Metrics<T>,
    allocation: &IntegrityAllocation,
    two_passes: bool,
    quantiles: &KnownQuantiles<T>,
) -> Result<RoundedLevels, Stop> {
    let solution = solve_integrity(context, enumeration, views, metrics, allocation, two_passes)?;
    for (cell, known) in quantiles.iter().zip(solution.quantiles) {
        if let Some(known) = known {
            cell.get_or_init(|| Ok(known));
        }
    }
    let (available, hpl_m, vpl_m) = match &solution.levels {
        Some(levels) => {
            let round = |value: Option<&T>, axes: &[usize]| -> Result<f64, Stop> {
                let parts: Option<Vec<_>> = axes
                    .iter()
                    .map(|&axis| Some((axis, levels.axis(axis)?)))
                    .collect();
                match value.zip(parts) {
                    Some((value, parts)) => round_level(context, views, value, &parts, two_passes),
                    None => Ok(f64::INFINITY),
                }
            };
            let vertical = levels.vertical.as_ref().map(|level| &level.value);
            (
                true,
                round(levels.hpl().as_ref(), &[0, 1])?,
                round(vertical, &[2])?,
            )
        }
        None => (false, f64::INFINITY, f64::INFINITY),
    };
    Ok(RoundedLevels {
        available,
        hpl_m,
        vpl_m,
        monitored: solution.monitored,
        statuses: solution.statuses,
    })
}

type KnownQuantiles<T> = [OnceCell<Result<Quantiles<T>, Stop>>; 2];

/// The threshold factors of both passes, computed when they are first needed.
struct PassQuantiles<'a, T: Real> {
    context: T::Context,
    monitored: [usize; 2],
    allocation: &'a IntegrityAllocation,
    passes: KnownQuantiles<T>,
}

impl<'a, T: Real> PassQuantiles<'a, T> {
    fn new(
        context: T::Context,
        monitored: [usize; 2],
        allocation: &'a IntegrityAllocation,
    ) -> Self {
        Self {
            context,
            monitored,
            allocation,
            passes: [OnceCell::new(), OnceCell::new()],
        }
    }

    fn of_pass(&self, pass: usize) -> Result<&Quantiles<T>, Stop> {
        // Without a removal both passes are the same.
        let pass = if self.monitored[0] == self.monitored[1] {
            0
        } else {
            pass
        };
        self.passes[pass]
            .get_or_init(|| Quantiles::new(self.context, self.monitored[pass], self.allocation))
            .as_ref()
            .map_err(|&stop| stop)
    }
}

/// The rounded numbers of one class of modes, `None` where they are still open.
#[derive(Debug, Clone, Copy, Default)]
struct OpenNumbers {
    sigma_int: [Option<f64>; 3],
    bias: [Option<f64>; 3],
    threshold: [Option<f64>; 3],
}

/// The rounded numbers of one class of modes.
#[derive(Debug, Clone, Copy)]
struct ModeNumbers {
    sigma_int: [f64; 3],
    bias: [f64; 3],
    threshold: [f64; 3],
}

impl OpenNumbers {
    /// Round what is still open. The threshold factors are only computed if a
    /// threshold is.
    fn round<T: Real>(
        &mut self,
        metric: &SubsetMetric<T>,
        quantiles: &PassQuantiles<T>,
        pass: usize,
        is_exactly: &dyn Fn(Quantity, (f64, f64)) -> Result<bool, Undecided>,
    ) -> Result<(), Stop> {
        let context = quantiles.context;
        let round = |known: &mut [Option<f64>; 3],
                     values: &[T; 3],
                     is_exactly: &dyn Fn(usize, (f64, f64)) -> Result<bool, Undecided>|
         -> Result<(), Stop> {
            for (axis, (known, value)) in known.iter_mut().zip(values).enumerate() {
                if known.is_none() {
                    let rounded = round_nearest(context, value, &|at| is_exactly(axis, at));
                    *known = rounded.ok().map(finite).transpose()?;
                }
            }
            Ok(())
        };
        round(&mut self.sigma_int, &metric.sigma_int, &|axis, at| {
            is_exactly(Quantity::SigmaInt(axis), at)
        })?;
        round(&mut self.bias, &metric.bias, &|axis, at| {
            is_exactly(Quantity::Bias(axis), at)
        })?;
        if self.threshold.contains(&None) {
            let factors = match quantiles.of_pass(pass) {
                Err(Stop::Undecided) => return Ok(()),
                factors => factors?,
            };
            let values = [0, 1, 2].map(|axis| factors.threshold(context, metric, axis));
            // A threshold `K sigma_ss` has no exact value among the doubles and
            // their midpoints except zero.
            round(&mut self.threshold, &values, &|axis, at| {
                Ok(at == (0.0, 0.0) && is_exactly(Quantity::SigmaSs(axis), at)?)
            })?;
        }
        Ok(())
    }

    /// All numbers, if none is open.
    fn known(&self) -> Option<ModeNumbers> {
        let all = |values: &[Option<f64>; 3]| Some([values[0]?, values[1]?, values[2]?]);
        Some(ModeNumbers {
            sigma_int: all(&self.sigma_int)?,
            bias: all(&self.bias)?,
            threshold: all(&self.threshold)?,
        })
    }
}

fn finite(value: f64) -> Result<f64, Stop> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AraimError::NumericalFailure.into())
    }
}

/// The nearest double. Where the digits leave it open, `is_exactly` says whether
/// the value is one of the numbers at which the rounding changes.
fn round_nearest<T: Real>(
    context: T::Context,
    value: &T,
    is_exactly: &dyn Fn((f64, f64)) -> Result<bool, Undecided>,
) -> Result<f64, Undecided> {
    let strict = T::without_equals(context);
    let known = value.in_context(strict);
    known.nearest().or_else(|Undecided| {
        let mut is_other = !T::is_widest(context);
        for (high, low) in rounding_boundaries(strict, &known) {
            match is_exactly((high, low)) {
                Ok(true) => return Ok(high + low),
                Ok(false) => {}
                Err(Undecided) => is_other = false,
            }
        }
        if is_other {
            // More digits show on which side it is.
            return Err(Undecided);
        }
        value.nearest()
    })
}

/// The smallest double at which the integrity equation holds for the two-pass
/// algorithms, the nearest double to the root for the single pass.
///
/// `parts` are the levels whose root sum of squares is `value`. A level can only
/// be a number at which the rounding changes if every part is a jump without a
/// separation, or just above one.
fn round_level<T: Real>(
    context: T::Context,
    views: &Views,
    value: &T,
    parts: &[(usize, &AxisLevel<T>)],
    up: bool,
) -> Result<f64, Stop> {
    let is_at_jump = parts.iter().any(|(_, part)| !part.at_jump.is_empty());
    let is_above_jump = parts.iter().any(|(_, part)| part.just_above.is_some());
    let round = |value: &T| {
        if up {
            value.round_up(is_at_jump)
        } else {
            value.nearest()
        }
    };
    let strict = T::without_equals(context);
    let known = value.in_context(strict);
    let rounded = round(&known).or_else(|Undecided| {
        match round_plain_jumps(strict, views, &known, parts, up, is_above_jump) {
            Ok(Some(rounded)) => Ok(rounded),
            // More digits show on which side of the boundary it is.
            Ok(None) if !T::is_widest(context) => Err(Undecided),
            _ => round(value),
        }
    });
    finite(rounded?)
}

/// The rounded level where it is a number at which the rounding changes, and
/// `None` if it is another number. This is open unless every part is a jump
/// without a separation, or just above one.
fn round_plain_jumps<T: Real>(
    context: T::Context,
    views: &Views,
    value: &T,
    parts: &[(usize, &AxisLevel<T>)],
    up: bool,
    is_above_jump: bool,
) -> Result<Option<f64>, Undecided> {
    let mut square = Residue::from_f64((), 0.0);
    for (axis, part) in parts {
        let above = part.just_above.as_ref();
        let class = part
            .at_jump
            .first()
            .or(above.and_then(|above| above.classes.first()));
        if above.is_some_and(|above| !above.is_at_limit()) {
            return Err(Undecided);
        }
        let jump = views.plain_jump(*axis, *class.ok_or(Undecided)?)?;
        square = square.add(&jump.ok_or(Undecided)?.square());
    }
    for (high, low) in rounding_boundaries(context, value) {
        let boundary = Residue::from_f64((), high).add(&Residue::from_f64((), low));
        if !square.is_same(&boundary.square())? {
            continue;
        }
        return Ok(Some(if up {
            // The equation holds only above a jump.
            if low < 0.0 {
                high
            } else {
                high.next_up()
            }
        } else if is_above_jump && low > 0.0 {
            high.next_up()
        } else if is_above_jump {
            high
        } else {
            high + low
        }));
    }
    Ok(None)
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

/// Call `check` for the number types of a geometry and each class of its modes.
#[cfg(test)]
pub(super) fn views_for_tests<T: Real>(
    geometry: &AraimGeometry,
    ism: &Ism,
    enumeration: &FaultEnumeration<T>,
    check: impl Fn(&Views, usize),
) {
    let effective = super::subset_solutions::collect_effective_ism(geometry, ism).unwrap();
    let layout = Layout::new(geometry);
    let classes = Classes::new(geometry, &layout, &enumeration.modes).unwrap();
    let views = Views::new(geometry, &layout, &effective, &classes, &Digits::WIDER);
    for class in 0..classes.len() {
        check(&views, class);
    }
}
