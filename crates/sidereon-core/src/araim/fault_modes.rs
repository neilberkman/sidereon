//! ARAIM fault-mode enumeration, unmonitored probability mass, and
//! constellation fault consolidation.
//!
//! Implements the threat-model fault enumeration and consolidation rules of:
//! - EU-US Working Group C, ARAIM Technical Subgroup, *WG-C Advanced RAIM
//!   Technical Subgroup Reference Airborne Algorithm Description Document*
//!   (ADD), Version 3.1, June 20, 2019:
//!   Section 3.1 Eqs. (1)–(2) (p. 6), Section 4.6 Eqs. (14)–(19) (pp. 11–12),
//!   Table 5 ($F_C = 0.01$, p. 10), and Appendix C Eqs. (77)–(78) (p. 29).
//! - EU-U.S. Cooperation on Satellite Navigation, Working Group C – ARAIM
//!   Technical Subgroup, *Milestone 3 Report*, Final Version, February 25,
//!   2016, Annex A Section A.III.7 Eq. (7) (p. 80) and Section A.VIII.2–A.VIII.3
//!   Eqs. (52)–(59) (pp. 93–95) for automatic maximum fault-order selection.
//!
//! Where ADD Section 4.6 leaves equal-probability tie-breaking open within a
//! fault degree, primary events are ordered canonically by GNSS identity
//! (satellites ascending by [`GnssSatelliteId`], then constellations ascending
//! by [`GnssSystem`]) and equal-probability combinations follow lexicographic
//! order on that canonical index. This makes both the enumerated fault list and
//! the resulting protection levels invariant to the input row order of
//! [`AraimGeometry::rows`].

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap};

use crate::astro::math::special::portable_log;
use crate::id::{GnssSatelliteId, GnssSystem};

use super::ism::Ism;
use super::{validate_input_probability, AraimError, AraimGeometry, IntegrityAllocation};

/// Fault-consolidation fraction `F_C` from WG-C Reference ADD v3.1 Table 5
/// (p. 10) and Eq. (18) (p. 12).
const CONSOLIDATION_FRACTION: f64 = 0.01;

/// Safety cap on enumerated fault hypotheses to prevent combinatorial
/// exhaustion on extreme priors or zero unmonitored threshold.
const MAX_ENUMERATED_MODES: usize = 65_536;

/// One ARAIM fault hypothesis.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultHypothesis {
    /// Satellites excluded by this hypothesis.
    pub excluded: Vec<GnssSatelliteId>,
    /// Constellation excluded by this hypothesis, if any.
    pub excluded_constellation: Option<GnssSystem>,
    /// Prior probability mass for this hypothesis.
    pub prior: f64,
}

impl FaultHypothesis {
    pub(crate) fn fault_free(prior: f64) -> Self {
        Self {
            excluded: Vec::new(),
            excluded_constellation: None,
            prior,
        }
    }
}

/// Internal fault hypothesis carrying the complete set of excluded primary
/// satellite and constellation events alongside the public [`FaultHypothesis`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EnumeratedMode {
    pub hypothesis: FaultHypothesis,
    pub satellites: Vec<GnssSatelliteId>,
    pub constellations: Vec<GnssSystem>,
}

impl EnumeratedMode {
    pub(crate) fn excludes_row(&self, id: GnssSatelliteId, system: GnssSystem) -> bool {
        self.constellations.contains(&system) || self.satellites.contains(&id)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FaultEnumeration {
    pub modes: Vec<EnumeratedMode>,
    pub p_unenumerated: f64,
}

/// A primary independent fault event from ADD v3.1 Section 3.1 Eq. (1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PrimaryEvent {
    Satellite(GnssSatelliteId),
    Constellation(GnssSystem),
}

#[derive(Debug, Clone, Copy)]
struct WeightedEvent {
    event: PrimaryEvent,
    prob: f64,
    log_odds: f64,
}

/// Best-first search cube representing all size-`order` combinations formed by
/// fixing `best_indices[..prefix_len]` and choosing `order - prefix_len`
/// remaining indices from `start..k_nz`.
///
/// Because `positive_events` is sorted descending by probability, the
/// maximum-prior element in the cube is `best_indices`. Removing `best_indices`
/// partitions the remaining combinations in the cube into at most `order`
/// pairwise-disjoint child cubes whose exact probability masses are
/// strictly non-negative, eliminating subtraction cancellation when tracking
/// unselected fault mass across widely separated priors.
#[derive(Debug, Clone)]
struct CombinationCube {
    best_log_odds: f64,
    best_indices: Vec<usize>,
    prefix_len: usize,
    start: usize,
    cube_mass: f64,
}

impl PartialEq for CombinationCube {
    fn eq(&self, other: &Self) -> bool {
        self.best_log_odds.to_bits() == other.best_log_odds.to_bits()
            && self.best_indices == other.best_indices
    }
}

impl Eq for CombinationCube {}

impl Ord for CombinationCube {
    fn cmp(&self, other: &Self) -> Ordering {
        self.best_log_odds
            .total_cmp(&other.best_log_odds)
            .then_with(|| other.best_indices.cmp(&self.best_indices))
    }
}

impl PartialOrd for CombinationCube {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Enumerate ARAIM primary-event combinations in descending probability order
/// within each fault degree, followed by WG-C ADD v3.1 constellation fault
/// consolidation.
///
/// Mode probabilities follow ADD v3.1 Section 3.1 Eq. (2) (p. 6): every
/// selected primary event is faulted and every unselected primary event is
/// fault-free. Enumeration follows ADD v3.1 Section 4.6 (pp. 11–12), moving
/// fault modes from unmonitored to monitored one by one from smallest degree
/// to larger (up to `allocation.max_fault_order`) and descending probability
/// within each degree until the remaining unmonitored mass is at most
/// `allocation.p_threshold_unmonitored`. Equal-probability modes within a
/// degree are ordered lexicographically by canonical GNSS event identity
/// (satellites by [`GnssSatelliteId`], then constellations by [`GnssSystem`]),
/// making the list invariant to input row order. Same-constellation satellite
/// fault modes whose combined prior is at most `0.01` times the constellation
/// mode's prior are consolidated into the constellation mode per ADD v3.1
/// Eqs. (18)–(19) (p. 12).
///
/// # Input range
///
/// - Fault probabilities (`p_sat`, `p_const`) must be `0` or in `[1e-100, 1)`,
///   effective range sigmas (when supplied) in `[1e-30, 1e30]` m (`sigma_ura_m <= 1e30` m),
///   and nominal biases `b_nom_m` in `[0, 1e30]` m; values outside this range
///   return [`AraimError::InvalidIsm`].
/// - `allocation.p_threshold_unmonitored` must be `0` or in `[1e-100, 1)`;
///   values outside this range return [`AraimError::InvalidAllocation`].
pub fn enumerate_fault_modes(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
) -> Result<Vec<FaultHypothesis>, AraimError> {
    ism.validate()?;
    validate_enumeration_allocation(allocation)?;
    let enumeration = enumerate_fault_modes_validated(geometry, ism, allocation, false)?;
    Ok(enumeration
        .modes
        .into_iter()
        .map(|mode| mode.hypothesis)
        .collect())
}

pub(crate) fn enumerate_fault_modes_validated(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    automatic_order: bool,
) -> Result<FaultEnumeration, AraimError> {
    let events = collect_primary_events(geometry, ism)?;
    let masses = order_masses(events.iter().map(|event| event.prob));
    let p_no_fault = masses[0];

    let mut positive_events: Vec<WeightedEvent> = events
        .into_iter()
        .filter(|event| event.prob > 0.0)
        .collect();
    // Sort descending by prior probability, breaking ties by canonical GNSS
    // identity (`Satellite(id) < Constellation(sys)`).
    positive_events.sort_by(|a, b| {
        b.prob
            .total_cmp(&a.prob)
            .then_with(|| a.event.cmp(&b.event))
    });

    let mut modes = vec![EnumeratedMode {
        hypothesis: FaultHypothesis::fault_free(p_no_fault),
        satellites: Vec::new(),
        constellations: Vec::new(),
    }];

    // Exact remaining mass before any fault mode is selected: sum_{s >= 1} D[s],
    // computed strictly from non-negative Poisson-binomial masses so small
    // priors (e.g. 2^-55) suffer zero 1 - p0 cancellation.
    let total_fault_mass = compensated_sum_rev(&masses[1..]);
    let limit = allocation.p_threshold_unmonitored;
    let k_nz = positive_events.len();

    if total_fault_mass <= limit || k_nz == 0 {
        return Ok(FaultEnumeration {
            modes,
            p_unenumerated: total_fault_mass,
        });
    }

    // For automatic order selection (Milestone 3 Annex A Section A.III.7 Eq. (7)
    // and Section A.VIII.2-A.VIII.3, pp. 80 & 93-95), determine the smallest
    // degree r whose tail mass P_multiple(r + 1) <= P_THRES (stopping as soon
    // as the running remaining mass reaches P_THRES). Otherwise respect the
    // caller's `allocation.max_fault_order`.
    let max_order = if automatic_order {
        automatic_max_fault_order(&masses, limit).min(k_nz)
    } else {
        allocation.max_fault_order.min(k_nz)
    };

    if max_order == 0 {
        return Ok(FaultEnumeration {
            modes,
            p_unenumerated: total_fault_mass,
        });
    }

    let suffix_masses = suffix_order_masses(&positive_events, max_order);
    let mut remaining = total_fault_mass;

    for order in 1..=max_order {
        if remaining <= limit {
            break;
        }
        let higher_order_mass = if order + 1 < masses.len() {
            compensated_sum_rev(&masses[order + 1..])
        } else {
            0.0
        };

        let mut heap = BinaryHeap::new();
        let root_indices: Vec<usize> = (0..order).collect();
        let root_log_odds = direct_log_odds_sum(&positive_events, &root_indices);
        let root_mass = suffix_masses[0][order];
        heap.push(CombinationCube {
            best_log_odds: root_log_odds,
            best_indices: root_indices,
            prefix_len: 0,
            start: 0,
            cube_mass: root_mass,
        });

        let mut order_remainder = root_mass;
        let mut peak_since_recompute = root_mass;

        while remaining > limit {
            let Some(node) = heap.pop() else {
                // Exhausted every combination of this order.
                remaining = higher_order_mass;
                break;
            };
            if modes.len() >= MAX_ENUMERATED_MODES {
                return Err(AraimError::NumericalFailure);
            }

            // Partition `Cube(prefix, start) \ {best}` into disjoint child
            // cubes `Cube(prefix ++ [start..start+k], start + k + 1)` for
            // `0 <= k < order - prefix_len`.
            let rem_k = order - node.prefix_len;
            let mut children_mass_sum = 0.0_f64;
            let mut children_mass_comp = 0.0_f64;
            for offset in 0..rem_k {
                let child_start = node.start + offset + 1;
                let child_prefix_len = node.prefix_len + offset;
                let child_rem_k = rem_k - offset;
                if child_start + child_rem_k > k_nz {
                    continue;
                }
                let mut child_indices = Vec::with_capacity(order);
                child_indices.extend_from_slice(&node.best_indices[..child_prefix_len]);
                child_indices.extend(child_start..child_start + child_rem_k);
                let child_log_odds = direct_log_odds_sum(&positive_events, &child_indices);
                let child_mass = compute_cube_mass(
                    &positive_events,
                    &child_indices[..child_prefix_len],
                    child_start,
                    child_rem_k,
                    &suffix_masses,
                );
                neumaier_add(&mut children_mass_sum, &mut children_mass_comp, child_mass);
                heap.push(CombinationCube {
                    best_log_odds: child_log_odds,
                    best_indices: child_indices,
                    prefix_len: child_prefix_len,
                    start: child_start,
                    cube_mass: child_mass,
                });
            }

            let prior = exact_mode_prior(&positive_events, &node.best_indices);
            let mode = build_enumerated_mode(geometry, &positive_events, &node.best_indices, prior);
            modes.push(mode);

            if heap.is_empty() {
                order_remainder = 0.0;
                remaining = higher_order_mass;
            } else {
                let children_mass = children_mass_sum + children_mass_comp;
                let approx = (order_remainder - node.cube_mass) + children_mass;
                let need_recompute = heap.len() <= 64
                    || !approx.is_finite()
                    || approx <= 0.5 * peak_since_recompute
                    || approx + higher_order_mass <= limit * (1.0 + 1.0e-6);
                if need_recompute {
                    order_remainder = heap_exact_mass(&heap);
                    peak_since_recompute = order_remainder;
                } else {
                    order_remainder = approx.max(0.0);
                }
                remaining = order_remainder + higher_order_mass;
            }
        }

        if !heap.is_empty() {
            order_remainder = heap_exact_mass(&heap);
            remaining = order_remainder + higher_order_mass;
        }
    }

    consolidate_constellation_faults(&mut modes);

    Ok(FaultEnumeration {
        modes,
        p_unenumerated: remaining.max(0.0),
    })
}

/// Suffix Poisson-binomial table `table[s][m]`, the exact probability that
/// among `events[s..]` exactly `m` independent events occur.
fn suffix_order_masses(events: &[WeightedEvent], max_order: usize) -> Vec<Vec<f64>> {
    let k_nz = events.len();
    let mut table = vec![vec![0.0_f64; max_order + 1]; k_nz + 1];
    table[k_nz][0] = 1.0;
    for s in (0..k_nz).rev() {
        let prob = events[s].prob;
        let comp = 1.0 - prob;
        let max_m = (k_nz - s).min(max_order);
        table[s][0] = table[s + 1][0] * comp;
        for m in 1..=max_m {
            table[s][m] = table[s + 1][m] * comp + table[s + 1][m - 1] * prob;
        }
    }
    table
}

/// Direct sum of `log_odds` over sorted `indices` so identical probability
/// multisets sum identical values in identical order for bit-identical keys.
fn direct_log_odds_sum(events: &[WeightedEvent], indices: &[usize]) -> f64 {
    indices.iter().map(|&idx| events[idx].log_odds).sum()
}

/// Exact subtraction-free probability mass of `Cube(prefix, start)` with
/// `rem_k` remaining events selected from `start..`.
fn compute_cube_mass(
    events: &[WeightedEvent],
    prefix: &[usize],
    start: usize,
    rem_k: usize,
    suffix_masses: &[Vec<f64>],
) -> f64 {
    let mut product = 1.0_f64;
    let mut prefix_cursor = 0usize;
    for (idx, event) in events.iter().enumerate().take(start) {
        if prefix_cursor < prefix.len() && prefix[prefix_cursor] == idx {
            prefix_cursor += 1;
        } else {
            product *= 1.0 - event.prob;
        }
    }
    for &idx in prefix {
        product *= events[idx].prob;
    }
    product * suffix_masses[start][rem_k]
}

fn heap_exact_mass(heap: &BinaryHeap<CombinationCube>) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for cube in heap.iter() {
        neumaier_add(&mut sum, &mut comp, cube.cube_mass);
    }
    (sum + comp).max(0.0)
}

/// Exact Poisson-binomial order masses `D[0..=m]`, where `D[r]` is the
/// probability that exactly `r` independent primary events occur.
///
/// Computed solely via non-negative products and sums (`D[r] = D[r](1-p) +
/// D[r-1]p`), avoiding subtraction cancellation for arbitrarily small priors.
pub(crate) fn order_masses(events: impl ExactSizeIterator<Item = f64>) -> Vec<f64> {
    let n = events.len();
    let mut dist = vec![0.0_f64; n + 1];
    dist[0] = 1.0;
    let mut active = 0usize;
    for prob in events {
        if prob == 0.0 {
            continue;
        }
        active += 1;
        let comp = 1.0 - prob;
        for r in (1..=active).rev() {
            dist[r] = dist[r] * comp + dist[r - 1] * prob;
        }
        dist[0] *= comp;
    }
    dist.truncate(active + 1);
    dist
}

/// Smallest non-negative integer `r` such that `P_multiple(r + 1) <= limit`
/// (Milestone 3 Report Annex A Section A.III.7 Eq. (7), p. 80, evaluated from
/// the exact Poisson-binomial tail `sum_{s = r+1..} D[s]`).
fn automatic_max_fault_order(masses: &[f64], limit: f64) -> usize {
    let max_possible = masses.len().saturating_sub(1);
    for r in 0..max_possible {
        let tail = compensated_sum_rev(&masses[r + 1..]);
        if tail <= limit {
            return r;
        }
    }
    max_possible
}

/// Exact prior of a fault combination per ADD v3.1 Section 3.1 Eq. (2) (p. 6):
/// `prod_{i in S} p_i * prod_{i not in S} (1 - p_i)`.
///
/// Evaluates the `(1 - p_i)` factors first so the running product remains near
/// unity until the smaller `p_i` factors are applied, avoiding intermediate
/// underflow and avoiding division by `(1 - p_i)`.
fn exact_mode_prior(positive_events: &[WeightedEvent], selected: &[usize]) -> f64 {
    let mut selected_cursor = 0usize;
    let mut product = 1.0_f64;
    for (idx, event) in positive_events.iter().enumerate() {
        if selected_cursor < selected.len() && selected[selected_cursor] == idx {
            selected_cursor += 1;
        } else {
            product *= 1.0 - event.prob;
        }
    }
    for &idx in selected {
        product *= positive_events[idx].prob;
    }
    product
}

fn build_enumerated_mode(
    geometry: &AraimGeometry,
    positive_events: &[WeightedEvent],
    selected: &[usize],
    prior: f64,
) -> EnumeratedMode {
    let mut satellites = Vec::new();
    let mut constellations = Vec::new();
    for &idx in selected {
        match positive_events[idx].event {
            PrimaryEvent::Satellite(id) => satellites.push(id),
            PrimaryEvent::Constellation(system) => constellations.push(system),
        }
    }
    satellites.sort();
    satellites.dedup();
    constellations.sort();
    constellations.dedup();

    // Represent multiple simultaneous constellation faults in the public
    // `FaultHypothesis`: place the first constellation in
    // `excluded_constellation` and expand every remaining constellation into
    // `excluded` satellite IDs (sorted and deduplicated).
    let excluded_constellation = constellations.first().copied();
    let mut excluded = satellites.clone();
    if constellations.len() > 1 {
        for row in &geometry.rows {
            if constellations[1..].contains(&row.system) {
                excluded.push(row.id);
            }
        }
        excluded.sort();
        excluded.dedup();
    }

    EnumeratedMode {
        hypothesis: FaultHypothesis {
            excluded,
            excluded_constellation,
            prior,
        },
        satellites,
        constellations,
    }
}

/// WG-C Reference ADD v3.1 Section 4.6 Eqs. (18)–(19) (p. 12):
/// for each constellation-only fault mode `k_j`, let `C_j` be the enumerated
/// modes formed of satellite faults belonging solely to constellation `j`
/// (with no other constellation fault). Whenever
/// `sum_{k in C_j} p_fault,k <= F_C * p_fault,k_j` (`F_C = 0.01`), fold `C_j`
/// into `k_j` and remove `C_j` from the monitored list.
fn consolidate_constellation_faults(modes: &mut Vec<EnumeratedMode>) {
    let mut removed = vec![false; modes.len()];
    for index in 1..modes.len() {
        if removed[index] {
            continue;
        }
        if !modes[index].satellites.is_empty() || modes[index].constellations.len() != 1 {
            continue;
        }
        let target_system = modes[index].constellations[0];
        let const_prior = modes[index].hypothesis.prior;

        let mut member_indices = Vec::new();
        let mut mass_sum = 0.0_f64;
        let mut mass_comp = 0.0_f64;
        for (other_idx, other) in modes.iter().enumerate().skip(1) {
            if other_idx == index || removed[other_idx] {
                continue;
            }
            if other.satellites.is_empty() {
                continue;
            }
            let same_constellations = other.constellations.iter().all(|&sys| sys == target_system);
            let same_satellites = other
                .satellites
                .iter()
                .all(|sat| sat.system == target_system);
            if same_constellations && same_satellites {
                member_indices.push(other_idx);
                neumaier_add(&mut mass_sum, &mut mass_comp, other.hypothesis.prior);
            }
        }

        let mass = mass_sum + mass_comp;
        if !member_indices.is_empty() && mass <= CONSOLIDATION_FRACTION * const_prior {
            modes[index].hypothesis.prior = const_prior + mass;
            for member_idx in member_indices {
                removed[member_idx] = true;
            }
        }
    }

    let mut idx = 0usize;
    modes.retain(|_| {
        let keep = !removed[idx];
        idx += 1;
        keep
    });
}

fn collect_primary_events(
    geometry: &AraimGeometry,
    ism: &Ism,
) -> Result<Vec<WeightedEvent>, AraimError> {
    if geometry.rows.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }

    let mut seen_sats = BTreeSet::new();
    let mut systems = BTreeSet::new();
    let mut events = Vec::with_capacity(geometry.rows.len() + geometry.clock_systems.len());

    for row in &geometry.rows {
        if row.id.system != row.system {
            return Err(AraimError::InsufficientGeometry);
        }
        if !seen_sats.insert(row.id) {
            return Err(AraimError::InsufficientGeometry);
        }
        let model = ism.model_for(row.id).ok_or(AraimError::InvalidIsm)?;
        if ism.constellation(row.system).is_none() {
            return Err(AraimError::InvalidIsm);
        }
        systems.insert(row.system);
        events.push(WeightedEvent {
            event: PrimaryEvent::Satellite(row.id),
            prob: model.p_sat,
            log_odds: event_log_odds(model.p_sat),
        });
    }

    for system in systems {
        let constellation = ism.constellation(system).ok_or(AraimError::InvalidIsm)?;
        events.push(WeightedEvent {
            event: PrimaryEvent::Constellation(system),
            prob: constellation.p_const,
            log_odds: event_log_odds(constellation.p_const),
        });
    }

    // Canonical event order: satellites ascending by GnssSatelliteId, then
    // constellations ascending by GnssSystem.
    events.sort_by_key(|a| a.event);
    Ok(events)
}

fn event_log_odds(prob: f64) -> f64 {
    if prob <= 0.0 {
        f64::NEG_INFINITY
    } else {
        portable_log(prob) - libm::log1p(-prob)
    }
}

fn validate_enumeration_allocation(allocation: &IntegrityAllocation) -> Result<(), AraimError> {
    if !validate_input_probability(allocation.p_threshold_unmonitored, true) {
        return Err(AraimError::InvalidAllocation);
    }
    Ok(())
}

pub(crate) fn neumaier_add(sum: &mut f64, comp: &mut f64, value: f64) {
    let next = *sum + value;
    if sum.abs() >= value.abs() {
        *comp += (*sum - next) + value;
    } else {
        *comp += (value - next) + *sum;
    }
    *sum = next;
}

fn compensated_sum_rev(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for &value in values.iter().rev() {
        neumaier_add(&mut sum, &mut comp, value);
    }
    sum + comp
}
