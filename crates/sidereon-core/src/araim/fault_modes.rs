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
//!
//! Event probabilities are doubles, so every mode prior and every unmonitored
//! mass is a sum of products of doubles. They are carried as `Real` values:
//! each comparison is that of the exact numbers, and each reported probability
//! is the exact number rounded once.

use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, TryReserveError};
use std::ops::Range;

use smallvec::SmallVec;

use crate::id::{GnssSatelliteId, GnssSystem};

use super::exact::{compare_odds, Digits, Enclosure, Interval, Real};
use super::ism::Ism;
use super::{
    listed, validate_input_probability, AraimError, AraimGeometry, IntegrityAllocation, Stop,
};

/// Reciprocal of the fault-consolidation fraction `F_C = 0.01` from WG-C
/// Reference ADD v3.1 Table 5 (p. 10) and Eq. (18) (p. 12).
const INVERSE_CONSOLIDATION_FRACTION: f64 = 100.0;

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

/// One enumerated fault mode: the primary events that occur in it, the
/// satellites and constellation it reports as excluded, and its prior with all
/// digits.
#[derive(Debug, Clone)]
pub(super) struct EnumeratedMode<T> {
    pub excluded: Vec<GnssSatelliteId>,
    pub excluded_constellation: Option<GnssSystem>,
    pub prior: T,
    satellites: SmallVec<[GnssSatelliteId; 4]>,
    constellations: SmallVec<[GnssSystem; 2]>,
}

impl<T> EnumeratedMode<T> {
    pub(super) fn excludes_row(&self, id: GnssSatelliteId, system: GnssSystem) -> bool {
        self.constellations.contains(&system) || self.satellites.contains(&id)
    }
}

#[derive(Debug, Clone)]
pub(super) struct FaultEnumeration<T> {
    pub modes: Vec<EnumeratedMode<T>>,
    /// With all digits, like the priors.
    pub p_unenumerated: T,
}

impl FaultEnumeration<Interval> {
    /// The same modes with double-double priors.
    pub(super) fn enclosed(&self) -> Result<FaultEnumeration<Enclosure>, Stop> {
        let modes = self.modes.iter().map(|mode| EnumeratedMode {
            excluded: mode.excluded.clone(),
            excluded_constellation: mode.excluded_constellation,
            prior: mode.prior.enclosed(),
            satellites: mode.satellites.clone(),
            constellations: mode.constellations.clone(),
        });
        Ok(FaultEnumeration {
            modes: listed(modes)?,
            p_unenumerated: self.p_unenumerated.enclosed(),
        })
    }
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
}

/// The product of `p / (1 - p)` over a combination of events.
///
/// The events outside of two combinations contribute the same factors to both
/// priors, so the order of the priors is that of these products.
#[derive(Debug, Clone)]
struct Odds {
    /// Sum of `ln p` and of `ln(1 - p)`.
    ln_fault: f64,
    ln_no_fault: f64,
    /// Descending.
    probabilities: SmallVec<[f64; 4]>,
}

impl Odds {
    fn new(events: &[WeightedEvent], indices: &[usize]) -> Self {
        let sum_ln = |f: fn(f64) -> f64| indices.iter().map(|&i| f(events[i].prob)).sum();
        Self {
            ln_fault: sum_ln(libm::log),
            ln_no_fault: sum_ln(|p| libm::log1p(-p)),
            probabilities: indices.iter().map(|&i| events[i].prob).collect(),
        }
    }

    /// Logarithms settle the order unless they agree to about 13 digits; then
    /// equal probabilities are a tie, and anything else is compared exactly.
    fn compare(&self, other: &Self) -> Ordering {
        let difference = (self.ln_fault - self.ln_no_fault) - (other.ln_fault - other.ln_no_fault);
        let scale = self.ln_fault.abs()
            + self.ln_no_fault.abs()
            + other.ln_fault.abs()
            + other.ln_no_fault.abs();
        if difference.abs() > 1.0e-13 * scale {
            difference.total_cmp(&0.0)
        } else if self.probabilities == other.probabilities {
            Ordering::Equal
        } else {
            compare_odds(&self.probabilities, &other.probabilities)
        }
    }
}

/// Best-first search cube representing all size-`order` combinations formed by
/// fixing `best_indices[..prefix_len]` and choosing `order - prefix_len`
/// remaining indices from `start..`.
///
/// Because the events are sorted descending by probability, the maximum-prior
/// element in the cube is `best_indices`. Removing `best_indices` partitions
/// the remaining combinations in the cube into at most `order`
/// pairwise-disjoint child cubes whose probability masses are products and sums
/// of non-negative numbers, so the unselected mass is known without
/// cancellation across widely separated priors.
#[derive(Debug, Clone)]
struct CombinationCube<T> {
    /// Of the best combination.
    odds: Odds,
    best_indices: SmallVec<[usize; 4]>,
    prefix_len: usize,
    start: usize,
    mass: T,
}

impl<T> PartialEq for CombinationCube<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T> Eq for CombinationCube<T> {}

impl<T> Ord for CombinationCube<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.odds
            .compare(&other.odds)
            .then_with(|| other.best_indices.cmp(&self.best_indices))
    }
}

impl<T> PartialOrd for CombinationCube<T> {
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
/// All comparisons use the exact probabilities, and each returned prior is the
/// exact prior rounded to the nearest double.
///
/// # Input range
///
/// - Fault probabilities (`p_sat`, `p_const`) must be `0` or in `[1e-100, 1)`,
///   effective range sigmas (when supplied) in `[1e-30, 1e30]` m (`sigma_ura_m <= 1e30` m),
///   and nominal biases `b_nom_m` in `[0, 1e30]` m; values outside this range
///   return [`AraimError::InvalidIsm`].
/// - `allocation.p_threshold_unmonitored` must be `0` or in `[1e-100, 1)`;
///   values outside this range return [`AraimError::InvalidAllocation`].
/// - A mode list that no memory can be reserved for returns
///   [`AraimError::NumericalFailure`]. A system that promises more memory than it
///   has can still end the process. With `n` events every degree `r` whose
///   modes are all needed adds `n! / (r! (n - r)!)` of them.
pub fn enumerate_fault_modes(
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
) -> Result<Vec<FaultHypothesis>, AraimError> {
    ism.validate()?;
    validate_enumeration_allocation(allocation)?;
    hypotheses::<Enclosure>((), geometry, ism, allocation)
        .or_else(|stop| match stop {
            Stop::Undecided => hypotheses::<Interval>(Digits::ALL, geometry, ism, allocation),
            failed => Err(failed),
        })
        .map_err(AraimError::from)
}

fn hypotheses<T: Real>(
    context: T::Context,
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
) -> Result<Vec<FaultHypothesis>, Stop> {
    let modes = enumerate::<T>(context, geometry, ism, allocation, false)?.modes;
    let mut hypotheses = Vec::new();
    hypotheses
        .try_reserve_exact(modes.len())
        .map_err(no_memory)?;
    for mode in modes {
        hypotheses.push(FaultHypothesis {
            prior: mode.prior.nearest()?,
            excluded: mode.excluded,
            excluded_constellation: mode.excluded_constellation,
        });
    }
    Ok(hypotheses)
}

pub(super) fn enumerate<T: Real>(
    context: T::Context,
    geometry: &AraimGeometry,
    ism: &Ism,
    allocation: &IntegrityAllocation,
    automatic_order: bool,
) -> Result<FaultEnumeration<T>, Stop> {
    let events = collect_primary_events(geometry, ism)?;
    let count = events.len();
    // Only sums and products of doubles occur below, so they can stay exact.
    let exact = T::all_digits(context);
    let zero = T::from_f64(exact, 0.0);
    let limit = T::from_f64(exact, allocation.p_threshold_unmonitored);
    let within_limit =
        |mass: &T| -> Result<bool, Stop> { Ok(mass.compare(&limit)? != Ordering::Greater) };

    let no_fault: SmallVec<[T; 32]> = events
        .iter()
        .map(|event| T::from_f64(exact, 1.0).sub(&T::from_f64(exact, event.prob)))
        .collect();
    let occurrences = OccurrenceTable::new(exact, &events, &no_fault);
    // `above[r]` is the probability of more than `r` simultaneous events. It
    // only adds non-negative masses, so small priors do not cancel against 1.
    let mut above: SmallVec<[T; 32]> = SmallVec::from_elem(zero.clone(), count + 1);
    for r in (0..count).rev() {
        above[r] = above[r + 1].add(occurrences.get(0, r + 1));
    }

    let mut modes = Vec::with_capacity(count + 1);
    modes.push(EnumeratedMode {
        excluded: Vec::new(),
        excluded_constellation: None,
        prior: occurrences.get(0, 0).clone(),
        satellites: SmallVec::new(),
        constellations: SmallVec::new(),
    });

    let mut remaining = above[0].clone();
    if count == 0 || within_limit(&remaining)? {
        return Ok(FaultEnumeration {
            modes,
            p_unenumerated: remaining,
        });
    }

    // For automatic order selection (Milestone 3 Annex A Section A.III.7 Eq. (7)
    // and Section A.VIII.2-A.VIII.3, pp. 80 & 93-95), determine the smallest
    // degree r whose tail mass P_multiple(r + 1) <= P_THRES. Otherwise respect
    // the caller's `allocation.max_fault_order`.
    let max_order = if automatic_order {
        let mut order = count;
        for (r, mass) in above.iter().enumerate().take(count) {
            if within_limit(mass)? {
                order = r;
                break;
            }
        }
        order
    } else {
        allocation.max_fault_order.min(count)
    };

    // A degree is needed as a whole if all higher ones have more than the limit.
    let mut needed = 0_usize;
    for order in 1..=max_order {
        if above[order].compare(&limit) != Ok(Ordering::Greater) {
            break;
        }
        needed = combinations(count, order)
            .and_then(|modes| needed.checked_add(modes))
            .ok_or(AraimError::NumericalFailure)?;
    }
    modes.try_reserve(needed).map_err(no_memory)?;

    let mut no_fault_runs: Option<NoFaultRuns<T>> = None;
    for order in 1..=max_order {
        if within_limit(&remaining)? {
            break;
        }
        if order == 1 {
            // The events are sorted descending by prior with canonical GNSS
            // tie-breaking, so the modes of degree 1 follow their order.
            let mut before = T::from_f64(exact, 1.0);
            for (index, event) in events.iter().enumerate() {
                if within_limit(&remaining)? {
                    break;
                }
                let prior = before
                    .mul(occurrences.get(index + 1, 0))
                    .mul_f64(event.prob);
                modes.try_reserve(1).map_err(no_memory)?;
                modes.push(build_enumerated_mode(geometry, &events, &[index], prior));
                before = before.mul(&no_fault[index]);
                remaining = if index + 1 == count {
                    above[1].clone()
                } else {
                    before.mul(occurrences.get(index + 1, 1)).add(&above[1])
                };
            }
            continue;
        }

        let runs = no_fault_runs.get_or_insert_with(|| NoFaultRuns::new(exact, &no_fault));
        let cube = |indices: SmallVec<[usize; 4]>, prefix_len: usize, start: usize| {
            let faults = runs.with_faults(&events, &indices[..prefix_len], start);
            CombinationCube {
                odds: Odds::new(&events, &indices),
                mass: faults.mul(occurrences.get(start, order - prefix_len)),
                best_indices: indices,
                prefix_len,
                start,
            }
        };
        if above[order].compare(&limit) == Ok(Ordering::Greater) {
            // This whole degree is needed.
            let prior = |indices: &[usize]| runs.with_faults(&events, indices, count);
            for_each_combination(&events, order, |selected, known: &mut Option<T>| {
                let prior = known.get_or_insert_with(|| prior(selected)).clone();
                modes.try_reserve(1).map_err(no_memory)?;
                modes.push(build_enumerated_mode(geometry, &events, selected, prior));
                Ok(())
            })?;
            remaining = above[order].clone();
            continue;
        }

        let mut heap = BinaryHeap::new();
        heap.push(cube((0..order).collect(), 0, 0));
        // The mass of the combinations of this degree that are still in the
        // heap: by subtraction as long as that settles the comparison, else as
        // the sum over the heap.
        let mut order_remainder = occurrences.get(0, order).clone();
        loop {
            let settled = order_remainder.add(&above[order]).compare(&limit);
            let done = match settled {
                Ok(comparison) => comparison != Ordering::Greater,
                Err(_) => {
                    order_remainder = heap_mass(&zero, &heap);
                    within_limit(&order_remainder.add(&above[order]))?
                }
            };
            if done {
                break;
            }
            let Some(node) = heap.pop() else {
                // Every combination of this degree is selected.
                break;
            };
            modes.try_reserve(1).map_err(no_memory)?;
            heap.try_reserve(order).map_err(no_memory)?;

            // Partition `Cube(prefix, start) \ {best}` into disjoint child
            // cubes `Cube(prefix ++ [start..start+k], start + k + 1)` for
            // `0 <= k < order - prefix_len`.
            let free = order - node.prefix_len;
            for offset in 0..free {
                let child_start = node.start + offset + 1;
                let child_prefix_len = node.prefix_len + offset;
                let child_free = free - offset;
                if child_start + child_free > count {
                    continue;
                }
                let mut indices: SmallVec<[usize; 4]> = SmallVec::with_capacity(order);
                indices.extend_from_slice(&node.best_indices[..child_prefix_len]);
                indices.extend(child_start..child_start + child_free);
                heap.push(cube(indices, child_prefix_len, child_start));
            }

            let prior = runs.with_faults(&events, &node.best_indices, count);
            order_remainder = order_remainder.sub(&prior);
            modes.push(build_enumerated_mode(
                geometry,
                &events,
                &node.best_indices,
                prior,
            ));
        }
        remaining = heap_mass(&zero, &heap).add(&above[order]);
    }

    consolidate_constellation_faults(&mut modes)?;

    Ok(FaultEnumeration {
        modes,
        p_unenumerated: remaining,
    })
}

/// All combinations of `order` events, in descending order of their priors and
/// lexicographically for equal ones.
///
/// Events with one probability are next to each other, and the prior of a
/// combination only depends on how many events of each such run it takes. So
/// only these numbers are sorted. `visit` gets a value that is `None` for the
/// first of the combinations with the same probabilities and is kept for the
/// others.
fn for_each_combination<K>(
    events: &[WeightedEvent],
    order: usize,
    mut visit: impl FnMut(&[usize], &mut Option<K>) -> Result<(), Stop>,
) -> Result<(), Stop> {
    let mut runs: SmallVec<[Range<usize>; 32]> = SmallVec::new();
    for (index, event) in events.iter().enumerate() {
        match runs.last_mut() {
            Some(run) if events[run.start].prob == event.prob => run.end = index + 1,
            _ => runs.push(index..index + 1),
        }
    }
    let mut choices: Vec<(Odds, RunCounts)> = Vec::new();
    let mut result = Ok(());
    choose_counts(&runs, order, &mut SmallVec::new(), &mut |counts| {
        let first = runs.iter().zip(counts);
        let first: SmallVec<[usize; 4]> = first
            .flat_map(|(run, &count)| run.start..run.start + count)
            .collect();
        if result.is_ok() {
            result = choices.try_reserve(1).map_err(no_memory);
        }
        if result.is_ok() {
            choices.push((Odds::new(events, &first), counts.into()));
        }
    });
    result?;
    choices.sort_by(|(a, _), (b, _)| b.compare(a));

    let mut selected: SmallVec<[usize; 16]> = SmallVec::new();
    let mut rest = &choices[..];
    while let Some((first, _)) = rest.first() {
        let equal = rest
            .iter()
            .take_while(|(odds, _)| odds.compare(first).is_eq());
        let (equal, others) = rest.split_at(equal.count());
        rest = others;
        if let [(_, counts)] = equal {
            let mut kept = None;
            choose_events(&runs, counts, &mut selected, &mut |indices| {
                visit(indices, &mut kept)
            })?;
        } else {
            let mut all: Vec<SmallVec<[usize; 4]>> = Vec::new();
            for (_, counts) in equal {
                choose_events(&runs, counts, &mut selected, &mut |indices| {
                    all.try_reserve(1).map_err(no_memory)?;
                    all.push(indices.into());
                    Ok(())
                })?;
            }
            all.sort_unstable();
            for indices in &all {
                visit(indices, &mut None)?;
            }
        }
    }
    Ok(())
}

/// How many events a combination takes of each run.
type RunCounts = SmallVec<[usize; 8]>;

/// All ways to take `order` events from the runs that `counts` does not cover.
fn choose_counts(
    runs: &[Range<usize>],
    order: usize,
    counts: &mut RunCounts,
    visit: &mut impl FnMut(&[usize]),
) {
    let Some(run) = runs.get(counts.len()) else {
        if order == 0 {
            visit(counts);
        }
        return;
    };
    let later: usize = runs[counts.len() + 1..].iter().map(Range::len).sum();
    for count in order.saturating_sub(later)..=run.len().min(order) {
        counts.push(count);
        choose_counts(runs, order - count, counts, visit);
        counts.pop();
    }
}

/// All combinations with `counts[i]` events of `runs[i]`, lexicographically.
fn choose_events(
    runs: &[Range<usize>],
    counts: &[usize],
    selected: &mut SmallVec<[usize; 16]>,
    visit: &mut impl FnMut(&[usize]) -> Result<(), Stop>,
) -> Result<(), Stop> {
    let (Some((run, runs)), Some((&count, counts))) = (runs.split_first(), counts.split_first())
    else {
        return visit(selected);
    };
    let start = selected.len();
    selected.extend(run.start..run.start + count);
    loop {
        choose_events(runs, counts, selected, visit)?;
        // The last index that can still move, and those after it.
        let last = |position: usize| run.end - count + position;
        let Some(moved) = (0..count).rev().find(|&at| selected[start + at] < last(at)) else {
            break;
        };
        let next = selected[start + moved] + 1;
        for at in moved..count {
            selected[start + at] = next + at - moved;
        }
    }
    selected.truncate(start);
    Ok(())
}

/// `n! / (r! (n - r)!)`, or `None` if the memory has fewer addresses.
fn combinations(n: usize, r: usize) -> Option<usize> {
    let mut product = 1_u128;
    for k in 0..r.min(n - r) {
        product = product.checked_mul((n - k) as u128)? / (k as u128 + 1);
    }
    usize::try_from(product).ok()
}

pub(super) fn no_memory(_: TryReserveError) -> AraimError {
    AraimError::NumericalFailure
}

/// `get(s, m)`: the probability that exactly `m` of the independent events
/// `events[s..]` occur.
///
/// Computed from non-negative products and sums only
/// (`D[s, m] = D[s + 1, m] (1 - p) + D[s + 1, m - 1] p`), so there is no
/// cancellation for small priors.
struct OccurrenceTable<T> {
    data: Vec<T>,
    stride: usize,
}

impl<T: Real> OccurrenceTable<T> {
    fn new(context: T::Context, events: &[WeightedEvent], no_fault: &[T]) -> Self {
        let count = events.len();
        let stride = count + 1;
        let mut data = vec![T::from_f64(context, 0.0); (count + 1) * stride];
        data[count * stride] = T::from_f64(context, 1.0);
        for s in (0..count).rev() {
            let (row, next) = (s * stride, (s + 1) * stride);
            data[row] = data[next].mul(&no_fault[s]);
            for m in 1..count - s {
                data[row + m] = data[next + m]
                    .mul(&no_fault[s])
                    .add(&data[next + m - 1].mul_f64(events[s].prob));
            }
            data[row + count - s] = data[next + count - s - 1].mul_f64(events[s].prob);
        }
        Self { data, stride }
    }

    fn get(&self, s: usize, m: usize) -> &T {
        &self.data[s * self.stride + m]
    }
}

/// Products of `1 - p` over runs of consecutive events.
struct NoFaultRuns<T> {
    one: T,
    data: Vec<T>,
    stride: usize,
}

impl<T: Real> NoFaultRuns<T> {
    fn new(context: T::Context, no_fault: &[T]) -> Self {
        let stride = no_fault.len() + 1;
        let one = T::from_f64(context, 1.0);
        let mut data = vec![one.clone(); stride * stride];
        for from in 0..no_fault.len() {
            for to in from..no_fault.len() {
                data[from * stride + to + 1] = data[from * stride + to].mul(&no_fault[to]);
            }
        }
        Self { one, data, stride }
    }

    /// The probability that among `events[..end]` exactly those in `faults`
    /// (ascending) occur (ADD v3.1 Section 3.1 Eq. (2), p. 6).
    fn with_faults(&self, events: &[WeightedEvent], faults: &[usize], end: usize) -> T {
        let mut product = self.one.clone();
        let mut from = 0;
        for &index in faults {
            product = product
                .mul(&self.data[from * self.stride + index])
                .mul_f64(events[index].prob);
            from = index + 1;
        }
        product.mul(&self.data[from * self.stride + end])
    }
}

fn heap_mass<T: Real>(zero: &T, heap: &BinaryHeap<CombinationCube<T>>) -> T {
    heap.iter()
        .fold(zero.clone(), |sum, cube| sum.add(&cube.mass))
}

fn build_enumerated_mode<T>(
    geometry: &AraimGeometry,
    events: &[WeightedEvent],
    selected: &[usize],
    prior: T,
) -> EnumeratedMode<T> {
    let mut satellites: SmallVec<[GnssSatelliteId; 4]> = SmallVec::new();
    let mut constellations: SmallVec<[GnssSystem; 2]> = SmallVec::new();
    for &index in selected {
        match events[index].event {
            PrimaryEvent::Satellite(id) => satellites.push(id),
            PrimaryEvent::Constellation(system) => constellations.push(system),
        }
    }
    satellites.sort();
    constellations.sort();

    // Represent multiple simultaneous constellation faults in the public
    // `FaultHypothesis`: place the first constellation in
    // `excluded_constellation` and expand every remaining constellation into
    // `excluded` satellite IDs (sorted and deduplicated).
    let mut excluded: Vec<GnssSatelliteId> = satellites.to_vec();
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
        excluded,
        excluded_constellation: constellations.first().copied(),
        prior,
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
fn consolidate_constellation_faults<T: Real>(
    modes: &mut Vec<EnumeratedMode<T>>,
) -> Result<(), Stop> {
    let mut removed: SmallVec<[bool; 64]> = SmallVec::from_elem(false, modes.len());
    let mut members: SmallVec<[usize; 32]> = SmallVec::new();
    for index in 1..modes.len() {
        if !modes[index].satellites.is_empty() || modes[index].constellations.len() != 1 {
            continue;
        }
        let system = modes[index].constellations[0];
        members.clear();
        let mut mass: Option<T> = None;
        for (other_index, other) in modes.iter().enumerate().skip(1) {
            if other.satellites.is_empty() || removed[other_index] {
                continue;
            }
            if other.constellations.iter().all(|&sys| sys == system)
                && other.satellites.iter().all(|sat| sat.system == system)
            {
                members.push(other_index);
                mass = Some(match mass {
                    Some(mass) => mass.add(&other.prior),
                    None => other.prior.clone(),
                });
            }
        }
        let Some(mass) = mass else { continue };
        let scaled = mass.mul_f64(INVERSE_CONSOLIDATION_FRACTION);
        if scaled.compare(&modes[index].prior)? != Ordering::Greater {
            modes[index].prior = modes[index].prior.add(&mass);
            for &member in &members {
                removed[member] = true;
            }
        }
    }

    let mut index = 0;
    modes.retain(|_| {
        index += 1;
        !removed[index - 1]
    });
    Ok(())
}

/// The primary events with a positive probability, descending by probability
/// and, for equal probabilities, ascending by GNSS identity.
fn collect_primary_events(
    geometry: &AraimGeometry,
    ism: &Ism,
) -> Result<SmallVec<[WeightedEvent; 32]>, AraimError> {
    if geometry.rows.is_empty() {
        return Err(AraimError::InsufficientGeometry);
    }

    let mut systems: SmallVec<[GnssSystem; 8]> = SmallVec::new();
    let mut events: SmallVec<[WeightedEvent; 32]> =
        SmallVec::with_capacity(geometry.rows.len() + geometry.clock_systems.len());
    let mut seen_sats = BTreeSet::new();
    let few_rows = geometry.rows.len() <= 64;
    for (idx, row) in geometry.rows.iter().enumerate() {
        let repeated = if few_rows {
            geometry.rows[..idx].iter().any(|prev| prev.id == row.id)
        } else {
            !seen_sats.insert(row.id)
        };
        if row.id.system != row.system || repeated {
            return Err(AraimError::InsufficientGeometry);
        }
        let model = ism.model_for(row.id).ok_or(AraimError::InvalidIsm)?;
        if ism.constellation(row.system).is_none() {
            return Err(AraimError::InvalidIsm);
        }
        if !systems.contains(&row.system) {
            systems.push(row.system);
        }
        events.push(WeightedEvent {
            event: PrimaryEvent::Satellite(row.id),
            prob: model.p_sat,
        });
    }
    for system in systems {
        let constellation = ism.constellation(system).ok_or(AraimError::InvalidIsm)?;
        events.push(WeightedEvent {
            event: PrimaryEvent::Constellation(system),
            prob: constellation.p_const,
        });
    }

    events.retain(|event| event.prob > 0.0);
    events.sort_by(|a, b| {
        b.prob
            .total_cmp(&a.prob)
            .then_with(|| a.event.cmp(&b.event))
    });
    Ok(events)
}

fn validate_enumeration_allocation(allocation: &IntegrityAllocation) -> Result<(), AraimError> {
    if !validate_input_probability(allocation.p_threshold_unmonitored, true) {
        return Err(AraimError::InvalidAllocation);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Events with the given probabilities, descending.
    fn events(probabilities: &[f64]) -> Vec<WeightedEvent> {
        let event = |(prn, &prob): (u8, &f64)| WeightedEvent {
            event: PrimaryEvent::Satellite(GnssSatelliteId::new(GnssSystem::Gps, prn).unwrap()),
            prob,
        };
        (1..).zip(probabilities).map(event).collect()
    }

    #[test]
    fn combinations_come_in_the_order_of_their_priors() {
        // 1/7 * 7 = 1/3 * 3, so that different probabilities tie as well.
        let events = events(&[0.875, 0.75, 0.75, 0.5, 0.25, 0.25, 0.25, 0.125]);
        for order in 1..=events.len() {
            let mut expected: Vec<Vec<usize>> = (0_u32..1 << events.len())
                .filter(|set| set.count_ones() as usize == order)
                .map(|set| (0..events.len()).filter(|i| set >> i & 1 == 1).collect())
                .collect();
            assert_eq!(Some(expected.len()), combinations(events.len(), order));
            let odds = |indices: &Vec<usize>| Odds::new(&events, indices);
            expected.sort_by(|a, b| odds(b).compare(&odds(a)).then_with(|| a.cmp(b)));
            let mut found = Vec::new();
            for_each_combination(&events, order, |indices, known: &mut Option<Vec<f64>>| {
                let probabilities = odds(&indices.to_vec()).probabilities.to_vec();
                assert_eq!(*known.get_or_insert(probabilities.clone()), probabilities);
                found.push(indices.to_vec());
                Ok(())
            })
            .unwrap();
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn numbers_of_combinations() {
        assert_eq!(combinations(40, 4), Some(91_390));
        assert_eq!(combinations(5, 5), Some(1));
        assert_eq!(combinations(200, 100), None);
    }
}
