//! Wide-lane/narrow-lane and cycle-slip preparation for static PPP.
//!
//! Owns the dual-frequency ambiguity prep that runs ahead of the float/fixed
//! solve: wide-lane integer estimation, ionosphere-free narrow-lane epoch
//! construction, and cycle-slip arc segmentation (both the dual-frequency
//! wide-lane path and the float ambiguity-id tagging path). These steps depend
//! only on the raw observations, not on the least-squares solve, so they form a
//! self-contained leaf that the parent module re-exports.

use std::collections::{BTreeMap, BTreeSet};

use crate::ambiguity::{self, AmbiguityId, CycleSlipPolicy, NarrowLaneParams};
use crate::astro::time::ExactEpoch;
use crate::carrier_phase::{
    detect_cycle_slips, mw_step_exceeds, wide_lane_wavelength, ArcEpoch, CarrierPhaseError,
    CycleSlipOptions, SlipReason, SlipResult,
};
use crate::combinations::{self, IonosphereFreeError};

/// Raw dual-frequency PPP observation used by wide-lane/narrow-lane prep.
#[derive(Debug, Clone, PartialEq)]
pub struct DualFrequencyObservation {
    /// Satellite token produced by RINEX/QC and used to group samples into an arc.
    pub satellite_id: String,
    /// Ambiguity-arc key retained by cycle-slip detection and replaced with a `sat#N` key for split PPP arcs.
    pub ambiguity_id: String,
    /// First selected code pseudorange, in meters, used by the Melbourne-Wubbena, ionosphere-free, and `P1 - P2` TEC combinations.
    pub p1_m: f64,
    /// Second selected code pseudorange, in meters, used by the Melbourne-Wubbena, ionosphere-free, and `P1 - P2` TEC combinations.
    pub p2_m: f64,
    /// First selected carrier phase, in cycles; carrier helpers convert it with the first frequency for wide-lane, geometry-free, and ionosphere-free combinations.
    pub phi1_cyc: f64,
    /// Second selected carrier phase, in cycles; carrier helpers convert it with the second frequency for wide-lane, geometry-free, and ionosphere-free combinations.
    pub phi2_cyc: f64,
    /// First selected carrier frequency, in hertz, used to scale the first phase and derive frequency-dependent combinations.
    pub f1_hz: f64,
    /// Second selected carrier frequency, in hertz, used to scale the second phase and derive frequency-dependent combinations.
    pub f2_hz: f64,
    /// Optional first-band loss-of-lock value; detector bit 0 marks the observation as a cycle-slip candidate.
    pub lli1: Option<i64>,
    /// Optional second-band loss-of-lock value; detector bit 0 marks the observation as a cycle-slip candidate.
    pub lli2: Option<i64>,
}

/// One raw dual-frequency PPP epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct DualFrequencyEpoch {
    /// Comparable epoch coordinate in seconds for data-gap cycle-slip checks.
    pub gap_time_s: Option<f64>,
    /// The epoch held exactly, when the caller can supply one. When this epoch
    /// and the one a data-gap check compares it with both carry one, the check
    /// uses their exact difference and `gap_time_s` is not used for it.
    pub gap_epoch: Option<ExactEpoch>,
    /// Complete dual-frequency records for this accepted input epoch; prep later sorts retained records by satellite and ambiguity id.
    pub observations: Vec<DualFrequencyObservation>,
}

/// One ionosphere-free PPP observation emitted by dual-frequency prep.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedFloatObservation {
    /// Satellite token copied from the retained raw observation.
    pub satellite_id: String,
    /// Bare or split (`sat#N`) ambiguity key copied from the wide-lane arc preparation.
    pub ambiguity_id: String,
    /// Ionosphere-free code combination of the two pseudoranges, in meters.
    pub code_m: f64,
    /// Ionosphere-free carrier-phase combination evaluated from cycle-valued inputs, in meters.
    pub phase_m: f64,
}

/// One prepared ionosphere-free epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedFloatEpoch {
    /// Original index of the input dual-frequency epoch.
    pub epoch_index: usize,
    /// Ionosphere-free observations for the retained ambiguities in this epoch, in deterministic satellite/id order.
    pub observations: Vec<PreparedFloatObservation>,
}

/// Wide-lane and narrow-lane prep controls.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct WideLanePrepOptions {
    /// Minimum wide-lane sample count; short split segments are skipped and a short unsplit arc returns [`WideLanePrepError::TooFewWideLaneEpochs`].
    pub min_epochs: usize,
    /// Maximum distance in wide-lane cycles between the sample mean and its rounded integer.
    pub tolerance_cycles: f64,
}

impl WideLanePrepOptions {
    /// Build wide-lane preparation controls from both required thresholds.
    #[must_use]
    pub const fn new(min_epochs: usize, tolerance_cycles: f64) -> Self {
        Self {
            min_epochs,
            tolerance_cycles,
        }
    }
}

/// Public split-arc metadata for PPP ambiguity segmentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PppSplitArc {
    /// Satellite token of the segmented arc.
    pub satellite_id: String,
    /// One-based split ambiguity key in the form `sat#N`.
    pub ambiguity_id: String,
    /// Original input index of the segment's first sample.
    pub start_epoch_index: usize,
    /// Original input index of the segment's last sample.
    pub end_epoch_index: usize,
    /// Number of samples in the retained segment.
    pub n_epochs: usize,
}

/// Prepared dual-frequency PPP arc for the fixed wide-lane/narrow-lane path.
#[derive(Debug, Clone, PartialEq)]
pub struct WideLanePrepResult {
    /// Filtered epochs after wide-lane retention and ionosphere-free conversion.
    pub epochs: Vec<PreparedFloatEpoch>,
    /// Narrow-lane wavelengths in meters, keyed by prepared ambiguity id.
    pub wavelengths_m: BTreeMap<String, f64>,
    /// Narrow-lane offsets in meters, keyed by prepared ambiguity id.
    pub offsets_m: BTreeMap<String, f64>,
    /// Rounded Melbourne-Wubbena wide-lane integer for each retained ambiguity id.
    pub wide_lane_cycles: BTreeMap<String, i64>,
    /// Sorted, deduplicated satellite tokens removed by policy or by loss of every usable split segment.
    pub dropped_sats: Vec<String>,
    /// Metadata for split segments that met the minimum length and produced a wide-lane integer.
    pub split_arcs: Vec<PppSplitArc>,
}

/// Error from PPP wide-lane/narrow-lane prep.
#[derive(Debug, Clone, PartialEq)]
pub enum WideLanePrepError {
    /// A detected slip was rejected instead of being dropped or split into a new ambiguity arc.
    CycleSlipDetected {
        /// Satellite token of the arc containing the detected slip.
        satellite_id: String,
        /// Original input epoch index at which the selected slip event occurred.
        epoch_index: usize,
        /// Detector reasons retained for the selected event.
        reasons: Vec<SlipReason>,
    },
    /// Slip detection or conversion of a raw sample to wide-lane cycles failed.
    WideLaneFailed {
        /// Bare or split ambiguity id whose sample failed.
        ambiguity_id: String,
        /// Carrier-phase error from the detector or the wide-lane measurement.
        reason: CarrierPhaseError,
    },
    /// An arc had fewer usable wide-lane samples than the configured minimum.
    TooFewWideLaneEpochs {
        /// Ambiguity id of the short arc.
        ambiguity_id: String,
        /// Number of cycle samples supplied to the estimator.
        count: usize,
        /// Minimum sample count requested by the prep options.
        minimum: usize,
    },
    /// The wide-lane sample mean was outside the configured distance from an integer.
    WideLaneNotInteger {
        /// Ambiguity id whose wide-lane mean failed the integer check.
        ambiguity_id: String,
        /// Left-fold mean of the arc's Melbourne-Wubbena wide-lane samples.
        mean_cycles: f64,
        /// Rounded integer candidate rejected by the tolerance check.
        fixed_cycles: i64,
    },
    /// A prepared observation had no matching entry in the wide-lane integer map.
    MissingWideLaneAmbiguity(String),
    /// Repeated observations for one ambiguity id disagreed on a selected carrier frequency.
    InconsistentFrequencies(String),
    /// Narrow-lane parameter construction or an ionosphere-free code/phase combination failed.
    IonosphereFreeFailed {
        /// Source satellite token for a code or phase failure; narrow-lane parameter failures leave this empty.
        satellite_id: String,
        /// Underlying frequency or observation error from the ionosphere-free helper.
        reason: IonosphereFreeError,
    },
}

/// One float PPP observation with optional raw dual-frequency fields for
/// cycle-slip ambiguity-tagging.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatCycleSlipObservation {
    /// Satellite token used to collect the observation into a detector arc.
    pub satellite_id: String,
    /// Input ambiguity key retained when no slip tag is produced for this epoch and satellite.
    pub ambiguity_id: String,
    /// Raw dual-frequency sample used by the detector when present; absent samples are omitted from detector input.
    pub raw: Option<DualFrequencyObservation>,
}

/// One float PPP epoch for cycle-slip ambiguity-tagging.
#[derive(Debug, Clone, PartialEq)]
pub struct FloatCycleSlipEpoch {
    /// Optional comparable time copied into detector samples for data-gap checks.
    pub gap_time_s: Option<f64>,
    /// Optional exact epoch copied into detector samples; data-gap checks
    /// between two epochs that both carry one use their exact difference.
    pub gap_epoch: Option<ExactEpoch>,
    /// Float observations grouped by satellite for cycle-slip tagging.
    pub observations: Vec<FloatCycleSlipObservation>,
}

/// One tagged float PPP observation returned by cycle-slip prep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatCycleSlipTaggedObservation {
    /// Satellite token copied from the input observation.
    pub satellite_id: String,
    /// Detected `sat#N` segment id, or the input ambiguity id when no tag exists.
    pub ambiguity_id: String,
}

/// One tagged float PPP epoch returned by cycle-slip prep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FloatCycleSlipTaggedEpoch {
    /// Tagged rows sorted lexicographically by satellite token and ambiguity id.
    pub observations: Vec<FloatCycleSlipTaggedObservation>,
}
/// Prepare raw dual-frequency PPP observations for the wide-lane then
/// narrow-lane fixed ambiguity path.
pub fn prepare_widelane_fixed_epochs(
    epochs: &[DualFrequencyEpoch],
    wide_lane: WideLanePrepOptions,
    cycle_slip_policy: CycleSlipPolicy,
    cycle_slip_options: CycleSlipOptions,
) -> Result<WideLanePrepResult, WideLanePrepError> {
    let (prepared_dual_epochs, wide_lane_cycles, dropped_sats, split_arcs) =
        wide_lane_ambiguities(epochs, wide_lane, cycle_slip_policy, cycle_slip_options)?;
    let filtered_dual_epochs =
        filter_dual_epochs_by_wide_lanes(&prepared_dual_epochs, &wide_lane_cycles);
    let (if_epochs, wavelengths_m, offsets_m) =
        ionosphere_free_narrow_lane_epochs(&filtered_dual_epochs, &wide_lane_cycles)?;
    Ok(WideLanePrepResult {
        epochs: if_epochs,
        wavelengths_m,
        offsets_m,
        wide_lane_cycles,
        dropped_sats,
        split_arcs,
    })
}
/// Rewrite float PPP ambiguity ids at detected dual-frequency cycle slips.
/// An arc that the detector cannot evaluate retains its original ids.
/// Use [`try_split_float_cycle_slip_epochs`] to receive the detector error.
pub fn split_float_cycle_slip_epochs(
    epochs: &[FloatCycleSlipEpoch],
    cycle_slip_options: CycleSlipOptions,
) -> Vec<FloatCycleSlipTaggedEpoch> {
    let tags = float_cycle_slip_tags(epochs, cycle_slip_options)
        .filter_map(Result::ok)
        .flatten()
        .collect();
    tagged_float_epochs(epochs, &tags)
}

/// Rewrite float PPP ambiguity ids, returning the first carrier arc error.
pub fn try_split_float_cycle_slip_epochs(
    epochs: &[FloatCycleSlipEpoch],
    cycle_slip_options: CycleSlipOptions,
) -> Result<Vec<FloatCycleSlipTaggedEpoch>, CarrierPhaseError> {
    let mut tags = FloatTags::new();
    for arc in float_cycle_slip_tags(epochs, cycle_slip_options) {
        tags.extend(arc?);
    }
    Ok(tagged_float_epochs(epochs, &tags))
}

type FloatTags = BTreeMap<(usize, String), AmbiguityId>;

fn tagged_float_epochs(
    epochs: &[FloatCycleSlipEpoch],
    tags: &FloatTags,
) -> Vec<FloatCycleSlipTaggedEpoch> {
    epochs
        .iter()
        .enumerate()
        .map(|(epoch_index, epoch)| {
            let mut observations = epoch
                .observations
                .iter()
                .map(|obs| {
                    let ambiguity_id = tags
                        .get(&(epoch_index, obs.satellite_id.clone()))
                        .map_or_else(|| obs.ambiguity_id.clone(), |id| id.as_str().to_string());
                    FloatCycleSlipTaggedObservation {
                        satellite_id: obs.satellite_id.clone(),
                        ambiguity_id,
                    }
                })
                .collect::<Vec<_>>();
            observations.sort_by(|a, b| {
                (a.satellite_id.as_str(), a.ambiguity_id.as_str())
                    .cmp(&(b.satellite_id.as_str(), b.ambiguity_id.as_str()))
            });
            FloatCycleSlipTaggedEpoch { observations }
        })
        .collect()
}
#[derive(Clone, Copy)]
struct DualArcSample<'a> {
    epoch_index: usize,
    gap_time_s: Option<f64>,
    gap_epoch: Option<ExactEpoch>,
    observation: &'a DualFrequencyObservation,
}

#[derive(Clone)]
struct PreparedDualFrequencyEpoch {
    epoch_index: usize,
    observations: Vec<DualFrequencyObservation>,
}

struct DualSlipEvent {
    epoch_index: usize,
    reasons: Vec<SlipReason>,
}

#[derive(Clone)]
struct PendingGfMwSlip {
    epoch_index: usize,
    reasons: Vec<SlipReason>,
    reference: SlipReference,
}

#[derive(Clone, Copy)]
struct SlipReference {
    gf_m: Option<f64>,
    mw_m: Option<f64>,
    f1_hz: Option<f64>,
    f2_hz: Option<f64>,
}

type WideLanePrepPieces = (
    Vec<PreparedDualFrequencyEpoch>,
    BTreeMap<String, i64>,
    Vec<String>,
    Vec<PppSplitArc>,
);

type TaggedWideLaneArc = (
    Vec<(usize, DualFrequencyObservation)>,
    BTreeMap<String, i64>,
    Option<PppSplitArc>,
);

type WideLaneArcPrepared = (
    Vec<(usize, DualFrequencyObservation)>,
    BTreeMap<String, i64>,
    Vec<String>,
    Vec<PppSplitArc>,
);

fn wide_lane_ambiguities(
    epochs: &[DualFrequencyEpoch],
    wide_lane: WideLanePrepOptions,
    cycle_slip_policy: CycleSlipPolicy,
    cycle_slip_options: CycleSlipOptions,
) -> Result<WideLanePrepPieces, WideLanePrepError> {
    let mut arcs = BTreeMap::<String, Vec<DualArcSample<'_>>>::new();
    for (epoch_index, epoch) in epochs.iter().enumerate() {
        for observation in &epoch.observations {
            arcs.entry(observation.satellite_id.clone())
                .or_default()
                .push(DualArcSample {
                    epoch_index,
                    gap_time_s: epoch.gap_time_s,
                    gap_epoch: epoch.gap_epoch,
                    observation,
                });
        }
    }

    let mut entries = Vec::new();
    let mut cycles = BTreeMap::new();
    let mut dropped = Vec::new();
    let mut split_arcs = Vec::new();
    for (satellite_id, mut arc) in arcs {
        arc.sort_by_key(|sample| sample.epoch_index);
        let (arc_entries, arc_cycles, arc_dropped, arc_splits) = prepare_wide_lane_arc(
            &satellite_id,
            &arc,
            wide_lane,
            cycle_slip_policy,
            cycle_slip_options,
        )?;
        entries.extend(arc_entries);
        cycles.extend(arc_cycles);
        dropped.extend(arc_dropped);
        split_arcs.extend(arc_splits);
    }

    dropped.sort();
    dropped.dedup();
    split_arcs.sort_by(|a, b| {
        (a.satellite_id.as_str(), a.ambiguity_id.as_str())
            .cmp(&(b.satellite_id.as_str(), b.ambiguity_id.as_str()))
    });

    Ok((
        dual_epochs_from_entries(entries),
        cycles,
        dropped,
        split_arcs,
    ))
}

fn prepare_wide_lane_arc(
    satellite_id: &str,
    arc: &[DualArcSample<'_>],
    wide_lane: WideLanePrepOptions,
    cycle_slip_policy: CycleSlipPolicy,
    cycle_slip_options: CycleSlipOptions,
) -> Result<WideLaneArcPrepared, WideLanePrepError> {
    let slips = cycle_slips_for_dual_arc(arc, cycle_slip_options).map_err(|reason| {
        WideLanePrepError::WideLaneFailed {
            ambiguity_id: satellite_id.to_string(),
            reason,
        }
    })?;
    match cycle_slip_policy {
        CycleSlipPolicy::SplitArc if !slips.is_empty() => {
            prepare_split_wide_lane_arc(satellite_id, arc, wide_lane, &slips)
        }
        _ if slips.is_empty() => {
            // An unslipped arc's ambiguity id is the bare satellite token.
            let arc_id = AmbiguityId::new(satellite_id);
            estimate_tagged_wide_lane_arc(&arc_id, &arc_id, arc, wide_lane, None).map(
                |(entries, cycles, split_arc)| {
                    (entries, cycles, Vec::new(), split_arc.into_iter().collect())
                },
            )
        }
        CycleSlipPolicy::DropSatellite => Ok((
            Vec::new(),
            BTreeMap::new(),
            vec![satellite_id.to_string()],
            Vec::new(),
        )),
        CycleSlipPolicy::Error | CycleSlipPolicy::SplitArc => {
            let slip = &slips[0];
            Err(WideLanePrepError::CycleSlipDetected {
                satellite_id: satellite_id.to_string(),
                epoch_index: slip.epoch_index,
                reasons: slip.reasons.clone(),
            })
        }
    }
}

fn prepare_split_wide_lane_arc(
    satellite_id: &str,
    arc: &[DualArcSample<'_>],
    wide_lane: WideLanePrepOptions,
    slips: &[DualSlipEvent],
) -> Result<WideLaneArcPrepared, WideLanePrepError> {
    let slip_epochs = slips
        .iter()
        .map(|slip| slip.epoch_index)
        .collect::<BTreeSet<_>>();
    let segments = split_dual_arc(arc, &slip_epochs);
    let mut entries = Vec::new();
    let mut cycles = BTreeMap::new();
    let dropped = Vec::new();
    let mut split_arcs = Vec::new();

    for (segment_idx, segment) in segments {
        if segment.len() < wide_lane.min_epochs {
            continue;
        }
        let ambiguity_id = split_ambiguity_id(satellite_id, segment_idx);
        let split_arc = split_arc_metadata(satellite_id, &ambiguity_id, &segment);
        let (arc_entries, arc_cycles, arc_split) = estimate_tagged_wide_lane_arc(
            &ambiguity_id,
            &ambiguity_id,
            &segment,
            wide_lane,
            Some(split_arc),
        )?;
        entries.extend(arc_entries);
        cycles.extend(arc_cycles);
        split_arcs.extend(arc_split);
    }

    if cycles.is_empty() {
        Ok((
            Vec::new(),
            BTreeMap::new(),
            vec![satellite_id.to_string()],
            split_arcs,
        ))
    } else {
        Ok((entries, cycles, dropped, split_arcs))
    }
}

fn estimate_tagged_wide_lane_arc(
    error_id: &AmbiguityId,
    ambiguity_id: &AmbiguityId,
    arc: &[DualArcSample<'_>],
    wide_lane: WideLanePrepOptions,
    split_arc: Option<PppSplitArc>,
) -> Result<TaggedWideLaneArc, WideLanePrepError> {
    let fixed = estimate_wide_lane_integer(error_id, arc, wide_lane)?;
    let entries = arc
        .iter()
        .map(|sample| {
            let mut observation = sample.observation.clone();
            observation.ambiguity_id = ambiguity_id.to_string();
            (sample.epoch_index, observation)
        })
        .collect();
    Ok((
        entries,
        BTreeMap::from([(ambiguity_id.to_string(), fixed)]),
        split_arc,
    ))
}

fn estimate_wide_lane_integer(
    ambiguity_id: &AmbiguityId,
    arc: &[DualArcSample<'_>],
    wide_lane: WideLanePrepOptions,
) -> Result<i64, WideLanePrepError> {
    let mut cycles = Vec::with_capacity(arc.len());
    for sample in arc {
        let value = wide_lane_cycles(sample.observation).map_err(|reason| {
            WideLanePrepError::WideLaneFailed {
                ambiguity_id: ambiguity_id.to_string(),
                reason,
            }
        })?;
        cycles.push(value);
    }

    ambiguity::estimate_wide_lane_integer(&cycles, wide_lane.min_epochs, wide_lane.tolerance_cycles)
        .map_err(|err| match err {
            ambiguity::WideLaneEstimateError::TooFewEpochs { count, minimum } => {
                WideLanePrepError::TooFewWideLaneEpochs {
                    ambiguity_id: ambiguity_id.to_string(),
                    count,
                    minimum,
                }
            }
            ambiguity::WideLaneEstimateError::NotInteger {
                mean_cycles,
                fixed_cycles,
            } => WideLanePrepError::WideLaneNotInteger {
                ambiguity_id: ambiguity_id.to_string(),
                mean_cycles,
                fixed_cycles,
            },
        })
}

fn wide_lane_cycles(observation: &DualFrequencyObservation) -> Result<f64, CarrierPhaseError> {
    crate::carrier_phase::wide_lane_cycles(
        observation.phi1_cyc,
        observation.phi2_cyc,
        observation.p1_m,
        observation.p2_m,
        observation.f1_hz,
        observation.f2_hz,
    )
}

fn cycle_slips_for_dual_arc<'a>(
    arc: &'a [DualArcSample<'a>],
    options: CycleSlipOptions,
) -> Result<Vec<DualSlipEvent>, CarrierPhaseError> {
    let arc_epochs = arc
        .iter()
        .map(|sample| {
            (
                sample.epoch_index,
                dual_arc_epoch(sample.observation, sample.gap_time_s, sample.gap_epoch),
            )
        })
        .collect::<Vec<_>>();
    ppp_cycle_slip_events(&arc_epochs, options)
}

fn ppp_cycle_slip_events(
    arc: &[(usize, ArcEpoch)],
    options: CycleSlipOptions,
) -> Result<Vec<DualSlipEvent>, CarrierPhaseError> {
    let arc_epochs = arc.iter().map(|(_, epoch)| *epoch).collect::<Vec<_>>();
    let results = detect_cycle_slips(&arc_epochs, options)?;
    let mut events = Vec::new();
    let mut reference = None;
    let mut pending = None;

    for ((epoch_index, epoch), result) in arc.iter().zip(results) {
        if !ppp_slip_reference_usable(&result) {
            continue;
        }

        if let Some(candidate) = pending.take() {
            let immediate = immediate_split_reasons(&result.reasons);
            if !immediate.is_empty() {
                events.push(DualSlipEvent {
                    epoch_index: *epoch_index,
                    reasons: result.reasons.clone(),
                });
                reference = Some(SlipReference::from_result(&result, epoch));
                continue;
            }
            if confirms_gf_mw_slip(&candidate, &result, epoch, options) {
                events.push(DualSlipEvent {
                    epoch_index: candidate.epoch_index,
                    reasons: candidate.reasons,
                });
                reference = Some(SlipReference::from_result(&result, epoch));
                continue;
            }
            reference = Some(SlipReference::from_result(&result, epoch));
            continue;
        }

        let immediate = immediate_split_reasons(&result.reasons);
        if !immediate.is_empty() {
            events.push(DualSlipEvent {
                epoch_index: *epoch_index,
                reasons: result.reasons.clone(),
            });
            reference = Some(SlipReference::from_result(&result, epoch));
            continue;
        }

        let gf_mw = gf_mw_reasons(&result.reasons);
        if !gf_mw.is_empty() {
            if let Some(reference) = reference {
                pending = Some(PendingGfMwSlip {
                    epoch_index: *epoch_index,
                    reasons: gf_mw,
                    reference,
                });
            } else {
                reference = Some(SlipReference::from_result(&result, epoch));
            }
            continue;
        }

        reference = Some(SlipReference::from_result(&result, epoch));
    }

    if let Some(candidate) = pending {
        events.push(DualSlipEvent {
            epoch_index: candidate.epoch_index,
            reasons: candidate.reasons,
        });
    }

    Ok(events)
}

fn ppp_slip_reference_usable(result: &SlipResult) -> bool {
    !result.skipped && (result.gf_m.is_some() || result.mw_m.is_some())
}

fn immediate_split_reasons(reasons: &[SlipReason]) -> Vec<SlipReason> {
    reasons
        .iter()
        .copied()
        .filter(|reason| matches!(reason, SlipReason::Lli | SlipReason::DataGap))
        .collect()
}

fn gf_mw_reasons(reasons: &[SlipReason]) -> Vec<SlipReason> {
    reasons
        .iter()
        .copied()
        .filter(|reason| {
            matches!(
                reason,
                SlipReason::GeometryFree | SlipReason::MelbourneWubbena
            )
        })
        .collect()
}

fn confirms_gf_mw_slip(
    pending: &PendingGfMwSlip,
    result: &SlipResult,
    epoch: &ArcEpoch,
    options: CycleSlipOptions,
) -> bool {
    pending.reasons.iter().any(|reason| match reason {
        SlipReason::GeometryFree => {
            geometry_free_crosses(result.gf_m, pending.reference.gf_m, options.gf_threshold_m)
        }
        SlipReason::MelbourneWubbena => melbourne_wubbena_crosses(
            result.mw_m,
            pending.reference.mw_m,
            epoch
                .f1_hz
                .or(pending.reference.f1_hz)
                .zip(epoch.f2_hz.or(pending.reference.f2_hz)),
            options.mw_threshold_cycles,
        ),
        SlipReason::Lli | SlipReason::DataGap => false,
    })
}

fn geometry_free_crosses(
    current_m: Option<f64>,
    reference_m: Option<f64>,
    threshold_m: f64,
) -> bool {
    match (current_m, reference_m) {
        (Some(current_m), Some(reference_m)) => (current_m - reference_m).abs() > threshold_m,
        _ => false,
    }
}

fn melbourne_wubbena_crosses(
    current_m: Option<f64>,
    reference_m: Option<f64>,
    frequencies_hz: Option<(f64, f64)>,
    threshold_cycles: f64,
) -> bool {
    let (Some(current_m), Some(reference_m), Some((f1_hz, f2_hz))) =
        (current_m, reference_m, frequencies_hz)
    else {
        return false;
    };
    let Ok(lambda_wl) = wide_lane_wavelength(f1_hz, f2_hz) else {
        return false;
    };
    mw_step_exceeds(current_m, reference_m, lambda_wl, threshold_cycles)
}

impl SlipReference {
    fn from_result(result: &SlipResult, epoch: &ArcEpoch) -> Self {
        Self {
            gf_m: result.gf_m,
            mw_m: result.mw_m,
            f1_hz: epoch.f1_hz,
            f2_hz: epoch.f2_hz,
        }
    }
}

#[cfg(test)]
#[test]
fn ppp_mw_confirmation_survives_an_overflowing_meter_step() {
    #[allow(clippy::disallowed_methods)] // literal exponent
    let k = 2.0_f64.powi(1023);
    let frequencies = Some((crate::constants::C_M_S / 2.0, f64::MIN_POSITIVE));
    assert!(!melbourne_wubbena_crosses(
        Some(k),
        Some(-k),
        frequencies,
        k
    ));
    assert!(melbourne_wubbena_crosses(
        Some(k),
        Some(-k),
        frequencies,
        k.next_down(),
    ));
}

fn dual_arc_epoch(
    observation: &DualFrequencyObservation,
    gap_time_s: Option<f64>,
    gap_epoch: Option<ExactEpoch>,
) -> ArcEpoch {
    ArcEpoch {
        phi1_cycles: Some(observation.phi1_cyc),
        phi2_cycles: Some(observation.phi2_cyc),
        p1_m: Some(observation.p1_m),
        p2_m: Some(observation.p2_m),
        lli1: observation.lli1,
        lli2: observation.lli2,
        f1_hz: Some(observation.f1_hz),
        f2_hz: Some(observation.f2_hz),
        gap_time_s,
        gap_epoch,
    }
}

fn split_dual_arc<'a>(
    arc: &'a [DualArcSample<'a>],
    slip_epochs: &BTreeSet<usize>,
) -> Vec<(usize, Vec<DualArcSample<'a>>)> {
    let mut segments = Vec::new();
    let mut current = Vec::new();
    let mut current_idx = 1;
    for sample in arc {
        if slip_epochs.contains(&sample.epoch_index) {
            if !current.is_empty() {
                segments.push((current_idx, current));
            }
            current = vec![*sample];
            current_idx += 1;
        } else {
            current.push(*sample);
        }
    }
    if !current.is_empty() {
        segments.push((current_idx, current));
    }
    segments
}

fn split_ambiguity_id(satellite_id: &str, segment_idx: usize) -> AmbiguityId {
    AmbiguityId::new(format!("{satellite_id}#{segment_idx}"))
}

fn split_arc_metadata(
    satellite_id: &str,
    ambiguity_id: &AmbiguityId,
    segment: &[DualArcSample<'_>],
) -> PppSplitArc {
    PppSplitArc {
        satellite_id: satellite_id.to_string(),
        ambiguity_id: ambiguity_id.to_string(),
        start_epoch_index: segment.first().map(|s| s.epoch_index).unwrap_or(0),
        end_epoch_index: segment.last().map(|s| s.epoch_index).unwrap_or(0),
        n_epochs: segment.len(),
    }
}

fn dual_epochs_from_entries(
    entries: Vec<(usize, DualFrequencyObservation)>,
) -> Vec<PreparedDualFrequencyEpoch> {
    let mut by_epoch = BTreeMap::<usize, Vec<DualFrequencyObservation>>::new();
    for (epoch_index, observation) in entries {
        by_epoch.entry(epoch_index).or_default().push(observation);
    }
    by_epoch
        .into_iter()
        .map(|(epoch_index, mut observations)| {
            observations.sort_by(|a, b| {
                (a.satellite_id.as_str(), a.ambiguity_id.as_str())
                    .cmp(&(b.satellite_id.as_str(), b.ambiguity_id.as_str()))
            });
            PreparedDualFrequencyEpoch {
                epoch_index,
                observations,
            }
        })
        .collect()
}

fn filter_dual_epochs_by_wide_lanes(
    dual_epochs: &[PreparedDualFrequencyEpoch],
    wide_lane_cycles: &BTreeMap<String, i64>,
) -> Vec<PreparedDualFrequencyEpoch> {
    let keep = wide_lane_cycles.keys().cloned().collect::<BTreeSet<_>>();
    dual_epochs
        .iter()
        .filter_map(|epoch| {
            let observations = epoch
                .observations
                .iter()
                .filter(|observation| keep.contains(&observation.ambiguity_id))
                .cloned()
                .collect::<Vec<_>>();
            if observations.is_empty() {
                None
            } else {
                Some(PreparedDualFrequencyEpoch {
                    epoch_index: epoch.epoch_index,
                    observations,
                })
            }
        })
        .collect()
}

type IonosphereFreeNarrowLane = (
    Vec<PreparedFloatEpoch>,
    BTreeMap<String, f64>,
    BTreeMap<String, f64>,
);

fn ionosphere_free_narrow_lane_epochs(
    dual_epochs: &[PreparedDualFrequencyEpoch],
    wide_lane_cycles: &BTreeMap<String, i64>,
) -> Result<IonosphereFreeNarrowLane, WideLanePrepError> {
    let params = narrow_lane_params(dual_epochs, wide_lane_cycles)?;
    let if_epochs = ionosphere_free_epochs(dual_epochs)?;
    let wavelengths_m = params
        .iter()
        .map(|(id, params)| (id.as_str().to_string(), params.wavelength_m))
        .collect();
    let offsets_m = params
        .iter()
        .map(|(id, params)| (id.as_str().to_string(), params.offset_m))
        .collect();
    Ok((if_epochs, wavelengths_m, offsets_m))
}

fn narrow_lane_params(
    dual_epochs: &[PreparedDualFrequencyEpoch],
    wide_lane_cycles: &BTreeMap<String, i64>,
) -> Result<BTreeMap<AmbiguityId, NarrowLaneParams>, WideLanePrepError> {
    let mut out = BTreeMap::new();
    for observation in dual_epochs.iter().flat_map(|epoch| &epoch.observations) {
        let ambiguity_id = AmbiguityId::new(observation.ambiguity_id.as_str());
        let wide_lane = wide_lane_cycles
            .get(ambiguity_id.as_str())
            .copied()
            .ok_or_else(|| {
                WideLanePrepError::MissingWideLaneAmbiguity(ambiguity_id.as_str().to_string())
            })?;
        let params = narrow_lane_param(observation.f1_hz, observation.f2_hz, wide_lane as f64)?;
        if let Some(prev) = out.get(&ambiguity_id) {
            ensure_consistent_narrow_lane_params(&ambiguity_id, params, *prev)?;
        } else {
            out.insert(ambiguity_id, params);
        }
    }
    Ok(out)
}

fn narrow_lane_param(
    f1_hz: f64,
    f2_hz: f64,
    wide_lane_cycles: f64,
) -> Result<NarrowLaneParams, WideLanePrepError> {
    ambiguity::narrow_lane_params(f1_hz, f2_hz, wide_lane_cycles).map_err(|reason| {
        WideLanePrepError::IonosphereFreeFailed {
            satellite_id: String::new(),
            reason,
        }
    })
}

fn ensure_consistent_narrow_lane_params(
    ambiguity_id: &AmbiguityId,
    params: NarrowLaneParams,
    prev: NarrowLaneParams,
) -> Result<(), WideLanePrepError> {
    if ambiguity::frequencies_match(params.f1_hz, prev.f1_hz)
        && ambiguity::frequencies_match(params.f2_hz, prev.f2_hz)
    {
        Ok(())
    } else {
        Err(WideLanePrepError::InconsistentFrequencies(
            ambiguity_id.to_string(),
        ))
    }
}

fn ionosphere_free_epochs(
    dual_epochs: &[PreparedDualFrequencyEpoch],
) -> Result<Vec<PreparedFloatEpoch>, WideLanePrepError> {
    dual_epochs
        .iter()
        .map(|epoch| {
            Ok(PreparedFloatEpoch {
                epoch_index: epoch.epoch_index,
                observations: ionosphere_free_observations(&epoch.observations)?,
            })
        })
        .collect()
}

fn ionosphere_free_observations(
    observations: &[DualFrequencyObservation],
) -> Result<Vec<PreparedFloatObservation>, WideLanePrepError> {
    observations
        .iter()
        .map(|observation| {
            let code_m = combinations::ionosphere_free(
                observation.p1_m,
                observation.p2_m,
                observation.f1_hz,
                observation.f2_hz,
            )
            .map_err(|reason| WideLanePrepError::IonosphereFreeFailed {
                satellite_id: observation.satellite_id.clone(),
                reason,
            })?;
            let phase_m = combinations::ionosphere_free_phase_cycles(
                observation.phi1_cyc,
                observation.phi2_cyc,
                observation.f1_hz,
                observation.f2_hz,
            )
            .map_err(|reason| WideLanePrepError::IonosphereFreeFailed {
                satellite_id: observation.satellite_id.clone(),
                reason,
            })?;
            Ok(PreparedFloatObservation {
                satellite_id: observation.satellite_id.clone(),
                ambiguity_id: observation.ambiguity_id.clone(),
                code_m,
                phase_m,
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
struct FloatSlipSample<'a> {
    epoch_index: usize,
    gap_time_s: Option<f64>,
    gap_epoch: Option<ExactEpoch>,
    observation: &'a FloatCycleSlipObservation,
}

fn float_cycle_slip_tags(
    epochs: &[FloatCycleSlipEpoch],
    options: CycleSlipOptions,
) -> impl Iterator<Item = Result<FloatTags, CarrierPhaseError>> + '_ {
    let mut arcs = BTreeMap::<String, Vec<FloatSlipSample<'_>>>::new();
    for (epoch_index, epoch) in epochs.iter().enumerate() {
        for observation in &epoch.observations {
            arcs.entry(observation.satellite_id.clone())
                .or_default()
                .push(FloatSlipSample {
                    epoch_index,
                    gap_time_s: epoch.gap_time_s,
                    gap_epoch: epoch.gap_epoch,
                    observation,
                });
        }
    }

    arcs.into_iter().map(move |(satellite_id, mut arc)| {
        arc.sort_by_key(|sample| sample.epoch_index);
        float_arc_tags(&satellite_id, &arc, options)
    })
}

fn float_arc_tags(
    satellite_id: &str,
    arc: &[FloatSlipSample<'_>],
    options: CycleSlipOptions,
) -> Result<FloatTags, CarrierPhaseError> {
    let carrier_phase_samples = float_carrier_phase_arc(arc);
    if carrier_phase_samples.is_empty() {
        return Ok(BTreeMap::new());
    }
    let slip_epochs = ppp_cycle_slip_events(&carrier_phase_samples, options)?
        .into_iter()
        .map(|event| event.epoch_index)
        .collect::<BTreeSet<_>>();
    if slip_epochs.is_empty() {
        return Ok(BTreeMap::new());
    }

    let mut out = BTreeMap::new();
    for (segment_idx, segment) in split_float_arc(arc, &slip_epochs) {
        let ambiguity_id = split_ambiguity_id(satellite_id, segment_idx);
        for sample in segment {
            out.insert(
                (sample.epoch_index, satellite_id.to_string()),
                ambiguity_id.clone(),
            );
        }
    }
    Ok(out)
}

fn float_carrier_phase_arc(arc: &[FloatSlipSample<'_>]) -> Vec<(usize, ArcEpoch)> {
    arc.iter()
        .filter_map(|sample| {
            let raw = sample.observation.raw.as_ref()?;
            Some((
                sample.epoch_index,
                dual_arc_epoch(raw, sample.gap_time_s, sample.gap_epoch),
            ))
        })
        .collect()
}

fn split_float_arc<'a>(
    arc: &'a [FloatSlipSample<'a>],
    slip_epochs: &BTreeSet<usize>,
) -> Vec<(usize, Vec<FloatSlipSample<'a>>)> {
    let mut segments = Vec::new();
    let mut current = Vec::new();
    let mut current_idx = 1;
    for sample in arc {
        if slip_epochs.contains(&sample.epoch_index) {
            if !current.is_empty() {
                segments.push((current_idx, current));
            }
            current = vec![*sample];
            current_idx += 1;
        } else {
            current.push(*sample);
        }
    }
    if !current.is_empty() {
        segments.push((current_idx, current));
    }
    segments
}
