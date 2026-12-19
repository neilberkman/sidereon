//! Outages, maneuvers and clock steps from broadcast navigation records.

use std::collections::BTreeMap;

use crate::astro::time::model::TimeScale;
use crate::broadcast::time_from_reference_delta_s;
use crate::constants::{GPST_MINUS_BDT_S, SECONDS_PER_HOUR};
use crate::ephemeris::BroadcastEphemeris;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::rinex_nav::{
    keplerian_health_excluded, keplerian_max_dtoe_s, keplerian_record_state, toe_native_j2000_s,
    week_tow_native_j2000_s, BroadcastRecord, NavMessage,
};

use super::orbit::positive;
use super::{
    EventEvidence, SatelliteEvent, SatelliteEventError, SatelliteEventKind, SatelliteEventReport,
    SatelliteSelection, SatelliteTimeline, UntestedInterval, UntestedReason,
};

/// Bound on the separation of two consecutive healthy data sets at one epoch,
/// meters. See [`BroadcastEventOptions::orbit_step_bound_m`].
const DEFAULT_ORBIT_STEP_BOUND_M: f64 = 300.0;

/// Bound on the difference of two consecutive healthy clock polynomials at one
/// epoch, seconds. See [`BroadcastEventOptions::clock_step_bound_s`].
const DEFAULT_CLOCK_STEP_BOUND_S: f64 = 1.0e-6;

/// How far beyond the age limit of a data set two data sets are compared,
/// seconds. See [`BroadcastEventOptions::max_extrapolation_s`].
const DEFAULT_MAX_EXTRAPOLATION_S: f64 = SECONDS_PER_HOUR;

/// A transmission time RINEX states as not known is `.9999E+09`.
const TRANSMISSION_TIME_UNKNOWN_S: f64 = 0.9e9;

/// Options of [`broadcast_events`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BroadcastEventOptions {
    /// Satellites examined. Default all.
    pub satellites: SatelliteSelection,
    /// Bound on the separation of two consecutive healthy data sets evaluated
    /// at one epoch, meters.
    ///
    /// Default 300 m, the largest standard deviation RTKLIB accepts for a
    /// broadcast position (`MAX_VAR_EPH` is 300² m²): two data sets a
    /// positioning solve would both use do not differ by more.
    ///
    /// Measured on the DLR broadcast file of 2020-06-24, consecutive healthy
    /// data sets of the satellites with no event that day are at most 3.9 m
    /// apart for GPS, 1.9 m for Galileo, 1.3 m for QZSS, 84 m for NavIC and
    /// 275 m for BeiDou (a geostationary satellite), and two GPS data sets
    /// compared three hours from each `toe` are at most 41 m apart. The two
    /// maneuvers the test products hold separate the bracketing data sets by
    /// 985 m (GPS G03 on 2024-01-05, 0.2 m/s) and 760 m (BeiDou C03 on
    /// 2020-06-24, 0.13 m/s). The module tests pin these figures. A smaller
    /// change shows as an outage without a step when it stays inside the
    /// bound, and a bound nearer the BeiDou figure would split an arc where
    /// nothing happened, which shortens a fit where a missed step corrupts
    /// one.
    pub orbit_step_bound_m: f64,
    /// Bound on the difference of two consecutive healthy clock polynomials
    /// evaluated at one epoch, seconds.
    ///
    /// Default 1 microsecond: 300 m of range, the orbit bound at the speed of
    /// light. On the same file, consecutive healthy clock polynomials differ
    /// by at most 9.9 ns for GPS, 1.0 ns for Galileo, 2.0 ns for QZSS, 274 ns
    /// for NavIC and 242 ns for BeiDou, which the module tests pin. A clock
    /// reset moves the clock by microseconds or more.
    pub clock_step_bound_s: f64,
    /// How far beyond the age limit of a data set the comparison epoch may
    /// lie, seconds.
    ///
    /// Two data sets are compared midway between their reference epochs. That
    /// epoch is within reach when its distance from each `toe` is at most the
    /// age RTKLIB `seleph` serves the system's data sets to (GPS, QZSS and
    /// NavIC 7201 s, Galileo 14400 s, BeiDou 21601 s) plus this value. Default
    /// one hour. The healthy data sets on either side of a GPS maneuver outage
    /// have reference epochs about six hours apart (08:00 and 13:59:44 for G03
    /// on 2024-01-05), which puts the midpoint three hours from each, one hour
    /// past the limit; two data sets of an unperturbed GPS satellite are at
    /// most 41 m apart there. An hour farther out they are up to 127 m apart,
    /// too near the bound to tell a step from the curve fit, and such a pair
    /// is listed in [`SatelliteTimeline::untested`].
    pub max_extrapolation_s: f64,
}

impl Default for BroadcastEventOptions {
    fn default() -> Self {
        Self {
            satellites: SatelliteSelection::All,
            orbit_step_bound_m: DEFAULT_ORBIT_STEP_BOUND_M,
            clock_step_bound_s: DEFAULT_CLOCK_STEP_BOUND_S,
            max_extrapolation_s: DEFAULT_MAX_EXTRAPOLATION_S,
        }
    }
}

impl BroadcastEventOptions {
    pub(super) fn validate(&self) -> Result<(), SatelliteEventError> {
        positive("orbit_step_bound_m", self.orbit_step_bound_m)?;
        positive("clock_step_bound_s", self.clock_step_bound_s)?;
        if !(self.max_extrapolation_s.is_finite() && self.max_extrapolation_s >= 0.0) {
            return Err(SatelliteEventError::InvalidOption {
                field: "max_extrapolation_s",
                reason: "not a finite number at least zero",
            });
        }
        Ok(())
    }
}

/// One data set with its epochs on the GPS-time axis.
#[derive(Debug, Clone, Copy)]
pub(super) struct Transmitted<'a> {
    pub(super) record: &'a BroadcastRecord,
    /// When the data set was on the air, seconds since J2000, GPS time.
    pub(super) transmitted_s: f64,
    /// `toe`, seconds since J2000, GPS time.
    pub(super) toe_s: f64,
    /// Whether RTKLIB `satexclude` accepts the health word.
    pub(super) healthy: bool,
}

/// Seconds a record's own time scale is behind GPS time.
fn scale_offset_s(record: &BroadcastRecord) -> f64 {
    if record.toe.system == TimeScale::Bdt {
        GPST_MINUS_BDT_S
    } else {
        0.0
    }
}

/// When a data set was on the air: its stated transmission time, read in the
/// week that places it within half a week of `toc` as RTKLIB `adjweek` reads
/// it. A record that states none, or one later than the data set is served,
/// takes the start of its curve-fit interval, where IS-GPS-200 20.3.4.4 puts
/// the start of transmission, or `toe` when it states no fit interval.
fn transmitted_gpst_j2000_s(record: &BroadcastRecord, toe_s: f64) -> f64 {
    let fallback_s = toe_s - record.fit_interval_s.map_or(0.0, |fit_s| fit_s / 2.0);
    let Some(stated_sow) = record
        .transmission_time_sow()
        .filter(|sow| sow.is_finite() && sow.abs() < TRANSMISSION_TIME_UNKNOWN_S)
    else {
        return fallback_s;
    };
    let transmitted_s = week_tow_native_j2000_s(record.toc)
        + time_from_reference_delta_s(stated_sow - record.toc.tow_s)
        + scale_offset_s(record);
    if transmitted_s.is_finite()
        && transmitted_s <= toe_s + keplerian_max_dtoe_s(record.satellite_id.system)
    {
        transmitted_s
    } else {
        fallback_s
    }
}

/// Order in which a satellite's navigation messages are taken: the messages
/// the store uses for single-frequency positioning first.
const fn message_rank(message: NavMessage) -> u8 {
    match message {
        NavMessage::GpsLnav
        | NavMessage::QzssLnav
        | NavMessage::GalileoInav
        | NavMessage::BeidouD1
        | NavMessage::BeidouD2
        | NavMessage::NavicLnav => 0,
        NavMessage::GalileoUnclassified => 1,
        NavMessage::GpsCnav | NavMessage::QzssCnav => 2,
        NavMessage::GpsCnav2 | NavMessage::QzssCnav2 => 3,
        NavMessage::GalileoFnav => 4,
    }
}

/// The data sets of one satellite in transmission order.
///
/// One navigation message is examined per satellite, the first it has records
/// of in [`message_rank`] order, since each message carries its own health
/// word. A data set stated more than once is kept at its earliest
/// transmission. Two records are one data set when their reference epochs,
/// elements, clock polynomials and health words are equal; the issue of data
/// does not decide it, since a BeiDou age of data repeats from one data set to
/// the next.
pub(super) fn satellite_data_sets(
    broadcast: &BroadcastEphemeris,
    satellite: GnssSatelliteId,
) -> Vec<Transmitted<'_>> {
    let own = || {
        broadcast
            .records()
            .iter()
            .filter(move |record| record.satellite_id == satellite)
    };
    let Some(rank) = own().map(|record| message_rank(record.message)).min() else {
        return Vec::new();
    };
    let mut data_sets: Vec<Transmitted<'_>> = own()
        .filter(|record| message_rank(record.message) == rank)
        .filter_map(|record| {
            let toe_s = toe_native_j2000_s(record) + scale_offset_s(record);
            let transmitted_s = transmitted_gpst_j2000_s(record, toe_s);
            (toe_s.is_finite() && transmitted_s.is_finite()).then_some(Transmitted {
                record,
                transmitted_s,
                toe_s,
                healthy: !keplerian_health_excluded(record),
            })
        })
        .collect();
    data_sets.sort_by(|a, b| {
        a.transmitted_s
            .total_cmp(&b.transmitted_s)
            .then(a.toe_s.total_cmp(&b.toe_s))
    });
    let mut kept: Vec<Transmitted<'_>> = Vec::with_capacity(data_sets.len());
    for data_set in data_sets {
        let repeated = kept.iter().any(|held| {
            held.toe_s == data_set.toe_s
                && held.record.toc == data_set.record.toc
                && held.record.elements == data_set.record.elements
                && held.record.clock == data_set.record.clock
                && held.record.sv_health == data_set.record.sv_health
        });
        if !repeated {
            kept.push(data_set);
        }
    }
    kept
}

/// `toe` less the nearest hour, seconds, for a GPS or QZSS legacy data set
/// whose `toe` is off the hour boundary.
///
/// IS-GPS-200 20.3.4.4 has data sets cut over on hour boundaries except the
/// first of a new upload, and 20.3.4.5 has the control segment give that first
/// data set a `toe` different from the one transmitted before the cutover. In
/// the broadcast message the difference appears as a `toe` a few seconds off
/// the hour.
fn upload_toe_offset_s(record: &BroadcastRecord) -> Option<f64> {
    if !matches!(record.message, NavMessage::GpsLnav | NavMessage::QzssLnav) {
        return None;
    }
    let past_hour_s = record.toe.tow_s.rem_euclid(SECONDS_PER_HOUR);
    let offset_s = if past_hour_s > SECONDS_PER_HOUR / 2.0 {
        past_hour_s - SECONDS_PER_HOUR
    } else {
        past_hour_s
    };
    (offset_s.is_finite() && offset_s != 0.0).then_some(offset_s)
}

/// Two healthy data sets compared at the epoch midway between their `toe`s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DataSetStep {
    /// Separation of the two positions, meters.
    pub(super) separation_m: f64,
    /// Later semi-major axis less the earlier one, meters.
    pub(super) semi_major_axis_step_m: f64,
    /// `n * da / 2`, meters per second.
    pub(super) along_track_delta_v_m_s: f64,
    /// Later clock polynomial less the earlier one, seconds.
    pub(super) clock_step_s: f64,
    /// Distance of the comparison epoch from each `toe`, seconds.
    pub(super) age_s: f64,
}

/// The clock polynomial of `record` at `t_s`, GPS time, without the
/// relativistic term.
fn clock_polynomial_s(record: &BroadcastRecord, t_s: f64) -> f64 {
    let dt = (t_s - scale_offset_s(record)) - week_tow_native_j2000_s(record.toc);
    record.clock.af0 + record.clock.af1 * dt + record.clock.af2 * dt * dt
}

/// Compare two data sets of one satellite, or `None` when the comparison
/// epoch is out of reach of either or a state is not finite.
pub(super) fn data_set_step(
    earlier: &Transmitted<'_>,
    later: &Transmitted<'_>,
    max_extrapolation_s: f64,
) -> Option<DataSetStep> {
    let diff_s = later.toe_s - earlier.toe_s;
    let age_s = if diff_s.is_finite() {
        diff_s.abs() / 2.0
    } else {
        (later.toe_s / 2.0 - earlier.toe_s / 2.0).abs()
    };
    let limit_s = keplerian_max_dtoe_s(earlier.record.satellite_id.system) + max_extrapolation_s;
    if !age_s.is_finite() || age_s > limit_s {
        return None;
    }
    let epoch_s = if diff_s.is_finite() {
        earlier.toe_s + diff_s / 2.0
    } else {
        earlier.toe_s / 2.0 + later.toe_s / 2.0
    };
    if !epoch_s.is_finite() {
        return None;
    }
    let before = keplerian_record_state(earlier.record, epoch_s)?;
    let after = keplerian_record_state(later.record, epoch_s)?;
    let d = [
        after.position_m[0] - before.position_m[0],
        after.position_m[1] - before.position_m[1],
        after.position_m[2] - before.position_m[2],
    ];
    let separation_m = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let a_before = earlier.record.elements.sqrt_a * earlier.record.elements.sqrt_a;
    let a_after = later.record.elements.sqrt_a * later.record.elements.sqrt_a;
    let mean_motion =
        (earlier.record.constants().gm_m3_s2 / (a_before * a_before * a_before)).sqrt();
    let semi_major_axis_step_m = a_after - a_before;
    let step = DataSetStep {
        separation_m,
        semi_major_axis_step_m,
        along_track_delta_v_m_s: mean_motion * semi_major_axis_step_m / 2.0,
        clock_step_s: clock_polynomial_s(later.record, epoch_s)
            - clock_polynomial_s(earlier.record, epoch_s),
        age_s,
    };
    (step.separation_m.is_finite()
        && step.semi_major_axis_step_m.is_finite()
        && step.along_track_delta_v_m_s.is_finite()
        && step.clock_step_s.is_finite()
        && step.age_s.is_finite())
    .then_some(step)
}

/// The timeline of one satellite's data sets together with a parallel mask of
/// data sets rejected as [`UntestedReason::IsolatedDataSet`].
pub(super) struct AnalyzedDataSets {
    pub(super) timeline: SatelliteTimeline,
    pub(super) rejected: Vec<bool>,
    /// Transmission time and index of each healthy data set that ends an event
    /// of the timeline. Data sets can share a transmission time, so the end
    /// epoch of an event alone does not tell the data set that ends it from
    /// those before it.
    pub(super) closings: Vec<(f64, usize)>,
}

/// Snapshot of an accepted healthy data set so it can be retracted cleanly if
/// the next healthy data set agrees with its predecessor.
#[derive(Clone, Copy)]
struct AcceptedHealthy<'a> {
    index: usize,
    data_set: &'a Transmitted<'a>,
    events_before: usize,
    extrapolation_untested: Option<usize>,
    closed_run: Option<(&'a Transmitted<'a>, usize)>,
}

/// The timeline of one satellite's data sets, plus the indices rejected as
/// isolated defective records.
pub(super) fn analyze_data_sets(
    satellite: GnssSatelliteId,
    data_sets: &[Transmitted<'_>],
    options: &BroadcastEventOptions,
) -> Option<AnalyzedDataSets> {
    let (first, last) = (data_sets.first()?, data_sets.last()?);
    let mut events = Vec::new();
    let mut untested = Vec::new();
    let mut rejected = vec![false; data_sets.len()];
    let mut closings: Vec<(f64, usize)> = Vec::new();
    let mut last_healthy: Option<AcceptedHealthy<'_>> = None;
    // The healthy data set before `last_healthy`.
    let mut before_last: Option<AcceptedHealthy<'_>> = None;
    // First record of the current run of unusable data sets, and its length.
    let mut run: Option<(&Transmitted<'_>, usize)> = None;

    let within_bounds = |step: &DataSetStep| {
        step.separation_m <= options.orbit_step_bound_m
            && step.clock_step_s.abs() <= options.clock_step_bound_s
    };
    for (index, data_set) in data_sets.iter().enumerate() {
        if !data_set.healthy {
            run = Some(match run {
                Some((first_unusable, count)) => (first_unusable, count + 1),
                None => (data_set, 1),
            });
            continue;
        }
        // A data set that steps away from the one before it, while the next
        // healthy one agrees with the one before it, is a defective record and
        // not an event: an event persists. The same holds one data set earlier,
        // when this one steps away from the last but agrees with the one before
        // the last.
        let agrees = |earlier: &Transmitted<'_>, later: &Transmitted<'_>| {
            data_set_step(earlier, later, options.max_extrapolation_s)
                .is_some_and(|step| within_bounds(&step))
        };
        let steps_away = last_healthy.is_some_and(|earlier| {
            data_set_step(earlier.data_set, data_set, options.max_extrapolation_s)
                .is_some_and(|step| !within_bounds(&step))
        });
        if steps_away {
            let next = data_sets[index + 1..].iter().find(|next| next.healthy);
            let isolated = |transmitted_s: f64| UntestedInterval {
                start_j2000_s: transmitted_s,
                end_j2000_s: transmitted_s,
                reason: UntestedReason::IsolatedDataSet,
            };
            if let (Some(earlier), Some(next)) = (last_healthy, next) {
                if agrees(earlier.data_set, next) {
                    rejected[index] = true;
                    untested.push(isolated(data_set.transmitted_s));
                    continue;
                }
            }
            if let (Some(defective), Some(earlier)) = (last_healthy, before_last) {
                if agrees(earlier.data_set, data_set) {
                    rejected[defective.index] = true;
                    events.truncate(defective.events_before);
                    closings.retain(|&(_, closing)| closing != defective.index);
                    if let Some(extrap_index) = defective.extrapolation_untested {
                        untested.remove(extrap_index);
                    }
                    run = match (defective.closed_run, run) {
                        (Some((first_unusable, before_count)), Some((_, after_count))) => {
                            Some((first_unusable, before_count + after_count))
                        }
                        (Some(closed), None) => Some(closed),
                        (None, current) => current,
                    };
                    untested.push(isolated(defective.data_set.transmitted_s));
                    last_healthy = Some(earlier);
                }
            }
        }
        let events_before = events.len();
        let closed_run = run;
        let mut extrapolation_untested = None;
        let start_s = match (run, last_healthy) {
            (Some((first_unusable, _)), _) => Some(first_unusable.transmitted_s),
            (None, Some(earlier)) => Some(earlier.data_set.transmitted_s),
            (None, None) => None,
        };
        let mut context: Vec<EventEvidence> = Vec::new();
        if let Some((first_unusable, count)) = run {
            context.push(EventEvidence::BroadcastHealth {
                health: first_unusable
                    .record
                    .sv_health
                    .clamp(0.0, f64::from(u32::MAX)) as u32,
                records: count,
            });
        }
        if let Some(toe_offset_s) = upload_toe_offset_s(data_set.record) {
            context.push(EventEvidence::BroadcastUpload { toe_offset_s });
        }
        let event = |kind, evidence: Option<EventEvidence>| {
            let mut all = context.clone();
            all.extend(evidence);
            start_s.map(|start_s| {
                SatelliteEvent::new(satellite, kind, start_s, Some(data_set.transmitted_s), all)
            })
        };
        let step = last_healthy
            .map(|earlier| data_set_step(earlier.data_set, data_set, options.max_extrapolation_s));
        match step {
            Some(Some(step)) => {
                let orbit = step.separation_m > options.orbit_step_bound_m;
                let clock = step.clock_step_s.abs() > options.clock_step_bound_s;
                if orbit {
                    events.extend(event(
                        SatelliteEventKind::Maneuver,
                        Some(EventEvidence::BroadcastOrbitStep {
                            separation_m: step.separation_m,
                            bound_m: options.orbit_step_bound_m,
                            semi_major_axis_step_m: step.semi_major_axis_step_m,
                            along_track_delta_v_m_s: step.along_track_delta_v_m_s,
                        }),
                    ));
                }
                if clock {
                    events.extend(event(
                        SatelliteEventKind::ClockJump,
                        Some(EventEvidence::BroadcastClockStep {
                            step_s: step.clock_step_s,
                            bound_s: options.clock_step_bound_s,
                        }),
                    ));
                }
                if !orbit && !clock && run.is_some() {
                    events.extend(event(SatelliteEventKind::Outage, None));
                }
            }
            Some(None) => {
                if run.is_some() {
                    events.extend(event(SatelliteEventKind::Outage, None));
                }
                if let Some(earlier) = last_healthy {
                    extrapolation_untested = Some(untested.len());
                    untested.push(UntestedInterval {
                        start_j2000_s: earlier.data_set.transmitted_s,
                        end_j2000_s: data_set.transmitted_s,
                        reason: UntestedReason::BroadcastExtrapolation,
                    });
                }
            }
            None => {
                if run.is_some() {
                    events.extend(event(SatelliteEventKind::Outage, None));
                }
            }
        }
        if events.len() > events_before {
            closings.push((data_set.transmitted_s, index));
        }
        run = None;
        before_last = last_healthy;
        last_healthy = Some(AcceptedHealthy {
            index,
            data_set,
            events_before,
            extrapolation_untested,
            closed_run,
        });
    }
    if let Some((first_unusable, count)) = run {
        events.push(SatelliteEvent::new(
            satellite,
            SatelliteEventKind::Outage,
            first_unusable.transmitted_s,
            None,
            vec![EventEvidence::BroadcastHealth {
                health: first_unusable
                    .record
                    .sv_health
                    .clamp(0.0, f64::from(u32::MAX)) as u32,
                records: count,
            }],
        ));
    }
    Some(AnalyzedDataSets {
        timeline: SatelliteTimeline::new(
            satellite,
            first.transmitted_s,
            last.transmitted_s,
            events,
            untested,
        ),
        rejected,
        closings,
    })
}

/// The timeline of one satellite's data sets.
pub(super) fn data_set_timeline(
    satellite: GnssSatelliteId,
    data_sets: &[Transmitted<'_>],
    options: &BroadcastEventOptions,
) -> Option<SatelliteTimeline> {
    analyze_data_sets(satellite, data_sets, options).map(|analyzed| analyzed.timeline)
}

/// Outages, maneuvers and clock steps of the selected satellites in a
/// broadcast navigation product.
///
/// Epochs are seconds since J2000 in GPS time, the axis the store is queried
/// on. For each satellite the data sets of one navigation message are put in
/// transmission order, as RTKLIB `uniqnav` orders them, and read as follows.
///
/// - **Health.** A data set is unusable when RTKLIB `satexclude` excludes it
///   by its health word: any nonzero word, with bit 0 of a QZSS word masked.
///   For GPS that is the six-bit health of IS-GPS-200 20.3.3.3.1.4, whose
///   leading bit flags the navigation data and whose other five the signals.
///   A run of unusable data sets opens an interval at the transmission time of
///   its first data set and closes it at the transmission time of the next
///   healthy one. A navigation file states one transmission time per data set,
///   so the health changed at or before each bound.
/// - **Orbit and clock steps.** Each healthy data set is compared with the
///   healthy one before it, across any unusable run between them, at the epoch
///   midway between the two reference epochs: the separation of the two
///   positions against [`BroadcastEventOptions::orbit_step_bound_m`], and the
///   difference of the two clock polynomials against
///   [`BroadcastEventOptions::clock_step_bound_s`].
/// - **Upload.** A GPS or QZSS legacy data set whose `toe` is off the hour
///   boundary is the first of a new upload (IS-GPS-200 20.3.4.4, 20.3.4.5); it
///   is cut in at once instead of on the hour, so its transmission time is
///   the time the new data took effect.
///
/// A healthy data set that disagrees with its neighbours, while the data sets
/// on either side of it agree with each other, is left out and listed in
/// [`SatelliteTimeline::untested`]: a maneuver or a clock reset persists, and a
/// navigation file assembled from many receivers can hold a data set whose
/// reference epoch or clock epoch does not belong to its elements.
///
/// An interval with an orbit step is a [`SatelliteEventKind::Maneuver`], one
/// with a clock step a [`SatelliteEventKind::ClockJump`] (both, when both
/// step), and an unusable run with neither a
/// [`SatelliteEventKind::Outage`]. A run that the product ends inside has no
/// end. A pair of data sets too far apart to compare is listed in
/// [`SatelliteTimeline::untested`]. GLONASS and SBAS records are not examined.
pub fn broadcast_events(
    broadcast: &BroadcastEphemeris,
    options: &BroadcastEventOptions,
) -> Result<SatelliteEventReport, SatelliteEventError> {
    options.validate()?;
    let mut ids: Vec<GnssSatelliteId> = broadcast
        .records()
        .iter()
        .map(|record| record.satellite_id)
        .filter(|satellite| {
            options.satellites.contains(*satellite)
                && !matches!(satellite.system, GnssSystem::Glonass | GnssSystem::Sbas)
        })
        .collect();
    ids.sort();
    ids.dedup();
    let mut satellites = BTreeMap::new();
    for satellite in ids {
        let data_sets = satellite_data_sets(broadcast, satellite);
        if let Some(timeline) = data_set_timeline(satellite, &data_sets, options) {
            satellites.insert(satellite, timeline);
        }
    }
    Ok(SatelliteEventReport::new(TimeScale::Gpst, satellites))
}
