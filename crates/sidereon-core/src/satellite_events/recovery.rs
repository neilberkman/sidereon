//! Orbit and clock state after an event, from the first broadcast data set
//! that follows it.

use crate::ephemeris::BroadcastEphemeris;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::rinex_nav::{keplerian_max_dtoe_s, keplerian_record_state, BroadcastIssue};

use super::broadcast::{
    analyze_data_sets, satellite_data_sets, AnalyzedDataSets, BroadcastEventOptions,
};
use super::{validate_event, EventEvidence, SatelliteEvent, SatelliteEventError};

/// The state of a satellite after an event, from the first healthy broadcast
/// data set transmitted after it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PostEventSeed {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// Epoch of the state, seconds since J2000, GPS time.
    pub epoch_j2000_s: f64,
    /// ECEF position of the antenna phase center, meters.
    pub position_ecef_m: [f64; 3],
    /// ECEF velocity, meters per second.
    pub velocity_ecef_m_s: [f64; 3],
    /// Satellite clock offset, seconds, with the relativistic term and without
    /// a group delay.
    pub clock_s: f64,
    /// Satellite clock drift, seconds per second.
    pub clock_drift_s_s: f64,
    /// Reference epoch `toe` of the data set, seconds since J2000, GPS time.
    pub toe_j2000_s: f64,
    /// When the data set was on the air, seconds since J2000, GPS time.
    pub transmitted_j2000_s: f64,
    /// The epoch the broadcast product places the end of the event at, seconds
    /// since J2000, GPS time: the first epoch a post-event fit can use.
    pub post_event_j2000_s: f64,
    /// Issue of data of the data set.
    pub issue_of_data: Option<BroadcastIssue>,
    /// Signal-in-space accuracy the data set states, meters.
    pub sv_accuracy_m: Option<f64>,
    /// Broadcast history after the event, seconds: from
    /// [`Self::post_event_j2000_s`] to the next broadcast event of the
    /// satellite, or to the last data set of the product.
    pub broadcast_history_s: f64,
}

impl PostEventSeed {
    /// Post-event history a fit has at `epoch_j2000_s`, seconds: the time
    /// since [`Self::post_event_j2000_s`], zero before it.
    pub fn history_s_at(&self, epoch_j2000_s: f64) -> f64 {
        (epoch_j2000_s - self.post_event_j2000_s).max(0.0)
    }
}

/// Seed the orbit and clock of a satellite after `event` from the first
/// healthy broadcast data set that follows it, so a fit can start before the
/// precise history refills.
///
/// The end of the event is taken from the broadcast product where it shows
/// the event: when [`broadcast_events`](super::broadcast_events) finds events
/// of the satellite that overlap `event`, the latest end among them is the
/// post-event epoch. A precise product that omits a maneuvering satellite for
/// the rest of the day ends the event many hours after the satellite is
/// declared healthy, and the broadcast end is the earlier of the two. When
/// the broadcast product shows no such event, the end of `event` itself is
/// used. The data set is the first healthy one transmitted at or after that
/// epoch and before the next broadcast event, skipping any defective record
/// [`broadcast_events`](super::broadcast_events) set aside as
/// [`UntestedReason::IsolatedDataSet`](super::UntestedReason::IsolatedDataSet).
/// Where data sets before and after a broadcast event share its transmission
/// time, the data set is the one that ends the event or a later one.
///
/// The state is the one RTKLIB `ephpos` forms for that data set: the position
/// and clock of `eph2pos` at the epoch, and the velocity and clock drift as
/// differences over one millisecond. `epoch_j2000_s` is the epoch of the
/// state, seconds since J2000 in GPS time; `None` takes the data set's `toe`.
/// It must lie within the age RTKLIB `seleph` serves the system's data sets
/// to (GPS, QZSS and NavIC 7201 s, Galileo 14400 s, BeiDou 21601 s).
///
/// `event` is in GPS time, as a report of
/// [`broadcast_events`](super::broadcast_events) is, or of an SP3 series in
/// GPS time. Its bounds and evidence must be finite, with
/// `start_j2000_s <= end_j2000_s`.
///
/// The satellite is that of `event`, so [`BroadcastEventOptions::satellites`]
/// other than [`SatelliteSelection::All`](super::SatelliteSelection::All) is
/// refused with [`SatelliteEventError::InvalidOption`].
pub fn post_event_broadcast_seed(
    broadcast: &BroadcastEphemeris,
    event: &SatelliteEvent,
    epoch_j2000_s: Option<f64>,
    options: &BroadcastEventOptions,
) -> Result<PostEventSeed, SatelliteEventError> {
    options
        .satellites
        .refuse_beside("not read, the event names the satellite")?;
    options.validate()?;
    validate_event(event)?;
    let satellite = event.satellite;
    if matches!(satellite.system, GnssSystem::Glonass | GnssSystem::Sbas) {
        return Err(SatelliteEventError::UnsupportedSystem(satellite.system));
    }
    let data_sets = satellite_data_sets(broadcast, satellite);
    let AnalyzedDataSets {
        timeline,
        rejected,
        closings,
    } = analyze_data_sets(satellite, &data_sets, options)
        .ok_or(SatelliteEventError::NoPostEventEphemeris { satellite })?;

    let event_end = event.end_j2000_s.unwrap_or(f64::INFINITY);
    let overlapping = |held: &&SatelliteEvent| {
        held.start_j2000_s < event_end
            && event.start_j2000_s < held.end_j2000_s.unwrap_or(f64::INFINITY)
    };
    let mut broadcast_ends = timeline
        .events
        .iter()
        .filter(overlapping)
        .map(|held| held.end_j2000_s)
        .peekable();
    let post_event_s = if broadcast_ends.peek().is_some() {
        broadcast_ends
            .try_fold(f64::NEG_INFINITY, |latest, end| {
                end.map(|end| latest.max(end))
            })
            .ok_or(SatelliteEventError::NoPostEventEphemeris { satellite })?
    } else {
        event
            .end_j2000_s
            .ok_or(SatelliteEventError::EventNotEnded { satellite })?
    };

    let history_end_s = timeline
        .events
        .iter()
        .filter(|held| {
            held.end_j2000_s
                .is_none_or(|held_end| held_end > post_event_s)
        })
        .map(|held| held.start_j2000_s)
        .fold(timeline.last_j2000_s, f64::min);
    let ends_at_outage = timeline.events.iter().any(|held| {
        held.start_j2000_s == history_end_s
            && held
                .end_j2000_s
                .is_none_or(|held_end| held_end > post_event_s)
            && held
                .evidence
                .iter()
                .any(|evidence| matches!(evidence, EventEvidence::BroadcastHealth { .. }))
    });
    // Data sets on both sides of a broadcast event can share one transmission
    // time, so the post-event epoch does not tell them apart: no data set
    // before the one that ends the last event ended by then is post-event.
    let first_post_event = closings
        .iter()
        .filter(|&&(ended_s, _)| ended_s <= post_event_s)
        .map(|&(_, index)| index)
        .max()
        .unwrap_or(0);
    let data_set = data_sets
        .iter()
        .enumerate()
        .find(|&(index, data_set)| {
            index >= first_post_event
                && data_set.healthy
                && !rejected[index]
                && data_set.transmitted_s >= post_event_s
                && if ends_at_outage {
                    data_set.transmitted_s < history_end_s
                } else {
                    data_set.transmitted_s <= history_end_s
                }
        })
        .map(|(_, data_set)| data_set)
        .ok_or(SatelliteEventError::NoPostEventEphemeris { satellite })?;
    let epoch_s = epoch_j2000_s.unwrap_or(data_set.toe_s);
    let limit_s = keplerian_max_dtoe_s(satellite.system);
    let distance_s = (epoch_s - data_set.toe_s).abs();
    if !epoch_s.is_finite() || !distance_s.is_finite() || distance_s > limit_s {
        return Err(SatelliteEventError::SeedEpochOutsideEphemeris {
            epoch_j2000_s: epoch_s,
            distance_s,
            limit_s,
        });
    }
    let state = keplerian_record_state(data_set.record, epoch_s)
        .ok_or(SatelliteEventError::SeedStateUnavailable { satellite })?;
    let broadcast_history_s = (history_end_s - post_event_s).max(0.0);
    if !broadcast_history_s.is_finite() {
        return Err(SatelliteEventError::NumericOverflow {
            satellite,
            quantity: "broadcast_history_s",
        });
    }
    Ok(PostEventSeed {
        satellite,
        epoch_j2000_s: epoch_s,
        position_ecef_m: state.position_m,
        velocity_ecef_m_s: state.velocity_m_s,
        clock_s: state.clock_s,
        clock_drift_s_s: state.clock_drift_s_s,
        toe_j2000_s: data_set.toe_s,
        transmitted_j2000_s: data_set.transmitted_s,
        post_event_j2000_s: post_event_s,
        issue_of_data: data_set.record.issue_of_data,
        sv_accuracy_m: data_set.record.sv_accuracy_m,
        broadcast_history_s,
    })
}
