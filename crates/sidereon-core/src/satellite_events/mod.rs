//! Satellite maneuvers and clock jumps across a series of products, and the
//! event-free arcs between them.
//!
//! An orbit or clock fit assumes one ballistic trajectory and one continuous
//! clock. A thruster firing or a clock reset inside the fitted span breaks that
//! assumption without making any single record malformed. This module finds
//! such events in a time series of precise (SP3) or broadcast products, for one
//! satellite or a constellation, and returns the maximal spans between them.
//!
//! # Sources of evidence
//!
//! | Evidence | Source | Basis |
//! | --- | --- | --- |
//! | [`EventEvidence::Sp3ManeuverFlag`] | SP3 column 79 `M` | SP3-c / SP3-d format (Hilla) |
//! | [`EventEvidence::Sp3ClockEventFlag`] | SP3 column 75 `E` | SP3-c / SP3-d format (Hilla) |
//! | [`EventEvidence::ProductDisagreement`] | two products at a shared epoch | IGS product accuracy table |
//! | [`EventEvidence::HoldOutResidual`] | one position series | [`check_continuity`](crate::ephemeris::check_continuity) |
//! | [`EventEvidence::ArcFitResidual`] | one position series across a gap | long-arc orbit fit residuals (Beutler, Kouba & Springer 1995) |
//! | [`EventEvidence::BroadcastHealth`] | broadcast health word | IS-GPS-200 20.3.3.3.1.4, RTKLIB `satexclude` |
//! | [`EventEvidence::BroadcastUpload`] | broadcast `toe` off the hour | IS-GPS-200 20.3.4.4 and 20.3.4.5 |
//! | [`EventEvidence::BroadcastOrbitStep`] | two broadcast data sets at one epoch | measured on public products, see [`BroadcastEventOptions`] |
//! | [`EventEvidence::BroadcastClockStep`] | two broadcast clock polynomials at one epoch | measured on public products, see [`BroadcastEventOptions`] |
//! | [`EventEvidence::ClockSeriesStep`] | first differences of a clock series | NIST SP 1065 section 10.11, SciPy `median_abs_deviation` |
//!
//! None of the named reference implementations this crate reproduces detects
//! maneuvers or clock jumps, so the detectors here have no reference to match.
//! Each follows the public specification or algorithm named above, states its
//! thresholds with their reasons on the option types, and is pinned by tests
//! over public products. Two pieces do have a reference and reproduce it: the
//! robust noise estimate of the clock test is SciPy's
//! `median_abs_deviation(scale='normal')` through
//! [`mad_spread`](crate::estimation::mad_spread), and the recovery state of
//! [`post_event_broadcast_seed`] is RTKLIB `ephpos`.
//!
//! # Event intervals
//!
//! An event is located between two epochs: [`SatelliteEvent::start_j2000_s`] is
//! the last epoch known to precede it and [`SatelliteEvent::end_j2000_s`] the
//! first epoch known to follow it. Data at either bound is usable, on its own
//! side. An SP3 flag at an epoch states that the event lies after the previous
//! epoch and at or before the flagged one, which is this interval exactly. An
//! event whose end the data does not reach has no end.
//!
//! One kind of evidence can fail to supply the earlier bound. Two products
//! that differ at a shared epoch, with no observed orbit of the predicting
//! product before it, place the start of the event at the first epoch they
//! share, and the departure can have begun before that epoch
//! ([`sp3_orbit_events`]).
//!
//! An orbit fitted across a data gap that fails shows only that its samples
//! do not belong to one ballistic arc, so its event runs from the first fitted
//! sample to the last ([`GapFitOptions`]).
//!
//! A span of [`SatelliteTimeline::untested`] was not examined by the test that
//! lists it. No event is ruled out there, and an event-free arc that covers
//! such a span was not tested over it.
//!
//! # Time
//!
//! Every epoch is seconds since J2000 in the time scale the report names
//! ([`SatelliteEventReport::time_scale`]): the header time scale of the SP3
//! series, or GPS time for broadcast products. Reports in different scales are
//! not combined ([`SatelliteEventError::MixedTimeScales`]).
//!
//! # Example
//!
//! A clock sampled every 30 s that steps by 5 ns, and the two arcs a clock fit
//! can use:
//!
//! ```
//! use sidereon_core::satellite_events::{
//!     clock_series_jumps, ClockJumpOptions, ClockSample, FitTarget, SatelliteEventKind,
//! };
//! use sidereon_core::{GnssSatelliteId, GnssSystem};
//!
//! let samples: Vec<ClockSample> = (0..40)
//!     .map(|index| {
//!         let elapsed_s = 30.0 * f64::from(index);
//!         let step_s = if index > 20 { 5.0e-9 } else { 0.0 };
//!         ClockSample::new(7.5e8 + elapsed_s, 1.0e-4 + 1.0e-11 * elapsed_s + step_s)
//!     })
//!     .collect();
//! let satellite = GnssSatelliteId::new(GnssSystem::Gps, 3)?;
//! let timeline = clock_series_jumps(satellite, &samples, &ClockJumpOptions::default())?;
//!
//! assert_eq!(timeline.events.len(), 1);
//! assert_eq!(timeline.events[0].kind, SatelliteEventKind::ClockJump);
//! let arcs = timeline.event_free_arcs(FitTarget::Clock);
//! assert_eq!(arcs.len(), 2);
//! assert_eq!(arcs[0].end_j2000_s, 7.5e8 + 30.0 * 20.0);
//! assert_eq!(arcs[1].start_j2000_s, 7.5e8 + 30.0 * 21.0);
//! // The step does not end an orbit arc.
//! assert_eq!(timeline.event_free_arcs(FitTarget::Orbit).len(), 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Not covered
//!
//! GLONASS and SBAS broadcast records are not examined: their health words and
//! their state-vector records follow different interface documents, and
//! [`broadcast_events`] reports nothing for those systems. A pure clock
//! frequency step leaves the phase continuous and is not a jump in the sense of
//! [`clock_series_jumps`].

use std::collections::BTreeMap;

use crate::astro::time::model::TimeScale;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::orbit_determination::OrbitFitOptionsError;
use crate::sp3::ContinuityOptionsError;

mod broadcast;
mod clock;
mod orbit;
mod recovery;
mod series;

pub use broadcast::{broadcast_events, BroadcastEventOptions};
pub use clock::{clock_series_jumps, sp3_clock_events, ClockJumpOptions, ClockSample};
pub use orbit::{sp3_orbit_events, GapFitOptions, Sp3OrbitEventOptions};
pub use recovery::{post_event_broadcast_seed, PostEventSeed};

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;

/// What an event is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SatelliteEventKind {
    /// The trajectory before and after does not belong to one ballistic arc: a
    /// flagged maneuver, or an orbit discontinuity no flag announced.
    Maneuver,
    /// The clock before and after does not belong to one continuous series: a
    /// flagged clock event, a phase jump or a reset.
    ClockJump,
    /// The broadcast message marked the satellite unusable and no orbit or
    /// clock step was established across the interval.
    Outage,
}

/// One piece of evidence for an event, with the magnitude it measured and the
/// bound that magnitude exceeded.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EventEvidence {
    /// SP3 records carried the maneuver flag `M`.
    Sp3ManeuverFlag {
        /// Consecutive flagged records.
        records: usize,
    },
    /// SP3 records carried the clock-event flag `E`.
    Sp3ClockEventFlag {
        /// Consecutive flagged records.
        records: usize,
    },
    /// Two products of the series place the satellite apart at a shared epoch.
    ProductDisagreement {
        /// Largest separation over the shared epochs, meters.
        separation_m: f64,
        /// The bound, meters.
        bound_m: f64,
    },
    /// A sample disagrees with the arc its neighbours describe.
    HoldOutResidual {
        /// Largest hold-out residual of the event, meters.
        residual_m: f64,
        /// The tolerance of the sample with that residual, meters.
        tolerance_m: f64,
    },
    /// One orbit fitted through the samples on both sides of a data gap leaves
    /// residuals no single ballistic arc explains.
    ArcFitResidual {
        /// Three-dimensional RMS residual of the fit, meters.
        rms_3d_m: f64,
        /// The bound, meters.
        bound_m: f64,
        /// Samples the fit used.
        samples: usize,
    },
    /// Broadcast records marked the satellite unusable.
    BroadcastHealth {
        /// Health word of the first such record, as the message states it.
        health: u32,
        /// Consecutive records, in transmission order, carrying a nonzero word.
        records: usize,
    },
    /// The data set that closes the event is the first of a new upload: its
    /// `toe` is off the hour boundary.
    BroadcastUpload {
        /// `toe` less the nearest hour, seconds.
        toe_offset_s: f64,
    },
    /// Two consecutive healthy broadcast data sets place the satellite apart at
    /// one epoch.
    BroadcastOrbitStep {
        /// Separation at the comparison epoch, meters.
        separation_m: f64,
        /// The bound, meters.
        bound_m: f64,
        /// Later semi-major axis less the earlier one, meters.
        semi_major_axis_step_m: f64,
        /// Along-track velocity change that produces that semi-major axis step
        /// on a circular orbit, `n * da / 2`, meters per second.
        along_track_delta_v_m_s: f64,
    },
    /// Two consecutive healthy broadcast clock polynomials differ at one epoch.
    BroadcastClockStep {
        /// Later clock less the earlier one at the comparison epoch, seconds.
        step_s: f64,
        /// The bound, seconds.
        bound_s: f64,
    },
    /// A first difference of the clock series departs from the series' own
    /// rate by more than its own noise allows.
    ClockSeriesStep {
        /// Phase step: the departure of the difference from the median rate
        /// times the interval, seconds.
        step_s: f64,
        /// Noise of one difference at that interval, seconds: the robust
        /// standard deviation of the rates times the interval.
        noise_s: f64,
        /// The multiple of the noise the step had to exceed.
        threshold_sigmas: f64,
    },
}

impl EventEvidence {
    pub(crate) fn is_finite(&self) -> bool {
        match self {
            Self::Sp3ManeuverFlag { .. }
            | Self::Sp3ClockEventFlag { .. }
            | Self::BroadcastHealth { .. } => true,
            Self::ProductDisagreement {
                separation_m,
                bound_m,
            } => separation_m.is_finite() && bound_m.is_finite(),
            Self::HoldOutResidual {
                residual_m,
                tolerance_m,
            } => residual_m.is_finite() && tolerance_m.is_finite(),
            Self::ArcFitResidual {
                rms_3d_m, bound_m, ..
            } => rms_3d_m.is_finite() && bound_m.is_finite(),
            Self::BroadcastUpload { toe_offset_s } => toe_offset_s.is_finite(),
            Self::BroadcastOrbitStep {
                separation_m,
                bound_m,
                semi_major_axis_step_m,
                along_track_delta_v_m_s,
            } => {
                separation_m.is_finite()
                    && bound_m.is_finite()
                    && semi_major_axis_step_m.is_finite()
                    && along_track_delta_v_m_s.is_finite()
            }
            Self::BroadcastClockStep { step_s, bound_s } => {
                step_s.is_finite() && bound_s.is_finite()
            }
            Self::ClockSeriesStep {
                step_s,
                noise_s,
                threshold_sigmas,
            } => step_s.is_finite() && noise_s.is_finite() && threshold_sigmas.is_finite(),
        }
    }
}

/// The size of an event, from the strongest evidence it carries.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EventSize {
    /// A position departure, meters.
    PositionM(f64),
    /// An along-track velocity change, meters per second.
    AlongTrackDeltaVMS(f64),
    /// A clock phase step, seconds.
    ClockS(f64),
}

/// One event of one satellite.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatelliteEvent {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// What the event is.
    pub kind: SatelliteEventKind,
    /// Last epoch known to precede the event, seconds since J2000.
    pub start_j2000_s: f64,
    /// First epoch known to follow the event, seconds since J2000. `None` when
    /// the data ends before the event does.
    pub end_j2000_s: Option<f64>,
    /// Everything that points at the event, in the order it was found.
    pub evidence: Vec<EventEvidence>,
}

impl SatelliteEvent {
    pub(crate) fn new(
        satellite: GnssSatelliteId,
        kind: SatelliteEventKind,
        start_j2000_s: f64,
        end_j2000_s: Option<f64>,
        evidence: Vec<EventEvidence>,
    ) -> Self {
        Self {
            satellite,
            kind,
            start_j2000_s,
            end_j2000_s,
            evidence,
        }
    }

    /// The size of the event, or `None` when its evidence measured none (a flag
    /// or a health word alone).
    ///
    /// A broadcast orbit step gives the along-track velocity change; failing
    /// that, the largest position departure among the arc-fit, product and
    /// hold-out evidence. A clock jump gives the phase step of largest
    /// magnitude.
    pub fn size(&self) -> Option<EventSize> {
        match self.kind {
            SatelliteEventKind::ClockJump => self
                .evidence
                .iter()
                .filter_map(|evidence| match evidence {
                    EventEvidence::BroadcastClockStep { step_s, .. }
                    | EventEvidence::ClockSeriesStep { step_s, .. }
                        if step_s.is_finite() =>
                    {
                        Some(*step_s)
                    }
                    _ => None,
                })
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .map(EventSize::ClockS),
            _ => {
                let delta_v = self.evidence.iter().find_map(|evidence| match evidence {
                    EventEvidence::BroadcastOrbitStep {
                        along_track_delta_v_m_s,
                        ..
                    } if along_track_delta_v_m_s.is_finite() => {
                        Some(EventSize::AlongTrackDeltaVMS(*along_track_delta_v_m_s))
                    }
                    _ => None,
                });
                delta_v.or_else(|| {
                    self.evidence
                        .iter()
                        .filter_map(|evidence| match evidence {
                            EventEvidence::ArcFitResidual { rms_3d_m, .. }
                                if rms_3d_m.is_finite() =>
                            {
                                Some(*rms_3d_m)
                            }
                            EventEvidence::ProductDisagreement { separation_m, .. }
                                if separation_m.is_finite() =>
                            {
                                Some(*separation_m)
                            }
                            EventEvidence::HoldOutResidual { residual_m, .. }
                                if residual_m.is_finite() =>
                            {
                                Some(*residual_m)
                            }
                            _ => None,
                        })
                        .max_by(f64::total_cmp)
                        .map(EventSize::PositionM)
                })
            }
        }
    }

    /// Whether the two events' intervals share more than a bound.
    fn overlaps(&self, other: &Self) -> bool {
        let self_end = self.end_j2000_s.unwrap_or(f64::INFINITY);
        let other_end = other.end_j2000_s.unwrap_or(f64::INFINITY);
        self.start_j2000_s < other_end && other.start_j2000_s < self_end
    }
}

/// Why a span of a series was not tested for an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UntestedReason {
    /// Too few samples on one side of a gap for an arc fit, or too few first
    /// differences for a noise estimate.
    TooFewSamples,
    /// The gap is longer than the arc-fit test accepts.
    GapTooLong,
    /// The orbit fit across the gap did not produce a result for its samples.
    /// Options the fit refuses are [`SatelliteEventError::GapFitOptions`]
    /// instead.
    FitFailed,
    /// The interval between two clock samples is longer than the series'
    /// sampling, so the noise estimate does not describe it.
    ClockGap,
    /// Two broadcast data sets lie too far apart to be compared at one epoch.
    BroadcastExtrapolation,
    /// A broadcast data set disagrees with its neighbours while the data sets
    /// on either side of it agree with each other. The data set is left out;
    /// the span is its transmission time.
    IsolatedDataSet,
    /// The span lies at an end of a run of positions, or the run is too short
    /// to predict from. A discontinuity shows most at the two samples on each
    /// side of it, and for every interval of the span one of those four has
    /// a hold-out prediction with fewer than five nodes on one side, or none.
    /// A discontinuity inside the span is found when it is large enough to
    /// move the predictions that do count, and the event then runs to the
    /// last sample those predictions used. Where the span borders a gap, it is
    /// also found when the orbit fitted across the gap fails, and the event
    /// then runs from the first fitted sample to the last ([`GapFitOptions`]).
    RunEnd,
    /// The interpolation error of the orbit at this spacing is too large for
    /// the hold-out check: the tolerance is above
    /// [`OrbitResidualTolerance::maximum_m`](crate::ephemeris::OrbitResidualTolerance::maximum_m).
    /// A residual above the tolerance is still an event.
    ToleranceAboveMaximum,
    /// The hold-out check has no orbit limits for the satellite; see
    /// [`OrbitLimits`](crate::ephemeris::OrbitLimits).
    NoOrbitLimits,
}

/// A span a detector could not test. No event is ruled out there.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct UntestedInterval {
    /// Start of the span, seconds since J2000.
    pub start_j2000_s: f64,
    /// End of the span, seconds since J2000.
    pub end_j2000_s: f64,
    /// Why it was not tested.
    pub reason: UntestedReason,
}

/// What an event-free arc is wanted for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FitTarget {
    /// An orbit fit: arcs end at maneuvers and outages.
    Orbit,
    /// A clock fit: arcs end at clock jumps and outages.
    Clock,
    /// A joint fit: arcs end at every event.
    OrbitAndClock,
}

impl FitTarget {
    fn splits_at(self, kind: SatelliteEventKind) -> bool {
        match self {
            Self::Orbit => kind != SatelliteEventKind::ClockJump,
            Self::Clock => kind != SatelliteEventKind::Maneuver,
            Self::OrbitAndClock => true,
        }
    }
}

/// A maximal span of one satellite's data with no event inside it. Both bounds
/// are usable epochs.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct EventFreeArc {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// First epoch of the arc, seconds since J2000.
    pub start_j2000_s: f64,
    /// Last epoch of the arc, seconds since J2000.
    pub end_j2000_s: f64,
}

impl EventFreeArc {
    /// Length of the arc, seconds. Zero for a single usable epoch between two
    /// events.
    pub fn duration_s(&self) -> f64 {
        self.end_j2000_s - self.start_j2000_s
    }
}

/// The events of one satellite over the data examined for it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatelliteTimeline {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// First epoch of the data examined, seconds since J2000.
    pub first_j2000_s: f64,
    /// Last epoch of the data examined, seconds since J2000.
    pub last_j2000_s: f64,
    /// Events in order of their start. Events of one kind never overlap.
    pub events: Vec<SatelliteEvent>,
    /// Spans a test could not examine, in order of their start. A test that
    /// was switched off lists nothing.
    pub untested: Vec<UntestedInterval>,
}

impl SatelliteTimeline {
    pub(crate) fn new(
        satellite: GnssSatelliteId,
        first_j2000_s: f64,
        last_j2000_s: f64,
        events: Vec<SatelliteEvent>,
        untested: Vec<UntestedInterval>,
    ) -> Self {
        let mut timeline = Self {
            satellite,
            first_j2000_s,
            last_j2000_s,
            events: Vec::new(),
            untested,
        };
        timeline.absorb(events);
        timeline
            .untested
            .sort_by(|a, b| a.start_j2000_s.total_cmp(&b.start_j2000_s));
        timeline
    }

    /// Add events, joining each with the events it overlaps.
    ///
    /// Two events of one kind whose intervals overlap describe one event: they
    /// become one, over the union of the two intervals and with the evidence of
    /// both. An outage that overlaps a maneuver or a clock jump is explained by
    /// it and joins it the same way. Intervals that only touch at a bound stay
    /// apart, since the epoch they share is usable.
    fn absorb(&mut self, events: Vec<SatelliteEvent>) {
        let mut pending: Vec<SatelliteEvent> = std::mem::take(&mut self.events);
        pending.extend(events);
        pending.sort_by(|a, b| {
            a.start_j2000_s
                .total_cmp(&b.start_j2000_s)
                .then(a.kind.cmp(&b.kind))
        });
        // Same-kind events first, then outages into what explains them.
        let mut joined: Vec<SatelliteEvent> = Vec::with_capacity(pending.len());
        for event in pending {
            match joined
                .iter_mut()
                .find(|held| held.kind == event.kind && held.overlaps(&event))
            {
                Some(held) => join(held, event),
                None => joined.push(event),
            }
        }
        let (outages, mut explained): (Vec<_>, Vec<_>) = joined
            .into_iter()
            .partition(|event| event.kind == SatelliteEventKind::Outage);
        for outage in outages {
            let mut absorbed = false;
            for held in explained
                .iter_mut()
                .filter(|held| held.kind != SatelliteEventKind::Outage && held.overlaps(&outage))
            {
                join(held, outage.clone());
                absorbed = true;
            }
            if !absorbed {
                explained.push(outage);
            }
        }
        // Widening an event can make it reach a neighbour of its kind.
        explained.sort_by(|a, b| {
            a.start_j2000_s
                .total_cmp(&b.start_j2000_s)
                .then(a.kind.cmp(&b.kind))
        });
        let mut settled: Vec<SatelliteEvent> = Vec::with_capacity(explained.len());
        for event in explained {
            match settled
                .iter_mut()
                .find(|held| held.kind == event.kind && held.overlaps(&event))
            {
                Some(held) => join(held, event),
                None => settled.push(event),
            }
        }
        settled.sort_by(|a, b| {
            a.start_j2000_s
                .total_cmp(&b.start_j2000_s)
                .then(a.kind.cmp(&b.kind))
        });
        self.events = settled;
    }

    /// Events of one kind, in order.
    pub fn events_of(&self, kind: SatelliteEventKind) -> impl Iterator<Item = &SatelliteEvent> {
        self.events.iter().filter(move |event| event.kind == kind)
    }

    /// Length of event-free data after the event at `index` in
    /// [`Self::events`], seconds: from the event's end to the start of the
    /// next event of any kind, or to the last epoch examined.
    ///
    /// `None` for an index outside the list, for an event with no end, and where
    /// a bound of the timeline or of an event is not finite or precedes its
    /// start. Zero when another event starts at this one's end, or is still in progress
    /// there: an event of another kind that began earlier and ends later
    /// leaves no clean history, as [`Self::event_free_arcs`] for
    /// [`FitTarget::OrbitAndClock`] starts no arc before that event ends.
    pub fn clean_history_after_s(&self, index: usize) -> Option<f64> {
        let event = self.events.get(index)?;
        let end = event.end_j2000_s?;
        if !self.first_j2000_s.is_finite()
            || !self.last_j2000_s.is_finite()
            || self.first_j2000_s > self.last_j2000_s
        {
            return None;
        }
        if self.events.iter().any(|held| {
            !held.start_j2000_s.is_finite()
                || held
                    .end_j2000_s
                    .is_some_and(|held_end| !held_end.is_finite() || held.start_j2000_s > held_end)
        }) {
            return None;
        }
        // Every other event that starts at or after `end`, or is still in
        // progress at `end`, bounds the clean history after this event.
        let next_start = self
            .events
            .iter()
            .enumerate()
            .filter(|(other, held)| {
                *other != index
                    && (held.start_j2000_s >= end
                        || held.end_j2000_s.is_none_or(|held_end| held_end > end))
            })
            .map(|(_, held)| held.start_j2000_s)
            .fold(self.last_j2000_s, f64::min);
        let history_s = (next_start - end).max(0.0);
        history_s.is_finite().then_some(history_s)
    }

    /// The maximal event-free arcs for `target`, in order.
    ///
    /// Each arc runs from the first epoch examined, or the end of an event, to
    /// the start of the next event, or the last epoch examined. An event with
    /// no end closes the list. An arc can have zero length: one usable epoch
    /// between two events.
    pub fn event_free_arcs(&self, target: FitTarget) -> Vec<EventFreeArc> {
        if !self.first_j2000_s.is_finite()
            || !self.last_j2000_s.is_finite()
            || self.first_j2000_s > self.last_j2000_s
        {
            return Vec::new();
        }
        let mut arcs = Vec::new();
        let mut cursor = self.first_j2000_s;
        let mut relevant: Vec<&SatelliteEvent> = self
            .events
            .iter()
            .filter(|event| target.splits_at(event.kind))
            .collect();
        if relevant.iter().any(|event| {
            !event.start_j2000_s.is_finite()
                || event
                    .end_j2000_s
                    .is_some_and(|end| !end.is_finite() || event.start_j2000_s > end)
        }) {
            return Vec::new();
        }
        relevant.sort_by(|a, b| a.start_j2000_s.total_cmp(&b.start_j2000_s));
        for event in relevant {
            let arc_end = event.start_j2000_s.min(self.last_j2000_s);
            if arc_end >= cursor {
                arcs.push(EventFreeArc {
                    satellite: self.satellite,
                    start_j2000_s: cursor,
                    end_j2000_s: arc_end,
                });
            }
            match event.end_j2000_s {
                Some(end) => cursor = cursor.max(end),
                None => return arcs,
            }
        }
        if cursor <= self.last_j2000_s {
            arcs.push(EventFreeArc {
                satellite: self.satellite,
                start_j2000_s: cursor,
                end_j2000_s: self.last_j2000_s,
            });
        }
        arcs
    }

    fn normalize(&mut self) {
        self.untested
            .sort_by(|a, b| a.start_j2000_s.total_cmp(&b.start_j2000_s));
        self.absorb(Vec::new());
    }

    /// Join another timeline of the same satellite into this one.
    fn extend_with(&mut self, other: SatelliteTimeline) {
        self.first_j2000_s = self.first_j2000_s.min(other.first_j2000_s);
        self.last_j2000_s = self.last_j2000_s.max(other.last_j2000_s);
        self.untested.extend(other.untested);
        self.untested
            .sort_by(|a, b| a.start_j2000_s.total_cmp(&b.start_j2000_s));
        self.absorb(other.events);
    }
}

/// Widen `held` to cover `event` and take its evidence.
fn join(held: &mut SatelliteEvent, event: SatelliteEvent) {
    held.start_j2000_s = held.start_j2000_s.min(event.start_j2000_s);
    held.end_j2000_s = match (held.end_j2000_s, event.end_j2000_s) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ => None,
    };
    for evidence in event.evidence {
        if !held.evidence.contains(&evidence) {
            held.evidence.push(evidence);
        }
    }
}

/// The timelines of every satellite examined.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatelliteEventReport {
    /// Time scale of every epoch in the report.
    pub time_scale: TimeScale,
    /// One timeline per satellite that had data, including those with no event.
    pub satellites: BTreeMap<GnssSatelliteId, SatelliteTimeline>,
}

impl SatelliteEventReport {
    pub(crate) fn new(
        time_scale: TimeScale,
        satellites: BTreeMap<GnssSatelliteId, SatelliteTimeline>,
    ) -> Self {
        Self {
            time_scale,
            satellites,
        }
    }

    /// The timeline of one satellite, if it had data.
    pub fn timeline(&self, satellite: GnssSatelliteId) -> Option<&SatelliteTimeline> {
        self.satellites.get(&satellite)
    }

    /// Every event of every satellite, by satellite and then by start.
    pub fn events(&self) -> impl Iterator<Item = &SatelliteEvent> {
        self.satellites
            .values()
            .flat_map(|timeline| timeline.events.iter())
    }

    /// The event-free arcs of every satellite for `target`.
    pub fn event_free_arcs(&self, target: FitTarget) -> Vec<EventFreeArc> {
        self.satellites
            .values()
            .flat_map(|timeline| timeline.event_free_arcs(target))
            .collect()
    }

    /// Combine with another report in the same time scale.
    ///
    /// A satellite present in both keeps one timeline over the union of the
    /// two data spans, with overlapping events joined as
    /// [`SatelliteTimeline`] joins them: an SP3 gap and a broadcast outage
    /// that overlap become one event with the evidence of both.
    pub fn combine(mut self, other: Self) -> Result<Self, SatelliteEventError> {
        if self.time_scale != other.time_scale {
            return Err(SatelliteEventError::MixedTimeScales {
                first: self.time_scale,
                other: other.time_scale,
            });
        }
        for (&satellite, timeline) in &self.satellites {
            validate_timeline(satellite, timeline)?;
        }
        for (&satellite, timeline) in &other.satellites {
            validate_timeline(satellite, timeline)?;
        }
        for (satellite, timeline) in other.satellites {
            match self.satellites.get_mut(&satellite) {
                Some(held) => held.extend_with(timeline),
                None => {
                    self.satellites.insert(satellite, timeline);
                }
            }
        }
        for timeline in self.satellites.values_mut() {
            timeline.normalize();
        }
        Ok(self)
    }
}

pub(crate) fn validate_event(event: &SatelliteEvent) -> Result<(), SatelliteEventError> {
    if !event.start_j2000_s.is_finite() {
        return Err(SatelliteEventError::InvalidEvent {
            satellite: event.satellite,
            reason: "start epoch is not finite",
        });
    }
    if let Some(end_s) = event.end_j2000_s {
        if !end_s.is_finite() {
            return Err(SatelliteEventError::InvalidEvent {
                satellite: event.satellite,
                reason: "end epoch is not finite",
            });
        }
        if event.start_j2000_s > end_s {
            return Err(SatelliteEventError::InvalidEvent {
                satellite: event.satellite,
                reason: "start epoch follows end epoch",
            });
        }
    }
    if !event.evidence.iter().all(EventEvidence::is_finite) {
        return Err(SatelliteEventError::InvalidEvent {
            satellite: event.satellite,
            reason: "evidence holds a value that is not finite",
        });
    }
    Ok(())
}

fn validate_timeline(
    key: GnssSatelliteId,
    timeline: &SatelliteTimeline,
) -> Result<(), SatelliteEventError> {
    if timeline.satellite != key {
        return Err(SatelliteEventError::InvalidTimeline {
            satellite: key,
            reason: "satellite differs from its map key",
        });
    }
    if !timeline.first_j2000_s.is_finite() || !timeline.last_j2000_s.is_finite() {
        return Err(SatelliteEventError::InvalidTimeline {
            satellite: timeline.satellite,
            reason: "first or last epoch is not finite",
        });
    }
    if timeline.first_j2000_s > timeline.last_j2000_s {
        return Err(SatelliteEventError::InvalidTimeline {
            satellite: timeline.satellite,
            reason: "first epoch follows last epoch",
        });
    }
    for event in &timeline.events {
        validate_event(event)?;
        if event.satellite != timeline.satellite {
            return Err(SatelliteEventError::InvalidEvent {
                satellite: event.satellite,
                reason: "satellite differs from its timeline",
            });
        }
    }
    for span in &timeline.untested {
        if !span.start_j2000_s.is_finite() || !span.end_j2000_s.is_finite() {
            return Err(SatelliteEventError::InvalidTimeline {
                satellite: timeline.satellite,
                reason: "untested span holds an epoch that is not finite",
            });
        }
        if span.start_j2000_s > span.end_j2000_s {
            return Err(SatelliteEventError::InvalidTimeline {
                satellite: timeline.satellite,
                reason: "untested span start follows end",
            });
        }
    }
    Ok(())
}

/// Which satellites a detector examines.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum SatelliteSelection {
    /// Every satellite the products carry.
    #[default]
    All,
    /// Every satellite of one constellation.
    System(GnssSystem),
    /// The listed satellites.
    Satellites(Vec<GnssSatelliteId>),
}

impl SatelliteSelection {
    /// Refuses a stated selection for a call that is about one satellite.
    fn refuse_beside(&self, reason: &'static str) -> Result<(), SatelliteEventError> {
        match self {
            Self::All => Ok(()),
            Self::System(_) | Self::Satellites(_) => Err(SatelliteEventError::InvalidOption {
                field: "satellites",
                reason,
            }),
        }
    }
}

impl SatelliteSelection {
    pub(crate) fn contains(&self, satellite: GnssSatelliteId) -> bool {
        match self {
            Self::All => true,
            Self::System(system) => satellite.system == *system,
            Self::Satellites(list) => list.contains(&satellite),
        }
    }
}

/// Failure of an event detector or of the recovery helper.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SatelliteEventError {
    /// No product was supplied.
    #[error("no product supplied")]
    NoProducts,
    /// The supplied series holds no sample.
    #[error("the series holds no sample")]
    EmptySeries,
    /// Two products, or two reports, are in different time scales.
    #[error("time scales differ: {first:?} and {other:?}")]
    MixedTimeScales {
        /// Time scale of the first product or report.
        first: TimeScale,
        /// The differing time scale.
        other: TimeScale,
    },
    /// An option value is outside its accepted domain.
    #[error("invalid {field}: {reason}")]
    InvalidOption {
        /// Option field name.
        field: &'static str,
        /// Why it is refused.
        reason: &'static str,
    },
    /// A sample of a supplied series cannot be used.
    #[error("sample {index} is refused: {reason}")]
    InvalidSample {
        /// Index of the sample in the supplied slice.
        index: usize,
        /// Why it is refused.
        reason: &'static str,
    },
    /// The hold-out tolerance is refused by the continuity check.
    #[error(transparent)]
    Continuity(#[from] ContinuityOptionsError),
    /// The orbit fit across a gap refuses [`GapFitOptions::fit`] under
    /// [`GapFitOptions::validity`].
    ///
    /// Options that no samples can be fitted with are refused before the
    /// products are read, with or without a gap. Fixed space weather that is
    /// negative or not finite is refused only when the fit of a gap reads it,
    /// for a satellite between the drag cutoff altitude and 1000 km: the same
    /// options are accepted for a series without such a gap.
    #[error("orbit fit across gaps refused: {0}")]
    GapFitOptions(#[source] OrbitFitOptionsError),
    /// The event has no end, so nothing follows it yet.
    #[error("the event of {satellite} has not ended")]
    EventNotEnded {
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// The broadcast product holds no healthy data set transmitted after the
    /// event.
    #[error("no healthy broadcast data set follows the event of {satellite}")]
    NoPostEventEphemeris {
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// The requested seed epoch is farther from the data set's reference epoch
    /// than the data set is used.
    #[error(
        "seed epoch {epoch_j2000_s} s is {distance_s} s from toe, beyond the {limit_s} s limit"
    )]
    SeedEpochOutsideEphemeris {
        /// The requested epoch, seconds since J2000.
        epoch_j2000_s: f64,
        /// Its distance from the reference epoch, seconds.
        distance_s: f64,
        /// The limit, seconds.
        limit_s: f64,
    },
    /// The broadcast records of this system are not examined.
    #[error("broadcast records of {0:?} are not examined")]
    UnsupportedSystem(GnssSystem),
    /// The post-event data set gives no finite state at the seed epoch.
    #[error("the broadcast data set of {satellite} gives no state at the seed epoch")]
    SeedStateUnavailable {
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// An event supplied by the caller has invalid bounds, satellite or
    /// evidence.
    #[error("event of {satellite} is refused: {reason}")]
    InvalidEvent {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Why it is refused.
        reason: &'static str,
    },
    /// A timeline supplied by the caller has invalid bounds, spans or
    /// satellite identifier.
    #[error("timeline of {satellite} is refused: {reason}")]
    InvalidTimeline {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Why it is refused.
        reason: &'static str,
    },
    /// A computed quantity exceeds the finite range of `f64`.
    #[error("cannot represent {quantity} of {satellite} as a finite number")]
    NumericOverflow {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// What overflowed.
        quantity: &'static str,
    },
}
