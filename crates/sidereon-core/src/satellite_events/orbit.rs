//! Maneuvers from a series of SP3 products.

use std::collections::BTreeMap;

use crate::astro::time::ValidityMode;
use crate::id::GnssSatelliteId;
use crate::orbit_determination::{
    check_fit_options, fit_precise_ephemeris_sample_orbit_with_validity, unusable_weather,
    OrbitFitOptions,
};
use crate::sp3::{
    hold_out_predictions, ContinuityOptions, HoldOutVerdict, OrbitResidualTolerance,
    PreciseEphemerisSample, Sp3, UntestedSampleReason, DEFAULT_GAP_THRESHOLD_FACTOR,
};

#[cfg(all(test, sidereon_repo_tests))]
use super::series::ProductSeries;
use super::series::{self, SeriesRecord};
use super::{
    EventEvidence, SatelliteEvent, SatelliteEventError, SatelliteEventKind, SatelliteEventReport,
    SatelliteSelection, SatelliteTimeline, UntestedInterval, UntestedReason,
};

/// Bound on the separation of two products at a shared epoch, meters. See
/// [`Sp3OrbitEventOptions::product_disagreement_bound_m`].
pub(super) const DEFAULT_PRODUCT_DISAGREEMENT_BOUND_M: f64 = 10.0;

/// Fewest prediction nodes on each side of a held-out sample for its residual
/// to count: the five the interpolator's eleven-node stencil has on each side
/// of a sample it is centered on.
///
/// Nearer an end of a run the stencil slides inward and the held-out sample
/// sits near or beyond its last node. The prediction is then an extrapolation,
/// and on an unperturbed arc it misses by meters: the IGS final GPS orbits of
/// 2024-01-04 to 2024-01-06 give up to 4 m at the ends of the series for
/// satellites that did nothing.
pub(super) const HOLD_OUT_MIN_NODES_EACH_SIDE: usize = 5;

/// Samples on each side of a counted hold-out residual over the tolerance
/// that bound the discontinuity behind it.
///
/// A position step between two samples leaves about half its size at each of
/// the two. A velocity change at a sample leaves a third of the displacement
/// it adds in one interval at that sample. A velocity change between two
/// samples is a step and a kink of opposite effect at the samples around it:
/// midway they nearly cancel there, and the largest residual, an eighth of
/// that displacement, falls at the second sample after the change. Over the
/// steps, the velocity changes and the mixes of the two that the module tests
/// scan, the largest residual stays within two samples of the discontinuity.
pub(super) const HOLD_OUT_BRACKET_SAMPLES: usize = 2;

/// Farthest an epoch the hold-out predictions name may lie from the series
/// epoch it is, seconds. The predictions place epochs on the continuity
/// check's axis, which agrees with the series axis to rounding.
const AXIS_MATCH_S: f64 = 1.0e-6;

/// Span of samples the arc fit takes on each side of a gap, seconds.
pub(super) const DEFAULT_GAP_FIT_SIDE_S: f64 = 6.0 * crate::constants::SECONDS_PER_HOUR;

/// Fewest samples on each side of a gap for the arc fit. Six unknowns need two
/// positions; nine positions a side leave the fit forty-eight residual
/// components beyond them and span two hours of a 15-minute product.
pub(super) const DEFAULT_GAP_FIT_MIN_SIDE_SAMPLES: usize = 9;

/// Longest gap the arc fit is run across, seconds.
pub(super) const DEFAULT_GAP_FIT_MAX_GAP_S: f64 = 2.0 * crate::constants::SECONDS_PER_DAY;

/// Bound on the three-dimensional RMS residual of the arc fit, meters. See
/// [`GapFitOptions::bound_m`].
pub(super) const DEFAULT_GAP_FIT_BOUND_M: f64 = 500.0;

/// The arc-fit test across a gap in a satellite's position series.
///
/// A product that omits a satellite while it maneuvers leaves a gap with a
/// well-formed arc on each side. One orbit is fitted through the samples on
/// both sides ([`fit_precise_ephemeris_sample_orbit_with_validity`]); the two
/// sides belong to one ballistic arc only if that fit leaves residuals at the
/// level of the force model.
///
/// A fit over the bound shows only that its samples do not belong to one
/// ballistic arc, and does not say where among them the discontinuity lies:
/// across a longer gap a small velocity change inside the examined samples on
/// one side can fail the fit while staying under the hold-out tolerance. The
/// event therefore runs from the first fitted sample to the last.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GapFitOptions {
    /// Span of samples taken on each side of the gap, seconds. Default six
    /// hours, half a GNSS MEO revolution, which fixes the orbit's plane and
    /// period on each side.
    pub side_s: f64,
    /// Fewest samples on each side. Default nine.
    pub min_side_samples: usize,
    /// Longest gap tested, seconds. Default two days. Across a longer gap the
    /// residual of an unperturbed arc approaches the bound and the test is not
    /// run; the gap is listed in [`SatelliteTimeline::untested`].
    pub max_gap_s: f64,
    /// Bound on the three-dimensional RMS residual of the fit, meters.
    ///
    /// Default 500 m. The residual of an unperturbed arc is what the default
    /// force model leaves out, which grows with the span. Measured on the IGS
    /// final products of 2024-01-04 to 2024-01-06, with the fifteen-hour gap
    /// those products leave for G03 cut into every other GPS satellite, one
    /// orbit fits the thirty unperturbed satellites to between 35 m and 90 m
    /// (the module tests pin G04 at 35 m and G05 at 52 m), and leaves 2818 m
    /// across the documented G03 maneuver of 2024-01-05 (NANU 2023075 and
    /// 2024001, a 0.2 m/s change). The bound is five and a half times the
    /// largest unperturbed residual and as far below the maneuver. By
    /// proportion, a velocity change under about 4 cm/s across such a gap
    /// stays below it.
    pub bound_m: f64,
    /// Options of the orbit fit. Default [`OrbitFitOptions::default`].
    ///
    /// Options no samples can be fitted with, such as space weather without
    /// drag or a tide force without a body-fixed frame provider, are
    /// [`SatelliteEventError::GapFitOptions`], also when the series has no
    /// gap. Fixed space weather that is negative or not finite is the same
    /// error only when the fit of a gap reads it, for a satellite between the
    /// drag cutoff altitude and 1000 km.
    pub fit: OrbitFitOptions,
    /// UT1 policy of the fit. Default [`ValidityMode::Permissive`], so a
    /// series outside the UT1 table is tested with the long-term UT1: a
    /// constant error in UT1 turns both sides of the gap about the pole alike
    /// and does not separate them. A body-fixed frame provider in the fit's
    /// propagation context must have the same mode.
    pub validity: ValidityMode,
}

impl Default for GapFitOptions {
    fn default() -> Self {
        Self {
            side_s: DEFAULT_GAP_FIT_SIDE_S,
            min_side_samples: DEFAULT_GAP_FIT_MIN_SIDE_SAMPLES,
            max_gap_s: DEFAULT_GAP_FIT_MAX_GAP_S,
            bound_m: DEFAULT_GAP_FIT_BOUND_M,
            fit: OrbitFitOptions::default(),
            validity: ValidityMode::Permissive,
        }
    }
}

/// Options of [`sp3_orbit_events`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Sp3OrbitEventOptions {
    /// Satellites examined. Default all.
    pub satellites: SatelliteSelection,
    /// Bound on the separation of two products at a shared epoch, meters;
    /// `None` skips the comparison.
    ///
    /// Default 10 m. The IGS states the accuracy of its orbits as about 5 cm
    /// for the predicted half of the ultra-rapid product and 2.5 cm for the
    /// rapid and final products; the IGS ultra-rapid products issued at
    /// 2026-05-11 18:00 and 2026-05-12 00:00 differ by at most 8.5 cm over the
    /// epochs they share, which the module tests pin. Ten meters is more than
    /// a hundred times that, and a 1 mm/s velocity change displaces a
    /// satellite by as much within three hours. The bound is reached that long
    /// after the change, so the event is not dated by the last epoch at which
    /// the two products agree: see [`sp3_orbit_events`].
    pub product_disagreement_bound_m: Option<f64>,
    /// Flat tolerance on the hold-out interpolation residual, meters. Default
    /// `None`: the residual is judged by
    /// [`Self::orbit_residual_tolerance`]. A stated flat tolerance is used
    /// instead of it.
    ///
    /// A flat tolerance does not know the interpolation error, which grows with
    /// the spacing and the eccentricity. For the samples that count here it is
    /// about a decimeter at most at 900 s for the nearly circular GNSS orbits,
    /// but up to 20 m for Galileo E14 and E18, with an eccentricity of 0.16:
    /// a tolerance below that reports events they did not have.
    pub hold_out_tolerance_m: Option<f64>,
    /// Tolerance on the hold-out interpolation residual that follows the orbit
    /// of the satellite, the one of
    /// [`ContinuityOptions::for_orbit_class`](crate::ephemeris::ContinuityOptions::for_orbit_class):
    /// 0.2 m and a bound on the interpolation error. `None` without a
    /// [`Self::hold_out_tolerance_m`] skips the check.
    ///
    /// Where the tolerance is above [`OrbitResidualTolerance::maximum_m`],
    /// only a residual above it is an event. Any other sample says nothing
    /// there, and the span is listed with
    /// [`UntestedReason::ToleranceAboveMaximum`]: at 900 s that is the case for
    /// E14 and E18. A satellite without orbit limits is listed with
    /// [`UntestedReason::NoOrbitLimits`]. The spans at the ends of a run are
    /// listed with [`UntestedReason::RunEnd`] under either tolerance.
    pub orbit_residual_tolerance: Option<OrbitResidualTolerance>,
    /// The arc-fit test across gaps; `None` skips it.
    pub gap_fit: Option<GapFitOptions>,
}

impl Default for Sp3OrbitEventOptions {
    fn default() -> Self {
        Self {
            satellites: SatelliteSelection::All,
            product_disagreement_bound_m: Some(DEFAULT_PRODUCT_DISAGREEMENT_BOUND_M),
            hold_out_tolerance_m: None,
            orbit_residual_tolerance: Some(OrbitResidualTolerance::default()),
            gap_fit: Some(GapFitOptions::default()),
        }
    }
}

impl Sp3OrbitEventOptions {
    fn validate(&self) -> Result<(), SatelliteEventError> {
        if let Some(bound_m) = self.product_disagreement_bound_m {
            positive("product_disagreement_bound_m", bound_m)?;
        }
        if let Some(gap_fit) = &self.gap_fit {
            positive("gap_fit.side_s", gap_fit.side_s)?;
            positive("gap_fit.max_gap_s", gap_fit.max_gap_s)?;
            positive("gap_fit.bound_m", gap_fit.bound_m)?;
            if gap_fit.min_side_samples < 2 {
                return Err(SatelliteEventError::InvalidOption {
                    field: "gap_fit.min_side_samples",
                    reason: "fewer than two",
                });
            }
            check_fit_options(&gap_fit.fit, gap_fit.validity)
                .map_err(SatelliteEventError::GapFitOptions)?;
        }
        Ok(())
    }
}

pub(super) fn positive(field: &'static str, value: f64) -> Result<(), SatelliteEventError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(SatelliteEventError::InvalidOption {
            field,
            reason: "not a positive finite number",
        })
    }
}

/// Maneuvers of the selected satellites over a series of SP3 products.
///
/// `products` is the series in any order; it is ranked by first epoch. Four
/// tests run for each satellite, each controlled by its option:
///
/// 1. **Flags.** A run of records with the maneuver flag `M` is one event,
///    after the epoch before the run and at or before its last flagged epoch,
///    as the SP3 format defines the flag.
/// 2. **Product disagreement.** Where two products hold the satellite at one
///    epoch, their separation is compared with
///    [`Sp3OrbitEventOptions::product_disagreement_bound_m`]. A product that
///    predicted through a maneuver departs from the product that observed it,
///    and the event ends at the first shared epoch at which the two differ. A
///    small velocity change takes hours to open the bound, so the last epoch
///    at which the two agree can follow the maneuver and does not date it.
///    The event starts at the last earlier epoch at which the predicting
///    product still held an observed orbit: the product whose orbit carries
///    the SP3 orbit-predicted flag where the two first differ, or, when both
///    carry it there, the one whose observed orbits end first. When that
///    product is predicted at every earlier epoch, or neither orbit carries
///    the flag, the pair does not date the event. It then starts at the first
///    epoch the two products share; a departure that began before that epoch
///    is not ruled out.
/// 3. **Hold-out residual.** The satellite's position series, one record per
///    epoch (an observed orbit before a predicted one, then the later
///    product), is put through the hold-out predictions of
///    [`check_continuity`](crate::ephemeris::check_continuity): each sample is
///    predicted from its neighbours and compared with the stored record. A
///    kink or a step, within a product or where two products meet, leaves
///    residuals in proportion to its size at the samples around it. Only a
///    prediction with five nodes on each side of the sample counts; nearer an
///    end of a run the prediction extrapolates and misses by meters on an
///    unperturbed arc. A residual over the tolerance places the event within
///    two samples of the one it was found at, on either side, and
///    neighbouring residuals are one event: a velocity change midway between
///    two samples shows most at the second sample after it. An interval is
///    examined when the two samples on each side of it are counted. The
///    others, ten at each end of a long run, are listed in
///    [`SatelliteTimeline::untested`] with [`UntestedReason::RunEnd`], or with
///    the reason for which a prediction says nothing about its sample (see
///    [`Sp3OrbitEventOptions::orbit_residual_tolerance`]). A discontinuity at an end reaches fewer counted predictions, the farther in
///    only through the far nodes of their stencils and at under a tenth of
///    its size. An event whose residuals run up to the last counted samples
///    is extended over the nodes its predictions used, which reach the end of
///    the run, and a smaller discontinuity there is not found.
/// 4. **Arc fit across gaps.** Where the series skips more than one and a half
///    times its spacing, one orbit is fitted through both sides
///    ([`GapFitOptions`]). A fit over the bound shows only that its samples do
///    not belong to one ballistic arc, so the event runs from the first fitted
///    sample to the last. When the hold-out check also reports an event among
///    those samples, the two overlap and become one event carrying both pieces
///    of evidence. A gap that cannot be tested is listed in
///    [`SatelliteTimeline::untested`]. [`GapFitOptions::fit`] that no samples
///    can be fitted with, or with fixed space weather that the fit of a gap
///    reads and refuses, is [`SatelliteEventError::GapFitOptions`].
///
/// An orbit discontinuity no flag announced is reported as a
/// [`SatelliteEventKind::Maneuver`]: for fitting, the two are the same.
pub fn sp3_orbit_events(
    products: &[&Sp3],
    options: &Sp3OrbitEventOptions,
) -> Result<SatelliteEventReport, SatelliteEventError> {
    options.validate()?;
    let mut continuity = ContinuityOptions::new(None, options.hold_out_tolerance_m)?;
    continuity.orbit_residual_tolerance = options.orbit_residual_tolerance.clone();
    continuity.validate()?;
    let hold_out =
        options.hold_out_tolerance_m.is_some() || options.orbit_residual_tolerance.is_some();
    let series = series::collect(products, &options.satellites)?;

    let mut satellites = BTreeMap::new();
    for (&satellite, records) in &series.satellites {
        let Some((first_s, last_s)) = series::epoch_bounds(records, |record| {
            record.position_m.is_some() || record.flags.maneuver
        }) else {
            continue;
        };
        let mut events = Vec::new();
        let mut untested = Vec::new();

        for (before_s, last_flagged_s, count) in
            series::flag_runs(&series, records, |flags| flags.maneuver)
        {
            events.push(SatelliteEvent::new(
                satellite,
                SatelliteEventKind::Maneuver,
                before_s,
                Some(last_flagged_s),
                vec![EventEvidence::Sp3ManeuverFlag { records: count }],
            ));
        }

        let positions = series::preferred_positions(records);
        let epochs_s: Vec<f64> = positions.iter().map(|record| record.epoch_s).collect();
        let nominal_s = series::nominal_spacing_s(&epochs_s);

        if let Some(bound_m) = options.product_disagreement_bound_m {
            events.extend(product_disagreements(
                satellite, records, &epochs_s, nominal_s, bound_m,
            )?);
        }
        if hold_out {
            hold_out_events(
                satellite,
                &positions,
                nominal_s,
                &continuity,
                &mut events,
                &mut untested,
            );
            match (positions.first(), positions.last()) {
                (Some(p_first), Some(p_last)) => {
                    if first_s < p_first.epoch_s {
                        untested.push(UntestedInterval {
                            start_j2000_s: first_s,
                            end_j2000_s: p_first.epoch_s,
                            reason: UntestedReason::RunEnd,
                        });
                    }
                    if p_last.epoch_s < last_s {
                        untested.push(UntestedInterval {
                            start_j2000_s: p_last.epoch_s,
                            end_j2000_s: last_s,
                            reason: UntestedReason::RunEnd,
                        });
                    }
                }
                _ if first_s < last_s => {
                    untested.push(UntestedInterval {
                        start_j2000_s: first_s,
                        end_j2000_s: last_s,
                        reason: UntestedReason::RunEnd,
                    });
                }
                _ => {}
            }
        }
        if let (Some(gap_fit), Some(nominal_s)) = (&options.gap_fit, nominal_s) {
            gap_fit_events(
                satellite,
                &positions,
                nominal_s,
                gap_fit,
                &mut events,
                &mut untested,
            )?;
        }

        satellites.insert(
            satellite,
            SatelliteTimeline::new(satellite, first_s, last_s, events, untested),
        );
    }
    Ok(SatelliteEventReport::new(series.time_scale, satellites))
}

fn distance_m(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let direct = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if direct.is_finite() {
        return Some(direct);
    }
    let (scaled_d, factor) = if d.iter().all(|v| v.is_finite()) {
        (d, 1.0)
    } else {
        (
            [
                a[0] * 0.5 - b[0] * 0.5,
                a[1] * 0.5 - b[1] * 0.5,
                a[2] * 0.5 - b[2] * 0.5,
            ],
            2.0,
        )
    };
    let max = scaled_d[0]
        .abs()
        .max(scaled_d[1].abs())
        .max(scaled_d[2].abs());
    if !max.is_finite() {
        return None;
    }
    if max == 0.0 {
        return Some(0.0);
    }
    let u = [scaled_d[0] / max, scaled_d[1] / max, scaled_d[2] / max];
    let norm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    let dist = (norm * max) * factor;
    dist.is_finite().then_some(dist)
}

/// One epoch two products share for a satellite.
struct SharedEpoch {
    epoch_s: f64,
    separation_m: f64,
    /// Whether the orbit there is predicted, in the earlier product and in
    /// the later one.
    predicted: [bool; 2],
}

/// Events from pairs of products that hold the satellite at shared epochs.
///
/// The event ends at the first shared epoch at which the two products are
/// farther apart than the bound. Its start is the last earlier epoch at which
/// the product that predicted through it still held an observed orbit: the
/// separation of a prediction grows from the event on, so the last shared
/// epoch under the bound can follow the event by hours. Where no such epoch
/// exists the start is the first epoch the pair shares, and failing that the
/// epoch of the series before the disagreement.
fn product_disagreements(
    satellite: GnssSatelliteId,
    records: &[SeriesRecord],
    epochs_s: &[f64],
    nominal_s: Option<f64>,
    bound_m: f64,
) -> Result<Vec<SatelliteEvent>, SatelliteEventError> {
    // (earlier product, later product) -> their shared epochs, ascending.
    let mut shared: BTreeMap<(usize, usize), Vec<SharedEpoch>> = BTreeMap::new();
    let with_position: Vec<(&SeriesRecord, [f64; 3])> = records
        .iter()
        .filter_map(|record| record.position_m.map(|position| (record, position)))
        .collect();
    let mut start = 0;
    while start < with_position.len() {
        let epoch_s = with_position[start].0.epoch_s;
        let mut end = start + 1;
        while end < with_position.len() && with_position[end].0.epoch_s == epoch_s {
            end += 1;
        }
        for i in start..end {
            for j in i + 1..end {
                let (a, a_position) = with_position[i];
                let (b, b_position) = with_position[j];
                if a.product == b.product {
                    continue;
                }
                let (earlier, later) = if a.product < b.product {
                    (a, b)
                } else {
                    (b, a)
                };
                let separation_m = distance_m(a_position, b_position).ok_or(
                    SatelliteEventError::NumericOverflow {
                        satellite,
                        quantity: "product_disagreement_separation_m",
                    },
                )?;
                shared
                    .entry((earlier.product, later.product))
                    .or_default()
                    .push(SharedEpoch {
                        epoch_s,
                        separation_m,
                        predicted: [earlier.flags.orbit_predicted, later.flags.orbit_predicted],
                    });
            }
        }
        start = end;
    }

    let mut events = Vec::new();
    for (&(earlier, later), epochs) in &shared {
        let Some(first_apart) = epochs.iter().position(|epoch| epoch.separation_m > bound_m) else {
            continue;
        };
        let apart = &epochs[first_apart];
        let apart_s = apart.epoch_s;
        // The last epoch before the disagreement at which a product still held
        // an observed orbit.
        let last_observed_s = |product: usize| {
            records
                .iter()
                .rev()
                .find(|record| {
                    record.product == product
                        && record.position_m.is_some()
                        && !record.flags.orbit_predicted
                        && record.epoch_s < apart_s
                })
                .map(|record| record.epoch_s)
        };
        let observed_s = match apart.predicted {
            [true, false] => last_observed_s(earlier),
            [false, true] => last_observed_s(later),
            // Both predict: the one whose observed orbits end first is the
            // one that did not see the event.
            [true, true] => last_observed_s(earlier)
                .zip(last_observed_s(later))
                .map(|(earlier_s, later_s)| earlier_s.min(later_s)),
            // Neither is marked as a prediction, so neither says which of
            // them departed or from when.
            [false, false] => None,
        };
        let before_s = observed_s
            .or_else(|| (first_apart > 0).then(|| epochs[0].epoch_s))
            .or_else(|| epochs_s.iter().copied().rfind(|&epoch_s| epoch_s < apart_s))
            .or_else(|| {
                nominal_s
                    .map(|nominal_s| apart_s - nominal_s)
                    .filter(|before_s| before_s.is_finite())
            })
            .unwrap_or(apart_s);
        let largest_m = epochs
            .iter()
            .map(|epoch| epoch.separation_m)
            .fold(0.0, f64::max);
        events.push(SatelliteEvent::new(
            satellite,
            SatelliteEventKind::Maneuver,
            before_s,
            Some(apart_s),
            vec![EventEvidence::ProductDisagreement {
                separation_m: largest_m,
                bound_m,
            }],
        ));
    }
    Ok(events)
}

fn samples_of(satellite: GnssSatelliteId, records: &[SeriesRecord]) -> Vec<PreciseEphemerisSample> {
    records
        .iter()
        .filter_map(|record| {
            record.position_m.map(|position| {
                PreciseEphemerisSample::new(satellite, record.instant, position, None)
            })
        })
        .collect()
}

/// Whether two consecutive samples of a series lie a gap apart.
fn is_gap(earlier: &SeriesRecord, later: &SeriesRecord, nominal_s: f64) -> bool {
    let dt = later.epoch_s - earlier.epoch_s;
    let threshold = DEFAULT_GAP_THRESHOLD_FACTOR * nominal_s;
    if dt.is_finite() && threshold.is_finite() {
        dt > threshold
    } else {
        (later.epoch_s * 0.5 - earlier.epoch_s * 0.5)
            > DEFAULT_GAP_THRESHOLD_FACTOR * (nominal_s * 0.5)
    }
}

/// Counted hold-out residuals over the tolerance that neighbour one another:
/// one event.
struct ResidualChain {
    /// Series index of the first and of the last sample with such a residual.
    first: usize,
    last: usize,
    /// The largest residual, meters, and the tolerance of its sample.
    largest_m: f64,
    tolerance_m: f64,
    /// Earliest and latest node any of the chain's predictions used, on the
    /// series axis.
    first_node_s: f64,
    last_node_s: f64,
}

/// Events and untested spans from the hold-out predictions of one satellite's
/// position series.
///
/// A prediction counts when it had at least [`HOLD_OUT_MIN_NODES_EACH_SIDE`]
/// nodes on each side of the sample and its residual can be judged. A counted residual over the tolerance
/// places the discontinuity within [`HOLD_OUT_BRACKET_SAMPLES`] samples of
/// the one it was found at. Such residuals whose intervals overlap or touch
/// are one event, over the union of the intervals, with the largest residual.
///
/// That placement holds while the samples around the discontinuity are
/// counted. Past the last counted sample of a run a discontinuity reaches the
/// counted predictions only through the far nodes of their stencils, and the
/// residuals it leaves end at the last counted samples, not around it. An
/// event with fewer than two counted samples beyond its last residual on a
/// side is therefore extended on that side to the farthest node its
/// predictions used: whatever moved those predictions lies within their
/// stencils. Two samples, not one, because the residuals of a distant
/// discontinuity do not fall off sample by sample: the hold-out keeps every
/// other sample, so a sample and its neighbour are predicted from different
/// nodes, and the nearer of the two can be the one left under the tolerance.
///
/// An interval between two consecutive samples of a run is examined when its
/// two samples and the next on each side are all counted: the four samples
/// within [`HOLD_OUT_BRACKET_SAMPLES`] of a discontinuity inside it, where
/// that discontinuity shows most. The rest are listed as untested.
fn hold_out_events(
    satellite: GnssSatelliteId,
    positions: &[SeriesRecord],
    nominal_s: Option<f64>,
    continuity: &ContinuityOptions,
    events: &mut Vec<SatelliteEvent>,
    untested: &mut Vec<UntestedInterval>,
) {
    let samples = samples_of(satellite, positions);
    // The predictions name epochs on the check's axis; place them on the
    // nearest matching sample of the series axis so closely spaced epochs
    // (< AXIS_MATCH_S) do not collapse onto an earlier sample.
    let index_of = |epoch_s: f64| {
        let right = positions.partition_point(|record| record.epoch_s < epoch_s);
        let left = right.checked_sub(1);
        [left, Some(right)]
            .into_iter()
            .flatten()
            .filter_map(|index| {
                let record = positions.get(index)?;
                let diff = (record.epoch_s - epoch_s).abs();
                (diff <= AXIS_MATCH_S).then_some((index, diff))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|(index, _)| index)
    };
    let on_axis =
        |epoch_s: f64| index_of(epoch_s).map_or(epoch_s, |index| positions[index].epoch_s);

    let mut counted = vec![false; positions.len()];
    // Why a prediction with enough nodes says nothing about its sample.
    let mut not_judged: Vec<Option<UntestedReason>> = vec![None; positions.len()];
    let mut chains: Vec<ResidualChain> = Vec::new();
    for prediction in hold_out_predictions(&samples, continuity) {
        let epoch_s = prediction.epoch_j2000_s;
        let nodes = &prediction.node_epochs_j2000_s;
        let before = nodes.iter().filter(|node_s| **node_s < epoch_s).count();
        let after = nodes.iter().filter(|node_s| **node_s > epoch_s).count();
        if before < HOLD_OUT_MIN_NODES_EACH_SIDE || after < HOLD_OUT_MIN_NODES_EACH_SIDE {
            continue;
        }
        let (Some(index), Some(&first_node_s), Some(&last_node_s)) =
            (index_of(epoch_s), nodes.first(), nodes.last())
        else {
            continue;
        };
        if !prediction.residual_m.is_finite() {
            continue;
        }
        let tolerance_m = match prediction.verdict {
            HoldOutVerdict::NotJudged(reason) => {
                not_judged[index] = Some(match reason {
                    UntestedSampleReason::ToleranceAboveMaximum { .. } => {
                        UntestedReason::ToleranceAboveMaximum
                    }
                    UntestedSampleReason::NoOrbitLimits => UntestedReason::NoOrbitLimits,
                    UntestedSampleReason::NoPrediction | UntestedSampleReason::OutsideNodes => {
                        UntestedReason::RunEnd
                    }
                });
                continue;
            }
            HoldOutVerdict::Passed => {
                counted[index] = true;
                continue;
            }
            HoldOutVerdict::Exceeds { tolerance_m } => tolerance_m,
        };
        counted[index] = true;
        let (first_node_s, last_node_s) = (on_axis(first_node_s), on_axis(last_node_s));
        match chains.last_mut() {
            Some(chain) if index <= chain.last + 2 * HOLD_OUT_BRACKET_SAMPLES => {
                chain.last = chain.last.max(index);
                if prediction.residual_m > chain.largest_m {
                    chain.largest_m = prediction.residual_m;
                    chain.tolerance_m = tolerance_m;
                }
                chain.first_node_s = chain.first_node_s.min(first_node_s);
                chain.last_node_s = chain.last_node_s.max(last_node_s);
            }
            _ => chains.push(ResidualChain {
                first: index,
                last: index,
                largest_m: prediction.residual_m,
                tolerance_m,
                first_node_s,
                last_node_s,
            }),
        }
    }

    let is_counted =
        |index: Option<usize>| index.is_some_and(|index| counted.get(index) == Some(&true));
    for chain in chains {
        let before = chain.first.saturating_sub(HOLD_OUT_BRACKET_SAMPLES);
        let after = (chain.last + HOLD_OUT_BRACKET_SAMPLES).min(positions.len() - 1);
        let (before_s, after_s) = (positions[before].epoch_s, positions[after].epoch_s);
        let closed_before =
            is_counted(chain.first.checked_sub(1)) && is_counted(chain.first.checked_sub(2));
        let closed_after = is_counted(Some(chain.last + 1)) && is_counted(Some(chain.last + 2));
        let start_s = if closed_before {
            before_s
        } else {
            before_s.min(chain.first_node_s)
        };
        let end_s = if closed_after {
            after_s
        } else {
            after_s.max(chain.last_node_s)
        };
        events.push(SatelliteEvent::new(
            satellite,
            SatelliteEventKind::Maneuver,
            start_s,
            Some(end_s),
            vec![EventEvidence::HoldOutResidual {
                residual_m: chain.largest_m,
                tolerance_m: chain.tolerance_m,
            }],
        ));
    }

    let Some(nominal_s) = nominal_s else {
        return;
    };
    // Why the interval after sample `earlier` is not examined, `None` if it is.
    let unexamined = |earlier: usize| {
        let Some(first) = (earlier + 1).checked_sub(HOLD_OUT_BRACKET_SAMPLES) else {
            return Some(UntestedReason::RunEnd);
        };
        let mut reason = None;
        for index in first..=earlier + HOLD_OUT_BRACKET_SAMPLES {
            if !is_counted(Some(index)) {
                match not_judged.get(index).copied().flatten() {
                    Some(found) => reason = reason.or(Some(found)),
                    None => return Some(UntestedReason::RunEnd),
                }
            }
        }
        reason
    };
    // Maximal runs of consecutive intervals that are not examined for one
    // reason. A gap is the arc fit's to test and ends a run.
    let mut span: Option<(usize, usize, UntestedReason)> = None;
    let mut close = |span: &mut Option<(usize, usize, UntestedReason)>| {
        untested.extend(span.take().map(|(first, last, reason)| UntestedInterval {
            start_j2000_s: positions[first].epoch_s,
            end_j2000_s: positions[last].epoch_s,
            reason,
        }));
    };
    for (earlier, pair) in positions.windows(2).enumerate() {
        match unexamined(earlier) {
            Some(reason) if !is_gap(&pair[0], &pair[1], nominal_s) => {
                if span.is_some_and(|(_, _, running)| running != reason) {
                    close(&mut span);
                }
                span = Some((
                    span.map_or(earlier, |(first, _, _)| first),
                    earlier + 1,
                    reason,
                ));
            }
            _ => close(&mut span),
        }
    }
    close(&mut span);
}

/// One orbit fitted across a gap of a position series.
struct GapFitResult {
    first_s: f64,
    #[cfg(all(test, sidereon_repo_tests))]
    before_s: f64,
    #[cfg(all(test, sidereon_repo_tests))]
    after_s: f64,
    last_s: f64,
    samples: usize,
    rms_3d_m: f64,
}

/// Fit one orbit across every gap of one satellite's position series that
/// `options` accepts, listing every gap that cannot be tested in `untested`.
///
/// A fit that fails on its samples leaves its gap untested. One that fails on
/// fixed space weather no density can be computed from ends the call: the
/// options check leaves those values to the fits that read them.
fn fit_gaps(
    satellite: GnssSatelliteId,
    positions: &[SeriesRecord],
    nominal_s: f64,
    options: &GapFitOptions,
    untested: &mut Vec<UntestedInterval>,
) -> Result<Vec<GapFitResult>, SatelliteEventError> {
    let is_gap = |pair: &[SeriesRecord]| is_gap(&pair[0], &pair[1], nominal_s);
    let mut fits = Vec::new();
    for after in 1..positions.len() {
        let before = after - 1;
        if !is_gap(&positions[before..=after]) {
            continue;
        }
        let (before_s, after_s) = (positions[before].epoch_s, positions[after].epoch_s);
        let mut skip = |reason| {
            untested.push(UntestedInterval {
                start_j2000_s: before_s,
                end_j2000_s: after_s,
                reason,
            });
        };
        if after_s - before_s > options.max_gap_s {
            skip(UntestedReason::GapTooLong);
            continue;
        }
        // The contiguous run that ends at the gap, and the one that starts
        // after it, each cut to the configured span.
        let mut first = before;
        while first > 0
            && !is_gap(&positions[first - 1..=first])
            && before_s - positions[first - 1].epoch_s <= options.side_s
        {
            first -= 1;
        }
        let mut last = after;
        while last + 1 < positions.len()
            && !is_gap(&positions[last..=last + 1])
            && positions[last + 1].epoch_s - after_s <= options.side_s
        {
            last += 1;
        }
        if before - first + 1 < options.min_side_samples
            || last - after + 1 < options.min_side_samples
        {
            skip(UntestedReason::TooFewSamples);
            continue;
        }
        let samples = samples_of(satellite, &positions[first..=last]);
        let rms_3d_m = match fit_precise_ephemeris_sample_orbit_with_validity(
            &samples,
            satellite,
            &options.fit,
            options.validity,
        ) {
            Ok(fit) => fit.value.fits.get(&satellite).map(|fit| fit.fit_rms_3d_m),
            Err(error) => match unusable_weather(&error, &options.fit) {
                Some(refusal) => return Err(SatelliteEventError::GapFitOptions(refusal)),
                None => None,
            },
        }
        .filter(|rms_3d_m| rms_3d_m.is_finite());
        let Some(rms_3d_m) = rms_3d_m else {
            skip(UntestedReason::FitFailed);
            continue;
        };
        fits.push(GapFitResult {
            first_s: positions[first].epoch_s,
            #[cfg(all(test, sidereon_repo_tests))]
            before_s,
            #[cfg(all(test, sidereon_repo_tests))]
            after_s,
            last_s: positions[last].epoch_s,
            samples: samples.len(),
            rms_3d_m,
        });
    }
    Ok(fits)
}

/// The arc-fit test at every gap of one satellite's position series.
///
/// A fit over the bound tells only that its samples do not belong to one
/// ballistic arc, so the event runs from the first fitted sample to the last.
fn gap_fit_events(
    satellite: GnssSatelliteId,
    positions: &[SeriesRecord],
    nominal_s: f64,
    options: &GapFitOptions,
    events: &mut Vec<SatelliteEvent>,
    untested: &mut Vec<UntestedInterval>,
) -> Result<(), SatelliteEventError> {
    for fit in fit_gaps(satellite, positions, nominal_s, options, untested)? {
        if fit.rms_3d_m > options.bound_m {
            events.push(SatelliteEvent::new(
                satellite,
                SatelliteEventKind::Maneuver,
                fit.first_s,
                Some(fit.last_s),
                vec![EventEvidence::ArcFitResidual {
                    rms_3d_m: fit.rms_3d_m,
                    bound_m: options.bound_m,
                    samples: fit.samples,
                }],
            ));
        }
    }
    Ok(())
}

/// The three-dimensional RMS residual of one orbit fitted across each gap of a
/// satellite's series, with the gap's two samples, for measuring the test's
/// margin.
#[cfg(all(test, sidereon_repo_tests))]
pub(super) fn gap_fit_rms_m(
    series: &ProductSeries,
    satellite: GnssSatelliteId,
    options: &GapFitOptions,
) -> Vec<(f64, f64, f64)> {
    let Some(records) = series.satellites.get(&satellite) else {
        return Vec::new();
    };
    let positions = series::preferred_positions(records);
    let epochs_s: Vec<f64> = positions.iter().map(|record| record.epoch_s).collect();
    let Some(nominal_s) = series::nominal_spacing_s(&epochs_s) else {
        return Vec::new();
    };
    let mut untested = Vec::new();
    fit_gaps(satellite, &positions, nominal_s, options, &mut untested)
        .expect("valid fit options")
        .into_iter()
        .map(|fit| (fit.before_s, fit.after_s, fit.rms_3d_m))
        .collect()
}
