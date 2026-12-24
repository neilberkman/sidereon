//! SP3 orbit and product-clock interpolation.
//!
//! Parsed SP3 products use RTKLIB's eleven-epoch Neville interpolation,
//! rotating the metre-valued positions into the query-epoch frame. Product
//! clocks are linear between adjacent epochs and held at the product edges.
//! The orbit and clock use the retained epoch axis, including fractional
//! seconds. A contiguous satellite arc can serve an epoch beside an outage.
//!
//! Sample-backed interpolants use the same metre-valued orbit interpolation
//! on their whole-second nodes, and per-arc not-a-knot clock splines.

use crate::astro::time::model::{Instant, JulianDateSplit};

use crate::astro::time::civil::{j2000_seconds_from_split, StatedEpoch};
use crate::astro::time::{ExactEpoch, ExactEpochQuery, RtklibEpoch};
use crate::constants::{J2000_JD, KM_TO_M, OMEGA_E_DOT_RAD_S, SECONDS_PER_DAY, US_TO_S};
use crate::frame::ItrfPositionM;
use crate::id::GnssSatelliteId;
use crate::sp3::{Sp3, Sp3AccuracyValue, Sp3State};
use crate::tolerances::WHOLE_SECOND_EPS_S;
use crate::validate;
use crate::{Error, Result};

/// A position query instant held as whole seconds plus a fraction of a second, as RTKLIB's
/// `gtime_t` holds it, so a node offset `node - query` is formed exactly as RTKLIB
/// `pephpos` forms `timediff(node, time)`.
///
/// For a query made from one J2000 double the offsets equal `node - query` bit for bit,
/// since a whole-second node minus that double is exact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PreciseQuery {
    whole_s: f64,
    fraction_s: f64,
}

impl PreciseQuery {
    /// The instant `t_j2000_s`.
    pub(crate) fn at(t_j2000_s: f64) -> Self {
        let whole_s = t_j2000_s.floor();
        Self {
            whole_s,
            fraction_s: t_j2000_s - whole_s,
        }
    }

    /// The instant as one J2000 double, for node selection and coverage checks.
    pub(crate) fn j2000_s(self) -> f64 {
        self.whole_s + self.fraction_s
    }

    /// `node - query`, whole seconds first, as RTKLIB `timediff` forms it.
    pub(crate) fn offset_from(self, node_s: f64) -> f64 {
        (node_s - self.whole_s) - self.fraction_s
    }
}

/// Per-satellite precise sample nodes.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreciseSatSeries {
    /// Whole-second J2000 node axis.
    pub(super) x: Vec<f64>,
    /// Position nodes in metres.
    pub(super) positions_m: Vec<[f64; 3]>,
    /// Per-axis orbit variance outcomes aligned with position nodes.
    pub(super) position_variance_m2: Vec<[Sp3AccuracyValue; 3]>,
    /// Clock nodes as `(x_seconds, clock_us, clock_event)`.
    pub(super) clk: Vec<(f64, f64, bool)>,
    /// Clock variance outcomes aligned with clock nodes.
    pub(super) clock_variance_m2: Vec<Sp3AccuracyValue>,
}

impl PreciseSatSeries {
    pub(super) fn new() -> Self {
        Self {
            x: Vec::new(),
            positions_m: Vec::new(),
            position_variance_m2: Vec::new(),
            clk: Vec::new(),
            clock_variance_m2: Vec::new(),
        }
    }

    pub(super) fn position(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        interpolation: Sp3InterpolationOptions,
    ) -> Result<[f64; 3]> {
        interpolate_sample_position(
            sat,
            self.x.len(),
            |index| self.x[index],
            |index| self.positions_m[index],
            epoch,
            interpolation,
        )
    }
}

/// One clock sub-arc with precomputed not-a-knot cubic coefficients.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ClockSplineArc {
    /// Clock node axis for this sub-arc.
    pub(super) x: Vec<f64>,
    /// Cubic coefficient for `(query - x[i])^3`, in native microseconds.
    pub(super) c0: Vec<f64>,
    /// Cubic coefficient for `(query - x[i])^2`, in native microseconds.
    pub(super) c1: Vec<f64>,
    /// Cubic coefficient for `(query - x[i])`, in native microseconds.
    pub(super) c2: Vec<f64>,
    /// Constant coefficient, in native microseconds.
    pub(super) c3: Vec<f64>,
}

impl ClockSplineArc {
    pub(super) fn from_nodes(nodes: &[(f64, f64, bool)]) -> Self {
        let x: Vec<_> = nodes.iter().map(|node| node.0).collect();
        if nodes.len() < 2 {
            return Self {
                x,
                c0: Vec::new(),
                c1: Vec::new(),
                c2: Vec::new(),
                c3: Vec::new(),
            };
        }

        let y: Vec<_> = nodes.iter().map(|node| node.1).collect();
        let dydx = solve_not_a_knot_slopes(&x, &y);
        let (c0, c1, c2, c3) = hermite_segment_coeffs(&x, &y, &dydx);
        Self { x, c0, c1, c2, c3 }
    }
}

impl Sp3 {
    /// The product's epochs as seconds since J2000 in the file's own time scale,
    /// in days of 86,400 s. For a chronologically ordered product without a
    /// `:60` record, the values are ascending.
    ///
    /// An unmodified parsed product returns one value per epoch.
    ///
    /// The count has no value of its own for an inserted second: a UTC or
    /// GLONASST `:60` record has the value of the same fraction of the second
    /// after it, as in Unix time. `23:59:60.25` UTC and the `00:00:00.25` that
    /// follows have one value, and a `00:00:00` record after `23:59:60.25` has a
    /// smaller one. Close ordinary records can also share a binary64 value.
    /// [`Sp3::position`] with the corresponding [`Instant`] distinguishes such
    /// records; [`Sp3::position_at_j2000_seconds`] reads a shared value as the
    /// ordinary epoch.
    pub fn epochs_j2000_seconds(&self) -> Vec<f64> {
        self.epochs
            .iter()
            .enumerate()
            .filter_map(|(idx, epoch)| {
                if epoch.leap_second().is_some() {
                    sp3_epoch_j2000_seconds(self, idx, epoch)
                } else {
                    self.epoch_grid_second(idx, epoch)
                }
            })
            .collect()
    }

    /// The scalar node axis of the interpolation, ascending for a
    /// chronologically ordered product: [`Sp3::epochs_j2000_seconds`] with each
    /// `:60` record on the boundary that follows it.
    pub(crate) fn epoch_grid_seconds(&self) -> Vec<f64> {
        (0..self.epochs.len())
            .filter_map(|idx| self.epoch_grid_second_at(idx))
            .collect()
    }

    /// [`Sp3::epoch_grid_seconds`] for one epoch index: `None` for an index
    /// outside the product or an epoch that names no finite second.
    pub(crate) fn epoch_grid_second_at(&self, idx: usize) -> Option<f64> {
        self.epoch_grid_second(idx, self.epochs.get(idx)?)
    }

    pub(super) fn epoch_grid_second(&self, idx: usize, epoch: &Instant) -> Option<f64> {
        if let Some(boundary_s) =
            super::rtklib::leap_boundary_j2000_s(self.header.time_scale, epoch)
        {
            return Some(boundary_s);
        }
        sp3_epoch_j2000_seconds(self, idx, epoch)
    }

    /// Interpolate the state of `sat` at an arbitrary `epoch`.
    ///
    /// The epoch must have the time scale of the product. A UTC or GLONASS
    /// leap second uses the boundary of the following minute in the first
    /// Julian date part, with a negative fraction in the second part. Values and errors follow
    /// [`Sp3::position_at_j2000_seconds`]. A different time scale returns
    /// [`Error::InvalidInput`].
    pub fn position(&self, sat: GnssSatelliteId, epoch: Instant) -> Result<Sp3State> {
        if epoch.scale != self.header.time_scale {
            return Err(Error::InvalidInput(format!(
                "SP3 query time scale {} does not match product time scale {}",
                epoch.scale.abbrev(),
                self.header.time_scale.abbrev()
            )));
        }
        let query = super::rtklib::product_instant_epoch(self.header.time_scale, epoch)?;
        self.within_records(
            sat,
            query,
            split_rounding_s(&epoch),
            self.product_state_at(sat, query)?,
        )
    }

    /// Evaluate the SP3 position in ITRF metres and product clock in seconds.
    ///
    /// The binary64 query denotes seconds since J2000 in the product's time
    /// scale. Use [`Sp3::position`] to address a UTC leap-second label.
    /// Position uses RTKLIB's eleven-point Neville interpolant with
    /// Earth rotation correction. The clock is linear between adjacent
    /// epochs and uses the endpoint clock outside the product. Missing
    /// clock fields and intervals ending in a clock event yield `None`.
    /// Velocity and clock rate are absent and flags are defaulted.
    /// A scalar matching a unique ordinary UTC or GLO grid label uses the
    /// record's exact subsecond epoch.
    ///
    /// With at least eleven retained product epochs, the default first tries a
    /// product stencil. It refuses queries more than 900 seconds outside the
    /// retained product span before consulting the satellite's records. Any query
    /// before the first or after the last position record of `sat` is refused unless
    /// [`Sp3InterpolationOptions::with_extrapolate`] states extrapolation. The stencil
    /// spans gaps in the product's epoch axis when all eleven stencil epochs
    /// contain the satellite. Supplying the default gap threshold factor of 1.5
    /// explicitly uses the same policy.
    /// Beside a satellite outage or with a non-default factor, the fallback
    /// selects a contiguous run of the satellite's own nodes. A query outside
    /// the satellite's span must lie within one nominal spacing of its nearest
    /// endpoint. Inside a gap it must lie within one nominal spacing of an edge,
    /// and the next run takes precedence when it is within that spacing. The
    /// nominal spacing is the smallest interval between the satellite's nodes.
    /// The selected run must have eleven nodes. Where the next run has fewer
    /// and the previous run has eleven or more and ends within one nominal
    /// spacing of the query, the previous run's last eleven nodes serve it.
    ///
    /// Errors:
    /// - [`Error::UnknownSatellite`] if `sat` has no orbit records.
    /// - [`Error::EpochOutOfRange`] if the query is not representable, lies
    ///   outside the permitted span, or inside a gap farther than one nominal
    ///   spacing from both edges.
    /// - [`Error::InsufficientPreciseNodes`] if the selected run holds fewer
    ///   than the eleven nodes the interpolator takes and no complete previous
    ///   run is within reach.
    /// - [`Error::InvalidInput`] if `query` is NaN or infinite, the product
    ///   epochs are not strictly increasing, or the interpolated position or
    ///   clock is not finite.
    pub fn position_at_j2000_seconds(&self, sat: GnssSatelliteId, query: f64) -> Result<Sp3State> {
        let epoch = self.product_scalar_query_epoch(query)?;
        self.within_records(sat, epoch, 0.0, self.product_state_at(sat, epoch)?)
    }

    /// [`Self::position_at_j2000_seconds`], extrapolating outside the records of `sat`
    /// in any case, for the solves.
    pub(crate) fn state_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> Result<Sp3State> {
        self.product_state_at(sat, self.product_scalar_query_epoch(query)?)
    }

    /// Whether `sat` has position records and `query` lies before the first or after the
    /// last of them.
    pub(crate) fn is_extrapolated_at_j2000_seconds(
        &self,
        sat: GnssSatelliteId,
        query: f64,
    ) -> bool {
        self.product_scalar_query_epoch(query)
            .is_ok_and(|epoch| self.is_outside_records(sat, epoch, 0.0))
    }

    /// `state`, or the refusal of a query outside the records of `sat` where the options
    /// do not state extrapolation.
    fn within_records(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
        state: Sp3State,
    ) -> Result<Sp3State> {
        if !self.interpolation.extrapolate()
            && self.is_outside_records(sat, epoch, split_rounding_s)
        {
            return Err(Error::EpochOutOfRange);
        }
        Ok(state)
    }

    /// Interpolate `sat` at an exact query in the product header's time system.
    /// The fractional second is retained separately from the whole seconds
    /// when forming the local interpolation offsets.
    ///
    /// An epoch before the first or after the last position record of `sat` is refused
    /// with [`Error::EpochOutOfRange`] unless
    /// [`Sp3InterpolationOptions::with_extrapolate`] states extrapolation.
    pub fn position_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
        let epoch = self.product_query_epoch(epoch)?;
        self.within_records(sat, epoch, 0.0, self.product_state_at(sat, epoch)?)
    }

    /// [`Self::position_at_epoch_query`], extrapolating outside the records of `sat` in
    /// any case, for the solves.
    pub(crate) fn state_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<Sp3State> {
        let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
        self.product_state_at(sat, self.product_query_epoch(epoch)?)
    }

    fn product_query_epoch(&self, epoch: RtklibEpoch) -> Result<RtklibEpoch> {
        super::rtklib::product_query_epoch(self.header.time_scale, epoch)
    }

    pub(super) fn product_scalar_query_epoch(&self, query: f64) -> Result<RtklibEpoch> {
        validate::finite(query, "query_j2000_s").map_err(map_query_input)?;
        let epoch = RtklibEpoch::from_binary_seconds(query).ok_or(Error::EpochOutOfRange)?;
        if super::rtklib::uses_civil_leap_labels(self.header.time_scale) {
            let mut matches = self
                .epochs
                .iter()
                .enumerate()
                .filter(|&(idx, instant)| self.epoch_grid_second(idx, instant) == Some(query));
            if let Some((index, &instant)) = matches.next() {
                if matches.next().is_none()
                    && !super::rtklib::is_leap_label(instant)
                    && self
                        .epoch_rtklib
                        .binary_search_by_key(&index, |&(_, raw_index)| raw_index)
                        .is_ok()
                {
                    return super::rtklib::product_instant_epoch(self.header.time_scale, instant);
                }
            }
        }
        self.product_query_epoch(epoch)
    }

    fn product_state_at(&self, sat: GnssSatelliteId, epoch: RtklibEpoch) -> Result<Sp3State> {
        let ([x, y, z], clock_s) = self.product_orbit_clock(sat, epoch, None)?;
        let position =
            ItrfPositionM::new(x, y, z).map_err(|error| Error::InvalidInput(error.to_string()))?;
        Ok(Sp3State {
            position,
            clock_s,
            velocity: None,
            clock_rate_s_s: None,
            flags: Default::default(),
        })
    }
}

impl Sp3 {
    /// Evaluate a position after an elapsed offset on the product's interpolation axis.
    pub(crate) fn position_at_instant_offset(
        &self,
        sat: GnssSatelliteId,
        epoch: Instant,
        offset_s: f64,
    ) -> Result<[f64; 3]> {
        let epoch = super::rtklib::product_instant_epoch(self.header.time_scale, epoch)?;
        self.product_orbit_clock(sat, epoch, Some(offset_s))
            .map(|(position, _)| position)
    }

    /// Position of `sat` 1 ms after `t_j2000_s`, the second position RTKLIB `peph2pos`
    /// interpolates to form the satellite velocity.
    pub(crate) fn position_after_ephpos_step(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<[f64; 3]> {
        self.product_orbit_clock(
            sat,
            self.product_scalar_query_epoch(t_j2000_s)?,
            Some(crate::rinex_nav::EPHPOS_STEP_S),
        )
        .map(|(position, _)| position)
    }

    pub(crate) fn position_after_ephpos_step_at_epoch_query(
        &self,
        sat: GnssSatelliteId,
        query: &ExactEpochQuery,
    ) -> Result<[f64; 3]> {
        let epoch = RtklibEpoch::from_epoch_query(query).ok_or(Error::EpochOutOfRange)?;
        self.product_orbit_clock(
            sat,
            self.product_query_epoch(epoch)?,
            Some(crate::rinex_nav::EPHPOS_STEP_S),
        )
        .map(|(position, _)| position)
    }
}

/// The relativistic clock term RTKLIB `peph2pos` applies to a precise product's clock,
/// `-2 r·v / c / c`, with no satellite antenna offset (`peph2pos` with `opt = 0`, or with
/// no ANTEX loaded, where the offset is zero), `r` the interpolated position and `v` the
/// difference of the positions at the epoch and 1 ms later over 1 ms (`preceph.c`:
/// "relativistic effect correction", `dts[0]=dtss[0]-2.0*dot3(rs,rs+3)/CLIGHT/CLIGHT`). SP3 and RINEX CLK
/// clocks leave the periodic relativistic term to the user. Adding the returned term to
/// the product clock gives `peph2pos`'s clock bit for bit.
///
/// `None` when the position 1 ms later cannot be interpolated (the epoch is within 1 ms
/// of the end of coverage), where `peph2pos` returns no state.
pub(crate) fn peph2pos_relativity_s(
    position_m: [f64; 3],
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> Option<f64> {
    let velocity = peph2pos_step_velocity(position_m, position_after_step_m().ok()?);
    let term = -super::rtklib::relativity(position_m, velocity);
    term.is_finite().then_some(term)
}

/// The satellite velocity RTKLIB `peph2pos` forms, metres per second: the difference of
/// the position 1 ms later and the position, over 1 ms (`preceph.c`:
/// `rs[i+3]=(rst[i]-rss[i])/tt`).
pub(crate) fn peph2pos_step_velocity(
    position_m: [f64; 3],
    position_after_step_m: [f64; 3],
) -> [f64; 3] {
    let step = crate::rinex_nav::EPHPOS_STEP_S;
    core::array::from_fn(|axis| (position_after_step_m[axis] - position_m[axis]) / step)
}

/// The `peph2pos` satellite velocity of a precise source at one epoch, from its state
/// there and its position 1 ms later, or the error of whichever is missing, where
/// `peph2pos` returns no state.
pub(crate) fn peph2pos_velocity(
    state: Result<Sp3State>,
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> Result<[f64; 3]> {
    let position_m = state?.position.as_array();
    Ok(peph2pos_step_velocity(position_m, position_after_step_m()?))
}

/// The relativistic term a positioning model applies to a precise source's clock at one
/// epoch, from the source's state there and its position 1 ms later: `Term` with the
/// `peph2pos` term, or `Unavailable` where either is missing (no state, no product clock,
/// or no position 1 ms later), where `peph2pos` returns no state.
pub(crate) fn peph2pos_clock_relativity(
    state: Result<Sp3State>,
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> crate::spp::ClockRelativity {
    let Ok(state) = state else {
        return crate::spp::ClockRelativity::Unavailable;
    };
    if state.clock_s.is_none() {
        return crate::spp::ClockRelativity::Unavailable;
    }
    peph2pos_state_clock_relativity(state.position.as_array(), position_after_step_m)
}

/// [`peph2pos_clock_relativity`] for a state the source has already interpolated, with a
/// product clock: `position_m` is its position. Only the position 1 ms later is
/// interpolated; the term is the one `peph2pos_clock_relativity` returns for that state,
/// bit for bit.
pub(crate) fn peph2pos_state_clock_relativity(
    position_m: [f64; 3],
    position_after_step_m: impl FnOnce() -> Result<[f64; 3]>,
) -> crate::spp::ClockRelativity {
    peph2pos_relativity_s(position_m, position_after_step_m).map_or(
        crate::spp::ClockRelativity::Unavailable,
        crate::spp::ClockRelativity::Term,
    )
}

pub(crate) fn sp3_epoch_j2000_seconds(source: &Sp3, idx: usize, epoch: &Instant) -> Option<f64> {
    let public_seconds = instant_to_j2000_seconds(epoch)?;
    let parsed_seconds = *source.epoch_j2000_s.get(idx)?;
    if (public_seconds - parsed_seconds).abs() <= WHOLE_SECOND_EPS_S {
        Some(parsed_seconds)
    } else {
        Some(public_seconds)
    }
}

/// Convert already-reduced J2000 seconds onto the SP3 interpolation node axis.
///
/// This keeps the gnssanalysis truncation policy for genuinely fractional node
/// epochs. Callers that still have a split-Julian instant should use
/// [`precise_node_j2000_seconds_from_instant`] so whole-second record nodes can
/// be reconstructed before reducing the epoch to one large `f64`.
pub(super) fn precise_node_j2000_seconds(seconds: f64) -> f64 {
    seconds.floor()
}

/// Convert a split-aware instant onto the SP3 interpolation node axis.
///
/// SP3 record epochs are whole-second in normal products. A split-Julian sample
/// can reduce to the adjacent `f64` below an integer J2000 second when the day
/// term is large. Recover the whole-second candidate from the day term and
/// within-day second first, then accept it only when the residual is within the
/// rounding of the split at the candidate epoch. Genuinely fractional epochs still use the
/// truncating policy.
pub(super) fn precise_node_j2000_seconds_from_instant(instant: &Instant) -> Option<f64> {
    match instant.stated() {
        StatedEpoch::LeapSecond(label) => Some(label.boundary_j2000_s() as f64),
        StatedEpoch::Split(split) => Some(precise_node_j2000_seconds_from_split(split)),
        StatedEpoch::Nanos(ns) => Some(precise_node_j2000_seconds_from_nanos(ns)),
    }
}

/// The node second of an integer-nanosecond instant, by the rule
/// [`precise_node_j2000_seconds_from_split`] applies to a split Julian date:
/// the nearest whole second when the instant lies within two units in the
/// last place of that second's `f64`, otherwise the whole second at or before
/// it. One instant held either way therefore lands on one node. Both steps are
/// taken on the exact count in `i128`.
fn precise_node_j2000_seconds_from_nanos(ns: i128) -> f64 {
    const NANOS_PER_SECOND: i128 = 1_000_000_000;
    let floor = ns.div_euclid(NANOS_PER_SECOND);
    let nearest = if ns.rem_euclid(NANOS_PER_SECOND) * 2 >= NANOS_PER_SECOND {
        floor + 1
    } else {
        floor
    };
    let candidate = nearest as f64;
    let residual_s = (ns - nearest * NANOS_PER_SECOND) as f64 / 1.0e9;
    if candidate.is_finite() && residual_s.abs() <= 2.0 * epoch_ulp(candidate) {
        candidate
    } else {
        floor as f64
    }
}

fn precise_node_j2000_seconds_from_split(split: JulianDateSplit) -> f64 {
    let seconds = j2000_seconds_from_split(split.jd_whole, split.fraction);
    let day_seconds = (split.jd_whole - J2000_JD) * SECONDS_PER_DAY;
    let within_day_seconds = split.fraction * SECONDS_PER_DAY;
    let nearest_within_day = within_day_seconds.round();
    let candidate = day_seconds + nearest_within_day;
    if candidate.is_finite()
        && (within_day_seconds - nearest_within_day).abs() <= record_rounding_s(candidate)
    {
        candidate
    } else {
        precise_node_j2000_seconds(seconds)
    }
}

/// Seconds within which a binary64 count of seconds or a split Julian date names the
/// record at `count`: two units in the last place of the count or, near J2000 where the
/// count is finer, of the day fraction.
fn record_rounding_s(count: f64) -> f64 {
    (2.0 * epoch_ulp(count)).max(2.0 * f64::EPSILON * SECONDS_PER_DAY)
}

/// Whether `epoch` lies before the record `first` or after the record `last`, for every
/// source of position records.
///
/// An epoch within [`record_rounding_s`] of a record is at the record, since its split
/// Julian date or count of seconds need not reduce to exactly its epoch.
/// `split_rounding_s` is the additional rounding of the query ([`split_rounding_s`]).
pub(super) fn is_outside_span(
    epoch: RtklibEpoch,
    first: RtklibEpoch,
    last: RtklibEpoch,
    split_rounding_s: f64,
) -> bool {
    let rounding_s = |record: RtklibEpoch| {
        let (whole, fraction) = record.parts();
        record_rounding_s(whole as f64 + fraction) + split_rounding_s
    };
    epoch.seconds_since(first) < -rounding_s(first) || epoch.seconds_since(last) > rounding_s(last)
}

/// Seconds that the whole part of a split Julian date rounds by: none on a noon or a
/// midnight, and one unit in the last place, 40 microseconds in this century, where the
/// caller put the time of day into it.
pub(super) fn split_rounding_s(instant: &Instant) -> f64 {
    match instant.stated() {
        StatedEpoch::Split(split) if (2.0 * split.jd_whole).fract() != 0.0 => {
            epoch_ulp(split.jd_whole) * SECONDS_PER_DAY
        }
        _ => 0.0,
    }
}

fn epoch_ulp(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    (next_up(value) - value)
        .abs()
        .max((value - next_down(value)).abs())
}

fn next_up(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        return value;
    }
    if value == -0.0 {
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value.is_sign_negative() {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1)
    }
}

fn next_down(value: f64) -> f64 {
    if value.is_nan() || value == f64::NEG_INFINITY {
        return value;
    }
    if value == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value.is_sign_negative() {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

/// Interpolate the native-unit nodes of a continuity hold-out.
#[allow(clippy::too_many_arguments)]
pub(super) fn interpolate_precise_state(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    clk_nodes: &[(f64, f64, bool)],
    query: f64,
    gap_threshold_factor: f64,
) -> Result<Sp3State> {
    let (x, y, z) = interpolate_precise_position(
        sat,
        pos_x,
        pos_kx,
        pos_ky,
        pos_kz,
        PreciseQuery::at(query),
        gap_threshold_factor,
    )?;
    sample_state([x, y, z], interpolate_clock(clk_nodes, query))
}

fn interpolate_precise_position(
    sat: GnssSatelliteId,
    pos_x: &[f64],
    pos_kx: &[f64],
    pos_ky: &[f64],
    pos_kz: &[f64],
    precise_query: PreciseQuery,
    gap_threshold_factor: f64,
) -> Result<(f64, f64, f64)> {
    let query =
        validate::finite(precise_query.j2000_s(), "query_j2000_s").map_err(map_query_input)?;

    if pos_x.is_empty() {
        return Err(Error::UnknownSatellite(sat));
    }
    validate_strictly_increasing_nodes(pos_x)?;
    let window = select_position_nodes(pos_x.len(), query, gap_threshold_factor, |i| pos_x[i])
        .map_err(|refusal| refusal.into_error(sat))?;

    let (x_m, y_m, z_m) =
        interpolate_position_neville(pos_x, pos_kx, pos_ky, pos_kz, precise_query, window);
    if !(x_m.is_finite() && y_m.is_finite() && z_m.is_finite()) {
        // Neville divides by node-minus-node offsets measured from the query;
        // nodes admitted far from the query can coincide at its precision.
        return Err(Error::InvalidInput(format!(
            "{sat}: non-finite interpolated position at query {query}: the selected nodes \
             are not distinct at its precision, or the coordinates overflow"
        )));
    }
    Ok((x_m, y_m, z_m))
}

/// Why the position interpolator serves no value at a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NodeRefusal {
    /// The query lies more than one nominal spacing outside the node span, or
    /// more than one nominal spacing inside a coverage gap.
    OutOfRange,
    /// The contiguous run preferred at the query holds fewer than
    /// [`NEVILLE_POINTS`] nodes, and no complete run in reach replaces it.
    Insufficient {
        /// Nodes the preferred run holds.
        nodes: usize,
    },
}

impl NodeRefusal {
    pub(super) fn into_error(self, sat: GnssSatelliteId) -> Error {
        match self {
            Self::OutOfRange => Error::EpochOutOfRange,
            Self::Insufficient { nodes } => Error::InsufficientPreciseNodes {
                sat,
                nodes,
                required: NEVILLE_POINTS,
            },
        }
    }
}

/// The nodes the position interpolator uses at `query`, or why it serves no
/// value there.
///
/// The satellite-arc fallback, non-default gap policies and continuity checks
/// use this rule.
/// `node(i)` is the `i`-th of `n` strictly increasing node epochs.
///
/// A query is refused more than one nominal spacing outside the node span, and
/// more than one nominal spacing inside a coverage gap (a consecutive spacing
/// wider than `gap_threshold_factor` times nominal); a single node has no
/// spacing and serves nothing. The run [`neville_window`] prefers serves a
/// query that passes when it holds [`NEVILLE_POINTS`] nodes. Inside a gap the
/// later run is preferred from one nominal spacing before its first node; if it
/// is short, the earlier run serves instead when its last node is within one
/// nominal spacing of the query and it holds [`NEVILLE_POINTS`] nodes, with
/// the window at its end. Otherwise a short preferred run is refused. RTKLIB
/// `preceph.c` pephpos refuses a product with fewer than `NMAX + 1` epochs and
/// a window that reaches an outage: a shorter window is a lower-degree
/// polynomial, and a one-node window is that node's value, stale by up to a
/// spacing. The earlier run's window is the stencil pephpos takes when
/// `nav_t.peph` holds that run alone.
pub(super) fn select_position_nodes(
    n: usize,
    query: f64,
    gap_threshold_factor: f64,
    node: impl Fn(usize) -> f64,
) -> core::result::Result<core::ops::Range<usize>, NodeRefusal> {
    let nominal = (1..n)
        .map(|i| node(i) - node(i - 1))
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !nominal.is_finite() {
        return Err(NodeRefusal::OutOfRange);
    }
    if query < node(0) - nominal || query > node(n - 1) + nominal {
        return Err(NodeRefusal::OutOfRange);
    }

    let gap_thresh = gap_threshold_factor * nominal;
    let mut bi = 0usize;
    while bi + 1 < n && node(bi + 1) <= query {
        bi += 1;
    }
    let in_gap = bi + 1 < n && node(bi + 1) - node(bi) > gap_thresh && node(bi) < query;
    if in_gap && query > node(bi) + nominal && query < node(bi + 1) - nominal {
        return Err(NodeRefusal::OutOfRange);
    }

    let window = neville_window(n, nominal, gap_threshold_factor, query, &node);
    if window.len() < NEVILLE_POINTS {
        // The window lies in the later run exactly when that run is preferred.
        if in_gap && window.start > bi && query <= node(bi) + nominal {
            let earlier = run_window(n, gap_thresh, bi, &node);
            if earlier.len() == NEVILLE_POINTS {
                return Ok(earlier);
            }
        }
        return Err(NodeRefusal::Insufficient {
            nodes: window.len(),
        });
    }
    Ok(window)
}

pub(super) fn query_minus_node_cmp(
    query: &ExactEpochQuery,
    node_s: f64,
    offset_s: f64,
) -> Option<core::cmp::Ordering> {
    query.compare_interval_binary_j2000_seconds(node_s, offset_s)
}

/// The ephemeris variance of a sample-backed satellite series at `query`:
/// RTKLIB `peph2pos`'s `var` over the satellite's own nodes, as `pephpos`
/// forms it when `nav_t.peph` holds those nodes
/// ([`super::rtklib::product_variance_m2`]). Orbit and clock deviations are
/// the `float` values RTKLIB's `peph_t` holds for the stored variances. A
/// clock node at a position node's epoch supplies that node's clock, and a
/// node without one, or with a zero clock, has none.
///
/// Zero where the position recipe serves no position: outside its node
/// selection, and where one of the eleven nodes it reads has a zero position,
/// which `pephpos` refuses before it forms `vare` and `varc`.
#[allow(clippy::too_many_arguments)]
pub(super) fn sample_variance_m2(
    sat: GnssSatelliteId,
    node_seconds: &[f64],
    position_m: impl Fn(usize) -> [f64; 3],
    position_variances_m2: &[[Sp3AccuracyValue; 3]],
    clock_nodes: &[(f64, f64, bool)],
    clock_variances_m2: &[Sp3AccuracyValue],
    query: &ExactEpochQuery,
    interpolation: Sp3InterpolationOptions,
) -> f64 {
    let Some(epoch) = RtklibEpoch::from_epoch_query(query) else {
        return 0.0;
    };
    let Ok(start) = sample_position_start(
        sat,
        node_seconds.len(),
        |index| node_seconds[index],
        epoch,
        interpolation,
    ) else {
        return 0.0;
    };
    if (start..start + NEVILLE_POINTS).any(|index| sample_position_missing(position_m(index))) {
        return 0.0;
    }
    let nodes: Option<Vec<RtklibEpoch>> = node_seconds
        .iter()
        .map(|&seconds| RtklibEpoch::from_binary_seconds(seconds))
        .collect();
    let Some(nodes) = nodes else {
        return 0.0;
    };
    super::rtklib::product_variance_m2(
        nodes.len(),
        |index| nodes[index],
        interpolation,
        epoch,
        nodes.len(),
        |index| index,
        |index| {
            position_variances_m2
                .get(index)
                .map_or([0.0; 3], |variances| {
                    variances.map(super::rtklib::peph_orbit_std_m)
                })
        },
        |index| {
            let seconds = node_seconds[index];
            let clock = clock_nodes.partition_point(|node| node.0 < seconds);
            clock_nodes
                .get(clock)
                .filter(|node| node.0 == seconds && node.1 != 0.0)
                .map(|_| {
                    clock_variances_m2
                        .get(clock)
                        .map_or(0.0, |&variance| super::rtklib::peph_clock_std_s(variance))
                })
        },
    )
}

pub(super) fn select_position_nodes_at_epoch_query(
    node_count: usize,
    query: &ExactEpochQuery,
    gap_threshold_factor: f64,
    node_seconds: impl Fn(usize) -> f64,
) -> core::result::Result<core::ops::Range<usize>, NodeRefusal> {
    let nominal = (1..node_count)
        .map(|index| node_seconds(index) - node_seconds(index - 1))
        .filter(|spacing| *spacing > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !nominal.is_finite() {
        return Err(NodeRefusal::OutOfRange);
    }
    let before_first = query_minus_node_cmp(query, node_seconds(0), -nominal);
    let after_last = query_minus_node_cmp(query, node_seconds(node_count - 1), nominal);
    if before_first.is_none()
        || after_last.is_none()
        || before_first == Some(core::cmp::Ordering::Less)
        || after_last == Some(core::cmp::Ordering::Greater)
    {
        return Err(NodeRefusal::OutOfRange);
    }

    let gap_threshold_s = gap_threshold_factor * nominal;
    let mut bracket_index = 0usize;
    while bracket_index + 1 < node_count
        && query_minus_node_cmp(query, node_seconds(bracket_index + 1), 0.0)
            .is_some_and(|ordering| ordering != core::cmp::Ordering::Less)
    {
        bracket_index += 1;
    }
    let lower_node_s = node_seconds(bracket_index);
    let in_gap = bracket_index + 1 < node_count
        && node_seconds(bracket_index + 1) - lower_node_s > gap_threshold_s
        && query_minus_node_cmp(query, lower_node_s, 0.0) == Some(core::cmp::Ordering::Greater);
    if in_gap
        && query_minus_node_cmp(query, lower_node_s, nominal) == Some(core::cmp::Ordering::Greater)
        && query_minus_node_cmp(query, node_seconds(bracket_index + 1), -nominal)
            == Some(core::cmp::Ordering::Less)
    {
        return Err(NodeRefusal::OutOfRange);
    }

    let window = neville_window_at_epoch_query(
        node_count,
        nominal,
        gap_threshold_factor,
        query,
        &node_seconds,
    );
    if window.len() < NEVILLE_POINTS {
        // The window lies in the later run exactly when that run is preferred.
        if in_gap
            && window.start > bracket_index
            && query_minus_node_cmp(query, lower_node_s, nominal)
                .is_some_and(|ordering| ordering != core::cmp::Ordering::Greater)
        {
            let earlier = run_window(node_count, gap_threshold_s, bracket_index, &node_seconds);
            if earlier.len() == NEVILLE_POINTS {
                return Ok(earlier);
            }
        }
        return Err(NodeRefusal::Insufficient {
            nodes: window.len(),
        });
    }
    Ok(window)
}

pub(super) fn sample_query(query: f64) -> Result<RtklibEpoch> {
    validate::finite(query, "query_j2000_s").map_err(map_query_input)?;
    RtklibEpoch::from_binary_seconds(query).ok_or(Error::EpochOutOfRange)
}

/// Whether a sample position is the zero vector, which RTKLIB `pephpos` reads
/// as a missing node.
fn sample_position_missing([x, y, z]: [f64; 3]) -> bool {
    z * z + y * y + x * x == 0.0
}

/// The first of the [`NEVILLE_POINTS`] sample nodes the position recipe reads
/// at `epoch`, or why it serves no position there.
fn sample_position_start(
    sat: GnssSatelliteId,
    len: usize,
    node_seconds: impl Fn(usize) -> f64,
    epoch: RtklibEpoch,
    interpolation: Sp3InterpolationOptions,
) -> Result<usize> {
    use super::rtklib::{before_epoch_by, MAX_EXTRAPOLATION_S};

    if len == 0 {
        return Err(Error::UnknownSatellite(sat));
    }
    let node_epoch =
        |index| RtklibEpoch::from_binary_seconds(node_seconds(index)).ok_or(Error::EpochOutOfRange);
    let first = node_epoch(0)?;
    let last = node_epoch(len - 1)?;
    Ok(if interpolation.has_default_gaps() {
        if epoch.seconds_since(first) < -MAX_EXTRAPOLATION_S
            || epoch.seconds_since(last) > MAX_EXTRAPOLATION_S
        {
            return Err(Error::EpochOutOfRange);
        }
        if len < NEVILLE_POINTS {
            return Err(NodeRefusal::Insufficient { nodes: len }.into_error(sat));
        }
        // All intermediate nodes are between the two representable endpoints.
        #[allow(clippy::expect_used)]
        let before = before_epoch_by(len, |index| node_epoch(index).expect("bounded node"), epoch);
        before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(len - NEVILLE_POINTS)
    } else {
        let query = epoch.into_epoch_query().ok_or(Error::EpochOutOfRange)?;
        select_position_nodes_at_epoch_query(
            len,
            &query,
            interpolation.gap_threshold_factor(),
            &node_seconds,
        )
        .map_err(|refusal| refusal.into_error(sat))?
        .start
    })
}

pub(super) fn interpolate_sample_position(
    sat: GnssSatelliteId,
    len: usize,
    node_seconds: impl Fn(usize) -> f64,
    position_m: impl Fn(usize) -> [f64; 3],
    epoch: RtklibEpoch,
    interpolation: Sp3InterpolationOptions,
) -> Result<[f64; 3]> {
    let start = sample_position_start(sat, len, &node_seconds, epoch, interpolation)?;
    super::rtklib::eval_neville_11(|index| {
        let slot = start + index;
        let position = position_m(slot);
        if sample_position_missing(position) {
            return Err(Error::UnknownSatellite(sat));
        }
        let node =
            RtklibEpoch::from_binary_seconds(node_seconds(slot)).ok_or(Error::EpochOutOfRange)?;
        Ok((node.seconds_since(epoch), position))
    })
}

pub(super) fn sample_state(position: [f64; 3], clock_s: Option<f64>) -> Result<Sp3State> {
    let [x, y, z] = position;
    let position = ItrfPositionM::new(x, y, z)
        .map_err(|_| Error::InvalidInput("non-finite interpolated SP3 position".into()))?;
    Ok(Sp3State {
        position,
        clock_s,
        velocity: None,
        clock_rate_s_s: None,
        flags: crate::sp3::Sp3Flags::default(),
    })
}

pub(super) fn map_query_input(error: validate::FieldError) -> Error {
    Error::InvalidInput(format!("{} {}", error.field(), error.reason()))
}

/// Farthest a selected node can sit from any query this series serves.
///
/// Derived from the same rules the position interpolator applies to `x`, so
/// the two cannot disagree: nodes split into contiguous runs at gaps wider than
/// `gap_threshold_factor` times the nominal spacing; a run of fewer than
/// `NEVILLE_POINTS` nodes serves no query; within a longer run the window holds
/// `NEVILLE_POINTS` consecutive nodes and slides inward at the run edges; and a
/// query is served up to one nominal spacing outside the node span or across
/// a gap, with the next run preferred within that spacing and a complete
/// previous run serving where the next is short. Either way the window lies in
/// one run whose nearest node is within one nominal spacing of the query, so the
/// farthest node is at most one window span plus one nominal spacing from it.
///
/// The span is measured from the actual nodes, not from the nominal spacing
/// times the node count, because a run admits gaps up to 1.5 times nominal:
/// eleven nodes at 0, 600, 1500, 2400, ..., 8700 s have nominal spacing 600 s
/// and a window span of 8,700 s, not 6,000 s. Returns `None` for fewer than two
/// nodes, which the interpolator refuses to serve.
pub(super) fn selectable_reach_s(x: &[f64], gap_threshold_factor: f64) -> Option<f64> {
    let nominal = nominal_positive_spacing(x)?;
    let gap_thresh = gap_threshold_factor * nominal;
    let mut widest_span = 0.0_f64;
    let mut run_lo = 0usize;
    for i in 1..=x.len() {
        let run_ends = i == x.len() || (x[i] - x[i - 1]) > gap_thresh;
        if run_ends {
            let run = &x[run_lo..i];
            // A run shorter than the window serves no query.
            if run.len() >= NEVILLE_POINTS {
                for start in 0..=run.len() - NEVILLE_POINTS {
                    widest_span = widest_span.max(run[start + NEVILLE_POINTS - 1] - run[start]);
                }
            }
            run_lo = i;
        }
    }
    Some(widest_span + nominal)
}

pub(super) fn nominal_positive_spacing(x: &[f64]) -> Option<f64> {
    let nominal = x
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0.0)
        .fold(f64::INFINITY, f64::min);
    if nominal.is_finite() {
        Some(nominal)
    } else {
        None
    }
}

fn validate_strictly_increasing_nodes(x: &[f64]) -> Result<()> {
    for window in x.windows(2) {
        if window[1] <= window[0] {
            return Err(Error::InvalidInput(
                "SP3 interpolation epochs must be strictly increasing".to_string(),
            ));
        }
    }
    Ok(())
}

/// Interpolate the clock channel with the clock-event-split policy.
///
/// Splits the clock node arc at each clock-event (`E`) epoch and fits the
/// not-a-knot spline on the contiguous sub-arc containing `query`. Returns
/// `None` if that sub-arc has fewer than two nodes.
pub(super) fn interpolate_clock(clk_nodes: &[(f64, f64, bool)], query: f64) -> Option<f64> {
    let arcs = fit_clock_spline_arcs(clk_nodes);
    interpolate_fitted_clock(&arcs, query)
}

pub(super) fn fit_clock_spline_arcs(clk_nodes: &[(f64, f64, bool)]) -> Vec<ClockSplineArc> {
    if clk_nodes.is_empty() {
        return Vec::new();
    }

    // Partition into contiguous sub-arcs split at clock-event epochs. A
    // clock-event epoch marks a discontinuity *at* that epoch, so it ends the
    // sub-arc before it and starts a new one (the flagged node belongs to the
    // new sub-arc, since the reset takes effect there).
    let mut sub_start = 0usize;
    let mut arcs = Vec::new();
    for i in 0..clk_nodes.len() {
        let is_break = clk_nodes[i].2 && i > sub_start;
        if is_break {
            // Sub-arc [sub_start, i) ends here.
            arcs.push(ClockSplineArc::from_nodes(&clk_nodes[sub_start..i]));
            sub_start = i;
        }
    }
    // Trailing sub-arc [sub_start, len).
    arcs.push(ClockSplineArc::from_nodes(&clk_nodes[sub_start..]));
    arcs
}

/// Interpolate the clock channel from precomputed clock spline sub-arcs.
pub(super) fn interpolate_fitted_clock(arcs: &[ClockSplineArc], query: f64) -> Option<f64> {
    let mut chosen: Option<usize> = None;
    for (idx, arc) in arcs.iter().enumerate() {
        if arc_contains_query(arc, query) {
            chosen = Some(idx);
            break;
        }
    }
    // If the query is outside every sub-arc span (extrapolation), use the
    // sub-arc nearest the query so the default extrapolate=True behavior holds
    // within the contiguous piece on that side.
    let arc = match chosen {
        Some(idx) => &arcs[idx],
        None => nearest_fitted_subarc(arcs, query)?,
    };

    if arc.x.len() < 2 {
        return None;
    }
    Some(evaluate_ppoly(&arc.x, &arc.c0, &arc.c1, &arc.c2, &arc.c3, query) * US_TO_S)
}

pub(super) fn interpolate_fitted_clock_at_epoch_query(
    arcs: &[ClockSplineArc],
    query: &ExactEpochQuery,
) -> Option<f64> {
    let mut chosen = None;
    for (arc_index, arc) in arcs.iter().enumerate() {
        if arc_contains_epoch_query(arc, query)? {
            chosen = Some(arc_index);
            break;
        }
    }
    let arc = match chosen {
        Some(index) => &arcs[index],
        None => nearest_fitted_subarc_at_epoch_query(arcs, query)?,
    };
    if arc.x.len() < 2 {
        return None;
    }
    Some(evaluate_ppoly_at_epoch_query(arc, query)? * US_TO_S)
}

fn arc_contains_epoch_query(arc: &ClockSplineArc, query: &ExactEpochQuery) -> Option<bool> {
    if arc.x.is_empty() {
        return Some(false);
    }
    Some(
        query_minus_node_cmp(query, arc.x[0], 0.0)? != core::cmp::Ordering::Less
            && query_minus_node_cmp(query, *arc.x.last()?, 0.0)? != core::cmp::Ordering::Greater,
    )
}

fn nearest_fitted_subarc_at_epoch_query<'a>(
    arcs: &'a [ClockSplineArc],
    query: &ExactEpochQuery,
) -> Option<&'a ClockSplineArc> {
    let mut chosen: Option<(&ClockSplineArc, ExactEpochQuery)> = None;
    for arc in arcs.iter().filter(|arc| arc.x.len() >= 2) {
        let first = ExactEpoch::from_binary_j2000_seconds(arc.x[0])?;
        let last = ExactEpoch::from_binary_j2000_seconds(*arc.x.last()?)?;
        let boundary = if query_minus_node_cmp(query, arc.x[0], 0.0)? == core::cmp::Ordering::Less {
            first
        } else {
            last
        };
        let replace = chosen.as_ref().is_none_or(|(_, current_boundary)| {
            query.compare_distance_to(&boundary, current_boundary) == core::cmp::Ordering::Less
        });
        if replace {
            chosen = Some((arc, boundary));
        }
    }
    chosen.map(|(arc, _)| arc)
}

fn evaluate_ppoly_at_epoch_query(arc: &ClockSplineArc, query: &ExactEpochQuery) -> Option<f64> {
    let node_count = arc.x.len();
    let last = node_count - 2;
    let first_order = query_minus_node_cmp(query, arc.x[0], 0.0)?;
    let end_order = query_minus_node_cmp(query, arc.x[node_count - 1], 0.0)?;
    let interval = if first_order == core::cmp::Ordering::Less {
        0
    } else if end_order != core::cmp::Ordering::Less {
        last
    } else {
        let mut lo = 0usize;
        let mut hi = node_count - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if query_minus_node_cmp(query, arc.x[mid], 0.0)? != core::cmp::Ordering::Less {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let node_query = ExactEpoch::from_binary_j2000_seconds(arc.x[interval])?;
    let local_s = query.seconds_since_query(&node_query);
    let mut result = 0.0;
    let mut power = 1.0;
    result += arc.c3[interval] * power;
    power *= local_s;
    result += arc.c2[interval] * power;
    power *= local_s;
    result += arc.c1[interval] * power;
    power *= local_s;
    result += arc.c0[interval] * power;
    Some(result)
}

/// Whether `query` lies within the closed node-span of a fitted sub-arc.
fn arc_contains_query(arc: &ClockSplineArc, query: f64) -> bool {
    if arc.x.is_empty() {
        return false;
    }
    let lo = arc.x[0];
    let hi = arc.x[arc.x.len() - 1];
    query >= lo && query <= hi
}

/// Find the sub-arc (split at clock-event epochs) whose node-span is nearest to
/// `query` for extrapolation. Returns `[start, end)` or `None` if empty.
fn nearest_fitted_subarc(arcs: &[ClockSplineArc], query: f64) -> Option<&ClockSplineArc> {
    arcs.iter()
        .filter(|arc| arc.x.len() >= 2)
        .min_by(|arc1, arc2| {
            let d1 = fitted_span_distance(arc1, query);
            let d2 = fitted_span_distance(arc2, query);
            d1.partial_cmp(&d2).unwrap_or(core::cmp::Ordering::Equal)
        })
}

fn fitted_span_distance(arc: &ClockSplineArc, query: f64) -> f64 {
    let lo = arc.x[0];
    let hi = arc.x[arc.x.len() - 1];
    if query < lo {
        lo - query
    } else if query > hi {
        query - hi
    } else {
        0.0
    }
}

/// Convert a parser [`Instant`] to seconds since J2000, as `f64`, **exact**
/// (not quantized).
///
/// A nanosecond count is read from the J2000 origin in the
/// instant's own scale, so an epoch assigned as nanoseconds sits on the same
/// axis as the parser's split Julian dates.
///
/// The split-JD difference is taken whole-part first to avoid cancellation.
/// This returns the precise instant; whole-second quantization belongs to the
/// *node axis* only:
///
/// - **Node epochs** are quantized to whole seconds at the call site to mirror
///   gnssanalysis `datetime2j2000` (`datetime64[s]` truncation). Parsed SP3
///   nodes use the parser's exact civil-second axis, and sample nodes with a
///   split-Julian representation reconstruct whole-second candidates before
///   reducing the epoch to this continuous `f64` value.
/// - The **query** is evaluated at this exact value, never quantized: truncating
///   a sub-second query epoch would discard up to ~1 s, a kilometre-scale
///   position error at orbital speed (this was a real bug - the node and query
///   conversions must NOT share quantization).
pub(crate) fn instant_to_j2000_seconds(instant: &Instant) -> Option<f64> {
    match instant.stated() {
        StatedEpoch::LeapSecond(label) => Some(label.civil_j2000_s()),
        StatedEpoch::Split(split) => {
            // (jd - J2000_JD) days -> seconds, whole/fraction kept separate to
            // avoid cancellation (canonical split-to-J2000-seconds reduction).
            Some(j2000_seconds_from_split(split.jd_whole, split.fraction))
        }
        StatedEpoch::Nanos(ns) => {
            // Integer nanoseconds from the J2000 origin in the instant's own
            // scale, the convention `julian_date_from_instant` documents and
            // the SP3 writer states records from. The whole seconds and the
            // sub-second remainder are split in `i128` so a count past the
            // 53-bit integers an `f64` holds keeps its seconds up to the one
            // final rounding.
            const NANOS_PER_SECOND: i128 = 1_000_000_000;
            let whole_s = ns.div_euclid(NANOS_PER_SECOND) as f64;
            let fraction_s = ns.rem_euclid(NANOS_PER_SECOND) as f64 / 1.0e9;
            Some(whole_s + fraction_s)
        }
    }
}

/// Number of nodes in the sliding interpolation window (RTKLIB `NMAX`=10 ->
/// degree-10 polynomial, 11 nodes).
pub(super) const NEVILLE_POINTS: usize = 11;

/// Default multiple of nominal spacing used to split satellite arcs.
/// See [`Sp3InterpolationOptions::gap_threshold_factor`].
pub const DEFAULT_GAP_THRESHOLD_FACTOR: f64 = 1.5;

/// Interpretation policy for a product's node series.
///
/// Carried by [`Sp3`] and read by everything that selects nodes from it: the
/// position interpolator, the continuity hold-out replay, the window-scoped
/// reach, and a mapped store written from the product. It is not part of the
/// SP3 text, so it does not survive `to_sp3_string` and does not take part in
/// product equality.
///
/// The field is private so that every value in circulation passed [`new`]:
/// the mapped store encodes the default as all-zero header bytes, and a
/// factor of zero or NaN reaching the writer would come back as a different
/// policy or an unreadable artifact.
///
/// [`new`]: Sp3InterpolationOptions::new
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sp3InterpolationOptions {
    gap_threshold_factor: f64,
    extrapolate: bool,
}

impl Default for Sp3InterpolationOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Sp3InterpolationOptions {
    /// The default policy: a gap threshold factor of
    /// [`DEFAULT_GAP_THRESHOLD_FACTOR`], and no extrapolation by the state functions.
    pub const DEFAULT: Self = Self {
        gap_threshold_factor: DEFAULT_GAP_THRESHOLD_FACTOR,
        extrapolate: false,
    };

    /// Whether the nodes are read by the default gap policy.
    pub(super) fn has_default_gaps(&self) -> bool {
        self.gap_threshold_factor == DEFAULT_GAP_THRESHOLD_FACTOR
    }

    /// Let the functions that return a state extrapolate outside a satellite's records,
    /// as far as the interpolation reaches: 900 seconds by the default gap policy.
    ///
    /// Without it they refuse such an epoch with [`Error::EpochOutOfRange`]. The error
    /// of an extrapolated orbit grows quickly and can reach decimetres within the 900
    /// seconds. The setting is not written into a mapped store.
    ///
    /// Positioning solves extrapolate in either case, because the last epochs before
    /// the end of a daily product would have no solution otherwise, and state the
    /// satellites in
    /// [`ReceiverSolution::extrapolated_sats`](crate::spp::ReceiverSolution::extrapolated_sats).
    #[must_use]
    pub const fn with_extrapolate(mut self, extrapolate: bool) -> Self {
        self.extrapolate = extrapolate;
        self
    }

    /// Whether the functions that return a state extrapolate; see
    /// [`Self::with_extrapolate`].
    pub const fn extrapolate(&self) -> bool {
        self.extrapolate
    }

    /// Build a policy with an explicit gap threshold factor.
    ///
    /// When selecting from a satellite arc, a consecutive gap larger than
    /// `gap_threshold_factor` times the satellite's nominal (smallest) spacing
    /// splits the arc. A query inside that gap must lie within one nominal
    /// spacing of an edge, and the selected run must supply eleven nodes.
    /// Near the next run, selection uses that run. If it is too short and the
    /// previous run has eleven nodes and ends within one nominal spacing of
    /// the query, it uses the previous run's last eleven nodes. The default
    /// position recipe can span gaps in a parsed product or sample series
    /// with a complete stencil. Supplying the default factor of 1.5 uses
    /// that same recipe.
    ///
    /// The default of 1.5 is the midpoint between one nominal step and one
    /// missing node. It is a policy choice, not a published rule; a product
    /// with deliberately irregular sampling can raise it so that its runs are
    /// not split. The factor must be finite and greater than 1.0: at or below
    /// 1.0 every step would be a gap, and the comparison is strict so exactly
    /// 1.0 would still admit nominal steps, which is not a policy anyone
    /// intends. A very large factor admits any finite gap; if the admitted
    /// nodes are then so far from the query that they are no longer distinct
    /// at the query's precision, interpolation reports
    /// [`Error::InvalidInput`] rather than a position.
    pub fn new(gap_threshold_factor: f64) -> Result<Self> {
        if !gap_threshold_factor.is_finite() || gap_threshold_factor <= 1.0 {
            return Err(Error::InvalidInput(
                "gap_threshold_factor must be finite and greater than 1.0".to_string(),
            ));
        }
        Ok(Self {
            gap_threshold_factor,
            extrapolate: false,
        })
    }

    /// The multiple of the nominal spacing above which a gap splits a run.
    pub fn gap_threshold_factor(&self) -> f64 {
        self.gap_threshold_factor
    }
}

/// Indices of the nodes in the run preferred at `query`.
///
/// [`select_position_nodes`] starts from this window, and the satellite-arc
/// clock bracket uses it on its own records.
///
/// `node(i)` is the `i`-th of `n` ascending node epochs (J2000 seconds) and
/// `nominal` their nominal spacing (the smallest positive consecutive gap). The
/// rule, after RTKLIB `preceph.c` pephpos: take the last node strictly before
/// the query as the pivot (the first node when none is), as pephpos's binary
/// search does, moving it to the next run when the query sits within one
/// nominal spacing of a run beyond a coverage gap; then take the
/// [`run_window`] around the pivot. A window shorter than [`NEVILLE_POINTS`]
/// does not serve a position by itself; see [`select_position_nodes`]. No
/// nodes select an empty range.
pub(super) fn neville_window(
    n: usize,
    nominal: f64,
    gap_threshold_factor: f64,
    query: f64,
    node: impl Fn(usize) -> f64,
) -> core::ops::Range<usize> {
    if n == 0 {
        return 0..0;
    }
    let gap_thresh = gap_threshold_factor * nominal;

    // Last node strictly before the query, or the first node (RTKLIB pephpos:
    // `index = i <= 0 ? 0 : i - 1` after its search for the first node at or
    // after the query).
    let mut pivot = 0usize;
    while pivot + 1 < n && node(pivot + 1) < query {
        pivot += 1;
    }
    // The gap policy admits one nominal spacing of extrapolation from either
    // arc. Near the next arc, anchor the window there instead of extrapolating
    // the previous arc across the whole gap.
    if pivot + 1 < n
        && (node(pivot + 1) - node(pivot)) > gap_thresh
        && query >= node(pivot + 1) - nominal
    {
        pivot += 1;
    }
    run_window(n, gap_thresh, pivot, node)
}

/// The window of up to [`NEVILLE_POINTS`] nodes around `pivot` in its
/// contiguous run: the run extends from the pivot while consecutive spacings
/// stay within `gap_thresh`, and the window holds `min(NEVILLE_POINTS,
/// run_len)` consecutive nodes starting five before the pivot, shifted inward
/// at the run edges.
fn run_window(
    n: usize,
    gap_thresh: f64,
    pivot: usize,
    node: impl Fn(usize) -> f64,
) -> core::ops::Range<usize> {
    // Contiguous run [run_lo, run_hi) around the pivot: extend while the
    // neighbour gap stays within the threshold (do not cross a coverage gap).
    let mut run_lo = pivot;
    while run_lo > 0 && (node(run_lo) - node(run_lo - 1)) <= gap_thresh {
        run_lo -= 1;
    }
    let mut run_hi = pivot + 1;
    while run_hi < n && (node(run_hi) - node(run_hi - 1)) <= gap_thresh {
        run_hi += 1;
    }
    let run_len = run_hi - run_lo;

    // RTKLIB window: start (NMAX + 1) / 2 = 5 nodes before the pivot, width =
    // min(NEVILLE_POINTS, run_len), clamped to the run.
    let win = NEVILLE_POINTS.min(run_len);
    let half = (NEVILLE_POINTS / 2) as isize;
    let mut start = pivot as isize - half;
    if start < run_lo as isize {
        start = run_lo as isize;
    }
    if start + win as isize > run_hi as isize {
        start = run_hi as isize - win as isize;
    }
    let start = start as usize;
    start..start + win
}

pub(super) fn neville_window_at_epoch_query(
    node_count: usize,
    nominal: f64,
    gap_threshold_factor: f64,
    query: &ExactEpochQuery,
    node_seconds: impl Fn(usize) -> f64,
) -> core::ops::Range<usize> {
    if node_count == 0 {
        return 0..0;
    }
    let gap_threshold_s = gap_threshold_factor * nominal;
    let mut pivot_index = 0usize;
    while pivot_index + 1 < node_count
        && query_minus_node_cmp(query, node_seconds(pivot_index + 1), 0.0)
            == Some(core::cmp::Ordering::Greater)
    {
        pivot_index += 1;
    }
    if pivot_index + 1 < node_count
        && node_seconds(pivot_index + 1) - node_seconds(pivot_index) > gap_threshold_s
        && query_minus_node_cmp(query, node_seconds(pivot_index + 1), -nominal)
            .is_some_and(|ordering| ordering != core::cmp::Ordering::Less)
    {
        pivot_index += 1;
    }
    run_window(node_count, gap_threshold_s, pivot_index, node_seconds)
}

/// Sliding-window Neville interpolation over the nodes `window` selects.
///
/// Recipe: rotate each selected node's ECEF position about +z by
/// `OMEGA_E_DOT * (t_node - query)` into the query-epoch earth-fixed frame,
/// then Neville-interpolate each axis at the query. Inputs are ascending J2000
/// seconds (`x`) and km (`kx/ky/kz`); `window` comes from
/// [`select_position_nodes`] at the same query, so the interpolation reads the
/// nodes that selection reports.
fn interpolate_position_neville(
    x: &[f64],
    kx: &[f64],
    ky: &[f64],
    kz: &[f64],
    precise_query: PreciseQuery,
    window: core::ops::Range<usize>,
) -> (f64, f64, f64) {
    let start = window.start;
    let win = window.len();

    // Windowed nodes on the (t = node - query) abscissa, earth-rotation-corrected
    // into the query-epoch frame; query is t = 0.
    let mut t = [0.0f64; NEVILLE_POINTS];
    let mut px = [0.0f64; NEVILLE_POINTS];
    let mut py = [0.0f64; NEVILLE_POINTS];
    let mut pz = [0.0f64; NEVILLE_POINTS];
    for j in 0..win {
        let k = start + j;
        let tj = precise_query.offset_from(x[k]);
        let theta = OMEGA_E_DOT_RAD_S * tj;
        let s = libm::sin(theta);
        let c = libm::cos(theta);
        t[j] = tj;
        px[j] = c * kx[k] - s * ky[k];
        py[j] = s * kx[k] + c * ky[k];
        pz[j] = kz[k];
    }

    let x_km = neville(&t[..win], &px[..win]);
    let y_km = neville(&t[..win], &py[..win]);
    let z_km = neville(&t[..win], &pz[..win]);
    (x_km * KM_TO_M, y_km * KM_TO_M, z_km * KM_TO_M)
}

/// Neville's algorithm evaluated at 0, reproducing RTKLIB `rtkcmn.c` interppol
/// (the abscissa `x` carries node-minus-query offsets, so the query is 0).
pub(super) fn neville(x: &[f64], y: &[f64]) -> f64 {
    let n = y.len();
    let mut c: [f64; NEVILLE_POINTS] = [0.0; NEVILLE_POINTS];
    c[..n].copy_from_slice(&y[..n]);
    for j in 1..n {
        for i in 0..(n - j) {
            c[i] = (x[i + j] * c[i] - x[i] * c[i + 1]) / (x[i + j] - x[i]);
        }
    }
    c[0]
}

#[inline(always)]
fn neville_step<const J: usize, const LEN: usize>(
    x: &[f64; NEVILLE_POINTS],
    xy: &mut [[f64; 2]; NEVILLE_POINTS],
    z: &mut [f64; NEVILLE_POINTS],
) {
    for i in 0..LEN {
        let xj = x[i + J];
        let xi = x[i];
        let denom = xj - xi;
        xy[i][0] = (xj * xy[i][0] - xi * xy[i + 1][0]) / denom;
        xy[i][1] = (xj * xy[i][1] - xi * xy[i + 1][1]) / denom;
        z[i] = (xj * z[i] - xi * z[i + 1]) / denom;
    }
}

/// Three-axis 11-point Neville evaluation at 0, computing the exact same
/// arithmetic as calling [`neville`] independently for each axis while sharing
/// loop control and `(x[i + j] - x[i])` denominators across X, Y and Z.
pub(super) fn neville_3x11(
    x: &[f64; NEVILLE_POINTS],
    xy: &mut [[f64; 2]; NEVILLE_POINTS],
    z: &mut [f64; NEVILLE_POINTS],
) -> [f64; 3] {
    neville_step::<1, 10>(x, xy, z);
    neville_step::<2, 9>(x, xy, z);
    neville_step::<3, 8>(x, xy, z);
    neville_step::<4, 7>(x, xy, z);
    neville_step::<5, 6>(x, xy, z);
    neville_step::<6, 5>(x, xy, z);
    neville_step::<7, 4>(x, xy, z);
    neville_step::<8, 3>(x, xy, z);
    neville_step::<9, 2>(x, xy, z);
    neville_step::<10, 1>(x, xy, z);
    [xy[0][0], xy[0][1], z[0]]
}

/// Evaluate a not-a-knot cubic spline at `query`, reproducing
/// `scipy.interpolate.CubicSpline(x, y)(query)` bit-for-bit.
///
/// `x` must be strictly increasing with `x.len() == y.len() >= 2`.
#[cfg(all(test, sidereon_repo_tests))]
fn eval_cubic_spline(x: &[f64], y: &[f64], query: f64) -> f64 {
    let n = x.len();
    debug_assert_eq!(n, y.len());
    debug_assert!(n >= 2);

    let dydx = solve_not_a_knot_slopes(x, y);
    let (c0, c1, c2, c3) = hermite_segment_coeffs(x, y, &dydx);
    evaluate_ppoly(x, &c0, &c1, &c2, &c3, query)
}

/// Solve the not-a-knot tridiagonal system for the derivative values `s[i]` at
/// each node, exactly as `scipy.interpolate.CubicSpline.__init__` assembles it
/// (`_cubic.py`, SciPy 1.18.0) and `scipy.linalg.solve_banded((1,1), ...)`
/// solves it via LAPACK `dgtsv`.
///
/// Banded layout mirrors scipy's `A` of shape `(3, n)`:
/// - `A[1, :]` diagonal `d`
/// - `A[0, 1:]` upper diagonal `du` (i.e. `du[j]` couples row `j` to `j+1`)
/// - `A[2, :-1]` lower diagonal `dl` (i.e. `dl[j]` couples row `j+1` to `j`)
fn solve_not_a_knot_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();

    // dx[i] = x[i+1]-x[i]; slope[i] = (y[i+1]-y[i])/dx[i]. (scipy: np.diff / dxr)
    let mut dx = vec![0.0; n - 1];
    let mut slope = vec![0.0; n - 1];
    for i in 0..n - 1 {
        dx[i] = x[i + 1] - x[i];
        slope[i] = (y[i + 1] - y[i]) / dx[i];
    }

    // Special case n == 2: not-a-knot is replaced by clamped to the secant
    // slope on both ends (scipy `_cubic.py`: bc -> (1, slope[0])), giving the
    // straight-line Hermite - both derivatives equal slope[0].
    if n == 2 {
        return vec![slope[0], slope[0]];
    }

    // Special case n == 3 with not-a-knot on both ends: scipy builds a 3x3 dense
    // system (a parabola through the points) and solves it with
    // `scipy.linalg.solve`.
    if n == 3 {
        return solve_n3_parabola(&dx, &slope);
    }

    // General n >= 4: tridiagonal banded system.
    // Diagonal/off-diagonals as scipy fills them.
    // Interior rows i=1..n-2:
    //   d[i]   = 2*(dx[i-1]+dx[i])
    //   du[i]  (A[0, i+1]) = dx[i-1]
    //   dl[i-1](A[2, i-1]) = dx[i]
    //   b[i]   = 3*(dx[i]*slope[i-1] + dx[i-1]*slope[i])
    let mut d = vec![0.0; n];
    // upper diagonal du[j] for j in 0..n-1 couples row j -> j+1 (A[0, j+1]).
    let mut du = vec![0.0; n - 1];
    // lower diagonal dl[j] for j in 0..n-1 couples row j+1 -> j (A[2, j]).
    let mut dl = vec![0.0; n - 1];
    let mut b = vec![0.0; n];

    for i in 1..n - 1 {
        d[i] = 2.0 * (dx[i - 1] + dx[i]); // A[1, i]
        du[i] = dx[i - 1]; // A[0, i+1] -> our du index i (couples i->i+1)
        dl[i - 1] = dx[i]; // A[2, i-1] -> our dl index i-1 (couples i->i-1)
        b[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
    }

    // not-a-knot start (scipy):
    //   A[1,0]=dx[1]; A[0,1]=x[2]-x[0]; d=x[2]-x[0];
    //   b[0]=((dx[0]+2*d)*dx[1]*slope[0] + dx[0]^2*slope[1]) / d
    {
        let dd = x[2] - x[0];
        d[0] = dx[1]; // A[1,0]
        du[0] = dd; // A[0,1] couples row 0->1
        b[0] = ((dx[0] + 2.0 * dd) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / dd;
    }
    // not-a-knot end (scipy):
    //   A[1,-1]=dx[-2]; A[-1,-2]=x[-1]-x[-3]; d=x[-1]-x[-3];
    //   b[-1]=(dx[-1]^2*slope[-2] + (2*d+dx[-1])*dx[-2]*slope[-1]) / d
    // scipy's dx[-2] is the next-to-last interval, dx[n-3]; dx[-1] is dx[n-2].
    {
        let dd = x[n - 1] - x[n - 3];
        d[n - 1] = dx[n - 3]; // A[1,-1]
        dl[n - 2] = dd; // A[-1,-2] couples row n-1 -> n-2
        b[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3]
            + (2.0 * dd + dx[n - 2]) * dx[n - 3] * slope[n - 2])
            / dd;
    }

    dgtsv(dl, d, du, b)
}

/// n == 3 not-a-knot special case: scipy solves the dense 3x3 parabola system
/// `A s = b` with `scipy.linalg.solve`, which looks at the matrix first. A
/// symmetric matrix is solved by Cholesky (LAPACK `potrf`/`potrs`, upper
/// triangle), any other by LU (`getrf`/`getrs`). This `A` is symmetric exactly
/// when both spacings are 1.
fn solve_n3_parabola(dx: &[f64], slope: &[f64]) -> Vec<f64> {
    // A (scipy `_cubic.py` n==3 branch):
    //   A[0,0]=1 A[0,1]=1
    //   A[1,0]=dx[1] A[1,1]=2*(dx[0]+dx[1]) A[1,2]=dx[0]
    //   A[2,1]=1 A[2,2]=1
    // b:
    //   b[0]=2*slope[0]
    //   b[1]=3*(dx[0]*slope[1] + dx[1]*slope[0])
    //   b[2]=2*slope[1]
    let mut a = [
        [1.0, 1.0, 0.0],
        [dx[1], 2.0 * (dx[0] + dx[1]), dx[0]],
        [0.0, 1.0, 1.0],
    ];
    let mut b = [
        2.0 * slope[0],
        3.0 * (dx[0] * slope[1] + dx[1] * slope[0]),
        2.0 * slope[1],
    ];
    let symmetric = a[1][0] == a[0][1] && a[1][2] == a[2][1];
    if symmetric {
        potrf_potrs_upper3(&mut a, &mut b);
    } else {
        getrf_getrs3(&mut a, &mut b);
    }
    b.to_vec()
}

/// Tridiagonal solve with partial pivoting and one right-hand side.
///
/// `dl[i]` = sub-diagonal coupling row `i+1`->`i`; `d[i]` = diagonal; `du[i]` =
/// super-diagonal coupling row `i`->`i+1`. Reproduces Reference LAPACK
/// 3.12.1 `dgtsv` with separate multiplication and subtraction.
fn dgtsv(mut dl: Vec<f64>, mut d: Vec<f64>, mut du: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = d.len();

    if n == 1 {
        b[0] /= d[0];
        return b;
    }

    // Forward elimination, rows i = 0 .. n-3 (Fortran 1..N-2). On a pivot, the
    // fill-in second super-diagonal is stored back into `dl[i]` (NOT a separate
    // du2 array) - exactly as Reference-LAPACK dgtsv.f does; the back
    // substitution reads it as the B(I+2) coefficient.
    for i in 0..n.saturating_sub(2) {
        if d[i].abs() >= dl[i].abs() {
            // No pivot.
            let fact = dl[i] / d[i];
            d[i + 1] -= fact * du[i];
            b[i + 1] -= fact * b[i];
            dl[i] = 0.0;
        } else {
            // Pivot (swap rows i and i+1). Note `dl[i] = du[i+1]` happens
            // BEFORE `du[i+1] = -fact*dl[i]`, so the latter uses the new dl[i]
            // (= old du[i+1]).
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = du[i] - fact * temp;
            dl[i] = du[i + 1];
            du[i + 1] = -fact * dl[i];
            du[i] = temp;
            let tb = b[i];
            b[i] = b[i + 1];
            b[i + 1] = tb - fact * b[i + 1];
        }
    }

    // Row i = n-2 (Fortran I = N-1) - no du2 fill-in.
    if n > 1 {
        let i = n - 2;
        if d[i].abs() >= dl[i].abs() {
            let fact = dl[i] / d[i];
            d[i + 1] -= fact * du[i];
            b[i + 1] -= fact * b[i];
        } else {
            let fact = d[i] / dl[i];
            d[i] = dl[i];
            let temp = d[i + 1];
            d[i + 1] = du[i] - fact * temp;
            du[i] = temp;
            let tb = b[i];
            b[i] = b[i + 1];
            b[i + 1] = tb - fact * b[i + 1];
        }
    }

    // Back substitution.
    b[n - 1] /= d[n - 1];
    if n > 1 {
        b[n - 2] = (b[n - 2] - du[n - 2] * b[n - 1]) / d[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        b[i] = (b[i] - du[i] * b[i + 1] - dl[i] * b[i + 2]) / d[i];
    }

    b
}

/// Reference LAPACK `dgetrf` and `dgetrs` on a 3x3 system, NRHS=1, in the
/// operation order of Reference LAPACK 3.12.1 with separate multiplication
/// and subtraction. At this size `dgetrf` runs the recursive
/// `dgetrf2`: the first column is pivoted and scaled by the pivot's
/// reciprocal, `dgemm` updates the trailing 2x2 block, and the block is
/// factored the same way. `dgetrs` applies the row interchanges to `b`, then
/// solves with `dtrsm` column by column, unit lower triangle then upper.
/// The factors overwrite `a`; the solution overwrites `b`.
fn getrf_getrs3(a: &mut [[f64; 3]; 3], b: &mut [f64; 3]) {
    let mut pivots = [0usize, 1, 2];
    getrf2_column3(a, &mut pivots, 0);
    let pivot = pivots[0];
    if pivot != 0 {
        for column in 1..3 {
            let swapped = a[0][column];
            a[0][column] = a[pivot][column];
            a[pivot][column] = swapped;
        }
    }
    // dgemm: A22 = A22 + (-A12) * A21, one multiplier per column.
    for column in 1..3 {
        let multiplier = -a[0][column];
        for row in 1..3 {
            a[row][column] += multiplier * a[row][0];
        }
    }
    getrf2_column3(a, &mut pivots, 1);
    let pivot = pivots[1];
    if pivot != 1 {
        for column in [0, 2] {
            let swapped = a[1][column];
            a[1][column] = a[pivot][column];
            a[pivot][column] = swapped;
        }
    }
    a[2][2] -= a[1][2] * a[2][1];

    for (row, &pivot) in pivots.iter().enumerate() {
        if pivot != row {
            b.swap(row, pivot);
        }
    }
    for column in 0..3 {
        if b[column] != 0.0 {
            for row in column + 1..3 {
                b[row] -= b[column] * a[row][column];
            }
        }
    }
    dtrsm_upper_no_transpose3(a, b);
}

/// One column step of `dgetrf2` on rows `column..3`: `idamax` picks the first
/// row of largest magnitude, the pivot is swapped into place, and the entries
/// below it are multiplied by its reciprocal (divided when the pivot is below
/// the smallest normal number).
fn getrf2_column3(a: &mut [[f64; 3]; 3], pivots: &mut [usize; 3], column: usize) {
    let mut pivot = column;
    for row in column + 1..3 {
        if a[row][column].abs() > a[pivot][column].abs() {
            pivot = row;
        }
    }
    pivots[column] = pivot;
    if a[pivot][column] == 0.0 {
        return;
    }
    if pivot != column {
        let swapped = a[column][column];
        a[column][column] = a[pivot][column];
        a[pivot][column] = swapped;
    }
    if a[column][column].abs() >= f64::MIN_POSITIVE {
        let reciprocal = 1.0 / a[column][column];
        for row in column + 1..3 {
            a[row][column] *= reciprocal;
        }
    } else {
        for row in column + 1..3 {
            a[row][column] /= a[column][column];
        }
    }
}

/// Reference LAPACK `dpotrf` and `dpotrs` with the upper triangle on a 3x3
/// symmetric positive definite system, NRHS=1, in the operation order of the
/// pinned build. At this size `dpotrf` runs the recursive `dpotrf2`: the
/// square root of the first diagonal entry, the first row divided by it
/// (`dtrsm`), the trailing 2x2 block less the products of that row, each
/// formed on its own (`dsyrk`), and the block factored the same way. `dpotrs`
/// solves `U^T z = b` row by row, then `U s = z` column by column.
fn potrf_potrs_upper3(a: &mut [[f64; 3]; 3], b: &mut [f64; 3]) {
    a[0][0] = libm::sqrt(a[0][0]);
    a[0][1] /= a[0][0];
    a[0][2] /= a[0][0];
    for column in 1..3 {
        for row in 1..=column {
            // dsyrk: C = alpha*TEMP + beta*C with alpha = -1, beta = 1.
            let product = a[0][row] * a[0][column];
            a[row][column] -= product;
        }
    }
    a[1][1] = libm::sqrt(a[1][1]);
    a[1][2] /= a[1][1];
    let product = a[1][2] * a[1][2];
    a[2][2] -= product;
    a[2][2] = libm::sqrt(a[2][2]);

    for row in 0..3 {
        let mut value = b[row];
        for earlier in 0..row {
            value -= a[earlier][row] * b[earlier];
        }
        b[row] = value / a[row][row];
    }
    dtrsm_upper_no_transpose3(a, b);
}

/// Reference BLAS `dtrsm` (left, upper, no transpose, non-unit diagonal) on a
/// 3x3 triangle and one right-hand side: from the last row up, a nonzero entry
/// is divided by its diagonal and then removed from the rows above it.
fn dtrsm_upper_no_transpose3(a: &[[f64; 3]; 3], b: &mut [f64; 3]) {
    for column in (0..3).rev() {
        if b[column] != 0.0 {
            b[column] /= a[column][column];
            for row in 0..column {
                b[row] -= b[column] * a[row][column];
            }
        }
    }
}

/// Build the per-segment PPoly coefficients exactly as
/// `scipy.interpolate.CubicHermiteSpline.__init__` (SciPy 1.18.0):
///
/// ```text
/// dxr   = x[i+1]-x[i]
/// slope = (y[i+1]-y[i])/dxr
/// t     = (dydx[i] + dydx[i+1] - 2*slope)/dxr
/// c0 = t/dxr
/// c1 = (slope - dydx[i])/dxr - t
/// c2 = dydx[i]
/// c3 = y[i]
/// ```
///
/// for segment `i` between `x[i]` and `x[i+1]`, with local variable
/// `s = xval - x[i]`.
fn hermite_segment_coeffs(
    x: &[f64],
    y: &[f64],
    dydx: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut c0 = vec![0.0; n - 1];
    let mut c1 = vec![0.0; n - 1];
    let mut c2 = vec![0.0; n - 1];
    let mut c3 = vec![0.0; n - 1];
    for i in 0..n - 1 {
        let dxr = x[i + 1] - x[i];
        let slope = (y[i + 1] - y[i]) / dxr;
        let t = (dydx[i] + dydx[i + 1] - 2.0 * slope) / dxr;
        c0[i] = t / dxr;
        c1[i] = (slope - dydx[i]) / dxr - t;
        c2[i] = dydx[i];
        c3[i] = y[i];
    }
    (c0, c1, c2, c3)
}

/// Evaluate the PPoly at `query`, reproducing scipy `_ppoly.evaluate` /
/// `find_interval_ascending` (extrapolate=True) and `evaluate_poly1` (dx=0).
///
/// Interval selection: the largest `i` with `x[i] <= query`, clamped to
/// `[0, n-2]`; `query == x[n-1]` maps to interval `n-2` (right-closed); out of
/// bounds extrapolates from interval 0 (below) or `n-2` (above).
///
/// Evaluation order (`evaluate_poly1`, dx=0): with `s = query - x[i]` and
/// `z` accumulating powers via repeated `z *= s`,
/// `res = c3 + c2*s + c1*s^2 + c0*s^3` summed low-power-first.
fn evaluate_ppoly(x: &[f64], c0: &[f64], c1: &[f64], c2: &[f64], c3: &[f64], query: f64) -> f64 {
    let n = x.len();
    let last = n - 2; // last interval index

    // find_interval_ascending with extrapolate=True.
    let interval = if query.is_nan() {
        // scipy returns -1 -> NaN out; propagate NaN.
        return f64::NAN;
    } else if query < x[0] {
        0
    } else if query > x[n - 1] {
        last
    } else {
        // x[0] <= query <= x[n-1]: binary search for i with x[i] <= query < x[i+1];
        // query == x[n-1] -> n-2.
        if query == x[n - 1] {
            last
        } else {
            let mut lo = 0usize;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if x[mid] <= query {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        }
    };

    // evaluate_poly1 (dx=0): res = sum_{kp} c[K-kp-1] * z, z = s^kp built by *=.
    let s = query - x[interval];
    let mut res = 0.0;
    let mut z = 1.0;
    // kp = 0 -> coefficient c3 (lowest power), kp=1 -> c2, kp=2 -> c1, kp=3 -> c0.
    res += c3[interval] * z;
    z *= s;
    res += c2[interval] * z;
    z *= s;
    res += c1[interval] * z;
    z *= s;
    res += c0[interval] * z;
    res
}

/// Evaluate the sample-backed clock spline.
#[cfg(all(test, sidereon_repo_tests))]
pub(super) fn eval_cubic_spline_for_test(x: &[f64], y: &[f64], query: f64) -> f64 {
    eval_cubic_spline(x, y, query)
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used)]
mod exact_query_tests {
    use super::*;

    fn query_with_offset(epoch_s: f64, offset_s: f64) -> ExactEpochQuery {
        ExactEpoch::from_binary_j2000_seconds(epoch_s)
            .expect("test epoch is representable")
            .checked_add_binary_seconds(offset_s)
            .expect("test offset is representable")
    }

    #[test]
    fn exact_position_stencil_distinguishes_equal_rounded_node_queries() {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = (0..20).map(|index| base_s + index as f64 * 60.0).collect();
        let center_query =
            ExactEpoch::from_binary_j2000_seconds(nodes[10]).expect("test node is representable");
        let before = center_query
            .clone()
            .checked_sub_binary_seconds(1.0e-10)
            .expect("test offset is representable");
        let after = center_query
            .clone()
            .checked_add_binary_seconds(1.0e-10)
            .expect("test offset is representable");

        assert_eq!(before.j2000_seconds(), after.j2000_seconds());
        assert_eq!(before.seconds_since_query(&center_query), -1.0e-10);
        assert_eq!(after.seconds_since_query(&center_query), 1.0e-10);
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &before, 1.5, |index| nodes[index]),
            Ok(4..15)
        );
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &after, 1.5, |index| nodes[index]),
            Ok(5..16)
        );
    }

    #[test]
    fn exact_position_coverage_edges_use_exact_threshold_side() {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = (0..20).map(|index| base_s + index as f64 * 60.0).collect();
        let first_node =
            ExactEpoch::from_binary_j2000_seconds(nodes[0]).expect("test node is representable");
        let before_lower_edge = first_node
            .clone()
            .checked_sub_binary_seconds(60.0 + 1.0e-10)
            .expect("test offset is representable");
        let inside_lower_edge = first_node
            .checked_sub_binary_seconds(60.0 - 1.0e-10)
            .expect("test offset is representable");
        let last_node = ExactEpoch::from_binary_j2000_seconds(*nodes.last().expect("nodes exist"))
            .expect("test node is representable");
        let inside_upper_edge = last_node
            .clone()
            .checked_add_binary_seconds(60.0 - 1.0e-10)
            .expect("test offset is representable");
        let after_upper_edge = last_node
            .checked_add_binary_seconds(60.0 + 1.0e-10)
            .expect("test offset is representable");

        assert_eq!(
            before_lower_edge.j2000_seconds(),
            inside_lower_edge.j2000_seconds()
        );
        assert_eq!(
            inside_upper_edge.j2000_seconds(),
            after_upper_edge.j2000_seconds()
        );
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &before_lower_edge, 1.5, |index| {
                nodes[index]
            }),
            Err(NodeRefusal::OutOfRange)
        );
        assert!(select_position_nodes_at_epoch_query(
            nodes.len(),
            &inside_lower_edge,
            1.5,
            |index| { nodes[index] }
        )
        .is_ok());
        assert!(select_position_nodes_at_epoch_query(
            nodes.len(),
            &inside_upper_edge,
            1.5,
            |index| { nodes[index] }
        )
        .is_ok());
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &after_upper_edge, 1.5, |index| {
                nodes[index]
            }),
            Err(NodeRefusal::OutOfRange)
        );
    }

    #[test]
    fn exact_position_gap_refusal_uses_exact_threshold_side() {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = (0..11)
            .chain(15..26)
            .map(|index| base_s + index as f64 * 60.0)
            .collect();
        let edge_query = ExactEpoch::from_binary_j2000_seconds(base_s + 10.0 * 60.0)
            .expect("test node is representable");
        let before_edge = edge_query
            .clone()
            .checked_add_binary_seconds(60.0 - 1.0e-10)
            .expect("test offset is representable");
        let after_edge = edge_query
            .checked_add_binary_seconds(60.0 + 1.0e-10)
            .expect("test offset is representable");

        assert_eq!(before_edge.j2000_seconds(), after_edge.j2000_seconds());
        assert!(
            select_position_nodes_at_epoch_query(nodes.len(), &before_edge, 1.5, |index| {
                nodes[index]
            })
            .is_ok()
        );
        assert_eq!(
            select_position_nodes_at_epoch_query(nodes.len(), &after_edge, 1.5, |index| nodes
                [index]),
            Err(NodeRefusal::OutOfRange)
        );
    }

    /// The selections of both selectors at `offset_s` seconds from the node
    /// epoch `base_s + 60 * index` on nodes `base_s + 60 * k` for each `k` in
    /// `indices`. The scalar selector reads offsets from the query, as the
    /// satellite-arc fallback forms them.
    fn gap_selections(
        indices: &[u32],
        index: u32,
        offset_s: f64,
    ) -> [core::result::Result<core::ops::Range<usize>, NodeRefusal>; 2] {
        let base_s = 800_000_000.0;
        let nodes: Vec<f64> = indices
            .iter()
            .map(|&k| base_s + f64::from(k) * 60.0)
            .collect();
        let query = query_with_offset(base_s + f64::from(index) * 60.0, offset_s);
        let scalar = select_position_nodes(nodes.len(), 0.0, 1.5, |slot| {
            f64::from(indices[slot]) * 60.0 - (f64::from(index) * 60.0 + offset_s)
        });
        let exact =
            select_position_nodes_at_epoch_query(nodes.len(), &query, 1.5, |slot| nodes[slot]);
        [scalar, exact]
    }

    #[test]
    fn gap_selection_takes_a_complete_earlier_run_only_within_one_spacing() {
        use NodeRefusal::{Insufficient, OutOfRange};
        type Selection = core::result::Result<core::ops::Range<usize>, NodeRefusal>;
        let both = |selection: Selection| [selection.clone(), selection];
        let short_after: Vec<u32> = (0..=10).chain([12]).collect();
        let short_before: Vec<u32> = [0].into_iter().chain(2..=12).collect();
        let both_short: Vec<u32> = (0..=4).chain(6..=12).collect();
        let both_complete: Vec<u32> = (0..=10).chain(12..=22).collect();
        let wider: Vec<u32> = (0..=10).chain([13]).collect();
        let cases: [(&[u32], u32, f64, Selection); 19] = [
            // The later run is short: the complete earlier run serves up to
            // one spacing past its end, the midpoint, and no farther.
            (short_after.as_slice(), 10, 60.0 - 1.0e-6, Ok(0..11)),
            (short_after.as_slice(), 10, 60.0, Ok(0..11)),
            (
                short_after.as_slice(),
                10,
                60.0 + 1.0e-6,
                Err(Insufficient { nodes: 1 }),
            ),
            (
                short_after.as_slice(),
                12,
                0.0,
                Err(Insufficient { nodes: 1 }),
            ),
            // Mirrored: the later run is complete and preferred from the
            // midpoint; before it the short run is preferred and the complete
            // run is out of reach.
            (
                short_before.as_slice(),
                1,
                -1.0e-6,
                Err(Insufficient { nodes: 1 }),
            ),
            (short_before.as_slice(), 1, 0.0, Ok(1..12)),
            (short_before.as_slice(), 1, 1.0e-6, Ok(1..12)),
            // Both runs short: the preferred run's count is the refusal.
            (
                both_short.as_slice(),
                5,
                -1.0e-6,
                Err(Insufficient { nodes: 5 }),
            ),
            (
                both_short.as_slice(),
                5,
                0.0,
                Err(Insufficient { nodes: 7 }),
            ),
            (
                both_short.as_slice(),
                5,
                1.0e-6,
                Err(Insufficient { nodes: 7 }),
            ),
            // Both runs complete: the preferred run serves either side.
            (both_complete.as_slice(), 11, -1.0e-6, Ok(0..11)),
            (both_complete.as_slice(), 11, 0.0, Ok(11..22)),
            (both_complete.as_slice(), 11, 1.0e-6, Ok(11..22)),
            // A three-spacing gap: past one spacing from the earlier run the
            // query is out of range until one spacing before the later run,
            // where the short later run is preferred and the earlier run is two
            // spacings away.
            (wider.as_slice(), 11, 0.0, Ok(0..11)),
            (wider.as_slice(), 11, 1.0e-6, Err(OutOfRange)),
            (wider.as_slice(), 11, 30.0, Err(OutOfRange)),
            (wider.as_slice(), 12, -1.0e-6, Err(OutOfRange)),
            (wider.as_slice(), 12, 0.0, Err(Insufficient { nodes: 1 })),
            (wider.as_slice(), 12, 30.0, Err(Insufficient { nodes: 1 })),
        ];
        // Regression lock: the arc choice is local policy, so the expected
        // slots are pinned here rather than taken from a reference.
        for (indices, index, offset_s, expected) in cases {
            assert_eq!(
                gap_selections(indices, index, offset_s),
                both(expected),
                "nodes {indices:?} at node {index} {offset_s:+} s"
            );
        }
    }

    #[test]
    fn exact_clock_uses_exact_interval_event_and_nearest_arc_ties() {
        let base_s = 800_000_000.0;
        let arc = ClockSplineArc {
            x: vec![base_s, base_s + 1.0, base_s + 2.0],
            c0: vec![0.0, 0.0],
            c1: vec![0.0, 0.0],
            c2: vec![1.0, 2.0],
            c3: vec![0.0, 100.0],
        };
        let node_query = ExactEpoch::from_binary_j2000_seconds(base_s + 1.0)
            .expect("test node is representable");
        let before = node_query
            .clone()
            .checked_sub_binary_seconds(1.0e-10)
            .expect("test offset is representable");
        let after = node_query
            .checked_add_binary_seconds(1.0e-10)
            .expect("test offset is representable");
        let before_value = evaluate_ppoly_at_epoch_query(&arc, &before)
            .expect("test clock nodes are representable");
        let after_value = evaluate_ppoly_at_epoch_query(&arc, &after)
            .expect("test clock nodes are representable");
        assert!(after_value - before_value > 99.0);

        let event_arcs = [
            ClockSplineArc {
                x: vec![base_s, base_s + 1.0],
                c0: vec![0.0],
                c1: vec![0.0],
                c2: vec![0.0],
                c3: vec![11.0],
            },
            ClockSplineArc {
                x: vec![base_s + 4.0, base_s + 5.0],
                c0: vec![0.0],
                c1: vec![0.0],
                c2: vec![0.0],
                c3: vec![22.0],
            },
        ];
        let event_query = ExactEpoch::from_binary_j2000_seconds(base_s + 4.0)
            .expect("test event is representable");
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &event_query),
            Some(22.0 * US_TO_S)
        );
        let tie_query = query_with_offset(base_s, 2.5);
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &tie_query),
            Some(11.0 * US_TO_S)
        );
        let before_tie = query_with_offset(base_s, 2.5 - 1.0e-10);
        let after_tie = query_with_offset(base_s, 2.5 + 1.0e-10);
        assert_eq!(before_tie.j2000_seconds(), after_tie.j2000_seconds());
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &before_tie),
            Some(11.0 * US_TO_S)
        );
        assert_eq!(
            interpolate_fitted_clock_at_epoch_query(&event_arcs, &after_tie),
            Some(22.0 * US_TO_S)
        );
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod interp_tests;
