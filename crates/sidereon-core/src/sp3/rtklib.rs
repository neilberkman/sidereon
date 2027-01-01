use super::grid::TICKS_PER_SECOND;
use super::interp::{
    neville_3x11, neville_window, select_position_nodes, sp3_epoch_j2000_seconds,
    Sp3InterpolationOptions, NEVILLE_POINTS,
};
use super::{Sp3, Sp3AccuracyValue, Sp3State, Sp3TimeSystem, BAD_CLOCK_US};
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::math::sincos_exact;
use crate::astro::time::civil::{
    days_from_seconds, fraction_past_leap_minute_end, j2000_seconds_from_split,
    leap_minute_before_boundary, record_form, J2000_MIDNIGHT_JD, J2000_NOON_OFFSET_S,
};
use crate::astro::time::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
use crate::astro::time::scales::utc_day_last_minute_end_s_at_jd;
use crate::astro::time::RtklibEpoch;
use crate::constants::{C_M_S, KM_TO_M, OMEGA_E_DOT_RAD_S, SECONDS_PER_DAY};
use crate::frame::{ItrfPositionM, ItrfVelocityMS};
use crate::{Error, GnssSatelliteId, Result};
use std::borrow::Cow;
use std::collections::BTreeMap;

pub(super) const MAX_EXTRAPOLATION_S: f64 = 900.0;
const STEP_S: f64 = crate::rinex_nav::EPHPOS_STEP_S;
/// RTKLIB `preceph.c` `EXTERR_EPH`, the orbit extrapolation error (m/s²).
const EXTERR_EPH: f64 = 5.0e-7;
/// RTKLIB `preceph.c` `EXTERR_CLK`, the clock extrapolation error (m/s).
const EXTERR_CLK: f64 = 1.0e-3;

const NODE_HAS_ORBIT: u8 = 1 << 0;
const NODE_HAS_CLOCK: u8 = 1 << 1;
const NODE_CLOCK_EVENT: u8 = 1 << 2;
const NODE_HAS_RECORD: u8 = 1 << 3;

#[derive(Debug, Clone, Copy)]
struct DenseNode {
    orbit_m: [f64; 3],
    clock_s: f64,
    flags: u8,
}

impl DenseNode {
    const EMPTY: Self = Self {
        orbit_m: [0.0; 3],
        clock_s: 0.0,
        flags: 0,
    };

    #[inline(always)]
    fn orbit(self) -> Option<[f64; 3]> {
        (self.flags & NODE_HAS_ORBIT != 0).then_some(self.orbit_m)
    }

    #[inline(always)]
    fn clock(self) -> Option<f64> {
        (self.flags & NODE_HAS_CLOCK != 0).then_some(self.clock_s)
    }

    #[inline(always)]
    fn has_clock_event(self) -> bool {
        self.flags & NODE_CLOCK_EVENT != 0
    }

    #[inline(always)]
    fn has_record(self) -> bool {
        self.flags & NODE_HAS_RECORD != 0
    }
}

#[derive(Debug, Clone)]
enum CachedEpochAxis {
    BorrowedRtklib,
    Owned(Vec<(RtklibEpoch, usize)>),
    NonIncreasing,
    OutOfRange,
}

impl CachedEpochAxis {
    fn from_result(result: Result<Cow<'_, [(RtklibEpoch, usize)]>>) -> Self {
        match result {
            Ok(Cow::Borrowed(_)) => Self::BorrowedRtklib,
            Ok(Cow::Owned(v)) => Self::Owned(v),
            Err(Error::EpochOutOfRange) => Self::OutOfRange,
            Err(_) => Self::NonIncreasing,
        }
    }

    fn as_cow<'a>(
        &'a self,
        rtklib: &'a [(RtklibEpoch, usize)],
    ) -> Result<Cow<'a, [(RtklibEpoch, usize)]>> {
        match self {
            Self::BorrowedRtklib => Ok(Cow::Borrowed(rtklib)),
            Self::Owned(v) => Ok(Cow::Borrowed(v.as_slice())),
            Self::NonIncreasing => Err(non_increasing_epochs()),
            Self::OutOfRange => Err(Error::EpochOutOfRange),
        }
    }
}

/// Lazily constructed dense satellite-major table and cached epoch axes for [`Sp3`].
#[derive(Debug, Clone)]
pub(super) struct Sp3DenseIndex {
    sat_ids: Vec<GnssSatelliteId>,
    num_epochs: usize,
    nodes: Vec<DenseNode>,
    cached_time_scale: TimeScale,
    product_epochs: CachedEpochAxis,
    gpst_epochs: CachedEpochAxis,
}

impl Sp3DenseIndex {
    fn build(sp3: &Sp3) -> Self {
        let num_epochs = sp3
            .epochs
            .len()
            .max(sp3.interp_raw.len())
            .max(sp3.clock_records.len());
        let mut sat_ids: Vec<GnssSatelliteId> = Vec::new();
        for map in &sp3.interp_raw {
            sat_ids.extend(map.keys().copied());
        }
        for map in &sp3.clock_records {
            sat_ids.extend(map.keys().copied());
        }
        sat_ids.sort_unstable();
        sat_ids.dedup();

        let mut nodes = vec![DenseNode::EMPTY; sat_ids.len() * num_epochs];
        for epoch_idx in 0..num_epochs {
            if let Some(raw_map) = sp3.interp_raw.get(epoch_idx) {
                for (&sat, raw) in raw_map {
                    if let Ok(sat_idx) = sat_ids.binary_search(&sat) {
                        let slot = &mut nodes[sat_idx * num_epochs + epoch_idx];
                        slot.flags |= NODE_HAS_RECORD;
                        if raw.clock_event {
                            slot.flags |= NODE_CLOCK_EVENT;
                        }
                        if raw.km != [0.0; 3] && !raw.km.iter().any(|&v| is_sentinel_coordinate(v))
                        {
                            slot.orbit_m = raw.km.map(|v| v * KM_TO_M);
                            slot.flags |= NODE_HAS_ORBIT;
                        }
                        if let Some(clock_s) = sp3.clock_node(sat, epoch_idx, false) {
                            slot.clock_s = clock_s;
                            slot.flags |= NODE_HAS_CLOCK;
                        }
                    }
                }
            }
            if let Some(clk_map) = sp3.clock_records.get(epoch_idx) {
                for (&sat, rec) in clk_map {
                    if let Ok(sat_idx) = sat_ids.binary_search(&sat) {
                        let slot = &mut nodes[sat_idx * num_epochs + epoch_idx];
                        slot.flags |= NODE_HAS_RECORD;
                        if rec.flags.clock_event {
                            slot.flags |= NODE_CLOCK_EVENT;
                        }
                        if (slot.flags & NODE_HAS_CLOCK) == 0 {
                            if let Some(clock_s) = sp3.clock_node(sat, epoch_idx, false) {
                                slot.clock_s = clock_s;
                                slot.flags |= NODE_HAS_CLOCK;
                            }
                        }
                    }
                }
            }
        }

        let scale = sp3.header.time_scale;
        let product_epochs = CachedEpochAxis::from_result(sp3.epochs_on_axis_over(
            &sp3.parsed_epochs,
            uses_civil_leap_labels(scale),
            |epoch, leap| Ok(continuous_civil_epoch(scale, epoch, leap)),
        ));
        let needs_gpst_conversion = matches!(
            scale,
            TimeScale::Utc | TimeScale::Bdt | TimeScale::Tai | TimeScale::Glonasst
        );
        let gpst_epochs = CachedEpochAxis::from_result(sp3.epochs_on_axis_over(
            &sp3.parsed_epochs,
            needs_gpst_conversion,
            |epoch, leap| {
                let shifted = match scale {
                    TimeScale::Utc => Some(epoch.utc_label_to_gps(leap)),
                    TimeScale::Bdt => epoch.checked_shift_seconds(14),
                    TimeScale::Tai => epoch.checked_shift_seconds(-19),
                    TimeScale::Glonasst => continuous_civil_epoch(scale, epoch, leap)
                        .checked_shift_seconds(-civil_utc_shift_s(scale)),
                    _ => Some(epoch),
                };
                shifted.ok_or(Error::EpochOutOfRange)
            },
        ));

        Self {
            sat_ids,
            num_epochs,
            nodes,
            cached_time_scale: scale,
            product_epochs,
            gpst_epochs,
        }
    }

    #[inline]
    fn sat_index(&self, sat: GnssSatelliteId) -> Option<usize> {
        self.sat_ids.binary_search(&sat).ok()
    }

    #[inline]
    fn sat_nodes_by_index(&self, sat_idx: usize) -> &[DenseNode] {
        let base = sat_idx * self.num_epochs;
        &self.nodes[base..base + self.num_epochs]
    }

    #[inline]
    fn sat_nodes(&self, sat: GnssSatelliteId) -> Option<&[DenseNode]> {
        let sat_idx = self.sat_index(sat)?;
        Some(self.sat_nodes_by_index(sat_idx))
    }
}

/// Borrowed view of an [`Sp3`] with its epoch axis validated once for a batch of
/// queries over the immutable borrow.
pub(crate) struct PreparedSp3<'a> {
    sp3: &'a Sp3,
    epochs: Option<Cow<'a, [(RtklibEpoch, usize)]>>,
    dense: &'a Sp3DenseIndex,
}

impl<'a> PreparedSp3<'a> {
    pub(crate) fn new(sp3: &'a Sp3) -> Self {
        let dense = sp3.dense_index();
        let epochs = sp3.product_epochs().ok();
        Self { sp3, epochs, dense }
    }

    pub(crate) fn sp3(&self) -> &Sp3 {
        self.sp3
    }

    pub(crate) fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        query: f64,
        before_hint: &mut usize,
        sat_hint: &mut Option<(GnssSatelliteId, Option<usize>)>,
    ) -> Result<([f64; 3], Option<f64>)> {
        let epoch = self.sp3.product_scalar_query_epoch(query)?;
        self.eval(sat, epoch, None, before_hint, sat_hint)
    }

    pub(crate) fn position_after_ephpos_step(
        &self,
        sat: GnssSatelliteId,
        query: f64,
        before_hint: &mut usize,
        sat_hint: &mut Option<(GnssSatelliteId, Option<usize>)>,
    ) -> Result<[f64; 3]> {
        let epoch = self.sp3.product_scalar_query_epoch(query)?;
        self.eval(sat, epoch, Some(STEP_S), before_hint, sat_hint)
            .map(|(position, _)| position)
    }

    fn eval(
        &self,
        satellite: GnssSatelliteId,
        mut epoch: RtklibEpoch,
        step_s: Option<f64>,
        before_hint: &mut usize,
        sat_hint: &mut Option<(GnssSatelliteId, Option<usize>)>,
    ) -> Result<([f64; 3], Option<f64>)> {
        let Some(epochs) = self.epochs.as_deref() else {
            return self.sp3.product_orbit_clock(satellite, epoch, step_s);
        };
        if let Some(step_s) = step_s {
            epoch = epoch
                .checked_add_seconds(step_s)
                .ok_or(Error::EpochOutOfRange)?;
        }
        let sat_idx = match *sat_hint {
            Some((cached_sat, idx)) if cached_sat == satellite => idx,
            _ => {
                let idx = self.dense.sat_index(satellite);
                *sat_hint = Some((satellite, idx));
                idx
            }
        };
        let sat_nodes = sat_idx.map(|idx| self.dense.sat_nodes_by_index(idx));
        self.sp3.product_orbit_clock_with_epochs_and_nodes(
            epochs,
            sat_nodes,
            satellite,
            epoch,
            Some(before_hint),
        )
    }
}

/// One satellite clock record aligned with a retained product epoch index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ProductClockRecord {
    pub(super) epoch_index: u32,
    pub(super) clock_s: Option<f64>,
    pub(super) clock_event: bool,
}

// The 10 ns grid fraction is at least 10 ns below one second.
#[allow(clippy::expect_used)]
pub(super) fn epoch_from_grid_tick(tick: i128) -> RtklibEpoch {
    let whole = tick.div_euclid(TICKS_PER_SECOND);
    let second = whole.rem_euclid(60) as f64;
    let fractional = tick.rem_euclid(TICKS_PER_SECOND) as f64 / TICKS_PER_SECOND as f64;
    RtklibEpoch::new(whole as i64, (second + fractional) - second)
        .expect("a civil grid tick has a fractional second")
}

impl Sp3 {
    /// Evaluate a GPS-time SP3 product using RTKLIB's `peph2pos` equations.
    ///
    /// Velocity is a forward 1 ms difference. Each evaluation epoch must lie
    /// within 900 s of product coverage and have 11 consecutive usable
    /// position nodes. An epoch outside the records of `satellite` is refused with
    /// [`Error::EpochOutOfRange`] unless
    /// [`Sp3InterpolationOptions::with_extrapolate`] states extrapolation. Positions are rotated for Earth rotation before
    /// Neville interpolation in metres.
    ///
    /// The linear SP3 clock at `epoch` includes the eccentricity correction.
    /// The returned clock rate omits it and requires clocks at both evaluation
    /// epochs. Antenna and separate clock-product corrections are omitted.
    pub fn position_rtklib(
        &self,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Sp3State> {
        self.require_rtklib_gps_time()?;
        let refused = !self.interpolation.extrapolate()
            && self.is_outside_records_on(&self.epoch_rtklib, satellite, epoch, 0.0);
        let next_epoch = epoch
            .checked_add_seconds(STEP_S)
            .ok_or(Error::EpochOutOfRange)?;
        let (pos, clock) = self.pephpos(&self.epoch_rtklib, satellite, epoch, true)?;
        if refused {
            return Err(Error::EpochOutOfRange);
        }
        let (next_pos, next_clock) =
            self.pephpos(&self.epoch_rtklib, satellite, next_epoch, true)?;
        let vel: [f64; 3] = core::array::from_fn(|i| (next_pos[i] - pos[i]) / STEP_S);
        let pos = pos.map(|coordinate| coordinate + 0.0);
        let position = ItrfPositionM::new(pos[0], pos[1], pos[2])
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let velocity = ItrfVelocityMS::new(vel[0], vel[1], vel[2])
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let clock_s = clock.map(|clock| clock - relativity(pos, vel));
        let clock_rate_s_s = clock
            .zip(next_clock)
            .map(|(clock, next)| (next - clock) / STEP_S);
        if clock_s.is_some_and(|value| !value.is_finite())
            || clock_rate_s_s.is_some_and(|value| !value.is_finite())
        {
            return Err(Error::InvalidInput(
                "non-finite interpolated SP3 clock".into(),
            ));
        }
        Ok(Sp3State {
            position,
            clock_s,
            velocity: Some(velocity),
            clock_rate_s_s,
            flags: Default::default(),
        })
    }

    /// Evaluate an SP3 transmission state by composing `peph2pos` with a
    /// pseudorange light-time estimate and one SP3 product clock correction.
    ///
    /// The pseudorange must be finite and positive, in metres. Subtracts its
    /// light time from reception, then subtracts the SP3 clock before the
    /// eccentricity correction. A missing clock at the light-time epoch
    /// returns [`Error::EpochOutOfRange`]. The returned epoch retains the
    /// fractional second, and the final state follows [`Self::position_rtklib`].
    pub fn transmit_state_rtklib(
        &self,
        satellite: GnssSatelliteId,
        receive_epoch: RtklibEpoch,
        pseudorange_m: f64,
    ) -> Result<(RtklibEpoch, Sp3State)> {
        if !pseudorange_m.is_finite() || pseudorange_m <= 0.0 {
            return Err(Error::InvalidInput(
                "pseudorange must be finite and positive".into(),
            ));
        }
        let clock_epoch = receive_epoch
            .checked_add_seconds(-pseudorange_m / C_M_S)
            .ok_or(Error::EpochOutOfRange)?;
        self.require_rtklib_gps_time()?;
        let (_, product_clock) = self.pephpos(&self.epoch_rtklib, satellite, clock_epoch, true)?;
        let product_clock = product_clock.ok_or(Error::EpochOutOfRange)?;
        let transmit_epoch = clock_epoch
            .checked_add_seconds(-product_clock)
            .ok_or(Error::EpochOutOfRange)?;
        Ok((
            transmit_epoch,
            self.position_rtklib(satellite, transmit_epoch)?,
        ))
    }

    fn require_rtklib_gps_time(&self) -> Result<()> {
        if self.header.time_system != Sp3TimeSystem::Gps {
            return Err(Error::InvalidInput(
                "RTKLIB SP3 evaluation requires a GPS time product".into(),
            ));
        }
        if !self.rtklib_epochs_increasing {
            return Err(non_increasing_epochs());
        }
        Ok(())
    }

    fn uses_spp_rtklib_interpolation(&self) -> bool {
        self.interpolation.has_default_gaps()
    }

    pub(crate) fn supports_spp_rtklib_state(&self) -> bool {
        self.uses_spp_rtklib_interpolation() && self.rtklib_gpst_epochs().is_ok()
    }

    pub(crate) fn spp_rtklib_state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Option<crate::ephemeris_types::RtklibPreciseState> {
        if !self.uses_spp_rtklib_interpolation() {
            return None;
        }
        let epochs = self.rtklib_gpst_epochs().ok()?;
        let node = |i: usize| epochs[i].1;
        spp_state(
            sat,
            epoch,
            epochs.len(),
            |i| epochs[i].0,
            |i| self.orbit_node(node(i), sat, true),
            |i| self.clock_node(sat, node(i), true),
            |i| {
                self.product_record_variances(sat, node(i))
                    .0
                    .map(peph_orbit_std_m)
            },
            |i| peph_clock_std_s(self.product_record_variances(sat, node(i)).1),
        )
    }

    pub(super) fn dense_index(&self) -> &Sp3DenseIndex {
        self.dense_index.get_or_init(|| Sp3DenseIndex::build(self))
    }

    #[inline]
    fn epochs_unchanged(&self) -> bool {
        self.epochs == self.parsed_epochs
    }

    pub(super) fn product_orbit_clock(
        &self,
        satellite: GnssSatelliteId,
        mut epoch: RtklibEpoch,
        step_s: Option<f64>,
    ) -> Result<([f64; 3], Option<f64>)> {
        if let Some(step_s) = step_s {
            epoch = epoch
                .checked_add_seconds(step_s)
                .ok_or(Error::EpochOutOfRange)?;
        }
        let epochs = self.product_epochs()?;
        let dense = self.dense_index();
        self.product_orbit_clock_with_epochs(&epochs, dense, satellite, epoch, None)
    }

    fn product_orbit_clock_with_epochs(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        dense: &Sp3DenseIndex,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
        before_hint: Option<&mut usize>,
    ) -> Result<([f64; 3], Option<f64>)> {
        self.product_orbit_clock_with_epochs_and_nodes(
            epochs,
            dense.sat_nodes(satellite),
            satellite,
            epoch,
            before_hint,
        )
    }

    fn product_orbit_clock_with_epochs_and_nodes(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        sat_nodes: Option<&[DenseNode]>,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
        before_hint: Option<&mut usize>,
    ) -> Result<([f64; 3], Option<f64>)> {
        if self.interpolation.has_default_gaps() && epochs.len() >= NEVILLE_POINTS {
            match self.pephpos_dense(epochs, sat_nodes, satellite, epoch, before_hint) {
                Err(Error::UnknownSatellite(_)) => {}
                state => return state,
            }
        }

        let Some(sat_nodes) = sat_nodes else {
            return Err(Error::UnknownSatellite(satellite));
        };

        // A satellite arc can serve queries beside outages. A non-default gap
        // factor also selects the window from the satellite's own nodes.
        let nodes: Vec<_> = epochs
            .iter()
            .copied()
            .filter(|&(_, i)| sat_nodes.get(i).is_some_and(|n| n.orbit().is_some()))
            .collect();
        if nodes.is_empty() {
            return Err(Error::UnknownSatellite(satellite));
        }
        let window = select_position_nodes(
            nodes.len(),
            0.0,
            self.interpolation.gap_threshold_factor(),
            |i| nodes[i].0.seconds_since(epoch),
        )
        .map_err(|refusal| refusal.into_error(satellite))?;
        let nominal = nodes
            .windows(2)
            .map(|pair| pair[1].0.seconds_since(pair[0].0))
            .fold(f64::INFINITY, f64::min);
        let clock_interval = self.satellite_clock_interval_dense(epochs, sat_nodes, epoch, nominal);
        pephpos_window_dense(sat_nodes, satellite, epoch, &nodes[window], clock_interval)
    }

    fn satellite_clock_interval_dense(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        sat_nodes: &[DenseNode],
        epoch: RtklibEpoch,
        nominal: f64,
    ) -> [(RtklibEpoch, usize); 2] {
        let records: Vec<_> = epochs
            .iter()
            .copied()
            .filter(|&(_, i)| sat_nodes.get(i).is_some_and(|n| n.has_record()))
            .collect();
        let window = neville_window(
            records.len(),
            nominal,
            self.interpolation.gap_threshold_factor(),
            0.0,
            |i| records[i].0.seconds_since(epoch),
        );
        let records = &records[window];
        let before = before_epoch(records, epoch);
        [
            records[before],
            records[(before + 1).min(records.len() - 1)],
        ]
    }

    /// Whether `sat` has position records and `epoch`, on the product's interpolation
    /// axis, lies before the first or after the last of them by more than the rounding of
    /// the query ([`super::interp::is_outside_span`]).
    pub(super) fn is_outside_records(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
    ) -> bool {
        let Ok(epochs) = self.product_epochs() else {
            return false;
        };
        self.is_outside_records_on(&epochs, sat, epoch, split_rounding_s)
    }

    fn is_outside_records_on(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        split_rounding_s: f64,
    ) -> bool {
        let dense = self.dense_index();
        let Some(nodes) = dense.sat_nodes(sat) else {
            return false;
        };
        let has_orbit = |&&(_, i): &&(RtklibEpoch, usize)| {
            nodes.get(i).is_some_and(|node| node.orbit().is_some())
        };
        epochs
            .iter()
            .find(has_orbit)
            .zip(epochs.iter().rfind(has_orbit))
            .is_some_and(|(&(first, _), &(last, _))| {
                super::interp::is_outside_span(epoch, first, last, split_rounding_s)
            })
    }

    pub(super) fn product_epochs(&self) -> Result<Cow<'_, [(RtklibEpoch, usize)]>> {
        if self.epochs_unchanged() {
            let dense = self.dense_index();
            if dense.cached_time_scale == self.header.time_scale {
                return dense.product_epochs.as_cow(&self.epoch_rtklib);
            }
        }
        let scale = self.header.time_scale;
        self.epochs_on_axis_over(
            &self.epochs,
            uses_civil_leap_labels(scale),
            |epoch, leap| Ok(continuous_civil_epoch(scale, epoch, leap)),
        )
    }

    fn rtklib_gpst_epochs(&self) -> Result<Cow<'_, [(RtklibEpoch, usize)]>> {
        if self.epochs_unchanged() {
            let dense = self.dense_index();
            if dense.cached_time_scale == self.header.time_scale {
                return dense.gpst_epochs.as_cow(&self.epoch_rtklib);
            }
        }
        let scale = self.header.time_scale;
        let needs_conversion = matches!(
            scale,
            TimeScale::Utc | TimeScale::Bdt | TimeScale::Tai | TimeScale::Glonasst
        );
        self.epochs_on_axis_over(&self.epochs, needs_conversion, |epoch, leap| {
            // readsp3b converts UTC and reads the other labels as GPST. BDT,
            // TAI and GLO need their declared offsets to keep the same instant.
            let shifted = match scale {
                TimeScale::Utc => Some(epoch.utc_label_to_gps(leap)),
                TimeScale::Bdt => epoch.checked_shift_seconds(14),
                TimeScale::Tai => epoch.checked_shift_seconds(-19),
                TimeScale::Glonasst => continuous_civil_epoch(scale, epoch, leap)
                    .checked_shift_seconds(-civil_utc_shift_s(scale)),
                _ => Some(epoch),
            };
            shifted.ok_or(Error::EpochOutOfRange)
        })
    }

    fn epochs_on_axis_over(
        &self,
        source_epochs: &[Instant],
        convert: bool,
        to_axis: impl Fn(RtklibEpoch, bool) -> Result<RtklibEpoch>,
    ) -> Result<Cow<'_, [(RtklibEpoch, usize)]>> {
        let mut adjusted = convert.then(|| Vec::with_capacity(self.epoch_rtklib.len()));
        for (slot, &(parsed, index)) in self.epoch_rtklib.iter().enumerate() {
            let Some(seconds) = source_epochs
                .get(index)
                .and_then(|instant| sp3_epoch_j2000_seconds(self, index, instant))
            else {
                adjusted.get_or_insert_with(|| self.epoch_rtklib[..slot].to_vec());
                continue;
            };
            let unchanged = seconds == self.epoch_j2000_s[index];
            let label = if unchanged {
                parsed
            } else {
                adjusted.get_or_insert_with(|| self.epoch_rtklib[..slot].to_vec());
                RtklibEpoch::from_binary_seconds(seconds).ok_or(Error::EpochOutOfRange)?
            };
            if let Some(epochs) = &mut adjusted {
                let epoch = if convert {
                    let leap = is_leap_label(source_epochs[index]);
                    to_axis(label, leap)?
                } else {
                    label
                };
                epochs.push((epoch, index));
            }
        }
        if let Some(epochs) = adjusted {
            if !epochs
                .windows(2)
                .all(|pair| pair[1].0.seconds_since(pair[0].0) > 0.0)
            {
                return Err(non_increasing_epochs());
            }
            Ok(Cow::Owned(epochs))
        } else if self.rtklib_epochs_increasing {
            Ok(Cow::Borrowed(&self.epoch_rtklib))
        } else {
            Err(non_increasing_epochs())
        }
    }

    fn pephpos_dense(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        sat_nodes: Option<&[DenseNode]>,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
        before_hint: Option<&mut usize>,
    ) -> Result<([f64; 3], Option<f64>)> {
        let len = epochs.len();
        if len < NEVILLE_POINTS
            || epoch.seconds_since(epochs[0].0) < -MAX_EXTRAPOLATION_S
            || epoch.seconds_since(epochs[len - 1].0) > MAX_EXTRAPOLATION_S
        {
            return Err(Error::EpochOutOfRange);
        }
        let Some(sat_nodes) = sat_nodes else {
            return Err(Error::UnknownSatellite(satellite));
        };
        let before = match before_hint {
            Some(hint) => before_epoch_hinted(epochs, epoch, hint),
            None => before_epoch(epochs, epoch),
        };
        let start = before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(len - NEVILLE_POINTS);
        pephpos_window_dense(
            sat_nodes,
            satellite,
            epoch,
            &epochs[start..start + NEVILLE_POINTS],
            [epochs[before], epochs[before + 1]],
        )
    }

    fn pephpos(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
        reference_clock_rules: bool,
    ) -> Result<([f64; 3], Option<f64>)> {
        let len = epochs.len();
        if len < NEVILLE_POINTS
            || epoch.seconds_since(epochs[0].0) < -MAX_EXTRAPOLATION_S
            || epoch.seconds_since(epochs[len - 1].0) > MAX_EXTRAPOLATION_S
        {
            return Err(Error::EpochOutOfRange);
        }
        let before = before_epoch(epochs, epoch);
        let start = before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(len - NEVILLE_POINTS);
        self.pephpos_window(
            satellite,
            epoch,
            &epochs[start..start + NEVILLE_POINTS],
            [epochs[before], epochs[before + 1]],
            reference_clock_rules,
        )
    }

    pub(super) fn orbit_node(
        &self,
        index: usize,
        satellite: GnssSatelliteId,
        reference_rules: bool,
    ) -> Option<[f64; 3]> {
        let record = self.interp_raw.get(index)?.get(&satellite)?;
        if reference_rules {
            let position = record.km.map(|value| readsp3_value(value, KM_TO_M));
            (position != [0.0; 3]).then_some(position)
        } else if record.km == [0.0; 3]
            || record.km.iter().any(|&value| is_sentinel_coordinate(value))
        {
            None
        } else {
            Some(record.km.map(|value| value * KM_TO_M))
        }
    }

    /// A `readsp3b` node that the product's ordinary orbit or clock omits.
    pub(super) fn spp_node_override(
        &self,
        index: usize,
        sat: GnssSatelliteId,
        ordinary_orbit: Option<[f64; 3]>,
    ) -> Option<SppProductNode> {
        if ordinary_orbit.is_some() && !self.rtklib_sentinel_clocks_us.contains_key(&(index, sat)) {
            return None;
        }
        let position_m = self.orbit_node(index, sat, true)?;
        let (orbit, clock) = self.product_record_variances(sat, index);
        Some(SppProductNode {
            position_m,
            orbit_std_m: orbit.map(peph_orbit_std_m),
            clock_s: self.clock_node(sat, index, true).unwrap_or(0.0),
            clock_std_s: peph_clock_std_s(clock),
        })
    }

    /// Squared RTKLIB `readsp3b` deviations for the record's P codes.
    pub(super) fn product_record_variances(
        &self,
        sat: GnssSatelliteId,
        epoch_index: usize,
    ) -> ([Sp3AccuracyValue; 3], Sp3AccuracyValue) {
        let Some(codes) = self
            .record_accuracy_codes(sat, epoch_index)
            .ok()
            .and_then(|record| record.p)
        else {
            return ([Sp3AccuracyValue::Unknown; 3], Sp3AccuracyValue::Unknown);
        };
        (
            codes
                .axis_exponents
                .map(|exponent| readsp3b_orbit_variance(exponent, codes.position_velocity_base)),
            readsp3b_clock_variance(codes.clock_exponent, codes.clock_rate_base),
        )
    }

    pub(super) fn product_clock_record(
        &self,
        index: usize,
        product_epoch_index: u32,
        satellite: GnssSatelliteId,
    ) -> Option<ProductClockRecord> {
        let raw = self
            .interp_raw
            .get(index)
            .and_then(|map| map.get(&satellite));
        let clk_only = self
            .clock_records
            .get(index)
            .and_then(|map| map.get(&satellite));
        if raw.is_none() && clk_only.is_none() {
            return None;
        }
        let clock_s = raw
            .and_then(|r| r.clock_us)
            .or_else(|| clk_only.map(|r| r.clock_us))
            .filter(|&value| readsp3_field_present(value) || value == 0.0)
            .map(|value| value * 1.0e-6);
        let clock_event =
            raw.is_some_and(|r| r.clock_event) || clk_only.is_some_and(|r| r.flags.clock_event);
        Some(ProductClockRecord {
            epoch_index: product_epoch_index,
            clock_s,
            clock_event,
        })
    }

    fn pephpos_window(
        &self,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
        window: &[(RtklibEpoch, usize)],
        clock_interval: [(RtklibEpoch, usize); 2],
        reference_rules: bool,
    ) -> Result<([f64; 3], Option<f64>)> {
        let position = eval_neville_11(|i| {
            let (node_epoch, node) = window[i];
            let position = self
                .orbit_node(node, satellite, reference_rules)
                .ok_or(Error::UnknownSatellite(satellite))?;
            Ok((node_epoch.seconds_since(epoch), position))
        })?;
        let [(before_epoch, before_index), (after_epoch, after_index)] = clock_interval;
        let clock = self.linear_clock(
            satellite,
            [
                (epoch.seconds_since(before_epoch), before_index),
                (epoch.seconds_since(after_epoch), after_index),
            ],
            reference_rules,
        );
        if clock.is_some_and(|clock| !clock.is_finite()) {
            return Err(Error::InvalidInput(
                "non-finite interpolated SP3 clock".into(),
            ));
        }
        Ok((position, clock))
    }

    /// The product clock between two records, given the query's offsets
    /// from each. Outside the interval the nearer record's clock is held.
    /// RTKLIB's rules read the signed sentinel table and drop zero clocks.
    /// Otherwise an interval ending in a clock event has no clock.
    fn linear_clock(
        &self,
        satellite: GnssSatelliteId,
        [(t0, before), (t1, after)]: [(f64, usize); 2],
        reference_clock_rules: bool,
    ) -> Option<f64> {
        let c0 = self.clock_node(satellite, before, reference_clock_rules);
        let c1 = self.clock_node(satellite, after, reference_clock_rules);
        if t0 <= 0.0 {
            c0
        } else if t1 >= 0.0 {
            c1
        } else if !reference_clock_rules
            && (self.interp_raw[after]
                .get(&satellite)
                .is_some_and(|r| r.clock_event)
                || self.clock_records[after]
                    .get(&satellite)
                    .is_some_and(|r| r.flags.clock_event))
        {
            None
        } else {
            c0.zip(c1)
                .map(|(c0, c1)| interpolate_linear_clock(c0, c1, t0, t1))
        }
    }

    fn clock_node(
        &self,
        sat: GnssSatelliteId,
        i: usize,
        reference_clock_rules: bool,
    ) -> Option<f64> {
        self.interp_raw[i]
            .get(&sat)
            .and_then(|r| r.clock_us)
            .or_else(|| self.clock_records[i].get(&sat).map(|r| r.clock_us))
            .or_else(|| {
                reference_clock_rules
                    .then(|| self.rtklib_sentinel_clocks_us.get(&(i, sat)).copied())
                    .flatten()
            })
            .filter(|&value| {
                readsp3_field_present(value) || (!reference_clock_rules && value == 0.0)
            })
            .map(|value| value * 1.0e-6)
    }

    /// The product clock at a continuous epoch, between the satellite's
    /// bracketing records. `epochs` lists the continuous epoch of every
    /// product record in order.
    pub(crate) fn clock_at_continuous_offset(
        &self,
        satellite: GnssSatelliteId,
        query: Offset,
        epochs: &[Offset],
    ) -> Option<f64> {
        let records: Vec<_> = epochs
            .iter()
            .enumerate()
            .filter(|&(i, _)| {
                self.interp_raw[i].contains_key(&satellite)
                    || self.clock_records[i].contains_key(&satellite)
            })
            .map(|(i, &epoch)| (epoch, i))
            .collect();
        let last = records.len().checked_sub(1)?;
        let before = records[..last]
            .partition_point(|&(epoch, _)| epoch < query)
            .saturating_sub(1);
        let after = (before + 1).min(last);
        let offset = |slot: usize| query.minus(records[slot].0).as_seconds();
        self.linear_clock(
            satellite,
            [
                (offset(before), records[before].1),
                (offset(after), records[after].1),
            ],
            false,
        )
        .filter(|clock| clock.is_finite())
    }
}

impl Sp3 {
    /// The variance RTKLIB `peph2pos` returns for `satellite` at `query` in the
    /// product's time system, from the retained P-record accuracy codes as
    /// `readsp3b` stores them. See [`product_variance_m2`].
    pub(crate) fn accuracy_variance_at_epoch_query(
        &self,
        satellite: GnssSatelliteId,
        query: &crate::astro::time::ExactEpochQuery,
    ) -> f64 {
        let Some(epoch) = RtklibEpoch::from_epoch_query(query) else {
            return 0.0;
        };
        let Ok(epoch) = product_query_epoch(self.header.time_scale, epoch) else {
            return 0.0;
        };
        self.product_accuracy_variance(satellite, epoch)
    }

    pub(crate) fn accuracy_variance_at_j2000_seconds(
        &self,
        satellite: GnssSatelliteId,
        query: f64,
    ) -> f64 {
        self.product_scalar_query_epoch(query).map_or(0.0, |epoch| {
            self.product_accuracy_variance(satellite, epoch)
        })
    }

    fn product_accuracy_variance(&self, satellite: GnssSatelliteId, epoch: RtklibEpoch) -> f64 {
        let Ok(epochs) = self.product_epochs() else {
            return 0.0;
        };
        let orbit: Vec<usize> = (0..epochs.len())
            .filter(|&slot| self.orbit_node(epochs[slot].1, satellite, false).is_some())
            .collect();
        let codes = |slot: usize| {
            self.record_accuracy_codes(satellite, epochs[slot].1)
                .ok()
                .and_then(|codes| codes.p)
        };
        product_variance_m2(
            epochs.len(),
            |slot| epochs[slot].0,
            self.interpolation,
            epoch,
            orbit.len(),
            |node| orbit[node],
            |node| {
                codes(orbit[node]).map_or([0.0; 3], |group| {
                    group
                        .axis_exponents
                        .map(|exponent| {
                            readsp3b_std(exponent, group.position_velocity_base, 1.0e-3)
                        })
                        .map(f64::from)
                })
            },
            |slot| {
                self.readsp3b_clock_present(epochs[slot].1, satellite)
                    .then(|| {
                        codes(slot).map_or(0.0, |group| {
                            f64::from(readsp3b_std(
                                group.clock_exponent,
                                group.clock_rate_base,
                                1.0e-12,
                            ))
                        })
                    })
            },
        )
    }

    /// Whether RTKLIB `readsp3b` holds a nonzero clock for `satellite` at the
    /// record `index`: a clock field that is neither zero nor `999999.999999`.
    fn readsp3b_clock_present(&self, index: usize, satellite: GnssSatelliteId) -> bool {
        self.interp_raw[index]
            .get(&satellite)
            .and_then(|record| record.clock_us)
            .or_else(|| {
                self.clock_records[index]
                    .get(&satellite)
                    .map(|record| record.clock_us)
            })
            .is_some_and(readsp3_field_present)
    }
}

/// The standard deviation RTKLIB `readsp3b` stores for one record accuracy
/// field: `(float)(pow(base, exponent) * scale)` where the exponent and the
/// `%f` base are both positive, and zero otherwise.
pub(super) fn readsp3b_std(exponent: Option<i16>, base: Option<f64>, scale: f64) -> f32 {
    match (exponent, base) {
        (Some(exponent), Some(base)) if exponent > 0 && base > 0.0 => {
            (libm::pow(base, f64::from(exponent)) * scale) as f32
        }
        _ => 0.0,
    }
}

/// The per-axis variance a precise node series stores for an orbit accuracy
/// exponent: the exact square of [`readsp3b_std`] in metres. A blank exponent
/// stays unknown, and a deviation that overflows `float` is
/// [`Sp3AccuracyValue::Overflow`].
fn readsp3b_orbit_variance(exponent: Option<i16>, base: Option<f64>) -> Sp3AccuracyValue {
    exponent.map_or(Sp3AccuracyValue::Unknown, |_| {
        let std_m = f64::from(readsp3b_std(exponent, base, 1.0e-3));
        if std_m.is_finite() {
            Sp3AccuracyValue::Known(std_m * std_m)
        } else {
            Sp3AccuracyValue::Overflow
        }
    })
}

/// The clock variance a precise node series stores for a clock accuracy
/// exponent: the square of [`readsp3b_std`] in seconds times the speed of
/// light. [`peph_clock_std_s`] recovers the `float` deviation exactly.
fn readsp3b_clock_variance(exponent: Option<i16>, base: Option<f64>) -> Sp3AccuracyValue {
    exponent.map_or(Sp3AccuracyValue::Unknown, |_| {
        let std_s = f64::from(readsp3b_std(exponent, base, 1.0e-12));
        if std_s.is_finite() {
            let std_m = std_s * C_M_S;
            Sp3AccuracyValue::Known(std_m * std_m)
        } else {
            Sp3AccuracyValue::Overflow
        }
    })
}

/// The orbit standard deviation (m) RTKLIB's `peph_t` holds for a stored
/// per-axis variance: its square root rounded to `float`. An unknown variance
/// is zero, as a blank code is in `readsp3b`. A too-large, invalid-base or
/// overflowed outcome, which a store written by 4.3.0 can hold, is infinite.
pub(super) fn peph_orbit_std_m(variance: Sp3AccuracyValue) -> f64 {
    match variance {
        Sp3AccuracyValue::Known(variance) => f64::from(variance.sqrt() as f32),
        Sp3AccuracyValue::Unknown => 0.0,
        _ => f64::INFINITY,
    }
}

/// The clock standard deviation (s) RTKLIB's `peph_t` holds for a stored clock
/// variance: its square root over the speed of light, rounded to `float`.
/// For a variance [`readsp3b_clock_variance`] formed, the result is the
/// `float` it squared: three correctly rounded operations move the quotient by
/// under `2^-51` relative, far inside half a `float` unit. Other outcomes read
/// as [`peph_orbit_std_m`] reads them.
pub(super) fn peph_clock_std_s(variance: Sp3AccuracyValue) -> f64 {
    match variance {
        Sp3AccuracyValue::Known(variance) => f64::from((variance.sqrt() / C_M_S) as f32),
        Sp3AccuracyValue::Unknown => 0.0,
        _ => f64::INFINITY,
    }
}

/// RTKLIB `pephpos`'s orbit and clock variances at `epoch`, summed as
/// `peph2pos` returns them (`vare + varc`).
///
/// `stencil` holds the first and last of the eleven interpolation nodes.
/// `before` is the node RTKLIB's binary search selects, with its three orbit
/// deviations (m) and, where its clock is nonzero, its clock deviation (s);
/// `after` is the next node and its clock deviation. The orbit deviation is
/// `norm(s,3)` of `before`'s deviations, plus `EXTERR_EPH t^2 / 2` with `t`
/// the offset of the nearer stencil end where the query lies outside the
/// stencil, squared. The clock deviation at or before `before`, or at or after
/// `after`, is that node's deviation times the speed of light plus
/// `EXTERR_CLK |t|`. Between them it is the nearer node's deviation in seconds
/// plus `EXTERR_CLK |t|`, as `pephpos` adds them. Where the clock it would read
/// is zero, `pephpos` keeps the orbit deviation as the clock deviation.
fn pephpos_variance_m2(
    epoch: RtklibEpoch,
    [first, last]: [RtklibEpoch; 2],
    (before_epoch, orbit_std_m, before_clock_std_s): (RtklibEpoch, [f64; 3], Option<f64>),
    (after_epoch, after_clock_std_s): (RtklibEpoch, Option<f64>),
) -> f64 {
    // `norm` sums the squares from the last axis.
    let mut std = (orbit_std_m[2] * orbit_std_m[2]
        + orbit_std_m[1] * orbit_std_m[1]
        + orbit_std_m[0] * orbit_std_m[0])
        .sqrt();
    let t_first = first.seconds_since(epoch);
    let t_last = last.seconds_since(epoch);
    if t_first > 0.0 {
        std += EXTERR_EPH * (t_first * t_first) / 2.0;
    } else if t_last < 0.0 {
        std += EXTERR_EPH * (t_last * t_last) / 2.0;
    }
    let orbit_variance_m2 = std * std;
    let t0 = epoch.seconds_since(before_epoch);
    let t1 = epoch.seconds_since(after_epoch);
    if t0 <= 0.0 {
        if let Some(std_s) = before_clock_std_s {
            std = std_s * C_M_S - EXTERR_CLK * t0;
        }
    } else if t1 >= 0.0 {
        if let Some(std_s) = after_clock_std_s {
            std = std_s * C_M_S + EXTERR_CLK * t1;
        }
    } else if let (Some(before_std_s), Some(after_std_s)) = (before_clock_std_s, after_clock_std_s)
    {
        std = if t0 < -t1 {
            before_std_s + EXTERR_CLK * t0.abs()
        } else {
            after_std_s + EXTERR_CLK * t1.abs()
        };
    }
    orbit_variance_m2 + std * std
}

/// A node whose RTKLIB fields differ from ordinary SP3 product evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SppProductNode {
    pub position_m: [f64; 3],
    pub orbit_std_m: [f64; 3],
    pub clock_s: f64,
    pub clock_std_s: f64,
}

pub(super) type SppProductNodes = BTreeMap<(GnssSatelliteId, u32), SppProductNode>;

/// The retained fields of one satellite in an SP3 product cache.
pub(super) struct CachedSppSatellite<'a> {
    pub epochs: &'a [RtklibEpoch],
    pub accuracy_epochs_s: &'a [f64],
    pub orbit_indices: &'a [u32],
    pub clocks: &'a [ProductClockRecord],
    pub position_variance_m2: &'a [[Sp3AccuracyValue; 3]],
    pub clock_variance_m2: &'a [Sp3AccuracyValue],
    pub clock_nodes: &'a [(f64, f64, bool)],
    pub spp_nodes: &'a SppProductNodes,
}

impl CachedSppSatellite<'_> {
    pub(super) fn state(
        &self,
        sat: GnssSatelliteId,
        epoch: RtklibEpoch,
        position: impl Fn(usize) -> [f64; 3],
    ) -> Option<crate::ephemeris_types::RtklibPreciseState> {
        let index = |i: usize| self.orbit_indices.binary_search(&(i as u32)).ok();
        let node = |i: usize| self.spp_nodes.get(&(sat, i as u32));
        spp_state(
            sat,
            epoch,
            self.epochs.len(),
            |i| self.epochs[i],
            |i| {
                node(i)
                    .map(|node| node.position_m)
                    .or_else(|| index(i).map(|k| position(k).map(|coordinate| coordinate + 0.0)))
            },
            |i| {
                if let Some(node) = node(i) {
                    return (node.clock_s != 0.0).then_some(node.clock_s);
                }
                find_clock_record(self.clocks.len(), |k| self.clocks[k], i)?
                    .clock_s
                    .filter(|&value| value != 0.0)
            },
            |i| {
                if let Some(node) = node(i) {
                    return node.orbit_std_m;
                }
                index(i).map_or([0.0; 3], |k| {
                    self.position_variance_m2[k].map(peph_orbit_std_m)
                })
            },
            |i| {
                if let Some(node) = node(i) {
                    return node.clock_std_s;
                }
                product_clock_std_s(
                    i,
                    self.clocks,
                    self.accuracy_epochs_s,
                    self.clock_nodes,
                    self.clock_variance_m2,
                )
                .unwrap_or(0.0)
            },
        )
    }
}

/// RTKLIB `peph2pos` requires eleven consecutive usable orbit nodes
/// at both evaluation epochs. The clock interval includes missing records.
#[allow(clippy::too_many_arguments)]
fn spp_state(
    sat: GnssSatelliteId,
    epoch: RtklibEpoch,
    len: usize,
    epoch_at: impl Fn(usize) -> RtklibEpoch,
    orbit: impl Fn(usize) -> Option<[f64; 3]>,
    clock_at: impl Fn(usize) -> Option<f64>,
    orbit_std_m: impl Fn(usize) -> [f64; 3],
    clock_std_s: impl Fn(usize) -> f64,
) -> Option<crate::ephemeris_types::RtklibPreciseState> {
    if len < NEVILLE_POINTS {
        return None;
    }
    let next = epoch.checked_add_seconds(STEP_S)?;
    if epoch.seconds_since(epoch_at(0)) < -MAX_EXTRAPOLATION_S
        || next.seconds_since(epoch_at(len - 1)) > MAX_EXTRAPOLATION_S
    {
        return None;
    }
    let evaluate = |time| {
        let before = before_epoch_by(len, &epoch_at, time);
        let start = before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(len - NEVILLE_POINTS);
        let position = eval_neville_11(|i| {
            let i = start + i;
            let position = orbit(i).ok_or(Error::UnknownSatellite(sat))?;
            Ok((epoch_at(i).seconds_since(time), position))
        })?;
        Ok::<_, Error>((before, start, position))
    };
    let (before, start, pos) = evaluate(epoch).ok()?;
    let (_, _, next_pos) = evaluate(next).ok()?;
    let before_epoch = epoch_at(before);
    let after_epoch = epoch_at(before + 1);
    let t0 = epoch.seconds_since(before_epoch);
    let t1 = epoch.seconds_since(after_epoch);
    let c0 = clock_at(before);
    let c1 = clock_at(before + 1);
    let clock = if t0 <= 0.0 {
        c0
    } else if t1 >= 0.0 {
        c1
    } else {
        c0.zip(c1)
            .map(|(c0, c1)| interpolate_linear_clock(c0, c1, t0, t1))
    }
    .unwrap_or(0.0);
    let velocity = core::array::from_fn(|i| (next_pos[i] - pos[i]) / STEP_S);
    let position_m = pos.map(|coordinate| coordinate + 0.0);
    let clock_s = if clock == 0.0 {
        0.0
    } else {
        clock - relativity(position_m, velocity)
    };
    let variance_m2 = pephpos_variance_m2(
        epoch,
        [epoch_at(start), epoch_at(start + NEVILLE_POINTS - 1)],
        (
            before_epoch,
            orbit_std_m(before),
            c0.map(|_| clock_std_s(before)),
        ),
        (after_epoch, c1.map(|_| clock_std_s(before + 1))),
    );
    // satposs can still write the fallback clock's variance to the first row
    // before satexclude rejects this row for excessive ephemeris variance.
    clock_s
        .is_finite()
        .then_some(crate::ephemeris_types::RtklibPreciseState {
            position_m,
            clock_s,
            variance_m2,
        })
}

/// The ephemeris variance of a satellite in a product, at the nodes the
/// position recipe reads: RTKLIB `peph2pos`'s `var` ([`pephpos_variance_m2`])
/// over the product's eleven-epoch stencil where the default recipe serves the
/// query from it, and over the window of the satellite's own nodes where the
/// satellite's arc serves it instead. Zero where neither serves the query.
///
/// `orbit_epoch_index(k)` is the product epoch of the satellite's `k`-th orbit
/// node and `orbit_std_m(k)` its three deviations; `clock_std_s(i)` is the
/// clock deviation at product epoch `i` where the satellite's clock there is
/// nonzero.
#[allow(clippy::too_many_arguments)]
pub(super) fn product_variance_m2(
    epochs_len: usize,
    epoch_at: impl Fn(usize) -> RtklibEpoch,
    interpolation: Sp3InterpolationOptions,
    epoch: RtklibEpoch,
    orbit_count: usize,
    orbit_epoch_index: impl Fn(usize) -> usize,
    orbit_std_m: impl Fn(usize) -> [f64; 3],
    clock_std_s: impl Fn(usize) -> Option<f64>,
) -> f64 {
    if interpolation.has_default_gaps() && epochs_len >= NEVILLE_POINTS {
        if epoch.seconds_since(epoch_at(0)) < -MAX_EXTRAPOLATION_S
            || epoch.seconds_since(epoch_at(epochs_len - 1)) > MAX_EXTRAPOLATION_S
        {
            return 0.0;
        }
        let before = before_epoch_by(epochs_len, &epoch_at, epoch);
        let start = before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(epochs_len - NEVILLE_POINTS);
        if let Ok(pos) = binary_search_usize(orbit_count, &orbit_epoch_index, start) {
            if pos + NEVILLE_POINTS <= orbit_count
                && orbit_epoch_index(pos + NEVILLE_POINTS - 1) == start + NEVILLE_POINTS - 1
            {
                return pephpos_variance_m2(
                    epoch,
                    [epoch_at(start), epoch_at(start + NEVILLE_POINTS - 1)],
                    (
                        epoch_at(before),
                        orbit_std_m(pos + before - start),
                        clock_std_s(before),
                    ),
                    (epoch_at(before + 1), clock_std_s(before + 1)),
                );
            }
        }
    }
    if orbit_count == 0 {
        return 0.0;
    }
    let Ok(window) = select_position_nodes(
        orbit_count,
        0.0,
        interpolation.gap_threshold_factor(),
        |i| epoch_at(orbit_epoch_index(i)).seconds_since(epoch),
    ) else {
        return 0.0;
    };
    let node = |i: usize| orbit_epoch_index(window.start + i);
    let before = before_epoch_by(window.len(), |i| epoch_at(node(i)), epoch);
    pephpos_variance_m2(
        epoch,
        [epoch_at(node(0)), epoch_at(node(window.len() - 1))],
        (
            epoch_at(node(before)),
            orbit_std_m(window.start + before),
            clock_std_s(node(before)),
        ),
        (epoch_at(node(before + 1)), clock_std_s(node(before + 1))),
    )
}

/// The clock deviation at product epoch `slot` for [`product_variance_m2`]
/// from a cached or mapped product's satellite data: `None` where the clock
/// record there is missing or zero, otherwise the deviation of the accuracy
/// clock node at that epoch, zero without one.
pub(super) fn product_clock_std_s(
    slot: usize,
    clock_records: &[ProductClockRecord],
    accuracy_epochs_s: &[f64],
    accuracy_clock_nodes: &[(f64, f64, bool)],
    clock_variance_m2: &[Sp3AccuracyValue],
) -> Option<f64> {
    let record = find_clock_record(clock_records.len(), |i| clock_records[i], slot)?;
    if !record.clock_s.is_some_and(|clock| clock != 0.0) {
        return None;
    }
    let accuracy_s = *accuracy_epochs_s.get(slot)?;
    let node = accuracy_clock_nodes.partition_point(|node| node.0 < accuracy_s);
    Some(
        accuracy_clock_nodes
            .get(node)
            .filter(|node| node.0 == accuracy_s)
            .and_then(|_| clock_variance_m2.get(node))
            .map_or(0.0, |&variance| peph_clock_std_s(variance)),
    )
}

fn pephpos_window_dense(
    sat_nodes: &[DenseNode],
    satellite: GnssSatelliteId,
    epoch: RtklibEpoch,
    window: &[(RtklibEpoch, usize)],
    clock_interval: [(RtklibEpoch, usize); 2],
) -> Result<([f64; 3], Option<f64>)> {
    let mut times = [0.0_f64; NEVILLE_POINTS];
    let mut raw_pos = [[0.0_f64; 3]; NEVILLE_POINTS];
    for i in 0..NEVILLE_POINTS {
        let (node_epoch, node) = window[i];
        let Some(pos) = sat_nodes.get(node).and_then(|n| n.orbit()) else {
            return Err(Error::UnknownSatellite(satellite));
        };
        times[i] = node_epoch.seconds_since(epoch);
        raw_pos[i] = pos;
    }
    let position = eval_neville_11_arrays(&times, &raw_pos)?;
    let [(before_ep, before_index), (after_ep, after_index)] = clock_interval;
    let t0 = epoch.seconds_since(before_ep);
    let t1 = epoch.seconds_since(after_ep);
    let before_node = sat_nodes
        .get(before_index)
        .copied()
        .unwrap_or(DenseNode::EMPTY);
    let after_node = sat_nodes
        .get(after_index)
        .copied()
        .unwrap_or(DenseNode::EMPTY);
    let c0 = before_node.clock();
    let c1 = after_node.clock();
    let clock = if t0 <= 0.0 {
        c0
    } else if t1 >= 0.0 {
        c1
    } else if after_node.has_clock_event() {
        None
    } else {
        c0.zip(c1)
            .map(|(c0, c1)| interpolate_linear_clock(c0, c1, t0, t1))
    };
    if clock.is_some_and(|clock| !clock.is_finite()) {
        return Err(Error::InvalidInput(
            "non-finite interpolated SP3 clock".into(),
        ));
    }
    Ok((position, clock))
}

fn before_epoch_hinted(
    epochs: &[(RtklibEpoch, usize)],
    query: RtklibEpoch,
    hint: &mut usize,
) -> usize {
    let last = epochs.len().saturating_sub(1);
    if last > 0 {
        let h = (*hint).min(last - 1);
        if epochs[h].0.seconds_since(query) < 0.0 && epochs[h + 1].0.seconds_since(query) >= 0.0 {
            return h;
        }
        if h + 1 < last
            && epochs[h + 1].0.seconds_since(query) < 0.0
            && epochs[h + 2].0.seconds_since(query) >= 0.0
        {
            *hint = h + 1;
            return h + 1;
        }
    }
    let b = before_epoch(epochs, query);
    *hint = b;
    b
}

fn before_epoch(epochs: &[(RtklibEpoch, usize)], query: RtklibEpoch) -> usize {
    epochs[..epochs.len() - 1]
        .partition_point(|(node, _)| node.seconds_since(query) < 0.0)
        .saturating_sub(1)
}

pub(super) fn before_epoch_by(
    len: usize,
    epoch_at: impl Fn(usize) -> RtklibEpoch,
    query: RtklibEpoch,
) -> usize {
    let mut lo = 0usize;
    let mut hi = len.saturating_sub(1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if epoch_at(mid).seconds_since(query) < 0.0 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo.saturating_sub(1)
}

pub(super) fn non_increasing_epochs() -> Error {
    Error::InvalidInput("SP3 epochs must be strictly increasing".into())
}

pub(super) fn is_sentinel_coordinate(value: f64) -> bool {
    !value.is_finite() || value.abs() >= BAD_CLOCK_US || (value.abs() - BAD_CLOCK_US).abs() < 1.0e-6
}

pub(super) fn readsp3_field_present(value: f64) -> bool {
    value != 0.0 && (value - BAD_CLOCK_US).abs() >= 1.0e-6
}

fn readsp3_value(value: f64, scale: f64) -> f64 {
    if readsp3_field_present(value) {
        value * scale
    } else {
        0.0
    }
}

/// Evaluate a cached or memory-mapped product using the same default RTKLIB
/// `pephpos` orbit and linear clock rules as [`Sp3::position_at_j2000_seconds`].
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_product_orbit_clock(
    epochs_len: usize,
    epoch_at: impl Fn(usize) -> RtklibEpoch,
    interpolation: Sp3InterpolationOptions,
    satellite: GnssSatelliteId,
    mut epoch: RtklibEpoch,
    step_s: Option<f64>,
    orbit_count: usize,
    orbit_epoch_index: impl Fn(usize) -> usize,
    orbit_pos_m: impl Fn(usize) -> [f64; 3],
    clock_count: usize,
    clock_record: impl Fn(usize) -> ProductClockRecord,
) -> Result<([f64; 3], Option<f64>)> {
    if let Some(step_s) = step_s {
        epoch = epoch
            .checked_add_seconds(step_s)
            .ok_or(Error::EpochOutOfRange)?;
    }

    if interpolation.has_default_gaps() && epochs_len >= NEVILLE_POINTS {
        if epoch.seconds_since(epoch_at(0)) < -MAX_EXTRAPOLATION_S
            || epoch.seconds_since(epoch_at(epochs_len - 1)) > MAX_EXTRAPOLATION_S
        {
            return Err(Error::EpochOutOfRange);
        }
        let before = before_epoch_by(epochs_len, &epoch_at, epoch);
        let start = before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(epochs_len - NEVILLE_POINTS);
        if let Ok(pos) = binary_search_usize(orbit_count, &orbit_epoch_index, start) {
            if pos + NEVILLE_POINTS <= orbit_count
                && orbit_epoch_index(pos + NEVILLE_POINTS - 1) == start + NEVILLE_POINTS - 1
            {
                let position = eval_neville_11(|j| {
                    Ok((
                        epoch_at(start + j).seconds_since(epoch),
                        orbit_pos_m(pos + j),
                    ))
                })?;
                let c0 = find_clock_record(clock_count, &clock_record, before);
                let c1 = find_clock_record(clock_count, &clock_record, before + 1);
                let clock = eval_linear_clock(
                    epoch.seconds_since(epoch_at(before)),
                    epoch.seconds_since(epoch_at(before + 1)),
                    c0,
                    c1,
                )?;
                return Ok((position, clock));
            }
        }
    }

    if orbit_count == 0 {
        return Err(Error::UnknownSatellite(satellite));
    }
    let window = select_position_nodes(
        orbit_count,
        0.0,
        interpolation.gap_threshold_factor(),
        |i| epoch_at(orbit_epoch_index(i)).seconds_since(epoch),
    )
    .map_err(|refusal| refusal.into_error(satellite))?;
    let nominal = (1..orbit_count)
        .map(|i| epoch_at(orbit_epoch_index(i)).seconds_since(epoch_at(orbit_epoch_index(i - 1))))
        .fold(f64::INFINITY, f64::min);
    let position = eval_neville_11(|j| {
        let idx = window.start + j;
        Ok((
            epoch_at(orbit_epoch_index(idx)).seconds_since(epoch),
            orbit_pos_m(idx),
        ))
    })?;
    let clock = if clock_count == 0 {
        None
    } else {
        let clk_window = neville_window(
            clock_count,
            nominal,
            interpolation.gap_threshold_factor(),
            0.0,
            |i| epoch_at(clock_record(i).epoch_index as usize).seconds_since(epoch),
        );
        let clk_len = clk_window.len();
        let before = before_epoch_by(
            clk_len,
            |j| epoch_at(clock_record(clk_window.start + j).epoch_index as usize),
            epoch,
        );
        let r0 = clock_record(clk_window.start + before);
        let r1 = clock_record(clk_window.start + (before + 1).min(clk_len - 1));
        eval_linear_clock(
            epoch.seconds_since(epoch_at(r0.epoch_index as usize)),
            epoch.seconds_since(epoch_at(r1.epoch_index as usize)),
            Some(r0),
            Some(r1),
        )?
    };
    Ok((position, clock))
}

fn eval_neville_11_arrays(
    times: &[f64; NEVILLE_POINTS],
    raw_pos: &[[f64; 3]; NEVILLE_POINTS],
) -> Result<[f64; 3]> {
    let mut xy = [[0.0; 2]; NEVILLE_POINTS];
    let mut z_arr = [0.0; NEVILLE_POINTS];
    for i in 0..NEVILLE_POINTS {
        let t = times[i];
        let [x, y, z] = raw_pos[i];
        let (sine, cosine) = sincos_exact(OMEGA_E_DOT_RAD_S * t);
        xy[i] = [cosine * x - sine * y, sine * x + cosine * y];
        z_arr[i] = z;
    }
    let position = neville_3x11(times, &mut xy, &mut z_arr);
    if position[0].is_finite() && position[1].is_finite() && position[2].is_finite() {
        return Ok(position);
    }
    recover_or_reject_neville_11(times, position, |i| Ok((times[i], raw_pos[i])))
}

#[cold]
fn recover_or_reject_neville_11(
    times: &[f64; NEVILLE_POINTS],
    mut position: [f64; 3],
    node: impl Fn(usize) -> Result<(f64, [f64; 3])>,
) -> Result<[f64; 3]> {
    let recovered = if let Some(index) = times.iter().position(|&t| t == 0.0) {
        node(index)?.1.map(Some)
    } else {
        recover_neville_position(times, &node)?
    };
    for (coordinate, value) in position.iter_mut().zip(recovered) {
        if !coordinate.is_finite() {
            *coordinate = value.unwrap_or(f64::INFINITY);
        }
    }
    if !position.iter().all(|coordinate| coordinate.is_finite()) {
        return Err(Error::InvalidInput(
            "non-finite interpolated SP3 position".into(),
        ));
    }
    Ok(position)
}

/// Orbit interpolation over the eleven metre-valued nodes selected by `pephpos`.
pub(super) fn eval_neville_11(node: impl Fn(usize) -> Result<(f64, [f64; 3])>) -> Result<[f64; 3]> {
    let mut times = [0.0; NEVILLE_POINTS];
    let mut xy = [[0.0; 2]; NEVILLE_POINTS];
    let mut z_arr = [0.0; NEVILLE_POINTS];
    for i in 0..NEVILLE_POINTS {
        let (t, [x, y, z]) = node(i)?;
        times[i] = t;
        let (sine, cosine) = sincos_exact(OMEGA_E_DOT_RAD_S * t);
        xy[i] = [cosine * x - sine * y, sine * x + cosine * y];
        z_arr[i] = z;
    }
    let position = neville_3x11(&times, &mut xy, &mut z_arr);
    if position[0].is_finite() && position[1].is_finite() && position[2].is_finite() {
        return Ok(position);
    }
    recover_or_reject_neville_11(&times, position, node)
}

/// Evaluate the same polynomial with exact Lagrange weights when the
/// metre-valued recurrence overflows. The Earth rotation factors are the
/// same binary64 sine and cosine used by the ordinary path.
fn recover_neville_position(
    times: &[f64; NEVILLE_POINTS],
    node: impl Fn(usize) -> Result<(f64, [f64; 3])>,
) -> Result<[Option<f64>; 3]> {
    use num_rational::BigRational;
    use num_traits::ToPrimitive;

    let exact = BigRational::from_float;
    let Some(offsets) = times.iter().copied().map(exact).collect::<Option<Vec<_>>>() else {
        return Ok([None; 3]);
    };
    if offsets.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Ok([None; 3]);
    }
    let mut sum: [BigRational; 3] = core::array::from_fn(|_| BigRational::default());
    for (i, ti) in offsets.iter().enumerate() {
        let (t, [x, y, z]) = node(i)?;
        let (Some(x), Some(y), Some(z), Some(sine), Some(cosine)) = (
            exact(x),
            exact(y),
            exact(z),
            exact(libm::sin(OMEGA_E_DOT_RAD_S * t)),
            exact(libm::cos(OMEGA_E_DOT_RAD_S * t)),
        ) else {
            return Ok([None; 3]);
        };
        let weight: BigRational = offsets
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, tj)| tj / (tj - ti))
            .product();
        sum[0] += (&cosine * &x - &sine * &y) * &weight;
        sum[1] += (sine * x + cosine * y) * &weight;
        sum[2] += z * weight;
    }
    Ok(sum.map(|value| value.to_f64()))
}

fn eval_linear_clock(
    t0: f64,
    t1: f64,
    before: Option<ProductClockRecord>,
    after: Option<ProductClockRecord>,
) -> Result<Option<f64>> {
    let c0 = before.and_then(|record| record.clock_s);
    let c1 = after.and_then(|record| record.clock_s);
    let clock = if t0 <= 0.0 {
        c0
    } else if t1 >= 0.0 {
        c1
    } else if after.is_some_and(|record| record.clock_event) {
        None
    } else {
        c0.zip(c1)
            .map(|(c0, c1)| interpolate_linear_clock(c0, c1, t0, t1))
    };
    if clock.is_some_and(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(
            "non-finite interpolated SP3 clock".into(),
        ));
    }
    Ok(clock)
}

fn interpolate_linear_clock(c0: f64, c1: f64, t0: f64, t1: f64) -> f64 {
    let span = t0 - t1;
    let value = (c1 * t0 - c0 * t1) / span;
    if value.is_finite() {
        return value;
    }
    // Normalize the weights before multiplying if the RTKLIB numerator overflows.
    // A convex combination lies between its two endpoints.
    (c1 * (t0 / span) + c0 * (-t1 / span)).clamp(c0.min(c1), c0.max(c1))
}

pub(super) fn binary_search_usize(
    len: usize,
    value_at: impl Fn(usize) -> usize,
    target: usize,
) -> core::result::Result<usize, usize> {
    let mut lo = 0usize;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match value_at(mid).cmp(&target) {
            core::cmp::Ordering::Less => lo = mid + 1,
            core::cmp::Ordering::Greater => hi = mid,
            core::cmp::Ordering::Equal => return Ok(mid),
        }
    }
    Err(lo)
}

fn find_clock_record(
    len: usize,
    record_at: impl Fn(usize) -> ProductClockRecord,
    target_epoch: usize,
) -> Option<ProductClockRecord> {
    binary_search_usize(len, |i| record_at(i).epoch_index as usize, target_epoch)
        .ok()
        .map(record_at)
}

pub(super) fn uses_civil_leap_labels(scale: TimeScale) -> bool {
    matches!(scale, TimeScale::Utc | TimeScale::Glonasst)
}

/// Seconds the clock of a scale with leap seconds is ahead of UTC.
pub(super) fn civil_utc_shift_s(scale: TimeScale) -> i64 {
    if scale == TimeScale::Glonasst {
        crate::astro::time::scales::GLONASST_MINUS_UTC_S as i64
    } else {
        0
    }
}

/// The count of the boundary after a pair past the end of its last minute, read in
/// `scale`: a `:60` label or a pair the parser refuses as one.
pub(super) fn leap_boundary_j2000_s(scale: TimeScale, epoch: &Instant) -> Option<f64> {
    let split = record_form(scale, epoch.julian_date()?);
    leap_minute_before_boundary(scale, split).map(|_| j2000_seconds_from_split(split.jd_whole, 0.0))
}

pub(super) fn is_leap_label(epoch: Instant) -> bool {
    leap_boundary_j2000_s(epoch.scale, &epoch).is_some()
}

/// Keep uniquely identified nodes. A label without a node can still make
/// another label ambiguous.
pub(super) fn unique_civil_grid_nodes(mut labels: Vec<(f64, Option<usize>)>) -> Vec<(f64, usize)> {
    for (scalar, _) in &mut labels {
        *scalar += 0.0;
    }
    labels.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    labels
        .chunk_by(|a, b| a.0 == b.0)
        .filter_map(|group| match group {
            [(scalar, Some(slot))] => Some((*scalar, *slot)),
            _ => None,
        })
        .collect()
}

pub(super) fn civil_grid_epoch(
    grid: &[(f64, usize)],
    epochs: &[RtklibEpoch],
    scalar: f64,
) -> Option<RtklibEpoch> {
    let scalar = scalar + 0.0;
    grid.binary_search_by(|entry| entry.0.total_cmp(&scalar))
        .ok()
        .map(|index| epochs[grid[index].1])
}

/// Place civil labels on a continuous axis using TAI minus UTC, including
/// the rate and steps before the integer leap-second table.
pub(super) fn continuous_civil_epoch(
    scale: TimeScale,
    epoch: RtklibEpoch,
    leap_second: bool,
) -> RtklibEpoch {
    use crate::astro::time::scales::tai_minus_utc_on_day;
    use crate::constants::GPST_MINUS_TAI_S;

    if !uses_civil_leap_labels(scale) {
        return epoch;
    }
    let (whole, fraction) = epoch.parts();
    let utc =
        i128::from(whole) + i128::from(J2000_NOON_OFFSET_S) - i128::from(civil_utc_shift_s(scale));
    let day = (utc - i128::from(leap_second)).div_euclid(i128::from(SECONDS_PER_DAY_I64));
    let jd = J2000_MIDNIGHT_JD + day as f64;
    if jd < 2_441_317.5 {
        const UTC_START: f64 = 2_436_934.5;
        let elapsed =
            ((utc - day * i128::from(SECONDS_PER_DAY_I64)) as f64 + fraction).min(SECONDS_PER_DAY);
        let day_fraction = if jd < UTC_START {
            0.0
        } else {
            elapsed / SECONDS_PER_DAY
        };
        let offset = tai_minus_utc_on_day(jd.max(UTC_START), day_fraction) - GPST_MINUS_TAI_S;
        return epoch.checked_add_seconds(offset).unwrap_or(epoch);
    }
    let offset = crate::astro::time::gps_utc_offset_s(jd) as i64;
    let Some(shifted) = whole.checked_add(offset) else {
        return epoch;
    };
    if scale == TimeScale::Utc && offset > 0 {
        // RTKLIB timeadd keeps its fractional rounding inside the same second.
        if let Some(reference) = epoch.checked_add_seconds(offset as f64) {
            if reference.parts().0 == shifted {
                return reference;
            }
        }
    }
    RtklibEpoch::from_raw_parts(shifted, fraction)
}

pub(super) fn version_4_civil_epoch(epoch: RtklibEpoch, leap_second: bool) -> RtklibEpoch {
    let (whole, fraction) = epoch.parts();
    let day = (i128::from(whole) + i128::from(J2000_NOON_OFFSET_S) - i128::from(leap_second))
        .div_euclid(i128::from(SECONDS_PER_DAY_I64));
    let jd = J2000_MIDNIGHT_JD + day as f64;
    if jd < 2_441_317.5 {
        return epoch;
    }
    let offset = crate::astro::time::gps_utc_offset_s(jd) as i64;
    whole
        .checked_add(offset)
        .map_or(epoch, |whole| RtklibEpoch::from_raw_parts(whole, fraction))
}

pub(super) fn product_query_epoch(scale: TimeScale, epoch: RtklibEpoch) -> Result<RtklibEpoch> {
    validate_ordinary_civil_epoch(scale, epoch)?;
    Ok(continuous_civil_epoch(scale, epoch, false))
}

/// Form a product query without collapsing separate subsecond fields.
pub(super) fn product_instant_epoch(time_scale: TimeScale, epoch: Instant) -> Result<RtklibEpoch> {
    product_instant_epoch_with_axis(time_scale, epoch, |epoch, leap| {
        continuous_civil_epoch(time_scale, epoch, leap)
    })
}

pub(super) fn product_instant_epoch_with_axis(
    time_scale: TimeScale,
    epoch: Instant,
    to_axis: impl Fn(RtklibEpoch, bool) -> RtklibEpoch,
) -> Result<RtklibEpoch> {
    let (epoch, leap) = product_civil_label_epoch(time_scale, epoch)?;
    Ok(to_axis(epoch, leap))
}

pub(super) fn product_civil_label_epoch(
    time_scale: TimeScale,
    epoch: Instant,
) -> Result<(RtklibEpoch, bool)> {
    if let InstantRepr::JulianDate(split) = epoch.repr {
        crate::validate::finite(
            j2000_seconds_from_split(split.jd_whole, split.fraction),
            "query_j2000_s",
        )
        .map_err(super::interp::map_query_input)?;
    }
    let precise = match epoch.repr {
        InstantRepr::Nanos(nanos) => {
            let precise = RtklibEpoch::from_instant(epoch).ok_or(Error::EpochOutOfRange)?;
            const NANOS_PER_TICK: i128 = 1_000_000_000 / TICKS_PER_SECOND;
            if nanos % NANOS_PER_TICK == 0 {
                epoch_from_grid_tick(nanos / NANOS_PER_TICK)
            } else {
                precise
            }
        }
        InstantRepr::JulianDate(split) => {
            let split = record_form(time_scale, split);
            if let Some((_, end)) = leap_minute_before_boundary(time_scale, split) {
                if fraction_past_leap_minute_end(split.fraction, end) {
                    return Err(nonexistent_civil_epoch());
                }
                let (whole, _) =
                    RtklibEpoch::from_binary_seconds(j2000_seconds_from_split(split.jd_whole, 0.0))
                        .ok_or(Error::EpochOutOfRange)?
                        .parts();
                let fraction = 1.0 + split.fraction * SECONDS_PER_DAY;
                // The ticks from the start of the minute, divided once: the
                // second is then the number its eight decimals read as.
                let second = (60.0 * TICKS_PER_SECOND as f64
                    + (fraction * TICKS_PER_SECOND as f64).round())
                    / TICKS_PER_SECOND as f64;
                let fraction = if second < end && days_from_seconds(-61, second) == split.fraction {
                    second - 60.0
                } else {
                    fraction.min(1.0_f64.next_down())
                };
                return Ok((RtklibEpoch::from_raw_parts(whole, fraction), true));
            }
            record_grid_epoch(split)
                .or_else(|| RtklibEpoch::from_instant(epoch))
                .ok_or(Error::EpochOutOfRange)?
        }
    };
    validate_ordinary_civil_epoch(time_scale, precise)?;
    Ok((precise, false))
}

fn validate_ordinary_civil_epoch(scale: TimeScale, epoch: RtklibEpoch) -> Result<()> {
    if uses_civil_leap_labels(scale) {
        let (whole, fraction) = epoch.parts();
        let utc = i128::from(whole) + i128::from(J2000_NOON_OFFSET_S)
            - i128::from(civil_utc_shift_s(scale));
        if utc.rem_euclid(i128::from(SECONDS_PER_DAY_I64)) == 86_399 {
            let jd = J2000_MIDNIGHT_JD + utc.div_euclid(i128::from(SECONDS_PER_DAY_I64)) as f64;
            let end = utc_day_last_minute_end_s_at_jd(jd);
            if end < 60.0 && fraction >= end - 59.0 {
                return Err(nonexistent_civil_epoch());
            }
        }
    }
    Ok(())
}

fn nonexistent_civil_epoch() -> Error {
    Error::InvalidInput("SP3 query names a nonexistent civil epoch".into())
}

/// Recover a record's F11.8 fraction only when the label encodes the same split.
fn record_grid_epoch(split: JulianDateSplit) -> Option<RtklibEpoch> {
    if (split.jd_whole + 0.5).fract() != 0.0 || !(0.0..1.0).contains(&split.fraction) {
        return None;
    }
    let tick = (split.fraction * SECONDS_PER_DAY * TICKS_PER_SECOND as f64).round() as i128;
    let minute_ticks = 60 * TICKS_PER_SECOND;
    let minute = (tick / minute_ticks) as i64;
    let second = (tick % minute_ticks) as f64 / TICKS_PER_SECOND as f64;
    if days_from_seconds(minute * 60, second) != split.fraction {
        return None;
    }
    let (midnight, _) =
        RtklibEpoch::from_binary_seconds(j2000_seconds_from_split(split.jd_whole, 0.0))?.parts();
    let whole = midnight.checked_add((tick / TICKS_PER_SECOND) as i64)?;
    Some(RtklibEpoch::from_raw_parts(whole, second - second.floor()))
}

/// RTKLIB `peph2pos`'s eccentricity term `2.0*dot3(rs,rs+3)/CLIGHT/CLIGHT`.
/// `dot3` sums the products in axis order.
pub(super) fn relativity(position: [f64; 3], velocity: [f64; 3]) -> f64 {
    let dot = position[0] * velocity[0] + position[1] * velocity[1] + position[2] * velocity[2];
    2.0 * dot / C_M_S / C_M_S
}
