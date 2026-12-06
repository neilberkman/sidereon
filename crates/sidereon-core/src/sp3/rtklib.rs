use super::grid::TICKS_PER_SECOND;
use super::interp::{
    neville, neville_window, select_position_nodes, sp3_epoch_j2000_seconds, utc_leap_second,
    Sp3InterpolationOptions, NEVILLE_POINTS,
};
use super::{Sp3, Sp3State, Sp3TimeSystem, BAD_CLOCK_US};
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::time::RtklibEpoch;
use crate::constants::{C_M_S, KM_TO_M, OMEGA_E_DOT_RAD_S};
use crate::frame::{ItrfPositionM, ItrfVelocityMS};
use crate::{Error, GnssSatelliteId, Result};
use std::borrow::Cow;

pub(super) const MAX_EXTRAPOLATION_S: f64 = 900.0;
const STEP_S: f64 = crate::rinex_nav::EPHPOS_STEP_S;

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
    /// position nodes. Positions are rotated for Earth rotation before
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
        let next_epoch = epoch
            .checked_add_seconds(STEP_S)
            .ok_or(Error::EpochOutOfRange)?;
        let (pos, clock) = self.pephpos(&self.epoch_rtklib, satellite, epoch, true)?;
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
        if self.interpolation == Sp3InterpolationOptions::DEFAULT && epochs.len() >= NEVILLE_POINTS
        {
            match self.pephpos(&epochs, satellite, epoch, false) {
                Err(Error::UnknownSatellite(_)) => {}
                state => return state,
            }
        }

        // A satellite arc can serve queries beside outages. An explicit gap
        // policy also selects the window from the satellite's own nodes.
        let nodes: Vec<_> = epochs
            .iter()
            .copied()
            .filter(|&(_, i)| self.orbit_node(i, satellite, false).is_some())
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
        self.pephpos_window(
            satellite,
            epoch,
            &nodes[window],
            self.satellite_clock_interval(&epochs, satellite, epoch, nominal),
            false,
        )
    }

    fn satellite_clock_interval(
        &self,
        epochs: &[(RtklibEpoch, usize)],
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
        nominal: f64,
    ) -> [(RtklibEpoch, usize); 2] {
        let records: Vec<_> = epochs
            .iter()
            .copied()
            .filter(|&(_, i)| {
                self.interp_raw[i].contains_key(&satellite)
                    || self.clock_records[i].contains_key(&satellite)
            })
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

    pub(super) fn product_epochs(&self) -> Result<Cow<'_, [(RtklibEpoch, usize)]>> {
        let utc = self.header.time_system == Sp3TimeSystem::Utc;
        let mut adjusted = utc.then(|| Vec::with_capacity(self.epoch_rtklib.len()));
        for (slot, &(parsed, index)) in self.epoch_rtklib.iter().enumerate() {
            let Some(seconds) = self
                .epochs
                .get(index)
                .and_then(|instant| sp3_epoch_j2000_seconds(self, index, instant))
            else {
                adjusted.get_or_insert_with(|| self.epoch_rtklib[..slot].to_vec());
                continue;
            };
            let epoch = if seconds == self.epoch_j2000_s[index] {
                if utc {
                    parsed.utc_label_to_gps(
                        self.epochs[index]
                            .julian_date()
                            .is_some_and(utc_leap_second),
                    )
                } else {
                    parsed
                }
            } else {
                adjusted.get_or_insert_with(|| self.epoch_rtklib[..slot].to_vec());
                let epoch =
                    RtklibEpoch::from_binary_seconds(seconds).ok_or(Error::EpochOutOfRange)?;
                if utc {
                    epoch.utc_to_gps()
                } else {
                    epoch
                }
            };
            if let Some(epochs) = &mut adjusted {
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
        let mut times = [0.0; NEVILLE_POINTS];
        let mut coords = [[0.0; NEVILLE_POINTS]; 3];
        for i in 0..NEVILLE_POINTS {
            let (node_epoch, node) = window[i];
            let t = node_epoch.seconds_since(epoch);
            times[i] = t;
            let [x, y, z] = self
                .orbit_node(node, satellite, reference_rules)
                .ok_or(Error::UnknownSatellite(satellite))?;
            let sine = libm::sin(OMEGA_E_DOT_RAD_S * t);
            let cosine = libm::cos(OMEGA_E_DOT_RAD_S * t);
            coords[0][i] = cosine * x - sine * y;
            coords[1][i] = sine * x + cosine * y;
            coords[2][i] = z;
        }
        let position = coords.map(|axis| neville(&times, &axis));
        if !position.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(Error::InvalidInput(
                "non-finite interpolated SP3 position".into(),
            ));
        }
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
        let clock = |i: usize| {
            self.interp_raw[i]
                .get(&satellite)
                .and_then(|r| r.clock_us)
                .or_else(|| self.clock_records[i].get(&satellite).map(|r| r.clock_us))
                .or_else(|| {
                    reference_clock_rules
                        .then(|| self.rtklib_sentinel_clocks_us.get(&(i, satellite)).copied())
                        .flatten()
                })
                .filter(|&value| {
                    readsp3_field_present(value) || (!reference_clock_rules && value == 0.0)
                })
                .map(|value| value * 1.0e-6)
        };
        let c0 = clock(before);
        let c1 = clock(after);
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
            c0.zip(c1).map(|(c0, c1)| (c1 * t0 - c0 * t1) / (t0 - t1))
        }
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

    if interpolation == Sp3InterpolationOptions::DEFAULT && epochs_len >= NEVILLE_POINTS {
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
                let position =
                    eval_neville_11(epoch, |j| (epoch_at(start + j), orbit_pos_m(pos + j)))?;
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
    let position = eval_neville_11(epoch, |j| {
        let idx = window.start + j;
        (epoch_at(orbit_epoch_index(idx)), orbit_pos_m(idx))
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

fn eval_neville_11(
    epoch: RtklibEpoch,
    node: impl Fn(usize) -> (RtklibEpoch, [f64; 3]),
) -> Result<[f64; 3]> {
    let mut times = [0.0; NEVILLE_POINTS];
    let mut coords = [[0.0; NEVILLE_POINTS]; 3];
    for i in 0..NEVILLE_POINTS {
        let (node_epoch, [x, y, z]) = node(i);
        let t = node_epoch.seconds_since(epoch);
        times[i] = t;
        let sine = libm::sin(OMEGA_E_DOT_RAD_S * t);
        let cosine = libm::cos(OMEGA_E_DOT_RAD_S * t);
        coords[0][i] = cosine * x - sine * y;
        coords[1][i] = sine * x + cosine * y;
        coords[2][i] = z;
    }
    let position = coords.map(|axis| neville(&times, &axis));
    if !position.iter().all(|coordinate| coordinate.is_finite()) {
        return Err(Error::InvalidInput(
            "non-finite interpolated SP3 position".into(),
        ));
    }
    Ok(position)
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
        c0.zip(c1).map(|(c0, c1)| (c1 * t0 - c0 * t1) / (t0 - t1))
    };
    if clock.is_some_and(|value| !value.is_finite()) {
        return Err(Error::InvalidInput(
            "non-finite interpolated SP3 clock".into(),
        ));
    }
    Ok(clock)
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

/// Convert an [`crate::astro::time::model::Instant`] with a UTC leap-second label
/// into its GPS-axis [`RtklibEpoch`], or `None` if it is not a UTC leap second.
pub(super) fn utc_leap_instant_epoch(
    time_scale: crate::astro::time::model::TimeScale,
    epoch: &crate::astro::time::model::Instant,
) -> Result<Option<RtklibEpoch>> {
    use crate::astro::time::civil::j2000_seconds_from_split;
    use crate::astro::time::model::TimeScale;
    use crate::constants::SECONDS_PER_DAY;

    if time_scale != TimeScale::Utc {
        return Ok(None);
    }
    let Some(split) = epoch.julian_date().filter(|&split| utc_leap_second(split)) else {
        return Ok(None);
    };
    let midnight = j2000_seconds_from_split(split.jd_whole, 0.0);
    let gps = RtklibEpoch::from_binary_seconds(midnight)
        .and_then(|base| base.checked_add_seconds(1.0 + split.fraction * SECONDS_PER_DAY))
        .ok_or(Error::EpochOutOfRange)?
        .utc_label_to_gps(true);
    Ok(Some(gps))
}

/// RTKLIB `peph2pos`'s eccentricity term `2.0*dot3(rs,rs+3)/CLIGHT/CLIGHT`.
/// `dot3` sums the products in axis order.
pub(super) fn relativity(position: [f64; 3], velocity: [f64; 3]) -> f64 {
    let dot = position[0] * velocity[0] + position[1] * velocity[1] + position[2] * velocity[2];
    2.0 * dot / C_M_S / C_M_S
}
