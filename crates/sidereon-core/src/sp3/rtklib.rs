use super::grid::TICKS_PER_SECOND;
use super::interp::{neville, NEVILLE_POINTS};
use super::{Sp3, Sp3State, Sp3TimeSystem, BAD_CLOCK_US};
use crate::astro::time::RtklibEpoch;
use crate::constants::{C_M_S, KM_TO_M, OMEGA_E_DOT_RAD_S};
use crate::frame::{ItrfPositionM, ItrfVelocityMS};
use crate::{Error, GnssSatelliteId, Result};

const MAX_EXTRAPOLATION_S: f64 = 900.0;
const STEP_S: f64 = 1.0e-3;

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
    /// Position uses 11 consecutive epochs with at least one valid position
    /// or clock field. Earth rotation is applied before Neville interpolation
    /// in metres. Velocity is a forward 1 ms difference.
    /// The linear SP3 clock includes the eccentricity
    /// correction and the returned clock rate excludes it. No antenna or
    /// separate clock-product correction is applied.
    pub fn position_rtklib(
        &self,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<Sp3State> {
        self.require_rtklib_gps_time()?;
        let next_epoch = epoch
            .checked_add_seconds(STEP_S)
            .ok_or(Error::EpochOutOfRange)?;
        let (pos, clock) = self.rtklib_orbit_clock(satellite, epoch)?;
        let (next_pos, next_clock) = self.rtklib_orbit_clock(satellite, next_epoch)?;
        let vel: [f64; 3] = core::array::from_fn(|i| (next_pos[i] - pos[i]) / STEP_S);
        let pos = pos.map(|coordinate| coordinate + 0.0);
        let position = ItrfPositionM::new(pos[0], pos[1], pos[2])
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        let velocity = ItrfVelocityMS::new(vel[0], vel[1], vel[2])
            .map_err(|err| Error::InvalidInput(err.to_string()))?;
        Ok(Sp3State {
            position,
            clock_s: (clock != 0.0).then(|| clock - relativity(pos, vel)),
            velocity: Some(velocity),
            clock_rate_s_s: (clock != 0.0).then(|| (next_clock - clock) / STEP_S),
            flags: Default::default(),
        })
    }

    /// Evaluate an SP3 transmission state by composing `peph2pos` with a
    /// pseudorange light-time estimate and one SP3 product clock correction.
    ///
    /// Subtracts pseudorange light time from reception, then subtracts the SP3
    /// clock before the eccentricity correction. The returned epoch
    /// retains the separate fractional second of both subtractions.
    /// RTKLIB's `satposs` obtains the initial clock correction from broadcast
    /// ephemerides in demo5 revision `75a2e562`. For precise ephemerides, main
    /// revision `968da9a5` instead calls `pephclk` for the separate precise clock
    /// product before evaluating the final state.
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
        let (_, product_clock) = self.rtklib_orbit_clock(satellite, clock_epoch)?;
        if product_clock == 0.0 {
            return Err(Error::EpochOutOfRange);
        }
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
        Ok(())
    }

    fn rtklib_orbit_clock(
        &self,
        satellite: GnssSatelliteId,
        epoch: RtklibEpoch,
    ) -> Result<([f64; 3], f64)> {
        let epochs = &self.epoch_rtklib;
        let len = epochs.len();
        if len < NEVILLE_POINTS
            || epoch.seconds_since(epochs[0].0) < -MAX_EXTRAPOLATION_S
            || epoch.seconds_since(epochs[len - 1].0) > MAX_EXTRAPOLATION_S
        {
            return Err(Error::EpochOutOfRange);
        }
        if !self.rtklib_epochs_increasing {
            return Err(Error::InvalidInput(
                "SP3 epochs must be strictly increasing".into(),
            ));
        }
        let after = epochs[..len - 1].partition_point(|(node, _)| node.seconds_since(epoch) < 0.0);
        let before = after.saturating_sub(1);
        let start = before
            .saturating_sub(NEVILLE_POINTS / 2)
            .min(len - NEVILLE_POINTS);
        let mut times = [0.0; NEVILLE_POINTS];
        let mut coords = [[0.0; NEVILLE_POINTS]; 3];
        for i in 0..NEVILLE_POINTS {
            let (node_epoch, node) = epochs[start + i];
            let t = node_epoch.seconds_since(epoch);
            times[i] = t;
            let record = self.interp_raw[node]
                .get(&satellite)
                .ok_or(Error::UnknownSatellite(satellite))?;
            let [x, y, z] = record.km.map(|value| readsp3_value(value, KM_TO_M));
            if x == 0.0 && y == 0.0 && z == 0.0 {
                return Err(Error::UnknownSatellite(satellite));
            }
            let sine = libm::sin(OMEGA_E_DOT_RAD_S * t);
            let cosine = libm::cos(OMEGA_E_DOT_RAD_S * t);
            coords[0][i] = cosine * x - sine * y;
            coords[1][i] = sine * x + cosine * y;
            coords[2][i] = z;
        }
        let position = coords.map(|axis| neville(&times, &axis));
        let clock = |i: usize| {
            self.interp_raw[i]
                .get(&satellite)
                .and_then(|r| r.clock_us)
                .or_else(|| self.clock_records[i].get(&satellite).map(|r| r.clock_us))
                .or_else(|| self.rtklib_sentinel_clocks_us.get(&(i, satellite)).copied())
                .map_or(0.0, |value| readsp3_value(value, 1.0e-6))
        };
        let (before_epoch, before_index) = epochs[before];
        let (after_epoch, after_index) = epochs[before + 1];
        let t0 = epoch.seconds_since(before_epoch);
        let t1 = epoch.seconds_since(after_epoch);
        let c0 = clock(before_index);
        let c1 = clock(after_index);
        let clock = if t0 <= 0.0 {
            c0
        } else if t1 >= 0.0 {
            c1
        } else if c0 != 0.0 && c1 != 0.0 {
            (c1 * t0 - c0 * t1) / (t0 - t1)
        } else {
            0.0
        };
        Ok((position, clock))
    }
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

fn relativity(position: [f64; 3], velocity: [f64; 3]) -> f64 {
    let dot = position[0] * velocity[0] + position[1] * velocity[1] + position[2] * velocity[2];
    2.0 * dot / C_M_S / C_M_S
}
