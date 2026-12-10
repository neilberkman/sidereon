//! `antmodel_s` and `antmodel` on the antenna parameters RTKLIB `readantex`,
//! `searchpcv` and `setpcv` select from an ANTEX file (`rtkcmn.c` and
//! `postpos.c` at 75a2e562).

use super::{NSATGPS, R2D};
use crate::antenna::rtklib_interpvar;
use crate::antex::{Antenna, Antex, AntexDateTime, AntexError, PcvGrid};

/// The first two GPS frequency slots `readantex` fills.
const GPS_FREQUENCIES: [&str; 2] = ["G01", "G02"];

/// Satellite and receiver antenna parameters of one processing run.
#[derive(Clone, Debug)]
pub(crate) struct AntennaModels<'a> {
    satellites: [Option<&'a Antenna>; NSATGPS],
    receiver: Option<&'a Antenna>,
    delta_enu_m: [f64; 3],
}

impl<'a> AntennaModels<'a> {
    /// `setpcv` at `epoch` for GPS satellites and the receiver antenna
    /// `receiver_type` (`ANT # / TYPE`), whose antenna reference point is
    /// `delta_enu_m` from the marker (`ANTENNA: DELTA H/E/N`, east, north, up).
    pub(crate) fn new(
        antex: &'a Antex,
        epoch: AntexDateTime,
        receiver_type: &str,
        delta_enu_m: [f64; 3],
    ) -> Self {
        let satellites =
            core::array::from_fn(|i| antex.satellite_antenna(&format!("G{:02}", i + 1), epoch));
        Self {
            satellites,
            receiver: search_receiver(antex, receiver_type),
            delta_enu_m,
        }
    }

    /// `antmodel_s` for GPS satellite number `sat` at nadir angle `nadir_rad`.
    pub(crate) fn satellite(&self, sat: usize, nadir_rad: f64) -> [f64; 2] {
        let Some(antenna) = self.satellites.get(sat - 1).copied().flatten() else {
            return [0.0; 2];
        };
        GPS_FREQUENCIES.map(|label| interpvar(antenna, label, nadir_rad * R2D))
    }

    /// `antmodel` with phase centre variations, at receiver azimuth and
    /// elevation `azel`.
    pub(crate) fn receiver(&self, azel: [f64; 2]) -> [f64; 2] {
        let cosel = libm::cos(azel[1]);
        let e = [
            libm::sin(azel[0]) * cosel,
            libm::cos(azel[0]) * cosel,
            libm::sin(azel[1]),
        ];
        GPS_FREQUENCIES.map(|label| {
            let (offset_enu, variation) = match self.receiver {
                Some(antenna) => {
                    let pco = antenna.frequency(label).map_or([0.0; 3], |f| f.pco_m);
                    (
                        [pco[1], pco[0], pco[2]],
                        interpvar(antenna, label, 90.0 - azel[1] * R2D),
                    )
                }
                None => ([0.0; 3], 0.0),
            };
            let off: [f64; 3] = core::array::from_fn(|j| offset_enu[j] + self.delta_enu_m[j]);
            -(off[0] * e[0] + off[1] * e[1] + off[2] * e[2]) + variation
        })
    }
}

/// `searchpcv` for a receiver: the first antenna whose type holds both
/// words of `receiver_type`, else the first whose type starts with the first.
fn search_receiver<'a>(antex: &'a Antex, receiver_type: &str) -> Option<&'a Antenna> {
    let words: Vec<&str> = receiver_type
        .split(' ')
        .filter(|w| !w.is_empty())
        .take(2)
        .collect();
    let first = *words.first()?;
    antex
        .antenna_blocks()
        .find(|antenna| words.iter().all(|w| antenna.antenna_type.contains(w)))
        .or_else(|| {
            antex
                .antenna_blocks()
                .find(|antenna| antenna.antenna_type.starts_with(first))
        })
}

/// `interpvar` on a frequency's `NOAZI` row; zero for a frequency
/// `readantex` read no row for.
fn interpvar(antenna: &Antenna, label: &str, angle_deg: f64) -> f64 {
    match antenna.pcv(label, angle_deg, None) {
        Ok(value) => value,
        Err(AntexError::UnknownFrequency { .. }) => 0.0,
        Err(_) => {
            // Outside the antenna's grid, `interpvar` holds the row's end values.
            let (Ok(frequency), Some(grid)) = (antenna.frequency(label), antenna.zenith_grid)
            else {
                return 0.0;
            };
            let row: Vec<f64> = frequency
                .pcv_samples
                .iter()
                .filter(|s| s.grid == PcvGrid::NoAzimuth)
                .map(|s| s.value_m)
                .collect();
            rtklib_interpvar(&row, grid.step_deg, angle_deg).unwrap_or(0.0)
        }
    }
}
