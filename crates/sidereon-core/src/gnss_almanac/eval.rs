use crate::astro::time::model::Instant;
use crate::frame::ItrfPositionM;
use crate::id::GnssSystem;

use super::{
    almanac_time_scale, instant_to_rtklib_epoch_in_scale, validate_record_parameters,
    week_tow_to_rtklib_epoch, AlmanacError, AlmanacRecord,
};

/// Gravitational parameter `MU_GPS` (m^3/s^2), matching RTKLIB `src/ephemeris.c`.
const MU_GPS: f64 = 3.986_005_0e14;
/// Gravitational parameter `MU_GAL` (m^3/s^2), matching RTKLIB `src/ephemeris.c`.
const MU_GAL: f64 = 3.986_004_418e14;
/// Earth rotation rate `OMGE` (rad/s), matching RTKLIB `src/rtklib.h`.
const OMGE: f64 = 7.292_115_146_7e-5;
/// Eccentric-anomaly convergence tolerance `RTOL_KEPLER` (rad).
const RTOL_KEPLER: f64 = 1.0e-13;
/// Eccentric-anomaly maximum Newton iterations `MAX_ITER_KEPLER`.
const MAX_ITER_KEPLER: usize = 30;

/// Satellite position and clock bias evaluated from an [`AlmanacRecord`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct AlmanacState {
    /// Earth-fixed (ECEF / ITRF) satellite position, meters.
    pub position_ecef_m: ItrfPositionM,
    /// Satellite clock bias `af0 + af1 * tk`, seconds.
    pub clock_bias_s: f64,
    /// Time elapsed from the almanac time of applicability (`t - toa`), seconds.
    pub tk_s: f64,
}

pub(super) fn evaluate_almanac_record(
    record: &AlmanacRecord,
    epoch: Instant,
) -> Result<AlmanacState, AlmanacError> {
    validate_record_parameters(record)?;

    if record.sqrt_a_m_sqrt <= 0.0 {
        return Err(AlmanacError::InvalidOrbit {
            field: "sqrt_a_m_sqrt",
            reason: "must be strictly positive",
        });
    }
    let a = record.sqrt_a_m_sqrt * record.sqrt_a_m_sqrt;
    if !a.is_finite() || a <= 0.0 {
        return Err(AlmanacError::InvalidOrbit {
            field: "sqrt_a_m_sqrt",
            reason: "semi-major axis must be positive and finite",
        });
    }
    if !(0.0..1.0).contains(&record.eccentricity) {
        return Err(AlmanacError::InvalidOrbit {
            field: "eccentricity",
            reason: "must lie in [0, 1)",
        });
    }

    let scale = almanac_time_scale(record.satellite.system);
    let query_epoch = instant_to_rtklib_epoch_in_scale(epoch, scale)?;
    let toa_epoch = week_tow_to_rtklib_epoch(scale, record.week, record.toa_s)?;
    let tk = query_epoch.seconds_since(toa_epoch);
    if !tk.is_finite() {
        return Err(AlmanacError::InvalidOrbit {
            field: "tk",
            reason: "elapsed time from toa is not finite",
        });
    }

    let mu = match record.satellite.system {
        GnssSystem::Galileo => MU_GAL,
        _ => MU_GPS,
    };
    let omge = OMGE;

    let a3 = a * a * a;
    let mu_over_a3 = mu / a3;
    let delta_m = if a3.is_finite() && a3 > 0.0 && mu_over_a3.is_finite() {
        // Exact RTKLIB `alm2pos` mean motion expression on every normal orbit.
        mu_over_a3.sqrt() * tk
    } else if tk == 0.0 {
        0.0
    } else {
        // Recover finite mean motion from `sqrt(mu) / sqrt_a^3` when `a^3`
        // underflows to 0.0, overflows to +inf, or causes `mu / a^3` to overflow.
        let sqrt_a = record.sqrt_a_m_sqrt;
        let n0 = ((mu.sqrt() / sqrt_a) / sqrt_a) / sqrt_a;
        if n0.is_normal() {
            n0 * tk
        } else {
            ((mu.sqrt() / sqrt_a) * (tk / sqrt_a)) / sqrt_a
        }
    };
    let m = record.mean_anomaly_rad + delta_m;
    if !m.is_finite() {
        return Err(AlmanacError::InvalidOrbit {
            field: "mean_anomaly_rad",
            reason: "propagated mean anomaly is not finite",
        });
    }
    let mut e = m;
    let mut ek = 0.0;
    let mut n = 0usize;
    while (e - ek).abs() > RTOL_KEPLER && n < MAX_ITER_KEPLER {
        ek = e;
        let denom = 1.0 - record.eccentricity * libm::cos(e);
        e -= (e - record.eccentricity * libm::sin(e) - m) / denom;
        n += 1;
    }
    if !e.is_finite() || (e - ek).abs() > RTOL_KEPLER {
        return Err(AlmanacError::KeplerDidNotConverge {
            satellite: record.satellite,
        });
    }

    let sin_e = libm::sin(e);
    let cos_e = libm::cos(e);
    let u = libm::atan2(
        (1.0 - record.eccentricity * record.eccentricity).sqrt() * sin_e,
        cos_e - record.eccentricity,
    ) + record.argument_of_perigee_rad;
    let r = a * (1.0 - record.eccentricity * cos_e);
    let i = record.inclination_rad;
    let o = record.omega0_rad + (record.omega_dot_rad_s - omge) * tk - omge * record.toa_s;
    let x = r * libm::cos(u);
    let y = r * libm::sin(u);
    let sin_o = libm::sin(o);
    let cos_o = libm::cos(o);
    let cos_i = libm::cos(i);
    let rs_x = x * cos_o - y * cos_i * sin_o;
    let rs_y = x * sin_o + y * cos_i * cos_o;
    let rs_z = y * libm::sin(i);
    let dts = record.af0_s + record.af1_s_s * tk;

    let position_ecef_m =
        ItrfPositionM::new(rs_x, rs_y, rs_z).map_err(|_| AlmanacError::InvalidOrbit {
            field: "position_ecef_m",
            reason: "evaluated ECEF coordinates must be finite",
        })?;
    if !dts.is_finite() {
        return Err(AlmanacError::InvalidOrbit {
            field: "clock_bias_s",
            reason: "evaluated clock bias must be finite",
        });
    }

    Ok(AlmanacState {
        position_ecef_m,
        clock_bias_s: dts,
        tk_s: tk,
    })
}
