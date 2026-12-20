//! Lunar Principal-Axis (PA) and Mean-Earth/Polar-Axis (ME) reference frames.
//!
//! Lunar cartography and surface coordinates are published in the **Mean-Earth /
//! Polar-Axis (ME)** system (also called Mean-Earth / Mean-Rotation, MER),
//! whereas JPL's dynamical lunar librations in binary PCK kernels
//! (`moon_pa_de421_1900-2050.bpc`, `moon_pa_de440_200625.bpc`) describe the
//! **Principal-Axis (PA)** frame defined by the Moon's principal moments of
//! inertia. The two systems differ by a fixed, ephemeris-specific rotation of
//! roughly `0.0289°` (~875 m on the lunar surface):
//!
//! - **DE421** (Williams, Boggs & Folkner 2008, *DE421 Lunar Orbit, Physical
//!   Librations, and Surface Coordinates*, JPL IOM 335-JW,DB,WF-20080314-001;
//!   NAIF `moon_080317.tf`):
//!   `ME -> PA = Rz(67.92") * Ry(78.56") * Rx(0.30")`.
//! - **DE440** (Park, Folkner, Williams & Boggs 2021, *The JPL Planetary and
//!   Lunar Ephemerides DE440 and DE441*, *AJ* 161:105, Section 3.3; NAIF
//!   `moon_de440_250416.tf`, frame `MOON_ME_DE440_ME421` aligned with DE421 ME):
//!   `ME -> PA = Rz(67.8526") * Ry(78.6944") * Rx(0.2785")`.
//!
//! Both constant rotations are constructed via SPICELIB `CONVRT` + `EUL2M`
//! (with `PA -> ME = transpose(ME -> PA)`), matching CSPICE `pxform_c` and
//! `sxform_c` on `moon_080317.tf` and `moon_de440_250416.tf` bit for bit.
//!
//! # Example
//!
//! ```
//! use sidereon_core::astro::body_frames::{
//!     moon_me_to_pa_position, moon_pa_to_me_position, BodyFixedFrame,
//!     BodyFixedPositionKm, MoonFrameSeries,
//! };
//!
//! // Apollo 11-like equatorial point on the lunar ME prime meridian.
//! let me = BodyFixedPositionKm::new(
//!     BodyFixedFrame::MoonMe(MoonFrameSeries::De440),
//!     [1737.4, 0.0, 0.0],
//! )?;
//! let pa = moon_me_to_pa_position(me)?;
//! assert_eq!(pa.frame, BodyFixedFrame::MoonPa(MoonFrameSeries::De440));
//! // PA and ME differ by ~875 m on the lunar surface.
//! let dx = pa.position_km[0] - me.position_km[0];
//! let dy = pa.position_km[1] - me.position_km[1];
//! let dz = pa.position_km[2] - me.position_km[2];
//! let disp_m = (dx * dx + dy * dy + dz * dz).sqrt() * 1000.0;
//! assert!(disp_m > 800.0 && disp_m < 950.0);
//! let back = moon_pa_to_me_position(pa)?;
//! assert!((back.position_km[0] - me.position_km[0]).abs() < 1.0e-12);
//! # Ok::<(), sidereon_core::astro::body_frames::BodyFrameError>(())
//! ```

use crate::astro::body_frames::pck::{BinaryPck, BinaryPckKernels, PckError};
use crate::astro::body_frames::spice_math::{
    arcseconds_to_radians, eul2m, mxm, mxv, transpose3, Mat3,
};
use crate::astro::body_frames::{
    BodyFixedFrame, BodyFixedPositionKm, BodyFixedStateKm, BodyFrameError, BodyOrientation,
};

/// NAIF integer body identifier for the Moon.
pub const NAIF_MOON_ID: i32 = 301;

/// IAU 2015 / `pck00011.tpc` mean lunar radius in kilometres.
pub const MOON_MEAN_RADIUS_KM: f64 = 1_737.4;

/// NAIF binary PCK frame ID for `MOON_PA_DE421`.
pub const MOON_PA_DE421_FRAME_ID: i32 = 31_006;

/// NAIF fixed-offset frame ID for `MOON_ME_DE421`.
pub const MOON_ME_DE421_FRAME_ID: i32 = 31_007;

/// NAIF binary PCK frame ID for `MOON_PA_DE440`.
pub const MOON_PA_DE440_FRAME_ID: i32 = 31_008;

/// NAIF fixed-offset frame ID for `MOON_ME_DE440_ME421` (DE440 ME aligned to DE421 ME).
pub const MOON_ME_DE440_ME421_FRAME_ID: i32 = 31_009;

/// JPL ephemeris series defining a lunar Principal-Axis / Mean-Earth frame pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum MoonFrameSeries {
    /// JPL DE421 lunar orientation (`MOON_PA_DE421` / `MOON_ME_DE421`,
    /// Williams et al. 2008 / NAIF `moon_080317.tf`).
    De421,
    /// JPL DE440 lunar orientation (`MOON_PA_DE440` / `MOON_ME_DE440_ME421`,
    /// Park et al. 2021 / NAIF `moon_de440_250416.tf`).
    De440,
}

impl MoonFrameSeries {
    /// NAIF binary PCK frame ID of the Principal-Axis (PA) frame for this series.
    #[inline]
    pub const fn pa_frame_id(self) -> i32 {
        match self {
            MoonFrameSeries::De421 => MOON_PA_DE421_FRAME_ID,
            MoonFrameSeries::De440 => MOON_PA_DE440_FRAME_ID,
        }
    }

    /// NAIF frame ID of the Mean-Earth/Polar-Axis (ME) frame for this series.
    #[inline]
    pub const fn me_frame_id(self) -> i32 {
        match self {
            MoonFrameSeries::De421 => MOON_ME_DE421_FRAME_ID,
            MoonFrameSeries::De440 => MOON_ME_DE440_ME421_FRAME_ID,
        }
    }

    /// Euler angles `(z, y, x)` in arcseconds defining `ME -> PA` as
    /// `Rz(a_z) * Ry(a_y) * Rx(a_x)` (NAIF `TKFRAME_*_ANGLES`, `AXES = (3, 2, 1)`).
    #[inline]
    pub const fn me_to_pa_euler_arcsec(self) -> [f64; 3] {
        match self {
            MoonFrameSeries::De421 => [67.92, 78.56, 0.30],
            MoonFrameSeries::De440 => [67.8526, 78.6944, 0.2785],
        }
    }

    /// Tagged [`BodyFixedFrame`] for this series' Principal-Axis (PA) frame.
    #[inline]
    pub const fn pa_frame(self) -> BodyFixedFrame {
        BodyFixedFrame::MoonPa(self)
    }

    /// Tagged [`BodyFixedFrame`] for this series' Mean-Earth (ME) frame.
    #[inline]
    pub const fn me_frame(self) -> BodyFixedFrame {
        BodyFixedFrame::MoonMe(self)
    }
}

/// Constant 3x3 rotation matrix transforming vectors from lunar Mean-Earth (ME)
/// into lunar Principal-Axis (PA) coordinates for `series`.
///
/// Built with SPICELIB `CONVRT` + `EUL2M` on `AXES = (3, 2, 1)`, matching
/// CSPICE `pxform_c("MOON_ME_DE421", "MOON_PA_DE421", et)` and
/// `pxform_c("MOON_ME_DE440_ME421", "MOON_PA_DE440", et)` bit for bit.
pub fn moon_me_to_pa_matrix(series: MoonFrameSeries) -> Mat3 {
    let [az, ay, ax] = series.me_to_pa_euler_arcsec();
    eul2m(
        arcseconds_to_radians(az),
        arcseconds_to_radians(ay),
        arcseconds_to_radians(ax),
        3,
        2,
        1,
    )
}

/// Constant 3x3 rotation matrix transforming vectors from lunar Principal-Axis
/// (PA) into lunar Mean-Earth (ME) coordinates for `series`.
///
/// Equals the exact transpose of [`moon_me_to_pa_matrix`], matching CSPICE
/// `pxform_c("MOON_PA_DE421", "MOON_ME_DE421", et)` and
/// `pxform_c("MOON_PA_DE440", "MOON_ME_DE440_ME421", et)` bit for bit.
pub fn moon_pa_to_me_matrix(series: MoonFrameSeries) -> Mat3 {
    transpose3(&moon_me_to_pa_matrix(series))
}

/// Rotate a lunar Principal-Axis position into the matching Mean-Earth frame.
///
/// Rejects positions in any frame other than [`BodyFixedFrame::MoonPa`].
pub fn moon_pa_to_me_position(
    position: BodyFixedPositionKm,
) -> Result<BodyFixedPositionKm, BodyFrameError> {
    let series = match position.frame {
        BodyFixedFrame::MoonPa(series) => series,
        other => {
            return Err(BodyFrameError::FrameMismatch {
                expected: BodyFixedFrame::MoonPa(MoonFrameSeries::De440),
                actual: other,
            });
        }
    };
    if !position.position_km.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::InvalidInput {
            field: "position_km",
            reason: "must be finite",
        });
    }
    let m = moon_pa_to_me_matrix(series);
    let out = mxv(&m, position.position_km);
    if !out.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyFixedPositionKm {
        frame: BodyFixedFrame::MoonMe(series),
        position_km: out,
    })
}

/// Rotate a lunar Mean-Earth position into the matching Principal-Axis frame.
///
/// Rejects positions in any frame other than [`BodyFixedFrame::MoonMe`].
pub fn moon_me_to_pa_position(
    position: BodyFixedPositionKm,
) -> Result<BodyFixedPositionKm, BodyFrameError> {
    let series = match position.frame {
        BodyFixedFrame::MoonMe(series) => series,
        other => {
            return Err(BodyFrameError::FrameMismatch {
                expected: BodyFixedFrame::MoonMe(MoonFrameSeries::De440),
                actual: other,
            });
        }
    };
    if !position.position_km.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::InvalidInput {
            field: "position_km",
            reason: "must be finite",
        });
    }
    let m = moon_me_to_pa_matrix(series);
    let out = mxv(&m, position.position_km);
    if !out.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyFixedPositionKm {
        frame: BodyFixedFrame::MoonPa(series),
        position_km: out,
    })
}

/// Rotate a lunar Principal-Axis state into the matching Mean-Earth frame.
///
/// Because the PA-to-ME offset is time-independent, position and velocity both
/// multiply by [`moon_pa_to_me_matrix`].
pub fn moon_pa_to_me_state(state: BodyFixedStateKm) -> Result<BodyFixedStateKm, BodyFrameError> {
    let series = match state.frame {
        BodyFixedFrame::MoonPa(series) => series,
        other => {
            return Err(BodyFrameError::FrameMismatch {
                expected: BodyFixedFrame::MoonPa(MoonFrameSeries::De440),
                actual: other,
            });
        }
    };
    if !state.position_km.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::InvalidInput {
            field: "position_km",
            reason: "must be finite",
        });
    }
    if !state.velocity_km_s.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::InvalidInput {
            field: "velocity_km_s",
            reason: "must be finite",
        });
    }
    let m = moon_pa_to_me_matrix(series);
    let r = mxv(&m, state.position_km);
    let v = mxv(&m, state.velocity_km_s);
    if !r.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyFixedStateKm {
        frame: BodyFixedFrame::MoonMe(series),
        position_km: r,
        velocity_km_s: v,
    })
}

/// Rotate a lunar Mean-Earth state into the matching Principal-Axis frame.
pub fn moon_me_to_pa_state(state: BodyFixedStateKm) -> Result<BodyFixedStateKm, BodyFrameError> {
    let series = match state.frame {
        BodyFixedFrame::MoonMe(series) => series,
        other => {
            return Err(BodyFrameError::FrameMismatch {
                expected: BodyFixedFrame::MoonMe(MoonFrameSeries::De440),
                actual: other,
            });
        }
    };
    if !state.position_km.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::InvalidInput {
            field: "position_km",
            reason: "must be finite",
        });
    }
    if !state.velocity_km_s.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::InvalidInput {
            field: "velocity_km_s",
            reason: "must be finite",
        });
    }
    let m = moon_me_to_pa_matrix(series);
    let r = mxv(&m, state.position_km);
    let v = mxv(&m, state.velocity_km_s);
    if !r.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyFixedStateKm {
        frame: BodyFixedFrame::MoonPa(series),
        position_km: r,
        velocity_km_s: v,
    })
}

fn mat3_is_finite(m: &Mat3) -> bool {
    m.iter().all(|row| row.iter().all(|v| v.is_finite()))
}

fn validate_orientation_inputs(orient: &BodyOrientation) -> Result<(), BodyFrameError> {
    if !orient.et_tdb_s.is_finite() {
        return Err(BodyFrameError::InvalidInput {
            field: "et_tdb_s",
            reason: "must be finite",
        });
    }
    if !mat3_is_finite(&orient.rotation_icrf_to_fixed) {
        return Err(BodyFrameError::InvalidInput {
            field: "rotation_icrf_to_fixed",
            reason: "must be finite",
        });
    }
    if !mat3_is_finite(&orient.rotation_rate_icrf_to_fixed) {
        return Err(BodyFrameError::InvalidInput {
            field: "rotation_rate_icrf_to_fixed",
            reason: "must be finite",
        });
    }
    Ok(())
}

/// Compose an ICRF-to-`MoonPa` [`BodyOrientation`] with the fixed PA-to-ME
/// rotation to obtain the ICRF-to-`MoonMe` orientation and rate.
pub fn moon_pa_to_me_orientation(
    pa_orientation: &BodyOrientation,
) -> Result<BodyOrientation, BodyFrameError> {
    let series = match pa_orientation.frame {
        BodyFixedFrame::MoonPa(series) => series,
        other => {
            return Err(BodyFrameError::FrameMismatch {
                expected: BodyFixedFrame::MoonPa(MoonFrameSeries::De440),
                actual: other,
            });
        }
    };
    validate_orientation_inputs(pa_orientation)?;
    let c = moon_pa_to_me_matrix(series);
    let rotation_icrf_to_fixed = mxm(&c, &pa_orientation.rotation_icrf_to_fixed);
    let rotation_rate_icrf_to_fixed = mxm(&c, &pa_orientation.rotation_rate_icrf_to_fixed);
    if !mat3_is_finite(&rotation_icrf_to_fixed) || !mat3_is_finite(&rotation_rate_icrf_to_fixed) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyOrientation {
        frame: BodyFixedFrame::MoonMe(series),
        et_tdb_s: pa_orientation.et_tdb_s,
        rotation_icrf_to_fixed,
        rotation_rate_icrf_to_fixed,
    })
}

/// Compose an ICRF-to-`MoonMe` [`BodyOrientation`] with the fixed ME-to-PA
/// rotation to obtain the ICRF-to-`MoonPa` orientation and rate.
pub fn moon_me_to_pa_orientation(
    me_orientation: &BodyOrientation,
) -> Result<BodyOrientation, BodyFrameError> {
    let series = match me_orientation.frame {
        BodyFixedFrame::MoonMe(series) => series,
        other => {
            return Err(BodyFrameError::FrameMismatch {
                expected: BodyFixedFrame::MoonMe(MoonFrameSeries::De440),
                actual: other,
            });
        }
    };
    validate_orientation_inputs(me_orientation)?;
    let c = moon_me_to_pa_matrix(series);
    let rotation_icrf_to_fixed = mxm(&c, &me_orientation.rotation_icrf_to_fixed);
    let rotation_rate_icrf_to_fixed = mxm(&c, &me_orientation.rotation_rate_icrf_to_fixed);
    if !mat3_is_finite(&rotation_icrf_to_fixed) || !mat3_is_finite(&rotation_rate_icrf_to_fixed) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyOrientation {
        frame: BodyFixedFrame::MoonPa(series),
        et_tdb_s: me_orientation.et_tdb_s,
        rotation_icrf_to_fixed,
        rotation_rate_icrf_to_fixed,
    })
}

/// Evaluate the ICRF-to-lunar Principal-Axis (`MoonPa(series)`) orientation
/// directly from a lunar binary PCK kernel (e.g. `moon_pa_de440_200625.bpc`
/// or `moon_pa_de421_1900-2050.bpc`).
pub fn moon_pa_orientation_from_pck(
    pck: &BinaryPck,
    series: MoonFrameSeries,
    et_tdb_s: f64,
) -> Result<BodyOrientation, PckError> {
    pck.orientation_tagged(series.pa_frame_id(), series.pa_frame(), et_tdb_s)
}

/// Evaluate the ICRF-to-lunar Mean-Earth (`MoonMe(series)`) orientation from a
/// lunar binary PCK kernel by composing the kernel's PA orientation with
/// [`moon_pa_to_me_matrix`].
pub fn moon_me_orientation_from_pck(
    pck: &BinaryPck,
    series: MoonFrameSeries,
    et_tdb_s: f64,
) -> Result<BodyOrientation, PckError> {
    let pa = moon_pa_orientation_from_pck(pck, series, et_tdb_s)?;
    let c = moon_pa_to_me_matrix(series);
    let rotation_icrf_to_fixed = mxm(&c, &pa.rotation_icrf_to_fixed);
    let rotation_rate_icrf_to_fixed = mxm(&c, &pa.rotation_rate_icrf_to_fixed);
    if !mat3_is_finite(&rotation_icrf_to_fixed) || !mat3_is_finite(&rotation_rate_icrf_to_fixed) {
        return Err(PckError::NonFinite);
    }
    Ok(BodyOrientation {
        frame: series.me_frame(),
        et_tdb_s,
        rotation_icrf_to_fixed,
        rotation_rate_icrf_to_fixed,
    })
}

/// Evaluate the ICRF-to-lunar Principal-Axis (`MoonPa(series)`) orientation
/// from a [`BinaryPckKernels`] pool.
pub fn moon_pa_orientation_from_kernels(
    kernels: &BinaryPckKernels,
    series: MoonFrameSeries,
    et_tdb_s: f64,
) -> Result<BodyOrientation, PckError> {
    kernels.orientation_tagged(series.pa_frame_id(), series.pa_frame(), et_tdb_s)
}

/// Evaluate the ICRF-to-lunar Mean-Earth (`MoonMe(series)`) orientation from a
/// [`BinaryPckKernels`] pool.
pub fn moon_me_orientation_from_kernels(
    kernels: &BinaryPckKernels,
    series: MoonFrameSeries,
    et_tdb_s: f64,
) -> Result<BodyOrientation, PckError> {
    let pa = moon_pa_orientation_from_kernels(kernels, series, et_tdb_s)?;
    let c = moon_pa_to_me_matrix(series);
    let rotation_icrf_to_fixed = mxm(&c, &pa.rotation_icrf_to_fixed);
    let rotation_rate_icrf_to_fixed = mxm(&c, &pa.rotation_rate_icrf_to_fixed);
    if !mat3_is_finite(&rotation_icrf_to_fixed) || !mat3_is_finite(&rotation_rate_icrf_to_fixed) {
        return Err(PckError::NonFinite);
    }
    Ok(BodyOrientation {
        frame: series.me_frame(),
        et_tdb_s,
        rotation_icrf_to_fixed,
        rotation_rate_icrf_to_fixed,
    })
}
