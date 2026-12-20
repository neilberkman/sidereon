//! Body-fixed reference frames for the Sun, Moon, planets, and natural satellites.
//!
//! This module provides orientation models, frame-tagged Cartesian types, and
//! transforms for solar-system bodies distinct from Earth's ITRF/WGS84 types
//! ([`crate::frame::ItrfPositionM`], [`crate::frame::Wgs84Geodetic`],
//! [`crate::astro::frames::transforms::GeodeticStationKm`]).
//!
//! Every body-fixed position and state carries its [`BodyFixedFrame`], and
//! every body-centered inertial position and state carries its NAIF
//! `center_body_id`, so an Earth-fixed vector cannot be passed where a lunar
//! or planetary body-fixed vector is expected, and vectors belonging to
//! different bodies or frame realizations cannot be mixed silently.
//!
//! # Example
//!
//! ```
//! use sidereon_core::astro::body_frames::{
//!     iau_orientation, BodyFixedPositionKm, BodyFrameError, IauBody,
//! };
//!
//! let mars = iau_orientation(IauBody::Mars, 755_000_000.5)?;
//! let mars_pt = BodyFixedPositionKm::new(IauBody::Mars.frame(), [3396.19, 0.0, 0.0])?;
//! let mars_icrf = mars.body_fixed_to_icrf_position(mars_pt)?;
//! assert_eq!(mars_icrf.center_body_id, 499);
//!
//! // Passing a Moon-fixed position into Mars's orientation is rejected.
//! let moon_pt = BodyFixedPositionKm::new(IauBody::Moon.frame(), [1737.4, 0.0, 0.0])?;
//! assert!(matches!(
//!     mars.body_fixed_to_icrf_position(moon_pt),
//!     Err(BodyFrameError::FrameMismatch { .. })
//! ));
//! # Ok::<(), BodyFrameError>(())
//! ```

pub mod iau;
#[allow(clippy::approx_constant)]
mod iau_data;
pub mod moon;
pub mod pck;
pub(crate) mod spice_math;
pub mod surface;

pub use iau::{
    iau_orientation, iau_orientation_angles, iau_orientation_by_naif_id, IauBody,
    IauOrientationAngles,
};
pub use moon::{
    moon_me_orientation_from_kernels, moon_me_orientation_from_pck, moon_me_to_pa_matrix,
    moon_me_to_pa_orientation, moon_me_to_pa_position, moon_me_to_pa_state,
    moon_pa_orientation_from_kernels, moon_pa_orientation_from_pck, moon_pa_to_me_matrix,
    moon_pa_to_me_orientation, moon_pa_to_me_position, moon_pa_to_me_state, MoonFrameSeries,
    MOON_MEAN_RADIUS_KM, MOON_ME_DE421_FRAME_ID, MOON_ME_DE440_ME421_FRAME_ID,
    MOON_PA_DE421_FRAME_ID, MOON_PA_DE440_FRAME_ID, NAIF_MOON_ID,
};
pub use pck::{
    parse_daf_pck, BinaryPck, BinaryPckKernels, DafPck, PckError, PckSegmentDescriptor,
    PckTransform,
};
pub use surface::{
    body_fixed_to_planetocentric, body_fixed_to_planetographic, observe_from_body_surface,
    planetocentric_surface_to_body_fixed, planetocentric_to_body_fixed,
    planetographic_to_body_fixed, sub_observer_point_on_body, surface_illumination_angles,
    BodyEllipsoid, BodyObserveError, BodyObserveOptions, BodySurfaceLookAngle,
    BodySurfaceObservation, BodySurfaceObserver, BodyTarget, IlluminationAngles, LocalEnuBasis,
    PlanetocentricPosition, PlanetographicPosition, PositiveLongitudeSense, SubPointMethod,
    SubPointResult,
};

use crate::astro::body_frames::spice_math::{mtxv, mxv, state_transform_6x6, xf2rav, Mat3, Mat6};

/// Identifies a specific body-fixed reference frame.
///
/// Separate from Earth's [`crate::frame::ItrfPositionM`] and
/// [`crate::frame_catalog::TerrestrialFrame`] types so Earth-fixed and
/// planetary/lunar body-fixed coordinates cannot be confused at call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BodyFixedFrame {
    /// IAU WGCCRE 2015 body-fixed frame (`IAU_<BODY>`) for a named body.
    Iau(IauBody),
    /// Lunar Principal-Axis (PA) frame for a JPL DE ephemeris series.
    MoonPa(MoonFrameSeries),
    /// Lunar Mean-Earth/Polar-Axis (ME) frame for a JPL DE ephemeris series.
    MoonMe(MoonFrameSeries),
    /// Binary PCK body-fixed frame identified by its NAIF frame/class ID and
    /// center body NAIF ID (for example `frame_id = 31008, body_id = 301` for
    /// `MOON_PA_DE440`).
    PckFrame {
        /// NAIF binary PCK frame/class identifier.
        frame_id: i32,
        /// NAIF center body identifier.
        body_id: i32,
    },
}

impl BodyFixedFrame {
    /// NAIF integer identifier of the body at the center of this frame.
    #[inline]
    pub fn center_body_id(self) -> i32 {
        match self {
            BodyFixedFrame::Iau(body) => body.naif_id(),
            BodyFixedFrame::MoonPa(_) | BodyFixedFrame::MoonMe(_) => NAIF_MOON_ID,
            BodyFixedFrame::PckFrame { body_id, .. } => body_id,
        }
    }
}

/// Errors returned by body-fixed frame models and transformations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum BodyFrameError {
    /// A caller-supplied scalar or vector input was non-finite or outside its domain.
    #[error("invalid body-frame input {field}: {reason}")]
    InvalidInput {
        /// Offending field or parameter name.
        field: &'static str,
        /// Human-readable reason for rejection.
        reason: &'static str,
    },
    /// The requested NAIF body identifier has no built-in IAU model.
    #[error("unknown NAIF body id {naif_id} for IAU orientation model")]
    UnknownBody {
        /// Unrecognized NAIF body identifier.
        naif_id: i32,
    },
    /// A body-fixed vector's frame did not match the frame of the transform or target.
    #[error("body-fixed frame mismatch: expected {expected:?}, got {actual:?}")]
    FrameMismatch {
        /// Frame required by the operation.
        expected: BodyFixedFrame,
        /// Frame carried by the supplied value.
        actual: BodyFixedFrame,
    },
    /// A body-centered inertial vector's origin body did not match the transform's body.
    #[error("body center mismatch: expected NAIF body {expected}, got {actual}")]
    CenterMismatch {
        /// NAIF body ID required by the operation.
        expected: i32,
        /// NAIF body ID carried by the supplied value.
        actual: i32,
    },
    /// A geometric operation had a degenerate input (e.g. a zero vector or
    /// coincident observer and target).
    #[error("degenerate body-frame geometry: {reason}")]
    DegenerateGeometry {
        /// Human-readable reason for the degeneracy.
        reason: &'static str,
    },
    /// An intermediate or output value was not finite.
    #[error("non-finite body-frame result")]
    NonFinite,
}

fn validate_finite_vec3(v: [f64; 3], field: &'static str) -> Result<[f64; 3], BodyFrameError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(v)
    } else {
        Err(BodyFrameError::InvalidInput {
            field,
            reason: "must be finite",
        })
    }
}

/// A Cartesian position in a specific body-fixed reference frame, in kilometres.
///
/// Carrying [`BodyFixedFrame`] alongside `[x, y, z]` keeps non-Earth body-fixed
/// positions type-distinct from Earth's [`crate::frame::ItrfPositionM`] and
/// catches accidental mixing between bodies or frame realizations at runtime.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodyFixedPositionKm {
    /// Body-fixed reference frame in which `position_km` is expressed.
    pub frame: BodyFixedFrame,
    /// Cartesian `[x, y, z]` position in kilometres.
    pub position_km: [f64; 3],
}

impl BodyFixedPositionKm {
    /// Construct a validated body-fixed position in kilometres.
    pub fn new(frame: BodyFixedFrame, position_km: [f64; 3]) -> Result<Self, BodyFrameError> {
        let position_km = validate_finite_vec3(position_km, "position_km")?;
        Ok(Self { frame, position_km })
    }
}

/// A Cartesian position and velocity in a specific body-fixed frame, in km and km/s.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodyFixedStateKm {
    /// Body-fixed reference frame in which this state is expressed.
    pub frame: BodyFixedFrame,
    /// Cartesian `[x, y, z]` position in kilometres.
    pub position_km: [f64; 3],
    /// Cartesian `[vx, vy, vz]` velocity in kilometres per second (rotating-frame derivative).
    pub velocity_km_s: [f64; 3],
}

impl BodyFixedStateKm {
    /// Construct a validated body-fixed Cartesian state.
    pub fn new(
        frame: BodyFixedFrame,
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
    ) -> Result<Self, BodyFrameError> {
        let position_km = validate_finite_vec3(position_km, "position_km")?;
        let velocity_km_s = validate_finite_vec3(velocity_km_s, "velocity_km_s")?;
        Ok(Self {
            frame,
            position_km,
            velocity_km_s,
        })
    }
}

/// A Cartesian position in ICRF/J2000 centered on a specific body, in kilometres.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodyInertialPositionKm {
    /// NAIF integer ID of the body at the coordinate origin (e.g. `301` for Moon).
    pub center_body_id: i32,
    /// ICRF/J2000 `[x, y, z]` position relative to `center_body_id`, in kilometres.
    pub position_km: [f64; 3],
}

impl BodyInertialPositionKm {
    /// Construct a validated body-centered ICRF/J2000 position in kilometres.
    pub fn new(center_body_id: i32, position_km: [f64; 3]) -> Result<Self, BodyFrameError> {
        let position_km = validate_finite_vec3(position_km, "position_km")?;
        Ok(Self {
            center_body_id,
            position_km,
        })
    }
}

/// A Cartesian state in ICRF/J2000 centered on a specific body, in km and km/s.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodyInertialStateKm {
    /// NAIF integer ID of the body at the coordinate origin.
    pub center_body_id: i32,
    /// ICRF/J2000 `[x, y, z]` position relative to `center_body_id`, in kilometres.
    pub position_km: [f64; 3],
    /// ICRF/J2000 `[vx, vy, vz]` velocity relative to `center_body_id`, in km/s.
    pub velocity_km_s: [f64; 3],
}

impl BodyInertialStateKm {
    /// Construct a validated body-centered ICRF/J2000 state.
    pub fn new(
        center_body_id: i32,
        position_km: [f64; 3],
        velocity_km_s: [f64; 3],
    ) -> Result<Self, BodyFrameError> {
        let position_km = validate_finite_vec3(position_km, "position_km")?;
        let velocity_km_s = validate_finite_vec3(velocity_km_s, "velocity_km_s")?;
        Ok(Self {
            center_body_id,
            position_km,
            velocity_km_s,
        })
    }
}

/// Instantaneous orientation of a body-fixed frame relative to ICRF/J2000 at a
/// TDB epoch, carrying both the rotation matrix and its time derivative.
///
/// The rotation convention matches SPICE `TIPBOD`/`TISBOD`/`PXFORM`/`SXFORM`:
/// for a body-centered vector `r_icrf` and velocity `v_icrf`,
///
/// ```text
/// r_fixed = R * r_icrf
/// v_fixed = (dR/dt) * r_icrf + R * v_icrf
/// ```
///
/// where `R = rotation_icrf_to_fixed` and `dR/dt = rotation_rate_icrf_to_fixed`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodyOrientation {
    /// Body-fixed reference frame defined by this orientation.
    pub frame: BodyFixedFrame,
    /// Evaluation epoch, TDB seconds past J2000.
    pub et_tdb_s: f64,
    /// 3x3 orthogonal rotation matrix mapping ICRF/J2000 vectors to `frame`.
    pub rotation_icrf_to_fixed: Mat3,
    /// Time derivative `dR/dt` of `rotation_icrf_to_fixed` in `s^-1`.
    pub rotation_rate_icrf_to_fixed: Mat3,
}

impl BodyOrientation {
    /// Full 6x6 SPICE-layout state transformation matrix `[[R, 0], [dR/dt, R]]`
    /// mapping `[r_icrf; v_icrf]` to `[r_fixed; v_fixed]`.
    pub fn state_transform_6x6(&self) -> Mat6 {
        state_transform_6x6(
            &self.rotation_icrf_to_fixed,
            &self.rotation_rate_icrf_to_fixed,
        )
    }

    /// Angular velocity vector (rad/s) of `self.frame` relative to ICRF/J2000,
    /// expressed in ICRF/J2000, matching CSPICE `XF2RAV`.
    pub fn angular_velocity_icrf_rad_s(&self) -> [f64; 3] {
        xf2rav(
            &self.rotation_icrf_to_fixed,
            &self.rotation_rate_icrf_to_fixed,
        )
    }

    /// Angular velocity vector (rad/s) of `self.frame` relative to ICRF/J2000,
    /// expressed in `self.frame`.
    pub fn angular_velocity_fixed_rad_s(&self) -> [f64; 3] {
        mxv(
            &self.rotation_icrf_to_fixed,
            self.angular_velocity_icrf_rad_s(),
        )
    }

    /// Transform a body-centered ICRF/J2000 position into `self.frame`.
    ///
    /// Returns [`BodyFrameError::CenterMismatch`] if `position.center_body_id`
    /// does not match `self.frame.center_body_id()`.
    pub fn icrf_to_body_fixed_position(
        &self,
        position: BodyInertialPositionKm,
    ) -> Result<BodyFixedPositionKm, BodyFrameError> {
        let expected = self.frame.center_body_id();
        if position.center_body_id != expected {
            return Err(BodyFrameError::CenterMismatch {
                expected,
                actual: position.center_body_id,
            });
        }
        validate_finite_vec3(position.position_km, "position_km")?;
        let out = mxv(&self.rotation_icrf_to_fixed, position.position_km);
        if !out.iter().all(|x| x.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
        Ok(BodyFixedPositionKm {
            frame: self.frame,
            position_km: out,
        })
    }

    /// Transform a body-fixed position in `self.frame` into body-centered ICRF/J2000.
    ///
    /// Returns [`BodyFrameError::FrameMismatch`] if `position.frame != self.frame`.
    pub fn body_fixed_to_icrf_position(
        &self,
        position: BodyFixedPositionKm,
    ) -> Result<BodyInertialPositionKm, BodyFrameError> {
        if position.frame != self.frame {
            return Err(BodyFrameError::FrameMismatch {
                expected: self.frame,
                actual: position.frame,
            });
        }
        validate_finite_vec3(position.position_km, "position_km")?;
        let out = mtxv(&self.rotation_icrf_to_fixed, position.position_km);
        if !out.iter().all(|x| x.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
        Ok(BodyInertialPositionKm {
            center_body_id: self.frame.center_body_id(),
            position_km: out,
        })
    }

    /// Transform a body-centered ICRF/J2000 state into `self.frame`.
    pub fn icrf_to_body_fixed_state(
        &self,
        state: BodyInertialStateKm,
    ) -> Result<BodyFixedStateKm, BodyFrameError> {
        let expected = self.frame.center_body_id();
        if state.center_body_id != expected {
            return Err(BodyFrameError::CenterMismatch {
                expected,
                actual: state.center_body_id,
            });
        }
        validate_finite_vec3(state.position_km, "position_km")?;
        validate_finite_vec3(state.velocity_km_s, "velocity_km_s")?;
        let r = mxv(&self.rotation_icrf_to_fixed, state.position_km);
        let dr = mxv(&self.rotation_rate_icrf_to_fixed, state.position_km);
        let rv = mxv(&self.rotation_icrf_to_fixed, state.velocity_km_s);
        let v = [dr[0] + rv[0], dr[1] + rv[1], dr[2] + rv[2]];
        if !r.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
        Ok(BodyFixedStateKm {
            frame: self.frame,
            position_km: r,
            velocity_km_s: v,
        })
    }

    /// Transform a body-fixed state in `self.frame` into body-centered ICRF/J2000.
    pub fn body_fixed_to_icrf_state(
        &self,
        state: BodyFixedStateKm,
    ) -> Result<BodyInertialStateKm, BodyFrameError> {
        if state.frame != self.frame {
            return Err(BodyFrameError::FrameMismatch {
                expected: self.frame,
                actual: state.frame,
            });
        }
        validate_finite_vec3(state.position_km, "position_km")?;
        validate_finite_vec3(state.velocity_km_s, "velocity_km_s")?;
        let r = mtxv(&self.rotation_icrf_to_fixed, state.position_km);
        let dr = mtxv(&self.rotation_rate_icrf_to_fixed, state.position_km);
        let rv = mtxv(&self.rotation_icrf_to_fixed, state.velocity_km_s);
        let v = [dr[0] + rv[0], dr[1] + rv[1], dr[2] + rv[2]];
        if !r.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
        Ok(BodyInertialStateKm {
            center_body_id: self.frame.center_body_id(),
            position_km: r,
            velocity_km_s: v,
        })
    }
}
