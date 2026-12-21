//! Body-fixed coordinates, triaxial ellipsoid geometry, surface observers, and
//! topocentric target observations.
//!
//! This module implements surface geometry and observations on spheres, oblate
//! spheroids, and general triaxial ellipsoids for any [`BodyFixedFrame`], kept
//! type-distinct from Earth's WGS84 / ITRF types
//! ([`crate::frame::Wgs84Geodetic`], [`crate::frame::ItrfPositionM`],
//! [`crate::astro::frames::transforms::GeodeticStationKm`]).
//!
//! ## Conventions
//!
//! - **Planetocentric coordinates** ([`PlanetocentricPosition`]) use positive-east
//!   longitude, geocentric/planetocentric latitude, and radial distance from the
//!   body center, matching SPICELIB `LATREC`, `RECLAT`, and `SRFREC`.
//! - **Planetographic coordinates** ([`PlanetographicPosition`]) use the surface
//!   outward normal (`lat` is the angle from the equatorial plane to the outward
//!   normal; `alt` is the signed distance along the outward normal) and a
//!   body-dependent [`PositiveLongitudeSense`] (positive-east for Sun, Moon,
//!   Earth, and retrograde rotators; positive-west for prograde rotators),
//!   matching SPICELIB `PGRREC` and `RECPGR` on biaxial ellipsoids and extending
//!   via the exact Gauss map to triaxial ellipsoids (`a != b`).
//! - **Surface look angles** ([`BodySurfaceObserver`], [`BodySurfaceLookAngle`])
//!   measure azimuth clockwise from local north on `[0, 360)` degrees and
//!   elevation positive above the local horizon (tangent plane to the reference
//!   ellipsoid at the sub-observer point) on `[-90, 90]` degrees, matching
//!   SPICELIB `AZLCPO` with `azccw = false, elplsz = true`.
//! - **Light time, deflection, and aberration** ([`observe_from_body_surface`])
//!   follow the definitions in [`crate::astro::bodies::observe()`]: iterative
//!   retarded-time solution with constant-velocity light-cone fallback, solar
//!   gravitational light deflection (physically valid outside the deflecting
//!   body, evaluating the cutoff formula inside it without physical meaning),
//!   and special-relativistic Lorentz stellar aberration using the observer's
//!   composed solar-system-barycentric velocity `v_body + (dR/dt)^T * r_site`
//!   from a proper [`BodyOrientation`] rotation matrix and its rate. Observer
//!   speeds must satisfy `4 |v|^2 < c^2` (`|v| < c / 2`); speeds at or above
//!   `c / 2` return [`BodyObserveError::ObserverSpeedExceedsLimit`].
//!
//! # Example: Sun elevation at Apollo 11 Tranquility Base
//!
//! Computes the apparent azimuth, elevation, and light time of the Sun as seen
//! from Apollo 11's landing site (`0.67416° N, 23.47315° E`) at Eagle
//! touchdown (`1969-07-20 20:17:40 UTC`, `ET = -960_910_900.3 s TDB`), when
//! the Sun stood `10.70°` above the eastern lunar horizon.
//!
//! ```
//! use sidereon_core::astro::body_frames::{
//!     iau_orientation, observe_from_body_surface, BodyEllipsoid, BodyObserveOptions,
//!     BodySurfaceObserver, BodyTarget, IauBody, PlanetographicPosition, PositiveLongitudeSense,
//! };
//!
//! // Apollo 11 Tranquility Base (0.67416 deg N, 23.47315 deg E) on the Moon.
//! let moon_ellipsoid = BodyEllipsoid::from_iau_body(IauBody::Moon);
//! let site = PlanetographicPosition::from_degrees(
//!     23.47315,
//!     0.67416,
//!     0.0,
//!     PositiveLongitudeSense::for_iau_body(IauBody::Moon),
//! )?;
//! let observer = BodySurfaceObserver::from_planetographic(
//!     IauBody::Moon.frame(),
//!     moon_ellipsoid,
//!     site,
//! )?;
//!
//! // Lunar orientation at Apollo 11 touchdown (1969-07-20 20:17:40 UTC).
//! let et_tdb_s = -960_910_900.3;
//! let orientation = iau_orientation(IauBody::Moon, et_tdb_s)?;
//!
//! // DE440 solar-system-barycentric ICRF/J2000 states of the Moon and Sun at touchdown.
//! let target = BodyTarget::DirectBarycentricStates {
//!     observer_body_position_km: [72_446_925.453, -122_657_079.996, -53_207_726.861],
//!     observer_body_velocity_km_s: [25.931286, 12.025027, 5.122916],
//!     target_position_km: [671_989.003, 132_317.495, 47_411.294],
//!     target_velocity_km_s: [-0.000876, 0.008888, 0.003830],
//!     sun_position_km: Some([671_989.003, 132_317.495, 47_411.294]),
//! };
//!
//! let obs = observe_from_body_surface(
//!     &observer,
//!     &orientation,
//!     target,
//!     BodyObserveOptions::default(),
//! )?;
//! assert!((obs.look_angle.azimuth_deg - 88.805).abs() < 0.01);
//! assert!((obs.look_angle.elevation_deg - 10.702).abs() < 0.01);
//! assert!((obs.light_time_s - 506.59).abs() < 0.1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::astro::body_frames::iau::IauBody;
use crate::astro::body_frames::spice_math::{
    brcktd, cspice_dpr, cspice_pi, cspice_twopi, latrec, mxv, recazl_cw_up, reclat, scaled_atan2,
    scaled_cross, scaled_dot, scaled_mxv, scaled_norm_2, scaled_norm_3, scaled_recazl_cw_up,
    scaled_reclat, scaled_twovec_up_north, scaled_vhat_f64, scaled_vhat_s, scaled_vsep,
    spicelib_range_ok, twovec_up_north, vdist, vdot, vhat, vnorm, vperp, vsep, Mat3, ScaledF64,
};
use crate::astro::body_frames::{
    BodyFixedFrame, BodyFixedPositionKm, BodyFixedStateKm, BodyFrameError, BodyOrientation,
};
use crate::astro::constants::astro::{AU_KM, AU_M};
use crate::astro::constants::physics::SPEED_OF_LIGHT_M_S;
use crate::astro::constants::time::SECONDS_PER_DAY;
use crate::astro::constants::units::M_PER_KM;
use crate::astro::spk::{Spk, SpkError, SpkKernels};
use crate::validate;

const NAIF_SSB: i32 = 0;
const NAIF_J2000: i32 = 1;
const NAIF_SUN: i32 = 10;

const C_KM_S: f64 = SPEED_OF_LIGHT_M_S / M_PER_KM;
const C_HALF_KM_S: f64 = C_KM_S * 0.5;
const C_AU_DAY: f64 = SPEED_OF_LIGHT_M_S * SECONDS_PER_DAY / AU_M;
const FAST_PATH_AGREEMENT_REL_TOL: f64 = 1.0e-12;
const LIGHT_TIME_TOLERANCE_DAYS: f64 = 1.0e-12;
const LIGHT_TIME_TOLERANCE_S: f64 = LIGHT_TIME_TOLERANCE_DAYS * SECONDS_PER_DAY;
const LIGHT_TIME_ITERATIONS: usize = 10;
const SOLAR_GM_M3_S2: f64 = 1.327_124_400_179_87e20;
const DEFLECTION_COLLINEAR_CUTOFF: f64 = 0.999_999_999_99;
const NEARPT_BISECTION_TOL: f64 = 1.0e-16;
const NEARPT_MAX_ITER: usize = 2048;

/// Reference triaxial ellipsoid for a solar-system body, in kilometres.
///
/// Semi-axis `a_km` lies along body-fixed `+X` (the prime meridian), `b_km`
/// along `+Y`, and `c_km` along `+Z` (the north pole of rotation). Spheres
/// have `a_km == b_km == c_km`, and oblate spheroids have `a_km == b_km > c_km`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodyEllipsoid {
    /// Semi-axis along body-fixed `+X` (prime meridian), in kilometres.
    pub a_km: f64,
    /// Semi-axis along body-fixed `+Y` (`90°` east of prime meridian), in kilometres.
    pub b_km: f64,
    /// Semi-axis along body-fixed `+Z` (north pole of rotation), in kilometres.
    pub c_km: f64,
}

impl BodyEllipsoid {
    /// Construct a general triaxial ellipsoid with positive finite semi-axes.
    pub fn triaxial(a_km: f64, b_km: f64, c_km: f64) -> Result<Self, BodyFrameError> {
        validate_positive_finite(a_km, "a_km")?;
        validate_positive_finite(b_km, "b_km")?;
        validate_positive_finite(c_km, "c_km")?;
        Ok(Self { a_km, b_km, c_km })
    }

    /// Construct a spherical reference body with `a = b = c = radius_km`.
    pub fn sphere(radius_km: f64) -> Result<Self, BodyFrameError> {
        validate_positive_finite(radius_km, "radius_km")?;
        Ok(Self {
            a_km: radius_km,
            b_km: radius_km,
            c_km: radius_km,
        })
    }

    /// Construct a biaxial (oblate or prolate) ellipsoid with `a = b = equatorial_radius_km`
    /// and `c = polar_radius_km`.
    pub fn oblate(equatorial_radius_km: f64, polar_radius_km: f64) -> Result<Self, BodyFrameError> {
        validate_positive_finite(equatorial_radius_km, "equatorial_radius_km")?;
        validate_positive_finite(polar_radius_km, "polar_radius_km")?;
        Ok(Self {
            a_km: equatorial_radius_km,
            b_km: equatorial_radius_km,
            c_km: polar_radius_km,
        })
    }

    /// Construct a biaxial ellipsoid from equatorial radius and flattening `f`,
    /// setting `c_km = equatorial_radius_km - flattening * equatorial_radius_km`
    /// in the exact arithmetic order of SPICELIB `GEOREC` and `RECGEO`.
    pub fn from_flattening(
        equatorial_radius_km: f64,
        flattening: f64,
    ) -> Result<Self, BodyFrameError> {
        validate_positive_finite(equatorial_radius_km, "equatorial_radius_km")?;
        if !flattening.is_finite() || flattening >= 1.0 {
            return Err(BodyFrameError::InvalidInput {
                field: "flattening",
                reason: "must be finite and strictly less than 1.0",
            });
        }
        let prod = flattening * equatorial_radius_km;
        let c_fast = equatorial_radius_km - prod;
        let c_km = if spicelib_range_ok(
            None,
            &[equatorial_radius_km, flattening, c_fast],
            &[(flattening != 0.0, prod), (true, c_fast)],
        ) {
            c_fast
        } else {
            let a_s = ScaledF64::from_f64(equatorial_radius_km);
            a_s.sub(ScaledF64::from_f64(flattening).mul(a_s)).to_f64()
        };
        validate_positive_finite(c_km, "c_km")?;
        Ok(Self {
            a_km: equatorial_radius_km,
            b_km: equatorial_radius_km,
            c_km,
        })
    }

    /// Construct the reference ellipsoid for an [`IauBody`] from `pck00011.tpc` radii.
    #[inline]
    pub fn from_iau_body(body: IauBody) -> Self {
        let [a_km, b_km, c_km] = body.radii_km();
        Self { a_km, b_km, c_km }
    }

    /// Semi-axes `[a_km, b_km, c_km]` as an array.
    #[inline]
    pub const fn radii_km(self) -> [f64; 3] {
        [self.a_km, self.b_km, self.c_km]
    }

    /// Whether the ellipsoid is biaxial (`a_km == b_km`).
    #[inline]
    pub fn is_biaxial(self) -> bool {
        self.a_km == self.b_km
    }

    /// Polar flattening `(a_km - c_km) / a_km`.
    #[inline]
    pub fn flattening(self) -> f64 {
        let diff = self.a_km - self.c_km;
        let f = diff / self.a_km;
        if spicelib_range_ok(None, &[self.a_km, self.c_km, diff], &[(diff != 0.0, f)])
            || !self.a_km.is_finite()
            || !self.c_km.is_finite()
            || self.a_km == 0.0
        {
            return f;
        }
        ScaledF64::from_f64(self.a_km)
            .sub(ScaledF64::from_f64(self.c_km))
            .div(ScaledF64::from_f64(self.a_km))
            .to_f64()
    }

    /// Outward unit surface normal at `surface_point_km` on this ellipsoid,
    /// matching SPICELIB `SURFNM` bit for bit.
    pub fn surface_normal(self, surface_point_km: [f64; 3]) -> Result<[f64; 3], BodyFrameError> {
        validate_ellipsoid(self)?;
        validate_vec3(surface_point_km, "surface_point_km")?;
        if surface_point_km == [0.0; 3] {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "surface normal is undefined at the origin",
            });
        }
        let n = surfnm_raw(self.a_km, self.b_km, self.c_km, surface_point_km);
        if n == [0.0; 3] || !n.iter().all(|x| x.is_finite()) {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "surface normal collapsed to zero or non-finite vector",
            });
        }
        Ok(n)
    }

    /// Nearest point on the ellipsoid surface and signed altitude (km) of
    /// `point_km`, matching SPICELIB `NEARPT` bit for bit.
    ///
    /// Positive altitude lies outside the ellipsoid; negative altitude lies inside.
    pub fn nearest_point(self, point_km: [f64; 3]) -> Result<([f64; 3], f64), BodyFrameError> {
        validate_ellipsoid(self)?;
        validate_vec3(point_km, "point_km")?;
        nearpt_raw(point_km, self.a_km, self.b_km, self.c_km)
    }

    /// Scale a non-zero body-fixed vector radially onto the ellipsoid surface,
    /// matching SPICELIB `EDPNT` bit for bit.
    pub fn surface_point_at_direction(
        self,
        direction_km: [f64; 3],
    ) -> Result<[f64; 3], BodyFrameError> {
        validate_ellipsoid(self)?;
        validate_vec3(direction_km, "direction_km")?;
        if direction_km == [0.0; 3] {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "cannot project the zero vector onto the ellipsoid",
            });
        }
        edpnt_raw(direction_km, self.a_km, self.b_km, self.c_km)
    }

    /// First intersection of a ray starting at `origin_km` in direction
    /// `direction_km` with the ellipsoid surface, matching SPICELIB `SURFPT`
    /// bit for bit. Returns `Ok(None)` if the ray misses the ellipsoid.
    pub fn surface_intercept(
        self,
        origin_km: [f64; 3],
        direction_km: [f64; 3],
    ) -> Result<Option<[f64; 3]>, BodyFrameError> {
        validate_ellipsoid(self)?;
        validate_vec3(origin_km, "origin_km")?;
        validate_vec3(direction_km, "direction_km")?;
        if direction_km == [0.0; 3] {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "ray direction must be non-zero",
            });
        }
        surfpt_raw(origin_km, direction_km, self.a_km, self.b_km, self.c_km)
    }
}

/// Direction in which planetographic longitude increases.
///
/// Under IAU WGCCRE / SPICE conventions:
/// - Sun, Moon, and Earth always use [`PositiveLongitudeSense::East`].
/// - Retrograde rotators (`dW/dt < 0`, such as Venus, Uranus, and Triton) use
///   [`PositiveLongitudeSense::East`].
/// - Prograde rotators (`dW/dt > 0`, such as Mercury, Mars, Jupiter, Saturn,
///   Neptune, and Pluto) use [`PositiveLongitudeSense::West`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PositiveLongitudeSense {
    /// Longitude increases eastward (counterclockwise viewed from above north pole).
    East,
    /// Longitude increases westward (clockwise viewed from above north pole).
    West,
}

impl PositiveLongitudeSense {
    /// Standard IAU / SPICE planetographic positive-longitude sense for `body`,
    /// matching SPICELIB `RECPGR` / `PGRREC` / `PLNSNS` on `pck00011.tpc`.
    #[inline]
    pub fn for_iau_body(body: IauBody) -> Self {
        match body {
            IauBody::Sun | IauBody::Moon | IauBody::Earth => PositiveLongitudeSense::East,
            other if other.is_retrograde() => PositiveLongitudeSense::East,
            _ => PositiveLongitudeSense::West,
        }
    }

    /// Sign factor mapping planetographic longitude to positive-east longitude
    /// (`+1.0` for [`East`](Self::East), `-1.0` for [`West`](Self::West)).
    #[inline]
    pub const fn sign(self) -> f64 {
        match self {
            PositiveLongitudeSense::East => 1.0,
            PositiveLongitudeSense::West => -1.0,
        }
    }
}

/// Planetocentric (latitudinal) coordinates in a body-fixed frame.
///
/// Uses positive-east longitude, latitude measured from the body's equatorial
/// plane to the radial position vector, and radial distance from the body's
/// center of mass. Matches SPICELIB `LATREC` / `RECLAT`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlanetocentricPosition {
    /// Positive-east longitude in radians (`(-pi, pi]` when produced by
    /// [`body_fixed_to_planetocentric`]).
    pub longitude_east_rad: f64,
    /// Planetocentric latitude in radians on `[-pi/2, pi/2]`.
    pub latitude_rad: f64,
    /// Radial distance from the body center in kilometres (`>= 0`).
    pub radius_km: f64,
}

impl PlanetocentricPosition {
    /// Construct validated planetocentric coordinates from radians and kilometres.
    pub fn from_radians(
        longitude_east_rad: f64,
        latitude_rad: f64,
        radius_km: f64,
    ) -> Result<Self, BodyFrameError> {
        validate::finite(longitude_east_rad, "longitude_east_rad").map_err(non_finite)?;
        validate_latitude_rad(latitude_rad, "latitude_rad")?;
        if !radius_km.is_finite() || radius_km < 0.0 {
            return Err(BodyFrameError::InvalidInput {
                field: "radius_km",
                reason: "must be finite and non-negative",
            });
        }
        Ok(Self {
            longitude_east_rad,
            latitude_rad,
            radius_km,
        })
    }

    /// Construct validated planetocentric coordinates from degrees and kilometres.
    pub fn from_degrees(
        longitude_east_deg: f64,
        latitude_deg: f64,
        radius_km: f64,
    ) -> Result<Self, BodyFrameError> {
        validate::finite(longitude_east_deg, "longitude_east_deg").map_err(non_finite)?;
        if !latitude_deg.is_finite() || !(-90.0..=90.0).contains(&latitude_deg) {
            return Err(BodyFrameError::InvalidInput {
                field: "latitude_deg",
                reason: "must be finite and within [-90, 90]",
            });
        }
        Self::from_radians(
            longitude_east_deg.to_radians(),
            latitude_deg.to_radians(),
            radius_km,
        )
    }

    /// Positive-east longitude in degrees.
    #[inline]
    pub fn longitude_east_deg(self) -> f64 {
        self.longitude_east_rad.to_degrees()
    }

    /// Planetocentric latitude in degrees.
    #[inline]
    pub fn latitude_deg(self) -> f64 {
        self.latitude_rad.to_degrees()
    }
}

/// Convert planetocentric coordinates to a tagged body-fixed Cartesian position,
/// matching SPICELIB `LATREC` bit for bit.
pub fn planetocentric_to_body_fixed(
    frame: BodyFixedFrame,
    coords: PlanetocentricPosition,
) -> Result<BodyFixedPositionKm, BodyFrameError> {
    validate::finite(coords.longitude_east_rad, "longitude_east_rad").map_err(non_finite)?;
    validate_latitude_rad(coords.latitude_rad, "latitude_rad")?;
    if !coords.radius_km.is_finite() || coords.radius_km < 0.0 {
        return Err(BodyFrameError::InvalidInput {
            field: "radius_km",
            reason: "must be finite and non-negative",
        });
    }
    let rect = latrec(
        coords.radius_km,
        coords.longitude_east_rad,
        coords.latitude_rad,
    );
    BodyFixedPositionKm::new(frame, rect)
}

/// Convert a tagged body-fixed Cartesian position to planetocentric coordinates,
/// matching SPICELIB `RECLAT` bit for bit.
pub fn body_fixed_to_planetocentric(
    position: BodyFixedPositionKm,
) -> Result<PlanetocentricPosition, BodyFrameError> {
    validate_vec3(position.position_km, "position_km")?;
    let (radius_km, longitude_east_rad, latitude_rad) = reclat(position.position_km);
    if !radius_km.is_finite() || !longitude_east_rad.is_finite() || !latitude_rad.is_finite() {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(PlanetocentricPosition {
        longitude_east_rad,
        latitude_rad,
        radius_km,
    })
}

/// Convert planetocentric `(longitude_east_rad, latitude_rad)` on the surface
/// of `ellipsoid` to a tagged body-fixed Cartesian position, matching SPICELIB
/// `SRFREC` bit for bit.
pub fn planetocentric_surface_to_body_fixed(
    frame: BodyFixedFrame,
    ellipsoid: BodyEllipsoid,
    longitude_east_rad: f64,
    latitude_rad: f64,
) -> Result<BodyFixedPositionKm, BodyFrameError> {
    validate_ellipsoid(ellipsoid)?;
    validate::finite(longitude_east_rad, "longitude_east_rad").map_err(non_finite)?;
    validate_latitude_rad(latitude_rad, "latitude_rad")?;
    let unit = latrec(1.0, longitude_east_rad, latitude_rad);
    let rect = edpnt_raw(unit, ellipsoid.a_km, ellipsoid.b_km, ellipsoid.c_km)?;
    BodyFixedPositionKm::new(frame, rect)
}

/// Planetographic coordinates on a spherical, biaxial, or triaxial body.
///
/// Distinct from Earth's [`crate::frame::Wgs84Geodetic`]: planetographic
/// coordinates carry an explicit [`PositiveLongitudeSense`] and are converted
/// relative to an explicit [`BodyEllipsoid`] and [`BodyFixedFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PlanetographicPosition {
    /// Planetographic longitude in radians (`[0, 2*pi]` when produced by
    /// [`body_fixed_to_planetographic`]).
    pub longitude_rad: f64,
    /// Planetographic latitude (angle of outward surface normal from equator)
    /// in radians on `[-pi/2, pi/2]`.
    pub latitude_rad: f64,
    /// Signed altitude above the reference ellipsoid along the outward surface
    /// normal, in kilometres.
    pub altitude_km: f64,
    /// Positive longitude direction (east or west).
    pub longitude_sense: PositiveLongitudeSense,
}

impl PlanetographicPosition {
    /// Construct validated planetographic coordinates from radians and kilometres.
    pub fn from_radians(
        longitude_rad: f64,
        latitude_rad: f64,
        altitude_km: f64,
        longitude_sense: PositiveLongitudeSense,
    ) -> Result<Self, BodyFrameError> {
        validate::finite(longitude_rad, "longitude_rad").map_err(non_finite)?;
        validate_latitude_rad(latitude_rad, "latitude_rad")?;
        validate::finite(altitude_km, "altitude_km").map_err(non_finite)?;
        Ok(Self {
            longitude_rad,
            latitude_rad,
            altitude_km,
            longitude_sense,
        })
    }

    /// Construct validated planetographic coordinates from degrees and kilometres.
    pub fn from_degrees(
        longitude_deg: f64,
        latitude_deg: f64,
        altitude_km: f64,
        longitude_sense: PositiveLongitudeSense,
    ) -> Result<Self, BodyFrameError> {
        validate::finite(longitude_deg, "longitude_deg").map_err(non_finite)?;
        if !latitude_deg.is_finite() || !(-90.0..=90.0).contains(&latitude_deg) {
            return Err(BodyFrameError::InvalidInput {
                field: "latitude_deg",
                reason: "must be finite and within [-90, 90]",
            });
        }
        validate::finite(altitude_km, "altitude_km").map_err(non_finite)?;
        Ok(Self {
            longitude_rad: longitude_deg.to_radians(),
            latitude_rad: latitude_deg.to_radians(),
            altitude_km,
            longitude_sense,
        })
    }

    /// Planetographic longitude in degrees.
    #[inline]
    pub fn longitude_deg(self) -> f64 {
        self.longitude_rad.to_degrees()
    }

    /// Planetographic latitude in degrees.
    #[inline]
    pub fn latitude_deg(self) -> f64 {
        self.latitude_rad.to_degrees()
    }
}

/// Convert planetographic coordinates on `ellipsoid` to a tagged body-fixed
/// Cartesian position.
///
/// For spheres and biaxial ellipsoids (`a_km == b_km`), this follows SPICELIB
/// `PGRREC` / `GEOREC` bit for bit. For general triaxial ellipsoids
/// (`a_km != b_km`), it places the base point at the unique surface point whose
/// outward unit normal has planetographic `(longitude, latitude)` (the Gauss
/// map) and offsets by `altitude_km` along that outward normal.
pub fn planetographic_to_body_fixed(
    frame: BodyFixedFrame,
    ellipsoid: BodyEllipsoid,
    coords: PlanetographicPosition,
) -> Result<BodyFixedPositionKm, BodyFrameError> {
    validate_ellipsoid(ellipsoid)?;
    validate::finite(coords.longitude_rad, "longitude_rad").map_err(non_finite)?;
    validate_latitude_rad(coords.latitude_rad, "latitude_rad")?;
    validate::finite(coords.altitude_km, "altitude_km").map_err(non_finite)?;

    let geolon = coords.longitude_sense.sign() * coords.longitude_rad;
    let cphi = libm::cos(coords.latitude_rad);
    let sphi = libm::sin(coords.latitude_rad);
    let clmbda = libm::cos(geolon);
    let slmbda = libm::sin(geolon);
    let a = ellipsoid.a_km;
    let b = ellipsoid.b_km;
    let c = ellipsoid.c_km;
    let nx = cphi * clmbda;
    let ny = cphi * slmbda;
    let nz = sphi;

    let (base_fast, base_ok) = if a == b {
        // Exact SPICELIB `GEOREC` sequence.
        let a_cphi = a * cphi;
        let c_sphi = c * sphi;
        let big = a_cphi.abs().max(c_sphi.abs());
        let x = a_cphi / big;
        let y = c_sphi / big;
        let x2 = x * x;
        let y2 = y * y;
        let denom = big * (x2 + y2).sqrt();
        let scale = 1.0 / denom;
        let sa = scale * a;
        let saa = sa * a;
        let saac = saa * clmbda;
        let saas = saa * slmbda;
        let sc = scale * c;
        let scc = sc * c;
        let fast = [saac * cphi, saas * cphi, scc * sphi];
        let ok = spicelib_range_ok(
            Some([a, b, c]),
            &[cphi, sphi, clmbda, slmbda, coords.altitude_km],
            &[
                (cphi != 0.0, a_cphi),
                (sphi != 0.0, c_sphi),
                (true, big),
                (cphi != 0.0, x),
                (sphi != 0.0, y),
                (cphi != 0.0, x2),
                (sphi != 0.0, y2),
                (true, denom),
                (true, scale),
                (true, sa),
                (true, saa),
                (clmbda != 0.0, saac),
                (slmbda != 0.0, saas),
                (true, sc),
                (true, scc),
                (cphi != 0.0 && clmbda != 0.0, fast[0]),
                (cphi != 0.0 && slmbda != 0.0, fast[1]),
                (sphi != 0.0, fast[2]),
            ],
        );
        (fast, ok)
    } else {
        // Exact Gauss-map surface point for triaxial ellipsoid (a, b, c).
        let ax = a * nx;
        let by = b * ny;
        let cz = c * nz;
        let big = ax.abs().max(by.abs()).max(cz.abs());
        let sx = ax / big;
        let sy = by / big;
        let sz = cz / big;
        let sx2 = sx * sx;
        let sy2 = sy * sy;
        let sz2 = sz * sz;
        let denom = big * (sx2 + sy2 + sz2).sqrt();
        let scale = 1.0 / denom;
        let sa = scale * a;
        let saa = sa * a;
        let sb = scale * b;
        let sbb = sb * b;
        let sc = scale * c;
        let scc = sc * c;
        let fast = [saa * nx, sbb * ny, scc * nz];
        let ok = spicelib_range_ok(
            Some([a, b, c]),
            &[cphi, sphi, clmbda, slmbda, coords.altitude_km],
            &[
                (cphi != 0.0 && clmbda != 0.0, nx),
                (cphi != 0.0 && slmbda != 0.0, ny),
                (nx != 0.0, ax),
                (ny != 0.0, by),
                (nz != 0.0, cz),
                (true, big),
                (nx != 0.0, sx),
                (ny != 0.0, sy),
                (nz != 0.0, sz),
                (nx != 0.0, sx2),
                (ny != 0.0, sy2),
                (nz != 0.0, sz2),
                (true, denom),
                (true, scale),
                (true, sa),
                (true, saa),
                (true, sb),
                (true, sbb),
                (true, sc),
                (true, scc),
                (nx != 0.0, fast[0]),
                (ny != 0.0, fast[1]),
                (nz != 0.0, fast[2]),
            ],
        );
        (fast, ok)
    };

    if base_ok {
        let normal = ellipsoid.surface_normal(base_fast)?;
        let alt_n = [
            coords.altitude_km * normal[0],
            coords.altitude_km * normal[1],
            coords.altitude_km * normal[2],
        ];
        let rect = [
            base_fast[0] + alt_n[0],
            base_fast[1] + alt_n[1],
            base_fast[2] + alt_n[2],
        ];
        if spicelib_range_ok(
            Some([a, b, c]),
            &[normal[0], normal[1], normal[2], rect[0], rect[1], rect[2]],
            &[
                (coords.altitude_km != 0.0 && normal[0] != 0.0, alt_n[0]),
                (coords.altitude_km != 0.0 && normal[1] != 0.0, alt_n[1]),
                (coords.altitude_km != 0.0 && normal[2] != 0.0, alt_n[2]),
            ],
        ) {
            return Ok(BodyFixedPositionKm {
                frame,
                position_km: rect,
            });
        }
    }

    let cphi_s = ScaledF64::from_f64(cphi);
    let sphi_s = ScaledF64::from_f64(sphi);
    let clmbda_s = ScaledF64::from_f64(clmbda);
    let slmbda_s = ScaledF64::from_f64(slmbda);
    let n_s = [cphi_s.mul(clmbda_s), cphi_s.mul(slmbda_s), sphi_s];
    let base_s = if a == b {
        let u_xy = ScaledF64::from_f64(a).mul(cphi_s);
        let u_z = ScaledF64::from_f64(c).mul(sphi_s);
        let norm = scaled_norm_2(u_xy, u_z);
        let rho = ScaledF64::from_f64(a).mul(u_xy.div(norm).clamp_unit());
        let z = ScaledF64::from_f64(c).mul(u_z.div(norm).clamp_unit());
        [rho.mul(clmbda_s), rho.mul(slmbda_s), z]
    } else {
        let a_s = ScaledF64::from_f64(a);
        let b_s = ScaledF64::from_f64(b);
        let c_s = ScaledF64::from_f64(c);
        let ux = a_s.mul(n_s[0]);
        let uy = b_s.mul(n_s[1]);
        let uz = c_s.mul(n_s[2]);
        let norm = scaled_norm_3([ux, uy, uz]);
        [
            a_s.mul(ux.div(norm).clamp_unit()),
            b_s.mul(uy.div(norm).clamp_unit()),
            c_s.mul(uz.div(norm).clamp_unit()),
        ]
    };
    let alt_s = ScaledF64::from_f64(coords.altitude_km);
    let rect = [
        base_s[0].add(alt_s.mul(n_s[0])).to_f64(),
        base_s[1].add(alt_s.mul(n_s[1])).to_f64(),
        base_s[2].add(alt_s.mul(n_s[2])).to_f64(),
    ];
    if !rect.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(BodyFixedPositionKm {
        frame,
        position_km: rect,
    })
}

/// Convert a tagged body-fixed Cartesian position to planetographic coordinates
/// on `ellipsoid`.
///
/// For spheres and biaxial ellipsoids (`a_km == b_km`), this follows SPICELIB
/// `RECPGR` / `RECGEO` bit for bit. For general triaxial ellipsoids
/// (`a_km != b_km`), it computes the nearest point (`NEARPT`) and outward unit
/// normal (`SURFNM`) and derives both latitude and longitude from the outward
/// normal so `planetographic_to_body_fixed` and `body_fixed_to_planetographic`
/// are exact inverses.
pub fn body_fixed_to_planetographic(
    position: BodyFixedPositionKm,
    ellipsoid: BodyEllipsoid,
    longitude_sense: PositiveLongitudeSense,
) -> Result<PlanetographicPosition, BodyFrameError> {
    validate_ellipsoid(ellipsoid)?;
    validate_vec3(position.position_km, "position_km")?;

    let a = ellipsoid.a_km;
    let b = ellipsoid.b_km;
    let c = ellipsoid.c_km;
    let near = nearpt_with_normal_raw(position.position_km, a, b, c)?;
    let altitude_km = near.altitude;
    let (mut geolon, latitude_rad) = match near.normal_s {
        Some(n_s) => {
            let (_, lon, lat) = scaled_reclat(n_s);
            (lon, lat)
        }
        None => {
            let normal = near
                .normal
                .unwrap_or_else(|| surfnm_raw(a, b, c, near.point));
            let (_, lon, lat) = reclat(normal);
            (lon, lat)
        }
    };

    if a == b {
        // Exact SPICELIB `RECGEO` longitude tie-breaker for biaxial ellipsoids.
        geolon = if position.position_km[0] == 0.0 && position.position_km[1] == 0.0 {
            0.0
        } else if spicelib_range_ok(
            None,
            &[position.position_km[0], position.position_km[1]],
            &[],
        ) {
            libm::atan2(position.position_km[1], position.position_km[0])
        } else {
            scaled_atan2(
                ScaledF64::from_f64(position.position_km[1]),
                ScaledF64::from_f64(position.position_km[0]),
            )
        };
    }

    let twopi = cspice_twopi();
    let mut longitude_rad = longitude_sense.sign() * geolon;
    if longitude_rad < 0.0 {
        longitude_rad += twopi;
    }
    longitude_rad = brcktd(longitude_rad, 0.0, twopi);

    if !longitude_rad.is_finite() || !latitude_rad.is_finite() || !altitude_km.is_finite() {
        return Err(BodyFrameError::NonFinite);
    }

    Ok(PlanetographicPosition {
        longitude_rad,
        latitude_rad,
        altitude_km,
        longitude_sense,
    })
}

/// Local East-North-Up (ENU) orthonormal basis at a surface observer site,
/// expressed in the observer's [`BodyFixedFrame`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LocalEnuBasis {
    /// Unit local East vector in the body-fixed frame.
    pub east: [f64; 3],
    /// Unit local North vector in the body-fixed frame.
    pub north: [f64; 3],
    /// Unit local Up (outward ellipsoid normal) vector in the body-fixed frame.
    pub up: [f64; 3],
}

/// Topocentric look angle from a [`BodySurfaceObserver`] to a target.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodySurfaceLookAngle {
    /// Azimuth in degrees clockwise from local north on `[0, 360)`.
    pub azimuth_deg: f64,
    /// Elevation in degrees positive above the local horizon on `[-90, 90]`.
    pub elevation_deg: f64,
    /// Slant range from the observer to the target in kilometres.
    pub range_km: f64,
    /// Azimuth in radians clockwise from local north on `[0, 2*pi)`.
    pub azimuth_rad: f64,
    /// Elevation in radians positive above the local horizon on `[-pi/2, pi/2]`.
    pub elevation_rad: f64,
    /// Observer-to-target vector in local `[east, north, up]` coordinates, in km.
    pub topocentric_enu_km: [f64; 3],
}

/// An observer located on or above the surface of a solar-system body.
///
/// Kept type-distinct from Earth's
/// [`crate::astro::frames::transforms::GeodeticStationKm`]: carries an explicit
/// [`BodyFixedFrame`] and [`BodyEllipsoid`] so an Earth station cannot be passed
/// to lunar or planetary observation routines, and vice versa.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodySurfaceObserver {
    /// Body-fixed reference frame of the observer's site coordinates.
    pub frame: BodyFixedFrame,
    /// Reference ellipsoid used to define local Up (horizon) and North.
    pub ellipsoid: BodyEllipsoid,
    /// Observer's Cartesian `[x, y, z]` position in `frame`, in kilometres.
    pub position_km: [f64; 3],
}

impl BodySurfaceObserver {
    /// Construct a surface observer from a tagged body-fixed Cartesian position.
    pub fn from_body_fixed(
        position: BodyFixedPositionKm,
        ellipsoid: BodyEllipsoid,
    ) -> Result<Self, BodyFrameError> {
        validate_ellipsoid(ellipsoid)?;
        validate_vec3(position.position_km, "position_km")?;
        Ok(Self {
            frame: position.frame,
            ellipsoid,
            position_km: position.position_km,
        })
    }

    /// Construct a surface observer from planetographic coordinates on `ellipsoid`.
    pub fn from_planetographic(
        frame: BodyFixedFrame,
        ellipsoid: BodyEllipsoid,
        coords: PlanetographicPosition,
    ) -> Result<Self, BodyFrameError> {
        let pos = planetographic_to_body_fixed(frame, ellipsoid, coords)?;
        Ok(Self {
            frame,
            ellipsoid,
            position_km: pos.position_km,
        })
    }

    /// Construct a surface observer from planetocentric coordinates.
    pub fn from_planetocentric(
        frame: BodyFixedFrame,
        ellipsoid: BodyEllipsoid,
        coords: PlanetocentricPosition,
    ) -> Result<Self, BodyFrameError> {
        validate_ellipsoid(ellipsoid)?;
        let pos = planetocentric_to_body_fixed(frame, coords)?;
        Ok(Self {
            frame,
            ellipsoid,
            position_km: pos.position_km,
        })
    }

    /// Tagged body-fixed position of this observer.
    #[inline]
    pub const fn position(&self) -> BodyFixedPositionKm {
        BodyFixedPositionKm {
            frame: self.frame,
            position_km: self.position_km,
        }
    }

    /// Outward unit surface normal at the observer's sub-observer point on
    /// `self.ellipsoid`, matching SPICELIB `AZLCPO`.
    pub fn surface_normal(&self) -> Result<[f64; 3], BodyFrameError> {
        validate_ellipsoid(self.ellipsoid)?;
        validate_vec3(self.position_km, "position_km")?;
        if self.position_km == [0.0; 3] {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "surface normal is undefined at the body center",
            });
        }
        let near = nearpt_surface_point_and_normal_raw(
            self.position_km,
            self.ellipsoid.a_km,
            self.ellipsoid.b_km,
            self.ellipsoid.c_km,
        )?;
        match near.normal {
            Some(normal) => Ok(normal),
            None => self.ellipsoid.surface_normal(near.point),
        }
    }

    /// Rotation matrix from `self.frame` to the local North-West-Up topocentric
    /// frame (`+X = North`, `+Y = West`, `+Z = Up`), matching SPICELIB `AZLCPO`.
    fn body_fixed_to_nwu_matrix(&self) -> Result<Mat3, BodyFrameError> {
        validate_ellipsoid(self.ellipsoid)?;
        validate_vec3(self.position_km, "position_km")?;
        if self.position_km == [0.0; 3] {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "local topocentric frame is undefined at the body center",
            });
        }
        let near = nearpt_surface_point_and_normal_raw(
            self.position_km,
            self.ellipsoid.a_km,
            self.ellipsoid.b_km,
            self.ellipsoid.c_km,
        )?;
        let (nwu_opt, z_sign) = match near.normal_s {
            Some(n_s) => (scaled_twovec_up_north(n_s), n_s[2].m),
            None => {
                let normal = self.ellipsoid.surface_normal(near.point)?;
                (twovec_up_north(normal), normal[2])
            }
        };
        if let Some(nwu) = nwu_opt {
            Ok(nwu)
        } else if z_sign < 0.0 {
            // Exact SPICELIB `AZLCPO` polar convention (`Rx(pi)` at south pole).
            Ok([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        } else {
            // Exact SPICELIB `AZLCPO` polar convention (`ident` at north pole).
            Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        }
    }

    /// Local East-North-Up orthonormal basis at the observer's site.
    pub fn local_enu_basis(&self) -> Result<LocalEnuBasis, BodyFrameError> {
        let nwu = self.body_fixed_to_nwu_matrix()?;
        let north = nwu[0];
        let east = [-nwu[1][0], -nwu[1][1], -nwu[1][2]];
        let up = nwu[2];
        Ok(LocalEnuBasis { east, north, up })
    }

    /// Compute geometric topocentric azimuth, elevation, and range to `target`
    /// expressed in the same [`BodyFixedFrame`].
    ///
    /// Rejects cross-frame or cross-body vectors with
    /// [`BodyFrameError::FrameMismatch`]. Matches SPICELIB `AZLCPO` (`NONE`).
    pub fn look_angle_from_body_fixed(
        &self,
        target: BodyFixedPositionKm,
    ) -> Result<BodySurfaceLookAngle, BodyFrameError> {
        if target.frame != self.frame {
            return Err(BodyFrameError::FrameMismatch {
                expected: self.frame,
                actual: target.frame,
            });
        }
        validate_vec3(target.position_km, "position_km")?;
        validate_vec3(self.position_km, "position_km")?;
        let rel = [
            target.position_km[0] - self.position_km[0],
            target.position_km[1] - self.position_km[1],
            target.position_km[2] - self.position_km[2],
        ];
        if !rel.iter().all(|v| v.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
        self.look_angle_from_relative_body_fixed(rel)
    }

    /// Compute look angle from an observer-to-target vector already expressed
    /// in `self.frame`, in kilometres.
    fn look_angle_from_relative_body_fixed(
        &self,
        rel_fixed_km: [f64; 3],
    ) -> Result<BodySurfaceLookAngle, BodyFrameError> {
        validate_vec3(rel_fixed_km, "rel_fixed_km")?;
        if rel_fixed_km == [0.0; 3] {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "target coincides with observer",
            });
        }
        let nwu_mat = self.body_fixed_to_nwu_matrix()?;
        let mut nwu = [0.0; 3];
        let mut mxv_ok = spicelib_range_ok(None, &rel_fixed_km, &[]);
        for i in 0..3 {
            let p0 = nwu_mat[i][0] * rel_fixed_km[0];
            let p1 = nwu_mat[i][1] * rel_fixed_km[1];
            let p2 = nwu_mat[i][2] * rel_fixed_km[2];
            let s01 = p0 + p1;
            let sum = s01 + p2;
            nwu[i] = sum;
            if mxv_ok
                && !spicelib_range_ok(
                    None,
                    &[nwu_mat[i][0], nwu_mat[i][1], nwu_mat[i][2], s01, sum],
                    &[
                        (nwu_mat[i][0] != 0.0 && rel_fixed_km[0] != 0.0, p0),
                        (nwu_mat[i][1] != 0.0 && rel_fixed_km[1] != 0.0, p1),
                        (nwu_mat[i][2] != 0.0 && rel_fixed_km[2] != 0.0, p2),
                    ],
                )
            {
                mxv_ok = false;
            }
        }
        if mxv_ok {
            let (range_km, az_rad, el_rad) = recazl_cw_up(nwu);
            if spicelib_range_ok(None, &[nwu[0], nwu[1], nwu[2]], &[(true, range_km)]) {
                return Self::finish_look_angle(
                    range_km,
                    az_rad,
                    el_rad,
                    [-nwu[1], nwu[0], nwu[2]],
                );
            }
        }
        self.look_angle_from_relative_scaled(ScaledF64::from_vec3(rel_fixed_km))
    }

    fn look_angle_from_relative_scaled(
        &self,
        rel_fixed_s: [ScaledF64; 3],
    ) -> Result<BodySurfaceLookAngle, BodyFrameError> {
        if rel_fixed_s[0].m == 0.0 && rel_fixed_s[1].m == 0.0 && rel_fixed_s[2].m == 0.0 {
            return Err(BodyFrameError::DegenerateGeometry {
                reason: "target coincides with observer",
            });
        }
        let nwu_mat = self.body_fixed_to_nwu_matrix()?;
        let nwu_s = scaled_mxv(&nwu_mat, rel_fixed_s);
        let (range_s, az_rad, el_rad) = scaled_recazl_cw_up(nwu_s);
        Self::finish_look_angle(
            range_s.to_f64(),
            az_rad,
            el_rad,
            [
                nwu_s[1].neg().to_f64(),
                nwu_s[0].to_f64(),
                nwu_s[2].to_f64(),
            ],
        )
    }

    fn finish_look_angle(
        range_km: f64,
        mut azimuth_rad: f64,
        elevation_rad: f64,
        topocentric_enu_km: [f64; 3],
    ) -> Result<BodySurfaceLookAngle, BodyFrameError> {
        let twopi = cspice_twopi();
        if azimuth_rad >= twopi {
            azimuth_rad = 0.0;
        }
        let dpr = cspice_dpr();
        let mut azimuth_deg = azimuth_rad * dpr;
        if azimuth_deg >= 360.0 {
            azimuth_deg = 0.0;
        }
        let elevation_deg = elevation_rad * dpr;
        if !range_km.is_finite()
            || !azimuth_rad.is_finite()
            || !elevation_rad.is_finite()
            || !azimuth_deg.is_finite()
            || !elevation_deg.is_finite()
            || !topocentric_enu_km.iter().all(|x| x.is_finite())
        {
            return Err(BodyFrameError::NonFinite);
        }
        Ok(BodySurfaceLookAngle {
            azimuth_deg,
            elevation_deg,
            range_km,
            azimuth_rad,
            elevation_rad,
            topocentric_enu_km,
        })
    }
}

/// Method for defining the sub-observer point on a body's reference ellipsoid,
/// matching SPICELIB `SUBPNT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SubPointMethod {
    /// Closest point on the ellipsoid to the observer (`NEAR POINT/ELLIPSOID`).
    NearPoint,
    /// Intersection of the observer-to-body-center line with the ellipsoid
    /// (`INTERCEPT/ELLIPSOID`).
    Intercept,
}

/// Result of a sub-observer point computation on a reference ellipsoid.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SubPointResult {
    /// Sub-observer point on the ellipsoid surface in the body-fixed frame.
    pub surface_point: BodyFixedPositionKm,
    /// Vector from the observer to `surface_point` in the body-fixed frame, in
    /// kilometres (`srfvec = spoint - obspos` in SPICELIB `SUBPNT`).
    pub observer_to_surface_km: [f64; 3],
    /// Distance from the observer to `surface_point` in kilometres.
    pub range_km: f64,
    /// Signed height above the ellipsoid in kilometres (negative inside).
    pub altitude_km: f64,
    /// Outward unit surface normal at `surface_point` in the body-fixed frame.
    pub surface_normal: [f64; 3],
}

/// Compute the geometric sub-observer point on `ellipsoid` for an observer at
/// `observer_position`, matching SPICELIB `SUBPNT` (`NONE`) bit for bit.
pub fn sub_observer_point_on_body(
    ellipsoid: BodyEllipsoid,
    observer_position: BodyFixedPositionKm,
    method: SubPointMethod,
) -> Result<SubPointResult, BodyFrameError> {
    validate_ellipsoid(ellipsoid)?;
    validate_vec3(observer_position.position_km, "position_km")?;
    let obs = observer_position.position_km;

    let (spoint, altitude_km, normal_opt) = match method {
        SubPointMethod::NearPoint => {
            let near = nearpt_with_normal_raw(obs, ellipsoid.a_km, ellipsoid.b_km, ellipsoid.c_km)?;
            (near.point, near.altitude, near.normal)
        }
        SubPointMethod::Intercept => {
            if obs == [0.0; 3] {
                return Err(BodyFrameError::DegenerateGeometry {
                    reason: "intercept sub-point is undefined when observer is at body center",
                });
            }
            let dir = [-obs[0], -obs[1], -obs[2]];
            let hit =
                surfpt_with_normal_raw(obs, dir, ellipsoid.a_km, ellipsoid.b_km, ellipsoid.c_km)?
                    .ok_or(BodyFrameError::DegenerateGeometry {
                    reason: "ray from observer toward body center did not intersect ellipsoid",
                })?;
            let pt = hit.point;
            let obs_r = vnorm(obs);
            let pt_r = vnorm(pt);
            let alt_fast = obs_r - pt_r;
            let altitude_km = if spicelib_range_ok(
                None,
                &[obs[0], obs[1], obs[2], pt[0], pt[1], pt[2], alt_fast],
                &[(true, obs_r), (true, pt_r)],
            ) {
                alt_fast
            } else {
                scaled_norm_3(ScaledF64::from_vec3(obs))
                    .sub(scaled_norm_3(ScaledF64::from_vec3(pt)))
                    .to_f64()
            };
            (pt, altitude_km, hit.normal)
        }
    };

    let observer_to_surface_km = [spoint[0] - obs[0], spoint[1] - obs[1], spoint[2] - obs[2]];
    let range_km = vnorm(observer_to_surface_km);
    let surface_normal = match normal_opt {
        Some(normal) => normal,
        None => ellipsoid.surface_normal(spoint)?,
    };

    if !observer_to_surface_km.iter().all(|v| v.is_finite())
        || !range_km.is_finite()
        || !altitude_km.is_finite()
        || !surface_normal.iter().all(|v| v.is_finite())
    {
        return Err(BodyFrameError::NonFinite);
    }

    Ok(SubPointResult {
        surface_point: BodyFixedPositionKm::new(observer_position.frame, spoint)?,
        observer_to_surface_km,
        range_km,
        altitude_km,
        surface_normal,
    })
}

/// Surface illumination angles (phase, incidence, and emission) at a surface
/// point on a reference ellipsoid, matching SPICELIB `ILUMIN` / `ILLUMG`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct IlluminationAngles {
    /// Phase angle between surface-to-illuminator and surface-to-observer
    /// vectors, in radians on `[0, pi]`.
    pub phase_rad: f64,
    /// Incidence (solar zenith) angle between outward surface normal and
    /// surface-to-illuminator vector, in radians on `[0, pi]`.
    pub incidence_rad: f64,
    /// Emission angle between outward surface normal and surface-to-observer
    /// vector, in radians on `[0, pi]`.
    pub emission_rad: f64,
}

impl IlluminationAngles {
    /// Phase angle in degrees on `[0, 180]`.
    #[inline]
    pub fn phase_deg(self) -> f64 {
        self.phase_rad * cspice_dpr()
    }

    /// Incidence (solar zenith) angle in degrees on `[0, 180]`.
    #[inline]
    pub fn incidence_deg(self) -> f64 {
        self.incidence_rad * cspice_dpr()
    }

    /// Emission angle in degrees on `[0, 180]`.
    #[inline]
    pub fn emission_deg(self) -> f64 {
        self.emission_rad * cspice_dpr()
    }

    /// Illuminator elevation above the local tangent plane in degrees
    /// (`90 - incidence_deg`, positive when the illuminator is above the horizon).
    #[inline]
    pub fn illuminator_elevation_deg(self) -> f64 {
        90.0 - self.incidence_deg()
    }
}

/// Compute geometric surface illumination angles (phase, incidence, emission)
/// at `surface_point` on `ellipsoid`, matching SPICELIB `ILUMIN` (`NONE`) bit
/// for bit.
///
/// All three positions must share the exact same [`BodyFixedFrame`].
pub fn surface_illumination_angles(
    ellipsoid: BodyEllipsoid,
    surface_point: BodyFixedPositionKm,
    observer_position: BodyFixedPositionKm,
    illuminator_position: BodyFixedPositionKm,
) -> Result<IlluminationAngles, BodyFrameError> {
    validate_ellipsoid(ellipsoid)?;
    if observer_position.frame != surface_point.frame {
        return Err(BodyFrameError::FrameMismatch {
            expected: surface_point.frame,
            actual: observer_position.frame,
        });
    }
    if illuminator_position.frame != surface_point.frame {
        return Err(BodyFrameError::FrameMismatch {
            expected: surface_point.frame,
            actual: illuminator_position.frame,
        });
    }
    validate_vec3(surface_point.position_km, "surface_point")?;
    validate_vec3(observer_position.position_km, "observer_position")?;
    validate_vec3(illuminator_position.position_km, "illuminator_position")?;

    let spoint = surface_point.position_km;
    let obs = observer_position.position_km;
    let illum = illuminator_position.position_km;
    let normal = ellipsoid.surface_normal(spoint)?;
    if obs == spoint {
        return Err(BodyFrameError::DegenerateGeometry {
            reason: "observer coincides with surface point",
        });
    }
    if illum == spoint {
        return Err(BodyFrameError::DegenerateGeometry {
            reason: "illuminator coincides with surface point",
        });
    }

    let obs_vec = [obs[0] - spoint[0], obs[1] - spoint[1], obs[2] - spoint[2]];
    let illum_vec = [
        illum[0] - spoint[0],
        illum[1] - spoint[1],
        illum[2] - spoint[2],
    ];
    let obs_norm = vnorm(obs_vec);
    let illum_norm = vnorm(illum_vec);
    let (phase_rad, incidence_rad, emission_rad) = if spicelib_range_ok(
        Some(ellipsoid.radii_km()),
        &[
            spoint[0],
            spoint[1],
            spoint[2],
            obs_vec[0],
            obs_vec[1],
            obs_vec[2],
            illum_vec[0],
            illum_vec[1],
            illum_vec[2],
            normal[0],
            normal[1],
            normal[2],
        ],
        &[(true, obs_norm), (true, illum_norm)],
    ) {
        (
            vsep(illum_vec, obs_vec),
            vsep(normal, illum_vec),
            vsep(normal, obs_vec),
        )
    } else {
        let sp_s = ScaledF64::from_vec3(spoint);
        let obs_s = ScaledF64::from_vec3(obs);
        let illum_s = ScaledF64::from_vec3(illum);
        let obs_v = [
            obs_s[0].sub(sp_s[0]),
            obs_s[1].sub(sp_s[1]),
            obs_s[2].sub(sp_s[2]),
        ];
        let illum_v = [
            illum_s[0].sub(sp_s[0]),
            illum_s[1].sub(sp_s[1]),
            illum_s[2].sub(sp_s[2]),
        ];
        let norm_s = surfnm_scaled_s(ellipsoid.a_km, ellipsoid.b_km, ellipsoid.c_km, spoint);
        (
            scaled_vsep(illum_v, obs_v),
            scaled_vsep(norm_s, illum_v),
            scaled_vsep(norm_s, obs_v),
        )
    };
    if !phase_rad.is_finite() || !incidence_rad.is_finite() || !emission_rad.is_finite() {
        return Err(BodyFrameError::NonFinite);
    }

    Ok(IlluminationAngles {
        phase_rad,
        incidence_rad,
        emission_rad,
    })
}

/// Options controlling light time, solar deflection, and stellar aberration in
/// [`observe_from_body_surface`], matching [`crate::astro::bodies::observe::ObserveOptions`].
///
/// # Domain
///
/// - **Observer speed:** [`observe_from_body_surface`] requires the observer's
///   composed solar-system-barycentric speed `|v_body + (dR/dt)^T * r_site|` to
///   be strictly below half the speed of light (`4 |v|^2 < c^2`, i.e.
///   `< 149_896.229 km/s`), returning
///   [`BodyObserveError::ObserverSpeedExceedsLimit`] at and above that limit
///   regardless of which options are enabled.
/// - **Orientation:** the supplied [`BodyOrientation`] carries a proper
///   orthogonal rotation matrix `R` and its time derivative `dR/dt`, as
///   produced by this crate's orientation models and binary PCK readers.
/// - **Deflection:** when `deflection` is enabled, the physical model assumes
///   both the observer and the light path lie outside the deflecting body (the
///   Sun); inside the deflecting body or within the collinear cutoff, the
///   cutoff formula is evaluated without physical meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct BodyObserveOptions {
    /// Solve the iterative retarded-time (light-time) equation for the target
    /// position. Defaults to `true`.
    ///
    /// On SPK paths, iteration runs at least twice with convergence tolerance
    /// `min(1e-12 days, 1e-13 * lt)` (matching the constant-velocity paths).
    /// Constant-velocity targets require strictly subluminal target speed
    /// (`|v_target| < c`), returning [`BodyObserveError::NonFinite`] otherwise.
    pub light_time: bool,
    /// Apply solar gravitational light deflection as in
    /// [`crate::astro::bodies::observe()`]. Defaults to `true`.
    ///
    /// Physically valid when both the observer and the light path lie outside
    /// the deflecting body (the Sun). Inside the deflecting body or within the
    /// collinear cutoff (`|e_hat . p_hat| > 0.999_999_999_99`), the cutoff
    /// formula is evaluated without physical meaning.
    pub deflection: bool,
    /// Apply special-relativistic Lorentz stellar aberration using the
    /// observer's composed solar-system-barycentric velocity
    /// `v_body + (dR/dt)^T * r_site`. Defaults to `true`.
    ///
    /// Rotates the apparent arrival direction while preserving the Euclidean
    /// length of the apparent vector, so a stationary target yields the same
    /// apparent vector and look angles with or without light time (for a fixed
    /// deflecting-body position). Observer speeds at or above `c / 2` return
    /// [`BodyObserveError::ObserverSpeedExceedsLimit`].
    pub aberration: bool,
}

impl Default for BodyObserveOptions {
    fn default() -> Self {
        Self {
            light_time: true,
            deflection: true,
            aberration: true,
        }
    }
}

impl BodyObserveOptions {
    /// Pure geometric observation (no light time, no deflection, no aberration).
    pub const fn geometric() -> Self {
        Self {
            light_time: false,
            deflection: false,
            aberration: false,
        }
    }

    /// Astrometric observation (light time only; no deflection or aberration).
    pub const fn astrometric() -> Self {
        Self {
            light_time: true,
            deflection: false,
            aberration: false,
        }
    }

    /// Enable or disable iterative light-time correction.
    #[inline]
    pub const fn with_light_time(mut self, enabled: bool) -> Self {
        self.light_time = enabled;
        self
    }

    /// Enable or disable solar gravitational light deflection.
    #[inline]
    pub const fn with_deflection(mut self, enabled: bool) -> Self {
        self.deflection = enabled;
        self
    }

    /// Enable or disable special-relativistic stellar aberration.
    #[inline]
    pub const fn with_aberration(mut self, enabled: bool) -> Self {
        self.aberration = enabled;
        self
    }
}

/// Target specification for [`observe_from_body_surface`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum BodyTarget<'a> {
    /// Target body queried from a single SPK kernel by NAIF ID (relative to SSB
    /// in ICRF/J2000). The same kernel supplies the observer body's and Sun's
    /// barycentric states.
    Spk {
        /// SPK kernel covering the observer body, target body, and (when
        /// deflection is enabled) the Sun.
        kernel: &'a Spk,
        /// NAIF integer identifier of the target body (e.g. `10` for Sun, `399` for Earth).
        naif_id: i32,
    },
    /// Target body queried from a multi-kernel [`SpkKernels`] stack by NAIF ID.
    SpkKernels {
        /// Kernel stack covering the observer body, target body, and Sun.
        kernels: &'a SpkKernels,
        /// NAIF integer identifier of the target body.
        naif_id: i32,
    },
    /// Caller-supplied target SSB-centered ICRF/J2000 state extrapolated at
    /// constant velocity during light-time iteration, using `kernel` for the
    /// observer body and Sun.
    BarycentricState {
        /// SPK kernel supplying the observer body's and Sun's SSB states.
        kernel: &'a Spk,
        /// Target position at the observation epoch in SSB ICRF/J2000 km.
        position_km: [f64; 3],
        /// Target velocity in SSB ICRF/J2000 km/s (treated as constant over light time).
        velocity_km_s: [f64; 3],
    },
    /// Fully caller-supplied SSB-centered ICRF/J2000 states at the observation
    /// epoch (requires no SPK kernel).
    DirectBarycentricStates {
        /// Observer host body position at the observation epoch in SSB ICRF/J2000 km.
        observer_body_position_km: [f64; 3],
        /// Observer host body velocity at the observation epoch in SSB ICRF/J2000 km/s.
        observer_body_velocity_km_s: [f64; 3],
        /// Target position at the observation epoch in SSB ICRF/J2000 km.
        target_position_km: [f64; 3],
        /// Target velocity in SSB ICRF/J2000 km/s (treated as constant over light time).
        target_velocity_km_s: [f64; 3],
        /// Optional Sun position at the observation epoch in SSB ICRF/J2000 km
        /// for solar gravitational deflection.
        sun_position_km: Option<[f64; 3]>,
    },
}

/// Full result of [`observe_from_body_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct BodySurfaceObservation {
    /// Apparent (or geometric/astrometric) look angle and range in the
    /// observer's local topocentric frame.
    pub look_angle: BodySurfaceLookAngle,
    /// One-way light time in seconds (`0.0` when `options.light_time` is `false`).
    pub light_time_s: f64,
    /// Retarded (or geometric) observer-to-target vector in ICRF/J2000 before
    /// deflection and aberration, in kilometres.
    pub astrometric_icrf_km: [f64; 3],
    /// Final observer-to-target vector in ICRF/J2000 after any enabled
    /// deflection and aberration, in kilometres.
    pub apparent_icrf_km: [f64; 3],
    /// Final observer-to-target vector expressed in `observer.frame`, in km.
    pub apparent_body_fixed_km: [f64; 3],
}

/// Error returned by [`observe_from_body_surface`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum BodyObserveError {
    /// Body-frame validation or frame mismatch failed.
    #[error("body-frame error: {0}")]
    BodyFrame(#[from] BodyFrameError),
    /// SPK ephemeris evaluation failed.
    #[error("SPK ephemeris failed: {0}")]
    Spk(#[from] SpkError),
    /// The observer's composed solar-system-barycentric speed reached or
    /// exceeded the supported limit (`c / 2`, where `4 |v|^2 >= c^2`).
    #[error(
        "observer speed {speed_km_s} km/s reaches or exceeds the half-light-speed limit ({limit_km_s} km/s)"
    )]
    ObserverSpeedExceedsLimit {
        /// Composed barycentric speed `|v_body + (dR/dt)^T * r_site|` in km/s
        /// (`f64::INFINITY` if the speed exceeds `f64::MAX`).
        speed_km_s: f64,
        /// Exclusive upper speed limit `c / 2` in km/s (`149_896.229`).
        limit_km_s: f64,
    },
    /// An input or intermediate value was not finite (e.g. a non-finite
    /// orientation matrix or a constant-velocity target speed `>= c`).
    #[error("non-finite body-surface observation input or intermediate")]
    NonFinite,
    /// The observation geometry collapsed to a zero-length direction or had no
    /// valid light-cone solution.
    #[error("degenerate body-surface observation geometry")]
    DegenerateGeometry,
}

/// Observe `target` from `observer` at `orientation.et_tdb_s` with light time,
/// solar gravitational deflection, and special-relativistic stellar aberration
/// matching [`crate::astro::bodies::observe()`].
///
/// # Domain
///
/// - **Observer speed limit:** The observer's composed solar-system-barycentric
///   velocity `v = v_body + (dR/dt)^T * r_site` must satisfy `4 |v|^2 < c^2`
///   (`|v| < c / 2 = 149_896.229 km/s`). This is decided once in exact 128-bit
///   arithmetic on every [`BodyTarget`] path (`DirectBarycentricStates`,
///   `BarycentricState`, `Spk`, `SpkKernels`) and for every
///   [`BodyObserveOptions`] combination; speeds at or above `c / 2` return
///   [`BodyObserveError::ObserverSpeedExceedsLimit`].
/// - **Constant-velocity target speed:** When `options.light_time` is enabled
///   on [`BodyTarget::DirectBarycentricStates`] or
///   [`BodyTarget::BarycentricState`], the target speed must be strictly
///   subluminal (`|v_target| < c`), otherwise [`BodyObserveError::NonFinite`]
///   is returned.
/// - **Orientation:** `orientation` must supply a proper orthogonal
///   ICRF-to-body-fixed rotation matrix `R` (`rotation_icrf_to_fixed`) and its
///   time derivative `dR/dt` (`rotation_rate_icrf_to_fixed`), as produced by
///   [`crate::astro::body_frames::iau_orientation`],
///   [`crate::astro::body_frames::BinaryPck::orientation`],
///   [`crate::astro::body_frames::moon_pa_orientation_from_pck`], and
///   [`crate::astro::body_frames::moon_me_orientation_from_pck`].
/// - **Deflection:** When `options.deflection` is enabled, the weak-field
///   general-relativistic formula assumes both the observer and the light path
///   lie outside the deflecting body (the Sun). Inside the deflecting body or
///   within the collinear cutoff (`|e_hat . p_hat| > 0.999_999_999_99`, or
///   zero observer/target distance to the Sun), the cutoff formula is
///   evaluated without physical meaning.
/// - **Aberration:** When `options.aberration` is enabled, special-relativistic
///   Lorentz aberration transforms the arrival direction of the incoming
///   (optionally deflected) vector while preserving its Euclidean length, so a
///   stationary target yields the same apparent vector and look angles with or
///   without light time (for a fixed deflecting-body position).
///
/// # Errors
///
/// - [`BodyObserveError::BodyFrame`] if `observer.frame != orientation.frame`
///   ([`BodyFrameError::FrameMismatch`]) or the observer's ellipsoid or
///   position is invalid.
/// - [`BodyObserveError::Spk`] if SPK ephemeris evaluation fails.
/// - [`BodyObserveError::ObserverSpeedExceedsLimit`] if the composed observer
///   speed reaches or exceeds `c / 2` (`4 |v|^2 >= c^2`).
/// - [`BodyObserveError::NonFinite`] if `orientation` or any input/output is
///   non-finite, or if a constant-velocity target with light time enabled has
///   speed `>= c`.
/// - [`BodyObserveError::DegenerateGeometry`] if the observer-to-target vector
///   collapses to zero or the light-time iteration cannot converge.
pub fn observe_from_body_surface(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    target: BodyTarget<'_>,
    options: BodyObserveOptions,
) -> Result<BodySurfaceObservation, BodyObserveError> {
    if observer.frame != orientation.frame {
        return Err(BodyObserveError::BodyFrame(BodyFrameError::FrameMismatch {
            expected: orientation.frame,
            actual: observer.frame,
        }));
    }
    if !orientation.et_tdb_s.is_finite()
        || !orientation
            .rotation_icrf_to_fixed
            .iter()
            .flatten()
            .all(|x| x.is_finite())
        || !orientation
            .rotation_rate_icrf_to_fixed
            .iter()
            .flatten()
            .all(|x| x.is_finite())
    {
        return Err(BodyObserveError::NonFinite);
    }
    validate_ellipsoid(observer.ellipsoid)?;
    validate_vec3(observer.position_km, "position_km")?;

    let body_id = observer.frame.center_body_id();
    let et = orientation.et_tdb_s;

    match target {
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km,
            observer_body_velocity_km_s,
            target_position_km,
            target_velocity_km_s,
            sun_position_km,
        } => {
            validate_obs_vec3(observer_body_position_km)?;
            validate_obs_vec3(observer_body_velocity_km_s)?;
            validate_obs_vec3(target_position_km)?;
            validate_obs_vec3(target_velocity_km_s)?;
            if let Some(sun_km) = sun_position_km {
                validate_obs_vec3(sun_km)?;
            }
            let obs_state_w = observer_state_wide(
                observer,
                orientation,
                observer_body_position_km,
                observer_body_velocity_km_s,
            );
            let obs_speed = validate_observer_speed_wide(obs_state_w.obs_vel)?;
            let target_vel_w = WideFloat::from_vec3(target_velocity_km_s);
            let target_speed = if options.light_time {
                Some(subluminal_target_speed_wide(target_vel_w)?)
            } else {
                None
            };
            if target_speed.is_none_or(|s| s.is_fast_beta) {
                if let Some(obs) = try_observe_direct_fast(
                    observer,
                    orientation,
                    &obs_state_w,
                    observer_body_position_km,
                    observer_body_velocity_km_s,
                    target_position_km,
                    target_velocity_km_s,
                    sun_position_km,
                    options,
                ) {
                    return Ok(obs);
                }
            }
            observe_const_vel_wide(
                observer,
                orientation,
                &obs_state_w,
                target_position_km,
                target_vel_w,
                target_speed,
                obs_speed,
                SunSource::Direct(sun_position_km),
                options,
            )
        }
        BodyTarget::BarycentricState {
            kernel,
            position_km,
            velocity_km_s,
        } => {
            validate_obs_vec3(position_km)?;
            validate_obs_vec3(velocity_km_s)?;
            let source = SpkSource::Single(kernel);
            let body_state = spk_barycentric_km(source, body_id, et)?;
            let obs_state_w =
                observer_state_wide(observer, orientation, body_state.0, body_state.1);
            let obs_speed = validate_observer_speed_wide(obs_state_w.obs_vel)?;
            let target_vel_w = WideFloat::from_vec3(velocity_km_s);
            let target_speed = if options.light_time {
                Some(subluminal_target_speed_wide(target_vel_w)?)
            } else {
                None
            };
            if target_speed.is_none_or(|s| s.is_fast_beta) {
                if let Some(obs) = try_observe_spk_bary_fast(
                    observer,
                    orientation,
                    &obs_state_w,
                    body_state,
                    target,
                    options,
                )? {
                    return Ok(obs);
                }
            }
            observe_const_vel_wide(
                observer,
                orientation,
                &obs_state_w,
                position_km,
                target_vel_w,
                target_speed,
                obs_speed,
                SunSource::Spk(source),
                options,
            )
        }
        BodyTarget::Spk { kernel, naif_id } => {
            let source = SpkSource::Single(kernel);
            let body_state = spk_barycentric_km(source, body_id, et)?;
            let obs_state_w =
                observer_state_wide(observer, orientation, body_state.0, body_state.1);
            let obs_speed = validate_observer_speed_wide(obs_state_w.obs_vel)?;
            if let Some(obs) = try_observe_spk_bary_fast(
                observer,
                orientation,
                &obs_state_w,
                body_state,
                target,
                options,
            )? {
                return Ok(obs);
            }
            observe_spk_wide(
                observer,
                orientation,
                &obs_state_w,
                source,
                naif_id,
                obs_speed,
                options,
            )
        }
        BodyTarget::SpkKernels { kernels, naif_id } => {
            let source = SpkSource::Kernels(kernels);
            let body_state = spk_barycentric_km(source, body_id, et)?;
            let obs_state_w =
                observer_state_wide(observer, orientation, body_state.0, body_state.1);
            let obs_speed = validate_observer_speed_wide(obs_state_w.obs_vel)?;
            if let Some(obs) = try_observe_spk_bary_fast(
                observer,
                orientation,
                &obs_state_w,
                body_state,
                target,
                options,
            )? {
                return Ok(obs);
            }
            observe_spk_wide(
                observer,
                orientation,
                &obs_state_w,
                source,
                naif_id,
                obs_speed,
                options,
            )
        }
    }
}

#[derive(Clone, Copy)]
enum SpkSource<'a> {
    Single(&'a Spk),
    Kernels(&'a SpkKernels),
}

#[derive(Clone, Copy)]
enum SunSource<'a> {
    Direct(Option<[f64; 3]>),
    Spk(SpkSource<'a>),
}

/// Validated observer speed quantities in 128-bit [`WideFloat`], guaranteed to
/// satisfy `4 |v|^2 < c^2` (`|v| < c / 2`).
#[derive(Clone, Copy)]
struct ObserverSpeed {
    speed: WideFloat,
    speed_sq: WideFloat,
    beta: WideFloat,
    gamma_inv: WideFloat,
}

/// Decides `4 |v|^2 < c^2` (`|v| < c / 2`) once from exact sorted
/// `(c / 2)^2 - |v|^2 > 0`, returning
/// [`BodyObserveError::ObserverSpeedExceedsLimit`] at and above `c / 2`.
fn validate_observer_speed_wide(v_km_s: [WideFloat; 3]) -> Result<ObserverSpeed, BodyObserveError> {
    let c_w = WideFloat::from_f64(C_KM_S);
    let c_half = c_w.half();
    let mut mags = [v_km_s[0].abs(), v_km_s[1].abs(), v_km_s[2].abs()];
    if mags[0].cmp_abs(mags[1]) == core::cmp::Ordering::Less {
        mags.swap(0, 1);
    }
    if mags[1].cmp_abs(mags[2]) == core::cmp::Ordering::Less {
        mags.swap(1, 2);
    }
    if mags[0].cmp_abs(mags[1]) == core::cmp::Ordering::Less {
        mags.swap(0, 1);
    }
    let [v0, v1, v2] = mags;
    if v0.is_zero() {
        return Ok(ObserverSpeed {
            speed: WideFloat::ZERO,
            speed_sq: WideFloat::ZERO,
            beta: WideFloat::ZERO,
            gamma_inv: WideFloat::ONE,
        });
    }
    let v0_sq = v0.mul(v0);
    let v1_sq = v1.mul(v1);
    let v2_sq = v2.mul(v2);
    let speed_sq = wide_sum3(v0_sq, v1_sq, v2_sq);
    let speed = if v1.is_zero() { v0 } else { speed_sq.sqrt() };
    let within_limit = if c_half.gt_pos(v0) {
        let d1 = c_half.sub(v0).mul(c_half.add(v0));
        if d1.gt_pos(v1_sq) {
            let d2 = d1.sub(v1_sq);
            d2.gt_pos(v2_sq)
        } else {
            false
        }
    } else {
        false
    };
    if !within_limit {
        return Err(BodyObserveError::ObserverSpeedExceedsLimit {
            speed_km_s: speed.to_f64().max(C_HALF_KM_S),
            limit_km_s: C_HALF_KM_S,
        });
    }
    let beta = speed.div(c_w);
    let c_sq = c_w.mul(c_w);
    let one_minus_beta_sq = WideFloat::ONE.sub(speed_sq.div(c_sq));
    let gamma_inv = one_minus_beta_sq.sqrt();
    Ok(ObserverSpeed {
        speed,
        speed_sq,
        beta,
        gamma_inv,
    })
}

/// Exact subluminal target speed classification in 128-bit [`WideFloat`],
/// computed once from `c^2 - |v|^2 > 0` for constant-velocity light time.
#[derive(Clone, Copy)]
struct TargetSubluminalSpeed {
    one_minus_beta_sq: WideFloat,
    is_fast_beta: bool,
}

/// Decides `|v_target| < c` once, directly from `c^2 - |v_target|^2 > 0`,
/// returning [`BodyObserveError::NonFinite`] for every speed `>= c`.
fn subluminal_target_speed_wide(
    v_km_s: [WideFloat; 3],
) -> Result<TargetSubluminalSpeed, BodyObserveError> {
    let c_w = WideFloat::from_f64(C_KM_S);
    let mut mags = [v_km_s[0].abs(), v_km_s[1].abs(), v_km_s[2].abs()];
    if mags[0].cmp_abs(mags[1]) == core::cmp::Ordering::Less {
        mags.swap(0, 1);
    }
    if mags[1].cmp_abs(mags[2]) == core::cmp::Ordering::Less {
        mags.swap(1, 2);
    }
    if mags[0].cmp_abs(mags[1]) == core::cmp::Ordering::Less {
        mags.swap(0, 1);
    }
    let [v0, v1, v2] = mags;
    if v0.is_zero() {
        return Ok(TargetSubluminalSpeed {
            one_minus_beta_sq: WideFloat::ONE,
            is_fast_beta: true,
        });
    }
    if !c_w.gt_pos(v0) {
        return Err(BodyObserveError::NonFinite);
    }
    // Sorted subtraction preserves the exact sign and >= 126 bits of c^2 - |v|^2
    // for every binary64 velocity vector:
    //   d1 = (c - v0) * (c + v0)
    //   d2 = d1 - v1^2
    //   c^2 - |v|^2 = d2 - v2^2
    let d1 = c_w.sub(v0).mul(c_w.add(v0));
    let v1_sq = v1.mul(v1);
    if !d1.gt_pos(v1_sq) {
        return Err(BodyObserveError::NonFinite);
    }
    let d2 = d1.sub(v1_sq);
    let v2_sq = v2.mul(v2);
    if !d2.gt_pos(v2_sq) {
        return Err(BodyObserveError::NonFinite);
    }
    let c_sq_minus_v_sq = d2.sub(v2_sq);
    let c_sq = c_w.mul(c_w);
    let speed_sq = wide_sum3(v0.mul(v0), v1_sq, v2_sq);
    let one_minus_beta_sq = c_sq_minus_v_sq.div(c_sq);
    let c_half = c_w.half();
    let is_fast_beta = c_half.mul(c_half).gt_pos(speed_sq);
    Ok(TargetSubluminalSpeed {
        one_minus_beta_sq,
        is_fast_beta,
    })
}

/// Returns `true` when binary64 vector `fast_v` agrees with exact 128-bit
/// `exact_v` within relative Euclidean norm bound `rel_tol`
/// (`||fast_v - exact_v|| <= rel_tol * ||exact_v||`), or when both are zero.
fn vec3_agrees_with_wide(fast_v: [f64; 3], exact_v: [WideFloat; 3], rel_tol: f64) -> bool {
    if !fast_v.iter().all(|x| x.is_finite()) {
        return false;
    }
    let exact_norm = wide_norm3(exact_v);
    if exact_norm.is_zero() {
        return fast_v == [0.0; 3];
    }
    let diff = [
        WideFloat::from_f64(fast_v[0]).sub(exact_v[0]),
        WideFloat::from_f64(fast_v[1]).sub(exact_v[1]),
        WideFloat::from_f64(fast_v[2]).sub(exact_v[2]),
    ];
    let diff_norm = wide_norm3(diff);
    let bound = exact_norm.mul(WideFloat::from_f64(rel_tol));
    diff_norm.cmp_abs(bound) != core::cmp::Ordering::Greater
}

/// Validates that the binary64 AU fast path agrees within
/// [`FAST_PATH_AGREEMENT_REL_TOL`] with the exact 128-bit quantities computed
/// for the observation:
/// 1. The composed observer velocity (`observer_vel_au_day` converted to km/s)
///    against `obs_state_w.obs_vel` when aberration is enabled.
/// 2. The astrometric observer-to-target offset (`astrometric_icrf_km`) against
///    `exact_offset_w`.
/// 3. The observer-minus-Sun offset (`obs_wrt_sun_au`) against exact
///    `body_pos + site_pos - sun` when solar deflection was applied.
/// 4. The length of the apparent vector `|apparent_au|` against `c * light_time`
///    before aberration when both light time and aberration are enabled.
#[allow(clippy::too_many_arguments)]
fn fast_path_agrees_with_exact(
    obs_state_w: &ObserverStateWide,
    observer_vel_au_day: [f64; 3],
    astrometric_icrf_km: [f64; 3],
    exact_offset_w: [WideFloat; 3],
    apparent_au: [f64; 3],
    light_time_days: f64,
    deflection_sun: Option<([f64; 3], [f64; 3])>,
    options: BodyObserveOptions,
) -> bool {
    if options.aberration {
        let km_s_per_au_day = AU_KM / SECONDS_PER_DAY;
        let fast_obs_vel_km_s = [
            observer_vel_au_day[0] * km_s_per_au_day,
            observer_vel_au_day[1] * km_s_per_au_day,
            observer_vel_au_day[2] * km_s_per_au_day,
        ];
        if !vec3_agrees_with_wide(
            fast_obs_vel_km_s,
            obs_state_w.obs_vel,
            FAST_PATH_AGREEMENT_REL_TOL,
        ) {
            return false;
        }
    }
    if !vec3_agrees_with_wide(
        astrometric_icrf_km,
        exact_offset_w,
        FAST_PATH_AGREEMENT_REL_TOL,
    ) {
        return false;
    }
    if let Some((obs_wrt_sun_au, sun_km)) = deflection_sun {
        let sun_w = WideFloat::from_vec3(sun_km);
        let obs_wrt_sun_w = core::array::from_fn(|i| {
            wide_sum3(
                obs_state_w.body_pos[i],
                obs_state_w.site_pos[i],
                sun_w[i].neg(),
            )
        });
        if !vec3_agrees_with_wide(
            au_to_km(obs_wrt_sun_au),
            obs_wrt_sun_w,
            FAST_PATH_AGREEMENT_REL_TOL,
        ) {
            return false;
        }
    }
    if options.aberration && options.light_time {
        let app_norm = vnorm(apparent_au);
        let lt_dist = light_time_days * C_AU_DAY;
        if !app_norm.is_finite()
            || !lt_dist.is_finite()
            || lt_dist <= 0.0
            || (app_norm - lt_dist).abs() > FAST_PATH_AGREEMENT_REL_TOL * lt_dist
        {
            return false;
        }
    }
    true
}

struct ObserverStateWide {
    body_pos: [WideFloat; 3],
    site_pos: [WideFloat; 3],
    obs_vel: [WideFloat; 3],
}

fn observer_state_wide(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    body_pos_km: [f64; 3],
    body_vel_km_s: [f64; 3],
) -> ObserverStateWide {
    let site_fixed = WideFloat::from_vec3(observer.position_km);
    let site_pos = wide_mtxv(&orientation.rotation_icrf_to_fixed, site_fixed);
    let body_pos = WideFloat::from_vec3(body_pos_km);
    let body_vel = WideFloat::from_vec3(body_vel_km_s);
    let rdot = &orientation.rotation_rate_icrf_to_fixed;
    let obs_vel = core::array::from_fn(|i| {
        wide_sum4(
            body_vel[i],
            WideFloat::from_f64(rdot[0][i]).mul(site_fixed[0]),
            WideFloat::from_f64(rdot[1][i]).mul(site_fixed[1]),
            WideFloat::from_f64(rdot[2][i]).mul(site_fixed[2]),
        )
    });
    ObserverStateWide {
        body_pos,
        site_pos,
        obs_vel,
    }
}

fn spk_barycentric_km(
    source: SpkSource<'_>,
    naif_id: i32,
    et: f64,
) -> Result<([f64; 3], [f64; 3]), BodyObserveError> {
    let state = match source {
        SpkSource::Single(spk) => spk.spk_state_in_frame(naif_id, NAIF_SSB, et, NAIF_J2000)?,
        SpkSource::Kernels(kernels) => {
            kernels.spk_state_in_frame(naif_id, NAIF_SSB, et, NAIF_J2000)?
        }
    };
    validate_obs_vec3(state.position_km)?;
    validate_obs_vec3(state.velocity_km_s)?;
    Ok((state.position_km, state.velocity_km_s))
}

#[inline]
fn km_to_au(v: [f64; 3]) -> [f64; 3] {
    [v[0] / AU_KM, v[1] / AU_KM, v[2] / AU_KM]
}

#[inline]
fn au_to_km(v: [f64; 3]) -> [f64; 3] {
    [v[0] * AU_KM, v[1] * AU_KM, v[2] * AU_KM]
}

#[inline]
fn km_s_to_au_day(v: [f64; 3]) -> [f64; 3] {
    let factor = SECONDS_PER_DAY / AU_KM;
    [v[0] * factor, v[1] * factor, v[2] * factor]
}

fn try_observe_spk_bary_fast(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    obs_state_w: &ObserverStateWide,
    body_state_km: ([f64; 3], [f64; 3]),
    target: BodyTarget<'_>,
    options: BodyObserveOptions,
) -> Result<Option<BodySurfaceObservation>, BodyObserveError> {
    let (body_pos_km, body_vel_km_s) = body_state_km;
    let body_pos_au = km_to_au(body_pos_km);
    let body_vel_au_day = km_s_to_au_day(body_vel_km_s);
    let site_fixed_au = km_to_au(observer.position_km);
    if !spicelib_range_ok(
        None,
        &[
            observer.position_km[0],
            observer.position_km[1],
            observer.position_km[2],
            body_pos_km[0],
            body_pos_km[1],
            body_pos_km[2],
            body_vel_km_s[0],
            body_vel_km_s[1],
            body_vel_km_s[2],
        ],
        &[
            (body_pos_km[0] != 0.0, body_pos_au[0]),
            (body_pos_km[1] != 0.0, body_pos_au[1]),
            (body_pos_km[2] != 0.0, body_pos_au[2]),
            (body_vel_km_s[0] != 0.0, body_vel_au_day[0]),
            (body_vel_km_s[1] != 0.0, body_vel_au_day[1]),
            (body_vel_km_s[2] != 0.0, body_vel_au_day[2]),
            (observer.position_km[0] != 0.0, site_fixed_au[0]),
            (observer.position_km[1] != 0.0, site_fixed_au[1]),
            (observer.position_km[2] != 0.0, site_fixed_au[2]),
        ],
    ) {
        return Ok(None);
    }

    let Ok(site_state) = BodyFixedStateKm::new(observer.frame, observer.position_km, [0.0; 3])
    else {
        return Ok(None);
    };
    let Ok(site_icrf) = orientation.body_fixed_to_icrf_state(site_state) else {
        return Ok(None);
    };
    let site_pos_au = km_to_au(site_icrf.position_km);
    let site_vel_au_day = km_s_to_au_day(site_icrf.velocity_km_s);
    if !spicelib_range_ok(
        None,
        &[
            site_icrf.position_km[0],
            site_icrf.position_km[1],
            site_icrf.position_km[2],
            site_icrf.velocity_km_s[0],
            site_icrf.velocity_km_s[1],
            site_icrf.velocity_km_s[2],
        ],
        &[
            (site_icrf.position_km[0] != 0.0, site_pos_au[0]),
            (site_icrf.position_km[1] != 0.0, site_pos_au[1]),
            (site_icrf.position_km[2] != 0.0, site_pos_au[2]),
            (site_icrf.velocity_km_s[0] != 0.0, site_vel_au_day[0]),
            (site_icrf.velocity_km_s[1] != 0.0, site_vel_au_day[1]),
            (site_icrf.velocity_km_s[2] != 0.0, site_vel_au_day[2]),
        ],
    ) {
        return Ok(None);
    }

    let observer_ssb_au = [
        body_pos_au[0] + site_pos_au[0],
        body_pos_au[1] + site_pos_au[1],
        body_pos_au[2] + site_pos_au[2],
    ];
    let observer_vel_au_day = [
        body_vel_au_day[0] + site_vel_au_day[0],
        body_vel_au_day[1] + site_vel_au_day[1],
        body_vel_au_day[2] + site_vel_au_day[2],
    ];
    let obs_ssb_km = [
        body_pos_km[0] + site_icrf.position_km[0],
        body_pos_km[1] + site_icrf.position_km[1],
        body_pos_km[2] + site_icrf.position_km[2],
    ];
    let obs_vel_km_s = [
        body_vel_km_s[0] + site_icrf.velocity_km_s[0],
        body_vel_km_s[1] + site_icrf.velocity_km_s[1],
        body_vel_km_s[2] + site_icrf.velocity_km_s[2],
    ];
    if !spicelib_range_ok(
        None,
        &[
            observer_ssb_au[0],
            observer_ssb_au[1],
            observer_ssb_au[2],
            observer_vel_au_day[0],
            observer_vel_au_day[1],
            observer_vel_au_day[2],
            obs_ssb_km[0],
            obs_ssb_km[1],
            obs_ssb_km[2],
            obs_vel_km_s[0],
            obs_vel_km_s[1],
            obs_vel_km_s[2],
        ],
        &[],
    ) {
        return Ok(None);
    }
    for i in 0..3 {
        if (obs_ssb_km[i] != 0.0 && !observer_ssb_au[i].is_normal())
            || (obs_vel_km_s[i] != 0.0 && !observer_vel_au_day[i].is_normal())
        {
            return Ok(None);
        }
    }

    let et = orientation.et_tdb_s;
    let sun_source = match target {
        BodyTarget::Spk { kernel, .. } | BodyTarget::BarycentricState { kernel, .. } => {
            SpkSource::Single(kernel)
        }
        BodyTarget::SpkKernels { kernels, .. } => SpkSource::Kernels(kernels),
        BodyTarget::DirectBarycentricStates { .. } => return Ok(None),
    };

    let (offset_au, light_time_days, exact_offset_w) = match target {
        BodyTarget::Spk { naif_id, .. } | BodyTarget::SpkKernels { naif_id, .. } => {
            let source = sun_source;
            if options.light_time {
                let mut days = 0.0;
                let mut solved = None;
                for iter in 0..LIGHT_TIME_ITERATIONS {
                    let t = et - days * SECONDS_PER_DAY;
                    if !t.is_finite() {
                        return Ok(None);
                    }
                    let pos_km = spk_barycentric_km(source, naif_id, t)?.0;
                    let pos_au = km_to_au(pos_km);
                    let offset = [
                        pos_au[0] - observer_ssb_au[0],
                        pos_au[1] - observer_ssb_au[1],
                        pos_au[2] - observer_ssb_au[2],
                    ];
                    let distance = vnorm(offset);
                    let next = distance / C_AU_DAY;
                    if !spicelib_range_ok(
                        None,
                        &[
                            pos_km[0], pos_km[1], pos_km[2], pos_au[0], pos_au[1], pos_au[2],
                            offset[0], offset[1], offset[2],
                        ],
                        &[
                            (pos_km[0] != 0.0, pos_au[0]),
                            (pos_km[1] != 0.0, pos_au[1]),
                            (pos_km[2] != 0.0, pos_au[2]),
                            (true, distance),
                            (true, next),
                        ],
                    ) {
                        return Ok(None);
                    }
                    let tol = LIGHT_TIME_TOLERANCE_DAYS.min(next * 1.0e-13);
                    if iter > 0 && (next - days).abs() < tol {
                        solved = Some((offset, next, pos_km));
                        break;
                    }
                    days = next;
                }
                let Some((offset, next, pos_km)) = solved else {
                    return Ok(None);
                };
                let exact_offset_w = core::array::from_fn(|i| {
                    wide_sum3(
                        WideFloat::from_f64(pos_km[i]),
                        obs_state_w.body_pos[i].neg(),
                        obs_state_w.site_pos[i].neg(),
                    )
                });
                (offset, next, exact_offset_w)
            } else {
                let pos_km = spk_barycentric_km(source, naif_id, et)?.0;
                let pos_au = km_to_au(pos_km);
                let offset = [
                    pos_au[0] - observer_ssb_au[0],
                    pos_au[1] - observer_ssb_au[1],
                    pos_au[2] - observer_ssb_au[2],
                ];
                let distance = vnorm(offset);
                if !spicelib_range_ok(
                    None,
                    &[
                        pos_km[0], pos_km[1], pos_km[2], pos_au[0], pos_au[1], pos_au[2],
                        offset[0], offset[1], offset[2],
                    ],
                    &[
                        (pos_km[0] != 0.0, pos_au[0]),
                        (pos_km[1] != 0.0, pos_au[1]),
                        (pos_km[2] != 0.0, pos_au[2]),
                        (true, distance),
                    ],
                ) {
                    return Ok(None);
                }
                let exact_offset_w = core::array::from_fn(|i| {
                    wide_sum3(
                        WideFloat::from_f64(pos_km[i]),
                        obs_state_w.body_pos[i].neg(),
                        obs_state_w.site_pos[i].neg(),
                    )
                });
                (offset, 0.0, exact_offset_w)
            }
        }
        BodyTarget::BarycentricState {
            position_km: target_position_km,
            velocity_km_s: target_velocity_km_s,
            ..
        } => {
            let target_pos_au = km_to_au(target_position_km);
            let target_vel_au_day = km_s_to_au_day(target_velocity_km_s);
            if !spicelib_range_ok(
                None,
                &[
                    target_position_km[0],
                    target_position_km[1],
                    target_position_km[2],
                    target_velocity_km_s[0],
                    target_velocity_km_s[1],
                    target_velocity_km_s[2],
                ],
                &[
                    (target_position_km[0] != 0.0, target_pos_au[0]),
                    (target_position_km[1] != 0.0, target_pos_au[1]),
                    (target_position_km[2] != 0.0, target_pos_au[2]),
                    (target_velocity_km_s[0] != 0.0, target_vel_au_day[0]),
                    (target_velocity_km_s[1] != 0.0, target_vel_au_day[1]),
                    (target_velocity_km_s[2] != 0.0, target_vel_au_day[2]),
                ],
            ) {
                return Ok(None);
            }
            if options.light_time {
                let mut days = 0.0;
                let mut solved = None;
                for iter in 0..LIGHT_TIME_ITERATIONS {
                    let dt = days * SECONDS_PER_DAY;
                    let disp = [
                        target_velocity_km_s[0] * dt,
                        target_velocity_km_s[1] * dt,
                        target_velocity_km_s[2] * dt,
                    ];
                    let prop_km = [
                        target_position_km[0] - disp[0],
                        target_position_km[1] - disp[1],
                        target_position_km[2] - disp[2],
                    ];
                    let pos_au = km_to_au(prop_km);
                    let offset = [
                        pos_au[0] - observer_ssb_au[0],
                        pos_au[1] - observer_ssb_au[1],
                        pos_au[2] - observer_ssb_au[2],
                    ];
                    let distance = vnorm(offset);
                    let next = distance / C_AU_DAY;
                    if !spicelib_range_ok(
                        None,
                        &[
                            prop_km[0], prop_km[1], prop_km[2], pos_au[0], pos_au[1], pos_au[2],
                            offset[0], offset[1], offset[2],
                        ],
                        &[
                            (days != 0.0, dt),
                            (target_velocity_km_s[0] != 0.0 && dt != 0.0, disp[0]),
                            (target_velocity_km_s[1] != 0.0 && dt != 0.0, disp[1]),
                            (target_velocity_km_s[2] != 0.0 && dt != 0.0, disp[2]),
                            (prop_km[0] != 0.0, pos_au[0]),
                            (prop_km[1] != 0.0, pos_au[1]),
                            (prop_km[2] != 0.0, pos_au[2]),
                            (true, distance),
                            (true, next),
                        ],
                    ) {
                        return Ok(None);
                    }
                    let tol = LIGHT_TIME_TOLERANCE_DAYS.min(next * 1.0e-13);
                    if iter > 0 && (next - days).abs() < tol {
                        solved = Some((offset, next, dt));
                        break;
                    }
                    days = next;
                }
                let Some((offset, next, solved_dt_s)) = solved else {
                    return Ok(None);
                };
                let dt_w = WideFloat::from_f64(solved_dt_s);
                let exact_offset_w = core::array::from_fn(|i| {
                    wide_sum4(
                        WideFloat::from_f64(target_position_km[i]),
                        WideFloat::from_f64(target_velocity_km_s[i]).mul(dt_w).neg(),
                        obs_state_w.body_pos[i].neg(),
                        obs_state_w.site_pos[i].neg(),
                    )
                });
                (offset, next, exact_offset_w)
            } else {
                let offset = [
                    target_pos_au[0] - observer_ssb_au[0],
                    target_pos_au[1] - observer_ssb_au[1],
                    target_pos_au[2] - observer_ssb_au[2],
                ];
                let distance = vnorm(offset);
                if !spicelib_range_ok(None, &offset, &[(true, distance)]) {
                    return Ok(None);
                }
                let exact_offset_w = core::array::from_fn(|i| {
                    wide_sum3(
                        WideFloat::from_f64(target_position_km[i]),
                        obs_state_w.body_pos[i].neg(),
                        obs_state_w.site_pos[i].neg(),
                    )
                });
                (offset, 0.0, exact_offset_w)
            }
        }
        BodyTarget::DirectBarycentricStates { .. } => return Ok(None),
    };

    let astrometric_icrf_km = au_to_km(offset_au);
    if !spicelib_range_ok(
        None,
        &astrometric_icrf_km,
        &[
            (offset_au[0] != 0.0, astrometric_icrf_km[0]),
            (offset_au[1] != 0.0, astrometric_icrf_km[1]),
            (offset_au[2] != 0.0, astrometric_icrf_km[2]),
        ],
    ) {
        return Ok(None);
    }

    let mut apparent_au = offset_au;
    let mut deflection_sun = None;
    if options.deflection {
        let sun0_km = spk_barycentric_km(sun_source, NAIF_SUN, et)?.0;
        let sun0 = km_to_au(sun0_km);
        let distance = vnorm(offset_au);
        let unit = offset_au.map(|x| x / distance);
        let sun_minus_obs = [
            sun0[0] - observer_ssb_au[0],
            sun0[1] - observer_ssb_au[1],
            sun0[2] - observer_ssb_au[2],
        ];
        let raw_delay = vdot(unit, sun_minus_obs) / C_AU_DAY;
        let delay = raw_delay.clamp(0.0, light_time_days);
        let t_sun = et - delay * SECONDS_PER_DAY;
        if !t_sun.is_finite()
            || !spicelib_range_ok(
                None,
                &[
                    sun0[0],
                    sun0[1],
                    sun0[2],
                    unit[0],
                    unit[1],
                    unit[2],
                    sun_minus_obs[0],
                    sun_minus_obs[1],
                    sun_minus_obs[2],
                    raw_delay,
                    delay,
                ],
                &[
                    (sun0_km[0] != 0.0, sun0[0]),
                    (sun0_km[1] != 0.0, sun0[1]),
                    (sun0_km[2] != 0.0, sun0[2]),
                    (true, distance),
                ],
            )
        {
            return Ok(None);
        }
        let sun_km = spk_barycentric_km(sun_source, NAIF_SUN, t_sun)?.0;
        let sun_au = km_to_au(sun_km);
        let obs_wrt_sun = [
            observer_ssb_au[0] - sun_au[0],
            observer_ssb_au[1] - sun_au[1],
            observer_ssb_au[2] - sun_au[2],
        ];
        let obs_wrt_sun_km = [
            obs_ssb_km[0] - sun_km[0],
            obs_ssb_km[1] - sun_km[1],
            obs_ssb_km[2] - sun_km[2],
        ];
        let obs_wrt_sun_km_alt = [
            (body_pos_km[0] - sun_km[0]) + site_icrf.position_km[0],
            (body_pos_km[1] - sun_km[1]) + site_icrf.position_km[1],
            (body_pos_km[2] - sun_km[2]) + site_icrf.position_km[2],
        ];
        if obs_wrt_sun == [0.0; 3]
            || !spicelib_range_ok(
                None,
                &[
                    obs_wrt_sun[0],
                    obs_wrt_sun[1],
                    obs_wrt_sun[2],
                    obs_wrt_sun_km[0],
                    obs_wrt_sun_km[1],
                    obs_wrt_sun_km[2],
                    obs_wrt_sun_km_alt[0],
                    obs_wrt_sun_km_alt[1],
                    obs_wrt_sun_km_alt[2],
                ],
                &[
                    (sun_km[0] != 0.0, sun_au[0]),
                    (sun_km[1] != 0.0, sun_au[1]),
                    (sun_km[2] != 0.0, sun_au[2]),
                ],
            )
        {
            return Ok(None);
        }
        for i in 0..3 {
            if (obs_wrt_sun_km[i] != 0.0 || obs_wrt_sun_km_alt[i] != 0.0)
                && !obs_wrt_sun[i].is_normal()
            {
                return Ok(None);
            }
        }
        deflection_sun = Some((obs_wrt_sun, sun_km));
        let Some(delta) = deflection_fast_checked(apparent_au, obs_wrt_sun, 1.0) else {
            return Ok(None);
        };
        let shifted = [
            apparent_au[0] + delta[0],
            apparent_au[1] + delta[1],
            apparent_au[2] + delta[2],
        ];
        let shifted_norm = vnorm(shifted);
        if !spicelib_range_ok(None, &shifted, &[(true, shifted_norm)]) {
            return Ok(None);
        }
        apparent_au = shifted;
    }

    if !fast_path_agrees_with_exact(
        obs_state_w,
        observer_vel_au_day,
        astrometric_icrf_km,
        exact_offset_w,
        apparent_au,
        light_time_days,
        deflection_sun,
        options,
    ) {
        return Ok(None);
    }

    if options.aberration {
        let ab_days = if options.light_time {
            light_time_days
        } else {
            let dist = vnorm(apparent_au);
            let days = dist / C_AU_DAY;
            if !spicelib_range_ok(None, &[], &[(true, dist), (true, days)]) {
                return Ok(None);
            }
            days
        };
        let Some(shifted) =
            apply_aberration_fast_checked(apparent_au, observer_vel_au_day, ab_days)
        else {
            return Ok(None);
        };
        let shifted_norm = vnorm(shifted);
        if !spicelib_range_ok(None, &shifted, &[(true, shifted_norm)]) {
            return Ok(None);
        }
        apparent_au = shifted;
    }

    let apparent_icrf_km = au_to_km(apparent_au);
    if !spicelib_range_ok(
        None,
        &apparent_icrf_km,
        &[
            (apparent_au[0] != 0.0, apparent_icrf_km[0]),
            (apparent_au[1] != 0.0, apparent_icrf_km[1]),
            (apparent_au[2] != 0.0, apparent_icrf_km[2]),
        ],
    ) {
        return Ok(None);
    }

    let apparent_body_fixed_km = mxv(&orientation.rotation_icrf_to_fixed, apparent_icrf_km);
    let fixed_norm = vnorm(apparent_body_fixed_km);
    if !spicelib_range_ok(None, &apparent_body_fixed_km, &[(true, fixed_norm)]) {
        return Ok(None);
    }

    let Ok(look_angle) = observer.look_angle_from_relative_body_fixed(apparent_body_fixed_km)
    else {
        return Ok(None);
    };
    let light_time_s = light_time_days * SECONDS_PER_DAY;
    if !spicelib_range_ok(
        None,
        &[light_time_days, light_time_s],
        &[
            (options.light_time, light_time_days),
            (options.light_time, light_time_s),
        ],
    ) {
        return Ok(None);
    }

    Ok(Some(BodySurfaceObservation {
        look_angle,
        light_time_s,
        astrometric_icrf_km,
        apparent_icrf_km,
        apparent_body_fixed_km,
    }))
}

fn constant_velocity_light_time_wide(
    position: [WideFloat; 3],
    target_vel_km_s: [WideFloat; 3],
    target_speed: TargetSubluminalSpeed,
) -> Result<([WideFloat; 3], WideFloat), BodyObserveError> {
    let dist = wide_norm3(position);
    if dist.is_zero() {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let c_w = WideFloat::from_f64(C_KM_S);
    let dir = [
        position[0].div(dist),
        position[1].div(dist),
        position[2].div(dist),
    ];
    let beta = [
        target_vel_km_s[0].div(c_w),
        target_vel_km_s[1].div(c_w),
        target_vel_km_s[2].div(c_w),
    ];
    // Light-cone equation with u = c * t / |p| > 0 and subluminal a = 1 - |beta|^2 > 0:
    //   a * u^2 + 2 * (dir . beta) * u - 1 = 0
    let a = target_speed.one_minus_beta_sq;
    let b = wide_dot(dir, beta);
    let root = b.mul(b).add(a).sqrt();
    let u = if b.neg {
        root.sub(b).div(a)
    } else {
        WideFloat::ONE.div(root.add(b))
    };
    if u.is_zero() || u.neg {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let range = dist.mul(u);
    let lt_s = range.div(c_w);
    if lt_s.is_zero() || lt_s.neg {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let offset = [
        position[0].sub(beta[0].mul(range)),
        position[1].sub(beta[1].mul(range)),
        position[2].sub(beta[2].mul(range)),
    ];
    if wide_norm3(offset).is_zero() {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    Ok((offset, lt_s))
}

#[allow(clippy::too_many_arguments)]
fn try_observe_direct_fast(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    obs_state_w: &ObserverStateWide,
    observer_body_position_km: [f64; 3],
    observer_body_velocity_km_s: [f64; 3],
    target_position_km: [f64; 3],
    target_velocity_km_s: [f64; 3],
    sun_position_km: Option<[f64; 3]>,
    options: BodyObserveOptions,
) -> Option<BodySurfaceObservation> {
    let body_pos_au = km_to_au(observer_body_position_km);
    let site_fixed_au = km_to_au(observer.position_km);
    let target_pos_au = km_to_au(target_position_km);
    let body_vel_au_day = km_s_to_au_day(observer_body_velocity_km_s);
    let target_vel_au_day = km_s_to_au_day(target_velocity_km_s);
    let sun_km_chk = if options.deflection {
        sun_position_km.unwrap_or([0.0; 3])
    } else {
        [0.0; 3]
    };
    let sun_au_chk = km_to_au(sun_km_chk);
    if !spicelib_range_ok(
        None,
        &[
            observer.position_km[0],
            observer.position_km[1],
            observer.position_km[2],
            observer_body_position_km[0],
            observer_body_position_km[1],
            observer_body_position_km[2],
            target_position_km[0],
            target_position_km[1],
            target_position_km[2],
            observer_body_velocity_km_s[0],
            observer_body_velocity_km_s[1],
            observer_body_velocity_km_s[2],
            target_velocity_km_s[0],
            target_velocity_km_s[1],
            target_velocity_km_s[2],
            sun_km_chk[0],
            sun_km_chk[1],
            sun_km_chk[2],
        ],
        &[
            (observer_body_position_km[0] != 0.0, body_pos_au[0]),
            (observer_body_position_km[1] != 0.0, body_pos_au[1]),
            (observer_body_position_km[2] != 0.0, body_pos_au[2]),
            (observer.position_km[0] != 0.0, site_fixed_au[0]),
            (observer.position_km[1] != 0.0, site_fixed_au[1]),
            (observer.position_km[2] != 0.0, site_fixed_au[2]),
            (target_position_km[0] != 0.0, target_pos_au[0]),
            (target_position_km[1] != 0.0, target_pos_au[1]),
            (target_position_km[2] != 0.0, target_pos_au[2]),
            (observer_body_velocity_km_s[0] != 0.0, body_vel_au_day[0]),
            (observer_body_velocity_km_s[1] != 0.0, body_vel_au_day[1]),
            (observer_body_velocity_km_s[2] != 0.0, body_vel_au_day[2]),
            (target_velocity_km_s[0] != 0.0, target_vel_au_day[0]),
            (target_velocity_km_s[1] != 0.0, target_vel_au_day[1]),
            (target_velocity_km_s[2] != 0.0, target_vel_au_day[2]),
            (sun_km_chk[0] != 0.0, sun_au_chk[0]),
            (sun_km_chk[1] != 0.0, sun_au_chk[1]),
            (sun_km_chk[2] != 0.0, sun_au_chk[2]),
        ],
    ) {
        return None;
    }

    let site_state = BodyFixedStateKm::new(observer.frame, observer.position_km, [0.0; 3]).ok()?;
    let site_icrf = orientation.body_fixed_to_icrf_state(site_state).ok()?;
    let site_pos_au = km_to_au(site_icrf.position_km);
    let site_vel_au_day = km_s_to_au_day(site_icrf.velocity_km_s);
    if !spicelib_range_ok(
        None,
        &[
            site_icrf.position_km[0],
            site_icrf.position_km[1],
            site_icrf.position_km[2],
            site_icrf.velocity_km_s[0],
            site_icrf.velocity_km_s[1],
            site_icrf.velocity_km_s[2],
        ],
        &[
            (site_icrf.position_km[0] != 0.0, site_pos_au[0]),
            (site_icrf.position_km[1] != 0.0, site_pos_au[1]),
            (site_icrf.position_km[2] != 0.0, site_pos_au[2]),
            (site_icrf.velocity_km_s[0] != 0.0, site_vel_au_day[0]),
            (site_icrf.velocity_km_s[1] != 0.0, site_vel_au_day[1]),
            (site_icrf.velocity_km_s[2] != 0.0, site_vel_au_day[2]),
        ],
    ) {
        return None;
    }

    let observer_ssb_au = [
        body_pos_au[0] + site_pos_au[0],
        body_pos_au[1] + site_pos_au[1],
        body_pos_au[2] + site_pos_au[2],
    ];
    let observer_vel_au_day = [
        body_vel_au_day[0] + site_vel_au_day[0],
        body_vel_au_day[1] + site_vel_au_day[1],
        body_vel_au_day[2] + site_vel_au_day[2],
    ];
    let obs_ssb_km = [
        observer_body_position_km[0] + site_icrf.position_km[0],
        observer_body_position_km[1] + site_icrf.position_km[1],
        observer_body_position_km[2] + site_icrf.position_km[2],
    ];
    let obs_vel_km_s = [
        observer_body_velocity_km_s[0] + site_icrf.velocity_km_s[0],
        observer_body_velocity_km_s[1] + site_icrf.velocity_km_s[1],
        observer_body_velocity_km_s[2] + site_icrf.velocity_km_s[2],
    ];
    if !spicelib_range_ok(
        None,
        &[
            observer_ssb_au[0],
            observer_ssb_au[1],
            observer_ssb_au[2],
            observer_vel_au_day[0],
            observer_vel_au_day[1],
            observer_vel_au_day[2],
            obs_ssb_km[0],
            obs_ssb_km[1],
            obs_ssb_km[2],
            obs_vel_km_s[0],
            obs_vel_km_s[1],
            obs_vel_km_s[2],
        ],
        &[],
    ) {
        return None;
    }
    for i in 0..3 {
        if (obs_ssb_km[i] != 0.0 && !observer_ssb_au[i].is_normal())
            || (obs_vel_km_s[i] != 0.0 && !observer_vel_au_day[i].is_normal())
        {
            return None;
        }
    }

    let (offset_au, light_time_days, exact_offset_w) = if options.light_time {
        let mut days = 0.0;
        let mut solved = None;
        for iter in 0..LIGHT_TIME_ITERATIONS {
            let dt = days * SECONDS_PER_DAY;
            let disp = [
                target_velocity_km_s[0] * dt,
                target_velocity_km_s[1] * dt,
                target_velocity_km_s[2] * dt,
            ];
            let prop_km = [
                target_position_km[0] - disp[0],
                target_position_km[1] - disp[1],
                target_position_km[2] - disp[2],
            ];
            let pos_au = km_to_au(prop_km);
            let offset = [
                pos_au[0] - observer_ssb_au[0],
                pos_au[1] - observer_ssb_au[1],
                pos_au[2] - observer_ssb_au[2],
            ];
            let distance = vnorm(offset);
            let next = distance / C_AU_DAY;
            if !spicelib_range_ok(
                None,
                &[
                    prop_km[0], prop_km[1], prop_km[2], pos_au[0], pos_au[1], pos_au[2], offset[0],
                    offset[1], offset[2],
                ],
                &[
                    (days != 0.0, dt),
                    (target_velocity_km_s[0] != 0.0 && dt != 0.0, disp[0]),
                    (target_velocity_km_s[1] != 0.0 && dt != 0.0, disp[1]),
                    (target_velocity_km_s[2] != 0.0 && dt != 0.0, disp[2]),
                    (prop_km[0] != 0.0, pos_au[0]),
                    (prop_km[1] != 0.0, pos_au[1]),
                    (prop_km[2] != 0.0, pos_au[2]),
                    (true, distance),
                    (true, next),
                ],
            ) {
                return None;
            }
            let tol = LIGHT_TIME_TOLERANCE_DAYS.min(next * 1.0e-13);
            if iter > 0 && (next - days).abs() < tol {
                solved = Some((offset, next, dt));
                break;
            }
            days = next;
        }
        let (offset, next, solved_dt_s) = solved?;
        let dt_w = WideFloat::from_f64(solved_dt_s);
        let exact_offset_w = core::array::from_fn(|i| {
            wide_sum4(
                WideFloat::from_f64(target_position_km[i]),
                WideFloat::from_f64(target_velocity_km_s[i]).mul(dt_w).neg(),
                obs_state_w.body_pos[i].neg(),
                obs_state_w.site_pos[i].neg(),
            )
        });
        (offset, next, exact_offset_w)
    } else {
        let offset = [
            target_pos_au[0] - observer_ssb_au[0],
            target_pos_au[1] - observer_ssb_au[1],
            target_pos_au[2] - observer_ssb_au[2],
        ];
        let distance = vnorm(offset);
        if !spicelib_range_ok(None, &offset, &[(true, distance)]) {
            return None;
        }
        let exact_offset_w = core::array::from_fn(|i| {
            wide_sum3(
                WideFloat::from_f64(target_position_km[i]),
                obs_state_w.body_pos[i].neg(),
                obs_state_w.site_pos[i].neg(),
            )
        });
        (offset, 0.0, exact_offset_w)
    };

    let astrometric_icrf_km = au_to_km(offset_au);
    if !spicelib_range_ok(
        None,
        &astrometric_icrf_km,
        &[
            (offset_au[0] != 0.0, astrometric_icrf_km[0]),
            (offset_au[1] != 0.0, astrometric_icrf_km[1]),
            (offset_au[2] != 0.0, astrometric_icrf_km[2]),
        ],
    ) {
        return None;
    }

    let mut apparent_au = offset_au;
    let mut deflection_sun = None;
    if options.deflection {
        if let Some(sun_km) = sun_position_km {
            let sun_au = km_to_au(sun_km);
            let obs_wrt_sun = [
                observer_ssb_au[0] - sun_au[0],
                observer_ssb_au[1] - sun_au[1],
                observer_ssb_au[2] - sun_au[2],
            ];
            let obs_wrt_sun_km = [
                obs_ssb_km[0] - sun_km[0],
                obs_ssb_km[1] - sun_km[1],
                obs_ssb_km[2] - sun_km[2],
            ];
            let obs_wrt_sun_km_alt = [
                (observer_body_position_km[0] - sun_km[0]) + site_icrf.position_km[0],
                (observer_body_position_km[1] - sun_km[1]) + site_icrf.position_km[1],
                (observer_body_position_km[2] - sun_km[2]) + site_icrf.position_km[2],
            ];
            if obs_wrt_sun == [0.0; 3]
                || !spicelib_range_ok(
                    None,
                    &[
                        obs_wrt_sun[0],
                        obs_wrt_sun[1],
                        obs_wrt_sun[2],
                        obs_wrt_sun_km[0],
                        obs_wrt_sun_km[1],
                        obs_wrt_sun_km[2],
                        obs_wrt_sun_km_alt[0],
                        obs_wrt_sun_km_alt[1],
                        obs_wrt_sun_km_alt[2],
                    ],
                    &[],
                )
            {
                return None;
            }
            for i in 0..3 {
                if (obs_wrt_sun_km[i] != 0.0 || obs_wrt_sun_km_alt[i] != 0.0)
                    && !obs_wrt_sun[i].is_normal()
                {
                    return None;
                }
            }
            deflection_sun = Some((obs_wrt_sun, sun_km));
            let delta = deflection_fast_checked(apparent_au, obs_wrt_sun, 1.0)?;
            let shifted = [
                apparent_au[0] + delta[0],
                apparent_au[1] + delta[1],
                apparent_au[2] + delta[2],
            ];
            let shifted_norm = vnorm(shifted);
            if !spicelib_range_ok(None, &shifted, &[(true, shifted_norm)]) {
                return None;
            }
            apparent_au = shifted;
        }
    }

    if !fast_path_agrees_with_exact(
        obs_state_w,
        observer_vel_au_day,
        astrometric_icrf_km,
        exact_offset_w,
        apparent_au,
        light_time_days,
        deflection_sun,
        options,
    ) {
        return None;
    }

    if options.aberration {
        let ab_days = if options.light_time {
            light_time_days
        } else {
            let dist = vnorm(apparent_au);
            let days = dist / C_AU_DAY;
            if !spicelib_range_ok(None, &[], &[(true, dist), (true, days)]) {
                return None;
            }
            days
        };
        let shifted = apply_aberration_fast_checked(apparent_au, observer_vel_au_day, ab_days)?;
        let shifted_norm = vnorm(shifted);
        if !spicelib_range_ok(None, &shifted, &[(true, shifted_norm)]) {
            return None;
        }
        apparent_au = shifted;
    }

    let apparent_icrf_km = au_to_km(apparent_au);
    if !spicelib_range_ok(
        None,
        &apparent_icrf_km,
        &[
            (apparent_au[0] != 0.0, apparent_icrf_km[0]),
            (apparent_au[1] != 0.0, apparent_icrf_km[1]),
            (apparent_au[2] != 0.0, apparent_icrf_km[2]),
        ],
    ) {
        return None;
    }

    let apparent_body_fixed_km = mxv(&orientation.rotation_icrf_to_fixed, apparent_icrf_km);
    let fixed_norm = vnorm(apparent_body_fixed_km);
    if !spicelib_range_ok(None, &apparent_body_fixed_km, &[(true, fixed_norm)]) {
        return None;
    }

    let look_angle = observer
        .look_angle_from_relative_body_fixed(apparent_body_fixed_km)
        .ok()?;
    let light_time_s = light_time_days * SECONDS_PER_DAY;
    if !spicelib_range_ok(
        None,
        &[light_time_days, light_time_s],
        &[
            (options.light_time, light_time_days),
            (options.light_time, light_time_s),
        ],
    ) {
        return None;
    }

    Some(BodySurfaceObservation {
        look_angle,
        light_time_s,
        astrometric_icrf_km,
        apparent_icrf_km,
        apparent_body_fixed_km,
    })
}

#[allow(clippy::too_many_arguments)]
fn observe_const_vel_wide(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    obs_state_w: &ObserverStateWide,
    target_position_km: [f64; 3],
    target_vel_w: [WideFloat; 3],
    target_speed: Option<TargetSubluminalSpeed>,
    obs_speed: ObserverSpeed,
    sun_source: SunSource<'_>,
    options: BodyObserveOptions,
) -> Result<BodySurfaceObservation, BodyObserveError> {
    let target_pos_w = WideFloat::from_vec3(target_position_km);
    let p_w = [
        wide_sum3(
            target_pos_w[0],
            obs_state_w.body_pos[0].neg(),
            obs_state_w.site_pos[0].neg(),
        ),
        wide_sum3(
            target_pos_w[1],
            obs_state_w.body_pos[1].neg(),
            obs_state_w.site_pos[1].neg(),
        ),
        wide_sum3(
            target_pos_w[2],
            obs_state_w.body_pos[2].neg(),
            obs_state_w.site_pos[2].neg(),
        ),
    ];

    let (offset_w, lt_s_w) = if options.light_time {
        let speed = target_speed.ok_or(BodyObserveError::NonFinite)?;
        constant_velocity_light_time_wide(p_w, target_vel_w, speed)?
    } else {
        if wide_norm3(p_w).is_zero() {
            return Err(BodyObserveError::DegenerateGeometry);
        }
        (p_w, WideFloat::ZERO)
    };

    finalize_observation_wide(
        observer,
        orientation,
        obs_state_w,
        offset_w,
        lt_s_w,
        obs_speed,
        sun_source,
        options,
    )
}

fn observe_spk_wide(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    obs_state_w: &ObserverStateWide,
    source: SpkSource<'_>,
    naif_id: i32,
    obs_speed: ObserverSpeed,
    options: BodyObserveOptions,
) -> Result<BodySurfaceObservation, BodyObserveError> {
    let et = orientation.et_tdb_s;
    let c_w = WideFloat::from_f64(C_KM_S);
    let tol_s_w = WideFloat::from_f64(LIGHT_TIME_TOLERANCE_S);

    let (offset_w, lt_s_w) = if options.light_time {
        let mut lt_s_w = WideFloat::ZERO;
        let mut prev_t = f64::NAN;
        let mut prev_prev_t = f64::NAN;
        let mut solved = None;
        for iter in 0..LIGHT_TIME_ITERATIONS {
            let lt_s_f64 = lt_s_w.to_f64();
            let t = et - lt_s_f64;
            if !t.is_finite() {
                return Err(BodyObserveError::NonFinite);
            }
            let target_km = spk_barycentric_km(source, naif_id, t)?.0;
            let target_w = WideFloat::from_vec3(target_km);
            let offset_w = [
                wide_sum3(
                    target_w[0],
                    obs_state_w.body_pos[0].neg(),
                    obs_state_w.site_pos[0].neg(),
                ),
                wide_sum3(
                    target_w[1],
                    obs_state_w.body_pos[1].neg(),
                    obs_state_w.site_pos[1].neg(),
                ),
                wide_sum3(
                    target_w[2],
                    obs_state_w.body_pos[2].neg(),
                    obs_state_w.site_pos[2].neg(),
                ),
            ];
            let dist_w = wide_norm3(offset_w);
            if dist_w.is_zero() {
                return Err(BodyObserveError::DegenerateGeometry);
            }
            let next_w = dist_w.div(c_w);
            let rel_tol_w = next_w.mul(WideFloat::from_f64(1.0e-13));
            let tol_w = if tol_s_w.gt_pos(rel_tol_w) {
                rel_tol_w
            } else {
                tol_s_w
            };
            let diff_w = next_w.sub(lt_s_w).abs();
            if iter > 0 && (tol_w.gt_pos(diff_w) || (iter >= 2 && t == prev_prev_t)) {
                solved = Some((offset_w, next_w));
                break;
            }
            prev_prev_t = prev_t;
            prev_t = t;
            lt_s_w = next_w;
        }
        solved.ok_or(BodyObserveError::DegenerateGeometry)?
    } else {
        let target_km = spk_barycentric_km(source, naif_id, et)?.0;
        let target_w = WideFloat::from_vec3(target_km);
        let offset_w = [
            wide_sum3(
                target_w[0],
                obs_state_w.body_pos[0].neg(),
                obs_state_w.site_pos[0].neg(),
            ),
            wide_sum3(
                target_w[1],
                obs_state_w.body_pos[1].neg(),
                obs_state_w.site_pos[1].neg(),
            ),
            wide_sum3(
                target_w[2],
                obs_state_w.body_pos[2].neg(),
                obs_state_w.site_pos[2].neg(),
            ),
        ];
        if wide_norm3(offset_w).is_zero() {
            return Err(BodyObserveError::DegenerateGeometry);
        }
        (offset_w, WideFloat::ZERO)
    };

    finalize_observation_wide(
        observer,
        orientation,
        obs_state_w,
        offset_w,
        lt_s_w,
        obs_speed,
        SunSource::Spk(source),
        options,
    )
}

fn resolve_sun_position_wide(
    sun_source: SunSource<'_>,
    et: f64,
    obs_state_w: &ObserverStateWide,
    offset_w: [WideFloat; 3],
    lt_s_w: WideFloat,
    light_time_enabled: bool,
) -> Result<Option<[f64; 3]>, BodyObserveError> {
    match sun_source {
        SunSource::Direct(sun_opt) => Ok(sun_opt),
        SunSource::Spk(source) => {
            let sun0_km = spk_barycentric_km(source, NAIF_SUN, et)?.0;
            let delay_s = if !light_time_enabled || lt_s_w.is_zero() {
                0.0
            } else {
                let sun0_w = WideFloat::from_vec3(sun0_km);
                let sun_minus_obs_w = [
                    wide_sum3(
                        sun0_w[0],
                        obs_state_w.body_pos[0].neg(),
                        obs_state_w.site_pos[0].neg(),
                    ),
                    wide_sum3(
                        sun0_w[1],
                        obs_state_w.body_pos[1].neg(),
                        obs_state_w.site_pos[1].neg(),
                    ),
                    wide_sum3(
                        sun0_w[2],
                        obs_state_w.body_pos[2].neg(),
                        obs_state_w.site_pos[2].neg(),
                    ),
                ];
                let dist_w = wide_norm3(offset_w);
                if dist_w.is_zero() {
                    return Err(BodyObserveError::DegenerateGeometry);
                }
                let raw_delay_w = wide_dot(offset_w, sun_minus_obs_w)
                    .div(dist_w.mul(WideFloat::from_f64(C_KM_S)));
                if raw_delay_w.neg || raw_delay_w.is_zero() {
                    0.0
                } else if raw_delay_w.gt_pos(lt_s_w) {
                    lt_s_w.to_f64()
                } else {
                    raw_delay_w.to_f64()
                }
            };
            let t_sun = et - delay_s;
            if !t_sun.is_finite() {
                return Err(BodyObserveError::NonFinite);
            }
            Ok(Some(spk_barycentric_km(source, NAIF_SUN, t_sun)?.0))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_observation_wide(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    obs_state_w: &ObserverStateWide,
    offset_w: [WideFloat; 3],
    lt_s_w: WideFloat,
    obs_speed: ObserverSpeed,
    sun_source: SunSource<'_>,
    options: BodyObserveOptions,
) -> Result<BodySurfaceObservation, BodyObserveError> {
    let astrometric_icrf_km = offset_w.map(WideFloat::to_f64);
    validate_obs_vec3(astrometric_icrf_km)?;

    let mut apparent_w = offset_w;
    if options.deflection {
        if let Some(sun_km) = resolve_sun_position_wide(
            sun_source,
            orientation.et_tdb_s,
            obs_state_w,
            offset_w,
            lt_s_w,
            options.light_time,
        )? {
            let sun_w = WideFloat::from_vec3(sun_km);
            let obs_wrt_sun_w = [
                wide_sum3(
                    obs_state_w.body_pos[0],
                    obs_state_w.site_pos[0],
                    sun_w[0].neg(),
                ),
                wide_sum3(
                    obs_state_w.body_pos[1],
                    obs_state_w.site_pos[1],
                    sun_w[1].neg(),
                ),
                wide_sum3(
                    obs_state_w.body_pos[2],
                    obs_state_w.site_pos[2],
                    sun_w[2].neg(),
                ),
            ];
            let delta_w = deflection_wide(apparent_w, obs_wrt_sun_w, 1.0, M_PER_KM);
            apparent_w = [
                apparent_w[0].add(delta_w[0]),
                apparent_w[1].add(delta_w[1]),
                apparent_w[2].add(delta_w[2]),
            ];
        }
    }
    if options.aberration {
        apparent_w = apply_aberration_wide(apparent_w, obs_state_w.obs_vel, obs_speed)?;
    }

    let apparent_icrf_km = apparent_w.map(WideFloat::to_f64);
    validate_obs_vec3(apparent_icrf_km)?;

    let apparent_fixed_w = wide_mxv(&orientation.rotation_icrf_to_fixed, apparent_w);
    let apparent_body_fixed_km = apparent_fixed_w.map(WideFloat::to_f64);
    validate_obs_vec3(apparent_body_fixed_km)?;

    let look_angle =
        observer.look_angle_from_relative_scaled(apparent_fixed_w.map(WideFloat::to_scaled_f64))?;
    let light_time_s = lt_s_w.to_f64();
    if !light_time_s.is_finite() {
        return Err(BodyObserveError::NonFinite);
    }

    Ok(BodySurfaceObservation {
        look_angle,
        light_time_s,
        astrometric_icrf_km,
        apparent_icrf_km,
        apparent_body_fixed_km,
    })
}

fn deflection_fast_checked(
    position: [f64; 3],
    observer: [f64; 3],
    reciprocal_mass: f64,
) -> Option<[f64; 3]> {
    let target = [
        position[0] + observer[0],
        position[1] + observer[1],
        position[2] + observer[2],
    ];
    let p = vnorm(position);
    let e = vnorm(observer);
    if p == 0.0 || e == 0.0 {
        return Some([0.0; 3]);
    }
    let q = vnorm(target);
    if q == 0.0 {
        return None;
    }
    let p_hat = position.map(|x| x / p);
    let e_hat = observer.map(|x| x / e);
    let q_hat = target.map(|x| x / q);
    let ep = vdot(e_hat, p_hat);
    let denom = 1.0 + vdot(q_hat, e_hat);
    let pq = vdot(p_hat, q_hat);
    let factor = 2.0 * SOLAR_GM_M3_S2
        / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * e * AU_M * reciprocal_mass);
    let dir_term: [f64; 3] = core::array::from_fn(|i| pq * e_hat[i] - ep * q_hat[i]);
    let delta: [f64; 3] = core::array::from_fn(|i| factor * dir_term[i] / denom * p);
    let fast_ok = factor < 1.0e-3
        && ep.abs() < 0.999
        && denom > 1.0e-3
        && p > 1.0e-2 * e
        && q > 1.0e-2 * e
        && spicelib_range_ok(
            None,
            &[
                position[0],
                position[1],
                position[2],
                observer[0],
                observer[1],
                observer[2],
                target[0],
                target[1],
                target[2],
                q,
                ep,
                denom,
                pq,
                delta[0],
                delta[1],
                delta[2],
            ],
            &[
                (true, p),
                (true, e),
                (position[0] != 0.0, p_hat[0]),
                (position[1] != 0.0, p_hat[1]),
                (position[2] != 0.0, p_hat[2]),
                (observer[0] != 0.0, e_hat[0]),
                (observer[1] != 0.0, e_hat[1]),
                (observer[2] != 0.0, e_hat[2]),
                (target[0] != 0.0, q_hat[0]),
                (target[1] != 0.0, q_hat[1]),
                (target[2] != 0.0, q_hat[2]),
                (true, factor),
                (dir_term[0] != 0.0, delta[0]),
                (dir_term[1] != 0.0, delta[1]),
                (dir_term[2] != 0.0, delta[2]),
            ],
        );
    if fast_ok {
        return Some(delta);
    }
    None
}

fn deflection_wide(
    position: [WideFloat; 3],
    observer: [WideFloat; 3],
    reciprocal_mass: f64,
    unit_meters: f64,
) -> [WideFloat; 3] {
    let p_sq = wide_dot(position, position);
    let e_sq = wide_dot(observer, observer);
    if p_sq.is_zero() || e_sq.is_zero() {
        return [WideFloat::ZERO; 3];
    }
    let target = [
        position[0].add(observer[0]),
        position[1].add(observer[1]),
        position[2].add(observer[2]),
    ];
    let q_sq = wide_dot(target, target);
    if q_sq.is_zero() {
        return [WideFloat::ZERO; 3];
    }
    // `e x p == -(q x e)` gives both sin^2(angle(e, p)) and sin^2(angle(q, e))
    // without cancellation for targets in front of, behind, or at the edge of
    // the deflecting body.
    let exp_vec = wide_cross(observer, position);
    let exp_sq = wide_dot(exp_vec, exp_vec);
    if exp_sq.is_zero() {
        return [WideFloat::ZERO; 3];
    }
    let p_norm = p_sq.sqrt();
    let e_norm = e_sq.sqrt();
    let q_norm = q_sq.sqrt();

    let ep = wide_dot(observer, position)
        .div(e_norm.mul(p_norm))
        .clamp_unit();
    let sin2_ep = exp_sq.div(e_sq.mul(p_sq));
    let one_minus_abs_ep = sin2_ep.div(WideFloat::ONE.add(ep.abs()));
    let cutoff = WideFloat::ONE.sub(WideFloat::from_f64(DEFLECTION_COLLINEAR_CUTOFF));
    if cutoff.gt_pos(one_minus_abs_ep) {
        return [WideFloat::ZERO; 3];
    }

    let qe = wide_dot(target, observer)
        .div(q_norm.mul(e_norm))
        .clamp_unit();
    let denom = if qe.neg {
        let sin2_qe = exp_sq.div(q_sq.mul(e_sq));
        sin2_qe.div(WideFloat::ONE.sub(qe))
    } else {
        WideFloat::ONE.add(qe)
    };
    if denom.is_zero() || denom.neg {
        return [WideFloat::ZERO; 3];
    }

    // Exact cancellation-free identity:
    //   ((p_hat . q_hat) * e_hat - (e_hat . p_hat) * q_hat) * p / e
    //   == (p x (e x p)) / (e^2 * q)
    let p_x_exp = wide_cross(position, exp_vec);
    let r_s = WideFloat::from_f64(2.0)
        .mul(WideFloat::from_f64(SOLAR_GM_M3_S2))
        .div(
            WideFloat::from_f64(SPEED_OF_LIGHT_M_S)
                .mul(WideFloat::from_f64(SPEED_OF_LIGHT_M_S))
                .mul(WideFloat::from_f64(unit_meters))
                .mul(WideFloat::from_f64(reciprocal_mass)),
        );
    let coeff = r_s.div(e_sq.mul(q_norm).mul(denom));
    [
        coeff.mul(p_x_exp[0]),
        coeff.mul(p_x_exp[1]),
        coeff.mul(p_x_exp[2]),
    ]
}

fn apply_aberration_fast_checked(
    position: [f64; 3],
    velocity: [f64; 3],
    days: f64,
) -> Option<[f64; 3]> {
    if !velocity.iter().all(|x| x.is_finite()) {
        return None;
    }
    let speed = vnorm(velocity);
    let beta = speed / C_AU_DAY;
    if !(0.0..0.5).contains(&beta) {
        return None;
    }
    let dp = vdot(position, velocity);
    let denom_cos = days * C_AU_DAY * speed;
    let denom_cos_guarded = denom_cos + f64::MIN_POSITIVE;
    let cos_angle = dp / denom_cos_guarded;
    let beta2 = beta * beta;
    let gamma_inverse = (1.0 - beta2).sqrt();
    let p = beta * cos_angle;
    let one_plus_p = 1.0 + p;
    let q = (1.0 + p / (1.0 + gamma_inverse)) * days;
    let pg = [
        position[0] * gamma_inverse,
        position[1] * gamma_inverse,
        position[2] * gamma_inverse,
    ];
    let qv = [q * velocity[0], q * velocity[1], q * velocity[2]];
    let num = [pg[0] + qv[0], pg[1] + qv[1], pg[2] + qv[2]];
    let shifted = [
        num[0] / one_plus_p,
        num[1] / one_plus_p,
        num[2] / one_plus_p,
    ];
    let denom_unperturbed = speed == 0.0 || days == 0.0 || denom_cos_guarded == denom_cos;
    if denom_unperturbed
        && spicelib_range_ok(
            None,
            &[
                position[0],
                position[1],
                position[2],
                velocity[0],
                velocity[1],
                velocity[2],
                days,
                speed,
                beta,
                dp,
                cos_angle,
                p,
                q,
                num[0],
                num[1],
                num[2],
                shifted[0],
                shifted[1],
                shifted[2],
            ],
            &[
                (true, days),
                (speed != 0.0, beta),
                (speed != 0.0, beta2),
                (speed != 0.0 && days != 0.0, denom_cos),
                (true, gamma_inverse),
                (true, one_plus_p),
                (days != 0.0, q),
                (position[0] != 0.0, pg[0]),
                (position[1] != 0.0, pg[1]),
                (position[2] != 0.0, pg[2]),
                (q != 0.0 && velocity[0] != 0.0, qv[0]),
                (q != 0.0 && velocity[1] != 0.0, qv[1]),
                (q != 0.0 && velocity[2] != 0.0, qv[2]),
            ],
        )
    {
        return Some(shifted);
    }
    None
}

fn apply_aberration_wide(
    position: [WideFloat; 3],
    obs_vel: [WideFloat; 3],
    obs_speed: ObserverSpeed,
) -> Result<[WideFloat; 3], BodyObserveError> {
    if obs_speed.speed.is_zero() {
        return Ok(position);
    }
    let p_sq = wide_dot(position, position);
    if p_sq.is_zero() {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let p_norm = p_sq.sqrt();
    let v_norm = obs_speed.speed;
    let v_sq = obs_speed.speed_sq;
    let v_hat = [
        obs_vel[0].div(v_norm),
        obs_vel[1].div(v_norm),
        obs_vel[2].div(v_norm),
    ];

    let cos_angle = wide_dot(position, obs_vel)
        .div(p_norm.mul(v_norm))
        .clamp_unit();
    let pxv = wide_cross(position, obs_vel);
    // Exact perpendicular component `p - (p . v_hat) * v_hat == (v x (p x v)) / |v|^2`
    // without parallel cancellation.
    let v_x_pxv = wide_cross(obs_vel, pxv);
    let p_perp = [
        v_x_pxv[0].div(v_sq),
        v_x_pxv[1].div(v_sq),
        v_x_pxv[2].div(v_sq),
    ];

    // Observer speed is validated strictly below c / 2 (beta < 0.5), so
    // 1 + beta * cos_angle > 0.5 and gamma_inv > sqrt(3) / 2 without cancellation.
    let beta = obs_speed.beta;
    let gamma_inv = obs_speed.gamma_inv;
    let one_plus_p = WideFloat::ONE.add(beta.mul(cos_angle));
    let par_scalar = p_norm.mul(cos_angle.add(beta)).div(one_plus_p);
    let perp_scale = gamma_inv.div(one_plus_p);
    Ok([
        par_scalar.mul(v_hat[0]).add(p_perp[0].mul(perp_scale)),
        par_scalar.mul(v_hat[1]).add(p_perp[1].mul(perp_scale)),
        par_scalar.mul(v_hat[2]).add(p_perp[2].mul(perp_scale)),
    ])
}

fn validate_obs_vec3(v: [f64; 3]) -> Result<(), BodyObserveError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(BodyObserveError::NonFinite)
    }
}

// ============================================================================
// Validation helpers
// ============================================================================

fn non_finite(error: validate::FieldError) -> BodyFrameError {
    BodyFrameError::InvalidInput {
        field: error.field(),
        reason: "must be finite",
    }
}

fn validate_positive_finite(value: f64, field: &'static str) -> Result<(), BodyFrameError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(BodyFrameError::InvalidInput {
            field,
            reason: "must be finite and strictly positive",
        })
    }
}

fn validate_latitude_rad(lat: f64, field: &'static str) -> Result<(), BodyFrameError> {
    let halfpi = (cspice_pi() * 0.5).max(90.0_f64.to_radians());
    if lat.is_finite() && (-halfpi..=halfpi).contains(&lat) {
        Ok(())
    } else {
        Err(BodyFrameError::InvalidInput {
            field,
            reason: "must be finite and within [-pi/2, pi/2]",
        })
    }
}

fn validate_vec3(v: [f64; 3], field: &'static str) -> Result<(), BodyFrameError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(BodyFrameError::InvalidInput {
            field,
            reason: "must be finite",
        })
    }
}

fn validate_ellipsoid(e: BodyEllipsoid) -> Result<(), BodyFrameError> {
    validate_positive_finite(e.a_km, "a_km")?;
    validate_positive_finite(e.b_km, "b_km")?;
    validate_positive_finite(e.c_km, "c_km")?;
    Ok(())
}

// ============================================================================
// Exact SPICELIB ellipsoid geometry kernels (SURFNM, EDPNT, SURFPT, NEARPT)
// ============================================================================

fn surfnm_scaled_s(a: f64, b: f64, c: f64, point: [f64; 3]) -> [ScaledF64; 3] {
    let a_s = ScaledF64::from_f64(a);
    let b_s = ScaledF64::from_f64(b);
    let c_s = ScaledF64::from_f64(c);
    [
        ScaledF64::from_f64(point[0]).div(a_s.mul(a_s)),
        ScaledF64::from_f64(point[1]).div(b_s.mul(b_s)),
        ScaledF64::from_f64(point[2]).div(c_s.mul(c_s)),
    ]
}

/// Exact transcription of SPICELIB `SURFNM`, falling back to [`ScaledF64`]
/// whenever [`spicelib_range_ok`] does not hold.
fn surfnm_raw(a: f64, b: f64, c: f64, point: [f64; 3]) -> [f64; 3] {
    let m = a.min(b).min(c);
    let a1 = m / a;
    let b1 = m / b;
    let c1 = m / c;
    let raw = [
        point[0] * (a1 * a1),
        point[1] * (b1 * b1),
        point[2] * (c1 * c1),
    ];
    let mag = vnorm(raw);
    let n = [raw[0] / mag, raw[1] / mag, raw[2] / mag];
    if spicelib_range_ok(
        Some([a, b, c]),
        &point,
        &[
            (point[0] != 0.0, raw[0]),
            (point[1] != 0.0, raw[1]),
            (point[2] != 0.0, raw[2]),
            (true, mag),
            (point[0] != 0.0, n[0]),
            (point[1] != 0.0, n[1]),
            (point[2] != 0.0, n[2]),
        ],
    ) {
        return n;
    }
    scaled_vhat_f64(surfnm_scaled_s(a, b, c, point)).unwrap_or([0.0; 3])
}

/// Exact transcription of SPICELIB `EDPNT`, falling back to [`ScaledF64`]
/// whenever [`spicelib_range_ok`] does not hold.
fn edpnt_raw(p: [f64; 3], a: f64, b: f64, c: f64) -> Result<[f64; 3], BodyFrameError> {
    let d0 = p[0] / a;
    let d1 = p[1] / b;
    let d2 = p[2] / c;
    let s0 = d0 * d0;
    let s1 = d1 * d1;
    let s2 = d2 * d2;
    let level = s0 + s1 + s2;
    let sq = level.sqrt();
    let ep = [p[0] / sq, p[1] / sq, p[2] / sq];
    if spicelib_range_ok(
        Some([a, b, c]),
        &p,
        &[
            (p[0] != 0.0, d0),
            (p[1] != 0.0, d1),
            (p[2] != 0.0, d2),
            (p[0] != 0.0, s0),
            (p[1] != 0.0, s1),
            (p[2] != 0.0, s2),
            (true, level),
            (true, sq),
            (p[0] != 0.0, ep[0]),
            (p[1] != 0.0, ep[1]),
            (p[2] != 0.0, ep[2]),
        ],
    ) {
        return Ok(ep);
    }
    let axes = [a, b, c];
    let q_s = [
        ScaledF64::from_ratio(p[0], a),
        ScaledF64::from_ratio(p[1], b),
        ScaledF64::from_ratio(p[2], c),
    ];
    let sq_s = scaled_norm_3(q_s);
    if sq_s.m == 0.0 {
        return Err(BodyFrameError::DegenerateGeometry {
            reason: "input vector level parameter is non-positive or non-finite",
        });
    }
    let ep = [
        ScaledF64::from_f64(p[0])
            .div(sq_s)
            .to_f64()
            .clamp(-axes[0], axes[0]),
        ScaledF64::from_f64(p[1])
            .div(sq_s)
            .to_f64()
            .clamp(-axes[1], axes[1]),
        ScaledF64::from_f64(p[2])
            .div(sq_s)
            .to_f64()
            .clamp(-axes[2], axes[2]),
    ];
    if !ep.iter().all(|x| x.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(ep)
}

struct SurfaceInterceptRaw {
    point: [f64; 3],
    normal: Option<[f64; 3]>,
}

struct NearPointWithNormal {
    point: [f64; 3],
    altitude: f64,
    normal: Option<[f64; 3]>,
    normal_s: Option<[ScaledF64; 3]>,
}

struct NearPointRaw {
    point: [f64; 3],
    altitude: Option<f64>,
    normal: Option<[f64; 3]>,
    normal_s: Option<[ScaledF64; 3]>,
}

/// Overflow- and underflow-safe `SURFPT` fallback evaluated entirely in
/// exponent-scaled arithmetic so high-aspect-ratio ellipsoids never drop
/// smaller axis-scaled direction or impact-parameter components before
/// multiplying back by `(a, b, c)`, returning both the intercept and its exact
/// `ScaledF64` outward unit normal.
fn surfpt_scaled(
    positn: [f64; 3],
    u: [f64; 3],
    axes: [f64; 3],
) -> Result<Option<SurfaceInterceptRaw>, BodyFrameError> {
    let y_s = [
        ScaledF64::from_ratio(positn[0], axes[0]),
        ScaledF64::from_ratio(positn[1], axes[1]),
        ScaledF64::from_ratio(positn[2], axes[2]),
    ];
    let x_s = [
        ScaledF64::from_ratio(u[0], axes[0]),
        ScaledF64::from_ratio(u[1], axes[1]),
        ScaledF64::from_ratio(u[2], axes[2]),
    ];
    let x_norm = scaled_norm_3(x_s);
    if x_norm.m == 0.0 {
        return Err(BodyFrameError::DegenerateGeometry {
            reason: "ray direction must be non-zero",
        });
    }
    let ux_s = [x_s[0].div(x_norm), x_s[1].div(x_norm), x_s[2].div(x_norm)];

    let a_s = ScaledF64::from_f64(axes[0]);
    let b_s = ScaledF64::from_f64(axes[1]);
    let c_s = ScaledF64::from_f64(axes[2]);
    let normal_from_unit = |u_pt: [ScaledF64; 3]| -> Result<[f64; 3], BodyFrameError> {
        scaled_vhat_f64([u_pt[0].div(a_s), u_pt[1].div(b_s), u_pt[2].div(c_s)])
            .ok_or(BodyFrameError::NonFinite)
    };

    let y_norm = scaled_norm_3(y_s);
    let y_gt_one = y_norm.gt_pos(ScaledF64::ONE);
    if y_norm == ScaledF64::ONE {
        return Ok(Some(SurfaceInterceptRaw {
            point: positn,
            normal: Some(normal_from_unit(y_s)?),
        }));
    }

    // `p = y - (y . ux) ux = ux x ((y x x) / ||x||)`, with
    // `(y x x)_k = (positn x u)_k / (axis_i * axis_j)` formed prior to axis
    // division so collinear `positn` and `u` cancel identically to zero.
    let p_cross_u = scaled_cross(
        [
            ScaledF64::from_f64(positn[0]),
            ScaledF64::from_f64(positn[1]),
            ScaledF64::from_f64(positn[2]),
        ],
        [
            ScaledF64::from_f64(u[0]),
            ScaledF64::from_f64(u[1]),
            ScaledF64::from_f64(u[2]),
        ],
    );
    let cross = [
        p_cross_u[0].div(b_s.mul(c_s)).div(x_norm),
        p_cross_u[1].div(c_s.mul(a_s)).div(x_norm),
        p_cross_u[2].div(a_s.mul(b_s)).div(x_norm),
    ];
    let p_s = scaled_cross(ux_s, cross);
    let pmag_s = scaled_norm_3(p_s);

    let sign = if y_gt_one {
        if pmag_s.gt_pos(ScaledF64::ONE) {
            return Ok(None);
        }
        let y_dot_x = scaled_dot(y_s, x_s);
        if y_dot_x.m >= 0.0 {
            return Ok(None);
        }
        if pmag_s == ScaledF64::ONE {
            let u_pt = [
                p_s[0].clamp_unit(),
                p_s[1].clamp_unit(),
                p_s[2].clamp_unit(),
            ];
            let pt = [
                u_pt[0].mul(a_s).to_f64(),
                u_pt[1].mul(b_s).to_f64(),
                u_pt[2].mul(c_s).to_f64(),
            ];
            if !pt.iter().all(|v| v.is_finite()) {
                return Err(BodyFrameError::NonFinite);
            }
            return Ok(Some(SurfaceInterceptRaw {
                point: pt,
                normal: Some(normal_from_unit(u_pt)?),
            }));
        }
        -1.0
    } else {
        1.0
    };

    let pmag = pmag_s.to_f64();
    let scale = 0.0_f64.max((1.0 - pmag) * (1.0 + pmag)).sqrt();
    let coeff = sign * scale;
    let u_pt = [
        p_s[0].add(ux_s[0].mul_f64(coeff)).clamp_unit(),
        p_s[1].add(ux_s[1].mul_f64(coeff)).clamp_unit(),
        p_s[2].add(ux_s[2].mul_f64(coeff)).clamp_unit(),
    ];
    let point = [
        u_pt[0].mul(a_s).to_f64(),
        u_pt[1].mul(b_s).to_f64(),
        u_pt[2].mul(c_s).to_f64(),
    ];
    if !point.iter().all(|v| v.is_finite()) {
        return Err(BodyFrameError::NonFinite);
    }
    Ok(Some(SurfaceInterceptRaw {
        point,
        normal: Some(normal_from_unit(u_pt)?),
    }))
}

/// Exact transcription of SPICELIB `SURFPT`, with an exponent-scaled fallback
/// when `u / (a, b, c)` underflows to zero or overflows, or when
/// `positn / (a, b, c)` or its projections overflow `f64`.
fn surfpt_raw(
    positn: [f64; 3],
    u: [f64; 3],
    a: f64,
    b: f64,
    c: f64,
) -> Result<Option<[f64; 3]>, BodyFrameError> {
    Ok(surfpt_with_normal_raw(positn, u, a, b, c)?.map(|hit| hit.point))
}

fn surfpt_with_normal_raw(
    positn: [f64; 3],
    u: [f64; 3],
    a: f64,
    b: f64,
    c: f64,
) -> Result<Option<SurfaceInterceptRaw>, BodyFrameError> {
    let x = [u[0] / a, u[1] / b, u[2] / c];
    let y = [positn[0] / a, positn[1] / b, positn[2] / c];
    let xmag = vnorm(x);
    let ux = vhat(x);
    let p = vperp(y, x);
    let yproj = [y[0] - p[0], y[1] - p[1], y[2] - p[2]];
    let ymag = vnorm(y);
    let pmag = vnorm(p);
    let pmag2 = pmag * pmag;
    if !spicelib_range_ok(
        Some([a, b, c]),
        &[
            positn[0], positn[1], positn[2], u[0], u[1], u[2], p[0], p[1], p[2], yproj[0],
            yproj[1], yproj[2], ymag, pmag,
        ],
        &[
            (u[0] != 0.0, x[0]),
            (u[1] != 0.0, x[1]),
            (u[2] != 0.0, x[2]),
            (positn[0] != 0.0, y[0]),
            (positn[1] != 0.0, y[1]),
            (positn[2] != 0.0, y[2]),
            (true, xmag),
            (u[0] != 0.0, ux[0]),
            (u[1] != 0.0, ux[1]),
            (u[2] != 0.0, ux[2]),
            (positn != [0.0; 3], ymag),
            (pmag != 0.0, pmag2),
        ],
    ) {
        return surfpt_scaled(positn, u, [a, b, c]);
    }

    let sign = if ymag > 1.0 {
        if pmag > 1.0 {
            return Ok(None);
        }
        let dp0 = yproj[0] * ux[0];
        let dp1 = yproj[1] * ux[1];
        let dp2 = yproj[2] * ux[2];
        let dot01 = dp0 + dp1;
        let dot = dot01 + dp2;
        if !spicelib_range_ok(
            Some([a, b, c]),
            &[dot01, dot],
            &[
                (yproj[0] != 0.0 && ux[0] != 0.0, dp0),
                (yproj[1] != 0.0 && ux[1] != 0.0, dp1),
                (yproj[2] != 0.0 && ux[2] != 0.0, dp2),
            ],
        ) {
            return surfpt_scaled(positn, u, [a, b, c]);
        }
        if dot > 0.0 {
            return Ok(None);
        }
        if pmag == 1.0 {
            let pt = [p[0] * a, p[1] * b, p[2] * c];
            if !spicelib_range_ok(
                Some([a, b, c]),
                &pt,
                &[
                    (p[0] != 0.0, pt[0]),
                    (p[1] != 0.0, pt[1]),
                    (p[2] != 0.0, pt[2]),
                ],
            ) {
                return surfpt_scaled(positn, u, [a, b, c]);
            }
            return Ok(Some(SurfaceInterceptRaw {
                point: pt,
                normal: None,
            }));
        }
        -1.0
    } else if ymag == 1.0 {
        return Ok(Some(SurfaceInterceptRaw {
            point: positn,
            normal: None,
        }));
    } else {
        1.0
    };

    let scale = 0.0_f64.max(1.0 - pmag2).sqrt();
    let coeff = sign * scale;
    let cu0 = coeff * ux[0];
    let cu1 = coeff * ux[1];
    let cu2 = coeff * ux[2];
    let u_pt = [p[0] + cu0, p[1] + cu1, p[2] + cu2];
    let point = [u_pt[0] * a, u_pt[1] * b, u_pt[2] * c];
    if !spicelib_range_ok(
        Some([a, b, c]),
        &[
            scale, coeff, u_pt[0], u_pt[1], u_pt[2], point[0], point[1], point[2],
        ],
        &[
            (coeff != 0.0 && ux[0] != 0.0, cu0),
            (coeff != 0.0 && ux[1] != 0.0, cu1),
            (coeff != 0.0 && ux[2] != 0.0, cu2),
            (u_pt[0] != 0.0, point[0]),
            (u_pt[1] != 0.0, point[1]),
            (u_pt[2] != 0.0, point[2]),
        ],
    ) {
        return surfpt_scaled(positn, u, [a, b, c]);
    }
    Ok(Some(SurfaceInterceptRaw {
        point,
        normal: None,
    }))
}

/// Exact transcription of SPICELIB `ORDERD` for `ndim = 3` (0-based indices).
fn orderd_3(array: [f64; 3]) -> [usize; 3] {
    let mut iorder = [0_usize, 1, 2];
    for i in 1..3 {
        let mut j = i as isize - 1;
        while j >= 0 {
            let ju = j as usize;
            let jg = ju + 1;
            if array[iorder[ju]] <= array[iorder[jg]] {
                break;
            }
            iorder.swap(ju, jg);
            j -= 1;
        }
    }
    iorder
}

/// Exact transcription of SPICELIB `NEARPT`, with an exponent-scaled
/// fallback when `1 / min_axis`, axis ratios, or point magnitudes exceed
/// SPICELIB's overflow guard.
fn nearpt_raw(positn: [f64; 3], a: f64, b: f64, c: f64) -> Result<([f64; 3], f64), BodyFrameError> {
    let near = nearpt_inner(positn, a, b, c, true)?;
    let alt = near.altitude.ok_or(BodyFrameError::NonFinite)?;
    Ok((near.point, alt))
}

/// Nearest point, signed altitude, and optional precomputed outward unit normal
/// when the exponent-scaled solver ran (`None` on the SPICELIB fast path so
/// callers keep exact SPICELIB `SURFNM` bits).
fn nearpt_with_normal_raw(
    positn: [f64; 3],
    a: f64,
    b: f64,
    c: f64,
) -> Result<NearPointWithNormal, BodyFrameError> {
    let near = nearpt_inner(positn, a, b, c, true)?;
    let altitude = near.altitude.ok_or(BodyFrameError::NonFinite)?;
    Ok(NearPointWithNormal {
        point: near.point,
        altitude,
        normal: near.normal,
        normal_s: near.normal_s,
    })
}

/// Nearest point on the ellipsoid surface and optional precomputed outward unit
/// normal without requiring the signed altitude to fit in `f64` (used by
/// `BodySurfaceObserver::surface_normal`).
fn nearpt_surface_point_and_normal_raw(
    positn: [f64; 3],
    a: f64,
    b: f64,
    c: f64,
) -> Result<NearPointRaw, BodyFrameError> {
    nearpt_inner(positn, a, b, c, false)
}

fn nearpt_inner(
    positn: [f64; 3],
    a: f64,
    b: f64,
    c: f64,
    require_finite_alt: bool,
) -> Result<NearPointRaw, BodyFrameError> {
    let raw_axis = [a, b, c];
    let iorder = orderd_3(raw_axis);
    let orig_axis = [
        raw_axis[iorder[0]],
        raw_axis[iorder[1]],
        raw_axis[iorder[2]],
    ];
    let orig_point = [positn[iorder[0]], positn[iorder[1]], positn[iorder[2]]];
    let toobig = (f64::MAX / 100.0).sqrt();

    let scale = 1.0 / orig_axis[0];
    let inv_scale = 1.0 / scale;
    let axis = [
        orig_axis[0] * scale,
        orig_axis[1] * scale,
        orig_axis[2] * scale,
    ];
    let point = [
        orig_point[0] * scale,
        orig_point[1] * scale,
        orig_point[2] * scale,
    ];
    let axisqr = [axis[0] * axis[0], axis[1] * axis[1], axis[2] * axis[2]];
    let pre_ok = spicelib_range_ok(
        Some([a, b, c]),
        &orig_point,
        &[
            (true, scale),
            (true, inv_scale),
            (true, axis[0]),
            (true, axis[1]),
            (true, axis[2]),
            (true, axisqr[0]),
            (true, axisqr[1]),
            (true, axisqr[2]),
            (orig_point[0] != 0.0, point[0]),
            (orig_point[1] != 0.0, point[1]),
            (orig_point[2] != 0.0, point[2]),
        ],
    ) && axis[1] <= toobig
        && axis[2] <= toobig
        && (0..3).all(|i| axis[i].sqrt() * point[i].abs().sqrt() <= toobig);

    if pre_ok {
        if let Some((raw_bestpt, bestht)) = nearpt_spicelib_core(axis, point)? {
            let bestpt = [
                raw_bestpt[0] * inv_scale,
                raw_bestpt[1] * inv_scale,
                raw_bestpt[2] * inv_scale,
            ];
            let mut npoint = [0.0; 3];
            for i in 0..3 {
                npoint[iorder[i]] = bestpt[i];
            }
            let alt = bestht / scale;
            if spicelib_range_ok(
                Some([a, b, c]),
                &[
                    raw_bestpt[0],
                    raw_bestpt[1],
                    raw_bestpt[2],
                    bestht,
                    npoint[0],
                    npoint[1],
                    npoint[2],
                    alt,
                ],
                &[
                    (raw_bestpt[0] != 0.0, bestpt[0]),
                    (raw_bestpt[1] != 0.0, bestpt[1]),
                    (raw_bestpt[2] != 0.0, bestpt[2]),
                    (bestht != 0.0, alt),
                ],
            ) {
                return Ok(NearPointRaw {
                    point: npoint,
                    altitude: Some(alt),
                    normal: None,
                    normal_s: None,
                });
            }
        }
    }

    nearpt_scaled(orig_point, orig_axis, iorder, require_finite_alt)
}

/// Core normalized SPICELIB `NEARPT` iteration on `axis` (`axis[0] ~= 1`) and
/// `point` already validated against [`spicelib_range_ok`] and SPICELIB's
/// `toobig` guard. Returns `Ok(None)` if an intermediate leaves normal range
/// so [`nearpt_inner`] falls back to [`nearpt_scaled`].
fn nearpt_spicelib_core(
    axis: [f64; 3],
    mut point: [f64; 3],
) -> Result<Option<([f64; 3], f64)>, BodyFrameError> {
    let orignl = point;
    let pnorm = vnorm(point);
    let axisqr = [axis[0] * axis[0], axis[1] * axis[1], axis[2] * axis[2]];
    let mut snglpt = 4_usize;
    let mut solutn = 1_usize;
    let mut solvng = true;
    let mut sign = 1.0;
    let mut bestpt = [0.0; 3];
    let mut bestht = 0.0;
    let mut olderr = 0.0;

    while solvng {
        let mut copy = point;
        for i in 0..3 {
            if point[i] * 0.5 + axis[i] == axis[i] || point[i] * 0.5 - axis[i] == -axis[i] {
                point[i] = 0.0;
            }
        }

        let d0 = point[0] / axis[0];
        let d1 = point[1] / axis[1];
        let d2 = point[2] / axis[2];
        let s0 = d0 * d0;
        let s1 = d1 * d1;
        let s2 = d2 * d2;
        if !spicelib_range_ok(
            None,
            &point,
            &[
                (point[0] != 0.0, d0),
                (point[1] != 0.0, d1),
                (point[2] != 0.0, d2),
                (point[0] != 0.0, s0),
                (point[1] != 0.0, s1),
                (point[2] != 0.0, s2),
            ],
        ) {
            return Ok(None);
        }
        let mut q = s0 + s1 + s2 - 1.0;
        if solutn == 1 {
            sign = if q >= 0.0 { 1.0 } else { -1.0 };
        }

        let mut inside;
        let mut lower;
        let mut upper;
        let mut lambda;

        if q == 0.0 {
            lower = 0.0;
            upper = 0.0;
            lambda = 0.0;
            inside = false;
        } else if q > 0.0 {
            let mut tlambd = [0.0; 3];
            for i in 0..3 {
                tlambd[i] = (point[i].abs() * 0.5 - axis[i]) * axis[i];
            }
            lower = 0.0_f64.max(tlambd[0]).max(tlambd[1]).max(tlambd[2]);
            upper = (axis[0] * point[0])
                .abs()
                .max((axis[1] * point[1]).abs())
                .max((axis[2] * point[2]).abs())
                * 2.0;
            lambda = upper;
            inside = false;
        } else {
            inside = true;
            snglpt = 4;
            for i in (0..3).rev() {
                if point[i] != 0.0 {
                    snglpt = i + 1;
                }
            }
            if snglpt <= 3 {
                let mut tlambd = [0.0; 3];
                for i in 0..3 {
                    if point[i] == 0.0 {
                        tlambd[i] = -axisqr[2];
                    } else {
                        tlambd[i] = axis[i] * (point[i].abs() * 0.5 - axis[i]);
                    }
                }
                lambda = tlambd[0].max(tlambd[1]).max(tlambd[2]);
                lower = lambda;
                upper = lower.max(0.0);
            } else {
                if copy[0] < 0.0 {
                    point[0] = -axis[0];
                    copy[0] = -axis[0];
                } else {
                    point[0] = axis[0];
                    copy[0] = axis[0];
                }
                copy[1] = 0.0;
                copy[2] = 0.0;
                upper = 0.0;
                lower = 0.0;
                lambda = 0.0;
                q = 0.0;
                inside = false;
            }
        }

        let Some(term) = nearpt_terms(point, axis, lambda, inside)? else {
            return Ok(None);
        };
        let (mut qlower, mut qupper) = if !inside {
            (q, term[0] + term[1] + term[2] - 1.0)
        } else {
            (term[0] + term[1] + term[2] - 1.0, q)
        };
        qlower = 0.0_f64.max(qlower);
        qupper = 0.0_f64.min(qupper);
        lambda = upper;
        q = qupper;

        let mut itr = 0_usize;
        while upper - lower > 0.0 {
            itr += 1;
            if itr > NEARPT_MAX_ITER {
                return Err(BodyFrameError::NonFinite);
            }
            lower = lower.min(upper);
            qlower = 0.0_f64.max(qlower);
            qupper = 0.0_f64.min(qupper);
            if q == 0.0 {
                lower = lambda;
                upper = lambda;
            } else {
                if q < 0.0 {
                    upper = lambda;
                    qupper = q;
                } else {
                    lower = lambda;
                    qlower = q;
                }
                lambda = brcktd(lower * 0.5 + upper * 0.5, lower, upper);
            }
            if (lambda - lower).abs() <= NEARPT_BISECTION_TOL
                || (lambda - upper).abs() <= NEARPT_BISECTION_TOL
            {
                if qlower.abs() < qupper.abs() {
                    upper = lower;
                } else {
                    lower = upper;
                }
            }
            if upper - lower > 0.0 {
                let Some(t) = nearpt_terms(point, axis, lambda, inside)? else {
                    return Ok(None);
                };
                q = t[0] + t[1] + t[2] - 1.0;
            }
        }

        lambda = lower;
        let mut spoint = [0.0; 3];
        for i in 0..3 {
            if point[i] == 0.0 {
                spoint[i] = 0.0;
            } else {
                let denom = lambda / axisqr[i] + 1.0;
                if denom <= 0.0 {
                    return Err(BodyFrameError::NonFinite);
                }
                spoint[i] = copy[i] / denom;
                if !spicelib_range_ok(None, &[denom], &[(true, spoint[i])]) {
                    return Ok(None);
                }
            }
        }

        if inside && (snglpt == 2 || snglpt == 3) {
            let mut extra = false;
            let mut epoint = [0.0; 3];
            if axis[0] != axis[snglpt - 1]
                && point[1].abs() <= axis[1] - axisqr[0] / axis[1]
                && point[2].abs() <= axis[2] - axisqr[0] / axis[2]
            {
                if axis[0] == axis[1] {
                    let denom3 = 1.0 - axisqr[0] / axisqr[2];
                    if denom3 > 0.0 {
                        epoint[1] = 0.0;
                        epoint[2] = point[2] / denom3;
                        let e1 = epoint[1] / axis[1];
                        let e2 = epoint[2] / axis[2];
                        let temp = 1.0 - e1 * e1 - e2 * e2;
                        if temp > 0.0 {
                            epoint[0] = axis[0] * 0.0_f64.max(temp).sqrt();
                            if !spicelib_range_ok(
                                None,
                                &[denom3, temp, epoint[0], epoint[2]],
                                &[(point[2] != 0.0, epoint[2]), (point[2] != 0.0, e2 * e2)],
                            ) {
                                return Ok(None);
                            }
                            extra = true;
                        }
                    }
                } else {
                    let denom2 = 1.0 - axisqr[0] / axisqr[1];
                    let denom3 = 1.0 - axisqr[0] / axisqr[2];
                    if denom2 > 0.0 && denom3 > 0.0 {
                        epoint[1] = point[1] / denom2;
                        epoint[2] = point[2] / denom3;
                        let e1 = epoint[1] / axis[1];
                        let e2 = epoint[2] / axis[2];
                        let temp = 1.0 - e1 * e1 - e2 * e2;
                        if temp > 0.0 {
                            epoint[0] = axis[0] * temp.sqrt();
                            if !spicelib_range_ok(
                                None,
                                &[denom2, denom3, temp, epoint[0], epoint[1], epoint[2]],
                                &[
                                    (point[1] != 0.0, epoint[1]),
                                    (point[2] != 0.0, epoint[2]),
                                    (point[1] != 0.0, e1 * e1),
                                    (point[2] != 0.0, e2 * e2),
                                ],
                            ) {
                                return Ok(None);
                            }
                            extra = true;
                        }
                    }
                }
            }
            if extra && vdist(epoint, point) < vdist(spoint, point) {
                spoint = epoint;
            }
        }

        if solutn == 1 {
            point = spoint;
            bestpt = spoint;
            bestht = vdist(bestpt, orignl);
        } else if solutn == 2 {
            let height = sign * vdist(spoint, orignl);
            let normal = surfnm_raw(axis[0], axis[1], axis[2], spoint);
            let err = [
                orignl[0] - (spoint[0] + height * normal[0]),
                orignl[1] - (spoint[1] + height * normal[1]),
                orignl[2] - (spoint[2] + height * normal[2]),
            ];
            let mut errp = vperp(err, normal);
            if errp == [0.0; 3] {
                solvng = false;
            }
            if sign >= 0.0 {
                if pnorm == 0.0 {
                    return Err(BodyFrameError::NonFinite);
                }
                if solvng {
                    let s = vnorm(spoint) / pnorm;
                    errp = [errp[0] * s, errp[1] * s, errp[2] * s];
                }
            }
            point = [
                spoint[0] + errp[0],
                spoint[1] + errp[1],
                spoint[2] + errp[2],
            ];
            if spoint == point {
                solvng = false;
            }
            olderr = vnorm(err);
            bestht = height;
            bestpt = spoint;
        } else {
            let height = sign * vdist(spoint, orignl);
            let normal = surfnm_raw(axis[0], axis[1], axis[2], spoint);
            let err = [
                orignl[0] - (spoint[0] + height * normal[0]),
                orignl[1] - (spoint[1] + height * normal[1]),
                orignl[2] - (spoint[2] + height * normal[2]),
            ];
            let newerr = if err == [0.0; 3] {
                solvng = false;
                0.0
            } else {
                vnorm(err)
            };
            if newerr < olderr {
                olderr = newerr;
                bestht = height;
                bestpt = spoint;
                if solutn <= 6 {
                    let mut errp = vperp(err, normal);
                    if errp == [0.0; 3] {
                        solvng = false;
                    }
                    if sign >= 0.0 {
                        if pnorm == 0.0 {
                            return Err(BodyFrameError::NonFinite);
                        }
                        if solvng {
                            let s = vnorm(spoint) / pnorm;
                            errp = [errp[0] * s, errp[1] * s, errp[2] * s];
                        }
                    }
                    point = [
                        spoint[0] + errp[0],
                        spoint[1] + errp[1],
                        spoint[2] + errp[2],
                    ];
                    if spoint == point {
                        solvng = false;
                    }
                }
            } else {
                solvng = false;
            }
        }

        solutn += 1;
        solvng = solvng && solutn <= 6;
    }

    Ok(Some((bestpt, bestht)))
}

/// 128-bit binary floating-point value `(-1)^neg * mant * 2^exp` (`mant == 0`
/// or `mant >= 1 << 127`) used inside [`nearpt_scaled`] to prevent catastrophic
/// cancellation in `sum_i (e_i * p_i / (s + d_i))^2 - 1` on high-aspect-ratio
/// oblate, prolate, and triaxial ellipsoids at arbitrary longitudes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct WideFloat {
    neg: bool,
    mant: u128,
    exp: i64,
}

#[inline]
fn wide_mul_u128(a: u128, b: u128) -> (u128, u128) {
    let a_lo = (a as u64) as u128;
    let a_hi = a >> 64;
    let b_lo = (b as u64) as u128;
    let b_hi = b >> 64;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let (mid1, c1) = (p0 >> 64).overflowing_add((p1 as u64) as u128);
    let (mid2, c2) = mid1.overflowing_add((p2 as u64) as u128);
    let lo = (p0 & 0xffff_ffff_ffff_ffff) | (mid2 << 64);
    let carry = (mid2 >> 64) + u128::from(c1) + u128::from(c2);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + carry;
    (hi, lo)
}

impl WideFloat {
    const ZERO: Self = Self {
        neg: false,
        mant: 0,
        exp: 0,
    };
    const ONE: Self = Self {
        neg: false,
        mant: 1u128 << 127,
        exp: -127,
    };

    #[inline]
    fn from_f64(x: f64) -> Self {
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let bexp = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1u64 << 52) - 1);
        if bexp == 0 {
            if frac == 0 {
                Self::ZERO
            } else {
                let v = u128::from(frac);
                let lz = v.leading_zeros();
                Self {
                    neg,
                    mant: v << lz,
                    exp: -1074 - i64::from(lz),
                }
            }
        } else {
            let sig = u128::from((1u64 << 52) | frac);
            Self {
                neg,
                mant: sig << 75,
                exp: bexp - 1150,
            }
        }
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.mant == 0
    }

    #[inline]
    fn neg(self) -> Self {
        if self.mant == 0 {
            Self::ZERO
        } else {
            Self {
                neg: !self.neg,
                ..self
            }
        }
    }

    #[inline]
    fn half(self) -> Self {
        if self.mant == 0 {
            Self::ZERO
        } else {
            Self {
                exp: self.exp - 1,
                ..self
            }
        }
    }

    #[inline]
    fn double(self) -> Self {
        if self.mant == 0 {
            Self::ZERO
        } else {
            Self {
                exp: self.exp + 1,
                ..self
            }
        }
    }

    #[inline]
    fn gt_pos(self, other: Self) -> bool {
        if self.mant == 0 || self.neg {
            return false;
        }
        if other.mant == 0 || other.neg {
            return true;
        }
        self.exp > other.exp || (self.exp == other.exp && self.mant > other.mant)
    }

    #[inline]
    fn cmp_abs(self, other: Self) -> core::cmp::Ordering {
        match (self.mant == 0, other.mant == 0) {
            (true, true) => core::cmp::Ordering::Equal,
            (true, false) => core::cmp::Ordering::Less,
            (false, true) => core::cmp::Ordering::Greater,
            (false, false) => self.exp.cmp(&other.exp).then(self.mant.cmp(&other.mant)),
        }
    }

    fn add(self, other: Self) -> Self {
        if self.mant == 0 {
            return other;
        }
        if other.mant == 0 {
            return self;
        }
        let (hi, lo) = if self.cmp_abs(other) != core::cmp::Ordering::Less {
            (self, other)
        } else {
            (other, self)
        };
        let diff = hi.exp - lo.exp;
        if diff >= 128 {
            return hi;
        }
        let shifted = lo.mant >> (diff as u32);
        if hi.neg == lo.neg {
            let (sum, carry) = hi.mant.overflowing_add(shifted);
            if carry {
                Self {
                    neg: hi.neg,
                    mant: (1u128 << 127) | (sum >> 1),
                    exp: hi.exp + 1,
                }
            } else {
                Self {
                    neg: hi.neg,
                    mant: sum,
                    exp: hi.exp,
                }
            }
        } else {
            let diff_m = hi.mant - shifted;
            if diff_m == 0 {
                Self::ZERO
            } else {
                let lz = diff_m.leading_zeros();
                Self {
                    neg: hi.neg,
                    mant: diff_m << lz,
                    exp: hi.exp - i64::from(lz),
                }
            }
        }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    fn mul(self, other: Self) -> Self {
        if self.mant == 0 || other.mant == 0 {
            return Self::ZERO;
        }
        let (hi, lo) = wide_mul_u128(self.mant, other.mant);
        let neg = self.neg ^ other.neg;
        if hi >= (1u128 << 127) {
            Self {
                neg,
                mant: hi,
                exp: self.exp + other.exp + 128,
            }
        } else {
            Self {
                neg,
                mant: (hi << 1) | (lo >> 127),
                exp: self.exp + other.exp + 127,
            }
        }
    }

    fn div(self, other: Self) -> Self {
        if self.mant == 0 {
            return Self::ZERO;
        }
        if self.mant == other.mant {
            return Self {
                neg: self.neg ^ other.neg,
                mant: 1u128 << 127,
                exp: self.exp - other.exp - 127,
            };
        }
        if other.mant == (1u128 << 127) {
            return Self {
                neg: self.neg ^ other.neg,
                mant: self.mant,
                exp: self.exp - other.exp - 127,
            };
        }
        let two = Self {
            neg: false,
            mant: 1u128 << 127,
            exp: -126,
        };
        let b_norm = Self {
            neg: false,
            mant: other.mant,
            exp: -127,
        };
        let b_f64 = libm::ldexp((other.mant >> 75) as f64, -52);
        let r0 = Self::from_f64(1.0 / b_f64);
        let r1 = r0.mul(two.sub(b_norm.mul(r0)));
        let r2 = r1.mul(two.sub(b_norm.mul(r1)));
        let a_norm = Self {
            neg: false,
            mant: self.mant,
            exp: -127,
        };
        let q = a_norm.mul(r2);
        Self {
            neg: self.neg ^ other.neg,
            mant: q.mant,
            exp: q.exp + (self.exp - other.exp),
        }
    }

    fn sqrt(self) -> Self {
        if self.mant == 0 || self.neg {
            return Self::ZERO;
        }
        let (x, half_exp) = if (self.exp & 1) != 0 {
            (
                Self {
                    neg: false,
                    mant: self.mant,
                    exp: -127,
                },
                (self.exp + 127) / 2,
            )
        } else {
            (
                Self {
                    neg: false,
                    mant: self.mant,
                    exp: -126,
                },
                (self.exp + 126) / 2,
            )
        };
        let s0 = Self::from_f64(x.to_f64().sqrt());
        let s0_sq = s0.mul(s0);
        if s0_sq.mant == x.mant && s0_sq.exp == x.exp {
            return Self {
                neg: false,
                mant: s0.mant,
                exp: s0.exp + half_exp,
            };
        }
        let s1 = s0.add(x.div(s0)).half();
        let s2 = s1.add(x.div(s1)).half();
        Self {
            neg: false,
            mant: s2.mant,
            exp: s2.exp + half_exp,
        }
    }

    #[inline]
    fn clamp_unit(self) -> Self {
        if self.mant != 0 && self.cmp_abs(Self::ONE) == core::cmp::Ordering::Greater {
            if self.neg {
                Self::ONE.neg()
            } else {
                Self::ONE
            }
        } else {
            self
        }
    }

    fn to_scaled_f64(self) -> ScaledF64 {
        if self.mant == 0 {
            return ScaledF64::ZERO;
        }
        let mut sig = (self.mant >> 75) as u64;
        let rem = self.mant & ((1u128 << 75) - 1);
        let half = 1u128 << 74;
        let mut e = self.exp + 128;
        if rem > half || (rem == half && (sig & 1) != 0) {
            sig += 1;
            if sig == (1u64 << 53) {
                sig >>= 1;
                e += 1;
            }
        }
        let bits = (u64::from(self.neg) << 63) | (1022u64 << 52) | (sig & ((1u64 << 52) - 1));
        ScaledF64 {
            m: f64::from_bits(bits),
            e: e as i32,
        }
    }

    fn to_f64(self) -> f64 {
        if self.mant == 0 {
            return 0.0;
        }
        let mut ue = self.exp + 127;
        if ue > 1023 {
            return if self.neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if ue < -1075 {
            return 0.0;
        }
        let sign_bit = u64::from(self.neg) << 63;
        if ue >= -1022 {
            let mut sig = (self.mant >> 75) as u64;
            let rem = self.mant & ((1u128 << 75) - 1);
            let half = 1u128 << 74;
            if rem > half || (rem == half && (sig & 1) != 0) {
                sig += 1;
                if sig == (1u64 << 53) {
                    sig >>= 1;
                    ue += 1;
                    if ue > 1023 {
                        return if self.neg {
                            f64::NEG_INFINITY
                        } else {
                            f64::INFINITY
                        };
                    }
                }
            }
            let bits = sign_bit | (((ue + 1023) as u64) << 52) | (sig & ((1u64 << 52) - 1));
            f64::from_bits(bits)
        } else {
            let shift = (-1074 - self.exp) as u32;
            let mut sig = if shift >= 128 {
                if self.mant > (1u128 << 127) {
                    1u64
                } else {
                    0u64
                }
            } else {
                let mut s = (self.mant >> shift) as u64;
                let rem = self.mant & ((1u128 << shift) - 1);
                let half = 1u128 << (shift - 1);
                if rem > half || (rem == half && (s & 1) != 0) {
                    s += 1;
                }
                s
            };
            if sig == (1u64 << 52) {
                sig = 0;
                return f64::from_bits(sign_bit | (1u64 << 52) | sig);
            }
            f64::from_bits(sign_bit | sig)
        }
    }

    #[inline]
    fn from_vec3(v: [f64; 3]) -> [Self; 3] {
        [
            Self::from_f64(v[0]),
            Self::from_f64(v[1]),
            Self::from_f64(v[2]),
        ]
    }

    #[inline]
    fn abs(self) -> Self {
        Self { neg: false, ..self }
    }
}

fn wide_sum3(a: WideFloat, b: WideFloat, c: WideFloat) -> WideFloat {
    let mut terms = [a, b, c];
    let key = |t: WideFloat| if t.is_zero() { i64::MIN } else { t.exp };
    if key(terms[0]) < key(terms[1]) {
        terms.swap(0, 1);
    }
    if key(terms[1]) < key(terms[2]) {
        terms.swap(1, 2);
    }
    if key(terms[0]) < key(terms[1]) {
        terms.swap(0, 1);
    }
    terms[0].add(terms[1]).add(terms[2])
}

fn wide_sum4(a: WideFloat, b: WideFloat, c: WideFloat, d: WideFloat) -> WideFloat {
    let mut terms = [a, b, c, d];
    for i in 1..4 {
        let mut j = i;
        while j > 0 && terms[j - 1].cmp_abs(terms[j]) == core::cmp::Ordering::Less {
            terms.swap(j - 1, j);
            j -= 1;
        }
    }
    terms[0].add(terms[1]).add(terms[2]).add(terms[3])
}

fn wide_dot(a: [WideFloat; 3], b: [WideFloat; 3]) -> WideFloat {
    wide_sum3(a[0].mul(b[0]), a[1].mul(b[1]), a[2].mul(b[2]))
}

fn wide_cross(a: [WideFloat; 3], b: [WideFloat; 3]) -> [WideFloat; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

fn wide_mxv(m: &Mat3, v: [WideFloat; 3]) -> [WideFloat; 3] {
    [
        wide_sum3(
            WideFloat::from_f64(m[0][0]).mul(v[0]),
            WideFloat::from_f64(m[0][1]).mul(v[1]),
            WideFloat::from_f64(m[0][2]).mul(v[2]),
        ),
        wide_sum3(
            WideFloat::from_f64(m[1][0]).mul(v[0]),
            WideFloat::from_f64(m[1][1]).mul(v[1]),
            WideFloat::from_f64(m[1][2]).mul(v[2]),
        ),
        wide_sum3(
            WideFloat::from_f64(m[2][0]).mul(v[0]),
            WideFloat::from_f64(m[2][1]).mul(v[1]),
            WideFloat::from_f64(m[2][2]).mul(v[2]),
        ),
    ]
}

fn wide_mtxv(m: &Mat3, v: [WideFloat; 3]) -> [WideFloat; 3] {
    [
        wide_sum3(
            WideFloat::from_f64(m[0][0]).mul(v[0]),
            WideFloat::from_f64(m[1][0]).mul(v[1]),
            WideFloat::from_f64(m[2][0]).mul(v[2]),
        ),
        wide_sum3(
            WideFloat::from_f64(m[0][1]).mul(v[0]),
            WideFloat::from_f64(m[1][1]).mul(v[1]),
            WideFloat::from_f64(m[2][1]).mul(v[2]),
        ),
        wide_sum3(
            WideFloat::from_f64(m[0][2]).mul(v[0]),
            WideFloat::from_f64(m[1][2]).mul(v[1]),
            WideFloat::from_f64(m[2][2]).mul(v[2]),
        ),
    ]
}

fn wide_norm3(v: [WideFloat; 3]) -> WideFloat {
    let z0 = v[0].is_zero();
    let z1 = v[1].is_zero();
    let z2 = v[2].is_zero();
    match (z0, z1, z2) {
        (true, true, true) => WideFloat::ZERO,
        (false, true, true) => WideFloat { neg: false, ..v[0] },
        (true, false, true) => WideFloat { neg: false, ..v[1] },
        (true, true, false) => WideFloat { neg: false, ..v[2] },
        _ => wide_sum3(v[0].mul(v[0]), v[1].mul(v[1]), v[2].mul(v[2])).sqrt(),
    }
}

/// Overflow- and underflow-safe triaxial ellipsoid nearest-point solver in
/// 128-bit [`WideFloat`] arithmetic, solving the shifted 1D secular equation
/// `G(s) = sum_i (e_i * p_i / (s + d_i))^2 - 1 = 0` with `s = t + e_0^2 >= 0`
/// and `d_i = e_i^2 - e_0^2 = (e_i - e_0) * (e_i + e_0) >= 0`.
fn nearpt_scaled(
    orig_point: [f64; 3],
    orig_axis: [f64; 3],
    iorder: [usize; 3],
    require_finite_alt: bool,
) -> Result<NearPointRaw, BodyFrameError> {
    let signs = [
        if orig_point[0] < 0.0 { -1.0 } else { 1.0 },
        if orig_point[1] < 0.0 { -1.0 } else { 1.0 },
        if orig_point[2] < 0.0 { -1.0 } else { 1.0 },
    ];
    let p = [
        orig_point[0].abs(),
        orig_point[1].abs(),
        orig_point[2].abs(),
    ];
    let e = orig_axis; // 0 < e[0] <= e[1] <= e[2]

    let finalize_with_dist = |x_abs: [f64; 3],
                              n_w: [WideFloat; 3],
                              dist_w: WideFloat,
                              alt_sign: f64|
     -> Result<NearPointRaw, BodyFrameError> {
        let mut npoint = [0.0; 3];
        for i in 0..3 {
            let v = if x_abs[i] == 0.0 {
                0.0
            } else {
                signs[i] * x_abs[i]
            };
            if !v.is_finite() {
                return Err(BodyFrameError::NonFinite);
            }
            npoint[iorder[i]] = v;
        }
        let mut n_ordered = [ScaledF64::ZERO; 3];
        for i in 0..3 {
            if !n_w[i].is_zero() {
                let signed = if signs[i] < 0.0 { n_w[i].neg() } else { n_w[i] };
                n_ordered[iorder[i]] = signed.to_scaled_f64();
            }
        }
        let unit_s = scaled_vhat_s(n_ordered).ok_or(BodyFrameError::NonFinite)?;
        let normal = unit_s.map(ScaledF64::to_f64);
        if normal == [0.0; 3] || !normal.iter().all(|x| x.is_finite()) {
            return Err(BodyFrameError::NonFinite);
        }
        let alt = if dist_w.is_zero() {
            0.0
        } else {
            alt_sign * dist_w.to_f64()
        };
        if alt.is_finite() {
            Ok(NearPointRaw {
                point: npoint,
                altitude: Some(alt),
                normal: Some(normal),
                normal_s: Some(n_ordered),
            })
        } else if require_finite_alt {
            Err(BodyFrameError::NonFinite)
        } else {
            Ok(NearPointRaw {
                point: npoint,
                altitude: None,
                normal: Some(normal),
                normal_s: Some(n_ordered),
            })
        }
    };

    // Exact origin: nearest point lies on the shortest semi-axis (+e[0]), matching SPICELIB.
    if p == [0.0; 3] {
        return finalize_with_dist(
            [e[0], 0.0, 0.0],
            [WideFloat::ONE, WideFloat::ZERO, WideFloat::ZERO],
            WideFloat::from_f64(e[0]),
            -1.0,
        );
    }

    let e_w = [
        WideFloat::from_f64(e[0]),
        WideFloat::from_f64(e[1]),
        WideFloat::from_f64(e[2]),
    ];
    let p_w = [
        WideFloat::from_f64(p[0]),
        WideFloat::from_f64(p[1]),
        WideFloat::from_f64(p[2]),
    ];

    // Sphere (`e[0] == e[1] == e[2]`): exact closed form in WideFloat.
    if e[0] == e[2] {
        let r_w = wide_norm3(p_w);
        let x_abs = [
            p_w[0].div(r_w).clamp_unit().mul(e_w[0]).to_f64(),
            p_w[1].div(r_w).clamp_unit().mul(e_w[0]).to_f64(),
            p_w[2].div(r_w).clamp_unit().mul(e_w[0]).to_f64(),
        ];
        let (dist_w, alt_sign) = if e_w[0].gt_pos(r_w) {
            (e_w[0].sub(r_w), -1.0)
        } else {
            (r_w.sub(e_w[0]), 1.0)
        };
        return finalize_with_dist(x_abs, p_w, dist_w, alt_sign);
    }

    let e0_sq = e_w[0].mul(e_w[0]);
    let d_w = [
        WideFloat::ZERO,
        e_w[1].sub(e_w[0]).mul(e_w[1].add(e_w[0])),
        e_w[2].sub(e_w[0]).mul(e_w[2].add(e_w[0])),
    ];
    let ep_w = [e_w[0].mul(p_w[0]), e_w[1].mul(p_w[1]), e_w[2].mul(p_w[2])];
    let e_p_minus_e = [
        e_w[0].mul(p_w[0].sub(e_w[0])),
        e_w[1].mul(p_w[1].sub(e_w[1])),
        e_w[2].mul(p_w[2].sub(e_w[2])),
    ];
    let in_sterbenz =
        |i: usize| -> bool { !e_w[i].half().gt_pos(p_w[i]) && !p_w[i].gt_pos(e_w[i].double()) };
    let axis_lower_bound = |i: usize| -> WideFloat {
        if d_w[i].is_zero() {
            ep_w[i]
        } else if in_sterbenz(i) {
            e_p_minus_e[i].add(e0_sq)
        } else {
            ep_w[i].sub(d_w[i])
        }
    };

    let eval_g_and_neg_dg = |s: WideFloat| -> (WideFloat, WideFloat) {
        let mut w = [WideFloat::ZERO; 3];
        let mut den = [WideFloat::ZERO; 3];
        for i in 0..3 {
            den[i] = s.add(d_w[i]);
            if p[i] > 0.0 {
                w[i] = ep_w[i].div(den[i]);
            }
        }
        let mut k = 0_usize;
        if w[1].gt_pos(w[k]) {
            k = 1;
        }
        if w[2].gt_pos(w[k]) {
            k = 2;
        }
        let g = if w[k].is_zero() {
            WideFloat::ONE.neg()
        } else {
            let mut terms = [WideFloat::ZERO; 3];
            for i in 0..3 {
                terms[i] = if i == k {
                    let near_one = !WideFloat::ONE.half().gt_pos(w[k])
                        && !w[k].gt_pos(WideFloat::ONE.double());
                    if !near_one {
                        w[k].mul(w[k]).sub(WideFloat::ONE)
                    } else {
                        let num = if d_w[k].is_zero() {
                            ep_w[k].sub(s)
                        } else if in_sterbenz(k) {
                            wide_sum3(e_p_minus_e[k], e0_sq, s.neg())
                        } else {
                            wide_sum3(ep_w[k], d_w[k].neg(), s.neg())
                        };
                        num.div(den[k]).mul(w[k].add(WideFloat::ONE))
                    }
                } else {
                    w[i].mul(w[i])
                };
            }
            wide_sum3(terms[0], terms[1], terms[2])
        };
        let mut dg_terms = [WideFloat::ZERO; 3];
        for i in 0..3 {
            if !w[i].is_zero() {
                dg_terms[i] = w[i].mul(w[i]).div(den[i]);
            }
        }
        let neg_dg = wide_sum3(dg_terms[0], dg_terms[1], dg_terms[2]).double();
        (g, neg_dg)
    };

    let finalize_at_s = |s: WideFloat, alt_sign: f64| -> Result<NearPointRaw, BodyFrameError> {
        let mut x_abs = [0.0; 3];
        let mut n_w = [WideFloat::ZERO; 3];
        let mut diff_w = [WideFloat::ZERO; 3];
        let t_w = s.sub(e0_sq);
        for i in 0..3 {
            if p[i] > 0.0 {
                let den = s.add(d_w[i]);
                let w = ep_w[i].div(den).clamp_unit();
                x_abs[i] = e_w[i].mul(w).to_f64();
                n_w[i] = p_w[i].div(den);
                diff_w[i] = t_w.mul(p_w[i]).div(den);
            }
        }
        finalize_with_dist(x_abs, n_w, wide_norm3(diff_w), alt_sign)
    };

    let (g_surf, _) = eval_g_and_neg_dg(e0_sq);
    if g_surf.is_zero() {
        let n_w = [
            p_w[0].div(e_w[0].mul(e_w[0])),
            p_w[1].div(e_w[1].mul(e_w[1])),
            p_w[2].div(e_w[2].mul(e_w[2])),
        ];
        return finalize_with_dist(p, n_w, WideFloat::ZERO, 1.0);
    }

    let (alt_sign, mut lo, mut hi) = if !g_surf.neg {
        // Strictly outside the ellipsoid: unique root s > e_0^2.
        let mut lo = e0_sq;
        let mut max_ep = WideFloat::ZERO;
        for i in 0..3 {
            if p[i] > 0.0 {
                let lb = axis_lower_bound(i);
                if lb.gt_pos(lo) {
                    lo = lb;
                }
                if ep_w[i].gt_pos(max_ep) {
                    max_ep = ep_w[i];
                }
            }
        }
        let mut hi = max_ep.double();
        if !hi.gt_pos(lo) {
            hi = lo.double();
        }
        while !eval_g_and_neg_dg(hi).0.neg && !eval_g_and_neg_dg(hi).0.is_zero() {
            hi = hi.double();
        }
        let (g_lo, _) = eval_g_and_neg_dg(lo);
        if g_lo.is_zero() {
            return finalize_at_s(lo, 1.0);
        }
        if g_lo.neg {
            hi = lo;
            lo = e0_sq;
        }
        (1.0, lo, hi)
    } else {
        // Strictly inside the ellipsoid: root s in [0, e_0^2).
        let in_singular_subspace = p[0] == 0.0 && (e[0] < e[1] || p[1] == 0.0);
        if in_singular_subspace {
            let (g0, _) = eval_g_and_neg_dg(WideFloat::ZERO);
            if g0.neg || g0.is_zero() {
                // Inside or on the evolute: global minimum lies at s = 0 (t = -e_0^2).
                let w1 = if p[1] > 0.0 {
                    ep_w[1].div(d_w[1]).clamp_unit()
                } else {
                    WideFloat::ZERO
                };
                let w2 = if p[2] > 0.0 {
                    ep_w[2].div(d_w[2]).clamp_unit()
                } else {
                    WideFloat::ZERO
                };
                let w0 = if g0.neg {
                    g0.neg().sqrt().clamp_unit()
                } else {
                    WideFloat::ZERO
                };
                let x0_w = e_w[0].mul(w0);
                let x_abs = [
                    x0_w.to_f64(),
                    e_w[1].mul(w1).to_f64(),
                    e_w[2].mul(w2).to_f64(),
                ];
                let diff_w = [
                    x0_w,
                    if p[1] > 0.0 {
                        e0_sq.mul(p_w[1]).div(d_w[1])
                    } else {
                        WideFloat::ZERO
                    },
                    if p[2] > 0.0 {
                        e0_sq.mul(p_w[2]).div(d_w[2])
                    } else {
                        WideFloat::ZERO
                    },
                ];
                let n_w = [w0.div(e_w[0]), w1.div(e_w[1]), w2.div(e_w[2])];
                return finalize_with_dist(x_abs, n_w, wide_norm3(diff_w), -1.0);
            }
            let mut lo = WideFloat::ZERO;
            let mut hi = e0_sq;
            for i in 1..3 {
                if p[i] > 0.0 {
                    let lb = axis_lower_bound(i);
                    if lb.gt_pos(lo) && e0_sq.gt_pos(lb) {
                        lo = lb;
                    }
                }
            }
            if !lo.is_zero() {
                let (g_lo, _) = eval_g_and_neg_dg(lo);
                if g_lo.is_zero() {
                    return finalize_at_s(lo, -1.0);
                }
                if g_lo.neg {
                    hi = lo;
                    lo = WideFloat::ZERO;
                }
            }
            (-1.0, lo, hi)
        } else {
            let mut lo = WideFloat::ZERO;
            for i in 0..3 {
                if p[i] > 0.0 {
                    let lb = axis_lower_bound(i);
                    if lb.gt_pos(lo) {
                        lo = lb;
                    }
                }
            }
            let mut hi = e0_sq;
            if !hi.gt_pos(lo) || lo.is_zero() {
                lo = hi.half();
            }
            let mut g_lo = eval_g_and_neg_dg(lo).0;
            if g_lo.is_zero() {
                return finalize_at_s(lo, -1.0);
            }
            while g_lo.neg {
                hi = lo;
                lo = lo.half();
                g_lo = eval_g_and_neg_dg(lo).0;
                if g_lo.is_zero() {
                    return finalize_at_s(lo, -1.0);
                }
            }
            (-1.0, lo, hi)
        }
    };

    let mut s = if lo.is_zero() {
        let (g0, neg_dg0) = eval_g_and_neg_dg(WideFloat::ZERO);
        let step = g0.div(neg_dg0);
        if step.gt_pos(WideFloat::ZERO) && hi.gt_pos(step) {
            step
        } else {
            hi.half()
        }
    } else if hi.exp - lo.exp > 2 {
        lo.mul(hi).sqrt()
    } else {
        lo.add(hi).half()
    };

    for iter in 0..256 {
        let (g, neg_dg) = eval_g_and_neg_dg(s);
        if g.is_zero() {
            break;
        }
        if !g.neg {
            lo = s;
        } else {
            hi = s;
        }
        let arith_mid = lo.add(hi).half();
        if arith_mid == lo || arith_mid == hi {
            s = arith_mid;
            break;
        }
        let span = hi.sub(lo);
        if span.is_zero() || span.exp <= hi.exp - 108 {
            s = arith_mid;
            break;
        }
        if !lo.is_zero() && hi.exp - lo.exp > 2 {
            let geom_mid = lo.mul(hi).sqrt();
            s = if geom_mid.gt_pos(lo) && hi.gt_pos(geom_mid) {
                geom_mid
            } else {
                arith_mid
            };
        } else if iter % 3 != 2 && !neg_dg.is_zero() {
            let cand = if !g.neg {
                s.add(g.div(neg_dg))
            } else {
                s.sub(g.neg().div(neg_dg))
            };
            s = if cand.gt_pos(lo) && hi.gt_pos(cand) {
                cand
            } else {
                arith_mid
            };
        } else {
            s = arith_mid;
        }
    }

    finalize_at_s(s, alt_sign)
}

fn nearpt_terms(
    point: [f64; 3],
    axis: [f64; 3],
    lambda: f64,
    inside: bool,
) -> Result<Option<[f64; 3]>, BodyFrameError> {
    let mut term = [0.0; 3];
    for i in 0..3 {
        if point[i] == 0.0 {
            term[i] = 0.0;
        } else {
            let denom = axis[i] + lambda / axis[i];
            let trim = point[i].abs() * 0.5 > denom;
            let factor = if inside && trim {
                2.0
            } else {
                if denom == 0.0 {
                    return Err(BodyFrameError::NonFinite);
                }
                point[i] / denom
            };
            term[i] = factor * factor;
            if !spicelib_range_ok(None, &[denom], &[(true, factor), (true, term[i])]) {
                return Ok(None);
            }
        }
    }
    Ok(Some(term))
}
