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
//!   follow the exact definitions in [`crate::astro::bodies::observe`]: iterative
//!   retarded-time solution with constant-velocity light-cone fallback, solar
//!   gravitational light deflection, and special-relativistic Lorentz stellar
//!   aberration using the observer's full solar-system-barycentric velocity
//!   (body orbital velocity plus `(dR/dt)^T * r_site` from [`BodyOrientation`]).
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
    scaled_cross, scaled_dot, scaled_mtxv, scaled_mxv, scaled_norm_2, scaled_norm_3,
    scaled_recazl_cw_up, scaled_reclat, scaled_sum3, scaled_twovec_up_north, scaled_vhat_f64,
    scaled_vhat_s, scaled_vsep, spicelib_range_ok, twovec_up_north, vdist, vdot, vhat, vnorm,
    vperp, vsep, Mat3, ScaledF64,
};
use crate::astro::body_frames::{
    BodyFixedFrame, BodyFixedPositionKm, BodyFixedStateKm, BodyFrameError, BodyOrientation,
};
use crate::astro::constants::astro::{AU_KM, AU_M};
use crate::astro::constants::physics::SPEED_OF_LIGHT_M_S;
use crate::astro::constants::time::SECONDS_PER_DAY;
use crate::astro::constants::units::M_PER_KM;
use crate::astro::spk::{Spk, SpkError, SpkKernels};

const NAIF_SSB: i32 = 0;
const NAIF_J2000: i32 = 1;
const NAIF_SUN: i32 = 10;

const C_AU_DAY: f64 = SPEED_OF_LIGHT_M_S * SECONDS_PER_DAY / AU_M;
const LIGHT_TIME_TOLERANCE_DAYS: f64 = 1.0e-12;
const LIGHT_TIME_ITERATIONS: usize = 10;
const SOLAR_GM_M3_S2: f64 = 1.327_124_400_179_87e20;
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
        validate_finite(longitude_east_rad, "longitude_east_rad")?;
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
        validate_finite(longitude_east_deg, "longitude_east_deg")?;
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
    validate_finite(coords.longitude_east_rad, "longitude_east_rad")?;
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
    validate_finite(longitude_east_rad, "longitude_east_rad")?;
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
        validate_finite(longitude_rad, "longitude_rad")?;
        validate_latitude_rad(latitude_rad, "latitude_rad")?;
        validate_finite(altitude_km, "altitude_km")?;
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
        validate_finite(longitude_deg, "longitude_deg")?;
        if !latitude_deg.is_finite() || !(-90.0..=90.0).contains(&latitude_deg) {
            return Err(BodyFrameError::InvalidInput {
                field: "latitude_deg",
                reason: "must be finite and within [-90, 90]",
            });
        }
        validate_finite(altitude_km, "altitude_km")?;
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
    validate_finite(coords.longitude_rad, "longitude_rad")?;
    validate_latitude_rad(coords.latitude_rad, "latitude_rad")?;
    validate_finite(coords.altitude_km, "altitude_km")?;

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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct BodyObserveOptions {
    /// Solve the iterative light-time (retarded-time) equation for the target
    /// position. Defaults to `true`.
    pub light_time: bool,
    /// Apply solar gravitational light deflection as in
    /// [`crate::astro::bodies::observe`]. Defaults to `true`.
    pub deflection: bool,
    /// Apply special-relativistic Lorentz stellar aberration using the
    /// observer's solar-system-barycentric velocity as in
    /// [`crate::astro::bodies::observe`]. Defaults to `true`.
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
    /// An input or intermediate value was not finite (e.g. observer speed `>= c`).
    #[error("non-finite body-surface observation input or intermediate")]
    NonFinite,
    /// The observation geometry collapsed to a zero-length direction or had no
    /// valid light-cone solution.
    #[error("degenerate body-surface observation geometry")]
    DegenerateGeometry,
}

/// Observe `target` from `observer` at `orientation.et_tdb_s` with light time,
/// solar gravitational deflection, and special-relativistic stellar aberration
/// matching [`crate::astro::bodies::observe`].
///
/// The observer's [`BodyFixedFrame`] must match `orientation.frame`; otherwise
/// [`BodyObserveError::BodyFrame`] wrapping [`BodyFrameError::FrameMismatch`]
/// is returned.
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

    if let BodyTarget::DirectBarycentricStates {
        observer_body_position_km,
        observer_body_velocity_km_s,
        target_position_km,
        target_velocity_km_s,
        sun_position_km,
    } = target
    {
        validate_obs_vec3(observer_body_position_km)?;
        validate_obs_vec3(observer_body_velocity_km_s)?;
        validate_obs_vec3(target_position_km)?;
        validate_obs_vec3(target_velocity_km_s)?;
        if let Some(sun_km) = sun_position_km {
            validate_obs_vec3(sun_km)?;
        }
        if let Some(obs) = try_observe_direct_fast(
            observer,
            orientation,
            observer_body_position_km,
            observer_body_velocity_km_s,
            target_position_km,
            target_velocity_km_s,
            sun_position_km,
            options,
        ) {
            return Ok(obs);
        }
        return observe_direct_scaled(
            observer,
            orientation,
            observer_body_position_km,
            observer_body_velocity_km_s,
            target_position_km,
            target_velocity_km_s,
            sun_position_km,
            options,
        );
    }

    // Site position and velocity in body-centered ICRF/J2000 (v_site_fixed = 0).
    let site_icrf = orientation.body_fixed_to_icrf_state(BodyFixedStateKm::new(
        observer.frame,
        observer.position_km,
        [0.0; 3],
    )?)?;
    let body_id = observer.frame.center_body_id();
    let et = orientation.et_tdb_s;

    let (body_pos_au, body_vel_au_day) = match target {
        BodyTarget::Spk { kernel, .. } | BodyTarget::BarycentricState { kernel, .. } => {
            spk_barycentric_au(SpkSource::Single(kernel), body_id, et)?
        }
        BodyTarget::SpkKernels { kernels, .. } => {
            spk_barycentric_au(SpkSource::Kernels(kernels), body_id, et)?
        }
        BodyTarget::DirectBarycentricStates {
            observer_body_position_km,
            observer_body_velocity_km_s,
            ..
        } => {
            validate_obs_vec3(observer_body_position_km)?;
            validate_obs_vec3(observer_body_velocity_km_s)?;
            (
                km_to_au(observer_body_position_km),
                km_s_to_au_day(observer_body_velocity_km_s),
            )
        }
    };

    let site_pos_au = km_to_au(site_icrf.position_km);
    let site_vel_au_day = km_s_to_au_day(site_icrf.velocity_km_s);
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
    validate_obs_vec3(observer_ssb_au)?;
    validate_obs_vec3(observer_vel_au_day)?;

    let (offset_au, light_time_days) = if options.light_time {
        solve_light_time(target, et, observer_ssb_au)?
    } else {
        let target_pos_au = target_position_au_at(target, et, 0.0)?;
        let offset = [
            target_pos_au[0] - observer_ssb_au[0],
            target_pos_au[1] - observer_ssb_au[1],
            target_pos_au[2] - observer_ssb_au[2],
        ];
        norm_checked_obs(offset)?;
        (offset, 0.0)
    };

    let astrometric_icrf_km = au_to_km(offset_au);
    validate_obs_vec3(astrometric_icrf_km)?;

    let mut apparent_au = offset_au;
    if options.deflection {
        apparent_au =
            apply_solar_deflection(target, et, observer_ssb_au, apparent_au, light_time_days)?;
    }
    if options.aberration {
        let ab_days = if options.light_time {
            light_time_days
        } else {
            norm_checked_obs(apparent_au)? / C_AU_DAY
        };
        apparent_au = apply_aberration(apparent_au, observer_vel_au_day, ab_days)?;
    }

    let apparent_icrf_km = au_to_km(apparent_au);
    validate_obs_vec3(apparent_icrf_km)?;

    let apparent_body_fixed_km = mxv(&orientation.rotation_icrf_to_fixed, apparent_icrf_km);
    validate_obs_vec3(apparent_body_fixed_km)?;

    let look_angle = observer.look_angle_from_relative_body_fixed(apparent_body_fixed_km)?;
    let light_time_s = light_time_days * SECONDS_PER_DAY;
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

#[derive(Clone, Copy)]
enum SpkSource<'a> {
    Single(&'a Spk),
    Kernels(&'a SpkKernels),
}

fn spk_barycentric_au(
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
    Ok((
        km_to_au(state.position_km),
        km_s_to_au_day(state.velocity_km_s),
    ))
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

fn target_position_au_at(
    target: BodyTarget<'_>,
    et: f64,
    retarded_days: f64,
) -> Result<[f64; 3], BodyObserveError> {
    match target {
        BodyTarget::Spk { kernel, naif_id } => {
            let t = et - retarded_days * SECONDS_PER_DAY;
            Ok(spk_barycentric_au(SpkSource::Single(kernel), naif_id, t)?.0)
        }
        BodyTarget::SpkKernels { kernels, naif_id } => {
            let t = et - retarded_days * SECONDS_PER_DAY;
            Ok(spk_barycentric_au(SpkSource::Kernels(kernels), naif_id, t)?.0)
        }
        BodyTarget::BarycentricState {
            position_km,
            velocity_km_s,
            ..
        }
        | BodyTarget::DirectBarycentricStates {
            target_position_km: position_km,
            target_velocity_km_s: velocity_km_s,
            ..
        } => {
            validate_obs_vec3(position_km)?;
            validate_obs_vec3(velocity_km_s)?;
            let dt = retarded_days * SECONDS_PER_DAY;
            Ok(km_to_au([
                position_km[0] - velocity_km_s[0] * dt,
                position_km[1] - velocity_km_s[1] * dt,
                position_km[2] - velocity_km_s[2] * dt,
            ]))
        }
    }
}

fn solve_light_time(
    target: BodyTarget<'_>,
    et: f64,
    observer_au: [f64; 3],
) -> Result<([f64; 3], f64), BodyObserveError> {
    let mut days = 0.0;
    let is_const_vel = matches!(
        target,
        BodyTarget::BarycentricState { .. } | BodyTarget::DirectBarycentricStates { .. }
    );
    let const_vel_moving = match target {
        BodyTarget::BarycentricState { velocity_km_s, .. }
        | BodyTarget::DirectBarycentricStates {
            target_velocity_km_s: velocity_km_s,
            ..
        } => velocity_km_s != [0.0; 3],
        BodyTarget::Spk { .. } | BodyTarget::SpkKernels { .. } => false,
    };
    for iter in 0..LIGHT_TIME_ITERATIONS {
        let position = target_position_au_at(target, et, days)?;
        let offset = [
            position[0] - observer_au[0],
            position[1] - observer_au[1],
            position[2] - observer_au[2],
        ];
        let next = match norm_checked_obs(offset) {
            Ok(distance) => distance / C_AU_DAY,
            Err(_) if days != 0.0 && is_const_vel => break,
            Err(error) => return Err(error),
        };
        let tol = if is_const_vel {
            LIGHT_TIME_TOLERANCE_DAYS.min(next * 1.0e-13)
        } else {
            LIGHT_TIME_TOLERANCE_DAYS
        };
        if (!const_vel_moving || iter > 0) && (next - days).abs() < tol {
            return Ok((offset, next));
        }
        days = next;
    }

    match target {
        BodyTarget::BarycentricState {
            position_km,
            velocity_km_s,
            ..
        }
        | BodyTarget::DirectBarycentricStates {
            target_position_km: position_km,
            target_velocity_km_s: velocity_km_s,
            ..
        } => {
            let p_au = km_to_au(position_km);
            constant_velocity_light_time(
                [
                    p_au[0] - observer_au[0],
                    p_au[1] - observer_au[1],
                    p_au[2] - observer_au[2],
                ],
                velocity_km_s,
            )
        }
        BodyTarget::Spk { .. } | BodyTarget::SpkKernels { .. } => {
            Err(BodyObserveError::DegenerateGeometry)
        }
    }
}

fn constant_velocity_light_time(
    position: [f64; 3],
    velocity_km_s: [f64; 3],
) -> Result<([f64; 3], f64), BodyObserveError> {
    let distance = norm_checked_obs(position)?;
    let direction = position.map(|x| x / distance);
    let c_km_s = SPEED_OF_LIGHT_M_S / M_PER_KM;
    let beta = velocity_km_s.map(|v| v / c_km_s);
    let speed = vnorm(beta);
    let a = (1.0 - speed) * (1.0 + speed);
    let b = vdot(direction, beta);
    let fast_ok = spicelib_range_ok(
        None,
        &[
            position[0],
            position[1],
            position[2],
            velocity_km_s[0],
            velocity_km_s[1],
            velocity_km_s[2],
            speed,
            a,
            b,
        ],
        &[
            (true, distance),
            (position[0] != 0.0, direction[0]),
            (position[1] != 0.0, direction[1]),
            (position[2] != 0.0, direction[2]),
            (velocity_km_s[0] != 0.0, beta[0]),
            (velocity_km_s[1] != 0.0, beta[1]),
            (velocity_km_s[2] != 0.0, beta[2]),
        ],
    );
    if fast_ok {
        let u = if a > 0.0 {
            let root = (b * b + a).sqrt();
            if b < 0.0 {
                (root - b) / a
            } else {
                1.0 / (root + b)
            }
        } else if a == 0.0 && b > 0.0 {
            0.5 / b
        } else if b > 0.0 && b * b + a == 0.0 {
            1.0 / b
        } else {
            return Err(BodyObserveError::DegenerateGeometry);
        };
        let range = distance * u;
        let days = range / C_AU_DAY;
        if spicelib_range_ok(None, &[u], &[(true, u), (true, range), (true, days)]) {
            if days <= 0.0 {
                return Err(BodyObserveError::DegenerateGeometry);
            }
            let offset = core::array::from_fn(|i| (direction[i] / u - beta[i]) * range);
            norm_checked_obs(offset)?;
            return Ok((offset, days));
        }
    }
    let (offset_s, days_s) = constant_velocity_light_time_scaled(
        ScaledF64::from_vec3(position),
        ScaledF64::from_vec3(velocity_km_s),
        ScaledF64::from_f64(C_AU_DAY),
    )?;
    let offset = offset_s.map(ScaledF64::to_f64);
    let days = days_s.to_f64();
    if days <= 0.0 {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    if !days.is_finite() {
        return Err(BodyObserveError::NonFinite);
    }
    norm_checked_obs(offset)?;
    Ok((offset, days))
}

fn constant_velocity_light_time_scaled(
    position: [ScaledF64; 3],
    velocity_km_s: [ScaledF64; 3],
    c_in_pos_units: ScaledF64,
) -> Result<([ScaledF64; 3], ScaledF64), BodyObserveError> {
    let distance = scaled_norm_3(position);
    if distance.m == 0.0 {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let dir = [
        position[0].div(distance),
        position[1].div(distance),
        position[2].div(distance),
    ];
    let c_km_s = ScaledF64::from_f64(SPEED_OF_LIGHT_M_S / M_PER_KM);
    let beta = [
        velocity_km_s[0].div(c_km_s),
        velocity_km_s[1].div(c_km_s),
        velocity_km_s[2].div(c_km_s),
    ];
    let speed = scaled_norm_3(beta);
    let a = ScaledF64::ONE.sub(speed).mul(ScaledF64::ONE.add(speed));
    let b = scaled_dot(dir, beta);
    let u = if a.m > 0.0 {
        let root = b.mul(b).add(a).sqrt();
        if b.m < 0.0 {
            root.sub(b).div(a)
        } else {
            ScaledF64::ONE.div(root.add(b))
        }
    } else if a.m == 0.0 && b.m > 0.0 {
        ScaledF64::ONE.half().div(b)
    } else if b.m > 0.0 && b.mul(b).add(a).m == 0.0 {
        ScaledF64::ONE.div(b)
    } else {
        return Err(BodyObserveError::DegenerateGeometry);
    };
    if u.m <= 0.0 {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let range = distance.mul(u);
    let time = range.div(c_in_pos_units);
    if time.m <= 0.0 {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    let offset = [
        position[0].sub(beta[0].mul(range)),
        position[1].sub(beta[1].mul(range)),
        position[2].sub(beta[2].mul(range)),
    ];
    if scaled_norm_3(offset).m == 0.0 {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    Ok((offset, time))
}

#[allow(clippy::too_many_arguments)]
fn try_observe_direct_fast(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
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

    let (offset_au, light_time_days) = if options.light_time {
        let target_moving = target_velocity_km_s != [0.0; 3];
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
            let offset_km_chk = [
                prop_km[0] - obs_ssb_km[0],
                prop_km[1] - obs_ssb_km[1],
                prop_km[2] - obs_ssb_km[2],
            ];
            let offset_km_alt = [
                (prop_km[0] - observer_body_position_km[0]) - site_icrf.position_km[0],
                (prop_km[1] - observer_body_position_km[1]) - site_icrf.position_km[1],
                (prop_km[2] - observer_body_position_km[2]) - site_icrf.position_km[2],
            ];
            let distance = vnorm(offset);
            let next = distance / C_AU_DAY;
            if !spicelib_range_ok(
                None,
                &[
                    prop_km[0],
                    prop_km[1],
                    prop_km[2],
                    pos_au[0],
                    pos_au[1],
                    pos_au[2],
                    offset[0],
                    offset[1],
                    offset[2],
                    offset_km_chk[0],
                    offset_km_chk[1],
                    offset_km_chk[2],
                    offset_km_alt[0],
                    offset_km_alt[1],
                    offset_km_alt[2],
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
            for i in 0..3 {
                if (offset_km_chk[i] != 0.0 || offset_km_alt[i] != 0.0) && !offset[i].is_normal() {
                    return None;
                }
            }
            let tol = LIGHT_TIME_TOLERANCE_DAYS.min(next * 1.0e-13);
            if (!target_moving || iter > 0) && (next - days).abs() < tol {
                solved = Some((offset, next));
                break;
            }
            days = next;
        }
        solved?
    } else {
        let offset = [
            target_pos_au[0] - observer_ssb_au[0],
            target_pos_au[1] - observer_ssb_au[1],
            target_pos_au[2] - observer_ssb_au[2],
        ];
        let offset_km_chk = [
            target_position_km[0] - obs_ssb_km[0],
            target_position_km[1] - obs_ssb_km[1],
            target_position_km[2] - obs_ssb_km[2],
        ];
        let offset_km_alt = [
            (target_position_km[0] - observer_body_position_km[0]) - site_icrf.position_km[0],
            (target_position_km[1] - observer_body_position_km[1]) - site_icrf.position_km[1],
            (target_position_km[2] - observer_body_position_km[2]) - site_icrf.position_km[2],
        ];
        let distance = vnorm(offset);
        if !spicelib_range_ok(
            None,
            &[
                offset[0],
                offset[1],
                offset[2],
                offset_km_chk[0],
                offset_km_chk[1],
                offset_km_chk[2],
                offset_km_alt[0],
                offset_km_alt[1],
                offset_km_alt[2],
            ],
            &[(true, distance)],
        ) {
            return None;
        }
        for i in 0..3 {
            if (offset_km_chk[i] != 0.0 || offset_km_alt[i] != 0.0) && !offset[i].is_normal() {
                return None;
            }
        }
        (offset, 0.0)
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
        let shifted =
            apply_aberration_fast_checked(apparent_au, observer_vel_au_day, ab_days).ok()??;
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
fn observe_direct_scaled(
    observer: &BodySurfaceObserver,
    orientation: &BodyOrientation,
    observer_body_position_km: [f64; 3],
    observer_body_velocity_km_s: [f64; 3],
    target_position_km: [f64; 3],
    target_velocity_km_s: [f64; 3],
    sun_position_km: Option<[f64; 3]>,
    options: BodyObserveOptions,
) -> Result<BodySurfaceObservation, BodyObserveError> {
    let site_fixed_s = ScaledF64::from_vec3(observer.position_km);
    let site_pos_s = scaled_mtxv(&orientation.rotation_icrf_to_fixed, site_fixed_s);
    let site_vel_s = scaled_mtxv(&orientation.rotation_rate_icrf_to_fixed, site_fixed_s);
    let body_pos_s = ScaledF64::from_vec3(observer_body_position_km);
    let body_vel_s = ScaledF64::from_vec3(observer_body_velocity_km_s);
    let target_pos_s = ScaledF64::from_vec3(target_position_km);
    let target_vel_s = ScaledF64::from_vec3(target_velocity_km_s);

    let obs_vel_s = [
        body_vel_s[0].add(site_vel_s[0]),
        body_vel_s[1].add(site_vel_s[1]),
        body_vel_s[2].add(site_vel_s[2]),
    ];
    let p_s = [
        scaled_sum3(target_pos_s[0], body_pos_s[0].neg(), site_pos_s[0].neg()),
        scaled_sum3(target_pos_s[1], body_pos_s[1].neg(), site_pos_s[1].neg()),
        scaled_sum3(target_pos_s[2], body_pos_s[2].neg(), site_pos_s[2].neg()),
    ];
    let c_km_s = ScaledF64::from_f64(SPEED_OF_LIGHT_M_S / M_PER_KM);

    let (offset_s, lt_s) = if options.light_time {
        constant_velocity_light_time_scaled(p_s, target_vel_s, c_km_s)?
    } else {
        if scaled_norm_3(p_s).m == 0.0 {
            return Err(BodyObserveError::DegenerateGeometry);
        }
        (p_s, ScaledF64::ZERO)
    };

    let astrometric_icrf_km = offset_s.map(ScaledF64::to_f64);
    validate_obs_vec3(astrometric_icrf_km)?;

    let mut apparent_s = offset_s;
    if options.deflection {
        if let Some(sun_km) = sun_position_km {
            let sun_s = ScaledF64::from_vec3(sun_km);
            let obs_wrt_sun_s = [
                scaled_sum3(body_pos_s[0], site_pos_s[0], sun_s[0].neg()),
                scaled_sum3(body_pos_s[1], site_pos_s[1], sun_s[1].neg()),
                scaled_sum3(body_pos_s[2], site_pos_s[2], sun_s[2].neg()),
            ];
            let delta_s = deflection_scaled_s(apparent_s, obs_wrt_sun_s, 1.0, M_PER_KM);
            apparent_s = [
                apparent_s[0].add(delta_s[0]),
                apparent_s[1].add(delta_s[1]),
                apparent_s[2].add(delta_s[2]),
            ];
        }
    }
    if options.aberration {
        let ab_s = if options.light_time {
            lt_s
        } else {
            let dist = scaled_norm_3(apparent_s);
            if dist.m == 0.0 {
                return Err(BodyObserveError::DegenerateGeometry);
            }
            dist.div(c_km_s)
        };
        apparent_s = apply_aberration_scaled_s(apparent_s, obs_vel_s, ab_s, c_km_s)?;
    }

    let apparent_icrf_km = apparent_s.map(ScaledF64::to_f64);
    validate_obs_vec3(apparent_icrf_km)?;

    let apparent_fixed_s = scaled_mxv(&orientation.rotation_icrf_to_fixed, apparent_s);
    let apparent_body_fixed_km = apparent_fixed_s.map(ScaledF64::to_f64);
    validate_obs_vec3(apparent_body_fixed_km)?;

    let look_angle = observer.look_angle_from_relative_scaled(apparent_fixed_s)?;
    let light_time_s = lt_s.to_f64();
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

fn apply_solar_deflection(
    target: BodyTarget<'_>,
    et: f64,
    observer_au: [f64; 3],
    offset_au: [f64; 3],
    days: f64,
) -> Result<[f64; 3], BodyObserveError> {
    let sun_at_closest = match target {
        BodyTarget::Spk { kernel, .. } | BodyTarget::BarycentricState { kernel, .. } => {
            let sun0 = spk_barycentric_au(SpkSource::Single(kernel), NAIF_SUN, et)?.0;
            let distance = norm_checked_obs(offset_au)?;
            let unit = offset_au.map(|x| x / distance);
            let sun_minus_obs = [
                sun0[0] - observer_au[0],
                sun0[1] - observer_au[1],
                sun0[2] - observer_au[2],
            ];
            let delay = (vdot(unit, sun_minus_obs) / C_AU_DAY).clamp(0.0, days);
            spk_barycentric_au(
                SpkSource::Single(kernel),
                NAIF_SUN,
                et - delay * SECONDS_PER_DAY,
            )?
            .0
        }
        BodyTarget::SpkKernels { kernels, .. } => {
            let sun0 = spk_barycentric_au(SpkSource::Kernels(kernels), NAIF_SUN, et)?.0;
            let distance = norm_checked_obs(offset_au)?;
            let unit = offset_au.map(|x| x / distance);
            let sun_minus_obs = [
                sun0[0] - observer_au[0],
                sun0[1] - observer_au[1],
                sun0[2] - observer_au[2],
            ];
            let delay = (vdot(unit, sun_minus_obs) / C_AU_DAY).clamp(0.0, days);
            spk_barycentric_au(
                SpkSource::Kernels(kernels),
                NAIF_SUN,
                et - delay * SECONDS_PER_DAY,
            )?
            .0
        }
        BodyTarget::DirectBarycentricStates {
            sun_position_km: Some(sun_km),
            ..
        } => {
            validate_obs_vec3(sun_km)?;
            km_to_au(sun_km)
        }
        BodyTarget::DirectBarycentricStates {
            sun_position_km: None,
            ..
        } => return Ok(offset_au),
    };

    let obs_wrt_sun = [
        observer_au[0] - sun_at_closest[0],
        observer_au[1] - sun_at_closest[1],
        observer_au[2] - sun_at_closest[2],
    ];
    let delta = deflection(offset_au, obs_wrt_sun, 1.0);
    let shifted = [
        offset_au[0] + delta[0],
        offset_au[1] + delta[1],
        offset_au[2] + delta[2],
    ];
    validate_obs_vec3(shifted)?;
    Ok(shifted)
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
    let p_hat = position.map(|x| x / p);
    let e_hat = observer.map(|x| x / e);
    let q_hat = if q == 0.0 {
        [0.0; 3]
    } else {
        target.map(|x| x / q)
    };
    let ep = vdot(e_hat, p_hat);
    let denom = 1.0 + vdot(q_hat, e_hat);
    let pq = vdot(p_hat, q_hat);
    let factor = 2.0 * SOLAR_GM_M3_S2
        / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * e * AU_M * reciprocal_mass);
    let dir_term: [f64; 3] = core::array::from_fn(|i| pq * e_hat[i] - ep * q_hat[i]);
    let delta: [f64; 3] = core::array::from_fn(|i| factor * dir_term[i] / denom * p);
    let active = ep.abs() <= 0.999_999_999_99 && denom > 0.0;
    let fast_ok = factor < 1.0e-3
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
                (active && dir_term[0] != 0.0, delta[0]),
                (active && dir_term[1] != 0.0, delta[1]),
                (active && dir_term[2] != 0.0, delta[2]),
            ],
        );
    if fast_ok {
        if !active {
            return Some([0.0; 3]);
        }
        return Some(delta);
    }
    None
}

fn deflection(position: [f64; 3], observer: [f64; 3], reciprocal_mass: f64) -> [f64; 3] {
    if let Some(delta) = deflection_fast_checked(position, observer, reciprocal_mass) {
        return delta;
    }
    deflection_scaled_s(
        ScaledF64::from_vec3(position),
        ScaledF64::from_vec3(observer),
        reciprocal_mass,
        AU_M,
    )
    .map(ScaledF64::to_f64)
}

fn deflection_scaled_s(
    position: [ScaledF64; 3],
    observer: [ScaledF64; 3],
    reciprocal_mass: f64,
    unit_meters: f64,
) -> [ScaledF64; 3] {
    let p_s = scaled_norm_3(position);
    let e_s = scaled_norm_3(observer);
    if p_s.m == 0.0 || e_s.m == 0.0 {
        return [ScaledF64::ZERO; 3];
    }
    let p_hat = [
        position[0].div(p_s),
        position[1].div(p_s),
        position[2].div(p_s),
    ];
    let e_hat = [
        observer[0].div(e_s),
        observer[1].div(e_s),
        observer[2].div(e_s),
    ];
    let target = [
        position[0].add(observer[0]),
        position[1].add(observer[1]),
        position[2].add(observer[2]),
    ];
    let q_s = scaled_norm_3(target);
    if q_s.m == 0.0 {
        return [ScaledF64::ZERO; 3];
    }
    let q_hat = [target[0].div(q_s), target[1].div(q_s), target[2].div(q_s)];
    let ep_s = scaled_dot(e_hat, p_hat);
    let denom_s = ScaledF64::ONE.add(scaled_dot(q_hat, e_hat));
    if ep_s.to_f64().abs() > 0.999_999_999_99 || denom_s.m <= 0.0 {
        return [ScaledF64::ZERO; 3];
    }
    // Exact cancellation-free identity:
    //   (p_hat . q_hat) * e_hat - (e_hat . p_hat) * q_hat
    //   == (p / q) * (e_hat - (e_hat . p_hat) * p_hat)
    // which avoids losing all mantissa bits when p << e (q_hat ~= e_hat).
    let coeff = ScaledF64::from_f64(
        2.0 * SOLAR_GM_M3_S2
            / (SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S * unit_meters * reciprocal_mass),
    )
    .mul(p_s)
    .mul(p_s)
    .div(e_s)
    .div(q_s)
    .div(denom_s);
    [
        coeff.mul(e_hat[0].sub(ep_s.mul(p_hat[0]))),
        coeff.mul(e_hat[1].sub(ep_s.mul(p_hat[1]))),
        coeff.mul(e_hat[2].sub(ep_s.mul(p_hat[2]))),
    ]
}

fn apply_aberration_fast_checked(
    position: [f64; 3],
    velocity: [f64; 3],
    days: f64,
) -> Result<Option<[f64; 3]>, BodyObserveError> {
    validate_obs_vec3(velocity)?;
    let speed = vnorm(velocity);
    let beta = speed / C_AU_DAY;
    if !(0.0..1.0).contains(&beta) {
        return Err(BodyObserveError::NonFinite);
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
        && beta < 0.5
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
        validate_obs_vec3(shifted)?;
        return Ok(Some(shifted));
    }
    Ok(None)
}

fn apply_aberration(
    position: [f64; 3],
    velocity: [f64; 3],
    days: f64,
) -> Result<[f64; 3], BodyObserveError> {
    if let Some(shifted) = apply_aberration_fast_checked(position, velocity, days)? {
        return Ok(shifted);
    }
    let pos_s = ScaledF64::from_vec3(position);
    let c_au_day = ScaledF64::from_f64(C_AU_DAY);
    let time_s = if days == 0.0 {
        scaled_norm_3(pos_s).div(c_au_day)
    } else {
        ScaledF64::from_f64(days)
    };
    let out_s = apply_aberration_scaled_s(pos_s, ScaledF64::from_vec3(velocity), time_s, c_au_day)?;
    let out = out_s.map(ScaledF64::to_f64);
    validate_obs_vec3(out)?;
    Ok(out)
}

fn apply_aberration_scaled_s(
    position: [ScaledF64; 3],
    velocity: [ScaledF64; 3],
    time: ScaledF64,
    c_in_pos_units: ScaledF64,
) -> Result<[ScaledF64; 3], BodyObserveError> {
    let speed = scaled_norm_3(velocity);
    let beta_s = speed.div(c_in_pos_units);
    let beta = beta_s.to_f64();
    if !(0.0..1.0).contains(&beta) {
        return Err(BodyObserveError::NonFinite);
    }
    if speed.m == 0.0 {
        return Ok(position);
    }
    let cos_angle = match (scaled_vhat_s(position), scaled_vhat_s(velocity)) {
        (Some(p_hat), Some(v_hat)) => scaled_dot(p_hat, v_hat),
        _ => ScaledF64::ZERO,
    };
    let gamma_inv = ScaledF64::from_f64(((1.0 - beta) * (1.0 + beta)).sqrt());
    let p = beta_s.mul(cos_angle);
    let one_plus_p = ScaledF64::ONE.add(p);
    if one_plus_p.m <= 0.0 {
        return Err(BodyObserveError::NonFinite);
    }
    let q = ScaledF64::ONE
        .add(p.div(ScaledF64::ONE.add(gamma_inv)))
        .mul(time);
    Ok([
        position[0]
            .mul(gamma_inv)
            .add(q.mul(velocity[0]))
            .div(one_plus_p),
        position[1]
            .mul(gamma_inv)
            .add(q.mul(velocity[1]))
            .div(one_plus_p),
        position[2]
            .mul(gamma_inv)
            .add(q.mul(velocity[2]))
            .div(one_plus_p),
    ])
}

fn validate_obs_vec3(v: [f64; 3]) -> Result<(), BodyObserveError> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(BodyObserveError::NonFinite)
    }
}

fn norm_checked_obs(v: [f64; 3]) -> Result<f64, BodyObserveError> {
    validate_obs_vec3(v)?;
    let n = vnorm(v);
    if !n.is_finite() {
        return Err(BodyObserveError::NonFinite);
    }
    if n == 0.0 {
        return Err(BodyObserveError::DegenerateGeometry);
    }
    Ok(n)
}

// ============================================================================
// Validation helpers
// ============================================================================

fn validate_finite(value: f64, field: &'static str) -> Result<(), BodyFrameError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(BodyFrameError::InvalidInput {
            field,
            reason: "must be finite",
        })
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

fn wide_norm3(v: [WideFloat; 3]) -> WideFloat {
    let z0 = v[0].is_zero();
    let z1 = v[1].is_zero();
    let z2 = v[2].is_zero();
    match (z0, z1, z2) {
        (true, true, true) => WideFloat::ZERO,
        (false, true, true) => WideFloat { neg: false, ..v[0] },
        (true, false, true) => WideFloat { neg: false, ..v[1] },
        (true, true, false) => WideFloat { neg: false, ..v[2] },
        _ => v[0]
            .mul(v[0])
            .add(v[1].mul(v[1]))
            .add(v[2].mul(v[2]))
            .sqrt(),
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
