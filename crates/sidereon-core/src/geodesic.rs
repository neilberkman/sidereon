//! Geodesic direct, inverse, and polygon-area helpers on an ellipsoid of revolution.
//!
//! The computations follow GeographicLib 2.2's order-6 series for Karney's
//! "Algorithms for geodesics" (2013). Angles are degrees, distances are meters,
//! and areas are square meters.
//!
//! The top-level functions [`geodesic_direct`], [`geodesic_direct_detailed`],
//! [`geodesic_inverse`], [`geodesic_inverse_detailed`],
//! [`geodesic_polygon_area_perimeter`], [`geodesic_polyline_length`], and
//! [`geodesic_polygon_with_holes_area_perimeter`] operate on the WGS84
//! ellipsoid. Construct a [`GeodesicEllipsoid`] (such as
//! [`GeodesicEllipsoid::grs80`], [`GeodesicEllipsoid::sphere`], or
//! [`GeodesicEllipsoid::new`]) to run the same direct, inverse, and polygon
//! algorithms on any ellipsoid of revolution.

mod polygon;

pub use polygon::{
    geodesic_polygon_area_perimeter, geodesic_polygon_area_perimeter_with,
    geodesic_polygon_with_holes_area_perimeter, geodesic_polygon_with_holes_area_perimeter_with,
    geodesic_polyline_length, GeodesicPolygon, GeodesicPolygonOptions, GeodesicPolygonResult,
    GeodesicPolygonWithHolesResult,
};

use crate::constants::{DEG_TO_RAD, WGS84_A_M, WGS84_F};
use crate::validate;
use libm::{atan, atan2, atanh, cos, hypot, sin, sqrt};
use std::f64::consts::PI;
use std::sync::OnceLock;

const SERIES_ORDER: usize = 6;
const TINY: f64 = 1.491_668_146_240_041_3e-154; // sqrt(f64::MIN_POSITIVE)
const TOL0: f64 = f64::EPSILON;
const TOL1: f64 = 200.0 * TOL0;
const TOL2: f64 = 1.490_116_119_384_765_6e-8; // sqrt(TOL0)
const NEWTON_FAST_MAX: usize = 20;
const NEWTON_MAX: usize = NEWTON_FAST_MAX + f64::MANTISSA_DIGITS as usize + 10;
const GRS80_A_M: f64 = 6_378_137.0;
const GRS80_F: f64 = 1.0 / 298.257_222_101;
const C3_COUNT: usize = SERIES_ORDER * (SERIES_ORDER - 1) / 2;
const C4_COUNT: usize = SERIES_ORDER * (SERIES_ORDER + 1) / 2;
// Exact threshold from GeographicLib 2.2 `geod_geninverse_int`.
#[allow(clippy::approx_constant)]
const AREA_COMG12_THRESHOLD: f64 = -0.7071;

/// Error returned when geodesic inputs are outside the accepted domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GeodesicError {
    /// A geodesic input was non-finite or outside its documented range.
    #[error("invalid geodesic input {field}: {reason}")]
    InvalidInput {
        /// Name of the invalid field.
        field: &'static str,
        /// Reason the field was rejected.
        reason: &'static str,
    },
}

/// An ellipsoid of revolution configured for Karney's geodesic algorithms.
///
/// Precomputes the flattening-dependent series coefficients (`A3`, `C3`, `C4`)
/// and authalic radius squared matching GeographicLib 2.2's `geod_init`.
///
/// # Accuracy
///
/// The series have order 6 in the third flattening, so their accuracy falls as
/// the ellipsoid departs from a sphere. Errors of the pole-to-equator distance
/// with the equatorial radius of WGS84:
///
/// | flattening | error |
/// |---|---|
/// | 0.05 | 4e-9 m |
/// | 0.1 | 9e-7 m |
/// | 0.2 | 0.3 mm |
/// | 0.3 | 12 mm |
/// | 0.5 | 1.9 m |
/// | 0.8 | 460 m |
/// | 0.95 | 6.5 km |
/// | -0.3 | 1.5 mm |
/// | -1 | 3.7 m |
/// | -4 | 2.3 km |
///
/// The area of an octant is exact to rounding up to a flattening of 0.5; it is
/// a third too small at 0.8 and at 0.95.
///
/// # Examples
///
/// ```
/// use sidereon_core::geodesic::GeodesicEllipsoid;
///
/// let grs80 = GeodesicEllipsoid::grs80();
/// let inv = grs80.inverse(40.64, -73.78, 1.36, 103.99)?;
/// assert!(inv.s12_m > 15_340_000.0 && inv.s12_m < 15_360_000.0);
///
/// let tri = grs80.polygon_area_perimeter(&[(0.0, 0.0), (0.0, 90.0), (90.0, 0.0)])?;
/// assert!((tri.area_m2.unwrap() - grs80.total_area_m2() / 8.0).abs() < 1.0);
/// # Ok::<(), sidereon_core::geodesic::GeodesicError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeodesicEllipsoid {
    a_m: f64,
    f: f64,
    f1: f64,
    e2: f64,
    ep2: f64,
    n: f64,
    b_m: f64,
    c2_m2: f64,
    etol2: f64,
    a3x: [f64; SERIES_ORDER],
    c3x: [f64; C3_COUNT],
    c4x: [f64; C4_COUNT],
}

impl Default for GeodesicEllipsoid {
    fn default() -> Self {
        Self::wgs84()
    }
}

impl GeodesicEllipsoid {
    /// Construct an ellipsoid from its equatorial radius in meters and flattening.
    ///
    /// Positive `flattening` defines an oblate ellipsoid, `0.0` defines a
    /// sphere, and negative `flattening` defines a prolate ellipsoid. Rejects
    /// non-finite parameters, non-positive `equatorial_radius_m`, `flattening >= 1.0`,
    /// or extreme parameter combinations whose derived ellipsoid constants
    /// overflow or become singular in binary64.
    pub fn new(equatorial_radius_m: f64, flattening: f64) -> Result<Self, GeodesicError> {
        if !equatorial_radius_m.is_finite() || equatorial_radius_m <= 0.0 {
            return Err(invalid_input(
                "equatorial_radius_m",
                "must be finite and positive",
            ));
        }
        if !flattening.is_finite() || flattening >= 1.0 {
            return Err(invalid_input(
                "flattening",
                "must be finite and less than 1.0",
            ));
        }
        let f1 = 1.0 - flattening;
        let e2 = flattening * (2.0 - flattening);
        let ep2 = e2 / sq(f1);
        let n = flattening / (2.0 - flattening);
        let b_m = equatorial_radius_m * f1;
        let area_factor = if e2 == 0.0 {
            1.0
        } else if e2 > 0.0 {
            let e = sqrt(e2);
            atanh(e) / e
        } else {
            let e = sqrt(-e2);
            atan(e) / e
        };
        let c2_m2 = (sq(equatorial_radius_m) + sq(b_m) * area_factor) / 2.0;
        let etol2 = 0.1 * TOL2
            / sqrt(flattening.abs().max(0.001) * (1.0 - flattening / 2.0).min(1.0) / 2.0);
        let area0 = 4.0 * PI * c2_m2;
        let eps_bound = series_epsilon(ep2);
        if !(f1.is_finite()
            && f1 > 0.0
            && (flattening <= 0.0 || 1.0 - sq(f1) < 1.0)
            && b_m.is_finite()
            && b_m > 0.0
            && e2.is_finite()
            && ep2.is_finite()
            && (1.0 + ep2) > 0.0
            && n.is_finite()
            && n.abs() < 1.0
            && eps_bound.is_finite()
            && eps_bound.abs() < 1.0
            && c2_m2.is_finite()
            && c2_m2 > 0.0
            && area0.is_finite()
            && area0 > 0.0
            && etol2.is_finite()
            && etol2 > 0.0)
        {
            return Err(invalid_input(
                "flattening",
                "ellipsoid derived parameters must be finite, positive, and non-singular",
            ));
        }
        let a3x = a3_polynomial_coefficients(n);
        let c3x = c3_polynomial_coefficients(n);
        let c4x = c4_polynomial_coefficients(n);
        if !(a3x.iter().all(|v| v.is_finite())
            && c3x.iter().all(|v| v.is_finite())
            && c4x.iter().all(|v| v.is_finite()))
        {
            return Err(invalid_input(
                "flattening",
                "ellipsoid series coefficients must be finite",
            ));
        }
        Ok(Self {
            a_m: equatorial_radius_m,
            f: flattening,
            f1,
            e2,
            ep2,
            n,
            b_m,
            c2_m2,
            etol2,
            a3x,
            c3x,
            c4x,
        })
    }

    /// Return the WGS84 reference ellipsoid (`a = 6378137 m`, `f = 1 / 298.257223563`).
    pub fn wgs84() -> Self {
        *wgs84_ellipsoid()
    }

    /// Return the GRS80 reference ellipsoid (`a = 6378137 m`, `f = 1 / 298.257222101`).
    pub fn grs80() -> Self {
        Self::new(GRS80_A_M, GRS80_F).expect("GRS80 parameters are valid")
    }

    /// Construct a sphere (`flattening = 0.0`) with the given radius in meters.
    pub fn sphere(radius_m: f64) -> Result<Self, GeodesicError> {
        Self::new(radius_m, 0.0)
    }

    /// Equatorial radius `a` in meters.
    pub const fn equatorial_radius_m(&self) -> f64 {
        self.a_m
    }

    /// Flattening `f = (a - b) / a`.
    pub const fn flattening(&self) -> f64 {
        self.f
    }

    /// Polar semi-axis `b = a * (1 - f)` in meters.
    pub const fn polar_radius_m(&self) -> f64 {
        self.b_m
    }

    /// Total surface area of the ellipsoid in square meters (`4 * pi * c^2`).
    pub fn total_area_m2(&self) -> f64 {
        4.0 * PI * self.c2_m2
    }

    /// Solve the direct geodesic problem on this ellipsoid.
    pub fn direct(
        &self,
        lat1_deg: f64,
        lon1_deg: f64,
        azi1_deg: f64,
        s12_m: f64,
    ) -> Result<GeodesicDirectResult, GeodesicError> {
        validate_latitude("lat1_deg", lat1_deg)?;
        validate::finite(lon1_deg, "lon1_deg").map_err(non_finite)?;
        validate::finite(azi1_deg, "azi1_deg").map_err(non_finite)?;
        validate::finite(s12_m, "s12_m").map_err(non_finite)?;
        let (result, _) = direct_on(self, lat1_deg, lon1_deg, azi1_deg, s12_m, false, false);
        if !direct_result_is_finite(&result) {
            return Err(invalid_input(
                "s12_m",
                "computed geodesic direct result is not finite",
            ));
        }
        Ok(result)
    }

    /// Solve the inverse geodesic problem on this ellipsoid.
    pub fn inverse(
        &self,
        lat1_deg: f64,
        lon1_deg: f64,
        lat2_deg: f64,
        lon2_deg: f64,
    ) -> Result<GeodesicInverseResult, GeodesicError> {
        validate_latitude("lat1_deg", lat1_deg)?;
        validate::finite(lon1_deg, "lon1_deg").map_err(non_finite)?;
        validate_latitude("lat2_deg", lat2_deg)?;
        validate::finite(lon2_deg, "lon2_deg").map_err(non_finite)?;
        let (result, _) = inverse_on(self, lat1_deg, lon1_deg, lat2_deg, lon2_deg, false);
        if !inverse_result_is_finite(&result) {
            return Err(invalid_input(
                "ellipsoid",
                "computed geodesic inverse result is not finite",
            ));
        }
        Ok(result)
    }

    /// Create an empty incremental closed-polygon accumulator on this ellipsoid.
    pub fn polygon(&self) -> GeodesicPolygon {
        GeodesicPolygon::new(*self)
    }

    /// Create an empty incremental open-polyline accumulator on this ellipsoid.
    pub fn polyline(&self) -> GeodesicPolygon {
        GeodesicPolygon::polyline(*self)
    }

    /// Compute the signed area and perimeter of a closed geodesic polygon on
    /// this ellipsoid using default options (counter-clockwise positive, signed).
    pub fn polygon_area_perimeter(
        &self,
        vertices_deg: &[(f64, f64)],
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        self.polygon_area_perimeter_with(vertices_deg, GeodesicPolygonOptions::default())
    }

    /// Compute the area and perimeter of a closed geodesic polygon on this
    /// ellipsoid with caller-specified orientation and sign options.
    pub fn polygon_area_perimeter_with(
        &self,
        vertices_deg: &[(f64, f64)],
        options: GeodesicPolygonOptions,
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        let mut poly = GeodesicPolygon::new(*self);
        for &(lat_deg, lon_deg) in vertices_deg {
            poly.add_point(lat_deg, lon_deg)?;
        }
        poly.compute_with(options)
    }

    /// Compute the length of an open geodesic polyline on this ellipsoid.
    pub fn polyline_length(
        &self,
        vertices_deg: &[(f64, f64)],
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        let mut line = GeodesicPolygon::polyline(*self);
        for &(lat_deg, lon_deg) in vertices_deg {
            line.add_point(lat_deg, lon_deg)?;
        }
        line.compute()
    }

    /// Compute the net area and total perimeter of a closed geodesic polygon
    /// with zero or more separate hole rings on this ellipsoid.
    pub fn polygon_with_holes_area_perimeter(
        &self,
        exterior_deg: &[(f64, f64)],
        holes_deg: &[&[(f64, f64)]],
    ) -> Result<GeodesicPolygonWithHolesResult, GeodesicError> {
        self.polygon_with_holes_area_perimeter_with(
            exterior_deg,
            holes_deg,
            GeodesicPolygonOptions::default(),
        )
    }

    /// Compute the net area and total perimeter of a closed geodesic polygon
    /// with separate hole rings on this ellipsoid, applying `options` to the
    /// exterior ring.
    pub fn polygon_with_holes_area_perimeter_with(
        &self,
        exterior_deg: &[(f64, f64)],
        holes_deg: &[&[(f64, f64)]],
        options: GeodesicPolygonOptions,
    ) -> Result<GeodesicPolygonWithHolesResult, GeodesicError> {
        polygon::polygon_with_holes_on(self, exterior_deg, holes_deg, options)
    }

    fn a3(&self, eps: f64) -> f64 {
        polyval(SERIES_ORDER - 1, &self.a3x, 0, eps)
    }

    fn c3_coefficients(&self, eps: f64) -> [f64; SERIES_ORDER - 1] {
        let mut result = [0.0; SERIES_ORDER - 1];
        let mut scale = 1.0;
        let mut offset = 0;
        for l in 1..SERIES_ORDER {
            let order = SERIES_ORDER - l - 1;
            scale *= eps;
            result[l - 1] = scale * polyval(order, &self.c3x, offset, eps);
            offset += order + 1;
        }
        result
    }

    fn c4_coefficients(&self, eps: f64) -> [f64; SERIES_ORDER] {
        let mut result = [0.0; SERIES_ORDER];
        let mut scale = 1.0;
        let mut offset = 0;
        for l in 0..SERIES_ORDER {
            let order = SERIES_ORDER - l - 1;
            result[l] = scale * polyval(order, &self.c4x, offset, eps);
            offset += order + 1;
            scale *= eps;
        }
        result
    }
}

pub(crate) fn wgs84_ellipsoid() -> &'static GeodesicEllipsoid {
    static WGS84: OnceLock<GeodesicEllipsoid> = OnceLock::new();
    WGS84.get_or_init(|| {
        GeodesicEllipsoid::new(WGS84_A_M, WGS84_F).expect("WGS84 parameters are valid")
    })
}

/// Endpoint and differential quantities of a direct geodesic.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GeodesicDirectResult {
    /// Latitude of point 2 in degrees.
    pub lat2_deg: f64,
    /// Longitude of point 2 in degrees in [-180, 180].
    pub lon2_deg: f64,
    /// Forward azimuth at point 2 in degrees in [-180, 180].
    pub azi2_deg: f64,
    /// Signed distance from point 1 to point 2 in meters.
    pub s12_m: f64,
    /// Signed arc on the auxiliary sphere in degrees.
    pub a12_deg: f64,
    /// Reduced length in meters.
    pub m12_m: f64,
    /// Geodesic scale from point 1 to point 2.
    pub scale12: f64,
    /// Geodesic scale from point 2 to point 1.
    pub scale21: f64,
}

/// Distance, azimuths, and differential quantities of an inverse geodesic.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GeodesicInverseResult {
    /// Shortest geodesic distance in meters.
    pub s12_m: f64,
    /// Forward azimuth at point 1 in degrees in [-180, 180].
    pub azi1_deg: f64,
    /// Forward azimuth at point 2 in degrees in [-180, 180].
    pub azi2_deg: f64,
    /// Arc on the auxiliary sphere in degrees.
    pub a12_deg: f64,
    /// Reduced length in meters.
    pub m12_m: f64,
    /// Geodesic scale from point 1 to point 2.
    pub scale12: f64,
    /// Geodesic scale from point 2 to point 1.
    pub scale21: f64,
}

#[derive(Clone, Copy)]
struct ReducedPoint {
    sbet: f64,
    cbet: f64,
    dn: f64,
}

#[derive(Clone, Copy)]
struct SigmaPoint {
    ssig: f64,
    csig: f64,
    dn: f64,
}

impl SigmaPoint {
    fn normalized(point: ReducedPoint, csig: f64) -> Self {
        let (ssig, csig) = normalize_pair(point.sbet, csig);
        Self {
            ssig,
            csig,
            dn: point.dn,
        }
    }

    fn arc_to(self, other: Self) -> f64 {
        atan2(
            0.0 + (self.csig * other.ssig - self.ssig * other.csig).max(0.0),
            self.csig * other.csig + self.ssig * other.ssig,
        )
    }
}

struct InverseGeometry {
    azimuth1: (f64, f64),
    azimuth2: (f64, f64),
    arc_deg: f64,
    distance_m: f64,
    reduced_length_m: f64,
    scales: (f64, f64),
    p1: ReducedPoint,
    p2: ReducedPoint,
    omega12_area: Option<(f64, f64)>,
}

struct InverseSeries {
    eps: f64,
    sig12: f64,
    sigma1: SigmaPoint,
    sigma2: SigmaPoint,
}

struct LongitudeEvaluation {
    series: InverseSeries,
    azimuth2: (f64, f64),
    domg12: f64,
    residual: f64,
    derivative: f64,
}

enum InverseStart {
    Short {
        sig12: f64,
        dnm: f64,
        azimuth1: (f64, f64),
        azimuth2: (f64, f64),
    },
    Newton((f64, f64)),
}

fn invalid_input(field: &'static str, reason: &'static str) -> GeodesicError {
    GeodesicError::InvalidInput { field, reason }
}

fn validate_latitude(field: &'static str, value: f64) -> Result<(), GeodesicError> {
    if !value.is_finite() {
        return Err(invalid_input(field, "must be finite"));
    }
    if !(-90.0..=90.0).contains(&value) {
        return Err(invalid_input(field, "must be in [-90, 90] degrees"));
    }
    Ok(())
}

fn non_finite(error: validate::FieldError) -> GeodesicError {
    invalid_input(error.field(), "must be finite")
}

fn direct_result_is_finite(result: &GeodesicDirectResult) -> bool {
    result.lat2_deg.is_finite()
        && result.lon2_deg.is_finite()
        && result.azi2_deg.is_finite()
        && result.s12_m.is_finite()
        && result.a12_deg.is_finite()
        && result.m12_m.is_finite()
        && result.scale12.is_finite()
        && result.scale21.is_finite()
}

fn inverse_result_is_finite(result: &GeodesicInverseResult) -> bool {
    result.s12_m.is_finite()
        && result.azi1_deg.is_finite()
        && result.azi2_deg.is_finite()
        && result.a12_deg.is_finite()
        && result.m12_m.is_finite()
        && result.scale12.is_finite()
        && result.scale21.is_finite()
}

fn sq(value: f64) -> f64 {
    value * value
}

fn angle_round(value: f64) -> f64 {
    let z = 1.0 / 16.0;
    let y = value.abs();
    let w = z - y;
    (if w > 0.0 { z - w } else { y }).copysign(value)
}

fn normalize_angle_deg(value: f64) -> f64 {
    let reduced = libm::remainder(value, 360.0);
    if reduced.abs() == 180.0 {
        180.0_f64.copysign(value)
    } else {
        reduced
    }
}

fn sum_with_error(u: f64, v: f64) -> (f64, f64) {
    let sum = u + v;
    let up = sum - v;
    let vp = sum - up;
    let error = if sum != 0.0 {
        0.0 - ((up - u) + (vp - v))
    } else {
        sum
    };
    (sum, error)
}

fn longitude_difference(lon1: f64, lon2: f64) -> (f64, f64) {
    let (delta, error) =
        sum_with_error(libm::remainder(-lon1, 360.0), libm::remainder(lon2, 360.0));
    let (mut delta, error) = sum_with_error(libm::remainder(delta, 360.0), error);
    if delta == 0.0 || delta.abs() == 180.0 {
        delta = delta.copysign(if error == 0.0 { lon2 - lon1 } else { -error });
    }
    (delta, error)
}

fn rotate_sin_cos_deg(value: f64, reduced_deg: f64, quadrant: i32) -> (f64, f64) {
    let rad = reduced_deg * DEG_TO_RAD;
    let (s, c) = (sin(rad), cos(rad));
    let (s, c) = match quadrant & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (if s == 0.0 { s.copysign(value) } else { s }, c + 0.0)
}

fn sin_cos_deg(value: f64) -> (f64, f64) {
    let (reduced, quadrant) = libm::remquo(value, 90.0);
    rotate_sin_cos_deg(value, reduced, quadrant)
}

fn sin_cos_longitude(delta: f64, error: f64) -> (f64, f64) {
    let (reduced, quadrant) = libm::remquo(delta, 90.0);
    rotate_sin_cos_deg(delta, angle_round(reduced + error), quadrant)
}

fn normalize_pair(y: f64, x: f64) -> (f64, f64) {
    let r = hypot(y, x);
    (y / r, x / r)
}

fn reduced_latitude(ellipsoid: &GeodesicEllipsoid, phi_deg: f64) -> (f64, f64) {
    let (s, c) = sin_cos_deg(phi_deg);
    let (sbet, cbet) = normalize_pair(s * ellipsoid.f1, c);
    // Keep a positive cosine at the poles.
    (sbet, TINY.max(cbet))
}

fn atan2_deg(mut y: f64, mut x: f64) -> f64 {
    let mut quadrant = 0;
    if y.abs() > x.abs() {
        std::mem::swap(&mut y, &mut x);
        quadrant = 2;
    }
    if x.is_sign_negative() {
        x = -x;
        quadrant += 1;
    }
    let angle = atan2(y, x) / DEG_TO_RAD;
    match quadrant {
        1 => 180.0_f64.copysign(y) - angle,
        2 => 90.0 - angle,
        3 => -90.0 + angle,
        _ => angle,
    }
}

fn series_epsilon(k2: f64) -> f64 {
    k2 / (2.0 * (1.0 + sqrt(1.0 + k2)) + k2)
}

fn polyval(order: usize, coeffs: &[f64], offset: usize, x: f64) -> f64 {
    let mut value = coeffs[offset];
    for idx in 1..=order {
        value = value * x + coeffs[offset + idx];
    }
    value
}

fn a1_minus1(eps: f64) -> f64 {
    let eps2 = sq(eps);
    let coeffs = [1.0, 4.0, 64.0, 0.0, 256.0];
    let value = polyval(3, &coeffs, 0, eps2) / coeffs[4];
    (value + eps) / (1.0 - eps)
}

fn c1_coefficients(eps: f64) -> [f64; SERIES_ORDER] {
    let coeffs = [
        -1.0, 6.0, -16.0, 32.0, -9.0, 64.0, -128.0, 2048.0, 9.0, -16.0, 768.0, 3.0, -5.0, 512.0,
        -7.0, 1280.0, -7.0, 2048.0,
    ];
    coefficient_series(eps, &coeffs)
}

fn c1p_coefficients(eps: f64) -> [f64; SERIES_ORDER] {
    let coeffs = [
        205.0, -432.0, 768.0, 1536.0, 4005.0, -4736.0, 3840.0, 12288.0, -225.0, 116.0, 384.0,
        -7173.0, 2695.0, 7680.0, 3467.0, 7680.0, 38081.0, 61440.0,
    ];
    coefficient_series(eps, &coeffs)
}

fn a2_minus1(eps: f64) -> f64 {
    let eps2 = sq(eps);
    let coeffs = [-11.0, -28.0, -192.0, 0.0, 256.0];
    let value = polyval(3, &coeffs, 0, eps2) / coeffs[4];
    (value - eps) / (1.0 + eps)
}

fn c2_coefficients(eps: f64) -> [f64; SERIES_ORDER] {
    let coeffs = [
        1.0, 2.0, 16.0, 32.0, 35.0, 64.0, 384.0, 2048.0, 15.0, 80.0, 768.0, 7.0, 35.0, 512.0, 63.0,
        1280.0, 77.0, 2048.0,
    ];
    coefficient_series(eps, &coeffs)
}

fn coefficient_series(eps: f64, coeffs: &[f64]) -> [f64; SERIES_ORDER] {
    let eps2 = sq(eps);
    let mut result = [0.0; SERIES_ORDER];
    let mut scale = eps;
    let mut offset = 0;
    for l in 1..=SERIES_ORDER {
        let order = (SERIES_ORDER - l) / 2;
        result[l - 1] = scale * polyval(order, coeffs, offset, eps2) / coeffs[offset + order + 1];
        offset += order + 2;
        scale *= eps;
    }
    result
}

fn a3_polynomial_coefficients(n: f64) -> [f64; SERIES_ORDER] {
    let coeffs = [
        -3.0, 128.0, -2.0, -3.0, 64.0, -1.0, -3.0, -1.0, 16.0, 3.0, -1.0, -2.0, 8.0, 1.0, -1.0,
        2.0, 1.0, 1.0,
    ];
    let mut result = [0.0; SERIES_ORDER];
    let mut offset = 0;
    for (out, j) in (0..SERIES_ORDER).rev().enumerate() {
        let order = (SERIES_ORDER - j - 1).min(j);
        result[out] = polyval(order, &coeffs, offset, n) / coeffs[offset + order + 1];
        offset += order + 2;
    }
    result
}

fn c3_polynomial_coefficients(n: f64) -> [f64; C3_COUNT] {
    let coeffs = [
        3.0, 128.0, 2.0, 5.0, 128.0, -1.0, 3.0, 3.0, 64.0, -1.0, 0.0, 1.0, 8.0, -1.0, 1.0, 4.0,
        5.0, 256.0, 1.0, 3.0, 128.0, -3.0, -2.0, 3.0, 64.0, 1.0, -3.0, 2.0, 32.0, 7.0, 512.0,
        -10.0, 9.0, 384.0, 5.0, -9.0, 5.0, 192.0, 7.0, 512.0, -14.0, 7.0, 512.0, 21.0, 2560.0,
    ];
    let mut result = [0.0; C3_COUNT];
    let mut offset = 0;
    let mut out = 0;
    for l in 1..SERIES_ORDER {
        for j in (l..SERIES_ORDER).rev() {
            let order = (SERIES_ORDER - j - 1).min(j);
            result[out] = polyval(order, &coeffs, offset, n) / coeffs[offset + order + 1];
            out += 1;
            offset += order + 2;
        }
    }
    result
}

fn c4_polynomial_coefficients(n: f64) -> [f64; C4_COUNT] {
    let coeffs = [
        97.0, 15015.0, 1088.0, 156.0, 45045.0, -224.0, -4784.0, 1573.0, 45045.0, -10656.0, 14144.0,
        -4576.0, -858.0, 45045.0, 64.0, 624.0, -4576.0, 6864.0, -3003.0, 15015.0, 100.0, 208.0,
        572.0, 3432.0, -12012.0, 30030.0, 45045.0, 1.0, 9009.0, -2944.0, 468.0, 135135.0, 5792.0,
        1040.0, -1287.0, 135135.0, 5952.0, -11648.0, 9152.0, -2574.0, 135135.0, -64.0, -624.0,
        4576.0, -6864.0, 3003.0, 135135.0, 8.0, 10725.0, 1856.0, -936.0, 225225.0, -8448.0, 4992.0,
        -1144.0, 225225.0, -1440.0, 4160.0, -4576.0, 1716.0, 225225.0, -136.0, 63063.0, 1024.0,
        -208.0, 105105.0, 3584.0, -3328.0, 1144.0, 315315.0, -128.0, 135135.0, -2560.0, 832.0,
        405405.0, 128.0, 99099.0,
    ];
    let mut result = [0.0; C4_COUNT];
    let mut offset = 0;
    let mut out = 0;
    for l in 0..SERIES_ORDER {
        for j in (l..SERIES_ORDER).rev() {
            let order = SERIES_ORDER - j - 1;
            result[out] = polyval(order, &coeffs, offset, n) / coeffs[offset + order + 1];
            out += 1;
            offset += order + 2;
        }
    }
    result
}

fn sine_series(coeffs: &[f64], s: f64, c: f64) -> f64 {
    let two_cos = 2.0 * (c - s) * (c + s);
    let mut k = coeffs.len();
    let mut y0 = 0.0;
    let mut y1 = 0.0;
    if k & 1 == 1 {
        k -= 1;
        y0 = coeffs[k];
    }
    while k > 0 {
        y1 = two_cos * y0 - y1 + coeffs[k - 1];
        y0 = two_cos * y1 - y0 + coeffs[k - 2];
        k -= 2;
    }
    2.0 * s * c * y0
}

fn cosine_series(coeffs: &[f64], s: f64, c: f64) -> f64 {
    let two_cos = 2.0 * (c - s) * (c + s);
    let mut k = coeffs.len();
    let mut y0 = 0.0;
    let mut y1 = 0.0;
    if k & 1 == 1 {
        k -= 1;
        y0 = coeffs[k];
    }
    while k > 0 {
        y1 = two_cos * y0 - y1 + coeffs[k - 1];
        y0 = two_cos * y1 - y0 + coeffs[k - 2];
        k -= 2;
    }
    c * (y0 - y1)
}

impl ReducedPoint {
    fn new(ellipsoid: &GeodesicEllipsoid, sbet: f64, cbet: f64) -> Self {
        Self {
            sbet,
            cbet,
            dn: sqrt(1.0 + ellipsoid.ep2 * sq(sbet)),
        }
    }
}

pub(crate) fn direct_on(
    ellipsoid: &GeodesicEllipsoid,
    lat1: f64,
    lon1: f64,
    azi1: f64,
    s12: f64,
    long_unroll: bool,
    compute_area: bool,
) -> (GeodesicDirectResult, f64) {
    let (sbet1, cbet1) = reduced_latitude(ellipsoid, angle_round(lat1));
    let point1 = ReducedPoint::new(ellipsoid, sbet1, cbet1);
    let (salp1, calp1) = sin_cos_deg(angle_round(normalize_angle_deg(azi1)));
    let salp0 = salp1 * cbet1;
    let calp0 = hypot(calp1, salp1 * sbet1);
    let somg1 = salp0 * sbet1;
    let comg1 = if sbet1 != 0.0 || calp1 != 0.0 {
        cbet1 * calp1
    } else {
        1.0
    };
    let sigma1 = SigmaPoint::normalized(point1, comg1);
    let SigmaPoint {
        ssig: ssig1,
        csig: csig1,
        dn: dn1,
    } = sigma1;

    let k2 = sq(calp0) * ellipsoid.ep2;
    let eps = series_epsilon(k2);
    let a1m1 = a1_minus1(eps);
    let c1 = c1_coefficients(eps);
    let b11 = sine_series(&c1, ssig1, csig1);
    let (sb11, cb11) = (sin(b11), cos(b11));
    let stau1 = ssig1 * cb11 + csig1 * sb11;
    let ctau1 = csig1 * cb11 - ssig1 * sb11;

    let tau12 = s12 / (ellipsoid.b_m * (1.0 + a1m1));
    let (stau12, ctau12) = (sin(tau12), cos(tau12));
    let mut b12 = -sine_series(
        &c1p_coefficients(eps),
        stau1 * ctau12 + ctau1 * stau12,
        ctau1 * ctau12 - stau1 * stau12,
    );
    let mut sig12 = tau12 - (b12 - b11);
    let (mut ssig12, mut csig12) = (sin(sig12), cos(sig12));
    if ellipsoid.f.abs() > 0.01 {
        let ssig2_tmp = ssig1 * csig12 + csig1 * ssig12;
        let csig2_tmp = csig1 * csig12 - ssig1 * ssig12;
        b12 = sine_series(&c1, ssig2_tmp, csig2_tmp);
        let serr = (1.0 + a1m1) * (sig12 + (b12 - b11)) - s12 / ellipsoid.b_m;
        sig12 -= serr / sqrt(1.0 + k2 * sq(ssig2_tmp));
        (ssig12, csig12) = (sin(sig12), cos(sig12));
    }
    let ssig2 = ssig1 * csig12 + csig1 * ssig12;
    let mut csig2 = csig1 * csig12 - ssig1 * ssig12;
    let dn2 = sqrt(1.0 + k2 * sq(ssig2));
    if ellipsoid.f.abs() > 0.01 {
        b12 = sine_series(&c1, ssig2, csig2);
    }
    let sbet2 = calp0 * ssig2;
    let mut cbet2 = hypot(salp0, calp0 * csig2);
    if cbet2 == 0.0 {
        cbet2 = TINY;
        csig2 = TINY;
    }
    let sigma2 = SigmaPoint {
        ssig: ssig2,
        csig: csig2,
        dn: dn2,
    };
    let salp2 = salp0;
    let calp2 = calp0 * csig2;

    let somg2 = salp0 * ssig2;
    let comg2 = csig2;
    let omg12 = if long_unroll {
        let east_sign = 1.0_f64.copysign(salp0);
        east_sign
            * (sig12 - (atan2(ssig2, csig2) - atan2(ssig1, csig1))
                + (atan2(east_sign * somg2, comg2) - atan2(east_sign * somg1, comg1)))
    } else {
        atan2(somg2 * comg1 - comg2 * somg1, comg2 * comg1 + somg2 * somg1)
    };
    let c3 = ellipsoid.c3_coefficients(eps);
    let b312 = sine_series(&c3, ssig2, csig2) - sine_series(&c3, ssig1, csig1);
    let lam12 = omg12 + (-ellipsoid.f * salp0 * ellipsoid.a3(eps)) * (sig12 + b312);
    let lon12 = lam12 / DEG_TO_RAD;
    let lon2 = if long_unroll {
        lon1 + lon12
    } else {
        normalize_angle_deg(normalize_angle_deg(lon1) + normalize_angle_deg(lon12))
    };

    let a2m1 = a2_minus1(eps);
    let c2 = c2_coefficients(eps);
    let ab1 = (1.0 + a1m1) * (b12 - b11);
    let ab2 = (1.0 + a2m1) * (sine_series(&c2, ssig2, csig2) - sine_series(&c2, ssig1, csig1));
    let j12 = (a1m1 - a2m1) * sig12 + (ab1 - ab2);
    let t = k2 * (ssig2 - ssig1) * (ssig2 + ssig1) / (dn1 + dn2);
    let (scale12, scale21) = geodesic_scales(sigma1, sigma2, csig12, t, j12);

    let area_s12 = if compute_area {
        let c4 = ellipsoid.c4_coefficients(eps);
        let a4 = sq(ellipsoid.a_m) * calp0 * salp0 * ellipsoid.e2;
        let b41 = cosine_series(&c4, ssig1, csig1);
        let b42 = cosine_series(&c4, ssig2, csig2);
        let (salp12, calp12) = if calp0 == 0.0 || salp0 == 0.0 {
            (salp2 * calp1 - calp2 * salp1, calp2 * calp1 + salp2 * salp1)
        } else {
            (
                calp0
                    * salp0
                    * if csig12 <= 0.0 {
                        csig1 * (1.0 - csig12) + ssig12 * ssig1
                    } else {
                        ssig12 * (csig1 * ssig12 / (1.0 + csig12) + ssig1)
                    },
                sq(salp0) + sq(calp0) * csig1 * csig2,
            )
        };
        ellipsoid.c2_m2 * atan2(salp12, calp12) + a4 * (b42 - b41)
    } else {
        0.0
    };

    (
        GeodesicDirectResult {
            lat2_deg: atan2_deg(sbet2, ellipsoid.f1 * cbet2),
            lon2_deg: lon2,
            azi2_deg: atan2_deg(salp2, calp2),
            s12_m: s12,
            a12_deg: sig12 / DEG_TO_RAD,
            m12_m: ellipsoid.b_m * reduced_length_over_b(sigma1, sigma2, j12),
            scale12,
            scale21,
        },
        area_s12,
    )
}

fn reduced_length_over_b(p1: SigmaPoint, p2: SigmaPoint, j12: f64) -> f64 {
    p2.dn * (p1.csig * p2.ssig) - p1.dn * (p1.ssig * p2.csig) - p1.csig * p2.csig * j12
}

fn geodesic_scales(p1: SigmaPoint, p2: SigmaPoint, csig12: f64, t: f64, j12: f64) -> (f64, f64) {
    (
        csig12 + (t * p2.ssig - p2.csig * j12) * p1.ssig / p1.dn,
        csig12 - (t * p1.ssig - p1.csig * j12) * p2.ssig / p2.dn,
    )
}

impl InverseSeries {
    fn difference(&self, coeffs: &[f64]) -> f64 {
        sine_series(coeffs, self.sigma2.ssig, self.sigma2.csig)
            - sine_series(coeffs, self.sigma1.ssig, self.sigma1.csig)
    }

    fn lengths(
        &self,
        ellipsoid: &GeodesicEllipsoid,
        cbet1: f64,
        cbet2: f64,
    ) -> (f64, f64, (f64, f64)) {
        let a1m1 = a1_minus1(self.eps);
        let a2m1 = a2_minus1(self.eps);
        let a1 = 1.0 + a1m1;
        let a2 = 1.0 + a2m1;
        let b1 = self.difference(&c1_coefficients(self.eps));
        let b2 = self.difference(&c2_coefficients(self.eps));
        let j12 = (a1m1 - a2m1) * self.sig12 + (a1 * b1 - a2 * b2);
        let p1 = self.sigma1;
        let p2 = self.sigma2;
        let csig12 = p1.csig * p2.csig + p1.ssig * p2.ssig;
        let t = ellipsoid.ep2 * (cbet1 - cbet2) * (cbet1 + cbet2) / (p1.dn + p2.dn);
        (
            a1 * (self.sig12 + b1),
            reduced_length_over_b(p1, p2, j12),
            geodesic_scales(p1, p2, csig12, t, j12),
        )
    }

    fn reduced_length_and_m0(&self) -> (f64, f64) {
        let a1m1 = a1_minus1(self.eps);
        let a2m1 = a2_minus1(self.eps);
        let c1 = c1_coefficients(self.eps);
        let mut combined = c2_coefficients(self.eps);
        // J12 without s12 uses a single combined sine series.
        for (c2, c1) in combined.iter_mut().zip(c1) {
            *c2 = (1.0 + a1m1) * c1 - (1.0 + a2m1) * *c2;
        }
        let m0 = a1m1 - a2m1;
        let j12 = m0 * self.sig12 + self.difference(&combined);
        (reduced_length_over_b(self.sigma1, self.sigma2, j12), m0)
    }

    fn reduced_length_for_derivative(&self) -> f64 {
        self.reduced_length_and_m0().0
    }
}

fn astroid_root(x: f64, y: f64) -> f64 {
    let p = sq(x);
    let q = sq(y);
    let r = (p + q - 1.0) / 6.0;
    if q == 0.0 && r <= 0.0 {
        return 0.0;
    }
    let s = p * q / 4.0;
    let r2 = sq(r);
    let r3 = r * r2;
    let discriminant = s * (s + 2.0 * r3);
    let u = if discriminant >= 0.0 {
        let t3 = s + r3;
        let root = sqrt(discriminant);
        let t = libm::cbrt(t3 + if t3 < 0.0 { -root } else { root });
        r + (t + if t != 0.0 { r2 / t } else { 0.0 })
    } else {
        let angle = atan2(sqrt(-discriminant), -(s + r3));
        r + 2.0 * r * cos(angle / 3.0)
    };
    let v = sqrt(sq(u) + q);
    let uv = if u < 0.0 { q / (v - u) } else { u + v };
    let w = (uv - q) / (2.0 * v);
    uv / (sqrt(uv + sq(w)) + w)
}

fn inverse_start(
    ellipsoid: &GeodesicEllipsoid,
    p1: ReducedPoint,
    p2: ReducedPoint,
    lam12: f64,
    target: (f64, f64),
) -> InverseStart {
    let sbet12 = p2.sbet * p1.cbet - p2.cbet * p1.sbet;
    let cbet12 = p2.cbet * p1.cbet + p2.sbet * p1.sbet;
    let sbet12a = p2.sbet * p1.cbet + p2.cbet * p1.sbet;
    let short = cbet12 >= 0.0 && sbet12 < 0.5 && p2.cbet * lam12 < 0.5;
    let (dnm, (somg12, comg12)) = if short {
        let mut sbetm2 = sq(p1.sbet + p2.sbet);
        sbetm2 /= sbetm2 + sq(p1.cbet + p2.cbet);
        let dnm = sqrt(1.0 + ellipsoid.ep2 * sbetm2);
        let omg12 = lam12 / (ellipsoid.f1 * dnm);
        (dnm, (sin(omg12), cos(omg12)))
    } else {
        (0.0, target)
    };

    let mut salp1 = p2.cbet * somg12;
    let mut calp1 = if comg12 >= 0.0 {
        sbet12 + p2.cbet * p1.sbet * sq(somg12) / (1.0 + comg12)
    } else {
        sbet12a - p2.cbet * p1.sbet * sq(somg12) / (1.0 - comg12)
    };
    let ssig12 = hypot(salp1, calp1);
    let csig12 = p1.sbet * p2.sbet + p1.cbet * p2.cbet * comg12;
    if short && ssig12 < ellipsoid.etol2 {
        let salp2 = p1.cbet * somg12;
        let calp2 = sbet12
            - p1.cbet
                * p2.sbet
                * if comg12 >= 0.0 {
                    sq(somg12) / (1.0 + comg12)
                } else {
                    1.0 - comg12
                };
        return InverseStart::Short {
            sig12: atan2(ssig12, csig12),
            dnm,
            azimuth1: initial_azimuth(salp1, calp1),
            azimuth2: normalize_pair(salp2, calp2),
        };
    }

    if ellipsoid.n.abs() <= 0.1
        && csig12 < 0.0
        && ssig12 < 6.0 * ellipsoid.n.abs() * PI * sq(p1.cbet)
    {
        // Scale around the antipode, with the singularity at (x, y) = (-1, 0).
        let lam12x = atan2(-target.0, -target.1);
        let (x, y, lamscale) = if ellipsoid.f >= 0.0 {
            let eps = series_epsilon(sq(p1.sbet) * ellipsoid.ep2);
            let lamscale = ellipsoid.f * p1.cbet * ellipsoid.a3(eps) * PI;
            let betscale = lamscale * p1.cbet;
            (lam12x / lamscale, sbet12a / betscale, lamscale)
        } else {
            let cbet12a = p2.cbet * p1.cbet - p2.sbet * p1.sbet;
            let bet12a = atan2(sbet12a, cbet12a);
            let series = InverseSeries {
                eps: ellipsoid.n,
                sig12: PI + bet12a,
                sigma1: SigmaPoint {
                    ssig: p1.sbet,
                    csig: -p1.cbet,
                    dn: p1.dn,
                },
                sigma2: SigmaPoint {
                    ssig: p2.sbet,
                    csig: p2.cbet,
                    dn: p2.dn,
                },
            };
            let (m12b, m0) = series.reduced_length_and_m0();
            let x = -1.0 + m12b / (p1.cbet * p2.cbet * m0 * PI);
            let betscale = if x < -0.01 {
                sbet12a / x
            } else {
                -ellipsoid.f * sq(p1.cbet) * PI
            };
            let lamscale = betscale / p1.cbet;
            (x, lam12x / lamscale, lamscale)
        };
        if y > -TOL1 && x > -1.0 - 1000.0 * TOL2 {
            if ellipsoid.f >= 0.0 {
                salp1 = 1.0_f64.min(-x);
                calp1 = -sqrt(1.0 - sq(salp1));
            } else {
                calp1 = (if x > -TOL1 { 0.0_f64 } else { -1.0 }).max(x);
                salp1 = sqrt(1.0 - sq(calp1));
            }
        } else {
            let k = astroid_root(x, y);
            let omg12a = lamscale
                * if ellipsoid.f >= 0.0 {
                    -x * k / (1.0 + k)
                } else {
                    -y * (1.0 + k) / k
                };
            let (somg12, comg12) = (sin(omg12a), -cos(omg12a));
            salp1 = p2.cbet * somg12;
            calp1 = sbet12a - p2.cbet * p1.sbet * sq(somg12) / (1.0 - comg12);
        }
    }
    InverseStart::Newton(initial_azimuth(salp1, calp1))
}

fn initial_azimuth(salp: f64, calp: f64) -> (f64, f64) {
    if salp <= 0.0 {
        (1.0, 0.0)
    } else {
        normalize_pair(salp, calp)
    }
}

fn evaluate_longitude(
    ellipsoid: &GeodesicEllipsoid,
    p1: ReducedPoint,
    p2: ReducedPoint,
    (salp1, mut calp1): (f64, f64),
    (slam12, clam12): (f64, f64),
    differentiate: bool,
) -> LongitudeEvaluation {
    if p1.sbet == 0.0 && calp1 == 0.0 {
        calp1 = -TINY;
    }
    let salp0 = salp1 * p1.cbet;
    let calp0 = hypot(calp1, salp1 * p1.sbet);
    let (somg1, comg1) = (salp0 * p1.sbet, calp1 * p1.cbet);
    let sigma1 = SigmaPoint::normalized(p1, comg1);

    let salp2 = if p2.cbet != p1.cbet {
        salp0 / p2.cbet
    } else {
        salp1
    };
    let calp2 = if p2.cbet != p1.cbet || p2.sbet.abs() != -p1.sbet {
        let difference = if p1.cbet < -p1.sbet {
            (p2.cbet - p1.cbet) * (p1.cbet + p2.cbet)
        } else {
            (p1.sbet - p2.sbet) * (p1.sbet + p2.sbet)
        };
        sqrt(sq(calp1 * p1.cbet) + difference) / p2.cbet
    } else {
        calp1.abs()
    };
    let (somg2, comg2) = (salp0 * p2.sbet, calp2 * p2.cbet);
    let sigma2 = SigmaPoint::normalized(p2, comg2);

    let sig12 = sigma1.arc_to(sigma2);
    let somg12 = 0.0 + (comg1 * somg2 - somg1 * comg2).max(0.0);
    let comg12 = comg1 * comg2 + somg1 * somg2;
    let eta = atan2(
        somg12 * clam12 - comg12 * slam12,
        comg12 * clam12 + somg12 * slam12,
    );
    let eps = series_epsilon(sq(calp0) * ellipsoid.ep2);
    let series = InverseSeries {
        eps,
        sig12,
        sigma1,
        sigma2,
    };
    let b312 = series.difference(&ellipsoid.c3_coefficients(eps));
    let domg12 = -ellipsoid.f * ellipsoid.a3(eps) * salp0 * (sig12 + b312);
    let derivative = if !differentiate {
        0.0
    } else if calp2 == 0.0 {
        -2.0 * ellipsoid.f1 * p1.dn / p1.sbet
    } else {
        series.reduced_length_for_derivative() * (ellipsoid.f1 / (calp2 * p2.cbet))
    };
    LongitudeEvaluation {
        series,
        azimuth2: (salp2, calp2),
        domg12,
        residual: eta + domg12,
        derivative,
    }
}

fn bisect_azimuth_bracket(
    (sin_lower, cos_lower): (f64, f64),
    (sin_upper, cos_upper): (f64, f64),
) -> ((f64, f64), bool) {
    let (sin_mid, cos_mid) =
        normalize_pair((sin_lower + sin_upper) / 2.0, (cos_lower + cos_upper) / 2.0);
    // GeographicLib keeps the cosine differences signed.
    let converged = (sin_lower - sin_mid).abs() + (cos_lower - cos_mid) < TOL0
        || (sin_mid - sin_upper).abs() + (cos_mid - cos_upper) < TOL0;
    ((sin_mid, cos_mid), converged)
}

fn newton_inverse(
    ellipsoid: &GeodesicEllipsoid,
    p1: ReducedPoint,
    p2: ReducedPoint,
    target: (f64, f64),
    (mut salp1, mut calp1): (f64, f64),
    compute_area: bool,
) -> InverseGeometry {
    let (mut salp1a, mut calp1a) = (TINY, 1.0);
    let (mut salp1b, mut calp1b) = (TINY, -1.0);
    let mut near_root = false;
    let mut bracket_converged = false;
    let mut iteration = 0;
    let solution = loop {
        let fast = iteration < NEWTON_FAST_MAX;
        let solution = evaluate_longitude(ellipsoid, p1, p2, (salp1, calp1), target, fast);
        let v = solution.residual;
        let tolerance = if near_root { 8.0 * TOL0 } else { TOL0 };
        if bracket_converged || v.abs() < tolerance || v.is_nan() || iteration == NEWTON_MAX {
            break solution;
        }
        if v > 0.0 && (iteration > NEWTON_FAST_MAX || calp1 / salp1 > calp1b / salp1b) {
            (salp1b, calp1b) = (salp1, calp1);
        } else if v < 0.0 && (iteration > NEWTON_FAST_MAX || calp1 / salp1 < calp1a / salp1a) {
            (salp1a, calp1a) = (salp1, calp1);
        }
        iteration += 1;
        if fast && solution.derivative > 0.0 {
            let dalp1 = -v / solution.derivative;
            if dalp1.abs() < PI {
                let (sdalp1, cdalp1) = (sin(dalp1), cos(dalp1));
                let next_salp1 = salp1 * cdalp1 + calp1 * sdalp1;
                if next_salp1 > 0.0 {
                    let next_calp1 = calp1 * cdalp1 - salp1 * sdalp1;
                    (salp1, calp1) = normalize_pair(next_salp1, next_calp1);
                    near_root = v.abs() <= 16.0 * TOL0;
                    continue;
                }
            }
        }

        // Bisect after the Newton iterations, when the derivative is not
        // positive, or when the step would leave the legal azimuth range.
        ((salp1, calp1), bracket_converged) =
            bisect_azimuth_bracket((salp1a, calp1a), (salp1b, calp1b));
        near_root = false;
    };
    let (distance, reduced_length, scales) = solution.series.lengths(ellipsoid, p1.cbet, p2.cbet);
    let omega12_area = if compute_area {
        let (sdomg12, cdomg12) = (sin(solution.domg12), cos(solution.domg12));
        let (slam12, clam12) = target;
        Some((
            slam12 * cdomg12 - clam12 * sdomg12,
            clam12 * cdomg12 + slam12 * sdomg12,
        ))
    } else {
        None
    };
    InverseGeometry {
        azimuth1: (salp1, calp1),
        azimuth2: solution.azimuth2,
        arc_deg: solution.series.sig12 / DEG_TO_RAD,
        distance_m: distance * ellipsoid.b_m,
        reduced_length_m: reduced_length * ellipsoid.b_m,
        scales,
        p1,
        p2,
        omega12_area,
    }
}

fn canonical_inverse(
    ellipsoid: &GeodesicEllipsoid,
    lat1: f64,
    lat2: f64,
    lon12: f64,
    lon_supplement: f64,
    target: (f64, f64),
    compute_area: bool,
) -> InverseGeometry {
    let (sbet1, cbet1) = reduced_latitude(ellipsoid, lat1);
    let (mut sbet2, mut cbet2) = reduced_latitude(ellipsoid, lat2);
    // Enforce exact symmetry when the better-conditioned latitude difference is zero.
    if cbet1 < -sbet1 {
        if cbet2 == cbet1 {
            sbet2 = sbet1.copysign(sbet2);
        }
    } else if sbet2.abs() == -sbet1 {
        cbet2 = cbet1;
    }
    let p1 = ReducedPoint::new(ellipsoid, sbet1, cbet1);
    let p2 = ReducedPoint::new(ellipsoid, sbet2, cbet2);

    let (slam12, clam12) = target;
    if lat1 == -90.0 || slam12 == 0.0 {
        let sigma1 = SigmaPoint {
            ssig: sbet1,
            csig: clam12 * cbet1,
            dn: p1.dn,
        };
        let sigma2 = SigmaPoint {
            ssig: sbet2,
            csig: cbet2,
            dn: p2.dn,
        };
        let mut sig12 = sigma1.arc_to(sigma2);
        let series = InverseSeries {
            eps: ellipsoid.n,
            sig12,
            sigma1,
            sigma2,
        };
        let (mut distance, mut reduced_length, scales) = series.lengths(ellipsoid, cbet1, cbet2);
        if sig12 < TOL2 || reduced_length >= 0.0 {
            if sig12 < 3.0 * TINY || (sig12 < TOL0 && (distance < 0.0 || reduced_length < 0.0)) {
                (sig12, distance, reduced_length) = (0.0, 0.0, 0.0);
            }
            return InverseGeometry {
                azimuth1: (slam12, clam12),
                azimuth2: (0.0, 1.0),
                arc_deg: sig12 / DEG_TO_RAD,
                distance_m: distance * ellipsoid.b_m,
                reduced_length_m: reduced_length * ellipsoid.b_m,
                scales,
                p1,
                p2,
                omega12_area: None,
            };
        }
    }

    let lam12 = lon12 * DEG_TO_RAD;
    if sbet1 == 0.0 && (ellipsoid.f <= 0.0 || lon_supplement >= ellipsoid.f * 180.0) {
        let sig12 = lam12 / ellipsoid.f1;
        let scale = cos(sig12);
        let omega12_area = if compute_area {
            Some((sin(sig12), cos(sig12)))
        } else {
            None
        };
        return InverseGeometry {
            azimuth1: (1.0, 0.0),
            azimuth2: (1.0, 0.0),
            arc_deg: lon12 / ellipsoid.f1,
            distance_m: ellipsoid.a_m * lam12,
            reduced_length_m: ellipsoid.b_m * sin(sig12),
            scales: (scale, scale),
            p1,
            p2,
            omega12_area,
        };
    }

    match inverse_start(ellipsoid, p1, p2, lam12, target) {
        InverseStart::Short {
            sig12,
            dnm,
            azimuth1,
            azimuth2,
        } => {
            let scale = cos(sig12 / dnm);
            let omega12_area = if compute_area {
                let omg12 = lam12 / (ellipsoid.f1 * dnm);
                Some((sin(omg12), cos(omg12)))
            } else {
                None
            };
            InverseGeometry {
                azimuth1,
                azimuth2,
                arc_deg: sig12 / DEG_TO_RAD,
                distance_m: sig12 * ellipsoid.b_m * dnm,
                reduced_length_m: sq(dnm) * ellipsoid.b_m * sin(sig12 / dnm),
                scales: (scale, scale),
                p1,
                p2,
                omega12_area,
            }
        }
        InverseStart::Newton(azimuth1) => {
            newton_inverse(ellipsoid, p1, p2, target, azimuth1, compute_area)
        }
    }
}

pub(crate) fn inverse_on(
    ellipsoid: &GeodesicEllipsoid,
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
    compute_area: bool,
) -> (GeodesicInverseResult, f64) {
    let (lon12, correction) = longitude_difference(lon1_deg, lon2_deg);
    let mut lon_sign = 1.0_f64.copysign(lon12);
    let lon12 = lon12 * lon_sign;
    let correction = correction * lon_sign;
    let target = sin_cos_longitude(lon12, correction);
    let lon_supplement = (180.0 - lon12) - correction;

    let mut lat1 = angle_round(lat1_deg);
    let mut lat2 = angle_round(lat2_deg);
    let swap_sign = if lat1.abs() < lat2.abs() { -1.0 } else { 1.0 };
    if swap_sign < 0.0 {
        std::mem::swap(&mut lat1, &mut lat2);
        lon_sign = -lon_sign;
    }
    let lat_sign = -1.0_f64.copysign(lat1);
    let mut solution = canonical_inverse(
        ellipsoid,
        lat1 * lat_sign,
        lat2 * lat_sign,
        lon12,
        lon_supplement,
        target,
        compute_area,
    );

    let area_s12 = if compute_area {
        let (salp1, calp1) = solution.azimuth1;
        let (salp2, calp2) = solution.azimuth2;
        let p1 = solution.p1;
        let p2 = solution.p2;
        let salp0 = salp1 * p1.cbet;
        let calp0 = hypot(calp1, salp1 * p1.sbet);
        let mut s12_area = if calp0 != 0.0 && salp0 != 0.0 {
            let (ssig1, csig1) = normalize_pair(p1.sbet, calp1 * p1.cbet);
            let (ssig2, csig2) = normalize_pair(p2.sbet, calp2 * p2.cbet);
            let k2 = sq(calp0) * ellipsoid.ep2;
            let eps = series_epsilon(k2);
            let a4 = sq(ellipsoid.a_m) * calp0 * salp0 * ellipsoid.e2;
            let c4 = ellipsoid.c4_coefficients(eps);
            let b41 = cosine_series(&c4, ssig1, csig1);
            let b42 = cosine_series(&c4, ssig2, csig2);
            a4 * (b42 - b41)
        } else {
            0.0
        };
        let alp12 = match solution.omega12_area {
            Some((somg12, comg12))
                if comg12 > AREA_COMG12_THRESHOLD && p2.sbet - p1.sbet < 1.75 =>
            {
                let domg12 = 1.0 + comg12;
                let dbet1 = 1.0 + p1.cbet;
                let dbet2 = 1.0 + p2.cbet;
                2.0 * atan2(
                    somg12 * (p1.sbet * dbet2 + p2.sbet * dbet1),
                    domg12 * (p1.sbet * p2.sbet + dbet1 * dbet2),
                )
            }
            _ => {
                let mut salp12 = salp2 * calp1 - calp2 * salp1;
                let mut calp12 = calp2 * calp1 + salp2 * salp1;
                if salp12 == 0.0 && calp12 < 0.0 {
                    salp12 = TINY * calp1;
                    calp12 = -1.0;
                }
                atan2(salp12, calp12)
            }
        };
        s12_area += ellipsoid.c2_m2 * alp12;
        s12_area *= swap_sign * lon_sign * lat_sign;
        s12_area + 0.0
    } else {
        0.0
    };

    if swap_sign < 0.0 {
        std::mem::swap(&mut solution.azimuth1, &mut solution.azimuth2);
        std::mem::swap(&mut solution.scales.0, &mut solution.scales.1);
    }
    let (salp1, calp1) = solution.azimuth1;
    let (salp2, calp2) = solution.azimuth2;
    let sin_sign = swap_sign * lon_sign;
    let cos_sign = swap_sign * lat_sign;
    (
        GeodesicInverseResult {
            s12_m: 0.0 + solution.distance_m,
            azi1_deg: atan2_deg(salp1 * sin_sign, calp1 * cos_sign),
            azi2_deg: atan2_deg(salp2 * sin_sign, calp2 * cos_sign),
            a12_deg: solution.arc_deg,
            m12_m: 0.0 + solution.reduced_length_m,
            scale12: solution.scales.0,
            scale21: solution.scales.1,
        },
        area_s12,
    )
}

/// Solve the WGS84 inverse geodesic problem.
///
/// Inputs are point 1 latitude and longitude followed by point 2 latitude and
/// longitude, all in degrees. Longitudes may be outside `[-180, 180]`; they are
/// reduced by the geodesic solver. The returned tuple is `(s12_m, azi1_deg,
/// azi2_deg)`, where `s12_m` is the geodesic distance in meters, `azi1_deg` is
/// the forward azimuth at point 1, and `azi2_deg` is the forward azimuth at
/// point 2.
pub fn geodesic_inverse(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> Result<(f64, f64, f64), GeodesicError> {
    let result = geodesic_inverse_detailed(lat1_deg, lon1_deg, lat2_deg, lon2_deg)?;
    Ok((result.s12_m, result.azi1_deg, result.azi2_deg))
}

/// Solve the WGS84 inverse problem, including auxiliary arc, reduced length,
/// and geodesic scales. Inputs follow [`geodesic_inverse`].
pub fn geodesic_inverse_detailed(
    lat1_deg: f64,
    lon1_deg: f64,
    lat2_deg: f64,
    lon2_deg: f64,
) -> Result<GeodesicInverseResult, GeodesicError> {
    wgs84_ellipsoid().inverse(lat1_deg, lon1_deg, lat2_deg, lon2_deg)
}

/// Solve the WGS84 direct geodesic problem.
///
/// Inputs are point 1 latitude, longitude, forward azimuth, and geodesic
/// distance. Angles are degrees and `s12_m` is meters. Longitudes and azimuths
/// may be outside one turn; they are reduced by the geodesic solver. The
/// returned tuple is `(lat2_deg, lon2_deg, azi2_deg)`.
pub fn geodesic_direct(
    lat1_deg: f64,
    lon1_deg: f64,
    azi1_deg: f64,
    s12_m: f64,
) -> Result<(f64, f64, f64), GeodesicError> {
    let result = geodesic_direct_detailed(lat1_deg, lon1_deg, azi1_deg, s12_m)?;
    Ok((result.lat2_deg, result.lon2_deg, result.azi2_deg))
}

/// Solve the WGS84 direct problem, including auxiliary arc, reduced length,
/// and geodesic scales. Inputs follow [`geodesic_direct`].
pub fn geodesic_direct_detailed(
    lat1_deg: f64,
    lon1_deg: f64,
    azi1_deg: f64,
    s12_m: f64,
) -> Result<GeodesicDirectResult, GeodesicError> {
    wgs84_ellipsoid().direct(lat1_deg, lon1_deg, azi1_deg, s12_m)
}

#[cfg(test)]
mod tests {
    use super::bisect_azimuth_bracket;

    // Normalizing this bracket's midpoint leaves its cosine outside the
    // bracket. No WGS84 inverse input is known to reach that state, so the
    // convergence test is checked directly.
    #[test]
    fn azimuth_bisection_uses_signed_cosine_differences() {
        let (sin_lower, cos_lower) = (
            f64::from_bits(0x3fc8_15e7_c781_3da4),
            f64::from_bits(0x3fef_6daa_122f_64fe),
        );
        let (sin_upper, cos_upper) = (
            f64::from_bits(0x3fc8_15e7_c781_3da8),
            f64::from_bits(0x3fef_6daa_122f_64fd),
        );
        let ((_, cos_mid), converged) =
            bisect_azimuth_bracket((sin_lower, cos_lower), (sin_upper, cos_upper));
        assert!(cos_mid < cos_upper);
        assert!(converged);

        let ((_, cos_mid), converged) =
            bisect_azimuth_bracket((sin_upper, -cos_upper), (sin_lower, -cos_lower));
        assert!(cos_mid > -cos_upper);
        assert!(converged);
    }
}
