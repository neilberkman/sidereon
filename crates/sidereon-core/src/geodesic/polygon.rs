//! Geodesic polygon area and perimeter on an ellipsoid of revolution.
//!
//! Follows GeographicLib 2.2's `geod_polygon_*` and `geod_polygonarea`
//! (Karney 2013, Section 6). Perimeter and area are accumulated with Shewchuk
//! two-double compensated sums (`Accumulator`) and exact prime-meridian
//! crossing counts so rings enclosing a pole or crossing the antimeridian
//! retain full ellipsoid accuracy.

use super::{
    direct_on, invalid_input, inverse_on, longitude_difference, non_finite, normalize_angle_deg,
    sum_with_error, validate_latitude, wgs84_ellipsoid, GeodesicEllipsoid, GeodesicError,
};
use crate::validate;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Accumulator {
    s0: f64,
    s1: f64,
}

impl Accumulator {
    const ZERO: Self = Self { s0: 0.0, s1: 0.0 };

    fn from_scalar(value: f64) -> Self {
        Self { s0: value, s1: 0.0 }
    }

    fn add(&mut self, y: f64) {
        let (z, u) = sum_with_error(y, self.s1);
        let (s0, s1) = sum_with_error(z, self.s0);
        self.s0 = s0;
        if self.s0 == 0.0 {
            self.s0 = u;
            self.s1 = s1;
        } else {
            self.s1 = s1 + u;
        }
    }

    fn sum_with(&self, y: f64) -> f64 {
        let mut copy = *self;
        copy.add(y);
        copy.s0
    }

    fn negate(&mut self) {
        self.s0 = -self.s0;
        self.s1 = -self.s1;
    }

    fn rem(&mut self, y: f64) {
        self.s0 = libm::remainder(self.s0, y);
        self.add(0.0);
    }

    fn is_finite(&self) -> bool {
        self.s0.is_finite() && self.s1.is_finite()
    }
}

/// Orientation and sign options for geodesic polygon area reduction.
///
/// Mirrors GeographicLib's `reverse` and `sign` arguments to
/// `geod_polygon_compute`, `geod_polygon_testpoint`, and
/// `geod_polygon_testedge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GeodesicPolygonOptions {
    /// When `false` (default), counter-clockwise traversal yields positive
    /// area. When `true`, clockwise traversal yields positive area.
    pub reverse: bool,
    /// When `true` (default), area is reduced into `(-A0 / 2, A0 / 2]`, where
    /// `A0` is the total surface area of the ellipsoid, so opposite traversal
    /// produces negative area. When `false`, area is reduced into `[0, A0)`,
    /// giving the positive enclosed area even for polygons larger than half
    /// the ellipsoid.
    pub signed: bool,
}

impl Default for GeodesicPolygonOptions {
    fn default() -> Self {
        Self {
            reverse: false,
            signed: true,
        }
    }
}

impl GeodesicPolygonOptions {
    /// Construct polygon reduction options with explicit `reverse` and `signed` flags.
    pub const fn new(reverse: bool, signed: bool) -> Self {
        Self { reverse, signed }
    }

    /// Set whether clockwise traversal counts as positive area.
    pub const fn with_reverse(mut self, reverse: bool) -> Self {
        self.reverse = reverse;
        self
    }

    /// Set whether area is reduced to signed `(-A0 / 2, A0 / 2]` (`true`) or
    /// unsigned `[0, A0)` (`false`).
    pub const fn with_signed(mut self, signed: bool) -> Self {
        self.signed = signed;
        self
    }
}

/// Vertex count, perimeter/length, and optional area of a geodesic polygon or polyline.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GeodesicPolygonResult {
    /// Number of vertices in the polygon or polyline.
    pub vertices: usize,
    /// Perimeter of a closed polygon or length of an open polyline, in meters.
    pub perimeter_m: f64,
    /// Enclosed area in square meters for a closed polygon, or `None` for an
    /// open polyline.
    pub area_m2: Option<f64>,
}

/// Net area and combined perimeter of a geodesic polygon with separate hole rings.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GeodesicPolygonWithHolesResult {
    /// Area of the exterior ring in square meters, reduced according to the
    /// requested [`GeodesicPolygonOptions`].
    pub exterior_area_m2: f64,
    /// Sum of the unsigned areas of all hole rings in square meters.
    pub holes_area_m2: f64,
    /// Net enclosed area (`|exterior_area_m2| - holes_area_m2`) in square meters.
    pub area_m2: f64,
    /// Combined perimeter of the exterior ring and all hole rings in meters.
    pub perimeter_m: f64,
    /// Number of hole rings supplied.
    pub hole_count: usize,
}

/// Incremental geodesic polygon or polyline accumulator.
///
/// Mirrors GeographicLib 2.2's `struct geod_polygon` (`geod_polygon_init`,
/// `geod_polygon_addpoint`, `geod_polygon_addedge`, `geod_polygon_compute`,
/// `geod_polygon_testpoint`, `geod_polygon_testedge`, `geod_polygon_clear`).
///
/// Vertices may be added incrementally by latitude/longitude ([`add_point`](Self::add_point))
/// or by azimuth and edge length ([`add_edge`](Self::add_edge)), and tentative
/// closing vertices or edges may be queried without modifying state via
/// [`test_point`](Self::test_point) and [`test_edge`](Self::test_edge).
///
/// # Self-intersecting rings
///
/// Following GeographicLib's definition, arbitrarily complex rings are allowed
/// and self-intersecting rings accumulate area algebraically: opposing loops
/// (such as the two halves of a figure-8) cancel in proportion to their signed
/// areas.
///
/// # Examples
///
/// ```
/// use sidereon_core::geodesic::{GeodesicPolygon, GeodesicPolygonOptions};
///
/// let mut poly = GeodesicPolygon::wgs84();
/// poly.add_point(0.0, 0.0)?;
/// poly.add_point(0.0, 90.0)?;
/// let preview = poly.test_point(90.0, 0.0)?;
/// assert_eq!(preview.vertices, 3);
///
/// poly.add_point(90.0, 0.0)?;
/// let res = poly.compute_with(GeodesicPolygonOptions::default())?;
/// assert_eq!(res.vertices, 3);
/// assert!((res.area_m2.unwrap() - 6.375_820_271_551_1e13).abs() < 1.0e5);
/// # Ok::<(), sidereon_core::geodesic::GeodesicError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeodesicPolygon {
    ellipsoid: GeodesicEllipsoid,
    polyline: bool,
    lat0_deg: f64,
    lon0_deg: f64,
    lat_deg: f64,
    lon_deg: f64,
    perimeter: Accumulator,
    area: Accumulator,
    crossings: i64,
    num: usize,
}

impl GeodesicPolygon {
    /// Create an empty closed-polygon accumulator on `ellipsoid`.
    pub const fn new(ellipsoid: GeodesicEllipsoid) -> Self {
        Self {
            ellipsoid,
            polyline: false,
            lat0_deg: 0.0,
            lon0_deg: 0.0,
            lat_deg: 0.0,
            lon_deg: 0.0,
            perimeter: Accumulator::ZERO,
            area: Accumulator::ZERO,
            crossings: 0,
            num: 0,
        }
    }

    /// Create an empty closed-polygon accumulator on the WGS84 ellipsoid.
    pub fn wgs84() -> Self {
        Self::new(*wgs84_ellipsoid())
    }

    /// Create an empty open-polyline accumulator on `ellipsoid`.
    pub const fn polyline(ellipsoid: GeodesicEllipsoid) -> Self {
        let mut poly = Self::new(ellipsoid);
        poly.polyline = true;
        poly
    }

    /// Create an empty open-polyline accumulator on the WGS84 ellipsoid.
    pub fn wgs84_polyline() -> Self {
        Self::polyline(*wgs84_ellipsoid())
    }

    /// Reset the accumulator to empty while keeping the ellipsoid and polygon/polyline mode.
    pub fn clear(&mut self) {
        self.lat0_deg = 0.0;
        self.lon0_deg = 0.0;
        self.lat_deg = 0.0;
        self.lon_deg = 0.0;
        self.perimeter = Accumulator::ZERO;
        self.area = Accumulator::ZERO;
        self.crossings = 0;
        self.num = 0;
    }

    /// Number of vertices added so far.
    pub const fn count(&self) -> usize {
        self.num
    }

    /// Whether this accumulator measures an open polyline (`true`) or a closed
    /// polygon (`false`).
    pub const fn is_polyline(&self) -> bool {
        self.polyline
    }

    /// Ellipsoid used by this accumulator.
    pub const fn ellipsoid(&self) -> GeodesicEllipsoid {
        self.ellipsoid
    }

    /// Current vertex `(lat_deg, lon_deg)`, or `None` if no vertex has been added.
    pub const fn current_point_deg(&self) -> Option<(f64, f64)> {
        if self.num == 0 {
            None
        } else {
            Some((self.lat_deg, self.lon_deg))
        }
    }

    /// Add a vertex `(lat_deg, lon_deg)` in degrees.
    ///
    /// Rejects non-finite coordinates or latitudes outside `[-90, 90]` degrees
    /// without modifying the accumulator.
    pub fn add_point(&mut self, lat_deg: f64, lon_deg: f64) -> Result<(), GeodesicError> {
        validate_latitude("lat_deg", lat_deg)?;
        validate::finite(lon_deg, "lon_deg").map_err(non_finite)?;
        if self.num == 0 {
            self.lat0_deg = lat_deg;
            self.lon0_deg = lon_deg;
            self.lat_deg = lat_deg;
            self.lon_deg = lon_deg;
            self.num = 1;
            return Ok(());
        }

        let (inv, area_s12) = inverse_on(
            &self.ellipsoid,
            self.lat_deg,
            self.lon_deg,
            lat_deg,
            lon_deg,
            !self.polyline,
        );
        let mut next_perimeter = self.perimeter;
        next_perimeter.add(inv.s12_m);
        let mut next_area = self.area;
        let mut next_crossings = self.crossings;
        if !self.polyline {
            next_area.add(area_s12);
            next_crossings = next_crossings.wrapping_add(transit(self.lon_deg, lon_deg));
        }
        if !next_perimeter.is_finite() || (!self.polyline && !next_area.is_finite()) {
            return Err(invalid_input(
                "polygon",
                "accumulated perimeter or area is not finite",
            ));
        }
        self.perimeter = next_perimeter;
        self.area = next_area;
        self.crossings = next_crossings;
        self.lat_deg = lat_deg;
        self.lon_deg = lon_deg;
        self.num = self
            .num
            .checked_add(1)
            .ok_or_else(|| invalid_input("polygon", "vertex count overflow"))?;
        Ok(())
    }

    /// Add an edge from the current vertex along forward azimuth `azi_deg`
    /// (degrees) for signed distance `length_m` (meters).
    ///
    /// Requires at least one vertex to have been added via [`add_point`](Self::add_point).
    /// Matches GeographicLib's `geod_polygon_addedge` (using unrolled longitude
    /// so prime-meridian crossings are counted even on edges spanning more than
    /// 180 degrees). Leaves the accumulator unchanged on error.
    pub fn add_edge(&mut self, azi_deg: f64, length_m: f64) -> Result<(), GeodesicError> {
        validate::finite(azi_deg, "azi_deg").map_err(non_finite)?;
        validate::finite(length_m, "length_m").map_err(non_finite)?;
        if self.num == 0 {
            return Err(invalid_input(
                "polygon",
                "cannot add an edge before adding a starting point",
            ));
        }
        let (dir, area_s12) = direct_on(
            &self.ellipsoid,
            self.lat_deg,
            self.lon_deg,
            azi_deg,
            length_m,
            true,
            !self.polyline,
        );
        if !dir.lat2_deg.is_finite() || !dir.lon2_deg.is_finite() {
            return Err(invalid_input(
                "length_m",
                "edge endpoint coordinates are not finite",
            ));
        }
        let mut next_perimeter = self.perimeter;
        next_perimeter.add(length_m);
        let mut next_area = self.area;
        let mut next_crossings = self.crossings;
        if !self.polyline {
            next_area.add(area_s12);
            next_crossings =
                next_crossings.wrapping_add(transit_direct(self.lon_deg, dir.lon2_deg));
        }
        if !next_perimeter.is_finite() || (!self.polyline && !next_area.is_finite()) {
            return Err(invalid_input(
                "length_m",
                "accumulated perimeter or area is not finite",
            ));
        }
        self.perimeter = next_perimeter;
        self.area = next_area;
        self.crossings = next_crossings;
        self.lat_deg = dir.lat2_deg;
        self.lon_deg = dir.lon2_deg;
        self.num = self
            .num
            .checked_add(1)
            .ok_or_else(|| invalid_input("polygon", "vertex count overflow"))?;
        Ok(())
    }

    /// Compute the current perimeter and area using default options
    /// (counter-clockwise positive, signed).
    ///
    /// More points or edges may be added after calling this method.
    pub fn compute(&self) -> Result<GeodesicPolygonResult, GeodesicError> {
        self.compute_with(GeodesicPolygonOptions::default())
    }

    /// Compute the current perimeter and area using `options`.
    ///
    /// More points or edges may be added after calling this method.
    pub fn compute_with(
        &self,
        options: GeodesicPolygonOptions,
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        if self.num < 2 {
            return Ok(GeodesicPolygonResult {
                vertices: self.num,
                perimeter_m: 0.0,
                area_m2: if self.polyline { None } else { Some(0.0) },
            });
        }
        if self.polyline {
            if !self.perimeter.s0.is_finite() {
                return Err(invalid_input("polygon", "polyline length is not finite"));
            }
            return Ok(GeodesicPolygonResult {
                vertices: self.num,
                perimeter_m: self.perimeter.s0,
                area_m2: None,
            });
        }
        let (inv, area_s12) = inverse_on(
            &self.ellipsoid,
            self.lat_deg,
            self.lon_deg,
            self.lat0_deg,
            self.lon0_deg,
            true,
        );
        let perimeter_m = self.perimeter.sum_with(inv.s12_m);
        let mut area_acc = self.area;
        area_acc.add(area_s12);
        let crossings = self
            .crossings
            .wrapping_add(transit(self.lon_deg, self.lon0_deg));
        let area_m2 = area_reduce_acc(
            area_acc,
            self.ellipsoid.total_area_m2(),
            crossings,
            options.reverse,
            options.signed,
        );
        if !perimeter_m.is_finite() || !area_m2.is_finite() {
            return Err(invalid_input(
                "polygon",
                "computed perimeter or area is not finite",
            ));
        }
        Ok(GeodesicPolygonResult {
            vertices: self.num,
            perimeter_m,
            area_m2: Some(area_m2),
        })
    }

    /// Compute the perimeter and area as if `(lat_deg, lon_deg)` were added as
    /// a tentative final vertex, without mutating the accumulator, using default
    /// options.
    ///
    /// Matches GeographicLib's `geod_polygon_testpoint` (which accumulates the
    /// tentative closing legs in standard binary64 arithmetic).
    pub fn test_point(
        &self,
        lat_deg: f64,
        lon_deg: f64,
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        self.test_point_with(lat_deg, lon_deg, GeodesicPolygonOptions::default())
    }

    /// Compute the perimeter and area as if `(lat_deg, lon_deg)` were added as
    /// a tentative final vertex, without mutating the accumulator, using `options`.
    pub fn test_point_with(
        &self,
        lat_deg: f64,
        lon_deg: f64,
        options: GeodesicPolygonOptions,
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        validate_latitude("lat_deg", lat_deg)?;
        validate::finite(lon_deg, "lon_deg").map_err(non_finite)?;
        let num = self
            .num
            .checked_add(1)
            .ok_or_else(|| invalid_input("polygon", "vertex count overflow"))?;
        if num == 1 {
            return Ok(GeodesicPolygonResult {
                vertices: 1,
                perimeter_m: 0.0,
                area_m2: if self.polyline { None } else { Some(0.0) },
            });
        }
        let mut perimeter_m = self.perimeter.s0;
        let mut tempsum = if self.polyline { 0.0 } else { self.area.s0 };
        let mut crossings = self.crossings;
        let legs = if self.polyline { 1 } else { 2 };
        for i in 0..legs {
            let (lat1, lon1) = if i == 0 {
                (self.lat_deg, self.lon_deg)
            } else {
                (lat_deg, lon_deg)
            };
            let (lat2, lon2) = if i == 0 {
                (lat_deg, lon_deg)
            } else {
                (self.lat0_deg, self.lon0_deg)
            };
            let (inv, area_s12) =
                inverse_on(&self.ellipsoid, lat1, lon1, lat2, lon2, !self.polyline);
            perimeter_m += inv.s12_m;
            if !self.polyline {
                tempsum += area_s12;
                crossings = crossings.wrapping_add(transit(lon1, lon2));
            }
        }
        if self.polyline {
            if !perimeter_m.is_finite() {
                return Err(invalid_input("polygon", "polyline length is not finite"));
            }
            return Ok(GeodesicPolygonResult {
                vertices: num,
                perimeter_m,
                area_m2: None,
            });
        }
        let area_m2 = area_reduce_scalar(
            tempsum,
            self.ellipsoid.total_area_m2(),
            crossings,
            options.reverse,
            options.signed,
        );
        if !perimeter_m.is_finite() || !area_m2.is_finite() {
            return Err(invalid_input(
                "polygon",
                "computed perimeter or area is not finite",
            ));
        }
        Ok(GeodesicPolygonResult {
            vertices: num,
            perimeter_m,
            area_m2: Some(area_m2),
        })
    }

    /// Compute the perimeter and area as if an edge `(azi_deg, length_m)` were
    /// added from the current vertex, without mutating the accumulator, using
    /// default options.
    ///
    /// Matches GeographicLib's `geod_polygon_testedge`, except that calling it
    /// on an empty polygon returns [`GeodesicError::InvalidInput`] rather than
    /// `NaN`.
    pub fn test_edge(
        &self,
        azi_deg: f64,
        length_m: f64,
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        self.test_edge_with(azi_deg, length_m, GeodesicPolygonOptions::default())
    }

    /// Compute the perimeter and area as if an edge `(azi_deg, length_m)` were
    /// added from the current vertex, without mutating the accumulator, using
    /// `options`.
    pub fn test_edge_with(
        &self,
        azi_deg: f64,
        length_m: f64,
        options: GeodesicPolygonOptions,
    ) -> Result<GeodesicPolygonResult, GeodesicError> {
        validate::finite(azi_deg, "azi_deg").map_err(non_finite)?;
        validate::finite(length_m, "length_m").map_err(non_finite)?;
        if self.num == 0 {
            return Err(invalid_input(
                "polygon",
                "cannot test an edge before adding a starting point",
            ));
        }
        let num = self
            .num
            .checked_add(1)
            .ok_or_else(|| invalid_input("polygon", "vertex count overflow"))?;
        let mut perimeter_m = self.perimeter.s0 + length_m;
        if self.polyline {
            if !perimeter_m.is_finite() {
                return Err(invalid_input("length_m", "polyline length is not finite"));
            }
            return Ok(GeodesicPolygonResult {
                vertices: num,
                perimeter_m,
                area_m2: None,
            });
        }
        let mut tempsum = self.area.s0;
        let mut crossings = self.crossings;
        let (dir, area_s12_edge) = direct_on(
            &self.ellipsoid,
            self.lat_deg,
            self.lon_deg,
            azi_deg,
            length_m,
            true,
            true,
        );
        if !dir.lat2_deg.is_finite() || !dir.lon2_deg.is_finite() {
            return Err(invalid_input(
                "length_m",
                "edge endpoint coordinates are not finite",
            ));
        }
        tempsum += area_s12_edge;
        crossings = crossings.wrapping_add(transit_direct(self.lon_deg, dir.lon2_deg));
        let (inv, area_s12_close) = inverse_on(
            &self.ellipsoid,
            dir.lat2_deg,
            dir.lon2_deg,
            self.lat0_deg,
            self.lon0_deg,
            true,
        );
        perimeter_m += inv.s12_m;
        tempsum += area_s12_close;
        crossings = crossings.wrapping_add(transit(dir.lon2_deg, self.lon0_deg));
        let area_m2 = area_reduce_scalar(
            tempsum,
            self.ellipsoid.total_area_m2(),
            crossings,
            options.reverse,
            options.signed,
        );
        if !perimeter_m.is_finite() || !area_m2.is_finite() {
            return Err(invalid_input(
                "length_m",
                "computed perimeter or area is not finite",
            ));
        }
        Ok(GeodesicPolygonResult {
            vertices: num,
            perimeter_m,
            area_m2: Some(area_m2),
        })
    }
}

/// Compute the signed area and perimeter of a closed geodesic polygon on WGS84.
///
/// Vertices are `(lat_deg, lon_deg)` pairs in degrees. There is no need to
/// repeat the first vertex at the end, although repeating it leaves the area
/// and perimeter unchanged. Counter-clockwise traversal produces positive area
/// and clockwise traversal produces negative area (matching GeographicLib 2.2's
/// `geod_polygonarea`).
///
/// Self-intersecting rings accumulate area algebraically: opposing loops cancel
/// in proportion to their signed areas.
///
/// # Examples
///
/// ```
/// use sidereon_core::geodesic::geodesic_polygon_area_perimeter;
///
/// // Geodesic octant triangle (0N,0E) -> (0N,90E) -> (90N,0E) on WGS84.
/// let res = geodesic_polygon_area_perimeter(&[(0.0, 0.0), (0.0, 90.0), (90.0, 0.0)])?;
/// assert_eq!(res.vertices, 3);
/// assert!((res.perimeter_m - 30_022_685.630_02).abs() < 1.0e-2);
/// assert!((res.area_m2.unwrap() - 6.375_820_271_551_1e13).abs() < 1.0e5);
/// # Ok::<(), sidereon_core::geodesic::GeodesicError>(())
/// ```
pub fn geodesic_polygon_area_perimeter(
    vertices_deg: &[(f64, f64)],
) -> Result<GeodesicPolygonResult, GeodesicError> {
    wgs84_ellipsoid().polygon_area_perimeter(vertices_deg)
}

/// Compute the area and perimeter of a closed geodesic polygon on WGS84 with
/// caller-specified orientation and sign options.
///
/// Pass [`GeodesicPolygonOptions::new(false, false)`](GeodesicPolygonOptions::new)
/// to measure a counter-clockwise polygon covering more than half the Earth.
pub fn geodesic_polygon_area_perimeter_with(
    vertices_deg: &[(f64, f64)],
    options: GeodesicPolygonOptions,
) -> Result<GeodesicPolygonResult, GeodesicError> {
    wgs84_ellipsoid().polygon_area_perimeter_with(vertices_deg, options)
}

/// Compute the length of an open geodesic polyline on WGS84.
///
/// Vertices are `(lat_deg, lon_deg)` pairs in degrees. The returned
/// [`GeodesicPolygonResult::area_m2`] is `None`.
///
/// # Examples
///
/// ```
/// use sidereon_core::geodesic::geodesic_polyline_length;
///
/// let line = geodesic_polyline_length(&[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)])?;
/// assert_eq!(line.vertices, 3);
/// assert!(line.area_m2.is_none());
/// assert!(line.perimeter_m > 220_000.0 && line.perimeter_m < 225_000.0);
/// # Ok::<(), sidereon_core::geodesic::GeodesicError>(())
/// ```
pub fn geodesic_polyline_length(
    vertices_deg: &[(f64, f64)],
) -> Result<GeodesicPolygonResult, GeodesicError> {
    wgs84_ellipsoid().polyline_length(vertices_deg)
}

/// Compute the net area and total perimeter of a closed WGS84 geodesic polygon
/// with zero or more separate hole rings.
///
/// Each hole ring is evaluated independently and subtracted by its unsigned
/// area magnitude regardless of whether the hole is wound clockwise or
/// counter-clockwise.
///
/// # Examples
///
/// ```
/// use sidereon_core::geodesic::geodesic_polygon_with_holes_area_perimeter;
///
/// let outer = [(0.0, 0.0), (0.0, 2.0), (2.0, 2.0), (2.0, 0.0)];
/// let hole = [(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)];
/// let res = geodesic_polygon_with_holes_area_perimeter(&outer, &[&hole])?;
/// assert_eq!(res.hole_count, 1);
/// assert!(res.area_m2 > 0.0 && res.area_m2 < res.exterior_area_m2);
/// # Ok::<(), sidereon_core::geodesic::GeodesicError>(())
/// ```
pub fn geodesic_polygon_with_holes_area_perimeter(
    exterior_deg: &[(f64, f64)],
    holes_deg: &[&[(f64, f64)]],
) -> Result<GeodesicPolygonWithHolesResult, GeodesicError> {
    wgs84_ellipsoid().polygon_with_holes_area_perimeter(exterior_deg, holes_deg)
}

/// Compute the net area and total perimeter of a closed WGS84 geodesic polygon
/// with separate hole rings, applying `options` to the exterior ring.
pub fn geodesic_polygon_with_holes_area_perimeter_with(
    exterior_deg: &[(f64, f64)],
    holes_deg: &[&[(f64, f64)]],
    options: GeodesicPolygonOptions,
) -> Result<GeodesicPolygonWithHolesResult, GeodesicError> {
    wgs84_ellipsoid().polygon_with_holes_area_perimeter_with(exterior_deg, holes_deg, options)
}

pub(super) fn polygon_with_holes_on(
    ellipsoid: &GeodesicEllipsoid,
    exterior_deg: &[(f64, f64)],
    holes_deg: &[&[(f64, f64)]],
    options: GeodesicPolygonOptions,
) -> Result<GeodesicPolygonWithHolesResult, GeodesicError> {
    let ext = ellipsoid.polygon_area_perimeter_with(exterior_deg, options)?;
    let exterior_area_m2 = ext.area_m2.unwrap_or(0.0);
    let mut perimeter_acc = Accumulator::from_scalar(ext.perimeter_m);
    let mut holes_acc = Accumulator::ZERO;
    let mut net_acc = Accumulator::from_scalar(exterior_area_m2.abs());

    for hole_ring in holes_deg {
        let hole = ellipsoid.polygon_area_perimeter(hole_ring)?;
        let hole_mag = hole.area_m2.unwrap_or(0.0).abs();
        perimeter_acc.add(hole.perimeter_m);
        holes_acc.add(hole_mag);
        net_acc.add(-hole_mag);
    }

    let holes_area_m2 = 0.0 + holes_acc.s0;
    let area_m2 = 0.0 + net_acc.s0;
    let perimeter_m = 0.0 + perimeter_acc.s0;
    if !(exterior_area_m2.is_finite()
        && holes_area_m2.is_finite()
        && area_m2.is_finite()
        && perimeter_m.is_finite())
    {
        return Err(invalid_input(
            "polygon",
            "combined polygon-with-holes area or perimeter is not finite",
        ));
    }

    Ok(GeodesicPolygonWithHolesResult {
        exterior_area_m2,
        holes_area_m2,
        area_m2,
        perimeter_m,
        hole_count: holes_deg.len(),
    })
}

fn transit(lon1: f64, lon2: f64) -> i64 {
    let (lon12, _) = longitude_difference(lon1, lon2);
    let lon1 = normalize_angle_deg(lon1);
    let lon2 = normalize_angle_deg(lon2);
    if lon12 > 0.0 && ((lon1 < 0.0 && lon2 >= 0.0) || (lon1 > 0.0 && lon2 == 0.0)) {
        1
    } else if lon12 < 0.0 && lon1 >= 0.0 && lon2 < 0.0 {
        -1
    } else {
        0
    }
}

fn transit_direct(lon1: f64, lon2: f64) -> i64 {
    let lon1 = libm::remainder(lon1, 720.0);
    let lon2 = libm::remainder(lon2, 720.0);
    let p2 = if (0.0..360.0).contains(&lon2) { 0 } else { 1 };
    let p1 = if (0.0..360.0).contains(&lon1) { 0 } else { 1 };
    p2 - p1
}

fn area_reduce_acc(
    mut area: Accumulator,
    area0: f64,
    crossings: i64,
    reverse: bool,
    signed: bool,
) -> f64 {
    area.rem(area0);
    if crossings & 1 != 0 {
        area.add((if area.s0 < 0.0 { 1.0 } else { -1.0 }) * area0 / 2.0);
    }
    if !reverse {
        area.negate();
    }
    if signed {
        if area.s0 > area0 / 2.0 {
            area.add(-area0);
        } else if area.s0 <= -area0 / 2.0 {
            area.add(area0);
        }
    } else if area.s0 >= area0 {
        area.add(-area0);
    } else if area.s0 < 0.0 {
        area.add(area0);
    }
    0.0 + area.s0
}

fn area_reduce_scalar(
    mut area: f64,
    area0: f64,
    crossings: i64,
    reverse: bool,
    signed: bool,
) -> f64 {
    area = libm::remainder(area, area0);
    if crossings & 1 != 0 {
        area += (if area < 0.0 { 1.0 } else { -1.0 }) * area0 / 2.0;
    }
    if !reverse {
        area *= -1.0;
    }
    if signed {
        if area > area0 / 2.0 {
            area -= area0;
        } else if area <= -area0 / 2.0 {
            area += area0;
        }
    } else if area >= area0 {
        area -= area0;
    } else if area < 0.0 {
        area += area0;
    }
    0.0 + area
}
