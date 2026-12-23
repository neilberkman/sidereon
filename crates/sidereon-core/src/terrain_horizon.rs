//! Terrain horizon mask over DTED and memory-mapped terrain stores.
//!
//! [`HorizonMask::compute`] (also available as [`horizon_mask`]) computes, for
//! each azimuth sector around a ground station, the largest terrain elevation
//! angle seen from the antenna and the range of the terrain point that sets it.
//! The resulting [`HorizonMask`] supports O(1) lookup at any azimuth and
//! returns a three-valued [`HorizonVerdict`] (`Blocked`, `Clear`, or `Unknown`)
//! for any topocentric direction or Earth-fixed target position.
//!
//! # Geometry and reference models
//!
//! Every numerical step reuses the reference implementations already pinned in
//! this crate:
//!
//! - **Station frame and look angles (RTKLIB):** the station's local East-North-Up
//!   basis comes from RTKLIB `ecef2pos` and `xyz2enu`
//!   ([`crate::dop::ecef_to_enu_rotation`]). Sample rays radiate outward from
//!   the antenna in that local horizontal tangent plane at horizontal distances
//!   `min_range_m + j * range_step_m <= max_range_m`. Each ray point is mapped
//!   to WGS84 geodetic coordinates with RTKLIB `ecef2pos`, placed on the
//!   terrain surface with RTKLIB `pos2ecef`, and evaluated for elevation angle
//!   and 3D Euclidean range with RTKLIB `satazel` (the same angles
//!   [`crate::geometry::try_azimuth_elevation_rtklib`] returns). Atmospheric
//!   refraction is not applied.
//! - **Terrain heights (GDAL 3.10.3):** orthometric heights `H` above EGM96
//!   mean sea level come from the GDAL 3.10.3 DTED inverse geotransform and
//!   bilinear (or nearest-posting) kernel shared by [`MmapTerrain`] and
//!   [`DtedTerrain`].
//! - **Vertical datum (PROJ 9.3.0):** each orthometric height `H` is converted
//!   to a WGS84 ellipsoidal height `h = H + N` using the configured
//!   [`HorizonEarthModel`] (`EGM96` 1-degree embedded grid by default, or a
//!   caller-supplied `WW15MGH.DAC` 15-arcminute or custom [`GeoidGrid`]),
//!   interpolated with PROJ 9.3.0 `vgridshift` arithmetic.
//!
//! Because sampling runs in 3D Earth-fixed Cartesian space and uses the
//! RTKLIB local frame at the observer, stations at the North or South Pole,
//! rays crossing a pole, rays crossing the antimeridian (`±180°`), and
//! stations on tile edges or corners are handled without coordinate
//! singularities. At the poles, azimuth `0°` follows RTKLIB's `xyz2enu`
//! convention (`lon = 0`), matching
//! [`crate::geometry::try_azimuth_elevation_rtklib`] and
//! [`HorizonMask::verdict_for_target`].
//!
//! # Missing tiles, void postings, and geoid no-data cells
//!
//! Missing terrain tiles, DTED null (void) postings, and geoid grid no-data
//! cells never read as sea level or open sky, for either [`MmapTerrain`] or
//! [`DtedTerrain`]:
//!
//! - Under [`HorizonCoveragePolicy::RequireComplete`] (the default), any sample
//!   falling outside the loaded tiles returns [`HorizonMaskError::MissingTile`],
//!   and any terrain sample whose geoid lookup touches a no-data cell corner
//!   returns [`HorizonMaskError::GeoidNoData`] with the sample's coordinates,
//!   azimuth, and horizontal range.
//! - Under [`HorizonCoveragePolicy::AllowPartial`], any sector whose ray
//!   touches a missing tile is marked
//!   [`HorizonSectorStatus::Unknown`]`(`[`UnknownHorizonReason::MissingTile`]`)`,
//!   and any sector whose ray hits a geoid no-data cell is marked
//!   [`HorizonSectorStatus::Unknown`]`(`[`UnknownHorizonReason::GeoidNoData`]`)`,
//!   while sectors whose entire ray lies within complete terrain and geoid
//!   coverage still report their exact horizons.
//! - A void terrain posting is skipped rather than treated as `0 m`. A sector
//!   whose samples are all void is marked
//!   [`HorizonSectorStatus::Unknown`]`(`[`UnknownHorizonReason::AllSamplesVoid`]`)`.
//! - A [`HorizonStation::TerrainSurface`] or
//!   [`HorizonStation::TerrainSurfaceDeg`] station placed on a missing tile or
//!   void terrain posting returns
//!   [`HorizonMaskError::StationElevationUnavailable`], and one placed over a
//!   geoid no-data cell returns [`HorizonMaskError::StationGeoidNoData`] under
//!   every coverage policy.
//! - Queries in an unknown sector always produce [`HorizonVerdict::Unknown`].
//! - Masked geoid postings never enter the undulation pruning bounds, and any
//!   sample batch whose padded geoid window touches a masked posting disables
//!   pruning for that batch so no sample over a geoid hole is skipped. Results
//!   and errors are therefore independent of pruning, sample order, and thread
//!   count.
//!
//! # Sampling limitations and choosing step sizes
//!
//! The horizon mask evaluates terrain at discrete samples along each azimuth
//! ray (`range_step_m`) and at discrete azimuth sectors (`azimuth_step_deg`).
//! Because the true continuous terrain height between samples is not inspected,
//! **a narrow ridge or peak falling strictly between two samples can be
//! under-sampled or missed**, so a sampled horizon mask is a lower bound on the
//! continuous terrain horizon:
//!
//! - **Radial under-sampling (between range samples):** a sharp ridge of height
//!   `dh` above its surrounding slopes and half-width smaller than
//!   `range_step_m / 2` can sit between consecutive samples at `r` and
//!   `r + range_step_m`, lowering the reported elevation by up to roughly
//!   `atan(dh / r)`. Choose `range_step_m` no larger than the terrain tile's
//!   posting spacing — about `30 m` for 1-arc-second DTED2/SRTM1 or `90 m` for
//!   3-arc-second DTED1 — so every posting cell along a ray is visited.
//! - **Azimuthal under-sampling (between azimuth rays):** two adjacent rays
//!   separated by `delta_az` radians are `r * delta_az` metres apart at range
//!   `r` (about `175 m` at `r = 10 km` and `azimuth_step_deg = 1.0°`, or
//!   `524 m` at `30 km`). A narrow peak or spire of lateral width `W < r * delta_az`
//!   can sit between two sector centrelines. Choose `azimuth_step_deg` smaller
//!   than `(W / r_crit).to_degrees()` for the narrowest feature of interest at
//!   range `r_crit` (for example `0.25°`–`0.5°` in steep alpine valleys, or
//!   `1.0°` for broad terrain).
//! - **Minimum and maximum range:** the default `min_range_m = 300.0` (ten
//!   1-arc-second postings) keeps near-field DEM vertical error from dominating
//!   low-elevation angles; lower it when modelling nearby obstructions with
//!   high-resolution terrain and an accurate `antenna_height_m`. Choose
//!   `max_range_m` at least as large as the geometric horizon distance to the
//!   tallest surrounding relief, roughly
//!   `sqrt(2 * R_E * h_obs) + sqrt(2 * R_E * h_peak)` (about `30 km` for
//!   moderate hills, `100 km`–`250 km` for major mountain ranges). If a sector's
//!   [`HorizonLimitingPoint::horizontal_range_m`] equals `max_range_m`, taller
//!   terrain may lie beyond the search window.
//!
//! # Determinism
//!
//! With the `parallel` crate feature enabled, azimuth chunks are evaluated in
//! parallel with Rayon. Chunk boundaries, per-sector reduction order, exact
//! tie-breaking (smallest horizontal range wins an exact elevation tie), and
//! error selection (smallest `(sector_index, range_index)`) are all fixed
//! independently of thread count, so results are bit-for-bit identical across
//! any number of threads and identical to builds without `parallel`.
//!
//! # Example
//!
//! ```
//! # use std::fs;
//! # use std::time::{SystemTime, UNIX_EPOCH};
//! # let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
//! # let dir = std::env::temp_dir().join(format!(
//! #     "sidereon-horizon-doc-{}-{nonce}",
//! #     std::process::id()
//! # ));
//! # fs::create_dir_all(&dir).unwrap();
//! # // Write a minimal 2x2 WGS84 DTED tile for N36..37, W107..106 at 1000 m.
//! # let mut bytes = vec![b' '; 80 + 648 + 2700];
//! # bytes[0..4].copy_from_slice(b"UHL1");
//! # bytes[4..12].copy_from_slice(b"1070000W");
//! # bytes[12..20].copy_from_slice(b"0360000N");
//! # bytes[47..55].copy_from_slice(b"00020002");
//! # for lon_i in 0u16..2 {
//! #     let mut block = vec![0u8; 12 + 4];
//! #     block[0] = 0xAA;
//! #     block[3] = lon_i as u8;
//! #     block[4..6].copy_from_slice(&lon_i.to_be_bytes());
//! #     for lat_i in 0..2 {
//! #         block[8 + 2 * lat_i..10 + 2 * lat_i].copy_from_slice(&1000i16.to_be_bytes());
//! #     }
//! #     let sum: i32 = block[..block.len() - 4].iter().map(|&b| i32::from(b)).sum();
//! #     let n = block.len();
//! #     block[n - 4..].copy_from_slice(&sum.to_be_bytes());
//! #     bytes.extend(block);
//! # }
//! # fs::write(dir.join("n36_w107_1arc_v3.dt2"), bytes).unwrap();
//! use sidereon_core::frame::Wgs84Geodetic;
//! use sidereon_core::terrain::DtedTerrain;
//! use sidereon_core::terrain_horizon::{
//!     HorizonMask, HorizonMaskOptions, HorizonStation, HorizonVerdict,
//! };
//!
//! let mut terrain = DtedTerrain::new(&dir);
//! let station = HorizonStation::Geodetic(
//!     Wgs84Geodetic::new(36.5_f64.to_radians(), (-106.5_f64).to_radians(), 500.0).unwrap(),
//! );
//! let mut options = HorizonMaskOptions::default();
//! options.azimuth_step_deg = 45.0;
//! options.min_range_m = 500.0;
//! options.max_range_m = 2_000.0;
//! options.range_step_m = 500.0;
//! options.antenna_height_m = 2.0;
//!
//! let mask = HorizonMask::compute(&mut terrain, station, &options).unwrap();
//! assert_eq!(mask.len(), 8);
//! assert_eq!(mask.verdict_deg(0.0, 5.0).unwrap(), HorizonVerdict::Blocked);
//! assert_eq!(mask.verdict_deg(0.0, 60.0).unwrap(), HorizonVerdict::Clear);
//! # fs::remove_dir_all(&dir).unwrap();
//! ```

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use core::f64::consts::{FRAC_PI_2, PI};
use std::collections::HashMap;

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::constants::{DEG_TO_RAD, RAD_TO_DEG};
use crate::dop::ecef_to_enu_rotation;
use crate::estimation::substrate::frames::{
    rtklib_ecef2pos, rtklib_local_frame_defined, rtklib_pos2ecef, rtklib_range_geometry,
    rtklib_satazel_in_frame,
};
use crate::frame::{ItrfPositionM, Wgs84Geodetic};
use crate::geoid::{egm96_grid, GeoidGrid, GeoidLookupError, PreparedGeoidGrid};
use crate::terrain::{self, DtedInterpolation, DtedTerrain, DtedTile, DtedTileError, TileGrid};
use crate::terrain_store::{
    Egm96FifteenMinuteGeoid, MmapTerrain, TerrainGeoidModel, TERRAIN_STORE_NULL_POSTING,
};
use crate::Error;

/// Upper bound on total sector count to refuse pathological step sizes before
/// allocation.
const MAX_SECTOR_COUNT: usize = 10_000_000;
/// Upper bound on range samples per sector to refuse pathological step sizes
/// before allocation.
const MAX_RANGE_COUNT: usize = 100_000_000;
/// Upper bound on total samples across all sectors.
const MAX_TOTAL_SAMPLES: usize = 2_000_000_000;
/// Target sample budget per tile-batched evaluation chunk (~1.3 MB scratch per
/// worker thread).
const CHUNK_TARGET_SAMPLES: usize = 32_768;
/// Below this per-tile sample count in a chunk, sort sample indices directly
/// instead of allocating a counting-sort table over the full tile width.
const COUNTING_SORT_THRESHOLD: usize = 128;

/// Station position from which the terrain horizon mask is observed.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum HorizonStation {
    /// Earth-fixed station position in ITRF/WGS84 metres.
    ///
    /// When [`HorizonMaskOptions::antenna_height_m`] is positive, the observer
    /// is shifted upward along the station's WGS84 ellipsoidal normal by that
    /// height.
    Itrf(ItrfPositionM),
    /// Station position in WGS84 geodetic coordinates with ellipsoidal height
    /// in metres.
    ///
    /// [`HorizonMaskOptions::antenna_height_m`] is added to
    /// [`Wgs84Geodetic::height_m`].
    Geodetic(Wgs84Geodetic),
    /// Station placed on the terrain surface at `(lat_rad, lon_rad)` plus
    /// [`HorizonMaskOptions::antenna_height_m`].
    ///
    /// The terrain height at `(lon_rad, lat_rad)` is read from the supplied
    /// terrain source and converted to WGS84 ellipsoidal height using
    /// [`HorizonMaskOptions::earth_model`]. A missing tile or void posting at
    /// the station itself returns
    /// [`HorizonMaskError::StationElevationUnavailable`], and a geoid no-data
    /// cell at the station returns [`HorizonMaskError::StationGeoidNoData`].
    TerrainSurface {
        /// Geodetic latitude in radians, positive north, in `[-pi/2, pi/2]`.
        lat_rad: f64,
        /// Geodetic longitude in radians, positive east, in `[-pi, pi]`.
        lon_rad: f64,
    },
    /// Station placed on the terrain surface at exact degree coordinates
    /// `(lat_deg, lon_deg)` plus [`HorizonMaskOptions::antenna_height_m`].
    ///
    /// Keeping the station coordinates in degrees avoids binary64
    /// `deg -> rad -> deg` drift on exact whole-degree tile boundaries during
    /// the station terrain lookup. A missing tile or void posting at the
    /// station itself returns
    /// [`HorizonMaskError::StationElevationUnavailable`], and a geoid no-data
    /// cell at the station returns [`HorizonMaskError::StationGeoidNoData`].
    TerrainSurfaceDeg {
        /// Geodetic latitude in degrees, positive north, in `[-90, 90]`.
        lat_deg: f64,
        /// Geodetic longitude in degrees, positive east, in `[-180, 180]`.
        lon_deg: f64,
    },
}

impl HorizonStation {
    /// Build a [`Self::TerrainSurface`] station from geodetic radians.
    pub fn terrain_surface_rad(lat_rad: f64, lon_rad: f64) -> Result<Self, HorizonMaskError> {
        validate_station_rad(lat_rad, lon_rad)?;
        Ok(Self::TerrainSurface { lat_rad, lon_rad })
    }

    /// Build a [`Self::TerrainSurfaceDeg`] station from geodetic degrees.
    pub fn terrain_surface_deg(lat_deg: f64, lon_deg: f64) -> Result<Self, HorizonMaskError> {
        validate_station_deg(lat_deg, lon_deg)?;
        Ok(Self::TerrainSurfaceDeg { lat_deg, lon_deg })
    }
}

impl From<ItrfPositionM> for HorizonStation {
    fn from(value: ItrfPositionM) -> Self {
        Self::Itrf(value)
    }
}

impl From<Wgs84Geodetic> for HorizonStation {
    fn from(value: Wgs84Geodetic) -> Self {
        Self::Geodetic(value)
    }
}

/// Earth reference and vertical-datum model used to place orthometric terrain
/// heights onto the WGS84 ellipsoid (`h = H + N`).
///
/// Horizontal coordinates and look angles follow the WGS84 ellipsoid pinned by
/// the terrain readers and RTKLIB geometry.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub enum HorizonEarthModel<'a> {
    /// WGS84 reference ellipsoid with the embedded EGM96 1-degree geoid grid.
    #[default]
    Wgs84Egm96OneDegree,
    /// WGS84 reference ellipsoid with a caller-loaded EGM96 15-arcminute
    /// `WW15MGH.DAC` geoid grid.
    Wgs84Egm96FifteenMinute(&'a Egm96FifteenMinuteGeoid),
    /// WGS84 reference ellipsoid with a caller-supplied geoid undulation grid
    /// (for example EGM2008, PROJ `egm96_15.gtx`, or a regional model).
    ///
    /// If the grid carries masked no-data postings, any ray sample whose cell
    /// touches a no-data corner is handled according to
    /// [`HorizonMaskOptions::coverage`] ([`HorizonMaskError::GeoidNoData`]
    /// under [`HorizonCoveragePolicy::RequireComplete`], or
    /// [`HorizonSectorStatus::Unknown`]`(`[`UnknownHorizonReason::GeoidNoData`]`)`
    /// under [`HorizonCoveragePolicy::AllowPartial`]), and a
    /// [`HorizonStation::TerrainSurface`] /
    /// [`HorizonStation::TerrainSurfaceDeg`] station over a no-data cell
    /// returns [`HorizonMaskError::StationGeoidNoData`].
    Wgs84GeoidGrid(&'a GeoidGrid),
}

impl<'a> HorizonEarthModel<'a> {
    fn grid(self) -> &'a GeoidGrid {
        match self {
            Self::Wgs84Egm96OneDegree => egm96_grid(),
            Self::Wgs84Egm96FifteenMinute(geoid) => geoid.grid(),
            Self::Wgs84GeoidGrid(grid) => grid,
        }
    }
}

impl<'a> From<TerrainGeoidModel<'a>> for HorizonEarthModel<'a> {
    fn from(value: TerrainGeoidModel<'a>) -> Self {
        match value {
            TerrainGeoidModel::Egm96OneDegree => Self::Wgs84Egm96OneDegree,
            TerrainGeoidModel::Egm96FifteenMinute(geoid) => Self::Wgs84Egm96FifteenMinute(geoid),
        }
    }
}

/// How [`HorizonMask::compute`] treats samples that hit missing terrain tiles
/// or geoid grid no-data cells.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HorizonCoveragePolicy {
    /// Refuse any missing terrain tile with [`HorizonMaskError::MissingTile`]
    /// and any geoid no-data cell with [`HorizonMaskError::GeoidNoData`].
    #[default]
    RequireComplete,
    /// Mark any azimuth sector whose ray touches a missing terrain tile as
    /// [`HorizonSectorStatus::Unknown`]`(`[`UnknownHorizonReason::MissingTile`]`)`
    /// and any sector whose ray hits a geoid no-data cell as
    /// [`HorizonSectorStatus::Unknown`]`(`[`UnknownHorizonReason::GeoidNoData`]`)`,
    /// while returning exact horizons for all fully covered sectors.
    AllowPartial,
}

impl HorizonCoveragePolicy {
    /// The label of this choice: `require_complete` or `allow_partial`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::RequireComplete => "require_complete",
            Self::AllowPartial => "allow_partial",
        }
    }

    /// The choice with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "require_complete" => Some(Self::RequireComplete),
            "allow_partial" => Some(Self::AllowPartial),
            _ => None,
        }
    }
}

/// Configuration for [`HorizonMask::compute`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct HorizonMaskOptions<'a> {
    /// Angular spacing between azimuth sectors, degrees, in `(0, 360]`.
    /// Default: `1.0`.
    pub azimuth_step_deg: f64,
    /// Nearest horizontal sampling distance from the station, metres (`> 0`).
    /// Default: `300.0`.
    pub min_range_m: f64,
    /// Farthest horizontal sampling distance from the station, metres
    /// (`>= min_range_m`). Default: `30_000.0`.
    pub max_range_m: f64,
    /// Horizontal distance increment between consecutive terrain samples along
    /// each azimuth ray, metres (`> 0`). Default: `30.0`.
    pub range_step_m: f64,
    /// Height of the antenna above the supplied station position along the
    /// WGS84 ellipsoidal normal, metres (`>= 0`). Default: `0.0`.
    pub antenna_height_m: f64,
    /// Earth and geoid model converting orthometric terrain heights `H` to
    /// WGS84 ellipsoidal heights `h = H + N`. Default:
    /// [`HorizonEarthModel::Wgs84Egm96OneDegree`].
    pub earth_model: HorizonEarthModel<'a>,
    /// Terrain posting interpolation mode. Default:
    /// [`DtedInterpolation::Bilinear`].
    pub interpolation: DtedInterpolation,
    /// Missing-tile and geoid no-data coverage policy. Default:
    /// [`HorizonCoveragePolicy::RequireComplete`].
    pub coverage: HorizonCoveragePolicy,
}

impl Default for HorizonMaskOptions<'_> {
    fn default() -> Self {
        Self {
            azimuth_step_deg: 1.0,
            min_range_m: 300.0,
            max_range_m: 30_000.0,
            range_step_m: 30.0,
            antenna_height_m: 0.0,
            earth_model: HorizonEarthModel::Wgs84Egm96OneDegree,
            interpolation: DtedInterpolation::Bilinear,
            coverage: HorizonCoveragePolicy::RequireComplete,
        }
    }
}

impl<'a> HorizonMaskOptions<'a> {
    /// Set [`Self::azimuth_step_deg`].
    #[must_use]
    pub const fn with_azimuth_step_deg(mut self, azimuth_step_deg: f64) -> Self {
        self.azimuth_step_deg = azimuth_step_deg;
        self
    }

    /// Set [`Self::min_range_m`].
    #[must_use]
    pub const fn with_min_range_m(mut self, min_range_m: f64) -> Self {
        self.min_range_m = min_range_m;
        self
    }

    /// Set [`Self::max_range_m`].
    #[must_use]
    pub const fn with_max_range_m(mut self, max_range_m: f64) -> Self {
        self.max_range_m = max_range_m;
        self
    }

    /// Set [`Self::range_step_m`].
    #[must_use]
    pub const fn with_range_step_m(mut self, range_step_m: f64) -> Self {
        self.range_step_m = range_step_m;
        self
    }

    /// Set [`Self::antenna_height_m`].
    #[must_use]
    pub const fn with_antenna_height_m(mut self, antenna_height_m: f64) -> Self {
        self.antenna_height_m = antenna_height_m;
        self
    }

    /// Set [`Self::earth_model`].
    #[must_use]
    pub const fn with_earth_model(mut self, earth_model: HorizonEarthModel<'a>) -> Self {
        self.earth_model = earth_model;
        self
    }

    /// Set [`Self::interpolation`].
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: DtedInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }

    /// Set [`Self::coverage`].
    #[must_use]
    pub const fn with_coverage(mut self, coverage: HorizonCoveragePolicy) -> Self {
        self.coverage = coverage;
        self
    }
}

/// Terrain point that sets the maximum elevation angle of a known azimuth
/// sector.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HorizonLimitingPoint {
    /// Topocentric elevation angle to the limiting terrain point, radians
    /// (RTKLIB `satazel`).
    pub elevation_rad: f64,
    /// 3D geometric Euclidean range from the antenna to the limiting terrain
    /// surface point, metres.
    pub range_m: f64,
    /// Horizontal tangent-plane sampling range at which that terrain point was
    /// sampled, metres.
    pub horizontal_range_m: f64,
}

impl HorizonLimitingPoint {
    /// Return [`Self::elevation_rad`] in degrees.
    #[must_use]
    pub fn elevation_deg(&self) -> f64 {
        self.elevation_rad * RAD_TO_DEG
    }
}

/// Why an azimuth sector has no known horizon elevation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnknownHorizonReason {
    /// Every sampled terrain point along this azimuth ray fell on a DTED null
    /// (void) posting.
    AllSamplesVoid,
    /// Under [`HorizonCoveragePolicy::AllowPartial`], at least one sampled
    /// point along this azimuth ray fell outside the loaded terrain tiles.
    MissingTile {
        /// Latitude tile id (`-90..=89`) of the first missing tile encountered
        /// along this azimuth ray.
        lat_index: i32,
        /// Longitude tile id (`-180..=179`) of the first missing tile
        /// encountered along this azimuth ray.
        lon_index: i32,
    },
    /// Under [`HorizonCoveragePolicy::AllowPartial`], at least one sampled
    /// terrain point along this azimuth ray fell on a geoid grid cell with a
    /// no-data corner, leaving its ellipsoidal height undefined.
    GeoidNoData,
}

/// Known or unknown horizon state for one azimuth sector.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum HorizonSectorStatus {
    /// At least one finite, non-void terrain height was sampled along this
    /// azimuth and all sampled terrain tiles and geoid cells were defined.
    Known(HorizonLimitingPoint),
    /// The horizon in this sector could not be determined without assuming
    /// open sky.
    Unknown(UnknownHorizonReason),
}

impl HorizonSectorStatus {
    /// Return whether this sector has a known horizon elevation.
    #[must_use]
    pub const fn is_known(&self) -> bool {
        matches!(self, Self::Known(_))
    }

    /// Return the limiting terrain point if known.
    #[must_use]
    pub const fn limiting_point(&self) -> Option<HorizonLimitingPoint> {
        match *self {
            Self::Known(point) => Some(point),
            Self::Unknown(_) => None,
        }
    }

    /// Return the horizon elevation in radians if known.
    #[must_use]
    pub const fn elevation_rad(&self) -> Option<f64> {
        match *self {
            Self::Known(point) => Some(point.elevation_rad),
            Self::Unknown(_) => None,
        }
    }

    /// Return the horizon elevation in degrees if known.
    #[must_use]
    pub fn elevation_deg(&self) -> Option<f64> {
        self.elevation_rad().map(|rad| rad * RAD_TO_DEG)
    }

    /// Return the 3D geometric range to the limiting terrain point in metres if
    /// known.
    #[must_use]
    pub const fn range_m(&self) -> Option<f64> {
        match *self {
            Self::Known(point) => Some(point.range_m),
            Self::Unknown(_) => None,
        }
    }

    /// Return why the horizon is unknown, or `None` if known.
    #[must_use]
    pub const fn unknown_reason(&self) -> Option<UnknownHorizonReason> {
        match *self {
            Self::Known(_) => None,
            Self::Unknown(reason) => Some(reason),
        }
    }
}

/// Horizon result for one sampled azimuth sector.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct HorizonSector {
    /// Centreline azimuth of this sector in radians, in `[0, 2*pi)`.
    pub azimuth_rad: f64,
    /// Centreline azimuth of this sector in degrees, in `[0, 360)`.
    pub azimuth_deg: f64,
    /// Known limiting point or explicit unknown reason for this sector.
    pub status: HorizonSectorStatus,
}

/// Terrain blockage verdict for a look direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HorizonVerdict {
    /// Terrain blocks the direction (`elevation < horizon`).
    Blocked,
    /// The direction clears the sampled terrain (`elevation >= horizon`).
    Clear,
    /// The horizon in this direction is unknown, so blockage cannot be
    /// determined.
    Unknown,
}

/// Errors returned when constructing or querying a [`HorizonMask`].
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum HorizonMaskError {
    /// An option, station coordinate, or query angle was non-finite,
    /// non-positive where positive is required, out of range, or misordered.
    #[error("invalid horizon mask input {field}: {reason}")]
    InvalidInput {
        /// Name of the rejected parameter.
        field: &'static str,
        /// Why the parameter was rejected.
        reason: &'static str,
    },
    /// The station position has no defined RTKLIB local ENU frame (within
    /// `-RE_WGS84` of the geocentre).
    #[error("station local ENU frame is undefined at the geocentre")]
    UndefinedLocalFrame,
    /// A sample fell outside the loaded tiles under
    /// [`HorizonCoveragePolicy::RequireComplete`].
    #[error(
        "missing terrain tile ({lat_index},{lon_index}) at azimuth {azimuth_deg} deg, range {horizontal_range_m} m"
    )]
    MissingTile {
        /// Integer latitude tile id (`-90..=89`).
        lat_index: i32,
        /// Integer longitude tile id (`-180..=179`).
        lon_index: i32,
        /// Azimuth of the first sample that hit the missing tile, degrees.
        azimuth_deg: f64,
        /// Horizontal sampling range of that sample, metres.
        horizontal_range_m: f64,
    },
    /// The underlying terrain source failed while reading or validating a tile.
    #[error("terrain lookup failed: {0}")]
    Terrain(Error),
    /// A [`HorizonStation::TerrainSurface`] or
    /// [`HorizonStation::TerrainSurfaceDeg`] station fell on a missing tile or
    /// void posting.
    #[error("station terrain elevation unavailable: {0}")]
    StationElevationUnavailable(Error),
    /// A sample fell on a geoid grid cell with a no-data corner under
    /// [`HorizonCoveragePolicy::RequireComplete`].
    #[error(
        "geoid grid no-data cell at ({lat_deg} deg, {lon_deg} deg), azimuth {azimuth_deg} deg, range {horizontal_range_m} m"
    )]
    GeoidNoData {
        /// Geodetic latitude of the first sample hitting a geoid no-data cell,
        /// degrees.
        lat_deg: f64,
        /// Geodetic longitude of the first sample hitting a geoid no-data cell,
        /// degrees.
        lon_deg: f64,
        /// Azimuth of the first sample that hit the geoid no-data cell,
        /// degrees.
        azimuth_deg: f64,
        /// Horizontal sampling range of that sample, metres.
        horizontal_range_m: f64,
    },
    /// A [`HorizonStation::TerrainSurface`] or
    /// [`HorizonStation::TerrainSurfaceDeg`] station fell on a geoid grid cell
    /// with a no-data corner, leaving its ellipsoidal height undefined.
    #[error(
        "station geoid undulation unavailable: geoid grid no-data cell at ({lat_deg} deg, {lon_deg} deg)"
    )]
    StationGeoidNoData {
        /// Geodetic latitude of the station, degrees.
        lat_deg: f64,
        /// Geodetic longitude of the station, degrees.
        lon_deg: f64,
    },
    /// The number of sectors or range samples implied by the options exceeds
    /// supported limits.
    #[error(
        "sample grid ({sector_count} sectors x {range_count} ranges) exceeds supported limits"
    )]
    SampleCountOverflow {
        /// Implied sector count.
        sector_count: usize,
        /// Implied range sample count per sector.
        range_count: usize,
    },
    /// A sampled terrain point coincided with the antenna position, leaving its
    /// topocentric angle undefined.
    #[error(
        "terrain sample coincided with antenna at azimuth {azimuth_deg} deg, range {horizontal_range_m} m"
    )]
    CoincidentSample {
        /// Azimuth of the coincident sample, degrees.
        azimuth_deg: f64,
        /// Horizontal sampling range of the coincident sample, metres.
        horizontal_range_m: f64,
    },
    /// A sampled ray point, geoid ellipsoidal height, or look geometry became
    /// non-finite in binary64.
    #[error(
        "non-finite terrain sample at azimuth {azimuth_deg} deg, range {horizontal_range_m} m: {reason}"
    )]
    NonFiniteSample {
        /// Azimuth of the failing sample, degrees.
        azimuth_deg: f64,
        /// Horizontal sampling range of the failing sample, metres.
        horizontal_range_m: f64,
        /// Which intermediate quantity was non-finite.
        reason: &'static str,
    },
}

mod sealed {
    use crate::terrain::DtedTerrain;
    use crate::terrain_store::MmapTerrain;

    pub trait Sealed {}

    impl Sealed for &MmapTerrain<'_> {}
    impl Sealed for &mut MmapTerrain<'_> {}
    impl Sealed for &mut DtedTerrain {}
}

/// Terrain source accepted by [`HorizonMask::compute`].
///
/// Implemented for `&MmapTerrain`, `&mut MmapTerrain`, and `&mut DtedTerrain`.
/// This trait is sealed so internal batch-reading optimizations can evolve
/// without breaking callers.
pub trait TerrainSource: sealed::Sealed {
    #[doc(hidden)]
    fn compute_horizon_mask(
        self,
        station: HorizonStation,
        options: &HorizonMaskOptions<'_>,
    ) -> Result<HorizonMask, HorizonMaskError>;
}

impl TerrainSource for &MmapTerrain<'_> {
    fn compute_horizon_mask(
        self,
        station: HorizonStation,
        options: &HorizonMaskOptions<'_>,
    ) -> Result<HorizonMask, HorizonMaskError> {
        compute_with_mmap(self, station, options)
    }
}

impl TerrainSource for &mut MmapTerrain<'_> {
    fn compute_horizon_mask(
        self,
        station: HorizonStation,
        options: &HorizonMaskOptions<'_>,
    ) -> Result<HorizonMask, HorizonMaskError> {
        compute_with_mmap(self, station, options)
    }
}

impl TerrainSource for &mut DtedTerrain {
    fn compute_horizon_mask(
        self,
        station: HorizonStation,
        options: &HorizonMaskOptions<'_>,
    ) -> Result<HorizonMask, HorizonMaskError> {
        compute_with_dted(self, station, options)
    }
}

/// Terrain horizon mask around a single ground station.
///
/// Construct via [`HorizonMask::compute`] or [`horizon_mask`].
#[derive(Debug, Clone, PartialEq)]
pub struct HorizonMask {
    observer_ecef_m: ItrfPositionM,
    observer_geodetic: Wgs84Geodetic,
    enu_rotation: [[f64; 3]; 3],
    azimuth_step_deg: f64,
    min_range_m: f64,
    max_range_m: f64,
    range_step_m: f64,
    antenna_height_m: f64,
    sectors: Vec<HorizonSector>,
}

/// Compute a terrain horizon mask around `station` from any [`TerrainSource`]
/// (`&MmapTerrain`, `&mut MmapTerrain`, or `&mut DtedTerrain`).
pub fn horizon_mask(
    terrain: impl TerrainSource,
    station: impl Into<HorizonStation>,
    options: &HorizonMaskOptions<'_>,
) -> Result<HorizonMask, HorizonMaskError> {
    HorizonMask::compute(terrain, station, options)
}

impl HorizonMask {
    /// Compute a terrain horizon mask around `station` from a [`TerrainSource`].
    pub fn compute(
        terrain: impl TerrainSource,
        station: impl Into<HorizonStation>,
        options: &HorizonMaskOptions<'_>,
    ) -> Result<Self, HorizonMaskError> {
        terrain.compute_horizon_mask(station.into(), options)
    }

    /// Borrow all azimuth sectors in ascending azimuth order starting at `0°`.
    #[must_use]
    pub fn sectors(&self) -> &[HorizonSector] {
        &self.sectors
    }

    /// Number of azimuth sectors in this mask.
    #[must_use]
    pub fn len(&self) -> usize {
        self.sectors.len()
    }

    /// Return whether this mask has no sectors (always `false` for constructed
    /// masks).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sectors.is_empty()
    }

    /// Observer antenna position in ITRF/WGS84 ECEF metres (after applying
    /// `antenna_height_m`).
    #[must_use]
    pub const fn observer_ecef_m(&self) -> ItrfPositionM {
        self.observer_ecef_m
    }

    /// Observer antenna geodetic coordinates from RTKLIB `ecef2pos`.
    #[must_use]
    pub const fn observer_geodetic(&self) -> Wgs84Geodetic {
        self.observer_geodetic
    }

    /// Configured azimuth step in degrees.
    #[must_use]
    pub const fn azimuth_step_deg(&self) -> f64 {
        self.azimuth_step_deg
    }

    /// Configured minimum horizontal sampling range in metres.
    #[must_use]
    pub const fn min_range_m(&self) -> f64 {
        self.min_range_m
    }

    /// Configured maximum horizontal sampling range in metres.
    #[must_use]
    pub const fn max_range_m(&self) -> f64 {
        self.max_range_m
    }

    /// Configured horizontal range step in metres.
    #[must_use]
    pub const fn range_step_m(&self) -> f64 {
        self.range_step_m
    }

    /// Configured antenna height in metres.
    #[must_use]
    pub const fn antenna_height_m(&self) -> f64 {
        self.antenna_height_m
    }

    /// Look up the nearest azimuth sector to `azimuth_deg` (any finite angle,
    /// wrapped modulo `360°`).
    pub fn sector_at_azimuth_deg(
        &self,
        azimuth_deg: f64,
    ) -> Result<&HorizonSector, HorizonMaskError> {
        if !azimuth_deg.is_finite() {
            return Err(invalid_input("azimuth_deg", "must be finite"));
        }
        let mut norm = azimuth_deg.rem_euclid(360.0);
        if norm >= 360.0 || norm < 0.0 {
            norm = 0.0;
        }
        let idx = self.nearest_sector_index(norm);
        Ok(&self.sectors[idx])
    }

    /// Look up the nearest azimuth sector to `azimuth_rad` (any finite angle,
    /// wrapped modulo `2*pi`).
    pub fn sector_at_azimuth_rad(
        &self,
        azimuth_rad: f64,
    ) -> Result<&HorizonSector, HorizonMaskError> {
        if !azimuth_rad.is_finite() {
            return Err(invalid_input("azimuth_rad", "must be finite"));
        }
        let mut norm_rad = azimuth_rad.rem_euclid(core::f64::consts::TAU);
        if norm_rad >= core::f64::consts::TAU || norm_rad < 0.0 {
            norm_rad = 0.0;
        }
        let mut norm_deg = norm_rad * RAD_TO_DEG;
        if norm_deg >= 360.0 || norm_deg < 0.0 {
            norm_deg = 0.0;
        }
        let idx = self.nearest_sector_index(norm_deg);
        Ok(&self.sectors[idx])
    }

    /// Classify a topocentric direction `(azimuth_rad, elevation_rad)` as
    /// [`HorizonVerdict::Blocked`], [`HorizonVerdict::Clear`], or
    /// [`HorizonVerdict::Unknown`].
    ///
    /// A direction is [`HorizonVerdict::Blocked`] when
    /// `elevation_rad < horizon_elevation_rad` and [`HorizonVerdict::Clear`]
    /// when `elevation_rad >= horizon_elevation_rad`.
    pub fn verdict_rad(
        &self,
        azimuth_rad: f64,
        elevation_rad: f64,
    ) -> Result<HorizonVerdict, HorizonMaskError> {
        if !elevation_rad.is_finite() {
            return Err(invalid_input("elevation_rad", "must be finite"));
        }
        if !(-FRAC_PI_2..=FRAC_PI_2).contains(&elevation_rad) {
            return Err(invalid_input("elevation_rad", "must be in [-pi/2, pi/2]"));
        }
        let sector = self.sector_at_azimuth_rad(azimuth_rad)?;
        Ok(match sector.status {
            HorizonSectorStatus::Known(point) => {
                if elevation_rad < point.elevation_rad {
                    HorizonVerdict::Blocked
                } else {
                    HorizonVerdict::Clear
                }
            }
            HorizonSectorStatus::Unknown(_) => HorizonVerdict::Unknown,
        })
    }

    /// Classify a topocentric direction `(azimuth_deg, elevation_deg)` as
    /// [`HorizonVerdict::Blocked`], [`HorizonVerdict::Clear`], or
    /// [`HorizonVerdict::Unknown`].
    pub fn verdict_deg(
        &self,
        azimuth_deg: f64,
        elevation_deg: f64,
    ) -> Result<HorizonVerdict, HorizonMaskError> {
        if !elevation_deg.is_finite() {
            return Err(invalid_input("elevation_deg", "must be finite"));
        }
        if !(-90.0..=90.0).contains(&elevation_deg) {
            return Err(invalid_input("elevation_deg", "must be in [-90, 90]"));
        }
        let sector = self.sector_at_azimuth_deg(azimuth_deg)?;
        let elevation_rad = (elevation_deg * DEG_TO_RAD).clamp(-FRAC_PI_2, FRAC_PI_2);
        Ok(match sector.status {
            HorizonSectorStatus::Known(point) => {
                if elevation_rad < point.elevation_rad {
                    HorizonVerdict::Blocked
                } else {
                    HorizonVerdict::Clear
                }
            }
            HorizonSectorStatus::Unknown(_) => HorizonVerdict::Unknown,
        })
    }

    /// Compute the RTKLIB look angles from the mask's antenna position to an
    /// Earth-fixed target (such as a satellite ECEF state) and classify it
    /// against this horizon mask.
    pub fn verdict_for_target(
        &self,
        target: ItrfPositionM,
    ) -> Result<HorizonVerdict, HorizonMaskError> {
        let obs = self.observer_ecef_m.as_array();
        let tgt = target.as_array();
        if !tgt.iter().all(|v| v.is_finite()) {
            return Err(invalid_input("target", "must be finite"));
        }
        if obs == tgt {
            return Err(invalid_input("target", "coincident with observer"));
        }
        let (_range, los) = rtklib_range_geometry(obs, tgt, false);
        if !los.iter().all(|v| v.is_finite()) {
            return Err(invalid_input("target", "line of sight is not finite"));
        }
        let [az_rad, el_rad] = rtklib_satazel_in_frame(self.enu_rotation, los);
        if !az_rad.is_finite() || !el_rad.is_finite() {
            return Err(invalid_input("target", "look angles are not finite"));
        }
        self.verdict_rad(az_rad, el_rad)
    }

    fn nearest_sector_index(&self, norm_deg: f64) -> usize {
        let len = self.sectors.len();
        if len == 1 {
            return 0;
        }
        let lo = ((norm_deg / self.azimuth_step_deg).floor() as usize).min(len - 1);
        let hi = if lo + 1 < len { lo + 1 } else { 0 };
        let dist_lo = (norm_deg - self.sectors[lo].azimuth_deg).abs();
        let dist_hi = if hi == 0 {
            360.0 - norm_deg
        } else {
            (self.sectors[hi].azimuth_deg - norm_deg).abs()
        };
        if dist_hi <= dist_lo {
            hi
        } else {
            lo
        }
    }
}

// ---------------------------------------------------------------------------
// Validation and plan setup
// ---------------------------------------------------------------------------

const fn invalid_input(field: &'static str, reason: &'static str) -> HorizonMaskError {
    HorizonMaskError::InvalidInput { field, reason }
}

fn validate_station_rad(lat_rad: f64, lon_rad: f64) -> Result<(), HorizonMaskError> {
    if !lat_rad.is_finite() {
        return Err(invalid_input("lat_rad", "must be finite"));
    }
    if !(-FRAC_PI_2..=FRAC_PI_2).contains(&lat_rad) {
        return Err(invalid_input("lat_rad", "must be in [-pi/2, pi/2]"));
    }
    if !lon_rad.is_finite() {
        return Err(invalid_input("lon_rad", "must be finite"));
    }
    if !(-PI..=PI).contains(&lon_rad) {
        return Err(invalid_input("lon_rad", "must be in [-pi, pi]"));
    }
    Ok(())
}

fn validate_station_deg(lat_deg: f64, lon_deg: f64) -> Result<(), HorizonMaskError> {
    if !lat_deg.is_finite() {
        return Err(invalid_input("lat_deg", "must be finite"));
    }
    if !(-90.0..=90.0).contains(&lat_deg) {
        return Err(invalid_input("lat_deg", "must be in [-90, 90]"));
    }
    if !lon_deg.is_finite() {
        return Err(invalid_input("lon_deg", "must be finite"));
    }
    if !(-180.0..=180.0).contains(&lon_deg) {
        return Err(invalid_input("lon_deg", "must be in [-180, 180]"));
    }
    Ok(())
}

struct ValidatedPlan<'a> {
    sector_count: usize,
    ranges: Vec<f64>,
    azimuths: Vec<AzimuthRay>,
    observer_ecef: [f64; 3],
    observer_geo: Wgs84Geodetic,
    enu_rotation: [[f64; 3]; 3],
    geoid: PreparedGeoidGrid<'a>,
    interpolation: DtedInterpolation,
    coverage: HorizonCoveragePolicy,
}

#[derive(Clone, Copy)]
struct AzimuthRay {
    azimuth_deg: f64,
    azimuth_rad: f64,
    dir_ecef: [f64; 3],
}

fn validate_options(
    options: &HorizonMaskOptions<'_>,
) -> Result<(usize, Vec<f64>), HorizonMaskError> {
    if !options.azimuth_step_deg.is_finite() {
        return Err(invalid_input("azimuth_step_deg", "must be finite"));
    }
    if options.azimuth_step_deg <= 0.0 {
        return Err(invalid_input("azimuth_step_deg", "must be positive"));
    }
    if options.azimuth_step_deg > 360.0 {
        return Err(invalid_input(
            "azimuth_step_deg",
            "must not exceed 360 degrees",
        ));
    }

    if !options.min_range_m.is_finite() {
        return Err(invalid_input("min_range_m", "must be finite"));
    }
    if options.min_range_m <= 0.0 {
        return Err(invalid_input("min_range_m", "must be positive"));
    }

    if !options.max_range_m.is_finite() {
        return Err(invalid_input("max_range_m", "must be finite"));
    }
    if options.max_range_m <= 0.0 {
        return Err(invalid_input("max_range_m", "must be positive"));
    }
    if options.max_range_m < options.min_range_m {
        return Err(invalid_input("max_range_m", "must be at least min_range_m"));
    }

    if !options.range_step_m.is_finite() {
        return Err(invalid_input("range_step_m", "must be finite"));
    }
    if options.range_step_m <= 0.0 {
        return Err(invalid_input("range_step_m", "must be positive"));
    }
    if options.min_range_m < options.max_range_m
        && options.min_range_m + options.range_step_m <= options.min_range_m
    {
        return Err(invalid_input(
            "range_step_m",
            "too small to advance min_range_m in binary64",
        ));
    }

    if !options.antenna_height_m.is_finite() {
        return Err(invalid_input("antenna_height_m", "must be finite"));
    }
    if options.antenna_height_m < 0.0 {
        return Err(invalid_input("antenna_height_m", "must be non-negative"));
    }

    let sector_count = compute_sector_count(options.azimuth_step_deg)?;
    let range_count = compute_range_count(
        options.min_range_m,
        options.max_range_m,
        options.range_step_m,
        sector_count,
    )?;

    let mut ranges = Vec::with_capacity(range_count);
    for j in 0..range_count {
        let range = options.min_range_m + j as f64 * options.range_step_m;
        if range <= options.max_range_m {
            ranges.push(range);
        }
    }
    if ranges.is_empty() {
        ranges.push(options.min_range_m);
    }

    Ok((sector_count, ranges))
}

fn compute_sector_count(step_deg: f64) -> Result<usize, HorizonMaskError> {
    let raw = 360.0 / step_deg;
    if !raw.is_finite() || raw > MAX_SECTOR_COUNT as f64 {
        return Err(HorizonMaskError::SampleCountOverflow {
            sector_count: MAX_SECTOR_COUNT,
            range_count: 1,
        });
    }
    let nearest = (raw + 0.5).floor();
    let count_f =
        if nearest >= 1.0 && (nearest * step_deg - 360.0).abs() <= 4.0 * f64::EPSILON * 360.0 {
            nearest
        } else {
            raw.ceil()
        };
    let count = (count_f as usize).max(1);
    if count > MAX_SECTOR_COUNT {
        return Err(HorizonMaskError::SampleCountOverflow {
            sector_count: count,
            range_count: 1,
        });
    }
    Ok(count)
}

fn compute_range_count(
    min_range_m: f64,
    max_range_m: f64,
    range_step_m: f64,
    sector_count: usize,
) -> Result<usize, HorizonMaskError> {
    let span = max_range_m - min_range_m;
    let steps = (span / range_step_m).floor();
    if !steps.is_finite() || steps < 0.0 || steps >= MAX_RANGE_COUNT as f64 {
        return Err(HorizonMaskError::SampleCountOverflow {
            sector_count,
            range_count: MAX_RANGE_COUNT,
        });
    }
    let mut count = steps as usize + 1;
    // Account for IEEE-754 division underestimating an exact multiple by 1 ULP.
    if count < MAX_RANGE_COUNT && min_range_m + count as f64 * range_step_m <= max_range_m {
        count += 1;
    }
    let total = sector_count
        .checked_mul(count)
        .filter(|&total| total <= MAX_TOTAL_SAMPLES)
        .ok_or(HorizonMaskError::SampleCountOverflow {
            sector_count,
            range_count: count,
        })?;
    let _ = total;
    Ok(count)
}

fn build_observer_frame(
    observer_ecef: [f64; 3],
) -> Result<(ItrfPositionM, Wgs84Geodetic, [[f64; 3]; 3]), HorizonMaskError> {
    let ecef = ItrfPositionM::new(observer_ecef[0], observer_ecef[1], observer_ecef[2])
        .map_err(|_| invalid_input("station", "observer ECEF position is not finite"))?;
    let geo = rtklib_ecef2pos(observer_ecef);
    if !geo.lat_rad.is_finite() || !geo.lon_rad.is_finite() || !geo.height_m.is_finite() {
        return Err(invalid_input(
            "station",
            "observer geodetic position overflows binary64",
        ));
    }
    if !rtklib_local_frame_defined(geo) {
        return Err(HorizonMaskError::UndefinedLocalFrame);
    }
    let enu = ecef_to_enu_rotation(geo.lat_rad, geo.lon_rad);
    Ok((ecef, geo, enu))
}

fn resolve_observer_ecef(
    station: HorizonStation,
    antenna_height_m: f64,
    geoid: &PreparedGeoidGrid<'_>,
    mut surface_lookup: impl FnMut(f64, f64) -> Result<f64, HorizonMaskError>,
) -> Result<[f64; 3], HorizonMaskError> {
    match station {
        HorizonStation::Itrf(pos) => {
            if !pos.x_m.is_finite() {
                return Err(invalid_input("x_m", "must be finite"));
            }
            if !pos.y_m.is_finite() {
                return Err(invalid_input("y_m", "must be finite"));
            }
            if !pos.z_m.is_finite() {
                return Err(invalid_input("z_m", "must be finite"));
            }
            let base = pos.as_array();
            let base_geo = rtklib_ecef2pos(base);
            if !base_geo.lat_rad.is_finite()
                || !base_geo.lon_rad.is_finite()
                || !base_geo.height_m.is_finite()
            {
                return Err(invalid_input(
                    "station",
                    "observer geodetic position overflows binary64",
                ));
            }
            if !rtklib_local_frame_defined(base_geo) {
                return Err(HorizonMaskError::UndefinedLocalFrame);
            }
            if antenna_height_m == 0.0 {
                Ok(base)
            } else {
                let enu = ecef_to_enu_rotation(base_geo.lat_rad, base_geo.lon_rad);
                let up = enu[2];
                let shifted = [
                    base[0] + antenna_height_m * up[0],
                    base[1] + antenna_height_m * up[1],
                    base[2] + antenna_height_m * up[2],
                ];
                if !shifted.iter().all(|v| v.is_finite()) {
                    return Err(invalid_input(
                        "antenna_height_m",
                        "observer position overflows binary64",
                    ));
                }
                Ok(shifted)
            }
        }
        HorizonStation::Geodetic(geo) => {
            validate_station_rad(geo.lat_rad, geo.lon_rad)?;
            if !geo.height_m.is_finite() {
                return Err(invalid_input("height_m", "must be finite"));
            }
            let height_m = geo.height_m + antenna_height_m;
            if !height_m.is_finite() {
                return Err(invalid_input(
                    "antenna_height_m",
                    "observer ellipsoidal height overflows binary64",
                ));
            }
            let ecef = rtklib_pos2ecef(geo.lat_rad, geo.lon_rad, height_m);
            if !ecef.iter().all(|v| v.is_finite()) {
                return Err(invalid_input(
                    "station",
                    "observer ECEF position is not finite",
                ));
            }
            Ok(ecef)
        }
        HorizonStation::TerrainSurface { lat_rad, lon_rad } => {
            validate_station_rad(lat_rad, lon_rad)?;
            let lat_deg = (lat_rad * RAD_TO_DEG).clamp(-90.0, 90.0);
            let lon_deg = (lon_rad * RAD_TO_DEG).clamp(-180.0, 180.0);
            let orthometric_h = surface_lookup(lon_deg, lat_deg)?;
            let ellipsoidal_h =
                match geoid.try_ellipsoidal_height_rad(orthometric_h, lat_rad, lon_rad) {
                    Ok(h) if h.is_finite() => h,
                    Err(GeoidLookupError::NoData) => {
                        return Err(HorizonMaskError::StationGeoidNoData { lat_deg, lon_deg });
                    }
                    Ok(_) | Err(_) => {
                        return Err(invalid_input(
                            "earth_model",
                            "observer geoid ellipsoidal height is not finite",
                        ));
                    }
                };
            let height_m = ellipsoidal_h + antenna_height_m;
            if !height_m.is_finite() {
                return Err(invalid_input(
                    "antenna_height_m",
                    "observer ellipsoidal height overflows binary64",
                ));
            }
            let ecef = rtklib_pos2ecef(lat_rad, lon_rad, height_m);
            if !ecef.iter().all(|v| v.is_finite()) {
                return Err(invalid_input(
                    "station",
                    "observer ECEF position is not finite",
                ));
            }
            Ok(ecef)
        }
        HorizonStation::TerrainSurfaceDeg { lat_deg, lon_deg } => {
            validate_station_deg(lat_deg, lon_deg)?;
            let orthometric_h = surface_lookup(lon_deg, lat_deg)?;
            let lat_rad = (lat_deg * DEG_TO_RAD).clamp(-FRAC_PI_2, FRAC_PI_2);
            let lon_rad = (lon_deg * DEG_TO_RAD).clamp(-PI, PI);
            let ellipsoidal_h =
                match geoid.try_ellipsoidal_height_rad(orthometric_h, lat_rad, lon_rad) {
                    Ok(h) if h.is_finite() => h,
                    Err(GeoidLookupError::NoData) => {
                        return Err(HorizonMaskError::StationGeoidNoData { lat_deg, lon_deg });
                    }
                    Ok(_) | Err(_) => {
                        return Err(invalid_input(
                            "earth_model",
                            "observer geoid ellipsoidal height is not finite",
                        ));
                    }
                };
            let height_m = ellipsoidal_h + antenna_height_m;
            if !height_m.is_finite() {
                return Err(invalid_input(
                    "antenna_height_m",
                    "observer ellipsoidal height overflows binary64",
                ));
            }
            let ecef = rtklib_pos2ecef(lat_rad, lon_rad, height_m);
            if !ecef.iter().all(|v| v.is_finite()) {
                return Err(invalid_input(
                    "station",
                    "observer ECEF position is not finite",
                ));
            }
            Ok(ecef)
        }
    }
}

fn build_plan<'a>(
    station: HorizonStation,
    options: &HorizonMaskOptions<'a>,
    surface_lookup: impl FnMut(f64, f64) -> Result<f64, HorizonMaskError>,
) -> Result<(ValidatedPlan<'a>, ItrfPositionM), HorizonMaskError> {
    let (sector_count, ranges) = validate_options(options)?;
    let geoid = options.earth_model.grid().prepare_proj_lookup();
    let observer_ecef =
        resolve_observer_ecef(station, options.antenna_height_m, &geoid, surface_lookup)?;
    let (observer_itrf, observer_geo, enu_rotation) = build_observer_frame(observer_ecef)?;
    let east = enu_rotation[0];
    let north = enu_rotation[1];
    let mut azimuths = Vec::with_capacity(sector_count);
    for bin in 0..sector_count {
        let azimuth_deg = bin as f64 * options.azimuth_step_deg;
        let azimuth_rad = azimuth_deg * DEG_TO_RAD;
        let sin_az = libm::sin(azimuth_rad);
        let cos_az = libm::cos(azimuth_rad);
        let dir_ecef = [
            sin_az * east[0] + cos_az * north[0],
            sin_az * east[1] + cos_az * north[1],
            sin_az * east[2] + cos_az * north[2],
        ];
        azimuths.push(AzimuthRay {
            azimuth_deg,
            azimuth_rad,
            dir_ecef,
        });
    }
    Ok((
        ValidatedPlan {
            sector_count,
            ranges,
            azimuths,
            observer_ecef,
            observer_geo,
            enu_rotation,
            geoid,
            interpolation: options.interpolation,
            coverage: options.coverage,
        },
        observer_itrf,
    ))
}

// ---------------------------------------------------------------------------
// Candidate tiles and edge / antimeridian rules
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TileCandidate {
    grid: (i32, i32),
    lon_deg: f64,
    lat_deg: f64,
}

fn valid_tile_id(grid: (i32, i32)) -> bool {
    (-90..=89).contains(&grid.0) && (-180..=179).contains(&grid.1)
}

fn missing_tile_id(lon_deg: f64, lat_deg: f64) -> (i32, i32) {
    let lat_index = (lat_deg.floor() as i32).clamp(-90, 89);
    let lon_index = if lon_deg == 180.0 {
        179
    } else {
        (lon_deg.floor() as i32).clamp(-180, 179)
    };
    (lat_index, lon_index)
}

/// Candidate tiles that contain `(lon_deg, lat_deg)` in precedence order,
/// including wrapped antimeridian neighbours when `lon_deg` is `±180°`.
fn tile_candidates(lon_deg: f64, lat_deg: f64) -> SmallVec<[TileCandidate; 8]> {
    let mut out: SmallVec<[TileCandidate; 8]> = SmallVec::new();
    for grid in terrain::terrain_grid_candidates(lon_deg, lat_deg) {
        if valid_tile_id(grid) {
            out.push(TileCandidate {
                grid,
                lon_deg,
                lat_deg,
            });
        }
    }
    if lon_deg == 180.0 {
        let wrapped_lon = -180.0;
        for grid in terrain::terrain_grid_candidates(wrapped_lon, lat_deg) {
            if valid_tile_id(grid) && !out.iter().any(|c| c.grid == grid) {
                out.push(TileCandidate {
                    grid,
                    lon_deg: wrapped_lon,
                    lat_deg,
                });
            }
        }
    } else if lon_deg == -180.0 {
        let wrapped_lon = 180.0;
        for grid in terrain::terrain_grid_candidates(wrapped_lon, lat_deg) {
            if valid_tile_id(grid) && !out.iter().any(|c| c.grid == grid) {
                out.push(TileCandidate {
                    grid,
                    lon_deg: wrapped_lon,
                    lat_deg,
                });
            }
        }
    }
    out
}

/// Edge-neighbour tile ids for nearest-posting void fallback, including
/// antimeridian wrap for postings on the `±180°` meridian.
fn edge_neighbour_grids_with_antimeridian(
    primary: TileGrid,
    lon_posting: usize,
    lat_posting: usize,
) -> SmallVec<[((i32, i32), i32); 8]> {
    let mut out: SmallVec<[((i32, i32), i32); 8]> = SmallVec::new();
    for grid in terrain::edge_neighbour_grids(primary, lon_posting, lat_posting) {
        if valid_tile_id(grid) {
            out.push((grid, 0));
        }
    }
    // Wrap east/west across the antimeridian when the posting sits on ±180°.
    let wrap_lon = if primary.lon_index == -180 && lon_posting == 0 {
        Some((179, -360))
    } else if primary.lon_index == 179 && lon_posting + 1 == primary.lon_count {
        Some((-180, 360))
    } else {
        None
    };
    if let Some((wrapped_lon_index, lon_shift_deg)) = wrap_lon {
        let lats: SmallVec<[i32; 2]> = if lat_posting == 0 {
            SmallVec::from_slice(&[primary.lat_index, primary.lat_index - 1])
        } else if lat_posting + 1 == primary.lat_count {
            SmallVec::from_slice(&[primary.lat_index, primary.lat_index + 1])
        } else {
            SmallVec::from_slice(&[primary.lat_index])
        };
        for lat_i in lats {
            let grid = (lat_i, wrapped_lon_index);
            if valid_tile_id(grid) && !out.iter().any(|&(g, _)| g == grid) {
                out.push((grid, lon_shift_deg));
            }
        }
    }
    out
}

fn coincident_posting_shifted(
    primary: TileGrid,
    lon_posting: usize,
    lat_posting: usize,
    neighbour: TileGrid,
    neighbour_lon_shift_deg: i32,
) -> Option<(usize, usize)> {
    let shifted_neighbour = TileGrid {
        lon_index: neighbour.lon_index + neighbour_lon_shift_deg,
        ..neighbour
    };
    terrain::coincident_posting(primary, lon_posting, lat_posting, shifted_neighbour)
}

// ---------------------------------------------------------------------------
// Sample records, column-batched tile lookups, and elevation reduction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SampleCoord {
    lat_rad: f64,
    lon_rad: f64,
    h_pt: f64,
    lat_deg: f64,
    lon_deg: f64,
    valid: bool,
}

#[derive(Clone, Copy)]
enum SampleHeight {
    Known(f64),
    Void,
    MissingTile(i32, i32),
    NonFiniteSample,
}

#[derive(Clone, Copy)]
struct VoidPosting {
    lat_index: i32,
    lon_index: i32,
    latitude_posting: usize,
    longitude_posting: usize,
}

#[derive(Clone, Copy)]
enum CandidateLookup {
    Known(f64),
    Void(VoidPosting),
    MissingTile(i32, i32),
}

impl CandidateLookup {
    const fn into_sample_height(self) -> SampleHeight {
        match self {
            Self::Known(h) => SampleHeight::Known(h),
            Self::Void(_) => SampleHeight::Void,
            Self::MissingTile(lat_idx, lon_idx) => SampleHeight::MissingTile(lat_idx, lon_idx),
        }
    }
}

#[derive(Clone, Copy)]
struct BilinearTask {
    sample_idx: u32,
    west_x: u32,
    east_x: u32,
    north_y: u32,
    south_y: u32,
    fx: f64,
    fy: f64,
}

#[derive(Clone, Copy)]
struct NearestTask {
    sample_idx: u32,
    lon_idx: u32,
    lat_idx: u32,
}

#[derive(Clone, Copy)]
struct SectorAccum {
    have_best: bool,
    best_el_rad: f64,
    best_up: f64,
    best_slant_range_m: f64,
    best_horizontal_range_m: f64,
    unknown_reason: Option<UnknownHorizonReason>,
}

impl SectorAccum {
    const fn new() -> Self {
        Self {
            have_best: false,
            best_el_rad: f64::NEG_INFINITY,
            best_up: f64::NEG_INFINITY,
            best_slant_range_m: 0.0,
            best_horizontal_range_m: 0.0,
            unknown_reason: None,
        }
    }

    const fn into_status(self) -> HorizonSectorStatus {
        if let Some(reason) = self.unknown_reason {
            HorizonSectorStatus::Unknown(reason)
        } else if self.have_best {
            HorizonSectorStatus::Known(HorizonLimitingPoint {
                elevation_rad: self.best_el_rad,
                range_m: self.best_slant_range_m,
                horizontal_range_m: self.best_horizontal_range_m,
            })
        } else {
            HorizonSectorStatus::Unknown(UnknownHorizonReason::AllSamplesVoid)
        }
    }
}

/// Ordered error key so parallel chunks always report the earliest error in
/// `(sector_index, range_index)` order regardless of thread count.
struct IndexedError {
    bin: usize,
    range_idx: usize,
    error: HorizonMaskError,
}

impl IndexedError {
    fn earlier(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        match (a, b) {
            (None, other) | (other, None) => other,
            (Some(x), Some(y)) => {
                if (x.bin, x.range_idx) <= (y.bin, y.range_idx) {
                    Some(x)
                } else {
                    Some(y)
                }
            }
        }
    }
}

#[inline]
fn read_mmap_posting(column_bytes: &[u8], lat_idx: usize) -> Option<i16> {
    let off = lat_idx * 2;
    let value = i16::from_le_bytes([column_bytes[off], column_bytes[off + 1]]);
    (value != TERRAIN_STORE_NULL_POSTING).then_some(value)
}

#[inline]
fn mmap_column_bytes(payload: &[u8], lat_count: usize, lon_idx: usize) -> &[u8] {
    let col_len = lat_count * 2;
    let start = lon_idx * col_len;
    &payload[start..start + col_len]
}

#[inline]
fn eval_bilinear_i16(
    col_west: &[i16],
    col_east: Option<&[i16]>,
    task: BilinearTask,
) -> Option<f64> {
    let south_y = task.south_y as usize;
    let north_y = task.north_y as usize;
    let sw = if task.fy == 0.0 {
        0.0
    } else {
        let v = col_west[south_y];
        if v == TERRAIN_STORE_NULL_POSTING {
            return None;
        }
        f64::from(v)
    };
    let nw_raw = col_west[north_y];
    if nw_raw == TERRAIN_STORE_NULL_POSTING {
        return None;
    }
    let nw = f64::from(nw_raw);

    let (ne, se) = if task.fx == 0.0 {
        (0.0, 0.0)
    } else {
        let east = col_east?;
        let se_val = if task.fy == 0.0 {
            0.0
        } else {
            let v = east[south_y];
            if v == TERRAIN_STORE_NULL_POSTING {
                return None;
            }
            f64::from(v)
        };
        let ne_raw = east[north_y];
        if ne_raw == TERRAIN_STORE_NULL_POSTING {
            return None;
        }
        (f64::from(ne_raw), se_val)
    };

    let upper = nw * (1.0 - task.fx) + ne * task.fx;
    let lower = sw * (1.0 - task.fx) + se * task.fx;
    Some(upper * (1.0 - task.fy) + lower * task.fy)
}

#[inline]
fn eval_bilinear_mmap_cols_checked(
    col_west: &[u8],
    col_east: Option<&[u8]>,
    task: BilinearTask,
) -> Result<f64, (usize, usize)> {
    let west_x = task.west_x as usize;
    let east_x = task.east_x as usize;
    let south_y = task.south_y as usize;
    let north_y = task.north_y as usize;
    let sw = if task.fy == 0.0 {
        0.0
    } else {
        match read_mmap_posting(col_west, south_y) {
            Some(v) => f64::from(v),
            None => return Err((west_x, south_y)),
        }
    };
    let nw = match read_mmap_posting(col_west, north_y) {
        Some(v) => f64::from(v),
        None => return Err((west_x, north_y)),
    };
    let (ne, se) = if task.fx == 0.0 {
        (0.0, 0.0)
    } else {
        let Some(east) = col_east else {
            return Err((east_x, north_y));
        };
        let se_val = if task.fy == 0.0 {
            0.0
        } else {
            match read_mmap_posting(east, south_y) {
                Some(v) => f64::from(v),
                None => return Err((east_x, south_y)),
            }
        };
        let ne_val = match read_mmap_posting(east, north_y) {
            Some(v) => f64::from(v),
            None => return Err((east_x, north_y)),
        };
        (ne_val, se_val)
    };
    let upper = nw * (1.0 - task.fx) + ne * task.fx;
    let lower = sw * (1.0 - task.fx) + se * task.fx;
    Ok(upper * (1.0 - task.fy) + lower * task.fy)
}

#[inline]
fn eval_bilinear_mmap_cols(
    col_west: &[u8],
    col_east: Option<&[u8]>,
    task: BilinearTask,
) -> Option<f64> {
    eval_bilinear_mmap_cols_checked(col_west, col_east, task).ok()
}

/// Conservative upper-bound pruning test proving that a terrain height `h_ortho`
/// at horizontal range `range_m` cannot beat the sector's current `best_up`.
///
/// Every inequality carries a wide geometric margin so this check never prunes
/// any sample that could tie or exceed `best_el_rad`, preserving bit-for-bit
/// agreement with evaluating every sample unconditionally.
#[inline]
fn can_prune_sample(
    accum: &SectorAccum,
    h_ortho: f64,
    h_pt: f64,
    range_m: f64,
    obs_height_m: f64,
    min_undulation_m: f64,
    max_undulation_m: f64,
) -> bool {
    if !accum.have_best {
        return false;
    }
    if !(50.0..=500_000.0).contains(&range_m)
        || !h_pt.is_finite()
        || !(-100_000.0..=100_000.0).contains(&obs_height_m)
        || !(-20_000.0..=20_000.0).contains(&h_ortho)
        || !(-500.0..=500.0).contains(&min_undulation_m)
        || !(-500.0..=500.0).contains(&max_undulation_m)
        || !accum.best_up.is_finite()
        || accum.best_up >= 0.99
    {
        return false;
    }
    let dh_upper = (h_ortho + max_undulation_m) - h_pt;
    let z_upper = if dh_upper >= 0.0 {
        dh_upper + 2.0 + 1.0e-12 * range_m
    } else {
        dh_upper * 0.98 + 2.0 + 1.0e-12 * range_m
    };
    if z_upper < 0.0 {
        if accum.best_up >= 0.0 {
            return z_upper < -1.0e-6;
        }
        let dh_lower = (h_ortho + min_undulation_m) - h_pt;
        let max_abs_dh = dh_upper.abs().max(dh_lower.abs());
        let s_upper = range_m + max_abs_dh + 3.0;
        let u_bound = z_upper / s_upper;
        u_bound < accum.best_up - 1.0e-12
    } else {
        let s_lower = 0.995 * range_m - 4.0;
        if s_lower <= 0.0 {
            return false;
        }
        let u_bound = z_upper / s_lower;
        u_bound < accum.best_up - 1.0e-12
    }
}

#[inline]
fn sample_coord(obs: [f64; 3], dir: [f64; 3], range_m: f64) -> SampleCoord {
    let pt = [
        obs[0] + range_m * dir[0],
        obs[1] + range_m * dir[1],
        obs[2] + range_m * dir[2],
    ];
    if !pt[0].is_finite() || !pt[1].is_finite() || !pt[2].is_finite() {
        return SampleCoord {
            lat_rad: f64::NAN,
            lon_rad: f64::NAN,
            h_pt: f64::NAN,
            lat_deg: f64::NAN,
            lon_deg: f64::NAN,
            valid: false,
        };
    }
    let geo = rtklib_ecef2pos(pt);
    let lat_deg = (geo.lat_rad * RAD_TO_DEG).clamp(-90.0, 90.0);
    let lon_deg = (geo.lon_rad * RAD_TO_DEG).clamp(-180.0, 180.0);
    let valid = geo.lat_rad.is_finite()
        && geo.lon_rad.is_finite()
        && lat_deg.is_finite()
        && lon_deg.is_finite();
    SampleCoord {
        lat_rad: geo.lat_rad,
        lon_rad: geo.lon_rad,
        h_pt: geo.height_m,
        lat_deg,
        lon_deg,
        valid,
    }
}

fn fill_sample_coords(
    plan: &ValidatedPlan<'_>,
    bin_start: usize,
    bin_end: usize,
    range_start: usize,
    range_end: usize,
    out: &mut Vec<SampleCoord>,
) {
    let n_bins = bin_end - bin_start;
    let n_ranges = range_end - range_start;
    out.clear();
    out.reserve(n_bins * n_ranges);
    let obs = plan.observer_ecef;
    for bin in bin_start..bin_end {
        let dir = plan.azimuths[bin].dir_ecef;
        for &range_m in &plan.ranges[range_start..range_end] {
            out.push(sample_coord(obs, dir, range_m));
        }
    }
}

fn reduce_chunk(
    plan: &ValidatedPlan<'_>,
    bin_start: usize,
    range_start: usize,
    range_end: usize,
    coords: &[SampleCoord],
    heights: &[SampleHeight],
    accums: &mut [SectorAccum],
) -> Option<IndexedError> {
    reduce_chunk_inner(
        plan,
        bin_start,
        range_start,
        range_end,
        coords,
        heights,
        accums,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn reduce_chunk_inner(
    plan: &ValidatedPlan<'_>,
    bin_start: usize,
    range_start: usize,
    range_end: usize,
    coords: &[SampleCoord],
    heights: &[SampleHeight],
    accums: &mut [SectorAccum],
    allow_pruning: bool,
) -> Option<IndexedError> {
    let n_ranges = range_end - range_start;
    let obs = plan.observer_ecef;
    let enu_up = plan.enu_rotation[2];
    let obs_height_m = plan.observer_geo.height_m;
    let undulation_bounds = if allow_pruning {
        let mut lat_min = f64::INFINITY;
        let mut lat_max = f64::NEG_INFINITY;
        let mut lon_min = f64::INFINITY;
        let mut lon_max = f64::NEG_INFINITY;
        let mut any_valid = false;
        for coord in coords {
            if !coord.valid {
                continue;
            }
            any_valid = true;
            if coord.lat_deg < lat_min {
                lat_min = coord.lat_deg;
            }
            if coord.lat_deg > lat_max {
                lat_max = coord.lat_deg;
            }
            if coord.lon_deg < lon_min {
                lon_min = coord.lon_deg;
            }
            if coord.lon_deg > lon_max {
                lon_max = coord.lon_deg;
            }
        }
        if any_valid {
            plan.geoid
                .undulation_bounds_deg(lat_min, lat_max, lon_min, lon_max)
        } else {
            None
        }
    } else {
        None
    };

    let mut earliest_err: Option<IndexedError> = None;

    for (local_bin, accum) in accums.iter_mut().enumerate() {
        let bin = bin_start + local_bin;
        if accum.unknown_reason.is_some() {
            continue;
        }
        let base_idx = local_bin * n_ranges;
        for local_r in 0..n_ranges {
            let range_idx = range_start + local_r;
            let idx = base_idx + local_r;
            let range_m = plan.ranges[range_idx];
            match heights[idx] {
                SampleHeight::NonFiniteSample => {
                    let err = IndexedError {
                        bin,
                        range_idx,
                        error: HorizonMaskError::NonFiniteSample {
                            azimuth_deg: plan.azimuths[bin].azimuth_deg,
                            horizontal_range_m: range_m,
                            reason: "sample ECEF position overflows binary64",
                        },
                    };
                    earliest_err = IndexedError::earlier(earliest_err, Some(err));
                    break;
                }
                SampleHeight::MissingTile(lat_index, lon_index) => match plan.coverage {
                    HorizonCoveragePolicy::RequireComplete => {
                        let err = IndexedError {
                            bin,
                            range_idx,
                            error: HorizonMaskError::MissingTile {
                                lat_index,
                                lon_index,
                                azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                horizontal_range_m: range_m,
                            },
                        };
                        earliest_err = IndexedError::earlier(earliest_err, Some(err));
                        break;
                    }
                    HorizonCoveragePolicy::AllowPartial => {
                        accum.unknown_reason = Some(UnknownHorizonReason::MissingTile {
                            lat_index,
                            lon_index,
                        });
                        break;
                    }
                },
                SampleHeight::Void => {}
                SampleHeight::Known(h_ortho) => {
                    if !h_ortho.is_finite() {
                        let err = IndexedError {
                            bin,
                            range_idx,
                            error: HorizonMaskError::NonFiniteSample {
                                azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                horizontal_range_m: range_m,
                                reason: "terrain height is not finite",
                            },
                        };
                        earliest_err = IndexedError::earlier(earliest_err, Some(err));
                        break;
                    }
                    let coord = coords[idx];
                    if let Some((min_n, max_n)) = undulation_bounds {
                        if can_prune_sample(
                            accum,
                            h_ortho,
                            coord.h_pt,
                            range_m,
                            obs_height_m,
                            min_n,
                            max_n,
                        ) {
                            continue;
                        }
                    }
                    let ellipsoidal_h = match plan.geoid.try_ellipsoidal_height_rad(
                        h_ortho,
                        coord.lat_rad,
                        coord.lon_rad,
                    ) {
                        Ok(h) if h.is_finite() => h,
                        Err(GeoidLookupError::NoData) => match plan.coverage {
                            HorizonCoveragePolicy::RequireComplete => {
                                let err = IndexedError {
                                    bin,
                                    range_idx,
                                    error: HorizonMaskError::GeoidNoData {
                                        lat_deg: coord.lat_deg,
                                        lon_deg: coord.lon_deg,
                                        azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                        horizontal_range_m: range_m,
                                    },
                                };
                                earliest_err = IndexedError::earlier(earliest_err, Some(err));
                                break;
                            }
                            HorizonCoveragePolicy::AllowPartial => {
                                accum.unknown_reason = Some(UnknownHorizonReason::GeoidNoData);
                                break;
                            }
                        },
                        Ok(_) | Err(_) => {
                            let err = IndexedError {
                                bin,
                                range_idx,
                                error: HorizonMaskError::NonFiniteSample {
                                    azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                    horizontal_range_m: range_m,
                                    reason: "geoid ellipsoidal height is not finite",
                                },
                            };
                            earliest_err = IndexedError::earlier(earliest_err, Some(err));
                            break;
                        }
                    };
                    let surface = rtklib_pos2ecef(coord.lat_rad, coord.lon_rad, ellipsoidal_h);
                    if !surface[0].is_finite() || !surface[1].is_finite() || !surface[2].is_finite()
                    {
                        let err = IndexedError {
                            bin,
                            range_idx,
                            error: HorizonMaskError::NonFiniteSample {
                                azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                horizontal_range_m: range_m,
                                reason: "terrain surface ECEF position overflows binary64",
                            },
                        };
                        earliest_err = IndexedError::earlier(earliest_err, Some(err));
                        break;
                    }
                    if surface == obs {
                        let err = IndexedError {
                            bin,
                            range_idx,
                            error: HorizonMaskError::CoincidentSample {
                                azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                horizontal_range_m: range_m,
                            },
                        };
                        earliest_err = IndexedError::earlier(earliest_err, Some(err));
                        break;
                    }
                    let (slant_range_m, los) = rtklib_range_geometry(obs, surface, false);
                    if !slant_range_m.is_finite()
                        || !los[0].is_finite()
                        || !los[1].is_finite()
                        || !los[2].is_finite()
                    {
                        let err = IndexedError {
                            bin,
                            range_idx,
                            error: HorizonMaskError::NonFiniteSample {
                                azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                horizontal_range_m: range_m,
                                reason: "slant range or line of sight is not finite",
                            },
                        };
                        earliest_err = IndexedError::earlier(earliest_err, Some(err));
                        break;
                    }
                    // Retain RTKLIB `matmul` accumulation order from 0.0.
                    let up = ((0.0 + enu_up[0] * los[0]) + enu_up[1] * los[1]) + enu_up[2] * los[2];
                    if !up.is_finite() {
                        let err = IndexedError {
                            bin,
                            range_idx,
                            error: HorizonMaskError::NonFiniteSample {
                                azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                horizontal_range_m: range_m,
                                reason: "topocentric elevation is not finite",
                            },
                        };
                        earliest_err = IndexedError::earlier(earliest_err, Some(err));
                        break;
                    }
                    let up_clamped = up.clamp(-1.0, 1.0);
                    if !accum.have_best || up_clamped > accum.best_up {
                        let el_rad = libm::asin(up_clamped);
                        if !el_rad.is_finite() {
                            let err = IndexedError {
                                bin,
                                range_idx,
                                error: HorizonMaskError::NonFiniteSample {
                                    azimuth_deg: plan.azimuths[bin].azimuth_deg,
                                    horizontal_range_m: range_m,
                                    reason: "topocentric elevation is not finite",
                                },
                            };
                            earliest_err = IndexedError::earlier(earliest_err, Some(err));
                            break;
                        }
                        if !accum.have_best || el_rad > accum.best_el_rad {
                            accum.have_best = true;
                            accum.best_el_rad = el_rad;
                            accum.best_up = up_clamped;
                            accum.best_slant_range_m = slant_range_m;
                            accum.best_horizontal_range_m = range_m;
                        } else if up_clamped > accum.best_up {
                            accum.best_up = up_clamped;
                        }
                    }
                }
            }
        }
    }
    earliest_err
}

// ---------------------------------------------------------------------------
// MmapTerrain backend (column-batched, lock-free parallel over azimuth chunks)
// ---------------------------------------------------------------------------

fn lookup_mmap_candidates(
    terrain: &MmapTerrain<'_>,
    lon_deg: f64,
    lat_deg: f64,
    interpolation: DtedInterpolation,
) -> Result<CandidateLookup, Error> {
    let mut first_void: Option<VoidPosting> = None;
    for candidate in tile_candidates(lon_deg, lat_deg) {
        let Some((grid, payload)) = terrain.tile_grid_and_payload(candidate.grid) else {
            continue;
        };
        let prepared = grid.prepare();
        match interpolation {
            DtedInterpolation::Bilinear => {
                let (west_x, east_x, fx, north_y, south_y, fy) =
                    prepared.bilinear_kernel(candidate.lon_deg, candidate.lat_deg);
                let col_west = mmap_column_bytes(payload, grid.lat_count, west_x);
                let col_east =
                    (fx != 0.0).then(|| mmap_column_bytes(payload, grid.lat_count, east_x));
                let task = BilinearTask {
                    sample_idx: 0,
                    west_x: west_x as u32,
                    east_x: east_x as u32,
                    north_y: north_y as u32,
                    south_y: south_y as u32,
                    fx,
                    fy,
                };
                match eval_bilinear_mmap_cols_checked(col_west, col_east, task) {
                    Ok(height) => return Ok(CandidateLookup::Known(height)),
                    Err((longitude_posting, latitude_posting)) => {
                        if first_void.is_none() {
                            first_void = Some(VoidPosting {
                                lat_index: grid.lat_index,
                                lon_index: grid.lon_index,
                                latitude_posting,
                                longitude_posting,
                            });
                        }
                    }
                }
            }
            DtedInterpolation::NearestPosting => {
                let (lon_idx, lat_idx) = prepared
                    .nearest_kernel(candidate.lon_deg, candidate.lat_deg)
                    .map_err(|error| Error::TerrainTile {
                        lat_index: grid.lat_index,
                        lon_index: grid.lon_index,
                        error: Box::new(error),
                    })?;
                let col = mmap_column_bytes(payload, grid.lat_count, lon_idx);
                if let Some(value) = read_mmap_posting(col, lat_idx) {
                    return Ok(CandidateLookup::Known(f64::from(value)));
                }
                if let Some(value) =
                    nearest_mmap_from_edge_neighbours(terrain, grid, lon_idx, lat_idx)
                {
                    return Ok(CandidateLookup::Known(value));
                }
                return Ok(CandidateLookup::Void(VoidPosting {
                    lat_index: grid.lat_index,
                    lon_index: grid.lon_index,
                    latitude_posting: lat_idx,
                    longitude_posting: lon_idx,
                }));
            }
        }
    }
    if let Some(void) = first_void {
        Ok(CandidateLookup::Void(void))
    } else {
        let (lat_idx, lon_idx) = missing_tile_id(lon_deg, lat_deg);
        Ok(CandidateLookup::MissingTile(lat_idx, lon_idx))
    }
}

fn nearest_mmap_from_edge_neighbours(
    terrain: &MmapTerrain<'_>,
    primary: TileGrid,
    lon_posting: usize,
    lat_posting: usize,
) -> Option<f64> {
    for (neighbour_grid, lon_shift) in
        edge_neighbour_grids_with_antimeridian(primary, lon_posting, lat_posting)
    {
        let Some((neighbour, payload)) = terrain.tile_grid_and_payload(neighbour_grid) else {
            continue;
        };
        let Some((lon_idx, lat_idx)) =
            coincident_posting_shifted(primary, lon_posting, lat_posting, neighbour, lon_shift)
        else {
            continue;
        };
        let col = mmap_column_bytes(payload, neighbour.lat_count, lon_idx);
        if let Some(value) = read_mmap_posting(col, lat_idx) {
            return Some(f64::from(value));
        }
    }
    None
}

struct HeightScratch {
    heights: Vec<SampleHeight>,
    tile_grids: SmallVec<[(i32, i32); 8]>,
    tile_buckets: SmallVec<[Vec<u32>; 8]>,
    bilinear_tasks: Vec<BilinearTask>,
    bilinear_sorted: Vec<BilinearTask>,
    nearest_tasks: Vec<NearestTask>,
    nearest_sorted: Vec<NearestTask>,
    col_counts: Vec<usize>,
}

impl HeightScratch {
    fn new() -> Self {
        Self {
            heights: Vec::new(),
            tile_grids: SmallVec::new(),
            tile_buckets: SmallVec::new(),
            bilinear_tasks: Vec::new(),
            bilinear_sorted: Vec::new(),
            nearest_tasks: Vec::new(),
            nearest_sorted: Vec::new(),
            col_counts: Vec::new(),
        }
    }

    fn reset_buckets(&mut self) {
        self.tile_grids.clear();
        for bucket in &mut self.tile_buckets {
            bucket.clear();
        }
    }

    #[inline]
    fn push_tile_sample(&mut self, grid: (i32, i32), idx: u32) {
        if let Some(slot) = self.tile_grids.iter().position(|&g| g == grid) {
            self.tile_buckets[slot].push(idx);
        } else {
            let slot = self.tile_grids.len();
            self.tile_grids.push(grid);
            if slot < self.tile_buckets.len() {
                self.tile_buckets[slot].push(idx);
            } else {
                self.tile_buckets.push(vec![idx]);
            }
        }
    }
}

fn fill_heights_mmap(
    terrain: &MmapTerrain<'_>,
    coords: &[SampleCoord],
    interpolation: DtedInterpolation,
    scratch: &mut HeightScratch,
) -> Result<(), (usize, Error)> {
    scratch.heights.clear();
    scratch.heights.resize(coords.len(), SampleHeight::Void);
    scratch.reset_buckets();

    for (idx, coord) in coords.iter().enumerate() {
        if !coord.valid {
            scratch.heights[idx] = SampleHeight::NonFiniteSample;
            continue;
        }
        let on_edge =
            coord.lat_deg == coord.lat_deg.floor() || coord.lon_deg == coord.lon_deg.floor();
        if on_edge {
            let h = lookup_mmap_candidates(terrain, coord.lon_deg, coord.lat_deg, interpolation)
                .map_err(|e| (idx, e))?
                .into_sample_height();
            scratch.heights[idx] = h;
            continue;
        }
        let grid = (coord.lat_deg.floor() as i32, coord.lon_deg.floor() as i32);
        scratch.push_tile_sample(grid, idx as u32);
    }

    for slot in 0..scratch.tile_grids.len() {
        let grid_idx = scratch.tile_grids[slot];
        let Some((grid, payload)) = terrain.tile_grid_and_payload(grid_idx) else {
            for &idx in &scratch.tile_buckets[slot] {
                scratch.heights[idx as usize] = SampleHeight::MissingTile(grid_idx.0, grid_idx.1);
            }
            continue;
        };
        let prepared = grid.prepare();
        match interpolation {
            DtedInterpolation::Bilinear => {
                let indices = &scratch.tile_buckets[slot];
                scratch.bilinear_tasks.clear();
                scratch.bilinear_tasks.reserve(indices.len());
                for &idx in indices {
                    let coord = coords[idx as usize];
                    let (west_x, east_x, fx, north_y, south_y, fy) =
                        prepared.bilinear_kernel(coord.lon_deg, coord.lat_deg);
                    scratch.bilinear_tasks.push(BilinearTask {
                        sample_idx: idx,
                        west_x: west_x as u32,
                        east_x: east_x as u32,
                        north_y: north_y as u32,
                        south_y: south_y as u32,
                        fx,
                        fy,
                    });
                }
                let ordered = sort_bilinear_tasks_by_column(
                    &mut scratch.bilinear_tasks,
                    &mut scratch.bilinear_sorted,
                    &mut scratch.col_counts,
                    grid.lon_count,
                );
                let mut pos = 0;
                while pos < ordered.len() {
                    let west_x = ordered[pos].west_x as usize;
                    let mut end = pos + 1;
                    while end < ordered.len() && ordered[end].west_x as usize == west_x {
                        end += 1;
                    }
                    let col_west = mmap_column_bytes(payload, grid.lat_count, west_x);
                    let east_x = (west_x + 1).min(grid.lon_count - 1);
                    let col_east = mmap_column_bytes(payload, grid.lat_count, east_x);
                    for &task in &ordered[pos..end] {
                        let east_slice = if task.fx == 0.0 {
                            None
                        } else if task.east_x as usize == east_x {
                            Some(col_east)
                        } else {
                            Some(mmap_column_bytes(
                                payload,
                                grid.lat_count,
                                task.east_x as usize,
                            ))
                        };
                        scratch.heights[task.sample_idx as usize] =
                            match eval_bilinear_mmap_cols(col_west, east_slice, task) {
                                Some(h) => SampleHeight::Known(h),
                                None => SampleHeight::Void,
                            };
                    }
                    pos = end;
                }
            }
            DtedInterpolation::NearestPosting => {
                let indices = &scratch.tile_buckets[slot];
                scratch.nearest_tasks.clear();
                scratch.nearest_tasks.reserve(indices.len());
                for &idx in indices {
                    let coord = coords[idx as usize];
                    let (lon_idx, lat_idx) = prepared
                        .nearest_kernel(coord.lon_deg, coord.lat_deg)
                        .map_err(|error| {
                            (
                                idx as usize,
                                Error::TerrainTile {
                                    lat_index: grid.lat_index,
                                    lon_index: grid.lon_index,
                                    error: Box::new(error),
                                },
                            )
                        })?;
                    scratch.nearest_tasks.push(NearestTask {
                        sample_idx: idx,
                        lon_idx: lon_idx as u32,
                        lat_idx: lat_idx as u32,
                    });
                }
                let ordered = sort_nearest_tasks_by_column(
                    &mut scratch.nearest_tasks,
                    &mut scratch.nearest_sorted,
                    &mut scratch.col_counts,
                    grid.lon_count,
                );
                let mut pos = 0;
                while pos < ordered.len() {
                    let lon_idx = ordered[pos].lon_idx as usize;
                    let mut end = pos + 1;
                    while end < ordered.len() && ordered[end].lon_idx as usize == lon_idx {
                        end += 1;
                    }
                    let col = mmap_column_bytes(payload, grid.lat_count, lon_idx);
                    for &task in &ordered[pos..end] {
                        let lat_idx = task.lat_idx as usize;
                        scratch.heights[task.sample_idx as usize] =
                            match read_mmap_posting(col, lat_idx) {
                                Some(value) => SampleHeight::Known(f64::from(value)),
                                None => {
                                    let on_posting_edge = lon_idx == 0
                                        || lon_idx + 1 == grid.lon_count
                                        || lat_idx == 0
                                        || lat_idx + 1 == grid.lat_count;
                                    if on_posting_edge {
                                        match nearest_mmap_from_edge_neighbours(
                                            terrain, grid, lon_idx, lat_idx,
                                        ) {
                                            Some(v) => SampleHeight::Known(v),
                                            None => SampleHeight::Void,
                                        }
                                    } else {
                                        SampleHeight::Void
                                    }
                                }
                            };
                    }
                    pos = end;
                }
            }
        }
    }
    Ok(())
}

fn sort_bilinear_tasks_by_column<'a>(
    tasks: &'a mut [BilinearTask],
    sorted: &'a mut Vec<BilinearTask>,
    col_counts: &mut Vec<usize>,
    lon_count: usize,
) -> &'a [BilinearTask] {
    if tasks.len() < COUNTING_SORT_THRESHOLD {
        tasks.sort_unstable_by_key(|t| t.west_x);
        return tasks;
    }
    col_counts.clear();
    col_counts.resize(lon_count + 1, 0);
    for task in tasks.iter() {
        col_counts[task.west_x as usize + 1] += 1;
    }
    for i in 1..=lon_count {
        col_counts[i] += col_counts[i - 1];
    }
    sorted.resize(tasks.len(), tasks[0]);
    for &task in tasks.iter() {
        let col = task.west_x as usize;
        let dest = col_counts[col];
        col_counts[col] = dest + 1;
        sorted[dest] = task;
    }
    sorted.as_slice()
}

fn sort_nearest_tasks_by_column<'a>(
    tasks: &'a mut [NearestTask],
    sorted: &'a mut Vec<NearestTask>,
    col_counts: &mut Vec<usize>,
    lon_count: usize,
) -> &'a [NearestTask] {
    if tasks.len() < COUNTING_SORT_THRESHOLD {
        tasks.sort_unstable_by_key(|t| t.lon_idx);
        return tasks;
    }
    col_counts.clear();
    col_counts.resize(lon_count + 1, 0);
    for task in tasks.iter() {
        col_counts[task.lon_idx as usize + 1] += 1;
    }
    for i in 1..=lon_count {
        col_counts[i] += col_counts[i - 1];
    }
    sorted.resize(tasks.len(), tasks[0]);
    for &task in tasks.iter() {
        let col = task.lon_idx as usize;
        let dest = col_counts[col];
        col_counts[col] = dest + 1;
        sorted[dest] = task;
    }
    sorted.as_slice()
}

fn eval_mmap_bin_chunk(
    terrain: &MmapTerrain<'_>,
    plan: &ValidatedPlan<'_>,
    bin_start: usize,
    bin_end: usize,
) -> Result<Vec<SectorAccum>, IndexedError> {
    let n_bins = bin_end - bin_start;
    let mut accums = vec![SectorAccum::new(); n_bins];
    let mut coords = Vec::new();
    let mut scratch = HeightScratch::new();
    let range_count = plan.ranges.len();
    let range_block = (CHUNK_TARGET_SAMPLES / n_bins).max(1);

    let mut range_start = 0;
    while range_start < range_count {
        let range_end = (range_start + range_block).min(range_count);
        let n_ranges = range_end - range_start;
        fill_sample_coords(
            plan,
            bin_start,
            bin_end,
            range_start,
            range_end,
            &mut coords,
        );
        let terrain_err = fill_heights_mmap(terrain, &coords, plan.interpolation, &mut scratch)
            .err()
            .map(|(idx, err)| IndexedError {
                bin: bin_start + idx / n_ranges,
                range_idx: range_start + idx % n_ranges,
                error: HorizonMaskError::Terrain(err),
            });
        let reduce_err = reduce_chunk(
            plan,
            bin_start,
            range_start,
            range_end,
            &coords,
            &scratch.heights,
            &mut accums,
        );
        if let Some(err) = IndexedError::earlier(terrain_err, reduce_err) {
            return Err(err);
        }
        range_start = range_end;
    }
    Ok(accums)
}

fn compute_with_mmap(
    terrain: &MmapTerrain<'_>,
    station: HorizonStation,
    options: &HorizonMaskOptions<'_>,
) -> Result<HorizonMask, HorizonMaskError> {
    let (plan, observer_itrf) =
        build_plan(
            station,
            options,
            |lon_deg, lat_deg| match lookup_mmap_candidates(
                terrain,
                lon_deg,
                lat_deg,
                options.interpolation,
            ) {
                Ok(CandidateLookup::Known(h)) => Ok(h),
                Ok(CandidateLookup::Void(void)) => Err(
                    HorizonMaskError::StationElevationUnavailable(Error::UnknownTerrainElevation {
                        lat_index: void.lat_index,
                        lon_index: void.lon_index,
                        latitude_posting: void.latitude_posting,
                        longitude_posting: void.longitude_posting,
                    }),
                ),
                Ok(CandidateLookup::MissingTile(lat_index, lon_index)) => Err(
                    HorizonMaskError::StationElevationUnavailable(Error::MissingTerrainTile {
                        lat_index,
                        lon_index,
                    }),
                ),
                Err(err) => Err(HorizonMaskError::Terrain(err)),
            },
        )?;

    let range_count = plan.ranges.len();
    let bins_per_chunk = (CHUNK_TARGET_SAMPLES / range_count)
        .max(1)
        .min(plan.sector_count);
    let chunk_ranges: Vec<(usize, usize)> = (0..plan.sector_count)
        .step_by(bins_per_chunk)
        .map(|start| (start, (start + bins_per_chunk).min(plan.sector_count)))
        .collect();

    #[cfg(feature = "parallel")]
    let chunk_results: Vec<Result<Vec<SectorAccum>, IndexedError>> = chunk_ranges
        .par_iter()
        .map(|&(bin_start, bin_end)| eval_mmap_bin_chunk(terrain, &plan, bin_start, bin_end))
        .collect();

    #[cfg(not(feature = "parallel"))]
    let chunk_results: Vec<Result<Vec<SectorAccum>, IndexedError>> = chunk_ranges
        .iter()
        .map(|&(bin_start, bin_end)| eval_mmap_bin_chunk(terrain, &plan, bin_start, bin_end))
        .collect();

    finalize_mask(plan, observer_itrf, options, chunk_results)
}

// ---------------------------------------------------------------------------
// DtedTerrain backend (lazy tile load + column-decoded cache + batch reads)
// ---------------------------------------------------------------------------

struct DtedColumnCache {
    tiles: HashMap<(i32, i32), Vec<Option<Vec<i16>>>>,
}

impl DtedColumnCache {
    fn new() -> Self {
        Self {
            tiles: HashMap::new(),
        }
    }

    fn column<'a>(
        &'a mut self,
        tile: &DtedTile,
        grid: TileGrid,
        lon_idx: usize,
    ) -> Result<&'a [i16], Error> {
        let entry = self
            .tiles
            .entry((grid.lat_index, grid.lon_index))
            .or_insert_with(|| vec![None; grid.lon_count]);
        if entry[lon_idx].is_none() {
            let decoded = tile
                .decode_validated_column(lon_idx, TERRAIN_STORE_NULL_POSTING)
                .map_err(|error| Error::TerrainTile {
                    lat_index: grid.lat_index,
                    lon_index: grid.lon_index,
                    error: Box::new(error),
                })?;
            entry[lon_idx] = Some(decoded);
        }
        entry[lon_idx].as_deref().ok_or_else(|| Error::TerrainTile {
            lat_index: grid.lat_index,
            lon_index: grid.lon_index,
            error: Box::new(DtedTileError::PostingIndexOutOfBounds {
                longitude_index: lon_idx,
                latitude_index: 0,
            }),
        })
    }
}

fn record_first_void(
    first_void: &mut Option<VoidPosting>,
    grid: TileGrid,
    longitude_posting: usize,
    latitude_posting: usize,
) {
    if first_void.is_none() {
        *first_void = Some(VoidPosting {
            lat_index: grid.lat_index,
            lon_index: grid.lon_index,
            latitude_posting,
            longitude_posting,
        });
    }
}

fn lookup_dted_candidates(
    terrain: &mut DtedTerrain,
    cache: &mut DtedColumnCache,
    lon_deg: f64,
    lat_deg: f64,
    interpolation: DtedInterpolation,
) -> Result<CandidateLookup, Error> {
    let mut first_void: Option<VoidPosting> = None;
    for candidate in tile_candidates(lon_deg, lat_deg) {
        match terrain.load_tile(candidate.grid) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(_) if first_void.is_some() => continue,
            Err(err) => return Err(err),
        }
        let Some(tile) = terrain.cached_tile(candidate.grid) else {
            continue;
        };
        let grid = tile.grid();
        let prepared = grid.prepare();
        match interpolation {
            DtedInterpolation::Bilinear => {
                let (west_x, east_x, fx, north_y, south_y, fy) =
                    prepared.bilinear_kernel(candidate.lon_deg, candidate.lat_deg);
                let col_west = match cache.column(tile, grid, west_x) {
                    Ok(col) => col,
                    Err(_) if first_void.is_some() => continue,
                    Err(err) => return Err(err),
                };
                let sw = if fy == 0.0 {
                    0.0
                } else {
                    let v = col_west[south_y];
                    if v == TERRAIN_STORE_NULL_POSTING {
                        record_first_void(&mut first_void, grid, west_x, south_y);
                        continue;
                    }
                    f64::from(v)
                };
                let nw_raw = col_west[north_y];
                if nw_raw == TERRAIN_STORE_NULL_POSTING {
                    record_first_void(&mut first_void, grid, west_x, north_y);
                    continue;
                }
                let nw = f64::from(nw_raw);

                let (ne, se) = if fx == 0.0 {
                    (0.0, 0.0)
                } else {
                    let col_east = match cache.column(tile, grid, east_x) {
                        Ok(col) => col,
                        Err(_) if first_void.is_some() => continue,
                        Err(err) => return Err(err),
                    };
                    let se_val = if fy == 0.0 {
                        0.0
                    } else {
                        let v = col_east[south_y];
                        if v == TERRAIN_STORE_NULL_POSTING {
                            record_first_void(&mut first_void, grid, east_x, south_y);
                            continue;
                        }
                        f64::from(v)
                    };
                    let ne_raw = col_east[north_y];
                    if ne_raw == TERRAIN_STORE_NULL_POSTING {
                        record_first_void(&mut first_void, grid, east_x, north_y);
                        continue;
                    }
                    (f64::from(ne_raw), se_val)
                };
                let upper = nw * (1.0 - fx) + ne * fx;
                let lower = sw * (1.0 - fx) + se * fx;
                return Ok(CandidateLookup::Known(upper * (1.0 - fy) + lower * fy));
            }
            DtedInterpolation::NearestPosting => {
                let (lon_idx, lat_idx) = prepared
                    .nearest_kernel(candidate.lon_deg, candidate.lat_deg)
                    .map_err(|error| Error::TerrainTile {
                        lat_index: grid.lat_index,
                        lon_index: grid.lon_index,
                        error: Box::new(error),
                    })?;
                let col = cache.column(tile, grid, lon_idx)?;
                let value = col[lat_idx];
                if value != TERRAIN_STORE_NULL_POSTING {
                    return Ok(CandidateLookup::Known(f64::from(value)));
                }
                if let Some(neighbour_val) =
                    nearest_dted_from_edge_neighbours(terrain, cache, grid, lon_idx, lat_idx)
                {
                    return Ok(CandidateLookup::Known(neighbour_val));
                }
                return Ok(CandidateLookup::Void(VoidPosting {
                    lat_index: grid.lat_index,
                    lon_index: grid.lon_index,
                    latitude_posting: lat_idx,
                    longitude_posting: lon_idx,
                }));
            }
        }
    }
    if let Some(void) = first_void {
        Ok(CandidateLookup::Void(void))
    } else {
        let (lat_idx, lon_idx) = missing_tile_id(lon_deg, lat_deg);
        Ok(CandidateLookup::MissingTile(lat_idx, lon_idx))
    }
}

fn nearest_dted_from_edge_neighbours(
    terrain: &mut DtedTerrain,
    cache: &mut DtedColumnCache,
    primary: TileGrid,
    lon_posting: usize,
    lat_posting: usize,
) -> Option<f64> {
    for (neighbour_grid, lon_shift) in
        edge_neighbour_grids_with_antimeridian(primary, lon_posting, lat_posting)
    {
        if !matches!(terrain.load_tile(neighbour_grid), Ok(true)) {
            continue;
        }
        let Some(tile) = terrain.cached_tile(neighbour_grid) else {
            continue;
        };
        let neighbour = tile.grid();
        let Some((lon_idx, lat_idx)) =
            coincident_posting_shifted(primary, lon_posting, lat_posting, neighbour, lon_shift)
        else {
            continue;
        };
        if let Ok(col) = cache.column(tile, neighbour, lon_idx) {
            let value = col[lat_idx];
            if value != TERRAIN_STORE_NULL_POSTING {
                return Some(f64::from(value));
            }
        }
    }
    None
}

fn fill_heights_dted(
    terrain: &mut DtedTerrain,
    cache: &mut DtedColumnCache,
    coords: &[SampleCoord],
    interpolation: DtedInterpolation,
    scratch: &mut HeightScratch,
) -> Result<(), (usize, Error)> {
    scratch.heights.clear();
    scratch.heights.resize(coords.len(), SampleHeight::Void);
    scratch.reset_buckets();

    let mut earliest_err: Option<(usize, Error)> = None;
    let mut record_err = |idx: usize, err: Error| {
        let replace = match &earliest_err {
            None => true,
            Some((prev, _)) => idx < *prev,
        };
        if replace {
            earliest_err = Some((idx, err));
        }
    };

    for (idx, coord) in coords.iter().enumerate() {
        if !coord.valid {
            scratch.heights[idx] = SampleHeight::NonFiniteSample;
            continue;
        }
        let on_edge =
            coord.lat_deg == coord.lat_deg.floor() || coord.lon_deg == coord.lon_deg.floor();
        if on_edge {
            match lookup_dted_candidates(
                terrain,
                cache,
                coord.lon_deg,
                coord.lat_deg,
                interpolation,
            ) {
                Ok(h) => scratch.heights[idx] = h.into_sample_height(),
                Err(err) => record_err(idx, err),
            }
            continue;
        }
        let grid = (coord.lat_deg.floor() as i32, coord.lon_deg.floor() as i32);
        scratch.push_tile_sample(grid, idx as u32);
    }

    for slot in 0..scratch.tile_grids.len() {
        let grid_idx = scratch.tile_grids[slot];
        match terrain.load_tile(grid_idx) {
            Ok(true) => {}
            Ok(false) => {
                for &idx in &scratch.tile_buckets[slot] {
                    scratch.heights[idx as usize] =
                        SampleHeight::MissingTile(grid_idx.0, grid_idx.1);
                }
                continue;
            }
            Err(err) => {
                if let Some(&first_idx) = scratch.tile_buckets[slot].first() {
                    record_err(first_idx as usize, err);
                }
                continue;
            }
        }
        let Some(grid) = terrain.cached_tile(grid_idx).map(DtedTile::grid) else {
            continue;
        };
        let prepared = grid.prepare();

        match interpolation {
            DtedInterpolation::Bilinear => {
                let indices = &scratch.tile_buckets[slot];
                scratch.bilinear_tasks.clear();
                scratch.bilinear_tasks.reserve(indices.len());
                for &idx in indices {
                    let coord = coords[idx as usize];
                    let (west_x, east_x, fx, north_y, south_y, fy) =
                        prepared.bilinear_kernel(coord.lon_deg, coord.lat_deg);
                    scratch.bilinear_tasks.push(BilinearTask {
                        sample_idx: idx,
                        west_x: west_x as u32,
                        east_x: east_x as u32,
                        north_y: north_y as u32,
                        south_y: south_y as u32,
                        fx,
                        fy,
                    });
                }
                let ordered = sort_bilinear_tasks_by_column(
                    &mut scratch.bilinear_tasks,
                    &mut scratch.bilinear_sorted,
                    &mut scratch.col_counts,
                    grid.lon_count,
                );
                let mut pos = 0;
                while pos < ordered.len() {
                    let west_x = ordered[pos].west_x as usize;
                    let mut end = pos + 1;
                    while end < ordered.len() && ordered[end].west_x as usize == west_x {
                        end += 1;
                    }
                    let bucket = &ordered[pos..end];
                    let Some(tile) = terrain.cached_tile(grid_idx) else {
                        pos = end;
                        continue;
                    };
                    if let Err(err) = cache.column(tile, grid, west_x) {
                        if let Some(min_idx) = bucket.iter().map(|t| t.sample_idx as usize).min() {
                            record_err(min_idx, err);
                        }
                        pos = end;
                        continue;
                    }
                    let mut need_east_min_idx: Option<(usize, usize)> = None;
                    if let Some(col_west) = cache
                        .tiles
                        .get(&(grid.lat_index, grid.lon_index))
                        .and_then(|cols| cols[west_x].as_deref())
                    {
                        for &task in bucket {
                            let east_x = task.east_x as usize;
                            if task.fx == 0.0 || east_x == west_x {
                                continue;
                            }
                            let west_null = (task.fy != 0.0
                                && col_west[task.south_y as usize] == TERRAIN_STORE_NULL_POSTING)
                                || col_west[task.north_y as usize] == TERRAIN_STORE_NULL_POSTING;
                            if !west_null {
                                let sidx = task.sample_idx as usize;
                                match need_east_min_idx {
                                    None => need_east_min_idx = Some((east_x, sidx)),
                                    Some((ex, min_i)) => {
                                        if sidx < min_i {
                                            need_east_min_idx = Some((ex, sidx));
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut east_col_ready: Option<usize> = None;
                    if let Some((east_x, min_idx)) = need_east_min_idx {
                        if let Err(err) = cache.column(tile, grid, east_x) {
                            record_err(min_idx, err);
                        } else {
                            east_col_ready = Some(east_x);
                        }
                    }

                    if let Some(cols) = cache.tiles.get(&(grid.lat_index, grid.lon_index)) {
                        if let Some(col_west) = cols[west_x].as_deref() {
                            let col_east = east_col_ready.and_then(|ex| cols[ex].as_deref());
                            for &task in bucket {
                                let east_x = task.east_x as usize;
                                let east_slice = if task.fx == 0.0 {
                                    None
                                } else if east_x == west_x {
                                    Some(col_west)
                                } else if east_col_ready == Some(east_x) {
                                    col_east
                                } else {
                                    continue;
                                };
                                scratch.heights[task.sample_idx as usize] =
                                    match eval_bilinear_i16(col_west, east_slice, task) {
                                        Some(h) => SampleHeight::Known(h),
                                        None => SampleHeight::Void,
                                    };
                            }
                        }
                    }
                    pos = end;
                }
            }
            DtedInterpolation::NearestPosting => {
                let indices = &scratch.tile_buckets[slot];
                scratch.nearest_tasks.clear();
                scratch.nearest_tasks.reserve(indices.len());
                for &idx in indices {
                    let coord = coords[idx as usize];
                    match prepared.nearest_kernel(coord.lon_deg, coord.lat_deg) {
                        Ok((lon_idx, lat_idx)) => scratch.nearest_tasks.push(NearestTask {
                            sample_idx: idx,
                            lon_idx: lon_idx as u32,
                            lat_idx: lat_idx as u32,
                        }),
                        Err(error) => record_err(
                            idx as usize,
                            Error::TerrainTile {
                                lat_index: grid.lat_index,
                                lon_index: grid.lon_index,
                                error: Box::new(error),
                            },
                        ),
                    }
                }
                let ordered = sort_nearest_tasks_by_column(
                    &mut scratch.nearest_tasks,
                    &mut scratch.nearest_sorted,
                    &mut scratch.col_counts,
                    grid.lon_count,
                );
                let mut pos = 0;
                while pos < ordered.len() {
                    let lon_idx = ordered[pos].lon_idx as usize;
                    let mut end = pos + 1;
                    while end < ordered.len() && ordered[end].lon_idx as usize == lon_idx {
                        end += 1;
                    }
                    let bucket = &ordered[pos..end];
                    let Some(tile) = terrain.cached_tile(grid_idx) else {
                        pos = end;
                        continue;
                    };
                    if let Err(err) = cache.column(tile, grid, lon_idx) {
                        if let Some(min_idx) = bucket.iter().map(|t| t.sample_idx as usize).min() {
                            record_err(min_idx, err);
                        }
                        pos = end;
                        continue;
                    }
                    let mut edge_voids: SmallVec<[NearestTask; 8]> = SmallVec::new();
                    if let Some(col) = cache
                        .tiles
                        .get(&(grid.lat_index, grid.lon_index))
                        .and_then(|cols| cols[lon_idx].as_deref())
                    {
                        for &task in bucket {
                            let lat_idx = task.lat_idx as usize;
                            let val = col[lat_idx];
                            if val != TERRAIN_STORE_NULL_POSTING {
                                scratch.heights[task.sample_idx as usize] =
                                    SampleHeight::Known(f64::from(val));
                            } else {
                                let on_posting_edge = lon_idx == 0
                                    || lon_idx + 1 == grid.lon_count
                                    || lat_idx == 0
                                    || lat_idx + 1 == grid.lat_count;
                                if on_posting_edge {
                                    edge_voids.push(task);
                                } else {
                                    scratch.heights[task.sample_idx as usize] = SampleHeight::Void;
                                }
                            }
                        }
                    }
                    for task in edge_voids {
                        scratch.heights[task.sample_idx as usize] =
                            match nearest_dted_from_edge_neighbours(
                                terrain,
                                cache,
                                grid,
                                task.lon_idx as usize,
                                task.lat_idx as usize,
                            ) {
                                Some(v) => SampleHeight::Known(v),
                                None => SampleHeight::Void,
                            };
                    }
                    pos = end;
                }
            }
        }
    }

    match earliest_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

fn compute_with_dted(
    terrain: &mut DtedTerrain,
    station: HorizonStation,
    options: &HorizonMaskOptions<'_>,
) -> Result<HorizonMask, HorizonMaskError> {
    let mut cache = DtedColumnCache::new();
    let (plan, observer_itrf) =
        build_plan(
            station,
            options,
            |lon_deg, lat_deg| match lookup_dted_candidates(
                terrain,
                &mut cache,
                lon_deg,
                lat_deg,
                options.interpolation,
            ) {
                Ok(CandidateLookup::Known(h)) => Ok(h),
                Ok(CandidateLookup::Void(void)) => Err(
                    HorizonMaskError::StationElevationUnavailable(Error::UnknownTerrainElevation {
                        lat_index: void.lat_index,
                        lon_index: void.lon_index,
                        latitude_posting: void.latitude_posting,
                        longitude_posting: void.longitude_posting,
                    }),
                ),
                Ok(CandidateLookup::MissingTile(lat_index, lon_index)) => Err(
                    HorizonMaskError::StationElevationUnavailable(Error::MissingTerrainTile {
                        lat_index,
                        lon_index,
                    }),
                ),
                Err(err) => Err(HorizonMaskError::Terrain(err)),
            },
        )?;

    let range_count = plan.ranges.len();
    let bins_per_chunk = (CHUNK_TARGET_SAMPLES / range_count)
        .max(1)
        .min(plan.sector_count);
    #[cfg(not(feature = "parallel"))]
    let mut coords = Vec::new();
    let mut scratch = HeightScratch::new();
    let mut chunk_results = Vec::new();

    let mut bin_start = 0;
    while bin_start < plan.sector_count {
        let bin_end = (bin_start + bins_per_chunk).min(plan.sector_count);
        let n_bins = bin_end - bin_start;
        let mut accums = vec![SectorAccum::new(); n_bins];
        let range_block = (CHUNK_TARGET_SAMPLES / n_bins).max(1);
        let mut chunk_err: Option<IndexedError> = None;

        let mut range_start = 0;
        while range_start < range_count {
            let range_end = (range_start + range_block).min(range_count);
            let n_ranges = range_end - range_start;

            #[cfg(feature = "parallel")]
            let coords: Vec<SampleCoord> = {
                let obs = plan.observer_ecef;
                (bin_start..bin_end)
                    .into_par_iter()
                    .flat_map_iter(|bin| {
                        let dir = plan.azimuths[bin].dir_ecef;
                        plan.ranges[range_start..range_end]
                            .iter()
                            .map(move |&range_m| sample_coord(obs, dir, range_m))
                    })
                    .collect()
            };

            #[cfg(not(feature = "parallel"))]
            fill_sample_coords(
                &plan,
                bin_start,
                bin_end,
                range_start,
                range_end,
                &mut coords,
            );

            let terrain_err = fill_heights_dted(
                terrain,
                &mut cache,
                &coords,
                plan.interpolation,
                &mut scratch,
            )
            .err()
            .map(|(idx, err)| IndexedError {
                bin: bin_start + idx / n_ranges,
                range_idx: range_start + idx % n_ranges,
                error: HorizonMaskError::Terrain(err),
            });
            let reduce_err = reduce_chunk(
                &plan,
                bin_start,
                range_start,
                range_end,
                &coords,
                &scratch.heights,
                &mut accums,
            );
            if let Some(err) = IndexedError::earlier(terrain_err, reduce_err) {
                chunk_err = Some(err);
                break;
            }
            range_start = range_end;
        }

        match chunk_err {
            Some(err) => {
                chunk_results.push(Err(err));
                // In serial chunk order, an error in an earlier chunk always
                // precedes any error in later chunks.
                break;
            }
            None => chunk_results.push(Ok(accums)),
        }
        bin_start = bin_end;
    }

    finalize_mask(plan, observer_itrf, options, chunk_results)
}

fn finalize_mask(
    plan: ValidatedPlan<'_>,
    observer_itrf: ItrfPositionM,
    options: &HorizonMaskOptions<'_>,
    chunk_results: Vec<Result<Vec<SectorAccum>, IndexedError>>,
) -> Result<HorizonMask, HorizonMaskError> {
    let mut earliest_err: Option<IndexedError> = None;
    let mut all_accums = Vec::with_capacity(plan.sector_count);
    for result in chunk_results {
        match result {
            Ok(chunk) => {
                if earliest_err.is_none() {
                    all_accums.extend(chunk);
                }
            }
            Err(err) => {
                earliest_err = IndexedError::earlier(earliest_err, Some(err));
            }
        }
    }
    if let Some(err) = earliest_err {
        return Err(err.error);
    }

    let sectors = plan
        .azimuths
        .iter()
        .zip(all_accums)
        .map(|(ray, accum)| HorizonSector {
            azimuth_rad: ray.azimuth_rad,
            azimuth_deg: ray.azimuth_deg,
            status: accum.into_status(),
        })
        .collect();

    Ok(HorizonMask {
        observer_ecef_m: observer_itrf,
        observer_geodetic: plan.observer_geo,
        enu_rotation: plan.enu_rotation,
        azimuth_step_deg: options.azimuth_step_deg,
        min_range_m: options.min_range_m,
        max_range_m: options.max_range_m,
        range_step_m: options.range_step_m,
        antenna_height_m: options.antenna_height_m,
        sectors,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::geoid::{GeoidGridSpec, PROJ_GTX_NODATA};

    #[test]
    fn reduce_chunk_matches_unpruned_when_geoid_has_hole_under_prunable_samples() {
        // 21 x 21 regional grid over [36.0, 37.0] x [-107.0, -106.0] at 0.05 deg
        // with valid -35.0 m everywhere except one PROJ -88.8888 no-data node
        // at (36.50 N, -106.40 E) (~8.9 km east, affecting [-106.45, -106.35]
        // i.e. r >= 4.5 km while r = 500 m..4 km stays clear).
        let n_lat = 21usize;
        let n_lon = 21usize;
        let sentinel = f64::from(PROJ_GTX_NODATA);
        let mut values = vec![-35.0_f64; n_lat * n_lon];
        // row 10 -> lat 36.50, col 12 -> lon -106.40
        values[10 * n_lon + 12] = sentinel;
        let spec = GeoidGridSpec::new(36.0, -107.0, 0.05, 0.05, n_lat, n_lon);
        let grid = GeoidGrid::from_samples(&spec, &values, Some(sentinel)).unwrap();

        let station = HorizonStation::Geodetic(
            Wgs84Geodetic::new(36.5_f64.to_radians(), (-106.5_f64).to_radians(), 600.0).unwrap(),
        );
        for coverage in [
            HorizonCoveragePolicy::RequireComplete,
            HorizonCoveragePolicy::AllowPartial,
        ] {
            let opts = HorizonMaskOptions {
                azimuth_step_deg: 90.0,
                min_range_m: 500.0,
                max_range_m: 6_000.0,
                range_step_m: 500.0,
                earth_model: HorizonEarthModel::Wgs84GeoidGrid(&grid),
                coverage,
                ..HorizonMaskOptions::default()
            };

            let (plan, _) = build_plan(station, &opts, |_, _| unreachable!()).unwrap();
            let n_ranges = plan.ranges.len();
            let mut coords = Vec::new();
            // Sector 1 is East (90 deg).
            fill_sample_coords(&plan, 1, 2, 0, n_ranges, &mut coords);

            // Tall nearby ridge at r=500 m (index 0, h=2500 m -> ~+75 deg),
            // low terrain at r >= 1000 m (h=100 m -> negative elevation).
            let mut heights = vec![SampleHeight::Known(100.0); n_ranges];
            heights[0] = SampleHeight::Known(2500.0);

            // Confirm the geometry genuinely would prune the distant sample
            // if bounds were not suppressed by the no-data posting.
            let mut probe = vec![SectorAccum::new()];
            assert!(reduce_chunk_inner(
                &plan,
                1,
                0,
                1,
                &coords[..1],
                &heights[..1],
                &mut probe,
                false
            )
            .is_none());
            assert!(
                can_prune_sample(
                    &probe[0],
                    100.0,
                    coords[n_ranges - 1].h_pt,
                    plan.ranges[n_ranges - 1],
                    plan.observer_geo.height_m,
                    -35.0,
                    0.0,
                ),
                "test geometry must trigger pruning if bounds were erroneously returned"
            );

            let mut acc_pruned = vec![SectorAccum::new()];
            let err_pruned = reduce_chunk_inner(
                &plan,
                1,
                0,
                n_ranges,
                &coords,
                &heights,
                &mut acc_pruned,
                true,
            );
            let mut acc_unpruned = vec![SectorAccum::new()];
            let err_unpruned = reduce_chunk_inner(
                &plan,
                1,
                0,
                n_ranges,
                &coords,
                &heights,
                &mut acc_unpruned,
                false,
            );

            match coverage {
                HorizonCoveragePolicy::RequireComplete => {
                    let e_p = err_pruned.expect("pruned path must report GeoidNoData");
                    let e_u = err_unpruned.expect("unpruned path must report GeoidNoData");
                    assert_eq!(e_p.bin, e_u.bin);
                    assert_eq!(e_p.range_idx, e_u.range_idx);
                    assert_eq!(e_p.error, e_u.error);
                    assert!(matches!(
                        e_p.error,
                        HorizonMaskError::GeoidNoData { azimuth_deg, .. } if azimuth_deg == 90.0
                    ));
                }
                HorizonCoveragePolicy::AllowPartial => {
                    assert!(err_pruned.is_none());
                    assert!(err_unpruned.is_none());
                    assert_eq!(
                        acc_pruned[0].into_status(),
                        HorizonSectorStatus::Unknown(UnknownHorizonReason::GeoidNoData)
                    );
                    assert_eq!(acc_pruned[0].into_status(), acc_unpruned[0].into_status());
                }
            }
        }
    }
}
