//! Geoid undulation (geoid height) lookup with bilinear interpolation.
//!
//! The geoid undulation `N` is the height of the geoid (mean sea level
//! equipotential surface) above the WGS84 reference ellipsoid, in metres.
//! GNSS positioning yields the ellipsoidal height `h`; the orthometric height
//! `H` (height above mean sea level) is
//!
//! ```text
//! H = h - N
//! ```
//!
//! A geoid model is published as a regular latitude/longitude grid of `N`
//! samples (EGM96, EGM2008, and the national models all ship this way). This
//! module provides:
//!
//! - [`GeoidGrid`], a regular grid of undulation samples with bilinear
//!   interpolation ([`GeoidGrid::undulation_rad`] / [`GeoidGrid::undulation_deg`]);
//! - [`GeoidGrid::from_text`], a data-loading hook that parses a simple,
//!   documented grid text format so a caller can supply a full EGM grid;
//! - [`GeoidGrid::from_egm96_dac`], a loader for the authoritative NGA EGM96
//!   15-arcminute binary grid (`WW15MGH.DAC`) for decimetre-class datum work;
//! - [`GeoidGrid::from_proj_egm96_gtx`], a loader for PROJ's public EGM96
//!   15-arcminute GTX grid, paired with [`GeoidGrid::undulation_proj_rad`] and
//!   an explicit [`ProjVgridshiftArithmetic`] recipe for PROJ 9.3.0
//!   vertical-grid interpolation;
//! - [`GeoidGrid::from_egm2008_raster`], a loader for the NGA EGM2008
//!   row-framed `REAL*4` raster grids at 2.5-arcminute and 1-arcminute spacing;
//! - [`geoid_undulation`], a zero-setup lookup against an embedded genuine EGM96
//!   1-degree global grid ([`egm96_grid`]), plus the [`orthometric_height_m`] /
//!   [`ellipsoidal_height_m`] height conversion helpers;
//! - [`coarse_geoid_undulation`], the same against a small coarse built-in
//!   global grid.
//!
//! ## Choosing a grid
//!
//! Three accuracy tiers are available, in increasing fidelity:
//!
//! 1. [`coarse_geoid_undulation`] - the coarse 30-degree built-in. It has the
//!    large-scale character of the geoid (the Indian Ocean low, the North
//!    Atlantic / New Guinea highs, the polar offsets) and is fine for tests and
//!    sanity checks, but its error against the 1-degree grid is 20 m RMS and up
//!    to 78 m.
//! 2. [`geoid_undulation`] or [`egm96_undulation`] - an embedded GENUINE EGM96 1-degree global grid,
//!    decimated from the official NGA 15-arcminute model. Its bilinear lookup
//!    agrees with the full 15-arcminute EGM96 grid to ~0.4 m RMS (95th
//!    percentile ~0.7 m; up to a few metres over the steepest geoid gradients).
//!    This is the recommended zero-setup default for metre-class datum work.
//! 3. [`GeoidGrid::from_egm96_dac`] with the official `WW15MGH.DAC` file (a
//!    ~2 MB download, not vendored here) - the full 15-arcminute resolution. Its
//!    bilinear lookup tracks the geoid to roughly decimetre RMS, but the
//!    worst-case bilinear interpolation error can still exceed 1 m over the
//!    steepest geoid gradients (see
//!    <https://geographiclib.sourceforge.io/html/geoid.html> for the egm96-15
//!    error envelope), so this path supports decimetre-class typical datum work
//!    rather than guaranteed sub-metre accuracy everywhere. Embedding the full
//!    grid is impractical (the 15-arcminute grid is ~1 M samples and EGM2008
//!    1-minute is ~2.3 GB), so the high-resolution path loads the file at
//!    runtime.
//!
//! Every grid interpolates with PROJ 9.3.0's vertical-grid shift
//! (`vgridshift`) indexing and blend order, rounding each multiplication and
//! addition separately as a PROJ build with `-ffp-contract=off` does. The
//! zero-setup lookups and [`GeoidGrid::undulation_rad`] clamp a latitude
//! beyond the grid to its edge. [`GeoidGrid::undulation_proj_rad`] returns an
//! error there instead, and lets the caller select whether the multiply-add
//! steps are fused or separately rounded, because PROJ's C++ source does not
//! prescribe floating-point contraction. Load the public `egm96_15.gtx` with
//! [`GeoidGrid::from_proj_egm96_gtx`] to keep PROJ's binary32 GTX samples.
//!
//! A caller with any other vendor grid can lower it to [`GeoidGrid::from_text`]
//! or build a [`GeoidGrid`] via [`GeoidGrid::new`] or [`GeoidGrid::from_samples`]
//! and call [`GeoidGrid::undulation_rad`] or [`GeoidGrid::undulation_checked_rad`]
//! directly.
//!
//! ## National agency formats and prescribed interpolation
//!
//! [`GeoidGrid`] also reads standard national-agency grid formats directly from
//! in-memory byte slices without performing I/O:
//!
//! - **PROJ / NOAA `.gtx`** ([`GeoidGrid::from_proj_gtx`],
//!   [`GeoidGrid::from_proj_gtx_with_unit`]): big-endian binary32 grids with
//!   `-88.8888` no-data detection; PROJ prescribes bilinear interpolation
//!   ([`GeoidInterpolation::Bilinear`] / [`GeoidInterpolation::BilinearProjFused`]).
//! - **NOAA NGS binary `.bin`** ([`GeoidGrid::from_ngs_bin`],
//!   [`GeoidGrid::from_ngs_bin_with_reference`]): GEOID18 / GEOID12B grids in
//!   little-endian (`Format_pc`) or big-endian (`Format_unix`) byte order,
//!   detected strictly from `ikind == 1`, with `±999.0` no-data detection.
//!   NOAA's `INTG` v3.4 program evaluates GEOID18 and GEOID12B `.bin` files
//!   with `6x6`/`4x4` Forsberg natural bicubic splines and bilinear border
//!   fallback ([`GeoidGrid::undulation_ngs_intg_deg`]), whereas NOAA Technical
//!   Memorandum NOS NGS 84 prescribes nine-point (`3x3`) biquadratic
//!   interpolation ([`GeoidGrid::undulation_biquadratic_deg`]) for NADCON5,
//!   VERTCON3, GEOCON, and NAPGD2022 / OGC GGXF grids.
//! - **ISG 2.0 text `.isg`** ([`GeoidGrid::from_isg`]): both `N-to-S` and
//!   `S-to-N` row orders (and `W-to-E` / `E-to-W` columns), both `dms` and
//!   `deg` coordinate units, both `meters` and international `feet` undulation
//!   units, header-declared `nodata` sentinels, and automatic datum metadata
//!   extraction (`ref frame`, `height datum`, `ref ellipsoid`, `EPSG code`).
//!   ISG 2.0 does not mandate a single interpolation kernel; select the method
//!   prescribed by the publishing agency.
//! - **OGC GGXF (OGC 22-051r1)**: not parsed here without new dependencies.
//!   Binary `.ggxf` files (such as NOAA GEOID2022) are NetCDF-4 / HDF5
//!   containers requiring HDF5 v2 superblock/group/attribute/chunked-dataset
//!   decoding and zlib/deflate decompression, while the text form requires a
//!   YAML 1.2 parser (anchors, aliases, block scalars), WKT2 CRS parsing, and
//!   external grid-data loading.
//!
//! ## Reference frames and no-data cells
//!
//! Every [`GeoidGrid`] carries a [`GeoidReference`] recording its ellipsoidal
//! reference frame and vertical datum (for example, GEOID18 refers to
//! `NAD 83(2011)`, not `WGS 84` or `ITRF2020`). The frame-checked converters
//! ([`GeoidGrid::orthometric_height_checked_deg`],
//! [`GeoidGrid::ellipsoidal_height_checked_deg`], and their radian and
//! `_or_gap_` siblings) refuse a mismatched or unspecified grid frame with
//! [`GeoidLookupError::ReferenceFrameMismatch`] or
//! [`GeoidLookupError::UnspecifiedGridFrame`].
//!
//! Any lookup whose interpolation stencil contains a no-data node never
//! computes a height from the sentinel value: checked lookups return
//! [`GeoidLookupError::NoData`], `_or_gap_` lookups return `Ok(None)`,
//! [`GeoidGrid::undulation_proj_rad`] returns
//! [`ProjVgridshiftError::CoordinateOutsideGrid`], and the infallible
//! `undulation_*` methods return `NaN`.

mod datum;
mod formats;
mod interpolation;
#[cfg(test)]
mod regional_tests;

use std::sync::OnceLock;

pub use datum::{
    GeoidGridSpec, GeoidInterpolation, GeoidLengthUnit, GeoidLookupError, GeoidReference,
    GeoidReferenceFrame, GridRegistration, GridRowOrder, VerticalDatum,
};
pub use formats::{NGS_BIN_NODATA, NGS_BIN_NODATA_NEG, PROJ_GTX_NODATA};

/// Why a geoid grid could not be constructed or parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeoidError {
    /// A grid dimension was zero, or the value count did not equal `n_lat * n_lon`.
    InvalidDimensions {
        /// What was expected.
        expected: usize,
        /// What was supplied.
        found: usize,
    },
    /// A grid spacing or origin was non-finite or non-positive.
    InvalidSpacing {
        /// The offending field.
        field: &'static str,
    },
    /// A grid sample value was non-finite.
    NonFiniteValue {
        /// Row-major index of the offending sample.
        index: usize,
    },
    /// The grid text could not be parsed.
    Parse {
        /// A human-readable reason.
        reason: String,
    },
}

impl core::fmt::Display for GeoidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions { expected, found } => {
                write!(
                    f,
                    "geoid grid expected {expected} samples but found {found}"
                )
            }
            Self::InvalidSpacing { field } => {
                write!(f, "geoid grid {field} must be finite and positive")
            }
            Self::NonFiniteValue { index } => {
                write!(f, "geoid grid sample {index} is not finite")
            }
            Self::Parse { reason } => write!(f, "geoid grid parse error: {reason}"),
        }
    }
}

impl std::error::Error for GeoidError {}

/// Why PROJ vertical-grid interpolation could not evaluate a coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjVgridshiftError {
    /// A lookup coordinate was not finite.
    NonFiniteCoordinate {
        /// The offending coordinate.
        field: &'static str,
    },
    /// A lookup coordinate was outside the grid extent.
    CoordinateOutsideGrid {
        /// The offending coordinate.
        field: &'static str,
    },
}

impl core::fmt::Display for ProjVgridshiftError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFiniteCoordinate { field } => {
                write!(f, "PROJ vertical-grid {field} coordinate is not finite")
            }
            Self::CoordinateOutsideGrid { field } => {
                write!(
                    f,
                    "PROJ vertical-grid {field} coordinate is outside the grid"
                )
            }
        }
    }
}

impl std::error::Error for ProjVgridshiftError {}

/// Floating-point evaluation recipe for PROJ vertical-grid interpolation.
///
/// PROJ 9.3.0 expresses its final three accumulation steps as ordinary C++
/// multiply/add statements and does not set a contraction policy. Consequently,
/// conforming builds can differ by one ULP depending on compiler, target, and
/// build flags. Selecting the recipe explicitly makes the requested behavior
/// reproducible instead of guessing from the Rust compilation target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjVgridshiftArithmetic {
    /// Round the multiplication and addition separately.
    ///
    /// This matches PROJ builds where floating-point contraction is disabled,
    /// such as PROJ 9.3.0 built for AArch64 by GCC 16.2.1 with
    /// `-ffp-contract=off`.
    SeparateMultiplyAdd,
    /// Round the southwest product, then evaluate each of the three following
    /// accumulations as a fused multiply-add with one rounding.
    ///
    /// This matches PROJ builds that contract a multiplication and an addition
    /// only within one expression, such as PROJ 9.3.0 built for AArch64 by
    /// GCC 16.2.1 with `-ffp-contract=on`. Contraction across statements, as
    /// with GCC's `-ffp-contract=fast`, can instead round the southeast product
    /// and fuse the southwest one, which neither recipe reproduces.
    FusedMultiplyAdd,
}

/// Supported NGA EGM2008 interpolation-raster spacings.
///
/// The official rasters store `REAL*4` geoid undulation samples in Fortran
/// sequential records. Rows run north-to-south, columns run west-to-east from
/// longitude `0` degrees east, and there is no duplicate `360` degree column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Egm2008GridSpacing {
    /// The 1-arcminute EGM2008 grid, `10801 x 21600` nodes.
    OneMinute,
    /// The 2.5-arcminute EGM2008 grid, `4321 x 8640` nodes.
    TwoPointFiveMinute,
}

impl Egm2008GridSpacing {
    /// Grid spacing in arcminutes.
    pub fn arc_minutes(self) -> f64 {
        match self {
            Self::OneMinute => 1.0,
            Self::TwoPointFiveMinute => 2.5,
        }
    }

    /// Grid spacing in degrees.
    pub fn degrees(self) -> f64 {
        self.arc_minutes() / 60.0
    }

    /// Official global row and column counts for this spacing.
    pub fn global_dimensions(self) -> (usize, usize) {
        match self {
            Self::OneMinute => (EGM2008_1_MIN_N_LAT, EGM2008_1_MIN_N_LON),
            Self::TwoPointFiveMinute => (EGM2008_2P5_MIN_N_LAT, EGM2008_2P5_MIN_N_LON),
        }
    }
}

/// A full or cropped EGM2008 row-framed raster window.
///
/// The window describes the bytes passed to
/// [`GeoidGrid::from_egm2008_raster_window`]. The byte stream contains one
/// Fortran sequential record per latitude row, ordered north-to-south, with
/// `n_lon` `REAL*4` samples per row. The resulting [`GeoidGrid`] stores rows
/// latitude-ascending and uses the same bilinear interpolation path as every
/// other geoid grid in this module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Egm2008RasterWindow {
    spacing: Egm2008GridSpacing,
    lat_min_deg: f64,
    lon_min_deg: f64,
    n_lat: usize,
    n_lon: usize,
}

impl Egm2008RasterWindow {
    /// Build a window descriptor for EGM2008 row-framed raster bytes.
    ///
    /// `lat_min_deg` and `lon_min_deg` are the southwest node of the resulting
    /// grid in degrees. `n_lat` and `n_lon` are the node counts in the supplied
    /// byte stream. Returns [`GeoidError`] if a dimension is zero, an origin is
    /// not finite, the latitude span falls outside `[-90, 90]`, or the longitude
    /// span exceeds a full global revolution.
    pub fn new(
        spacing: Egm2008GridSpacing,
        lat_min_deg: f64,
        lon_min_deg: f64,
        n_lat: usize,
        n_lon: usize,
    ) -> Result<Self, GeoidError> {
        if n_lat == 0 || n_lon == 0 {
            return Err(GeoidError::InvalidDimensions {
                expected: 1,
                found: 0,
            });
        }
        if !lat_min_deg.is_finite() {
            return Err(GeoidError::InvalidSpacing { field: "lat_min" });
        }
        if !lon_min_deg.is_finite() {
            return Err(GeoidError::InvalidSpacing { field: "lon_min" });
        }
        let d = spacing.degrees();
        let lat_max_deg = lat_min_deg + (n_lat as f64 - 1.0) * d;
        if lat_min_deg < -90.0 - 1.0e-12 || lat_max_deg > 90.0 + 1.0e-12 {
            return Err(GeoidError::Parse {
                reason: format!(
                    "EGM2008 latitude window [{lat_min_deg}, {lat_max_deg}] exceeds [-90, 90]"
                ),
            });
        }
        let lon_span_deg = n_lon as f64 * d;
        if lon_span_deg > 360.0 + 1.0e-12 {
            return Err(GeoidError::Parse {
                reason: format!("EGM2008 longitude span {lon_span_deg} exceeds 360 degrees"),
            });
        }
        Ok(Self {
            spacing,
            lat_min_deg,
            lon_min_deg,
            n_lat,
            n_lon,
        })
    }

    /// Build the official full-global EGM2008 window for a spacing.
    pub fn global(spacing: Egm2008GridSpacing) -> Self {
        let (n_lat, n_lon) = spacing.global_dimensions();
        Self::new(spacing, -90.0, 0.0, n_lat, n_lon)
            .expect("EGM2008 global raster dimensions are valid")
    }

    /// Raster spacing for this window.
    pub fn spacing(self) -> Egm2008GridSpacing {
        self.spacing
    }

    /// Southwest latitude of this window in degrees.
    pub fn lat_min_deg(self) -> f64 {
        self.lat_min_deg
    }

    /// Western longitude of this window in degrees.
    pub fn lon_min_deg(self) -> f64 {
        self.lon_min_deg
    }

    /// Latitude node count in this window.
    pub fn n_lat(self) -> usize {
        self.n_lat
    }

    /// Longitude node count in this window.
    pub fn n_lon(self) -> usize {
        self.n_lon
    }
}

/// A regular latitude/longitude grid of geoid undulation samples (metres) with
/// bilinear interpolation.
///
/// Samples are stored row-major with latitude ascending (outer) and longitude
/// ascending (inner): `values_m[i * n_lon + j]` is the undulation at latitude
/// `lat_min_deg + i * dlat_deg` and longitude `lon_min_deg + j * dlon_deg`.
///
/// Latitude inputs are clamped to the grid's latitude span. A grid spanning a
/// full 360 degrees of longitude wraps longitude across the antimeridian. A
/// regional grid evaluates a longitude within its extent, including one turn
/// east or west of it, and a longitude two or more turns from it that PROJ's
/// `adjlon` reduces into it. It normalizes any other longitude to
/// `[-180, 180)` and clamps it to the grid's western or eastern edge, with a
/// western edge at or beyond 180 degrees taken one turn further west, so a
/// normalized longitude east of such a grid clamps to its eastern edge.
/// [`GeoidGrid::undulation_rad`] describes these cases.
///
/// Every grid interpolates as PROJ 9.3.0's vertical-grid shift does: the grid
/// extent and reciprocal spacing are taken in radians, cells are indexed from
/// the southwest node, and the four corner terms are accumulated in southwest,
/// southeast, northwest, northeast order with each multiplication and addition
/// rounded separately.
#[derive(Debug, Clone)]
pub struct GeoidGrid {
    lat_min_deg: f64,
    lon_min_deg: f64,
    dlat_deg: f64,
    dlon_deg: f64,
    n_lat: usize,
    n_lon: usize,
    values_m: Vec<f64>,
    nodata_mask: Option<Vec<bool>>,
    registration: GridRegistration,
    reference: GeoidReference,
    proj_extent: ProjExtent,
}

impl PartialEq for GeoidGrid {
    fn eq(&self, other: &Self) -> bool {
        self.lat_min_deg == other.lat_min_deg
            && self.lon_min_deg == other.lon_min_deg
            && self.dlat_deg == other.dlat_deg
            && self.dlon_deg == other.dlon_deg
            && self.n_lat == other.n_lat
            && self.n_lon == other.n_lon
            && self.values_m == other.values_m
            && self.nodata_mask == other.nodata_mask
            && self.registration == other.registration
            && self.reference == other.reference
    }
}

impl GeoidGrid {
    /// Build a geoid grid from its origin, spacing, dimensions, and row-major
    /// samples (metres).
    ///
    /// Returns [`GeoidError`] when a dimension is zero, the sample count does not
    /// equal `n_lat * n_lon` (reported as `usize::MAX` where the product is
    /// larger), a spacing/origin is non-finite or a spacing is
    /// non-positive, or a sample is non-finite.
    pub fn new(
        lat_min_deg: f64,
        lon_min_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        n_lat: usize,
        n_lon: usize,
        values_m: Vec<f64>,
    ) -> Result<Self, GeoidError> {
        if n_lat == 0 || n_lon == 0 {
            return Err(GeoidError::InvalidDimensions {
                expected: 1,
                found: 0,
            });
        }
        // No list holds `usize::MAX` samples, so a product beyond it matches none.
        let expected = n_lat.saturating_mul(n_lon);
        if values_m.len() != expected {
            return Err(GeoidError::InvalidDimensions {
                expected,
                found: values_m.len(),
            });
        }
        if !lat_min_deg.is_finite() {
            return Err(GeoidError::InvalidSpacing { field: "lat_min" });
        }
        if !lon_min_deg.is_finite() {
            return Err(GeoidError::InvalidSpacing { field: "lon_min" });
        }
        if !dlat_deg.is_finite() || dlat_deg <= 0.0 {
            return Err(GeoidError::InvalidSpacing { field: "dlat" });
        }
        if !dlon_deg.is_finite() || dlon_deg <= 0.0 {
            return Err(GeoidError::InvalidSpacing { field: "dlon" });
        }
        for (index, value) in values_m.iter().enumerate() {
            if !value.is_finite() {
                return Err(GeoidError::NonFiniteValue { index });
            }
        }
        let proj_extent = compute_proj_extent(
            lat_min_deg,
            lon_min_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            GridRegistration::NodeCentered,
        );
        Ok(Self {
            lat_min_deg,
            lon_min_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            values_m,
            nodata_mask: None,
            registration: GridRegistration::NodeCentered,
            reference: GeoidReference::unspecified(),
            proj_extent,
        })
    }

    /// Parse a geoid grid from a simple, documented text format (the data-loading
    /// hook for full EGM grids).
    ///
    /// The format is whitespace-delimited with `#` line comments. The first
    /// non-comment token sequence is a six-field header:
    ///
    /// ```text
    /// lat_min lon_min dlat dlon n_lat n_lon
    /// ```
    ///
    /// followed by exactly `n_lat * n_lon` undulation samples in metres, in
    /// row-major order (latitude ascending outer, longitude ascending inner).
    /// All angles are in degrees. This is deliberately a minimal, line-oriented
    /// format; a caller converting a vendor grid (EGM `.gri`/`.ndp`, a GeoTIFF,
    /// etc.) lowers it to this shape or builds a [`GeoidGrid`] via [`new`].
    ///
    /// [`new`]: GeoidGrid::new
    pub fn from_text(text: &str) -> Result<Self, GeoidError> {
        let mut tokens = text
            .lines()
            .map(|line| line.split('#').next().unwrap_or(""))
            .flat_map(str::split_whitespace);

        let mut next_field = |field: &'static str| -> Result<f64, GeoidError> {
            let token = tokens.next().ok_or_else(|| GeoidError::Parse {
                reason: format!("missing header field {field}"),
            })?;
            token.parse::<f64>().map_err(|_| GeoidError::Parse {
                reason: format!("header field {field} is not a number: {token:?}"),
            })
        };

        let lat_min_deg = next_field("lat_min")?;
        let lon_min_deg = next_field("lon_min")?;
        let dlat_deg = next_field("dlat")?;
        let dlon_deg = next_field("dlon")?;
        let n_lat = parse_count(next_field("n_lat")?, "n_lat")?;
        let n_lon = parse_count(next_field("n_lon")?, "n_lon")?;

        let expected = n_lat.checked_mul(n_lon).ok_or_else(|| GeoidError::Parse {
            reason: "n_lat * n_lon overflows".to_string(),
        })?;
        let cap = expected.min(text.len().saturating_add(1) / 2);
        let mut values_m = Vec::with_capacity(cap);
        for token in tokens {
            let value = token.parse::<f64>().map_err(|_| GeoidError::Parse {
                reason: format!("sample is not a number: {token:?}"),
            })?;
            values_m.push(value);
        }

        Self::new(
            lat_min_deg,
            lon_min_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            values_m,
        )
    }

    /// Parse the authoritative NGA EGM96 15-arcminute binary geoid grid
    /// (`WW15MGH.DAC`) for decimetre-class datum work.
    ///
    /// This is the highest-resolution path in the module. Its bilinear lookup
    /// tracks the geoid to roughly decimetre RMS, but the worst-case bilinear
    /// interpolation error can still exceed 1 m over the steepest geoid
    /// gradients, so it does not guarantee sub-metre accuracy everywhere.
    ///
    /// The file is a headerless block of `721 * 1440` big-endian `INTEGER*2`
    /// samples in centimetres, arranged north-to-south by record (record 1 at
    /// latitude `+90`, last record at `-90`, in `0.25`-degree steps) and, within
    /// each record, west-to-east by longitude from `0` to `359.75` degrees in
    /// `0.25`-degree steps. Each sample is divided by 100 to get metres. The rows
    /// are flipped to the latitude-ascending storage order of [`GeoidGrid`], so
    /// the resulting grid is global in longitude and wraps across the
    /// antimeridian like any other full-span grid.
    ///
    /// The file is not vendored in this crate (it is a ~2 MB public-domain NGA
    /// download); fetch `WW15MGH.DAC` from the NGA EGM96 distribution and pass its
    /// bytes here. For a zero-setup metre-class default without the download, use
    /// [`egm96_undulation`] instead.
    ///
    /// Returns [`GeoidError::Parse`] if the byte length is not exactly
    /// `721 * 1440 * 2` bytes.
    pub fn from_egm96_dac(bytes: &[u8]) -> Result<Self, GeoidError> {
        let expected = EGM96_DAC_N_LAT * EGM96_DAC_N_LON * 2;
        if bytes.len() != expected {
            return Err(GeoidError::Parse {
                reason: format!(
                    "EGM96 WW15MGH.DAC must be {expected} bytes ({EGM96_DAC_N_LAT} x {EGM96_DAC_N_LON} big-endian int16), got {}",
                    bytes.len()
                ),
            });
        }
        let mut values_m = vec![0.0f64; EGM96_DAC_N_LAT * EGM96_DAC_N_LON];
        for i in 0..EGM96_DAC_N_LAT {
            // DAC record 0 is +90 (north); GeoidGrid stores latitude ascending,
            // so internal row i (latitude -90 + i*0.25) reads DAC record N-1-i.
            let src_row = EGM96_DAC_N_LAT - 1 - i;
            for c in 0..EGM96_DAC_N_LON {
                let off = (src_row * EGM96_DAC_N_LON + c) * 2;
                let cm = i16::from_be_bytes([bytes[off], bytes[off + 1]]);
                values_m[i * EGM96_DAC_N_LON + c] = f64::from(cm) / 100.0;
            }
        }
        Self::new(
            -90.0,
            0.0,
            0.25,
            0.25,
            EGM96_DAC_N_LAT,
            EGM96_DAC_N_LON,
            values_m,
        )
        .map(|grid| grid.with_reference(GeoidReference::egm96()))
    }

    /// Parse PROJ's public EGM96 15-arcminute vertical-shift grid
    /// (`egm96_15.gtx`).
    ///
    /// The grid is distributed by the OSGeo PROJ vdatum mirror at
    /// <https://download.osgeo.org/proj/vdatum/egm96_15/egm96_15.gtx>. Its GTX
    /// header and samples are big-endian: four `f64` fields (`south`, `west`,
    /// latitude spacing, longitude spacing), two `i32` dimensions, then
    /// `721 * 1440` row-major `f32` metre offsets. Rows are already ordered
    /// south-to-north, as required by PROJ's vertical-grid interpolation.
    ///
    /// Use [`GeoidGrid::undulation_proj_rad`] with the returned grid and the
    /// [`ProjVgridshiftArithmetic`] recipe matching the reference PROJ build.
    /// [`GeoidGrid::undulation_rad`] returns the
    /// [`ProjVgridshiftArithmetic::SeparateMultiplyAdd`] value within the grid
    /// and clamps a latitude beyond it to the grid's edge.
    pub fn from_proj_egm96_gtx(bytes: &[u8]) -> Result<Self, GeoidError> {
        let expected =
            PROJ_EGM96_GTX_HEADER_BYTES + PROJ_EGM96_GTX_N_LAT * PROJ_EGM96_GTX_N_LON * 4;
        if bytes.len() != expected {
            return Err(GeoidError::Parse {
                reason: format!(
                    "PROJ egm96_15.gtx must be {expected} bytes, got {}",
                    bytes.len()
                ),
            });
        }

        let south_deg = read_be_f64(bytes, 0);
        let west_deg = read_be_f64(bytes, 8);
        let dlat_deg = read_be_f64(bytes, 16);
        let dlon_deg = read_be_f64(bytes, 24);
        let n_lat = read_be_i32(bytes, 32);
        let n_lon = read_be_i32(bytes, 36);
        if south_deg.to_bits() != (-90.0f64).to_bits()
            || west_deg.to_bits() != (-180.0f64).to_bits()
            || dlat_deg.to_bits() != 0.25f64.to_bits()
            || dlon_deg.to_bits() != 0.25f64.to_bits()
            || n_lat != PROJ_EGM96_GTX_N_LAT as i32
            || n_lon != PROJ_EGM96_GTX_N_LON as i32
        {
            return Err(GeoidError::Parse {
                reason: format!(
                    "PROJ egm96_15.gtx header mismatch: south={south_deg}, west={west_deg}, dlat={dlat_deg}, dlon={dlon_deg}, rows={n_lat}, columns={n_lon}"
                ),
            });
        }

        let mut values_m = Vec::with_capacity(PROJ_EGM96_GTX_N_LAT * PROJ_EGM96_GTX_N_LON);
        for chunk in bytes[PROJ_EGM96_GTX_HEADER_BYTES..].as_chunks::<4>().0 {
            let value = f32::from_be_bytes(*chunk);
            if !value.is_finite() {
                return Err(GeoidError::NonFiniteValue {
                    index: values_m.len(),
                });
            }
            values_m.push(f64::from(value));
        }

        Self::new(
            south_deg,
            west_deg,
            dlat_deg,
            dlon_deg,
            PROJ_EGM96_GTX_N_LAT,
            PROJ_EGM96_GTX_N_LON,
            values_m,
        )
        .map(|grid| grid.with_reference(GeoidReference::egm96()))
    }

    /// Parse an official full-global NGA EGM2008 interpolation raster.
    ///
    /// The byte stream must be the `Und_min1x1_...` or `Und_min2.5x2.5_...`
    /// raster for the supplied spacing. Both the original big-endian files and
    /// the NGA small-endian variants are accepted. Each row is a Fortran
    /// sequential record whose leading and trailing record lengths must match
    /// `n_lon * 4` bytes, and each sample is decoded as a finite `REAL*4`
    /// undulation in metres.
    ///
    /// Use [`GeoidGrid::from_egm2008_raster_window`] when validating or loading
    /// a cropped raster window with the same record layout.
    pub fn from_egm2008_raster(
        bytes: &[u8],
        spacing: Egm2008GridSpacing,
    ) -> Result<Self, GeoidError> {
        Self::from_egm2008_raster_window(bytes, Egm2008RasterWindow::global(spacing))
    }

    /// Parse a full or cropped NGA EGM2008 interpolation raster window.
    ///
    /// `window` supplies the grid spacing, southwest node, and node dimensions.
    /// The byte stream must contain exactly one north-to-south Fortran
    /// sequential record per latitude row, with `n_lon` `REAL*4` samples in each
    /// row. Both big-endian and small-endian record/sample encodings are
    /// accepted and are detected from the first record marker.
    pub fn from_egm2008_raster_window(
        bytes: &[u8],
        window: Egm2008RasterWindow,
    ) -> Result<Self, GeoidError> {
        let values_m = parse_egm2008_raster_values(bytes, window)?;
        Self::new(
            window.lat_min_deg,
            window.lon_min_deg,
            window.spacing.degrees(),
            window.spacing.degrees(),
            window.n_lat,
            window.n_lon,
            values_m,
        )
        .map(|grid| grid.with_reference(GeoidReference::egm2008()))
    }

    /// Whether the grid spans a full 360 degrees of longitude (and therefore
    /// wraps across the antimeridian during interpolation).
    fn is_global_longitude(&self) -> bool {
        ((self.n_lon as f64 - 1.0) * self.dlon_deg - 360.0).abs() <= 1.0e-6
            || (self.n_lon as f64 * self.dlon_deg - 360.0).abs() <= 1.0e-6
    }

    /// Whether the grid's columns repeat after exactly one turn, so that
    /// wrapping by `n_lon` columns keeps every longitude on its own meridian.
    fn columns_wrap_by_one_turn(&self) -> bool {
        (self.n_lon as f64 * self.dlon_deg - 360.0).abs() <= 1.0e-6
    }

    /// The grid's western edge in degrees as PROJ 9.3.0 reads it from a GTX
    /// header: an origin at or east of 180 degrees is moved one turn west.
    fn proj_west_deg(&self) -> f64 {
        let west = self.node_lon_min_deg();
        if west >= 180.0 {
            west - 360.0
        } else {
            west
        }
    }

    /// The grid extent and reciprocal resolution in radians, formed as PROJ
    /// 9.3.0's GTX reader forms them.
    #[inline]
    fn proj_extent(&self) -> ProjExtent {
        self.proj_extent
    }

    /// Bilinearly interpolated undulation `N` (metres) at a geodetic position in
    /// radians (latitude positive north, longitude positive east).
    ///
    /// Latitude is clamped to the grid. The result is
    /// [`GeoidGrid::undulation_proj_rad`] with
    /// [`ProjVgridshiftArithmetic::SeparateMultiplyAdd`], the value PROJ 9.3.0's
    /// inverse vertical-grid step subtracts, at every longitude within the
    /// grid's columns and at the longitudes described below.
    ///
    /// On a regional grid that is every longitude PROJ's extent test places in
    /// the grid, including one turn east or west of it; a western edge at or
    /// beyond 180 degrees is read one turn further west, as PROJ reads such a
    /// GTX header. A longitude the extent test does not place in the grid is
    /// reduced to `[-pi, pi]` with PROJ's `adjlon`, as PROJ's forward step
    /// reduces it, and evaluated there if the extent test then places it in the
    /// grid, so a meridian the grid holds is read however many turns away the
    /// longitude names it. Any other longitude is normalized to `[-pi, pi)` and
    /// clamped to the grid's western or eastern edge.
    ///
    /// From `2^55` rad (about `3.6e16`) neighboring binary64 longitudes are
    /// more than a turn apart. Such a longitude is first reduced to
    /// `[-pi, pi]` as the exact value of the number given, on every grid.
    /// PROJ's reduction, used below that, has lost the meridian there.
    ///
    /// A full-world grid wraps every finite longitude. Where its columns repeat
    /// after exactly one turn, it wraps them as PROJ does, and below `2^55` rad
    /// the result is PROJ's at every longitude. Where they do not, as in a grid whose last
    /// column repeats its first meridian, a longitude outside the grid's
    /// columns is first reduced to `[-pi, pi]` with PROJ's `adjlon`, as PROJ's
    /// forward step reduces it, so that it reads its own meridian; on a grid
    /// that does not cover `[-pi, pi]`, one turn is then added to a longitude
    /// still west of the grid or taken from one still east of it. PROJ's
    /// inverse step instead wraps such a grid by `n_lon` columns, which is more
    /// than a turn and reads another meridian. A non-finite coordinate returns
    /// NaN.
    ///
    /// On a regional grid from 10° to 20° east, outlying longitudes clamp to a
    /// grid edge.
    ///
    /// ```
    /// use sidereon_core::GeoidGrid;
    ///
    /// let grid = GeoidGrid::new(0.0, 10.0, 1.0, 10.0, 2, 2, vec![0.0, 10.0, 0.0, 10.0])
    ///     .unwrap();
    /// assert_eq!(grid.undulation_rad(0.0, 0.0).to_bits(), 0);
    /// assert_eq!(grid.undulation_rad(0.0, 1.0), 10.0);
    ///
    /// // 1e308 rad is 153.038° east.
    /// assert_eq!(grid.undulation_rad(0.0, 1e308), 10.0);
    /// ```
    pub fn undulation_rad(&self, lat_rad: f64, lon_rad: f64) -> f64 {
        self.clamped_proj_undulation(lat_rad, lon_rad)
    }

    /// Bilinearly interpolated undulation using PROJ 9.3.0's
    /// `read_vgrid_value` indexing and operation order.
    ///
    /// The grid extent and reciprocal resolution are expressed in radians.
    /// Latitude is indexed from the south, and the four bilinear terms are
    /// evaluated in southwest, southeast, northwest, northeast order.
    /// Select the [`ProjVgridshiftArithmetic`] used by the reference PROJ build
    /// for bit-exact vertical-grid results, and load PROJ's own grid with
    /// [`GeoidGrid::from_proj_egm96_gtx`] to keep its binary32 samples. Inputs
    /// are finite geodetic radians.
    /// Latitude must be within the grid extent; full-world grids wrap every
    /// finite longitude by `n_lon` columns, as PROJ does. On a grid whose last
    /// column repeats its first meridian that period is more than a turn, so a
    /// longitude outside the grid reads another meridian, as it does in PROJ;
    /// [`GeoidGrid::undulation_rad`] reduces such a longitude first. A grid
    /// whose western edge is at or beyond 180 degrees is read one turn further
    /// west, as PROJ reads such a GTX header. Invalid coordinates return
    /// [`ProjVgridshiftError`] rather than panicking or extrapolating.
    pub fn undulation_proj_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        arithmetic: ProjVgridshiftArithmetic,
    ) -> Result<f64, ProjVgridshiftError> {
        self.undulation_proj_rad_inner(lat_rad, lon_rad, arithmetic)
    }

    fn undulation_proj_rad_inner(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        arithmetic: ProjVgridshiftArithmetic,
    ) -> Result<f64, ProjVgridshiftError> {
        self.undulation_proj_rad_with_extent(self.proj_extent(), lat_rad, lon_rad, arithmetic)
    }

    fn undulation_proj_rad_with_extent(
        &self,
        extent: ProjExtent,
        lat_rad: f64,
        lon_rad: f64,
        arithmetic: ProjVgridshiftArithmetic,
    ) -> Result<f64, ProjVgridshiftError> {
        self.undulation_proj_checked_rad_with_extent(extent, lat_rad, lon_rad, arithmetic)
            .map_err(|err| match err {
                GeoidLookupError::NonFiniteCoordinate { field } => {
                    ProjVgridshiftError::NonFiniteCoordinate { field }
                }
                GeoidLookupError::CoordinateOutsideGrid { field } => {
                    ProjVgridshiftError::CoordinateOutsideGrid { field }
                }
                GeoidLookupError::NoData => {
                    ProjVgridshiftError::CoordinateOutsideGrid { field: "nodata" }
                }
                _ => ProjVgridshiftError::CoordinateOutsideGrid { field: "grid" },
            })
    }

    pub(super) fn reduce_checked_proj_lon_rad(&self, lon_rad: f64) -> f64 {
        if !lon_rad.is_finite() {
            return lon_rad;
        }
        let lon_rad = resolved_longitude(lon_rad);
        let extent = self.proj_extent();
        if extent.full_world_longitude
            && !self.columns_wrap_by_one_turn()
            && !(lon_rad >= extent.west && lon_rad <= extent.east)
        {
            let mut lon = proj_adjlon(lon_rad);
            if lon < extent.west {
                lon += 2.0 * core::f64::consts::PI;
            } else if lon > extent.east {
                lon -= 2.0 * core::f64::consts::PI;
            }
            if lon < extent.west || lon > extent.east {
                let mut offset = (lon - extent.west).rem_euclid(2.0 * core::f64::consts::PI);
                if offset >= 2.0 * core::f64::consts::PI {
                    offset = 0.0;
                }
                lon = extent.west + offset;
            }
            return lon;
        }
        lon_rad
    }

    fn undulation_proj_checked_rad(
        &self,
        lat_rad: f64,
        lon_rad: f64,
        arithmetic: ProjVgridshiftArithmetic,
    ) -> Result<f64, GeoidLookupError> {
        self.undulation_proj_checked_rad_with_extent(
            self.proj_extent(),
            lat_rad,
            lon_rad,
            arithmetic,
        )
    }

    fn undulation_proj_checked_rad_with_extent(
        &self,
        extent: ProjExtent,
        lat_rad: f64,
        lon_rad: f64,
        arithmetic: ProjVgridshiftArithmetic,
    ) -> Result<f64, GeoidLookupError> {
        if !lat_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
        }
        if !lon_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }

        let ProjExtent {
            west,
            east,
            south,
            north,
            inv_res_x,
            inv_res_y,
            full_world_longitude,
        } = extent;

        if lat_rad < south || lat_rad > north {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" });
        }
        if !extent.contains_longitude(lon_rad) {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "longitude" });
        }

        let longitude_delta = lon_rad - west;
        let mut grid_x = longitude_delta * inv_res_x;
        if full_world_longitude && !grid_x.is_finite() {
            grid_x = longitude_delta.rem_euclid(2.0 * core::f64::consts::PI) * inv_res_x;
        }
        if lon_rad < west {
            if full_world_longitude {
                let width = self.n_lon as f64;
                grid_x = ((grid_x + width) % width + width) % width;
            } else {
                grid_x = (lon_rad + 2.0 * core::f64::consts::PI - west) * inv_res_x;
            }
        } else if lon_rad > east {
            if full_world_longitude {
                let width = self.n_lon as f64;
                grid_x = ((grid_x + width) % width + width) % width;
            } else {
                grid_x = (lon_rad - 2.0 * core::f64::consts::PI - west) * inv_res_x;
            }
        }
        let mut grid_y = (lat_rad - south) * inv_res_y;

        // Within the extent, rounding can put an index a little past the last
        // row or column; PROJ then interpolates with that row or column alone.
        if !grid_x.is_finite() || grid_x < 0.0 || grid_x >= self.n_lon as f64 {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "longitude" });
        }
        if !grid_y.is_finite() || grid_y < 0.0 || grid_y >= self.n_lat as f64 {
            return Err(GeoidLookupError::CoordinateOutsideGrid { field: "latitude" });
        }

        let grid_ix = grid_x.floor() as usize;
        let grid_iy = grid_y.floor() as usize;
        grid_x -= grid_ix as f64;
        grid_y -= grid_iy as f64;

        let grid_ix2 = if grid_ix + 1 >= self.n_lon {
            if full_world_longitude {
                0
            } else {
                self.n_lon - 1
            }
        } else {
            grid_ix + 1
        };
        let grid_iy2 = (grid_iy + 1).min(self.n_lat - 1);

        if self.is_nodata_unchecked(grid_iy, grid_ix)
            || self.is_nodata_unchecked(grid_iy, grid_ix2)
            || self.is_nodata_unchecked(grid_iy2, grid_ix)
            || self.is_nodata_unchecked(grid_iy2, grid_ix2)
        {
            return Err(GeoidLookupError::NoData);
        }

        Ok(self.bilinear_proj(
            (grid_iy, grid_iy2, grid_y),
            (grid_ix, grid_ix2, grid_x),
            arithmetic,
        ))
    }

    fn bilinear_proj(
        &self,
        (i0, i1, grid_y): (usize, usize, f64),
        (j0, j1, grid_x): (usize, usize, f64),
        arithmetic: ProjVgridshiftArithmetic,
    ) -> f64 {
        let value_a = self.sample(i0, j0);
        let value_b = self.sample(i0, j1);
        let value_c = self.sample(i1, j0);
        let value_d = self.sample(i1, j1);

        let grid_x_y = grid_x * grid_y;
        let weight_a = 1.0 - grid_x - grid_y + grid_x_y;
        let mut value = value_a * weight_a;
        let weight_b = grid_x - grid_x_y;
        let weight_c = grid_y - grid_x_y;
        let weight_d = grid_x_y;
        match arithmetic {
            ProjVgridshiftArithmetic::SeparateMultiplyAdd => {
                value += value_b * weight_b;
                value += value_c * weight_c;
                value += value_d * weight_d;
            }
            ProjVgridshiftArithmetic::FusedMultiplyAdd => {
                value = libm::fma(value_b, weight_b, value);
                value = libm::fma(value_c, weight_c, value);
                value = libm::fma(value_d, weight_d, value);
            }
        }
        if value.is_finite() || !(grid_x.is_finite() && grid_y.is_finite()) {
            return value;
        }

        // The four exact weights are nonnegative and sum to one, so their
        // weighted sum is within the finite range of the samples.
        use num_rational::BigRational;
        use num_traits::ToPrimitive;
        let exact = |v| BigRational::from_float(v).unwrap();
        let x = exact(grid_x);
        let y = exact(grid_y);
        let west = exact(1.0) - &x;
        let south = exact(1.0) - &y;
        let lower = exact(value_a) * &west + exact(value_b) * &x;
        let upper = exact(value_c) * west + exact(value_d) * x;
        (lower * south + upper * y).to_f64().unwrap()
    }

    /// Batch bilinear undulation lookup for geodetic positions in radians.
    ///
    /// Each input tuple is `(lat_rad, lon_rad)`, with latitude positive north and
    /// longitude positive east. Output element `i` is exactly the scalar
    /// [`undulation_rad`](Self::undulation_rad) result for input element `i`.
    pub fn undulations_rad(&self, points_rad: &[(f64, f64)]) -> Vec<f64> {
        points_rad
            .iter()
            .map(|&(lat_rad, lon_rad)| self.undulation_rad(lat_rad, lon_rad))
            .collect()
    }

    /// Bilinearly interpolated undulation `N` (metres) at a geodetic position in
    /// degrees (latitude positive north, longitude positive east).
    ///
    /// Both coordinates are multiplied by PROJ's `DEG_TO_RAD` and evaluated as
    /// [`GeoidGrid::undulation_rad`] does. A longitude of `2^55` rad or more is
    /// first reduced by whole turns in degrees, which is exact.
    pub fn undulation_deg(&self, lat_deg: f64, lon_deg: f64) -> f64 {
        self.clamped_proj_undulation(lat_deg * PROJ_DEG_TO_RAD, proj_longitude_rad(lon_deg))
    }

    fn clamped_proj_undulation(&self, lat_rad: f64, lon_rad: f64) -> f64 {
        self.clamped_proj_undulation_with_extent(
            self.proj_extent(),
            self.columns_wrap_by_one_turn(),
            lat_rad,
            lon_rad,
        )
    }

    fn clamped_proj_undulation_with_extent(
        &self,
        extent: ProjExtent,
        columns_wrap: bool,
        lat_rad: f64,
        lon_rad: f64,
    ) -> f64 {
        self.clamped_proj_undulation_checked_with_extent(extent, columns_wrap, lat_rad, lon_rad)
            .unwrap_or(f64::NAN)
    }

    fn clamped_proj_undulation_checked_with_extent(
        &self,
        extent: ProjExtent,
        columns_wrap: bool,
        lat_rad: f64,
        lon_rad: f64,
    ) -> Result<f64, GeoidLookupError> {
        if !lat_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
        }
        if !lon_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }
        let lat = lat_rad.clamp(extent.south, extent.north);
        let mut lon = resolved_longitude(lon_rad);
        if extent.full_world_longitude {
            if !columns_wrap && !(lon >= extent.west && lon <= extent.east) {
                lon = proj_adjlon(lon);
                let covers_half_turn_each_side =
                    extent.west <= -core::f64::consts::PI && extent.east >= core::f64::consts::PI;
                if !covers_half_turn_each_side {
                    if lon < extent.west {
                        lon += 2.0 * core::f64::consts::PI;
                    } else if lon > extent.east {
                        lon -= 2.0 * core::f64::consts::PI;
                    }
                }
            }
        } else if !extent.contains_longitude(lon) {
            let reduced = proj_adjlon(lon);
            if extent.contains_longitude(reduced) {
                lon = reduced;
            } else {
                if !(-core::f64::consts::PI..core::f64::consts::PI).contains(&lon) {
                    lon = normalize_longitude_deg(lon.to_degrees()) * PROJ_DEG_TO_RAD;
                }
                lon = lon.clamp(extent.west, extent.east);
            }
        }
        let arithmetic = ProjVgridshiftArithmetic::SeparateMultiplyAdd;
        match self.undulation_proj_checked_rad_with_extent(extent, lat, lon, arithmetic) {
            Ok(value) => Ok(value),
            Err(GeoidLookupError::NoData) => Err(GeoidLookupError::NoData),
            Err(_) => {
                if !lat.is_finite() {
                    return Err(GeoidLookupError::NonFiniteCoordinate { field: "latitude" });
                }
                if !lon.is_finite() {
                    return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
                }
                let lat_b = self.lat_bracket(lat.to_degrees());
                let lon_b = self.lon_bracket(lon.to_degrees());
                if self.is_nodata_unchecked(lat_b.0, lon_b.0)
                    || self.is_nodata_unchecked(lat_b.0, lon_b.1)
                    || self.is_nodata_unchecked(lat_b.1, lon_b.0)
                    || self.is_nodata_unchecked(lat_b.1, lon_b.1)
                {
                    return Err(GeoidLookupError::NoData);
                }
                Ok(self.bilinear_proj(lat_b, lon_b, arithmetic))
            }
        }
    }

    /// Precompute the grid extent and undulation range once for repeated
    /// bit-identical [`Self::ellipsoidal_height_rad`] evaluations.
    ///
    /// Masked no-data postings are excluded from the precomputed range so
    /// sentinel values never enter pruning bounds.
    pub(crate) fn prepare_proj_lookup(&self) -> PreparedGeoidGrid<'_> {
        let mut min_undulation_m = f64::INFINITY;
        let mut max_undulation_m = f64::NEG_INFINITY;
        let mut has_any_nodata = false;
        match &self.nodata_mask {
            Some(mask) => {
                for (&value, &is_nodata) in self.values_m.iter().zip(mask.iter()) {
                    if is_nodata {
                        has_any_nodata = true;
                        continue;
                    }
                    if value < min_undulation_m {
                        min_undulation_m = value;
                    }
                    if value > max_undulation_m {
                        max_undulation_m = value;
                    }
                }
            }
            None => {
                for &value in &self.values_m {
                    if value < min_undulation_m {
                        min_undulation_m = value;
                    }
                    if value > max_undulation_m {
                        max_undulation_m = value;
                    }
                }
            }
        }
        PreparedGeoidGrid {
            grid: self,
            extent: self.proj_extent(),
            columns_wrap: self.columns_wrap_by_one_turn(),
            min_undulation_m,
            max_undulation_m,
            has_any_nodata,
        }
    }

    /// Batch bilinear undulation lookup for geodetic positions in degrees.
    ///
    /// Each input tuple is `(lat_deg, lon_deg)`, with latitude positive north and
    /// longitude positive east. Output element `i` is exactly the scalar
    /// [`undulation_deg`](Self::undulation_deg) result for input element `i`.
    pub fn undulations_deg(&self, points_deg: &[(f64, f64)]) -> Vec<f64> {
        points_deg
            .iter()
            .map(|&(lat_deg, lon_deg)| self.undulation_deg(lat_deg, lon_deg))
            .collect()
    }

    /// Orthometric height `H = h - N` (metres above mean sea level) from an
    /// ellipsoidal height and a geodetic position in radians, using this grid's
    /// undulation.
    pub fn orthometric_height_rad(
        &self,
        ellipsoidal_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
    ) -> f64 {
        ellipsoidal_height_m - self.undulation_rad(lat_rad, lon_rad)
    }

    /// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
    /// orthometric height and a geodetic position in radians, using this grid's
    /// undulation.
    ///
    /// `N` is [`GeoidGrid::undulation_rad`] at the longitude reduced with
    /// PROJ's `adjlon`. That reduction leaves longitudes of magnitude less than
    /// `pi + 1e-12` unchanged. One of `2^55` rad or more is reduced as
    /// [`GeoidGrid::undulation_rad`] reduces it. On a full-world grid with a repeated end column,
    /// the lookup can shift the reduced longitude by a turn into the grid.
    /// PROJ's raw forward step instead wraps by the column count, which can
    /// select a different meridian.
    ///
    /// On this grid, PROJ 9.3.0's forward shift at 270° east is 0 m. The
    /// within-grid lookup adds 30 m at both 270° and its −90° equivalent.
    ///
    /// ```
    /// use sidereon_core::GeoidGrid;
    ///
    /// let row = [0.0, 10.0, 20.0, 30.0, 0.0];
    /// let grid = GeoidGrid::new(0.0, 0.0, 1.0, 90.0, 2, 5, row.repeat(2)).unwrap();
    /// for longitude in [-90.0_f64, 270.0] {
    ///     assert_eq!(
    ///         grid.ellipsoidal_height_rad(0.0, 0.0, longitude.to_radians()).to_bits(),
    ///         30.0_f64.to_bits()
    ///     );
    ///     assert_eq!(
    ///         grid.ellipsoidal_height_deg(0.0, 0.0, longitude).to_bits(),
    ///         30.0_f64.to_bits()
    ///     );
    /// }
    /// ```
    pub fn ellipsoidal_height_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
    ) -> f64 {
        orthometric_height_m + self.forward_undulation_rad(lat_rad, lon_rad)
    }

    /// Reduce longitude with PROJ's `adjlon` before the default lookup,
    /// which keeps the grid's meridian on repeated-column grids.
    fn forward_undulation_rad(&self, lat_rad: f64, lon_rad: f64) -> f64 {
        if !lon_rad.is_finite() {
            return f64::NAN;
        }
        self.clamped_proj_undulation(lat_rad, proj_adjlon(resolved_longitude(lon_rad)))
    }

    /// Orthometric height `H = h - N` (metres above mean sea level) from an
    /// ellipsoidal height and a geodetic position in degrees, using this grid's
    /// undulation.
    pub fn orthometric_height_deg(
        &self,
        ellipsoidal_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
    ) -> f64 {
        ellipsoidal_height_m - self.undulation_deg(lat_deg, lon_deg)
    }

    /// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
    /// orthometric height and a geodetic position in degrees, using this grid's
    /// undulation.
    ///
    /// Both coordinates are converted as [`GeoidGrid::undulation_deg`] converts
    /// them and evaluated as [`GeoidGrid::ellipsoidal_height_rad`] does.
    pub fn ellipsoidal_height_deg(
        &self,
        orthometric_height_m: f64,
        lat_deg: f64,
        lon_deg: f64,
    ) -> f64 {
        self.ellipsoidal_height_rad(
            orthometric_height_m,
            lat_deg * PROJ_DEG_TO_RAD,
            proj_longitude_rad(lon_deg),
        )
    }

    /// Latitude bracketing cell indices and fractional position within the cell.
    fn lat_bracket(&self, lat_deg: f64) -> (usize, usize, f64) {
        if self.n_lat == 1 {
            return (0, 0, 0.0);
        }
        let south = self.node_lat_min_deg();
        let pos = (lat_deg - south) / self.dlat_deg;
        let pos = pos.clamp(0.0, self.n_lat as f64 - 1.0);
        let i0 = (pos.floor() as usize).min(self.n_lat - 2);
        (i0, i0 + 1, pos - i0 as f64)
    }

    /// Longitude bracketing cell indices and fractional position within the cell.
    /// Wraps across the antimeridian for a global grid; clamps for a regional one.
    fn lon_bracket(&self, lon_deg: f64) -> (usize, usize, f64) {
        if self.n_lon == 1 {
            return (0, 0, 0.0);
        }
        let west = self.node_lon_min_deg();
        let lon = normalize_longitude_deg(lon_deg);
        if self.is_global_longitude() {
            let span = self.n_lon as f64 * self.dlon_deg;
            let mut offset = (lon - west).rem_euclid(span);
            // Guard the rare case where rounding lands offset exactly on span.
            if offset >= span {
                offset -= span;
            }
            let pos = offset / self.dlon_deg;
            let j0 = (pos.floor() as usize) % self.n_lon;
            let j1 = (j0 + 1) % self.n_lon;
            (j0, j1, pos - pos.floor())
        } else {
            let pos = ((lon - west) / self.dlon_deg).clamp(0.0, self.n_lon as f64 - 1.0);
            let j0 = (pos.floor() as usize).min(self.n_lon - 2);
            (j0, j0 + 1, pos - j0 as f64)
        }
    }

    fn sample(&self, i: usize, j: usize) -> f64 {
        self.values_m[i * self.n_lon + j]
    }
}

/// Parse a non-negative grid count from a float token.
fn parse_count(value: f64, field: &'static str) -> Result<usize, GeoidError> {
    if !value.is_finite() || value < 1.0 || value.fract() != 0.0 {
        return Err(GeoidError::Parse {
            reason: format!("{field} must be a positive integer, got {value}"),
        });
    }
    Ok(value as usize)
}

pub(super) fn compute_proj_extent(
    lat_min_deg: f64,
    lon_min_deg: f64,
    dlat_deg: f64,
    dlon_deg: f64,
    n_lat: usize,
    n_lon: usize,
    registration: GridRegistration,
) -> ProjExtent {
    let south_deg = match registration {
        GridRegistration::NodeCentered => lat_min_deg,
        GridRegistration::CellCentered => lat_min_deg + 0.5 * dlat_deg,
    };
    let node_lon_min = match registration {
        GridRegistration::NodeCentered => lon_min_deg,
        GridRegistration::CellCentered => lon_min_deg + 0.5 * dlon_deg,
    };
    let west_deg = if node_lon_min >= 180.0 {
        node_lon_min - 360.0
    } else {
        node_lon_min
    };
    let west = west_deg * PROJ_DEG_TO_RAD;
    let south = south_deg * PROJ_DEG_TO_RAD;
    let res_x = dlon_deg * PROJ_DEG_TO_RAD;
    let res_y = dlat_deg * PROJ_DEG_TO_RAD;
    let east = (west_deg + dlon_deg * (n_lon as f64 - 1.0)) * PROJ_DEG_TO_RAD;
    let north = (south_deg + dlat_deg * (n_lat as f64 - 1.0)) * PROJ_DEG_TO_RAD;
    ProjExtent {
        west,
        east,
        south,
        north,
        inv_res_x: 1.0 / res_x,
        inv_res_y: 1.0 / res_y,
        full_world_longitude: east - west + res_x >= 2.0 * core::f64::consts::PI - 1.0e-10,
    }
}

/// A grid's extent and reciprocal resolution in radians, as PROJ 9.3.0's GTX
/// reader forms them.
#[derive(Debug, Clone, Copy)]
pub(super) struct ProjExtent {
    west: f64,
    east: f64,
    south: f64,
    north: f64,
    inv_res_x: f64,
    inv_res_y: f64,
    full_world_longitude: bool,
}

impl ProjExtent {
    /// PROJ 9.3.0's `isPointInExtent` longitude test: every longitude is in a
    /// full-world extent; otherwise one turn is added to a longitude west of
    /// the extent, or taken from one east of it, before comparing.
    fn contains_longitude(&self, lon_rad: f64) -> bool {
        if self.full_world_longitude {
            return true;
        }
        let mut x = lon_rad;
        if x < self.west {
            x += 2.0 * core::f64::consts::PI;
        } else if x > self.east {
            x -= 2.0 * core::f64::consts::PI;
        }
        x >= self.west && x <= self.east
    }
}

/// Precomputed extent and undulation range for repeated bit-identical
/// [`GeoidGrid::ellipsoidal_height_rad`] evaluations without recomputing
/// reciprocal grid spacings per point.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedGeoidGrid<'a> {
    grid: &'a GeoidGrid,
    extent: ProjExtent,
    columns_wrap: bool,
    min_undulation_m: f64,
    max_undulation_m: f64,
    has_any_nodata: bool,
}

impl<'a> PreparedGeoidGrid<'a> {
    pub(crate) fn is_prunable(&self) -> bool {
        let g = self.grid;
        let west_deg = g.proj_west_deg();
        let east_deg = west_deg + g.dlon_deg * (g.n_lon as f64 - 1.0);
        let south_deg = g.node_lat_min_deg();
        let lat_north_deg = south_deg + g.dlat_deg * (g.n_lat as f64 - 1.0);
        self.extent.west.is_finite()
            && self.extent.east.is_finite()
            && self.extent.south.is_finite()
            && self.extent.north.is_finite()
            && self.extent.inv_res_x.is_finite()
            && self.extent.inv_res_y.is_finite()
            && self.extent.west <= self.extent.east
            && self.extent.south <= self.extent.north
            && (1.0 / g.dlat_deg).is_finite()
            && (1.0 / g.dlon_deg).is_finite()
            && west_deg.abs() <= 1.0e6
            && east_deg.abs() <= 1.0e6
            && south_deg.abs() <= 1.0e6
            && lat_north_deg.abs() <= 1.0e6
            && (!g.is_global_longitude() || (g.n_lon as f64 * g.dlon_deg).is_finite())
            && self.min_undulation_m.is_finite()
            && self.max_undulation_m.is_finite()
    }

    /// Tight `[min_m, max_m]` undulation bounds over all grid cells that can
    /// contribute to any point in `[lat_min_deg..=lat_max_deg] x [lon_min_deg..=lon_max_deg]`.
    /// Returns `None` when the grid's extent or reciprocal spacing is degenerate,
    /// when any posting in the padded batch window is marked no-data, or when a
    /// grid containing no-data postings cannot be bounded locally — disabling
    /// pruning so no sample over a no-data cell is skipped and no masked sentinel
    /// value ever enters the bounds. On grids without no-data postings, falls back
    /// to the global grid bounds when the box is wide, the grid spacing is finer
    /// than `1.0e-8` degrees (where degree-to-radian conversion discrepancy can
    /// shift cell indices beyond the `+-1` cell pad), or the extent wraps
    /// outside the standard range.
    pub(crate) fn undulation_bounds_deg(
        &self,
        lat_min_deg: f64,
        lat_max_deg: f64,
        lon_min_deg: f64,
        lon_max_deg: f64,
    ) -> Option<(f64, f64)> {
        if !self.is_prunable() {
            return None;
        }
        let g = self.grid;
        let global =
            (!self.has_any_nodata).then_some((self.min_undulation_m, self.max_undulation_m));
        let west_deg = g.proj_west_deg();
        let east_deg = west_deg + g.dlon_deg * (g.n_lon as f64 - 1.0);
        let south_deg = g.node_lat_min_deg();
        if g.n_lat <= 2
            || g.n_lon <= 2
            || g.dlat_deg < 1.0e-8
            || g.dlon_deg < 1.0e-8
            || !lat_min_deg.is_finite()
            || !lat_max_deg.is_finite()
            || !lon_min_deg.is_finite()
            || !lon_max_deg.is_finite()
            || lat_min_deg > lat_max_deg
            || lon_min_deg > lon_max_deg
            || lon_max_deg - lon_min_deg >= 180.0
            || !(-180.0..=180.0).contains(&lon_min_deg)
            || !(-180.0..=180.0).contains(&lon_max_deg)
            || !(-180.0..=180.0).contains(&west_deg)
        {
            return global;
        }
        let y_lo = (lat_min_deg - south_deg) / g.dlat_deg;
        let y_hi = (lat_max_deg - south_deg) / g.dlat_deg;
        if !y_lo.is_finite() || !y_hi.is_finite() {
            return global;
        }
        let max_i = (g.n_lat - 1) as f64;
        let mut i_lo = (y_lo.floor() - 1.0).clamp(0.0, max_i) as usize;
        let mut i_hi = (y_hi.ceil() + 1.0).clamp(0.0, max_i) as usize;
        if i_lo == g.n_lat - 1 {
            i_lo = g.n_lat - 2;
        }
        if i_hi == 0 {
            i_hi = 1;
        }

        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;

        if self.extent.full_world_longitude && self.columns_wrap {
            let x_lo = (lon_min_deg - west_deg) / g.dlon_deg;
            let x_hi = (lon_max_deg - west_deg) / g.dlon_deg;
            if !x_lo.is_finite() || !x_hi.is_finite() || x_lo.abs() > 1.0e15 || x_hi.abs() > 1.0e15
            {
                return global;
            }
            let k_lo = x_lo.floor() as i64 - 1;
            let k_hi = x_hi.ceil() as i64 + 1;
            let n_lon_i64 = g.n_lon as i64;
            let span_cols = k_hi.saturating_sub(k_lo).saturating_add(1);
            let n_cols = if span_cols >= n_lon_i64 {
                g.n_lon
            } else {
                span_cols as usize
            };
            let j_start = k_lo.rem_euclid(n_lon_i64) as usize;
            for i in i_lo..=i_hi {
                let row = i * g.n_lon;
                for step in 0..n_cols {
                    let j = (j_start + step) % g.n_lon;
                    if g.is_nodata_unchecked(i, j) {
                        return None;
                    }
                    let v = g.values_m[row + j];
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
        } else if self.extent.full_world_longitude {
            if east_deg - west_deg < 360.0 - 1.0e-6 {
                return global;
            }
            let max_j = (g.n_lon - 1) as f64;
            let mut hit_last_col = east_deg - west_deg < 360.0;
            for shift in [-360.0_f64, 0.0, 360.0] {
                let s_lo = lon_min_deg + shift;
                let s_hi = lon_max_deg + shift;
                if s_hi < west_deg - g.dlon_deg || s_lo > east_deg + g.dlon_deg {
                    continue;
                }
                let x_lo = (s_lo - west_deg) / g.dlon_deg;
                let x_hi = (s_hi - west_deg) / g.dlon_deg;
                if !x_lo.is_finite() || !x_hi.is_finite() {
                    return global;
                }
                let mut j_lo = (x_lo.floor() - 1.0).clamp(0.0, max_j) as usize;
                let mut j_hi = (x_hi.ceil() + 1.0).clamp(0.0, max_j) as usize;
                if j_lo == g.n_lon - 1 {
                    j_lo = g.n_lon - 2;
                }
                if j_hi == 0 {
                    j_hi = 1;
                }
                if j_lo == 0 || j_hi == g.n_lon - 1 {
                    hit_last_col = true;
                }
                for i in i_lo..=i_hi {
                    let row = i * g.n_lon;
                    for j in j_lo..=j_hi {
                        if g.is_nodata_unchecked(i, j) {
                            return None;
                        }
                        let v = g.values_m[row + j];
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }
            }
            if hit_last_col {
                for i in i_lo..=i_hi {
                    let row = i * g.n_lon;
                    for j in [0usize, 1, g.n_lon - 2, g.n_lon - 1] {
                        if g.is_nodata_unchecked(i, j) {
                            return None;
                        }
                        let v = g.values_m[row + j];
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }
            }
        } else {
            let max_j = (g.n_lon - 1) as f64;
            let mut fully_inside = false;
            for shift in [-360.0_f64, 0.0, 360.0] {
                let s_lo = lon_min_deg + shift;
                let s_hi = lon_max_deg + shift;
                if s_lo > west_deg + 1.0e-9 && s_hi < east_deg - 1.0e-9 {
                    fully_inside = true;
                }
                if s_hi < west_deg - g.dlon_deg || s_lo > east_deg + g.dlon_deg {
                    continue;
                }
                let x_lo = (s_lo - west_deg) / g.dlon_deg;
                let x_hi = (s_hi - west_deg) / g.dlon_deg;
                if !x_lo.is_finite() || !x_hi.is_finite() {
                    return global;
                }
                let mut j_lo = (x_lo.floor() - 1.0).clamp(0.0, max_j) as usize;
                let mut j_hi = (x_hi.ceil() + 1.0).clamp(0.0, max_j) as usize;
                if j_lo == g.n_lon - 1 {
                    j_lo = g.n_lon - 2;
                }
                if j_hi == 0 {
                    j_hi = 1;
                }
                for i in i_lo..=i_hi {
                    let row = i * g.n_lon;
                    for j in j_lo..=j_hi {
                        if g.is_nodata_unchecked(i, j) {
                            return None;
                        }
                        let v = g.values_m[row + j];
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }
            }
            if !fully_inside {
                let edge_cols = [0usize, 1, g.n_lon - 2, g.n_lon - 1];
                for i in i_lo..=i_hi {
                    let row = i * g.n_lon;
                    for j in edge_cols {
                        if g.is_nodata_unchecked(i, j) {
                            return None;
                        }
                        let v = g.values_m[row + j];
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }
            }
        }

        if min_v.is_finite() && max_v.is_finite() {
            Some((min_v, max_v))
        } else {
            global
        }
    }

    pub(crate) fn try_ellipsoidal_height_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
    ) -> Result<f64, GeoidLookupError> {
        if !lon_rad.is_finite() {
            return Err(GeoidLookupError::NonFiniteCoordinate { field: "longitude" });
        }
        let undulation_m = self.grid.clamped_proj_undulation_checked_with_extent(
            self.extent,
            self.columns_wrap,
            lat_rad,
            proj_adjlon(resolved_longitude(lon_rad)),
        )?;
        Ok(orthometric_height_m + undulation_m)
    }

    #[cfg(test)]
    pub(crate) fn ellipsoidal_height_rad(
        &self,
        orthometric_height_m: f64,
        lat_rad: f64,
        lon_rad: f64,
    ) -> f64 {
        self.try_ellipsoidal_height_rad(orthometric_height_m, lat_rad, lon_rad)
            .unwrap_or(f64::NAN)
    }
}

/// PROJ 9.3.0's forward-step latitude test (`fwd_prepare`): a latitude more
/// than `PJ_EPS_LAT`, `1e-12` radians, beyond a pole is refused as invalid. A
/// NaN latitude passes it.
pub(crate) fn proj_latitude_beyond_pole(lat_rad: f64) -> bool {
    lat_rad.abs() - core::f64::consts::FRAC_PI_2 > 1.0e-12
}

/// PROJ 9.3.0's `adjlon`: a longitude within `pi + 1e-12` radians of zero is
/// returned unchanged; any other is reduced by whole turns to `[-pi, pi]`.
fn proj_adjlon(longitude: f64) -> f64 {
    if longitude.abs() < core::f64::consts::PI + 1.0e-12 {
        return longitude;
    }
    let mut longitude = longitude + core::f64::consts::PI;
    longitude -= 2.0 * core::f64::consts::PI * (longitude / (2.0 * core::f64::consts::PI)).floor();
    longitude - core::f64::consts::PI
}

/// `2^55` rad: from here on neighboring binary64 longitudes are more than a turn
/// apart, and [`proj_adjlon`] returns a longitude unrelated to its argument.
const UNRESOLVED_LONGITUDE_RAD: f64 = 36_028_797_018_963_968.0;

/// A longitude of [`UNRESOLVED_LONGITUDE_RAD`] or more reduced by whole turns to
/// `[-pi, pi]`, as the exact value of the binary64 number; any other longitude
/// unchanged. The sine and cosine reduce by an exact multiple of pi.
pub(super) fn resolved_longitude(lon_rad: f64) -> f64 {
    if lon_rad.is_finite() && lon_rad.abs() >= UNRESOLVED_LONGITUDE_RAD {
        libm::atan2(libm::sin(lon_rad), libm::cos(lon_rad))
    } else {
        lon_rad
    }
}

/// A longitude in degrees times PROJ's `DEG_TO_RAD`. Where the product is
/// [`UNRESOLVED_LONGITUDE_RAD`] or more, whole turns are taken off in degrees
/// first, which is exact.
pub(super) fn proj_longitude_rad(lon_deg: f64) -> f64 {
    let lon_rad = lon_deg * PROJ_DEG_TO_RAD;
    if lon_rad.is_finite() && lon_rad.abs() >= UNRESOLVED_LONGITUDE_RAD {
        lon_deg % 360.0 * PROJ_DEG_TO_RAD
    } else {
        lon_rad
    }
}

/// Normalize a longitude in degrees to the half-open interval `[-180, 180)`.
fn normalize_longitude_deg(lon_deg: f64) -> f64 {
    let wrapped = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    // rem_euclid can yield +180.0 for inputs at the boundary; fold it to -180.0.
    if wrapped >= 180.0 {
        wrapped - 360.0
    } else {
        wrapped
    }
}

/// Geoid undulation `N` (metres above the WGS84 ellipsoid) at a geodetic
/// position in radians, from the embedded EGM96 1-degree global grid.
///
/// Latitude is positive north, longitude positive east, both in radians. The
/// same lookup as [`egm96_undulation`]. For the full-resolution model load the
/// official `WW15MGH.DAC` via [`GeoidGrid::from_egm96_dac`].
pub fn geoid_undulation(lat_rad: f64, lon_rad: f64) -> f64 {
    egm96_undulation(lat_rad, lon_rad)
}

/// Batch geoid undulation lookup against the embedded EGM96 1-degree global
/// grid.
///
/// Each input tuple is `(lat_rad, lon_rad)`, with latitude positive north and
/// longitude positive east. Output element `i` is exactly the scalar
/// [`geoid_undulation`] result for input element `i`.
pub fn geoid_undulations_rad(points_rad: &[(f64, f64)]) -> Vec<f64> {
    egm96_undulations_rad(points_rad)
}

/// Batch geoid undulation lookup against the embedded EGM96 1-degree global
/// grid.
///
/// Each input tuple is `(lat_deg, lon_deg)`, with latitude positive north and
/// longitude positive east.
pub fn geoid_undulations_deg(points_deg: &[(f64, f64)]) -> Vec<f64> {
    egm96_undulations_deg(points_deg)
}

/// Orthometric height `H = h - N` (metres above mean sea level) from an
/// ellipsoidal height and a geodetic position in radians, using the embedded
/// EGM96 1-degree model. The same conversion as [`egm96_orthometric_height_m`].
pub fn orthometric_height_m(ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    egm96_orthometric_height_m(ellipsoidal_height_m, lat_rad, lon_rad)
}

/// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
/// orthometric height and a geodetic position in radians, using the embedded
/// EGM96 1-degree model. The same conversion as [`egm96_ellipsoidal_height_m`].
pub fn ellipsoidal_height_m(orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    egm96_ellipsoidal_height_m(orthometric_height_m, lat_rad, lon_rad)
}

/// Geoid undulation `N` (metres above the WGS84 ellipsoid) at a geodetic
/// position in radians, from the coarse built-in 30-degree global grid.
///
/// Its errors reach tens of metres. Use it to test code that takes a geoid,
/// and [`geoid_undulation`] for heights.
pub fn coarse_geoid_undulation(lat_rad: f64, lon_rad: f64) -> f64 {
    builtin_grid().undulation_rad(lat_rad, lon_rad)
}

/// Batch form of [`coarse_geoid_undulation`] for `(lat_rad, lon_rad)` tuples.
pub fn coarse_geoid_undulations_rad(points_rad: &[(f64, f64)]) -> Vec<f64> {
    builtin_grid().undulations_rad(points_rad)
}

/// Batch form of [`coarse_geoid_undulation`] for `(lat_deg, lon_deg)` tuples.
pub fn coarse_geoid_undulations_deg(points_deg: &[(f64, f64)]) -> Vec<f64> {
    builtin_grid().undulations_deg(points_deg)
}

/// Orthometric height `H = h - N` (metres) with the undulation of
/// [`coarse_geoid_undulation`]. Use [`orthometric_height_m`] for heights.
pub fn coarse_orthometric_height_m(ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    ellipsoidal_height_m - coarse_geoid_undulation(lat_rad, lon_rad)
}

/// Ellipsoidal height `h = H + N` (metres) with the undulation of the coarse
/// built-in 30-degree global grid. Use [`ellipsoidal_height_m`] for heights.
///
/// `N` is taken at the longitude reduced with PROJ's `adjlon`, as described
/// for [`GeoidGrid::ellipsoidal_height_rad`].
pub fn coarse_ellipsoidal_height_m(orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    builtin_grid().ellipsoidal_height_rad(orthometric_height_m, lat_rad, lon_rad)
}

/// Orthometric height `H = h - N` (metres above mean sea level) from an
/// ellipsoidal height and a geodetic position in radians, using the embedded
/// GENUINE EGM96 1-degree model via [`egm96_undulation`].
///
/// This is the recommended zero-setup height converter for metre-class datum
/// work; [`orthometric_height_m`] is the same.
pub fn egm96_orthometric_height_m(ellipsoidal_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    ellipsoidal_height_m - egm96_undulation(lat_rad, lon_rad)
}

/// Ellipsoidal height `h = H + N` (metres above the WGS84 ellipsoid) from an
/// orthometric height and a geodetic position in radians, using the embedded
/// GENUINE EGM96 1-degree model through [`GeoidGrid::ellipsoidal_height_rad`]
/// on [`egm96_grid`]. `N` is the [`egm96_undulation`] value at the longitude
/// reduced with PROJ's `adjlon`.
///
/// This is the recommended zero-setup height converter for metre-class datum
/// work; [`ellipsoidal_height_m`] is the same.
pub fn egm96_ellipsoidal_height_m(orthometric_height_m: f64, lat_rad: f64, lon_rad: f64) -> f64 {
    egm96_grid().ellipsoidal_height_rad(orthometric_height_m, lat_rad, lon_rad)
}

/// Latitude record count of the NGA EGM96 `WW15MGH.DAC` 15-arcminute grid.
const EGM96_DAC_N_LAT: usize = 721;
/// Longitude sample count per record of the NGA EGM96 `WW15MGH.DAC` grid.
const EGM96_DAC_N_LON: usize = 1440;

/// Byte length of a GTX header (four big-endian f64 fields and two i32 fields).
const PROJ_EGM96_GTX_HEADER_BYTES: usize = 40;
/// Latitude row count of PROJ's EGM96 15-arcminute GTX grid.
const PROJ_EGM96_GTX_N_LAT: usize = 721;
/// Longitude column count of PROJ's EGM96 15-arcminute GTX grid.
const PROJ_EGM96_GTX_N_LON: usize = 1440;
/// PROJ 9.3.0's `DEG_TO_RAD` binary64 constant from `proj_internal.h`.
pub(crate) const PROJ_DEG_TO_RAD: f64 = 0.017453292519943296;

fn read_be_f64(bytes: &[u8], offset: usize) -> f64 {
    f64::from_be_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("validated GTX header length"),
    )
}

fn read_be_i32(bytes: &[u8], offset: usize) -> i32 {
    i32::from_be_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("validated GTX header length"),
    )
}

/// Latitude row count of the NGA EGM2008 1-arcminute raster.
const EGM2008_1_MIN_N_LAT: usize = 10801;
/// Longitude column count of the NGA EGM2008 1-arcminute raster.
const EGM2008_1_MIN_N_LON: usize = 21600;
/// Latitude row count of the NGA EGM2008 2.5-arcminute raster.
const EGM2008_2P5_MIN_N_LAT: usize = 4321;
/// Longitude column count of the NGA EGM2008 2.5-arcminute raster.
const EGM2008_2P5_MIN_N_LON: usize = 8640;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RasterEndian {
    Little,
    Big,
}

impl RasterEndian {
    fn read_u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }

    fn read_f32(self, bytes: [u8; 4]) -> f32 {
        match self {
            Self::Little => f32::from_le_bytes(bytes),
            Self::Big => f32::from_be_bytes(bytes),
        }
    }
}

fn parse_egm2008_raster_values(
    bytes: &[u8],
    window: Egm2008RasterWindow,
) -> Result<Vec<f64>, GeoidError> {
    let row_value_bytes = window
        .n_lon
        .checked_mul(4)
        .ok_or_else(|| GeoidError::Parse {
            reason: "EGM2008 row byte count overflows".to_string(),
        })?;
    let row_record_bytes = row_value_bytes
        .checked_add(8)
        .ok_or_else(|| GeoidError::Parse {
            reason: "EGM2008 record byte count overflows".to_string(),
        })?;
    let expected = window
        .n_lat
        .checked_mul(row_record_bytes)
        .ok_or_else(|| GeoidError::Parse {
            reason: "EGM2008 raster byte count overflows".to_string(),
        })?;
    if bytes.len() != expected {
        return Err(GeoidError::Parse {
            reason: format!(
                "EGM2008 raster window must be {expected} bytes ({} x {} REAL*4 row records), got {}",
                window.n_lat,
                window.n_lon,
                bytes.len()
            ),
        });
    }

    let row_marker = u32::try_from(row_value_bytes).map_err(|_| GeoidError::Parse {
        reason: "EGM2008 row marker exceeds u32".to_string(),
    })?;
    let endian = detect_egm2008_endian(bytes, row_marker)?;
    let mut values_m = vec![0.0f64; window.n_lat * window.n_lon];
    for src_row in 0..window.n_lat {
        let row_off = src_row * row_record_bytes;
        let start_marker = endian.read_u32([
            bytes[row_off],
            bytes[row_off + 1],
            bytes[row_off + 2],
            bytes[row_off + 3],
        ]);
        let end_off = row_off + 4 + row_value_bytes;
        let end_marker = endian.read_u32([
            bytes[end_off],
            bytes[end_off + 1],
            bytes[end_off + 2],
            bytes[end_off + 3],
        ]);
        if start_marker != row_marker || end_marker != row_marker {
            return Err(GeoidError::Parse {
                reason: format!(
                    "EGM2008 record {src_row} marker mismatch: start {start_marker}, end {end_marker}, expected {row_marker}"
                ),
            });
        }
        let dst_row = window.n_lat - 1 - src_row;
        for col in 0..window.n_lon {
            let sample_off = row_off + 4 + col * 4;
            let value = endian.read_f32([
                bytes[sample_off],
                bytes[sample_off + 1],
                bytes[sample_off + 2],
                bytes[sample_off + 3],
            ]);
            let index = dst_row * window.n_lon + col;
            if !value.is_finite() {
                return Err(GeoidError::NonFiniteValue { index });
            }
            values_m[index] = f64::from(value);
        }
    }
    Ok(values_m)
}

fn detect_egm2008_endian(bytes: &[u8], row_marker: u32) -> Result<RasterEndian, GeoidError> {
    if bytes.len() < 4 {
        return Err(GeoidError::Parse {
            reason: "EGM2008 raster is too short for a record marker".to_string(),
        });
    }
    let first = [bytes[0], bytes[1], bytes[2], bytes[3]];
    let little = u32::from_le_bytes(first) == row_marker;
    let big = u32::from_be_bytes(first) == row_marker;
    match (little, big) {
        (true, false) => Ok(RasterEndian::Little),
        (false, true) => Ok(RasterEndian::Big),
        (true, true) => Err(GeoidError::Parse {
            reason: "EGM2008 record marker has ambiguous byte order".to_string(),
        }),
        (false, false) => Err(GeoidError::Parse {
            reason: format!("EGM2008 first record marker does not match {row_marker}"),
        }),
    }
}

/// Latitude row count of the embedded genuine EGM96 1-degree grid.
const EGM96_1DEG_N_LAT: usize = 181;
/// Longitude column count of the embedded genuine EGM96 1-degree grid.
const EGM96_1DEG_N_LON: usize = 360;

// Provenance of the embedded EGM96 1-degree undulation grid
// (`egm96_geoid_1deg.bin`):
//
// Source model: EGM96 (Earth Gravitational Model 1996), the joint NIMA (now
// NGA) / NASA GSFC / Ohio State University global geopotential model. The geoid
// undulation grid is a work of the U.S. Government and is in the public domain;
// NGA distributes it without restriction. See THIRD-PARTY-NOTICES.md.
//
// Origin file: the official NGA 15-arcminute binary grid `WW15MGH.DAC`
// (721 x 1440 big-endian INTEGER*2 centimetres, north-to-south records,
// longitude 0..359.75 E), obtained from the public OpenSGeo PROJ vdatum mirror
// (download.osgeo.org/proj/vdatum/egm96_15/). `egm96_geoid_1deg.bin` is that
// grid decimated to a 1-degree lattice: each sample is the exact `WW15MGH.DAC`
// value at the corresponding integer-degree node (no resampling or smoothing -
// 1 degree is an integer multiple of the 0.25-degree source spacing), so every
// value is a genuine EGM96 undulation, not a fabricated or fitted figure. The
// packed format is 181 x 360 big-endian INTEGER*2 centimetres in
// latitude-ascending (-90..+90), longitude-ascending (0..359 E) row-major order.
// Decimating to 1 degree keeps the embedded data tractable (~127 KB) while its
// bilinear lookup tracks the full 15-arcminute grid to ~0.4 m RMS.

/// Bytes of the embedded genuine EGM96 1-degree undulation grid (big-endian
/// int16 centimetres, latitude-ascending, longitude-ascending row-major).
const EGM96_1DEG_BYTES: &[u8] = include_bytes!("egm96_geoid_1deg.bin");

/// The embedded genuine EGM96 1-degree global geoid, decoded once on first use.
///
/// See [`egm96_undulation`] for the recommended scalar entry point and the
/// module docs for the accuracy tiers.
pub fn egm96_grid() -> &'static GeoidGrid {
    static GRID: OnceLock<GeoidGrid> = OnceLock::new();
    GRID.get_or_init(|| {
        assert_eq!(
            EGM96_1DEG_BYTES.len(),
            EGM96_1DEG_N_LAT * EGM96_1DEG_N_LON * 2,
            "embedded EGM96 1-degree grid has the wrong byte length"
        );
        let mut values_m = vec![0.0f64; EGM96_1DEG_N_LAT * EGM96_1DEG_N_LON];
        for (k, value) in values_m.iter_mut().enumerate() {
            let cm = i16::from_be_bytes([EGM96_1DEG_BYTES[k * 2], EGM96_1DEG_BYTES[k * 2 + 1]]);
            *value = f64::from(cm) / 100.0;
        }
        GeoidGrid::new(
            -90.0,
            0.0,
            1.0,
            1.0,
            EGM96_1DEG_N_LAT,
            EGM96_1DEG_N_LON,
            values_m,
        )
        .expect("embedded EGM96 1-degree grid is well-formed")
        .with_reference(GeoidReference::egm96())
    })
}

/// Geoid undulation `N` (metres above the WGS84 ellipsoid) at a geodetic
/// position in radians, from the embedded GENUINE EGM96 1-degree global grid.
///
/// Latitude is positive north, longitude positive east, both in radians. This is
/// the recommended zero-setup default for metre-class datum work: its bilinear
/// lookup agrees with the full 15-arcminute EGM96 grid to ~0.4 m RMS. For the
/// full-resolution model load the official `WW15MGH.DAC` via
/// [`GeoidGrid::from_egm96_dac`]. [`geoid_undulation`] is the same lookup.
pub fn egm96_undulation(lat_rad: f64, lon_rad: f64) -> f64 {
    egm96_grid().undulation_rad(lat_rad, lon_rad)
}

/// Batch geoid undulation lookup against the embedded GENUINE EGM96 1-degree
/// global grid.
///
/// Each input tuple is `(lat_rad, lon_rad)`, with latitude positive north and
/// longitude positive east. Output element `i` is exactly the scalar
/// [`egm96_undulation`] result for input element `i`.
pub fn egm96_undulations_rad(points_rad: &[(f64, f64)]) -> Vec<f64> {
    egm96_grid().undulations_rad(points_rad)
}

/// Batch geoid undulation lookup against the embedded GENUINE EGM96 1-degree
/// global grid.
///
/// Each input tuple is `(lat_deg, lon_deg)`, with latitude positive north and
/// longitude positive east.
pub fn egm96_undulations_deg(points_deg: &[(f64, f64)]) -> Vec<f64> {
    egm96_grid().undulations_deg(points_deg)
}

/// The coarse 30-degree built-in global geoid, built once on first use.
fn builtin_grid() -> &'static GeoidGrid {
    static GRID: OnceLock<GeoidGrid> = OnceLock::new();
    GRID.get_or_init(|| {
        GeoidGrid::new(
            -90.0,
            -180.0,
            30.0,
            30.0,
            BUILTIN_N_LAT,
            BUILTIN_N_LON,
            BUILTIN_VALUES_M.to_vec(),
        )
        .expect("built-in geoid grid is well-formed")
        .with_reference(GeoidReference::new(
            GeoidReferenceFrame::Wgs84,
            VerticalDatum::Unspecified,
        ))
    })
}

const BUILTIN_N_LAT: usize = 7; // latitudes -90, -60, -30, 0, 30, 60, 90
const BUILTIN_N_LON: usize = 13; // longitudes -180 .. 180 step 30 (col 0 == col 12)

/// A COARSE 30-degree global geoid undulation field (metres). Row-major, latitude
/// ascending then longitude ascending. The values approximate the large-scale
/// EGM character (Gulf of Guinea / North Atlantic / New Guinea highs, the Indian
/// Ocean low, polar offsets); they are NOT survey-grade. The first and last
/// longitude columns coincide on the antimeridian so the global wrap is
/// continuous.
#[rustfmt::skip]
const BUILTIN_VALUES_M: [f64; BUILTIN_N_LAT * BUILTIN_N_LON] = [
    // lat = -90 (south pole)
    -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0,
    // lat = -60
    -15.0, -20.0, -25.0, -10.0,   5.0,  15.0,  20.0,  10.0,   0.0,  -5.0, -10.0, -12.0, -15.0,
    // lat = -30
     20.0,  10.0,  -5.0, -25.0, -15.0,   5.0,  25.0,  30.0,  20.0,  35.0,  40.0,  25.0,  20.0,
    // lat = 0 (equator)
    -10.0, -20.0, -15.0,  -8.0,  -5.0,   5.0,  17.0,  10.0, -30.0, -60.0,  30.0,  55.0, -10.0,
    // lat = 30
      5.0,   0.0, -15.0, -10.0, -40.0,  50.0,  45.0,  20.0, -25.0, -45.0,   0.0,  20.0,   5.0,
    // lat = 60
      0.0, -10.0, -20.0, -35.0, -20.0,  60.0,  45.0,  25.0,  10.0,  -5.0, -15.0,  -5.0,   0.0,
    // lat = 90 (north pole)
     13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,  13.0,
];

#[cfg(test)]
mod tests {
    //! EGM96 and EGM2008 grid interpolation checks.

    use super::*;

    #[derive(Clone, Copy)]
    struct ProjGeoidFixture {
        lat_deg: f64,
        lon_deg: f64,
        undulation_m: f64,
    }

    const EGM2008_NORCAL_CROP_BYTES: &[u8] =
        include_bytes!("../tests/fixtures/geoid/egm2008_25_norcal_crop.bin");
    const PROJ_EGM96_930_DENSE_BYTES: &[u8] =
        include_bytes!("../tests/fixtures/geoid/proj_egm96_930_dense.bin");

    const PROJ_EGM96_FIXTURES: &[ProjGeoidFixture] = &[
        ProjGeoidFixture {
            lat_deg: 0.000000,
            lon_deg: 0.000000,
            undulation_m: 17.161579132080,
        },
        ProjGeoidFixture {
            lat_deg: 0.000000,
            lon_deg: 80.000000,
            undulation_m: -102.687904357910,
        },
        ProjGeoidFixture {
            lat_deg: 60.000000,
            lon_deg: -30.000000,
            undulation_m: 63.799266815186,
        },
        ProjGeoidFixture {
            lat_deg: 45.625000,
            lon_deg: 12.375000,
            undulation_m: 44.181870460510,
        },
        ProjGeoidFixture {
            lat_deg: 0.125000,
            lon_deg: 179.875000,
            undulation_m: 21.099070549011,
        },
        ProjGeoidFixture {
            lat_deg: 0.125000,
            lon_deg: -179.875000,
            undulation_m: 20.864660263062,
        },
        ProjGeoidFixture {
            lat_deg: -10.500000,
            lon_deg: 179.990000,
            undulation_m: 38.607539978027,
        },
        ProjGeoidFixture {
            lat_deg: -10.500000,
            lon_deg: -179.990000,
            undulation_m: 38.540365447998,
        },
        ProjGeoidFixture {
            lat_deg: 89.875000,
            lon_deg: 45.000000,
            undulation_m: 13.639517307281,
        },
        ProjGeoidFixture {
            lat_deg: -89.875000,
            lon_deg: 123.625000,
            undulation_m: -29.676423549652,
        },
        ProjGeoidFixture {
            lat_deg: 37.774900,
            lon_deg: -122.419400,
            undulation_m: -32.242452185586,
        },
    ];

    // Real EGM96 15-arcminute node values, rounded to the centimetre grid the
    // NGA `WW15MGH.DAC` format stores. The sparse test grid writes only these
    // nodes into an otherwise-zero DAC-sized byte buffer; each oracle point
    // above falls in a cell whose four corners are present here. This avoids
    // committing the full 2 MB grid while still checking node registration,
    // antimeridian wrap, pole-row handling, and bilinear cell selection against
    // PROJ-derived values. The largest measured PROJ-vs-DAC-centimetre
    // difference in these fixtures is 0.0032 m.
    const SPARSE_EGM96_DAC_NODES_CM: &[(f64, f64, i16)] = &[
        (-90.00, 123.50, -2953),
        (-90.00, 123.75, -2953),
        (-89.75, 123.50, -2982),
        (-89.75, 123.75, -2982),
        (-10.50, 179.75, 3919),
        (-10.50, 180.00, 3858),
        (-10.50, 180.25, 3751),
        (-10.25, 179.75, 3733),
        (-10.25, 180.00, 3697),
        (-10.25, 180.25, 3611),
        (0.00, 0.00, 1716),
        (0.00, 0.25, 1708),
        (0.00, 80.00, -10269),
        (0.00, 80.25, -10255),
        (0.00, 179.75, 2138),
        (0.00, 180.00, 2115),
        (0.00, 180.25, 2095),
        (0.25, 0.00, 1719),
        (0.25, 0.25, 1711),
        (0.25, 80.00, -10286),
        (0.25, 80.25, -10276),
        (0.25, 179.75, 2109),
        (0.25, 180.00, 2078),
        (0.25, 180.25, 2058),
        (37.75, 237.50, -3237),
        (37.75, 237.75, -3204),
        (38.00, 237.50, -3211),
        (38.00, 237.75, -3200),
        (45.50, 12.25, 4398),
        (45.50, 12.50, 4355),
        (45.75, 12.25, 4498),
        (45.75, 12.50, 4421),
        (60.00, 330.00, 6380),
        (60.00, 330.25, 6400),
        (60.25, 330.00, 6365),
        (60.25, 330.25, 6388),
        (89.75, 45.00, 1367),
        (89.75, 45.25, 1367),
        (90.00, 45.00, 1361),
        (90.00, 45.25, 1361),
    ];

    fn sparse_egm96_dac_bytes() -> Vec<u8> {
        let mut bytes = vec![0u8; super::EGM96_DAC_N_LAT * super::EGM96_DAC_N_LON * 2];
        for &(lat_deg, lon_east_deg, cm) in SPARSE_EGM96_DAC_NODES_CM {
            let record = ((90.0 - lat_deg) / 0.25).round() as usize;
            let col = (lon_east_deg.rem_euclid(360.0) / 0.25).round() as usize;
            assert!(record < super::EGM96_DAC_N_LAT);
            assert!(col < super::EGM96_DAC_N_LON);
            let off = (record * super::EGM96_DAC_N_LON + col) * 2;
            bytes[off..off + 2].copy_from_slice(&cm.to_be_bytes());
        }
        bytes
    }

    fn egm2008_norcal_window() -> Egm2008RasterWindow {
        Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 37.0, -123.0, 25, 25)
            .expect("EGM2008 crop window")
    }

    fn egm2008_test_raster_bytes(
        window: Egm2008RasterWindow,
        little_endian: bool,
        value: impl Fn(usize, usize) -> f32,
    ) -> Vec<u8> {
        let row_value_bytes = window.n_lon() * 4;
        let mut bytes = Vec::with_capacity(window.n_lat() * (row_value_bytes + 8));
        for src_row in 0..window.n_lat() {
            if little_endian {
                bytes.extend_from_slice(&(row_value_bytes as u32).to_le_bytes());
            } else {
                bytes.extend_from_slice(&(row_value_bytes as u32).to_be_bytes());
            }
            for col in 0..window.n_lon() {
                let sample = value(src_row, col);
                if little_endian {
                    bytes.extend_from_slice(&sample.to_le_bytes());
                } else {
                    bytes.extend_from_slice(&sample.to_be_bytes());
                }
            }
            if little_endian {
                bytes.extend_from_slice(&(row_value_bytes as u32).to_le_bytes());
            } else {
                bytes.extend_from_slice(&(row_value_bytes as u32).to_be_bytes());
            }
        }
        bytes
    }

    /// Size of one dense-fixture point record: longitude, latitude, and the
    /// `-ffp-contract=off` and `-ffp-contract=on` undulations as `u64` bits.
    const PROJ_EGM96_930_DENSE_RECORD: usize = 32;

    fn sparse_proj_egm96_gtx_from_dense_fixture() -> (Vec<u8>, usize, usize) {
        assert_eq!(&PROJ_EGM96_930_DENSE_BYTES[..8], b"SIDGE932");
        let node_count = u32::from_be_bytes(
            PROJ_EGM96_930_DENSE_BYTES[8..12]
                .try_into()
                .expect("fixture node count"),
        ) as usize;
        let point_count = u32::from_be_bytes(
            PROJ_EGM96_930_DENSE_BYTES[12..16]
                .try_into()
                .expect("fixture point count"),
        ) as usize;
        let point_offset = 16 + node_count * 8;
        assert_eq!(
            PROJ_EGM96_930_DENSE_BYTES.len(),
            point_offset + point_count * PROJ_EGM96_930_DENSE_RECORD
        );

        let mut gtx = vec![
            0u8;
            super::PROJ_EGM96_GTX_HEADER_BYTES
                + super::PROJ_EGM96_GTX_N_LAT * super::PROJ_EGM96_GTX_N_LON * 4
        ];
        gtx[0..8].copy_from_slice(&(-90.0f64).to_be_bytes());
        gtx[8..16].copy_from_slice(&(-180.0f64).to_be_bytes());
        gtx[16..24].copy_from_slice(&0.25f64.to_be_bytes());
        gtx[24..32].copy_from_slice(&0.25f64.to_be_bytes());
        gtx[32..36].copy_from_slice(&(super::PROJ_EGM96_GTX_N_LAT as i32).to_be_bytes());
        gtx[36..40].copy_from_slice(&(super::PROJ_EGM96_GTX_N_LON as i32).to_be_bytes());

        for record in PROJ_EGM96_930_DENSE_BYTES[16..point_offset]
            .as_chunks::<8>()
            .0
        {
            let index = u32::from_be_bytes(record[..4].try_into().expect("fixture node index"));
            let offset = super::PROJ_EGM96_GTX_HEADER_BYTES + index as usize * 4;
            gtx[offset..offset + 4].copy_from_slice(&record[4..8]);
        }
        (gtx, point_offset, point_count)
    }

    /// PROJ's radian indexing can place a node a rounding error inside a
    /// neighbouring cell, so a node lookup lands within rounding of the sample;
    /// PROJ 9.3.0 returns 17.000000000000007 at the (0, 0) node, and
    /// `coarse_grid_matches_proj_930_on_its_gtx` pins the node lookups' bits.
    #[test]
    fn builtin_node_lookups_land_within_rounding_of_the_samples() {
        let near = |got: f64, want: f64| (got - want).abs() <= 1.0e-12;
        // (lat 0, lon 0) is the Gulf of Guinea node, a documented +17 m sample.
        assert!(near(coarse_geoid_undulation(0.0, 0.0), 17.0));
        // (lat 0, lon 90 deg) is the Indian Ocean low node.
        assert!(near(
            coarse_geoid_undulation(0.0, 90.0_f64.to_radians()),
            -60.0
        ));
        // (lat 60 N, lon -30 deg) is the North Atlantic / Iceland high node.
        assert!(near(
            coarse_geoid_undulation(60.0_f64.to_radians(), (-30.0_f64).to_radians()),
            60.0
        ));
    }

    #[test]
    fn builtin_captures_major_geoid_features_by_sign() {
        // The Indian Ocean is the global geoid low: undulation is strongly negative.
        let indian_ocean = coarse_geoid_undulation(0.0, 80.0_f64.to_radians());
        assert!(indian_ocean < -20.0, "indian ocean N = {indian_ocean}");
        // The North Atlantic is a geoid high: undulation is positive.
        let north_atlantic =
            coarse_geoid_undulation(55.0_f64.to_radians(), (-25.0_f64).to_radians());
        assert!(north_atlantic > 20.0, "north atlantic N = {north_atlantic}");
    }

    #[test]
    fn bilinear_midpoint_is_the_corner_average() {
        let grid = GeoidGrid::new(0.0, 0.0, 10.0, 10.0, 2, 2, vec![1.0, 3.0, 5.0, 11.0]).unwrap();
        // Cell-center: equal weight to all four corners -> their mean.
        let center = grid.undulation_deg(5.0, 5.0);
        assert!((center - (1.0 + 3.0 + 5.0 + 11.0) / 4.0).abs() <= 1.0e-12);
        // Edge midpoints interpolate along one axis only.
        assert!((grid.undulation_deg(0.0, 5.0) - 2.0).abs() <= 1.0e-12);
        assert!((grid.undulation_deg(5.0, 0.0) - 3.0).abs() <= 1.0e-12);
        // Corners return the node values exactly.
        assert_eq!(grid.undulation_deg(0.0, 0.0), 1.0);
        assert_eq!(grid.undulation_deg(10.0, 10.0), 11.0);
    }

    #[test]
    fn bilinear_interpolates_a_constant_at_the_finite_limit() {
        let grid = GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![f64::MAX; 4]).unwrap();
        let coordinate = 0.2 * PROJ_DEG_TO_RAD;
        let point = (coordinate, coordinate);
        assert_eq!(
            grid.undulation_rad(point.0, point.1).to_bits(),
            f64::MAX.to_bits()
        );
        assert_eq!(
            grid.undulations_rad(&[point])[0].to_bits(),
            f64::MAX.to_bits()
        );
        assert_eq!(
            grid.orthometric_height_rad(0.0, point.0, point.1).to_bits(),
            (-f64::MAX).to_bits()
        );
        assert_eq!(
            grid.ellipsoidal_height_rad(0.0, point.0, point.1).to_bits(),
            f64::MAX.to_bits()
        );
    }

    #[test]
    fn global_grid_wraps_across_the_antimeridian() {
        // A global grid whose +180 column equals its -180 column interpolates
        // continuously across the seam: two points a hair either side of the
        // antimeridian return nearly the same undulation (no discontinuity).
        let east = coarse_geoid_undulation(0.0, 179.999_f64.to_radians());
        let west = coarse_geoid_undulation(0.0, (-179.999_f64).to_radians());
        assert!((east - west).abs() < 0.01, "seam jump: {east} vs {west}");
        // The antimeridian node itself is -10 m on the equator row.
        assert!((east - (-10.0)).abs() < 0.05, "east seam N = {east}");
        assert!((west - (-10.0)).abs() < 0.05, "west seam N = {west}");
        // Exactly +180 and -180 are the same physical meridian. PROJ's radian
        // indexing can land +180 a rounding error inside the cell west of the
        // seam, so the two agree to rounding; their bits are pinned by
        // `coarse_grid_matches_proj_930_on_its_gtx`.
        let plus = coarse_geoid_undulation(0.0, 180.0_f64.to_radians());
        let minus = coarse_geoid_undulation(0.0, (-180.0_f64).to_radians());
        assert!((plus - minus).abs() <= 1.0e-12, "{plus} vs {minus}");
        assert!((plus - (-10.0)).abs() <= 1.0e-12, "{plus}");
    }

    #[test]
    fn orthometric_height_subtracts_undulation() {
        let lat = 0.0;
        let lon = 0.0;
        let n = coarse_geoid_undulation(lat, lon);
        assert!((n - 17.0).abs() <= 1.0e-12, "{n}");
        // h = 117 m ellipsoidal -> H = 117 - N, about 100 m above mean sea level.
        assert_eq!(
            coarse_orthometric_height_m(117.0, lat, lon).to_bits(),
            (117.0 - n).to_bits()
        );
        // H = 100 m orthometric -> h = 100 + N, about 117 m ellipsoidal.
        assert_eq!(
            coarse_ellipsoidal_height_m(100.0, lat, lon).to_bits(),
            (100.0 + n).to_bits()
        );
    }

    #[test]
    fn egm96_height_converters_use_the_egm96_undulation() {
        // A known point well away from the coarse-grid agreement; the egm96
        // converters must subtract/add the genuine EGM96 1-degree undulation, not
        // the coarse 30-degree built-in.
        let lat = 37.0_f64.to_radians();
        let lon = (-122.0_f64).to_radians();
        let n = egm96_undulation(lat, lon);
        let h = 250.0;
        let big_h = egm96_orthometric_height_m(h, lat, lon);
        assert_eq!(big_h, h - n);
        assert_eq!(egm96_ellipsoidal_height_m(big_h, lat, lon), big_h + n);
        // The egm96 path differs from the coarse path here (different model).
        assert_ne!(
            egm96_orthometric_height_m(h, lat, lon),
            coarse_orthometric_height_m(h, lat, lon)
        );
    }

    #[test]
    fn plain_functions_read_the_egm96_grid() {
        let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let points_deg = [
            (0.0, 0.0),
            (16.775_833, -3.009_444),
            (-45.5, 545.0),
            (90.0, 12.0),
        ];
        let points_rad =
            points_deg.map(|(lat, lon): (f64, f64)| (lat.to_radians(), lon.to_radians()));
        assert_eq!(
            bits(geoid_undulations_deg(&points_deg)),
            bits(egm96_undulations_deg(&points_deg))
        );
        assert_eq!(
            bits(geoid_undulations_rad(&points_rad)),
            bits(egm96_undulations_rad(&points_rad))
        );
        for (lat, lon) in points_rad {
            for (plain, egm96) in [
                (geoid_undulation(lat, lon), egm96_undulation(lat, lon)),
                (
                    orthometric_height_m(100.0, lat, lon),
                    egm96_orthometric_height_m(100.0, lat, lon),
                ),
                (
                    ellipsoidal_height_m(100.0, lat, lon),
                    egm96_ellipsoidal_height_m(100.0, lat, lon),
                ),
            ] {
                assert_eq!(plain.to_bits(), egm96.to_bits());
            }
        }
    }

    #[test]
    fn batch_undulation_entries_match_scalar_lookup() {
        let points_deg = [(0.0, 0.0), (45.625, 12.375), (0.125, -179.875)];
        let got_deg = egm96_undulations_deg(&points_deg);
        let expected_deg: Vec<f64> = points_deg
            .iter()
            .map(|&(lat, lon)| egm96_grid().undulation_deg(lat, lon))
            .collect();
        assert_eq!(got_deg, expected_deg);

        let points_rad: Vec<(f64, f64)> = points_deg
            .iter()
            .map(|&(lat, lon)| (lat.to_radians(), lon.to_radians()))
            .collect();
        let got_rad = egm96_undulations_rad(&points_rad);
        let expected_rad: Vec<f64> = points_rad
            .iter()
            .map(|&(lat, lon)| egm96_undulation(lat, lon))
            .collect();
        assert_eq!(got_rad, expected_rad);

        assert_eq!(
            geoid_undulations_deg(&points_deg),
            points_deg
                .iter()
                .map(|&(lat, lon)| geoid_undulation(lat.to_radians(), lon.to_radians()))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            coarse_geoid_undulations_deg(&points_deg),
            points_deg
                .iter()
                .map(|&(lat, lon)| coarse_geoid_undulation(lat.to_radians(), lon.to_radians()))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn from_text_round_trips_a_grid() {
        let text = "\
# coarse 2x3 regional grid
# lat_min lon_min dlat dlon n_lat n_lon
10.0 20.0 5.0 5.0 2 3
  1.0  2.0  3.0   # lat 10 row
  4.0  5.0  6.0   # lat 15 row
";
        let grid = GeoidGrid::from_text(text).expect("parse grid");
        assert_eq!(grid.undulation_deg(10.0, 20.0), 1.0);
        // PROJ's radian indexing puts the northeast node a rounding error
        // inside the cell below it.
        assert!((grid.undulation_deg(15.0, 30.0) - 6.0).abs() <= 1.0e-12);
        // Cell center of the lower-left cell -> mean of the four corners.
        let center = grid.undulation_deg(12.5, 22.5);
        assert!((center - (1.0 + 2.0 + 4.0 + 5.0) / 4.0).abs() <= 1.0e-12);
        // A regional grid clamps rather than wraps outside its longitude span.
        assert_eq!(
            grid.undulation_deg(10.0, 0.0),
            grid.undulation_deg(10.0, 20.0)
        );
    }

    #[test]
    fn from_text_rejects_short_data() {
        let text = "0.0 0.0 1.0 1.0 2 2\n1.0 2.0 3.0\n";
        assert_eq!(
            GeoidGrid::from_text(text),
            Err(GeoidError::InvalidDimensions {
                expected: 4,
                found: 3
            })
        );
    }

    #[test]
    fn from_egm2008_raster_window_decodes_little_and_big_endian_records() {
        let d = Egm2008GridSpacing::TwoPointFiveMinute.degrees();
        let window =
            Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 10.0, 20.0, 2, 3)
                .expect("EGM2008 test window");
        for little_endian in [true, false] {
            let bytes = egm2008_test_raster_bytes(window, little_endian, |src_row, col| {
                (src_row * 10 + col) as f32
            });
            let grid =
                GeoidGrid::from_egm2008_raster_window(&bytes, window).expect("parse EGM2008");
            assert_eq!(grid.undulation_deg(10.0, 20.0), 10.0);
            assert!((grid.undulation_deg(10.0 + d, 20.0 + 2.0 * d) - 2.0).abs() <= 1.0e-12);
            assert!((grid.undulation_deg(10.0 + 0.5 * d, 20.0 + d) - 6.0).abs() <= 1.0e-12);
        }
    }

    #[test]
    fn from_egm2008_raster_rejects_bad_record_layout() {
        assert!(matches!(
            GeoidGrid::from_egm2008_raster(
                EGM2008_NORCAL_CROP_BYTES,
                Egm2008GridSpacing::TwoPointFiveMinute,
            ),
            Err(GeoidError::Parse { .. })
        ));

        let window = egm2008_norcal_window();
        let mut bytes = EGM2008_NORCAL_CROP_BYTES.to_vec();
        bytes[0] = 0;
        assert!(matches!(
            GeoidGrid::from_egm2008_raster_window(&bytes, window),
            Err(GeoidError::Parse { .. })
        ));
    }

    /// The crop is evaluated by PROJ from a GTX file whose western edge is
    /// -123 degrees, including at longitudes one turn east or west of it. The
    /// same bytes described with a western edge of 237 degrees give the same
    /// bits: PROJ reads a GTX origin at or beyond 180 degrees one turn further
    /// west.
    #[test]
    fn egm2008_crop_matches_proj_oracle() {
        let grid = GeoidGrid::from_egm2008_raster_window(
            EGM2008_NORCAL_CROP_BYTES,
            egm2008_norcal_window(),
        )
        .expect("parse EGM2008 crop");
        let east_window =
            Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 37.0, 237.0, 25, 25)
                .unwrap();
        let east_of_180 =
            GeoidGrid::from_egm2008_raster_window(EGM2008_NORCAL_CROP_BYTES, east_window)
                .expect("parse EGM2008 crop east of 180 degrees");
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/geoid/proj_egm2008.json"))
                .unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 13);
        for case in cases {
            let lat = case["lat_deg"].as_f64().unwrap();
            let lon = case["lon_deg"].as_f64().unwrap();
            let expected =
                u64::from_str_radix(case["undulation_bits"].as_str().unwrap(), 16).unwrap();
            for grid in [&grid, &east_of_180] {
                let context = format!("EGM2008 west {} ({lat}, {lon})", grid.lon_min_deg);
                assert_eq!(
                    grid.undulation_deg(lat, lon).to_bits(),
                    expected,
                    "{context}"
                );
                assert_eq!(
                    grid.undulation_rad(lat * PROJ_DEG_TO_RAD, lon * PROJ_DEG_TO_RAD)
                        .to_bits(),
                    expected,
                    "{context}"
                );
                assert_eq!(
                    grid.undulation_proj_rad(
                        lat * PROJ_DEG_TO_RAD,
                        lon * PROJ_DEG_TO_RAD,
                        ProjVgridshiftArithmetic::SeparateMultiplyAdd,
                    )
                    .map(f64::to_bits),
                    Ok(expected),
                    "checked {context}"
                );
            }
        }
    }

    /// Two or more turns east or west of the crop, PROJ's extent test refuses
    /// the longitude, and the default lookups follow PROJ's forward step: the
    /// longitude is reduced with `adjlon`, and the reduced longitude is
    /// evaluated where the extent test places it in the crop. The ellipsoidal
    /// heights take the same `N`. Where `adjlon` puts the longitude outside the
    /// crop, as it puts 598 degrees just east of the -122 degree edge, the
    /// forward step refuses and the defaults clamp to that edge.
    #[test]
    fn egm2008_crop_follows_proj_forward_step_beyond_a_turn() {
        let grid = GeoidGrid::from_egm2008_raster_window(
            EGM2008_NORCAL_CROP_BYTES,
            egm2008_norcal_window(),
        )
        .expect("parse EGM2008 crop");
        let east_window =
            Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 37.0, 237.0, 25, 25)
                .unwrap();
        let east_of_180 =
            GeoidGrid::from_egm2008_raster_window(EGM2008_NORCAL_CROP_BYTES, east_window)
                .expect("parse EGM2008 crop east of 180 degrees");
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/geoid/proj_egm2008.json"))
                .unwrap();
        let cases = fixture["cases_beyond_a_turn"].as_array().unwrap();
        let (mut forward, mut refused) = (0, 0);
        for case in cases {
            let lat = case["lat_deg"].as_f64().unwrap();
            let lon = case["lon_deg"].as_f64().unwrap();
            let (lat_rad, lon_rad) = (lat * PROJ_DEG_TO_RAD, lon * PROJ_DEG_TO_RAD);
            if let Some(bits) = case.get("forward_lon_rad_bits") {
                assert_eq!(
                    proj_adjlon(lon_rad).to_bits(),
                    hex_bits(bits),
                    "({lat}, {lon})"
                );
            }
            let expected = case.get("forward_undulation_bits").map(hex_bits);
            if expected.is_some() {
                forward += 1;
            } else {
                refused += 1;
            }
            for grid in [&grid, &east_of_180] {
                let context = format!("EGM2008 west {} ({lat}, {lon})", grid.lon_min_deg);
                assert_eq!(
                    grid.undulation_proj_rad(
                        lat_rad,
                        lon_rad,
                        ProjVgridshiftArithmetic::SeparateMultiplyAdd,
                    ),
                    Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "longitude" }),
                    "checked {context}"
                );
                let expected =
                    expected.unwrap_or_else(|| grid.undulation_deg(lat, -122.0).to_bits());
                assert_eq!(
                    grid.undulation_deg(lat, lon).to_bits(),
                    expected,
                    "{context}"
                );
                assert_eq!(
                    grid.undulation_rad(lat_rad, lon_rad).to_bits(),
                    expected,
                    "{context}"
                );
                assert_eq!(
                    grid.orthometric_height_deg(0.0, lat, lon).to_bits(),
                    (-f64::from_bits(expected)).to_bits(),
                    "{context}"
                );
                assert_eq!(
                    grid.ellipsoidal_height_deg(0.0, lat, lon).to_bits(),
                    expected,
                    "{context}"
                );
                assert_eq!(
                    grid.ellipsoidal_height_rad(0.0, lat_rad, lon_rad).to_bits(),
                    expected,
                    "{context}"
                );
            }
        }
        assert_eq!((forward, refused), (5, 1));
    }

    #[test]
    fn egm2008_regional_crop_clamps_grid_edges() {
        let grid = GeoidGrid::from_egm2008_raster_window(
            EGM2008_NORCAL_CROP_BYTES,
            egm2008_norcal_window(),
        )
        .expect("parse EGM2008 crop");
        assert_eq!(
            grid.undulation_deg(36.0, -124.0),
            grid.undulation_deg(37.0, -123.0)
        );
        assert_eq!(
            grid.undulation_deg(39.0, -121.0),
            grid.undulation_deg(38.0, -122.0)
        );
    }

    #[test]
    fn egm2008_infinite_latitude_is_not_a_position() {
        // Finite latitudes beyond the window clamp to its edge. An infinite
        // latitude is not a position: the infallible lookups return NaN and
        // the checked lookup returns a typed error.
        let grid = GeoidGrid::from_egm2008_raster_window(
            EGM2008_NORCAL_CROP_BYTES,
            egm2008_norcal_window(),
        )
        .unwrap();
        let lon_deg = -122.5;
        let lon_rad = lon_deg * PROJ_DEG_TO_RAD;
        for lat in [f64::INFINITY, f64::NEG_INFINITY] {
            assert!(grid.undulation_deg(lat, lon_deg).is_nan());
            assert!(grid.undulation_rad(lat, lon_rad).is_nan());
            assert!(grid.undulations_deg(&[(lat, lon_deg)])[0].is_nan());
            assert!(grid.undulations_rad(&[(lat, lon_rad)])[0].is_nan());
            assert!(grid.orthometric_height_deg(10.0, lat, lon_deg).is_nan());
            assert!(grid.ellipsoidal_height_rad(10.0, lat, lon_rad).is_nan());
            assert_eq!(
                grid.undulation_proj_rad(
                    lat,
                    lon_rad,
                    ProjVgridshiftArithmetic::SeparateMultiplyAdd
                ),
                Err(ProjVgridshiftError::NonFiniteCoordinate { field: "latitude" }),
            );
        }
    }

    #[test]
    fn infinite_latitude_is_not_a_position_on_any_grid() {
        let dac = GeoidGrid::from_egm96_dac(&sparse_egm96_dac_bytes()).unwrap();
        let regional = GeoidGrid::from_text("10 20 5 5 2 3\n1 2 3\n4 5 6\n").unwrap();
        let lon_deg = 25.0;
        let lon_rad = lon_deg * PROJ_DEG_TO_RAD;
        for lat in [f64::INFINITY, f64::NEG_INFINITY] {
            assert!(egm96_undulation(lat, lon_rad).is_nan());
            assert!(egm96_undulations_deg(&[(lat, lon_deg)])[0].is_nan());
            assert!(egm96_orthometric_height_m(10.0, lat, lon_rad).is_nan());
            assert!(egm96_ellipsoidal_height_m(10.0, lat, lon_rad).is_nan());
            assert!(geoid_undulation(lat, lon_rad).is_nan());
            assert!(geoid_undulations_deg(&[(lat, lon_deg)])[0].is_nan());
            assert!(orthometric_height_m(10.0, lat, lon_rad).is_nan());
            assert!(ellipsoidal_height_m(10.0, lat, lon_rad).is_nan());
            assert!(coarse_geoid_undulation(lat, lon_rad).is_nan());
            assert!(coarse_geoid_undulations_deg(&[(lat, lon_deg)])[0].is_nan());
            assert!(coarse_orthometric_height_m(10.0, lat, lon_rad).is_nan());
            assert!(coarse_ellipsoidal_height_m(10.0, lat, lon_rad).is_nan());
            for grid in [&dac, &regional] {
                assert!(grid.undulation_deg(lat, lon_deg).is_nan());
                assert!(grid.undulation_rad(lat, lon_rad).is_nan());
                assert!(grid.orthometric_height_deg(10.0, lat, lon_deg).is_nan());
                assert!(grid.ellipsoidal_height_rad(10.0, lat, lon_rad).is_nan());
                assert_eq!(
                    grid.undulation_proj_rad(
                        lat,
                        lon_rad,
                        ProjVgridshiftArithmetic::SeparateMultiplyAdd
                    ),
                    Err(ProjVgridshiftError::NonFiniteCoordinate { field: "latitude" }),
                );
            }
        }
    }

    #[test]
    fn egm2008_regional_default_clamps_canonical_longitudes() {
        let grid = GeoidGrid::from_egm2008_raster_window(
            EGM2008_NORCAL_CROP_BYTES,
            egm2008_norcal_window(),
        )
        .unwrap();
        let east_window =
            Egm2008RasterWindow::new(Egm2008GridSpacing::TwoPointFiveMinute, 37.0, 237.0, 25, 25)
                .unwrap();
        let east_of_180 =
            GeoidGrid::from_egm2008_raster_window(EGM2008_NORCAL_CROP_BYTES, east_window).unwrap();
        let latitude = 37.5;
        let west = grid.undulation_deg(latitude, -123.0).to_bits();
        let east = grid.undulation_deg(latitude, -122.0).to_bits();
        assert_ne!(east, west);
        for grid in [&grid, &east_of_180] {
            for (longitude, expected) in [
                (170.0, east),
                (-190.0, east),
                (180.0, west),
                (-170.0, west),
                (-122.0, east),
                (238.0 + 360.0, east),
                (-123.0, west),
            ] {
                assert_eq!(
                    grid.undulation_deg(latitude, longitude).to_bits(),
                    expected,
                    "west {} at {longitude}",
                    grid.lon_min_deg
                );
                assert_eq!(
                    grid.undulation_rad(latitude * PROJ_DEG_TO_RAD, longitude * PROJ_DEG_TO_RAD)
                        .to_bits(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn checked_proj_rejects_wrapped_longitude_beyond_regional_east_edge() {
        let grid = GeoidGrid::from_egm2008_raster_window(
            EGM2008_NORCAL_CROP_BYTES,
            egm2008_norcal_window(),
        )
        .unwrap();
        let checked = |lon: f64| {
            grid.undulation_proj_rad(
                37.5 * PROJ_DEG_TO_RAD,
                lon * PROJ_DEG_TO_RAD,
                ProjVgridshiftArithmetic::SeparateMultiplyAdd,
            )
        };
        assert!(checked(237.5).is_ok());
        assert_eq!(
            checked(238.01),
            Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "longitude" }),
        );
    }

    #[test]
    fn egm2008_global_longitude_window_wraps_through_shared_kernel() {
        let spacing = Egm2008GridSpacing::TwoPointFiveMinute;
        let d = spacing.degrees();
        let (_, n_lon) = spacing.global_dimensions();
        let window = Egm2008RasterWindow::new(spacing, 0.0, 0.0, 2, n_lon)
            .expect("global-longitude EGM2008 window");
        let bytes = egm2008_test_raster_bytes(window, true, |_, col| {
            if col == 0 {
                100.0
            } else if col == n_lon - 1 {
                200.0
            } else {
                10.0
            }
        });
        let grid =
            GeoidGrid::from_egm2008_raster_window(&bytes, window).expect("parse EGM2008 wrap");

        assert_eq!(grid.undulation_deg(0.0, 360.0), 100.0);
        assert_eq!(grid.undulation_deg(0.0, -0.5 * d), 150.0);
    }

    #[test]
    fn new_rejects_dimensions_whose_product_overflows() {
        let half = 1_usize << (usize::BITS / 2);
        // The wrapped products are 0, 0, 1 and 2.
        for (n_lat, n_lon, found) in [
            (half, half, 0),
            (1 << (usize::BITS - 1), 2, 0),
            (usize::MAX, usize::MAX, 1),
            (usize::MAX / 2 + 2, 2, 2),
        ] {
            assert_eq!(
                GeoidGrid::new(0.0, 0.0, 1e-4, 1e-4, n_lat, n_lon, vec![0.0; found]),
                Err(GeoidError::InvalidDimensions {
                    expected: usize::MAX,
                    found,
                }),
                "{n_lat} x {n_lon}"
            );
        }
    }

    #[test]
    fn new_rejects_bad_inputs() {
        assert!(matches!(
            GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![1.0, 2.0, 3.0]),
            Err(GeoidError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            GeoidGrid::new(0.0, 0.0, 0.0, 1.0, 2, 2, vec![0.0; 4]),
            Err(GeoidError::InvalidSpacing { field: "dlat" })
        ));
        assert!(matches!(
            GeoidGrid::new(0.0, 0.0, 1.0, 1.0, 2, 2, vec![0.0, f64::NAN, 0.0, 0.0]),
            Err(GeoidError::NonFiniteValue { index: 1 })
        ));
    }

    #[test]
    fn longitude_normalization_folds_into_half_open_interval() {
        assert!((normalize_longitude_deg(190.0) - (-170.0)).abs() <= 1.0e-12);
        assert!((normalize_longitude_deg(-190.0) - 170.0).abs() <= 1.0e-12);
        assert!((normalize_longitude_deg(180.0) - (-180.0)).abs() <= 1.0e-12);
        assert!((normalize_longitude_deg(360.0)).abs() <= 1.0e-12);
    }

    /// The embedded EGM96 1-degree grid returns its genuine node values exactly
    /// at integer-degree positions (a node query is an exact bilinear hit). The
    /// expected figures are the corresponding `WW15MGH.DAC` samples (cm/100),
    /// transcribed from the source grid; see the provenance note in this module.
    #[test]
    fn egm96_grid_reproduces_genuine_nodes() {
        // (lat_deg, lon_deg, expected EGM96 undulation in metres).
        let nodes: [(f64, f64, f64); 5] = [
            (0.0, 0.0, 17.16),    // Gulf of Guinea
            (0.0, 80.0, -102.69), // Indian Ocean low
            (60.0, -30.0, 63.80), // North Atlantic high (lon -30 == 330 E)
            (-90.0, 0.0, -29.53), // south pole
            (90.0, 0.0, 13.61),   // north pole
        ];
        for (lat, lon, want) in nodes {
            let got = egm96_undulation(lat.to_radians(), lon.to_radians());
            assert!(
                (got - want).abs() <= 1.0e-9,
                "egm96 node ({lat},{lon}): got {got}, want {want}"
            );
        }
    }

    /// The embedded EGM96 grid matches the independently published EGM96 geoid
    /// height at a known checkpoint within the tolerance set by its 1-degree
    /// resolution, and is far closer to truth than the coarse built-in.
    ///
    /// Reference: GeographicLib `GeoidEval` (egm96-5) reports `28.7068` m at
    /// `16:46:33N 3:00:34W` (Timbuktu); see
    /// `https://geographiclib.sourceforge.io/C++/doc/GeoidEval.1.html`. The full
    /// 15-arcminute EGM96 grid bilinearly interpolates to `28.6976` m there; the
    /// embedded 1-degree grid lands at `28.6746` m, i.e. within ~0.03 m of the
    /// published value, well inside a 1-degree-resolution tolerance. The
    /// tolerance measures the model, not the lookup: the lookup path is pinned
    /// bit for bit to PROJ 9.3.0 by
    /// `embedded_egm96_grid_matches_proj_930_on_its_gtx_image`.
    #[test]
    fn egm96_grid_matches_published_checkpoint() {
        let lat = (16.0 + 46.0 / 60.0 + 33.0 / 3600.0_f64).to_radians();
        let lon = (-(3.0 + 0.0 / 60.0 + 34.0 / 3600.0_f64)).to_radians();
        let published = 28.7068;

        let egm96 = egm96_undulation(lat, lon);
        assert!(
            (egm96 - published).abs() < 0.5,
            "egm96 Timbuktu {egm96} not within 0.5 m of published {published}"
        );

        // The genuine 1-degree grid must be strictly closer to the published
        // value than the decametre-scale 30-degree built-in.
        let coarse = coarse_geoid_undulation(lat, lon);
        assert!(
            (egm96 - published).abs() < (coarse - published).abs(),
            "egm96 ({egm96}) should beat the coarse built-in ({coarse}) vs {published}"
        );
    }

    /// Regression lock on the embedded grid's own binary64 samples. PROJ holds
    /// vertical-grid samples as binary32, so no PROJ grid carries these
    /// centimetre values. Its lookup path, the same binary64 operations on
    /// whatever samples the grid holds, is pinned to PROJ 9.3.0 on the grid's
    /// binary32 image by `embedded_egm96_grid_matches_proj_930_on_its_gtx_image`.
    #[test]
    fn egm96_embedded_outputs_are_bit_pinned() {
        let fixtures = [
            (37.0_f64, -122.0_f64, 0xc040_accc_cccc_ccd3u64),
            (37.5_f64, -122.5_f64, 0xc040_de66_6666_6662u64),
            (
                16.0 + 46.0 / 60.0 + 33.0 / 3600.0,
                -(3.0 + 34.0 / 3600.0),
                0x403c_acb4_79a8_1afbu64,
            ),
            (0.125_f64, -179.875_f64, 0x4034_cbf5_c28f_5c29u64),
        ];
        let got: Vec<String> = fixtures
            .iter()
            .map(|&(lat_deg, lon_deg, _)| {
                let value = egm96_undulation(lat_deg.to_radians(), lon_deg.to_radians());
                format!("{:016x}", value.to_bits())
            })
            .collect();
        let expected: Vec<String> = fixtures
            .iter()
            .map(|&(_, _, bits)| format!("{bits:016x}"))
            .collect();
        assert_eq!(got, expected);
    }

    /// `from_egm96_dac` decodes the NGA `WW15MGH.DAC` layout: big-endian int16
    /// centimetres, north-to-south records flipped to latitude-ascending storage,
    /// longitude `0..359.75` E. Validated against an independently built grid of
    /// the same samples, plus the byte-length guard.
    #[test]
    fn from_egm96_dac_decodes_the_nga_layout() {
        let n_lat = super::EGM96_DAC_N_LAT;
        let n_lon = super::EGM96_DAC_N_LON;
        // A deterministic per-(record, column) pattern, well within int16 cm.
        let cm = |record: usize, col: usize| -> i16 {
            ((record as i32) - 360 + (col as i32 % 11) - 5) as i16
        };

        let mut bytes = Vec::with_capacity(n_lat * n_lon * 2);
        for record in 0..n_lat {
            for col in 0..n_lon {
                bytes.extend_from_slice(&cm(record, col).to_be_bytes());
            }
        }
        let parsed = GeoidGrid::from_egm96_dac(&bytes).expect("parse synthetic DAC");

        // Independent reconstruction: internal row i (latitude -90 + i*0.25) is
        // DAC record n_lat-1-i, columns unchanged, centimetres -> metres.
        let mut values_m = vec![0.0f64; n_lat * n_lon];
        for i in 0..n_lat {
            let record = n_lat - 1 - i;
            for col in 0..n_lon {
                values_m[i * n_lon + col] = f64::from(cm(record, col)) / 100.0;
            }
        }
        let expected = GeoidGrid::new(-90.0, 0.0, 0.25, 0.25, n_lat, n_lon, values_m)
            .expect("reference grid")
            .with_reference(GeoidReference::egm96());
        assert_eq!(parsed, expected);

        // A wrong byte length is rejected, not silently misread.
        assert!(matches!(
            GeoidGrid::from_egm96_dac(&bytes[..bytes.len() - 2]),
            Err(GeoidError::Parse { .. })
        ));
    }

    #[test]
    fn from_proj_egm96_gtx_rejects_wrong_layout_and_nonfinite_samples() {
        let (mut bytes, _, _) = sparse_proj_egm96_gtx_from_dense_fixture();
        assert!(matches!(
            GeoidGrid::from_proj_egm96_gtx(&bytes[..bytes.len() - 4]),
            Err(GeoidError::Parse { .. })
        ));

        bytes[16..24].copy_from_slice(&0.5f64.to_be_bytes());
        assert!(matches!(
            GeoidGrid::from_proj_egm96_gtx(&bytes),
            Err(GeoidError::Parse { .. })
        ));

        bytes[16..24].copy_from_slice(&0.25f64.to_be_bytes());
        bytes[super::PROJ_EGM96_GTX_HEADER_BYTES..super::PROJ_EGM96_GTX_HEADER_BYTES + 4]
            .copy_from_slice(&f32::NAN.to_be_bytes());
        assert_eq!(
            GeoidGrid::from_proj_egm96_gtx(&bytes),
            Err(GeoidError::NonFiniteValue { index: 0 })
        );
    }

    /// Every dense-fixture point is evaluated by two PROJ 9.3.0 libraries built
    /// from the same sources by `build_proj_930.sh`: `-ffp-contract=off` for
    /// [`ProjVgridshiftArithmetic::SeparateMultiplyAdd`] and
    /// `-ffp-contract=on` for [`ProjVgridshiftArithmetic::FusedMultiplyAdd`].
    /// The provenance file records both library digests and the digest of the
    /// binary fixture.
    #[test]
    fn proj_930_egm96_dense_sample_is_zero_ulp_for_both_builds() {
        use sha2::{Digest, Sha256};

        let provenance: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/geoid/proj_egm96_930_dense.json"
        ))
        .unwrap();
        assert_eq!(
            provenance["fixture_sha256"].as_str().unwrap(),
            format!("{:x}", Sha256::digest(PROJ_EGM96_930_DENSE_BYTES)),
        );
        assert_eq!(
            provenance["separate_multiply_add"]["fp_flags"][0],
            "-ffp-contract=off"
        );
        assert_eq!(
            provenance["fused_multiply_add"]["fp_flags"][0],
            "-ffp-contract=on"
        );

        let (bytes, point_offset, point_count) = sparse_proj_egm96_gtx_from_dense_fixture();
        let grid = GeoidGrid::from_proj_egm96_gtx(&bytes).expect("parse sparse public PROJ GTX");
        let mut differing = 0;
        for (index, record) in PROJ_EGM96_930_DENSE_BYTES[point_offset..]
            .as_chunks::<PROJ_EGM96_930_DENSE_RECORD>()
            .0
            .iter()
            .enumerate()
        {
            let field = |k: usize| {
                u64::from_be_bytes(record[8 * k..8 * k + 8].try_into().expect("fixture field"))
            };
            let lon_rad = f64::from_bits(field(0));
            let lat_rad = f64::from_bits(field(1));
            let (separate_bits, fused_bits) = (field(2), field(3));
            for (arithmetic, expected_bits) in [
                (ProjVgridshiftArithmetic::SeparateMultiplyAdd, separate_bits),
                (ProjVgridshiftArithmetic::FusedMultiplyAdd, fused_bits),
            ] {
                let got = grid
                    .undulation_proj_rad(lat_rad, lon_rad, arithmetic)
                    .expect("fixture coordinate is inside the grid");
                assert_eq!(
                    got.to_bits(),
                    expected_bits,
                    "PROJ 9.3.0 EGM96 {arithmetic:?} point {index}/{point_count}: lat={lat_rad}, lon={lon_rad}, got={got}"
                );
            }
            differing += usize::from(separate_bits != fused_bits);
        }
        assert_eq!(point_count, 13_051);
        assert_eq!(provenance["points"], point_count);
        assert_eq!(differing, 2_425);
        assert_eq!(provenance["points_where_builds_differ"], differing);
    }

    #[test]
    fn proj_lookup_rejects_invalid_coordinates_without_panicking() {
        let (bytes, _, _) = sparse_proj_egm96_gtx_from_dense_fixture();
        let grid = GeoidGrid::from_proj_egm96_gtx(&bytes).expect("parse sparse public PROJ GTX");
        let arithmetic = ProjVgridshiftArithmetic::FusedMultiplyAdd;

        assert_eq!(
            grid.undulation_proj_rad(f64::NAN, 0.0, arithmetic),
            Err(ProjVgridshiftError::NonFiniteCoordinate { field: "latitude" })
        );
        assert_eq!(
            grid.undulation_proj_rad(0.0, f64::INFINITY, arithmetic),
            Err(ProjVgridshiftError::NonFiniteCoordinate { field: "longitude" })
        );
        assert_eq!(
            grid.undulation_proj_rad(-91.0 * super::PROJ_DEG_TO_RAD, 0.0, arithmetic),
            Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "latitude" })
        );
        assert_eq!(
            grid.undulation_proj_rad(91.0 * super::PROJ_DEG_TO_RAD, 0.0, arithmetic),
            Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "latitude" })
        );
        assert!(grid
            .undulation_proj_rad(0.0, f64::MAX, arithmetic)
            .expect("full-world grids wrap every finite longitude")
            .is_finite());
    }

    fn proj_geoid_grids_fixture() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../tests/fixtures/geoid/proj_geoid_grids.json"
        ))
        .unwrap()
    }

    fn hex_bits(value: &serde_json::Value) -> u64 {
        u64::from_str_radix(value.as_str().expect("hex bits"), 16).expect("hex bits")
    }

    /// The grid PROJ reads from a GTX file written from `grid`: the same origin,
    /// spacing and dimensions, with every sample rounded to binary32, the only
    /// sample type PROJ's vertical grids hold.
    fn binary32_image(grid: &GeoidGrid) -> GeoidGrid {
        GeoidGrid {
            values_m: grid
                .values_m
                .iter()
                .map(|&value| f64::from(value as f32))
                .collect(),
            ..grid.clone()
        }
    }

    /// SHA-256 of the GTX file `binary32_image(grid)` writes: the big-endian
    /// header, then the samples in latitude-ascending rows.
    fn gtx_sha256(grid: &GeoidGrid) -> String {
        use sha2::{Digest, Sha256};

        let mut hasher = Sha256::new();
        for field in [
            grid.lat_min_deg,
            grid.lon_min_deg,
            grid.dlat_deg,
            grid.dlon_deg,
        ] {
            hasher.update(field.to_be_bytes());
        }
        hasher.update(i32::try_from(grid.n_lat).unwrap().to_be_bytes());
        hasher.update(i32::try_from(grid.n_lon).unwrap().to_be_bytes());
        for &value in &grid.values_m {
            hasher.update((value as f32).to_be_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    struct ProjGtxCase {
        label: String,
        lat_deg: f64,
        lon_deg: f64,
        undulation_bits: Option<u64>,
        orthometric_bits: Option<u64>,
        forward_lon_rad_bits: Option<u64>,
        forward_undulation_bits: Option<u64>,
        ellipsoidal_bits: Option<u64>,
        forward_orthometric_bits: Option<u64>,
    }

    fn proj_gtx_cases(grid: &serde_json::Value) -> Vec<ProjGtxCase> {
        let optional = |case: &serde_json::Value, key: &str| case.get(key).map(hex_bits);
        grid["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|case| ProjGtxCase {
                label: case["label"].as_str().unwrap().to_owned(),
                lat_deg: f64::from_bits(hex_bits(&case["lat_bits"])),
                lon_deg: f64::from_bits(hex_bits(&case["lon_bits"])),
                undulation_bits: optional(case, "undulation_bits"),
                orthometric_bits: optional(case, "orthometric_bits"),
                forward_lon_rad_bits: optional(case, "forward_lon_rad_bits"),
                forward_undulation_bits: optional(case, "forward_undulation_bits"),
                ellipsoidal_bits: optional(case, "ellipsoidal_bits"),
                forward_orthometric_bits: optional(case, "forward_orthometric_bits"),
            })
            .collect()
    }

    impl ProjGtxCase {
        /// The PROJ step the default lookups follow on `grid`: PROJ's inverse
        /// step, except where the defaults reduce the longitude with `adjlon`
        /// first, as the forward step does. On a full-world grid whose last
        /// column repeats its first meridian, the inverse step wraps a
        /// longitude outside the grid by `n_lon` columns, more than a turn, and
        /// reads another meridian. On a regional grid, the inverse step refuses
        /// a longitude its extent test does not place in the grid, and the
        /// forward step evaluates it where `adjlon` places it in the grid.
        /// Returns the undulation and orthometric height bits of that step, or
        /// `None` where neither step evaluates the case.
        fn default_bits(&self, grid: &GeoidGrid) -> Option<(u64, u64)> {
            let Some(undulation_bits) = self.undulation_bits else {
                return Some((
                    self.forward_undulation_bits?,
                    self.forward_orthometric_bits?,
                ));
            };
            let east_deg = grid.lon_min_deg + (grid.n_lon as f64 - 1.0) * grid.dlon_deg;
            let repeats_first_meridian = east_deg - grid.lon_min_deg == 360.0;
            let outside = !(grid.lon_min_deg..=east_deg).contains(&self.lon_deg);
            Some(if repeats_first_meridian && outside {
                (
                    self.forward_undulation_bits.expect("forward undulation"),
                    self.forward_orthometric_bits.expect("forward orthometric"),
                )
            } else {
                (
                    undulation_bits,
                    self.orthometric_bits.expect("orthometric height"),
                )
            })
        }
    }

    /// Asserts `grid`'s lookups against PROJ 9.3.0 (`-ffp-contract=off`)
    /// evaluated on the GTX image of `grid` recorded in `proj_geoid_grids.json`.
    ///
    /// PROJ widens each binary32 sample to binary64 before the first
    /// multiplication, so PROJ evaluating a binary32 image performs the same
    /// binary64 operations on the image's samples that `grid` performs on its
    /// own. The image therefore pins every index, weight and accumulation the
    /// lookup takes; for a grid whose samples are binary32 values the image is
    /// the grid itself.
    ///
    /// The checked lookup follows PROJ's inverse step, which evaluates the grid
    /// at the coordinates as given: undulations from the inverse step at zero
    /// height. The default undulations and orthometric heights follow the step
    /// [`ProjGtxCase::default_bits`] names; orthometric heights come from the
    /// inverse step at 250 m, or from the forward step at -250 m negated.
    /// Ellipsoidal heights follow the forward step at 250 m, which reduces the
    /// longitude with `adjlon`; beyond 10 rad, where the forward step refuses,
    /// it is evaluated at the longitude PROJ's `adjlon` returns.
    fn assert_matches_proj_gtx_image(grid: &GeoidGrid, expected: &serde_json::Value) {
        let image = binary32_image(grid);
        assert_eq!(
            expected["gtx_sha256"].as_str().unwrap(),
            gtx_sha256(&image),
            "GTX image digest"
        );
        assert_eq!(
            expected["samples_exact_in_binary32"].as_bool(),
            Some(image == *grid)
        );
        let height = proj_geoid_grids_fixture()["provenance"]["height_m"]
            .as_f64()
            .unwrap();
        let separate = ProjVgridshiftArithmetic::SeparateMultiplyAdd;
        let cases = proj_gtx_cases(expected);
        for case in &cases {
            let (lat_deg, lon_deg) = (case.lat_deg, case.lon_deg);
            let lat_rad = lat_deg * PROJ_DEG_TO_RAD;
            let lon_rad = lon_deg * PROJ_DEG_TO_RAD;
            let context = format!("{} ({lat_deg}, {lon_deg})", case.label);

            if let Some(forward_lon_bits) = case.forward_lon_rad_bits {
                assert_eq!(
                    proj_adjlon(lon_rad).to_bits(),
                    forward_lon_bits,
                    "{context}"
                );
            }
            if let Some(ellipsoidal_bits) = case.ellipsoidal_bits {
                assert_eq!(
                    image
                        .ellipsoidal_height_deg(height, lat_deg, lon_deg)
                        .to_bits(),
                    ellipsoidal_bits,
                    "{context}"
                );
                assert_eq!(
                    image
                        .ellipsoidal_height_rad(height, lat_rad, lon_rad)
                        .to_bits(),
                    ellipsoidal_bits,
                    "{context}"
                );
            }

            let Some(undulation_bits) = case.undulation_bits else {
                if lat_deg.is_nan() || lon_deg.is_nan() {
                    // PROJ returns no value for a NaN coordinate. The lookups
                    // return NaN and the checked lookup a typed error.
                    let field = if lat_deg.is_nan() {
                        "latitude"
                    } else {
                        "longitude"
                    };
                    assert!(image.undulation_deg(lat_deg, lon_deg).is_nan(), "{context}");
                    assert!(image.undulation_rad(lat_rad, lon_rad).is_nan(), "{context}");
                    assert!(image
                        .orthometric_height_deg(height, lat_deg, lon_deg)
                        .is_nan());
                    assert!(image
                        .ellipsoidal_height_rad(height, lat_rad, lon_rad)
                        .is_nan());
                    assert_eq!(
                        image.undulation_proj_rad(lat_rad, lon_rad, separate),
                        Err(ProjVgridshiftError::NonFiniteCoordinate { field }),
                        "{context}"
                    );
                } else if lat_deg.abs() > 90.0 {
                    // PROJ finds no grid cell beyond a pole. The checked lookup
                    // refuses; the default clamps to the pole, which PROJ
                    // evaluates in the case with the same longitude.
                    let edge = lat_deg.clamp(-90.0, 90.0);
                    let pole = cases
                        .iter()
                        .find(|other| {
                            other.lat_deg.to_bits() == edge.to_bits()
                                && other.lon_deg.to_bits() == lon_deg.to_bits()
                        })
                        .and_then(|other| other.undulation_bits)
                        .expect("pole case with the same longitude");
                    assert_eq!(
                        image.undulation_proj_rad(lat_rad, lon_rad, separate),
                        Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "latitude" }),
                        "{context}"
                    );
                    assert_eq!(image.undulation_deg(lat_deg, lon_deg).to_bits(), pole);
                    assert_eq!(image.undulation_rad(lat_rad, lon_rad).to_bits(), pole);
                } else {
                    // A longitude outside a regional grid's extent, as PROJ's
                    // extent test tests it. Where PROJ's forward step, which
                    // reduces it with `adjlon` first, places it in the grid,
                    // the defaults follow the forward step. Elsewhere they
                    // clamp it to an edge, which
                    // `regional_grid_across_the_antimeridian_matches_proj_930`
                    // checks.
                    assert_eq!(
                        image.undulation_proj_rad(lat_rad, lon_rad, separate),
                        Err(ProjVgridshiftError::CoordinateOutsideGrid { field: "longitude" }),
                        "{context}"
                    );
                    if let Some(bits) = case.default_bits(&image) {
                        assert_default_lookups(&image, case, height, bits);
                    }
                }
                continue;
            };

            assert_eq!(
                image
                    .undulation_proj_rad(lat_rad, lon_rad, separate)
                    .map(f64::to_bits),
                Ok(undulation_bits),
                "{context}"
            );
            assert_default_lookups(&image, case, height, case.default_bits(&image).unwrap());
        }
    }

    /// Asserts the default undulations, scalar and batch, and orthometric
    /// heights of `grid` at `case` against `(undulation, orthometric height)`
    /// bits.
    fn assert_default_lookups(
        grid: &GeoidGrid,
        case: &ProjGtxCase,
        height: f64,
        (default_bits, orthometric_bits): (u64, u64),
    ) {
        let (lat_deg, lon_deg) = (case.lat_deg, case.lon_deg);
        let lat_rad = lat_deg * PROJ_DEG_TO_RAD;
        let lon_rad = lon_deg * PROJ_DEG_TO_RAD;
        let context = format!("{} ({lat_deg}, {lon_deg})", case.label);
        assert_eq!(
            grid.undulation_deg(lat_deg, lon_deg).to_bits(),
            default_bits,
            "{context}"
        );
        assert_eq!(
            grid.undulation_rad(lat_rad, lon_rad).to_bits(),
            default_bits,
            "{context}"
        );
        assert_eq!(
            grid.undulations_deg(&[(lat_deg, lon_deg)])[0].to_bits(),
            default_bits
        );
        assert_eq!(
            grid.undulations_rad(&[(lat_rad, lon_rad)])[0].to_bits(),
            default_bits
        );
        assert_eq!(
            grid.orthometric_height_deg(height, lat_deg, lon_deg)
                .to_bits(),
            orthometric_bits,
            "{context}"
        );
        assert_eq!(
            grid.orthometric_height_rad(height, lat_rad, lon_rad)
                .to_bits(),
            orthometric_bits,
            "{context}"
        );
    }

    /// The embedded EGM96 1-degree grid's lookup path is PROJ 9.3.0's on the
    /// grid's GTX image. Its centimetre samples are not binary32 values, so
    /// `egm96_embedded_outputs_are_bit_pinned` locks the outputs on the
    /// samples themselves.
    #[test]
    fn embedded_egm96_grid_matches_proj_930_on_its_gtx_image() {
        use sha2::{Digest, Sha256};

        let fixture = proj_geoid_grids_fixture();
        let expected = &fixture["grids"]["egm96_1deg"];
        assert_eq!(
            expected["source_sha256"].as_str().unwrap(),
            format!("{:x}", Sha256::digest(EGM96_1DEG_BYTES)),
        );
        assert_eq!(expected["samples_exact_in_binary32"].as_bool(), Some(false));
        assert_matches_proj_gtx_image(egm96_grid(), expected);
    }

    /// The coarse built-in grid holds integer samples, so its GTX image is the
    /// grid itself and the zero-setup functions reproduce PROJ 9.3.0. Its last
    /// column repeats the -180 degree meridian, so beyond +-180 degrees the
    /// undulations and orthometric heights follow PROJ's forward step, which
    /// reads the same meridian as the longitude, not the inverse step, which
    /// reads another.
    #[test]
    fn coarse_grid_matches_proj_930_on_its_gtx() {
        let fixture = proj_geoid_grids_fixture();
        let expected = &fixture["grids"]["coarse_30deg"];
        let samples: Vec<f64> = expected["samples_m"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert_eq!(samples, BUILTIN_VALUES_M);
        assert_eq!(expected["samples_exact_in_binary32"].as_bool(), Some(true));
        assert_matches_proj_gtx_image(builtin_grid(), expected);

        let height = fixture["provenance"]["height_m"].as_f64().unwrap();
        let mut forward_cases = 0;
        for case in proj_gtx_cases(expected) {
            let lat_rad = case.lat_deg * PROJ_DEG_TO_RAD;
            let lon_rad = case.lon_deg * PROJ_DEG_TO_RAD;
            let context = format!("{} ({}, {})", case.label, case.lat_deg, case.lon_deg);
            if let Some(ellipsoidal_bits) = case.ellipsoidal_bits {
                assert_eq!(
                    coarse_ellipsoidal_height_m(height, lat_rad, lon_rad).to_bits(),
                    ellipsoidal_bits,
                    "{context}"
                );
            }
            let Some((undulation_bits, orthometric_bits)) = case.default_bits(builtin_grid())
            else {
                continue;
            };
            if Some(undulation_bits) != case.undulation_bits {
                forward_cases += 1;
            }
            assert_eq!(
                coarse_geoid_undulation(lat_rad, lon_rad).to_bits(),
                undulation_bits,
                "{context}"
            );
            assert_eq!(
                coarse_geoid_undulations_rad(&[(lat_rad, lon_rad)])[0].to_bits(),
                undulation_bits
            );
            assert_eq!(
                coarse_geoid_undulations_deg(&[(case.lat_deg, case.lon_deg)])[0].to_bits(),
                undulation_bits
            );
            assert_eq!(
                coarse_orthometric_height_m(height, lat_rad, lon_rad).to_bits(),
                orthometric_bits,
                "{context}"
            );
        }
        // Every case beyond +-180 degrees, where the inverse step reads
        // another meridian.
        assert_eq!(forward_cases, 12);
    }

    /// A regional grid from 170 to 190 degrees east follows PROJ 9.3.0 at every
    /// longitude PROJ's extent test places in it, in either convention and one
    /// turn away. Two turns away, at 905.3 and -534.7 degrees, the extent test
    /// refuses the 185.3 degree meridian, and the undulations and orthometric
    /// heights follow PROJ's forward step, which reduces the longitude with
    /// `adjlon` first, as the ellipsoidal heights do. A longitude no step
    /// places in the grid is normalized to `[-180, 180)` and clamped to the
    /// grid's span, which puts each of these at the western edge, whose value
    /// the fixture's node case pins.
    #[test]
    fn regional_grid_across_the_antimeridian_matches_proj_930() {
        let fixture = proj_geoid_grids_fixture();
        let expected = &fixture["grids"]["regional_antimeridian"];
        let (n_lat, n_lon) = (11, 21);
        let values = (0..n_lat)
            .flat_map(|row| {
                (0..n_lon).map(move |col| ((row * 37 + col * 11) % 97) as f64 * 0.25 - 12.0)
            })
            .collect();
        let grid = GeoidGrid::new(-20.0, 170.0, 1.0, 1.0, n_lat, n_lon, values).unwrap();
        assert_matches_proj_gtx_image(&grid, expected);

        let height = fixture["provenance"]["height_m"].as_f64().unwrap();
        let mut forward_cases = 0;
        for case in proj_gtx_cases(expected) {
            if case.undulation_bits.is_some() {
                continue;
            }
            let Some((undulation_bits, orthometric_bits)) = case.default_bits(&grid) else {
                continue;
            };
            forward_cases += 1;
            let (lat, lon) = (case.lat_deg, case.lon_deg);
            assert_eq!(grid.undulation_deg(lat, lon).to_bits(), undulation_bits);
            assert_eq!(
                grid.orthometric_height_deg(height, lat, lon).to_bits(),
                orthometric_bits
            );
            // The ellipsoidal height at zero height is the forward step's N,
            // so both conversions take the same N here.
            assert_eq!(
                grid.ellipsoidal_height_deg(0.0, lat, lon).to_bits(),
                undulation_bits
            );
        }
        assert_eq!(forward_cases, 2);

        let west = grid.undulation_deg(-12.5, 170.0).to_bits();
        for lon in [0.0, -169.0, 169.0] {
            assert_eq!(grid.undulation_deg(-12.5, lon).to_bits(), west, "{lon}");
            assert_eq!(
                grid.undulation_rad(-12.5 * PROJ_DEG_TO_RAD, lon * PROJ_DEG_TO_RAD)
                    .to_bits(),
                west,
                "{lon}"
            );
        }
    }

    /// A full-world grid laid out from 0 to 360 degrees with its last column
    /// repeating the 0 degree meridian reads each longitude's own meridian.
    /// `adjlon` reduces a longitude outside the grid to `[-180, 180]`, and one
    /// turn is added where that is still west of 0 degrees. PROJ reads another
    /// meridian here in both steps: neither adds the turn, and both wrap by 13
    /// columns, 390 degrees.
    ///
    /// No PROJ step evaluates these, so the grid, the coarse built-in grid's
    /// samples rotated by 180 degrees, is compared with the coarse grid, whose
    /// lookups are pinned to PROJ by `coarse_grid_matches_proj_930_on_its_gtx`.
    /// The two evaluate the same cell at column positions formed from
    /// longitudes a whole number of turns apart. For the longitudes below,
    /// at most 545 degrees, each reduction is within 4 ulp of 4 pi, 7.2e-15
    /// rad, of the exact one, so the two longitudes differ from a whole number
    /// of turns by less than 1.5e-14 rad, and their column positions, at
    /// 1.91 columns per radian, by less than 3e-14. Samples in adjacent columns
    /// differ by at most 90 m, so the undulations differ by less than 3e-12 m
    /// plus the rounding of the bilinear sums, a few ulp of 60 m; the bound
    /// below is 1e-11 m.
    #[test]
    fn full_world_grid_from_0_to_360_reads_its_own_meridian() {
        let (n_lat, n_lon) = (BUILTIN_N_LAT, BUILTIN_N_LON);
        let rotated: Vec<f64> = (0..n_lat)
            .flat_map(|row| {
                (0..n_lon).map(move |col| BUILTIN_VALUES_M[row * n_lon + (col + 6) % 12])
            })
            .collect();
        let grid = GeoidGrid::new(-90.0, 0.0, 30.0, 30.0, n_lat, n_lon, rotated).unwrap();
        for lat in [-75.5, -12.5, 0.0, 33.3, 89.0] {
            for lon in [-10.0, -170.0, -179.0, 370.0, 545.0, -545.0, 190.0, 15.0] {
                let got = grid.undulation_deg(lat, lon);
                let want = coarse_geoid_undulation(lat * PROJ_DEG_TO_RAD, lon * PROJ_DEG_TO_RAD);
                assert!(
                    (got - want).abs() <= 1.0e-11,
                    "({lat}, {lon}): {got} vs {want}"
                );
            }
        }
        // 10 degrees west of 0 is two thirds of the way from the 330 degree
        // node, 5 m, to the 360 degree node, 17 m. Wrapping by 13 columns
        // instead interpolates between the 360 and 0 degree columns, which
        // hold the same meridian, and returns 17 m.
        let west_of_zero = grid.undulation_deg(0.0, -10.0);
        assert!((west_of_zero - 13.0).abs() <= 1.0e-11, "{west_of_zero}");
        assert!((west_of_zero - grid.undulation_deg(0.0, 350.0)).abs() <= 1.0e-11);
        let wrapped = grid
            .undulation_proj_rad(
                0.0,
                -10.0 * PROJ_DEG_TO_RAD,
                ProjVgridshiftArithmetic::SeparateMultiplyAdd,
            )
            .unwrap();
        assert!((wrapped - 17.0).abs() <= 1.0e-11, "{wrapped}");
    }

    /// A `WW15MGH.DAC` sample, zero outside `SPARSE_EGM96_DAC_NODES_CM`, follows
    /// PROJ 9.3.0 on its GTX image, including cells with zero-filled corners.
    #[test]
    fn egm96_dac_sample_matches_proj_930_on_its_gtx_image() {
        let fixture = proj_geoid_grids_fixture();
        let expected = &fixture["grids"]["egm96_dac_sample"];
        let nodes: Vec<(f64, f64, i16)> = expected["nodes_cm"]
            .as_array()
            .unwrap()
            .iter()
            .map(|node| {
                (
                    node[0].as_f64().unwrap(),
                    node[1].as_f64().unwrap(),
                    i16::try_from(node[2].as_i64().unwrap()).unwrap(),
                )
            })
            .collect();
        assert_eq!(nodes, SPARSE_EGM96_DAC_NODES_CM);
        assert_eq!(expected["samples_exact_in_binary32"].as_bool(), Some(false));
        let grid = GeoidGrid::from_egm96_dac(&sparse_egm96_dac_bytes())
            .expect("parse sparse EGM96 DAC fixture");
        assert_matches_proj_gtx_image(&grid, expected);
    }

    /// Agreement of the sparse DAC grid with PROJ on `egm96_15.gtx`, a different
    /// grid file whose samples are not the DAC's centimetre values. The DAC
    /// lookup path itself is pinned bit for bit to PROJ 9.3.0 by
    /// `egm96_dac_sample_matches_proj_930_on_its_gtx_image`.
    #[test]
    fn egm96_dac_sparse_fixture_matches_proj_oracle() {
        let bytes = sparse_egm96_dac_bytes();
        let grid = GeoidGrid::from_egm96_dac(&bytes).expect("parse sparse EGM96 DAC fixture");
        for fixture in PROJ_EGM96_FIXTURES {
            let got = grid.undulation_deg(fixture.lat_deg, fixture.lon_deg);
            assert!(
                (got - fixture.undulation_m).abs() <= 0.005,
                "PROJ EGM96 fixture ({}, {}): got {got}, want {}",
                fixture.lat_deg,
                fixture.lon_deg,
                fixture.undulation_m
            );
        }
    }

    #[test]
    fn geoid_grid_height_conversions_pin_sign_convention() {
        let bytes = sparse_egm96_dac_bytes();
        let grid = GeoidGrid::from_egm96_dac(&bytes).expect("parse sparse EGM96 DAC fixture");
        for fixture in PROJ_EGM96_FIXTURES {
            let n = grid.undulation_deg(fixture.lat_deg, fixture.lon_deg);
            let h = 250.0;
            let orthometric = grid.orthometric_height_deg(h, fixture.lat_deg, fixture.lon_deg);
            assert_eq!(orthometric, h - n);
            assert_eq!(
                grid.ellipsoidal_height_deg(orthometric, fixture.lat_deg, fixture.lon_deg),
                orthometric + n
            );

            // `to_radians` and PROJ's `DEG_TO_RAD` scale by the same binary64
            // constant, so the radian forms see the same coordinates.
            let lat_rad = fixture.lat_deg.to_radians();
            let lon_rad = fixture.lon_deg.to_radians();
            assert_eq!(
                grid.orthometric_height_rad(h, lat_rad, lon_rad).to_bits(),
                (h - n).to_bits()
            );
            assert_eq!(
                grid.ellipsoidal_height_rad(orthometric, lat_rad, lon_rad)
                    .to_bits(),
                (orthometric + n).to_bits()
            );
        }
    }

    #[test]
    fn prepared_undulation_bounds_enclose_radian_lookup_for_fine_spacings() {
        // Fine longitude spacing where degree-space (x ~= 28.42) and PROJ_DEG_TO_RAD
        // (grid_x ~= 25.44) cell indices diverge by more than one cell.
        let mut lon_vals = vec![-100.0_f64; 5 * 50];
        for i in 0..5 {
            lon_vals[i * 50 + 25] = 350.0;
            lon_vals[i * 50 + 26] = 350.0;
        }
        let fine_lon_grid = GeoidGrid::new(
            35.0,
            f64::from_bits((-106.5_f64).to_bits() + 2),
            1.0,
            1.0e-15,
            5,
            50,
            lon_vals,
        )
        .unwrap();
        let fine_lon = fine_lon_grid.prepare_proj_lookup();
        let lat_rad = 36.5_f64.to_radians();
        let lon_rad = (-106.5_f64).to_radians();
        let actual_lon = fine_lon.ellipsoidal_height_rad(0.0, lat_rad, lon_rad);
        assert!(
            actual_lon > 300.0,
            "fine-lon lookup should hit peak columns, got {actual_lon}"
        );
        let (min_lon, max_lon) = fine_lon
            .undulation_bounds_deg(36.5, 36.5, -106.5, -106.5)
            .expect("prunable fine-longitude grid");
        assert!(
            min_lon <= actual_lon && actual_lon <= max_lon,
            "fine-lon bounds [{min_lon}, {max_lon}] missed actual {actual_lon}"
        );

        // Fine latitude spacing where degree-space (y ~= 28.42) and PROJ_DEG_TO_RAD
        // (grid_y ~= 25.44) cell indices diverge by more than one cell.
        let mut lat_vals = vec![-100.0_f64; 50 * 5];
        for i in 25..=26 {
            for j in 0..5 {
                lat_vals[i * 5 + j] = 350.0;
            }
        }
        let fine_lat_grid = GeoidGrid::new(
            f64::from_bits(60.0_f64.to_bits() - 4),
            -108.0,
            1.0e-15,
            1.0,
            50,
            5,
            lat_vals,
        )
        .unwrap();
        let fine_lat = fine_lat_grid.prepare_proj_lookup();
        let actual_lat = fine_lat.ellipsoidal_height_rad(0.0, 60.0_f64.to_radians(), lon_rad);
        assert!(
            actual_lat > 300.0,
            "fine-lat lookup should hit peak rows, got {actual_lat}"
        );
        let (min_lat, max_lat) = fine_lat
            .undulation_bounds_deg(60.0, 60.0, -106.5, -106.5)
            .expect("prunable fine-latitude grid");
        assert!(
            min_lat <= actual_lat && actual_lat <= max_lat,
            "fine-lat bounds [{min_lat}, {max_lat}] missed actual {actual_lat}"
        );

        // Standard spacings (>= 1e-8 deg) keep tight local bounds rather than
        // falling back to distant grid extremes.
        let mut local_vals = vec![-20.0_f64; 10 * 10];
        local_vals[9 * 10 + 9] = 400.0;
        let local_grid = GeoidGrid::new(30.0, -110.0, 1.0, 1.0, 10, 10, local_vals).unwrap();
        let local = local_grid.prepare_proj_lookup();
        assert_eq!(
            local.undulation_bounds_deg(31.2, 31.8, -108.8, -108.2),
            Some((-20.0, -20.0))
        );
    }

    #[test]
    fn prepared_undulation_bounds_excludes_nodata_and_disables_pruning_near_holes() {
        // 1. Regional grid with all valid undulations strictly negative (-35..-25 m)
        //    and a masked no-data posting at (9, 9). Even though the masked slot
        //    holds 0.0 internally (and would also be wrong if a sentinel were stored),
        //    it must NEVER enter global or local bounds, and any window touching
        //    (9, 9) must disable pruning by returning None.
        let mut vals = vec![-35.0_f64; 10 * 10];
        vals[2 * 10 + 2] = -25.0;
        vals[9 * 10 + 9] = f64::from(PROJ_GTX_NODATA);
        let spec = GeoidGridSpec::new(30.0, -110.0, 1.0, 1.0, 10, 10);
        let grid = GeoidGrid::from_samples(&spec, &vals, Some(f64::from(PROJ_GTX_NODATA))).unwrap();
        let prepared = grid.prepare_proj_lookup();
        assert!(prepared.has_any_nodata);
        assert_eq!(prepared.min_undulation_m.to_bits(), (-35.0_f64).to_bits());
        assert_eq!(prepared.max_undulation_m.to_bits(), (-25.0_f64).to_bits());

        // Window far from the hole keeps tight bounds excluding the masked slot.
        assert_eq!(
            prepared.undulation_bounds_deg(31.2, 31.8, -108.8, -108.2),
            Some((-35.0, -25.0))
        );
        // Window whose padded footprint touches (9, 9) disables pruning.
        assert_eq!(
            prepared.undulation_bounds_deg(37.5, 38.5, -102.5, -101.5),
            None
        );

        // 2. South-edge clamping (lat well below south edge, i_hi == 0 -> must check
        //    row 1 because grid_iy=0, grid_iy2=1 checks row 1 for no-data).
        let mut south_vals = vec![-30.0_f64; 10 * 10];
        south_vals[10 + 5] = f64::from(PROJ_GTX_NODATA);
        let south_grid =
            GeoidGrid::from_samples(&spec, &south_vals, Some(f64::from(PROJ_GTX_NODATA))).unwrap();
        let south_prep = south_grid.prepare_proj_lookup();
        assert_eq!(
            south_prep.undulation_bounds_deg(25.0, 26.0, -105.5, -104.5),
            None
        );
        assert!(matches!(
            south_prep.try_ellipsoidal_height_rad(
                100.0,
                25.5_f64.to_radians(),
                (-105.0_f64).to_radians()
            ),
            Err(GeoidLookupError::NoData)
        ));

        // 3. Regional edge-clamping with a hole on column 1 must disable pruning
        //    when longitudes fall outside the grid.
        let mut edge_vals = vec![-30.0_f64; 10 * 10];
        edge_vals[5 * 10 + 1] = f64::from(PROJ_GTX_NODATA);
        let edge_grid =
            GeoidGrid::from_samples(&spec, &edge_vals, Some(f64::from(PROJ_GTX_NODATA))).unwrap();
        let edge_prep = edge_grid.prepare_proj_lookup();
        assert_eq!(
            edge_prep.undulation_bounds_deg(34.5, 35.5, -115.0, -114.0),
            None
        );

        // 4. Non-locally-bounded fallback cases (2x2 grid, fine spacing < 1e-8,
        //    wide longitude span >= 180 deg) must return None whenever the grid
        //    has any no-data posting.
        let small_spec = GeoidGridSpec::new(30.0, -110.0, 1.0, 1.0, 2, 2);
        let small_grid = GeoidGrid::from_samples(
            &small_spec,
            &[-30.0, -30.0, -30.0, f64::from(PROJ_GTX_NODATA)],
            Some(f64::from(PROJ_GTX_NODATA)),
        )
        .unwrap();
        assert_eq!(
            small_grid
                .prepare_proj_lookup()
                .undulation_bounds_deg(30.2, 30.8, -109.8, -109.2),
            None
        );

        let mut fine_vals = vec![-30.0_f64; 5 * 5];
        fine_vals[24] = f64::from(PROJ_GTX_NODATA);
        let fine_spec = GeoidGridSpec::new(30.0, -110.0, 1.0e-12, 1.0, 5, 5);
        let fine_grid =
            GeoidGrid::from_samples(&fine_spec, &fine_vals, Some(f64::from(PROJ_GTX_NODATA)))
                .unwrap();
        assert_eq!(
            fine_grid
                .prepare_proj_lookup()
                .undulation_bounds_deg(30.0, 30.0, -108.5, -108.5),
            None
        );
        assert_eq!(
            prepared.undulation_bounds_deg(31.2, 31.8, -100.0, 100.0),
            None
        );

        // 5. All-nodata grid is not prunable and reports NoData.
        let all_nd = GeoidGrid::from_samples(
            &small_spec,
            &[f64::from(PROJ_GTX_NODATA); 4],
            Some(f64::from(PROJ_GTX_NODATA)),
        )
        .unwrap();
        let all_nd_prep = all_nd.prepare_proj_lookup();
        assert!(!all_nd_prep.is_prunable());
        assert_eq!(
            all_nd_prep.undulation_bounds_deg(30.5, 30.5, -109.5, -109.5),
            None
        );

        // 6. Full-world wrapping (360 cols) and repeated-column (361 cols) grids
        //    disable pruning when the window touches a hole and keep masked
        //    values out of bounds elsewhere.
        let mut wrap_vals = vec![46.0_f64; 5 * 360];
        wrap_vals[2 * 360 + 180] = 999.0;
        let wrap_spec = GeoidGridSpec::new(40.0, -180.0, 1.0, 1.0, 5, 360);
        let wrap_grid = GeoidGrid::from_samples(&wrap_spec, &wrap_vals, Some(999.0)).unwrap();
        let wrap_prep = wrap_grid.prepare_proj_lookup();
        assert_eq!(wrap_prep.min_undulation_m.to_bits(), 46.0_f64.to_bits());
        assert_eq!(wrap_prep.max_undulation_m.to_bits(), 46.0_f64.to_bits());
        assert_eq!(wrap_prep.undulation_bounds_deg(41.5, 42.5, -0.5, 0.5), None);
        assert_eq!(
            wrap_prep.undulation_bounds_deg(41.5, 42.5, 50.2, 50.8),
            Some((46.0, 46.0))
        );

        let mut rep_vals = vec![46.0_f64; 5 * 361];
        rep_vals[2 * 361 + 1] = 999.0;
        let rep_spec = GeoidGridSpec::new(40.0, -180.0, 1.0, 1.0, 5, 361);
        let rep_grid = GeoidGrid::from_samples(&rep_spec, &rep_vals, Some(999.0)).unwrap();
        let rep_prep = rep_grid.prepare_proj_lookup();
        assert_eq!(
            rep_prep.undulation_bounds_deg(41.5, 42.5, 179.5, 180.0),
            None
        );
        assert_eq!(
            rep_prep.undulation_bounds_deg(41.5, 42.5, 50.2, 50.8),
            Some((46.0, 46.0))
        );

        // 7. Cell-centered grid uses node_lat_min_deg() / node_lon_min_deg()
        //    so a hole near the shifted node center disables pruning accurately.
        let mut cell_vals = vec![-25.0_f64; 6 * 6];
        // outer south edge 30.0, dlat=1.0 -> node row 2 is at 32.5 deg;
        // outer west edge -110.0, dlon=1.0 -> node col 2 is at -107.5 deg.
        cell_vals[2 * 6 + 2] = -9999.0;
        let mut cell_spec = GeoidGridSpec::new(30.0, -110.0, 1.0, 1.0, 6, 6);
        cell_spec.registration = GridRegistration::CellCentered;
        let cell_grid = GeoidGrid::from_samples(&cell_spec, &cell_vals, Some(-9999.0)).unwrap();
        let cell_prep = cell_grid.prepare_proj_lookup();
        assert_eq!(cell_prep.min_undulation_m.to_bits(), (-25.0_f64).to_bits());
        assert_eq!(cell_prep.max_undulation_m.to_bits(), (-25.0_f64).to_bits());
        assert_eq!(
            cell_prep.undulation_bounds_deg(32.4, 32.6, -107.6, -107.4),
            None
        );
        assert_eq!(
            cell_prep.undulation_bounds_deg(34.6, 34.8, -105.4, -105.2),
            Some((-25.0, -25.0))
        );
    }

    #[test]
    fn cached_proj_extent_matches_direct_computation_across_all_constructors() {
        let assert_extent_matches = |label: &str, grid: &GeoidGrid| {
            let west_deg = grid.proj_west_deg();
            let south_deg = grid.node_lat_min_deg();
            let west = west_deg * PROJ_DEG_TO_RAD;
            let south = south_deg * PROJ_DEG_TO_RAD;
            let res_x = grid.dlon_deg * PROJ_DEG_TO_RAD;
            let res_y = grid.dlat_deg * PROJ_DEG_TO_RAD;
            let east = (west_deg + grid.dlon_deg * (grid.n_lon as f64 - 1.0)) * PROJ_DEG_TO_RAD;
            let north = (south_deg + grid.dlat_deg * (grid.n_lat as f64 - 1.0)) * PROJ_DEG_TO_RAD;
            let want_full = east - west + res_x >= 2.0 * core::f64::consts::PI - 1.0e-10;

            let got = grid.proj_extent();
            assert_eq!(got.west.to_bits(), west.to_bits(), "{label} west");
            assert_eq!(got.east.to_bits(), east.to_bits(), "{label} east");
            assert_eq!(got.south.to_bits(), south.to_bits(), "{label} south");
            assert_eq!(got.north.to_bits(), north.to_bits(), "{label} north");
            assert_eq!(
                got.inv_res_x.to_bits(),
                (1.0 / res_x).to_bits(),
                "{label} inv_res_x"
            );
            assert_eq!(
                got.inv_res_y.to_bits(),
                (1.0 / res_y).to_bits(),
                "{label} inv_res_y"
            );
            assert_eq!(got.full_world_longitude, want_full, "{label} full_world");
        };

        // 1. GeoidGrid::new (including east-of-180 origin wrapping).
        let g_new = GeoidGrid::new(30.0, 190.0, 1.0, 1.0, 3, 4, vec![-12.5; 12]).unwrap();
        assert_extent_matches("new", &g_new);

        // 2. GeoidGrid::new_cell_centered (half-cell shift across 180 deg boundary).
        let g_cell =
            GeoidGrid::new_cell_centered(30.0, 179.5, 1.0, 1.0, 3, 4, vec![-12.5; 12]).unwrap();
        assert_extent_matches("new_cell_centered", &g_cell);
        assert_ne!(
            g_cell.proj_extent().west.to_bits(),
            (179.5 * PROJ_DEG_TO_RAD).to_bits()
        );
        assert_eq!(
            g_cell.proj_extent().west.to_bits(),
            (-180.0 * PROJ_DEG_TO_RAD).to_bits()
        );

        // 3. GeoidGrid::from_samples (cell-centered with nodata + reference).
        let mut spec = GeoidGridSpec::new(40.0, -105.0, 0.5, 0.5, 3, 3);
        spec.registration = GridRegistration::CellCentered;
        spec.reference = GeoidReference::egm96();
        let mut vals = vec![-15.0; 9];
        vals[4] = 9999.0;
        let g_samples = GeoidGrid::from_samples(&spec, &vals, Some(9999.0)).unwrap();
        assert_extent_matches("from_samples", &g_samples);

        // PartialEq distinguishes nodata_mask, registration, and reference.
        let g_samples_no_ref = g_samples
            .clone()
            .with_reference(GeoidReference::unspecified());
        assert_ne!(g_samples, g_samples_no_ref);
        let g_node_same_vals =
            GeoidGrid::new(40.0, -105.0, 0.5, 0.5, 3, 3, vec![-15.0; 9]).unwrap();
        let g_cell_same_vals =
            GeoidGrid::new_cell_centered(40.0, -105.0, 0.5, 0.5, 3, 3, vec![-15.0; 9]).unwrap();
        assert_ne!(g_node_same_vals, g_cell_same_vals);

        // 4. GeoidGrid::from_proj_gtx.
        let mut gtx = Vec::new();
        for f in [30.0_f64, 200.0_f64, 1.0_f64, 1.0_f64] {
            gtx.extend_from_slice(&f.to_be_bytes());
        }
        gtx.extend_from_slice(&2_i32.to_be_bytes());
        gtx.extend_from_slice(&3_i32.to_be_bytes());
        for v in [-10.0_f32, -11.0, -12.0, -13.0, -14.0, -15.0] {
            gtx.extend_from_slice(&v.to_be_bytes());
        }
        let g_gtx = GeoidGrid::from_proj_gtx(&gtx).unwrap();
        assert_extent_matches("from_proj_gtx", &g_gtx);

        // 5. GeoidGrid::from_ngs_bin (little-endian).
        let mut bin = Vec::new();
        for f in [35.0_f64, 240.0_f64, 0.5_f64, 0.5_f64] {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        bin.extend_from_slice(&2_i32.to_le_bytes());
        bin.extend_from_slice(&3_i32.to_le_bytes());
        bin.extend_from_slice(&1_i32.to_le_bytes());
        for v in [-20.0_f32, -21.0, -22.0, -23.0, -24.0, -25.0] {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        let g_bin = GeoidGrid::from_ngs_bin(&bin).unwrap();
        assert_extent_matches("from_ngs_bin", &g_bin);

        // 6. GeoidGrid::from_isg.
        let isg = concat!(
            "begin_of_head ================================================\n",
            "model name    : TEST\n",
            "model type    : gravimetric\n",
            "data type     : geoid\n",
            "data format   : grid\n",
            "data units    : meters\n",
            "data ordering : N-to-S, W-to-E\n",
            "coord type    : geodetic\n",
            "coord units   : deg\n",
            "ISG format    = 2.0\n",
            "lat min       = 10.0\n",
            "lat max       = 11.0\n",
            "lon min       = 20.0\n",
            "lon max       = 22.0\n",
            "delta lat     = 1.0\n",
            "delta lon     = 1.0\n",
            "nrows         = 2\n",
            "ncols         = 3\n",
            "nodata        = -9999.0\n",
            "end_of_head ==================================================\n",
            "  1.0  2.0  3.0\n",
            "  4.0  5.0  6.0\n",
        );
        let g_isg = GeoidGrid::from_isg(isg.as_bytes()).unwrap();
        assert_extent_matches("from_isg", &g_isg);
    }
}
