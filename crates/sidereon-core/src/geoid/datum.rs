//! Datum, reference-frame, registration, unit, and error metadata for geoid grids.

use core::fmt;

use crate::frame_catalog::TerrestrialFrame;

/// Ellipsoidal / horizontal reference frame to which a geoid grid's undulation
/// values refer.
///
/// National vertical-datum conversion grids are tied to a specific geometric
/// reference frame (for example, NOAA GEOID18 refers to `NAD 83(2011)`, not
/// `WGS 84` or `ITRF2020`). Applying a grid to ellipsoidal heights expressed in
/// another frame introduces a systematic metre-level vertical bias unless the
/// coordinates are transformed first.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum GeoidReferenceFrame {
    /// No reference frame has been recorded for this grid.
    #[default]
    Unspecified,
    /// World Geodetic System 1984 (for example, NGA EGM96 and EGM2008).
    Wgs84,
    /// International Terrestrial Reference Frame 2008.
    Itrf2008,
    /// International Terrestrial Reference Frame 2014.
    Itrf2014,
    /// International Terrestrial Reference Frame 2020.
    Itrf2020,
    /// North American Datum of 1983 (2011), epoch 2010.00 (GEOID18 CONUS and
    /// Puerto Rico / USVI; GEOID12B CONUS and Alaska).
    Nad83_2011,
    /// North American Datum of 1983 (PA11), epoch 2010.00 (GEOID12B Hawaii and
    /// American Samoa).
    Nad83Pa11,
    /// North American Datum of 1983 (MA11), epoch 2010.00 (GEOID12B Guam and
    /// Northern Mariana Islands).
    Nad83Ma11,
    /// North American Datum of 1983 (CSRS) (Canada CGVD2013 and HT2_2010).
    Nad83Csrs,
    /// European Terrestrial Reference System 1989 (including ETRF2000 / RGF93).
    Etrs89,
    /// European Terrestrial Reference Frame 2020.
    Etrf2020,
    /// Geocentric Datum of Australia 2020 (AUSGeoid2020).
    Gda2020,
    /// Another named reference frame (such as an ISG 2.0 `ref frame` header
    /// value not covered by the variants above).
    Named(String),
}

impl GeoidReferenceFrame {
    /// Parse a reference-frame label from a grid header (for example an ISG 2.0
    /// `ref frame` field).
    ///
    /// Empty strings and the ISG `"---"` sentinel map to [`Self::Unspecified`].
    /// Recognized canonical labels map to their typed variants; any other
    /// non-empty label is preserved in [`Self::Named`].
    pub fn parse_label(label: &str) -> Self {
        let trimmed = label.trim();
        if trimmed.is_empty() || trimmed.bytes().all(|b| b == b'-') {
            return Self::Unspecified;
        }
        let compact: String = trimmed
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_uppercase())
            .collect();
        if compact.starts_with("WGS84") {
            Self::Wgs84
        } else if compact.starts_with("ITRF2020") || compact.starts_with("IGS20") {
            Self::Itrf2020
        } else if compact.starts_with("ITRF2014") || compact.starts_with("IGS14") {
            Self::Itrf2014
        } else if compact.starts_with("ITRF2008") || compact.starts_with("IGS08") {
            Self::Itrf2008
        } else if compact.starts_with("NAD832011") {
            Self::Nad83_2011
        } else if compact.starts_with("NAD83PA11") {
            Self::Nad83Pa11
        } else if compact.starts_with("NAD83MA11") {
            Self::Nad83Ma11
        } else if compact.starts_with("NAD83CSRS") {
            Self::Nad83Csrs
        } else if compact.starts_with("ETRF2020") {
            Self::Etrf2020
        } else if compact.starts_with("ETRS89")
            || compact.starts_with("ETRF2000")
            || compact.starts_with("RGF93")
        {
            Self::Etrs89
        } else if compact.starts_with("GDA2020") {
            Self::Gda2020
        } else {
            Self::Named(trimmed.to_string())
        }
    }

    /// Whether two frame designations refer to the same frame.
    ///
    /// [`Self::Named`] labels compare case-insensitively after trimming.
    pub fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Named(a), Self::Named(b)) => a.trim().eq_ignore_ascii_case(b.trim()),
            _ => self == other,
        }
    }
}

impl From<TerrestrialFrame> for GeoidReferenceFrame {
    fn from(frame: TerrestrialFrame) -> Self {
        match frame {
            TerrestrialFrame::Itrf2020 => Self::Itrf2020,
            TerrestrialFrame::Itrf2014 => Self::Itrf2014,
            TerrestrialFrame::Itrf2008 => Self::Itrf2008,
            TerrestrialFrame::Etrf2020 => Self::Etrf2020,
        }
    }
}

impl fmt::Display for GeoidReferenceFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unspecified => f.write_str("unspecified"),
            Self::Wgs84 => f.write_str("WGS 84"),
            Self::Itrf2008 => f.write_str("ITRF2008"),
            Self::Itrf2014 => f.write_str("ITRF2014"),
            Self::Itrf2020 => f.write_str("ITRF2020"),
            Self::Nad83_2011 => f.write_str("NAD 83(2011)"),
            Self::Nad83Pa11 => f.write_str("NAD 83(PA11)"),
            Self::Nad83Ma11 => f.write_str("NAD 83(MA11)"),
            Self::Nad83Csrs => f.write_str("NAD 83(CSRS)"),
            Self::Etrs89 => f.write_str("ETRS89"),
            Self::Etrf2020 => f.write_str("ETRF2020"),
            Self::Gda2020 => f.write_str("GDA2020"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// Vertical (orthometric or normal-height) datum realized by a geoid or
/// quasi-geoid grid.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum VerticalDatum {
    /// No vertical datum has been recorded for this grid.
    #[default]
    Unspecified,
    /// EGM96 global mean-sea-level geoid surface.
    Egm96,
    /// EGM2008 global mean-sea-level geoid surface.
    Egm2008,
    /// North American Vertical Datum of 1988 (CONUS and Alaska).
    Navd88,
    /// Puerto Rico Vertical Datum of 2002.
    Prvd02,
    /// Virgin Islands Vertical Datum of 2009.
    Vivd09,
    /// American Samoa Vertical Datum of 2002.
    Asvd02,
    /// Guam Vertical Datum of 2004.
    Guvd04,
    /// Northern Marianas Vertical Datum of 2003.
    Nmvd03,
    /// Canadian Geodetic Vertical Datum of 2013.
    Cgvd2013,
    /// Canadian Geodetic Vertical Datum of 1928.
    Cgvd28,
    /// Another named vertical datum (for example `"N2000"` or `"NGF-IGN69"`).
    Named(String),
}

impl VerticalDatum {
    /// Parse a vertical-datum label from a grid header (for example an ISG 2.0
    /// `height datum` field).
    pub fn parse_label(label: &str) -> Self {
        let trimmed = label.trim();
        if trimmed.is_empty() || trimmed.bytes().all(|b| b == b'-') {
            return Self::Unspecified;
        }
        let compact: String = trimmed
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_uppercase())
            .collect();
        match compact.as_str() {
            "EGM96" => Self::Egm96,
            "EGM2008" | "EGM08" => Self::Egm2008,
            "NAVD88" => Self::Navd88,
            "PRVD02" => Self::Prvd02,
            "VIVD09" => Self::Vivd09,
            "ASVD02" => Self::Asvd02,
            "GUVD04" => Self::Guvd04,
            "NMVD03" => Self::Nmvd03,
            "CGVD2013" => Self::Cgvd2013,
            "CGVD28" => Self::Cgvd28,
            _ => Self::Named(trimmed.to_string()),
        }
    }
}

impl fmt::Display for VerticalDatum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unspecified => f.write_str("unspecified"),
            Self::Egm96 => f.write_str("EGM96"),
            Self::Egm2008 => f.write_str("EGM2008"),
            Self::Navd88 => f.write_str("NAVD 88"),
            Self::Prvd02 => f.write_str("PRVD02"),
            Self::Vivd09 => f.write_str("VIVD09"),
            Self::Asvd02 => f.write_str("ASVD02"),
            Self::Guvd04 => f.write_str("GUVD04"),
            Self::Nmvd03 => f.write_str("NMVD03"),
            Self::Cgvd2013 => f.write_str("CGVD2013"),
            Self::Cgvd28 => f.write_str("CGVD28"),
            Self::Named(name) => f.write_str(name),
        }
    }
}

/// Interpolation method for evaluating a [`super::GeoidGrid`].
///
/// Agencies prescribe different interpolation kernels for their grids:
///
/// - **OSGeo PROJ `.gtx` (`vgridshift`)**: bilinear (`2x2`), matching
///   [`Self::Bilinear`] (`-ffp-contract=off`) or [`Self::BilinearProjFused`]
///   (`-ffp-contract=on`).
/// - **NOAA NGS NADCON5, VERTCON3, GEOCON, and NAPGD2022 / OGC GGXF
///   distributions** (NOAA Technical Memorandum NOS NGS 84): nine-point
///   (`3x3`) biquadratic fit ([`Self::NgsBiquadratic`]).
/// - **NOAA NGS `INTG` v3.4 executable and web calculator for GEOID18 and
///   GEOID12B `.bin` grids**: `6x6` / `4x4` Forsberg natural bicubic spline
///   with bilinear border fallback and `1e-4` deg node snap
///   ([`Self::NgsIntgSpline`]).
/// - **ISG 2.0 (`.isg`)**: the file format carries datum and grid metadata
///   without mandating a single interpolation kernel; select the kernel
///   prescribed by the contributing national agency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GeoidInterpolation {
    /// Bilinear interpolation (`2x2`), matching PROJ `vgridshift` with separate
    /// multiply-add arithmetic (`-ffp-contract=off`).
    Bilinear,
    /// Bilinear interpolation (`2x2`), matching PROJ `vgridshift` with fused
    /// multiply-add contraction (`-ffp-contract=on`).
    BilinearProjFused,
    /// Nine-point (`3x3`) biquadratic fit from NOAA Technical Memorandum NOS
    /// NGS 84 (Section 2 equations evaluated in binary64, preserving `biquad.f`'s
    /// east/north tie-break at half-cell midpoints).
    NgsBiquadratic,
    /// NOAA NGS `INTG` v3.4 natural bicubic spline (`6x6` interior, `4x4` near
    /// edges, bilinear on the outer ring, snapping to the southwest node within
    /// `1e-4` deg).
    NgsIntgSpline,
}

impl fmt::Display for GeoidInterpolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bilinear => f.write_str("bilinear (PROJ separate multiply-add)"),
            Self::BilinearProjFused => f.write_str("bilinear (PROJ fused multiply-add)"),
            Self::NgsBiquadratic => f.write_str("NOAA NOS NGS 84 nine-point biquadratic"),
            Self::NgsIntgSpline => f.write_str("NOAA INTG v3.4 bicubic spline"),
        }
    }
}

/// Datum, reference frame, and agency metadata carried by a [`super::GeoidGrid`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct GeoidReference {
    /// Ellipsoidal / horizontal reference frame the grid's undulations refer to.
    pub reference_frame: GeoidReferenceFrame,
    /// Vertical datum realized by the grid.
    pub vertical_datum: VerticalDatum,
    /// Optional model name (for example `"GEOID18"`, `"EGM96"`, `"ColFFTWG2020"`).
    pub model_name: Option<String>,
    /// Optional model year from a grid header (for example `"2018"`, `"2020"`).
    pub model_year: Option<String>,
    /// Optional reference ellipsoid name (for example `"GRS80"`, `"WGS84"`).
    pub reference_ellipsoid: Option<String>,
    /// Optional tide system (for example `"tide-free"`, `"mean-tide"`, `"zero-tide"`).
    pub tide_system: Option<String>,
    /// Optional EPSG code string from the grid header (for example `"4269"`, `"4997"`).
    pub epsg_code: Option<String>,
    /// Interpolation method prescribed by the publishing agency, when known.
    pub prescribed_interpolation: Option<GeoidInterpolation>,
}

impl GeoidReference {
    /// An empty metadata record with unspecified reference frame and vertical datum.
    pub fn unspecified() -> Self {
        Self::default()
    }

    /// Build a reference metadata record from a reference frame and vertical datum.
    pub fn new(reference_frame: GeoidReferenceFrame, vertical_datum: VerticalDatum) -> Self {
        Self {
            reference_frame,
            vertical_datum,
            ..Self::default()
        }
    }

    /// Metadata for NGA EGM96 (`WGS 84` / `EGM96`).
    pub fn egm96() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Wgs84,
            vertical_datum: VerticalDatum::Egm96,
            model_name: Some("EGM96".to_string()),
            model_year: Some("1996".to_string()),
            reference_ellipsoid: Some("WGS84".to_string()),
            tide_system: Some("tide-free".to_string()),
            epsg_code: Some("5773".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::Bilinear),
        }
    }

    /// Metadata for NGA EGM2008 (`WGS 84` / `EGM2008`).
    pub fn egm2008() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Wgs84,
            vertical_datum: VerticalDatum::Egm2008,
            model_name: Some("EGM2008".to_string()),
            model_year: Some("2008".to_string()),
            reference_ellipsoid: Some("WGS84".to_string()),
            tide_system: Some("tide-free".to_string()),
            epsg_code: Some("3855".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::Bilinear),
        }
    }

    /// Metadata for NOAA NGS GEOID18 CONUS (`NAD 83(2011)` / `NAVD 88`).
    pub fn geoid18_conus() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83_2011,
            vertical_datum: VerticalDatum::Navd88,
            model_name: Some("GEOID18".to_string()),
            model_year: Some("2018".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6319".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }

    /// Metadata for NOAA NGS GEOID18 Puerto Rico and U.S. Virgin Islands
    /// (`NAD 83(2011)` / `PRVD02`).
    pub fn geoid18_prvi() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83_2011,
            vertical_datum: VerticalDatum::Prvd02,
            model_name: Some("GEOID18".to_string()),
            model_year: Some("2018".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6319".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }

    /// Metadata for NOAA NGS GEOID12B CONUS (`NAD 83(2011)` / `NAVD 88`).
    pub fn geoid12b_conus() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83_2011,
            vertical_datum: VerticalDatum::Navd88,
            model_name: Some("GEOID12B".to_string()),
            model_year: Some("2015".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6319".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }

    /// Metadata for NOAA NGS GEOID12B Alaska (`NAD 83(2011)` / `NAVD 88`).
    pub fn geoid12b_alaska() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83_2011,
            vertical_datum: VerticalDatum::Navd88,
            model_name: Some("GEOID12B".to_string()),
            model_year: Some("2015".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6319".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }

    /// Metadata for NOAA NGS GEOID12B Hawaii (`NAD 83(PA11)` / local tidal).
    pub fn geoid12b_hawaii() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83Pa11,
            vertical_datum: VerticalDatum::Named("Local Tidal".to_string()),
            model_name: Some("GEOID12B".to_string()),
            model_year: Some("2015".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6321".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }

    /// Metadata for NOAA NGS GEOID12B American Samoa (`NAD 83(PA11)` / `ASVD02`).
    pub fn geoid12b_samoa() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83Pa11,
            vertical_datum: VerticalDatum::Asvd02,
            model_name: Some("GEOID12B".to_string()),
            model_year: Some("2015".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6321".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }

    /// Metadata for NOAA NGS GEOID12B Guam and Northern Mariana Islands
    /// (`NAD 83(MA11)` / `GUVD04`).
    pub fn geoid12b_guam() -> Self {
        Self {
            reference_frame: GeoidReferenceFrame::Nad83Ma11,
            vertical_datum: VerticalDatum::Guvd04,
            model_name: Some("GEOID12B".to_string()),
            model_year: Some("2015".to_string()),
            reference_ellipsoid: Some("GRS80".to_string()),
            tide_system: None,
            epsg_code: Some("6324".to_string()),
            prescribed_interpolation: Some(GeoidInterpolation::NgsIntgSpline),
        }
    }
}

/// Grid sample registration convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum GridRegistration {
    /// Node-centred (`PixelIsPoint`): sample `(i, j)` lies directly at
    /// `(lat_min_deg + i * dlat_deg, lon_min_deg + j * dlon_deg)`.
    ///
    /// Used by PROJ `.gtx`, NOAA NGS `.bin`, ISG 2.0 `.isg`, NGA EGM96 `.dac`,
    /// and NGA EGM2008 rasters.
    #[default]
    NodeCentered,
    /// Cell-centred (`PixelIsArea`): `(lat_min_deg, lon_min_deg)` is the
    /// southwest outer corner of cell `(0, 0)`, and sample `(i, j)` lies at the
    /// cell centre `(lat_min_deg + (i + 0.5) * dlat_deg, lon_min_deg + (j + 0.5) * dlon_deg)`.
    CellCentered,
}

/// Row ordering of input samples supplied when constructing a [`super::GeoidGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum GridRowOrder {
    /// Row 0 is the southernmost latitude (`lat_min_deg`) and rows ascend north.
    #[default]
    SouthToNorth,
    /// Row 0 is the northernmost latitude and rows descend south.
    NorthToSouth,
}

/// Length unit of undulation samples stored in a source grid file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum GeoidLengthUnit {
    /// SI metres (`1.0` m).
    #[default]
    Meters,
    /// Millimetres (`1e-3` m, as in legacy VERTCON `.gtx` files).
    Millimeters,
    /// Centimetres (`1e-2` m, as in EGM96 `WW15MGH.DAC`).
    Centimeters,
    /// International feet (`0.3048` m, used by ISG 2.0 `"feet"`).
    Feet,
    /// U.S. survey feet (`1200.0 / 3937.0` m).
    UsSurveyFeet,
}

impl GeoidLengthUnit {
    /// Exact multiplicative factor converting one unit into SI metres.
    pub fn to_meters_factor(self) -> f64 {
        match self {
            Self::Meters => 1.0,
            Self::Millimeters => 1.0e-3,
            Self::Centimeters => 1.0e-2,
            Self::Feet => 0.3048,
            Self::UsSurveyFeet => 1200.0 / 3937.0,
        }
    }
}

/// Descriptor for building a [`super::GeoidGrid`] from caller-supplied samples
/// with explicit registration, row order, units, and datum metadata.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GeoidGridSpec {
    /// Southern origin in degrees (node latitude for [`GridRegistration::NodeCentered`],
    /// outer south edge for [`GridRegistration::CellCentered`]).
    pub lat_min_deg: f64,
    /// Western origin in degrees (node longitude for [`GridRegistration::NodeCentered`],
    /// outer west edge for [`GridRegistration::CellCentered`]).
    pub lon_min_deg: f64,
    /// Latitude spacing in degrees (must be finite and positive).
    pub dlat_deg: f64,
    /// Longitude spacing in degrees (must be finite and positive).
    pub dlon_deg: f64,
    /// Latitude row count (must be `>= 1`).
    pub n_lat: usize,
    /// Longitude column count (must be `>= 1`).
    pub n_lon: usize,
    /// Sample registration convention.
    pub registration: GridRegistration,
    /// Row order of the caller-supplied sample slice.
    pub row_order: GridRowOrder,
    /// Length unit of the caller-supplied sample slice.
    pub unit: GeoidLengthUnit,
    /// Datum and reference-frame metadata attached to the grid.
    pub reference: GeoidReference,
}

impl GeoidGridSpec {
    /// Build a default node-centred, south-to-north, metre-unit grid specification.
    pub fn new(
        lat_min_deg: f64,
        lon_min_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        n_lat: usize,
        n_lon: usize,
    ) -> Self {
        Self {
            lat_min_deg,
            lon_min_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            registration: GridRegistration::NodeCentered,
            row_order: GridRowOrder::SouthToNorth,
            unit: GeoidLengthUnit::Meters,
            reference: GeoidReference::unspecified(),
        }
    }

    /// Set [`Self::registration`].
    #[must_use]
    pub fn with_registration(mut self, registration: GridRegistration) -> Self {
        self.registration = registration;
        self
    }

    /// Set [`Self::row_order`].
    #[must_use]
    pub fn with_row_order(mut self, row_order: GridRowOrder) -> Self {
        self.row_order = row_order;
        self
    }

    /// Set [`Self::unit`].
    #[must_use]
    pub fn with_unit(mut self, unit: GeoidLengthUnit) -> Self {
        self.unit = unit;
        self
    }

    /// Set [`Self::reference`].
    #[must_use]
    pub fn with_reference(mut self, reference: GeoidReference) -> Self {
        self.reference = reference;
        self
    }
}

/// Why a checked geoid lookup or height conversion failed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GeoidLookupError {
    /// A coordinate or height argument was not finite (`NaN` or `±∞`), or the
    /// computed result overflowed the finite binary64 range.
    NonFiniteCoordinate {
        /// The offending field (`"latitude"`, `"longitude"`, or `"height"`).
        field: &'static str,
    },
    /// A lookup coordinate fell outside the grid's sample extent.
    CoordinateOutsideGrid {
        /// The offending coordinate (`"latitude"` or `"longitude"`).
        field: &'static str,
    },
    /// The interpolation cell or stencil contains at least one no-data node.
    NoData,
    /// The grid is too small for the requested interpolation stencil.
    InsufficientGridSize {
        /// Minimum required latitude rows.
        min_rows: usize,
        /// Minimum required longitude columns.
        min_cols: usize,
        /// Actual latitude rows in the grid.
        rows: usize,
        /// Actual longitude columns in the grid.
        cols: usize,
    },
    /// The caller's coordinate reference frame does not match the grid's frame.
    ReferenceFrameMismatch {
        /// Reference frame recorded on the grid.
        grid_frame: GeoidReferenceFrame,
        /// Reference frame supplied by the caller.
        coordinate_frame: GeoidReferenceFrame,
    },
    /// Frame-checked conversion was requested for a concrete frame, but the
    /// grid has [`GeoidReferenceFrame::Unspecified`].
    UnspecifiedGridFrame {
        /// Reference frame supplied by the caller.
        coordinate_frame: GeoidReferenceFrame,
    },
}

impl fmt::Display for GeoidLookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteCoordinate { field } => {
                write!(f, "geoid lookup {field} value is not finite")
            }
            Self::CoordinateOutsideGrid { field } => {
                write!(f, "geoid lookup {field} coordinate is outside the grid")
            }
            Self::NoData => f.write_str("geoid lookup cell contains a no-data node"),
            Self::InsufficientGridSize {
                min_rows,
                min_cols,
                rows,
                cols,
            } => write!(
                f,
                "geoid interpolation requires at least {min_rows}x{min_cols} nodes, got {rows}x{cols}"
            ),
            Self::ReferenceFrameMismatch {
                grid_frame,
                coordinate_frame,
            } => write!(
                f,
                "geoid grid reference frame {grid_frame} does not match coordinate frame {coordinate_frame}; transform coordinates into {grid_frame} before applying this grid"
            ),
            Self::UnspecifiedGridFrame { coordinate_frame } => write!(
                f,
                "geoid grid has no recorded reference frame; attach its datum metadata with GeoidGrid::with_reference before converting {coordinate_frame} heights"
            ),
        }
    }
}

impl std::error::Error for GeoidLookupError {}
