//! Sans-IO byte readers for national-agency geoid grids (`.gtx`, NOAA NGS
//! `.bin`, and ISG 2.0 `.isg`) and general sample constructors.

use std::borrow::Cow;
use std::collections::BTreeMap;

use super::datum::{
    GeoidGridSpec, GeoidInterpolation, GeoidLengthUnit, GeoidReference, GeoidReferenceFrame,
    GridRegistration, GridRowOrder, VerticalDatum,
};
use super::{GeoidError, GeoidGrid, RasterEndian};

/// Official PROJ / NOAA `.gtx` binary32 no-data sentinel (`-88.8888`).
pub const PROJ_GTX_NODATA: f32 = -88.8888;

/// Positive NOAA NGS `.bin` binary32 no-data sentinel (`999.0`).
pub const NGS_BIN_NODATA: f32 = 999.0;

/// Negative NOAA NGS `.bin` binary32 no-data sentinel (`-999.0`).
pub const NGS_BIN_NODATA_NEG: f32 = -999.0;

/// Byte length of a PROJ `.gtx` header (four `f64` fields + two `i32` fields).
const GTX_HEADER_BYTES: usize = 40;

/// Byte length of a NOAA NGS `.bin` header (four `f64` fields + three `i32` fields).
const NGS_BIN_HEADER_BYTES: usize = 44;

/// Maximum scaled magnitude accepted as a valid `.gtx` undulation in metres,
/// matching PROJ's `GTXVerticalShiftGrid::isNodata`.
const PROJ_GTX_MAX_VALID_M: f64 = 1000.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IsgCoordUnits {
    Deg,
    Dms,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IsgColOrder {
    WestToEast,
    EastToWest,
}

impl GeoidGrid {
    /// Build a geoid grid from caller-supplied samples with explicit
    /// registration ([`GridRegistration::NodeCentered`] or
    /// [`GridRegistration::CellCentered`]), row order, length unit, optional
    /// no-data sentinel, and datum reference metadata.
    ///
    /// Every sample equal to `nodata_sentinel` (checked before unit scaling) is
    /// recorded in the grid's no-data mask rather than stored as a numeric
    /// undulation. Non-finite samples (`NaN`, `±∞`) always return
    /// [`GeoidError::NonFiniteValue`].
    ///
    /// # Examples
    ///
    /// ```
    /// use sidereon_core::geoid::{
    ///     GeoidGrid, GeoidGridSpec, GeoidInterpolation, GridRegistration,
    /// };
    ///
    /// let mut spec = GeoidGridSpec::new(40.0, -105.0, 1.0, 1.0, 2, 2);
    /// spec.registration = GridRegistration::CellCentered;
    /// let grid = GeoidGrid::from_samples(&spec, &[10.0, 20.0, 30.0, 40.0], None).unwrap();
    /// // Cell (0, 0) centre is at (40.5, -104.5); midpoint of all four centres is (41.0, -104.0).
    /// let mid = grid
    ///     .undulation_checked_deg(41.0, -104.0, GeoidInterpolation::Bilinear)
    ///     .unwrap();
    /// assert!((mid - 25.0).abs() <= 1.0e-12);
    /// ```
    pub fn from_samples(
        spec: &GeoidGridSpec,
        values: &[f64],
        nodata_sentinel: Option<f64>,
    ) -> Result<Self, GeoidError> {
        if spec.n_lat == 0 || spec.n_lon == 0 {
            return Err(GeoidError::InvalidDimensions {
                expected: 1,
                found: 0,
            });
        }
        let expected = spec
            .n_lat
            .checked_mul(spec.n_lon)
            .ok_or_else(|| GeoidError::Parse {
                reason: "geoid grid dimensions overflow".to_string(),
            })?;
        if values.len() != expected {
            return Err(GeoidError::InvalidDimensions {
                expected,
                found: values.len(),
            });
        }
        validate_spacing(
            spec.lat_min_deg,
            spec.lon_min_deg,
            spec.dlat_deg,
            spec.dlon_deg,
        )?;
        if let Some(nd) = nodata_sentinel {
            if !nd.is_finite() {
                return Err(GeoidError::Parse {
                    reason: "nodata sentinel must be finite".to_string(),
                });
            }
        }

        let scale = spec.unit.to_meters_factor();
        let mut values_m = vec![0.0_f64; expected];
        let mut nodata_mask: Option<Vec<bool>> = None;

        for src_row in 0..spec.n_lat {
            let dst_row = match spec.row_order {
                GridRowOrder::SouthToNorth => src_row,
                GridRowOrder::NorthToSouth => spec.n_lat - 1 - src_row,
            };
            for col in 0..spec.n_lon {
                let src_idx = src_row * spec.n_lon + col;
                let dst_idx = dst_row * spec.n_lon + col;
                let raw = values[src_idx];
                if !raw.is_finite() {
                    return Err(GeoidError::NonFiniteValue { index: src_idx });
                }
                if nodata_sentinel.is_some_and(|nd| raw == nd) {
                    let mask = nodata_mask.get_or_insert_with(|| vec![false; expected]);
                    mask[dst_idx] = true;
                } else {
                    let scaled = raw * scale;
                    if !scaled.is_finite() {
                        return Err(GeoidError::NonFiniteValue { index: src_idx });
                    }
                    values_m[dst_idx] = scaled;
                }
            }
        }

        let proj_extent = super::compute_proj_extent(
            spec.lat_min_deg,
            spec.lon_min_deg,
            spec.dlat_deg,
            spec.dlon_deg,
            spec.n_lat,
            spec.n_lon,
            spec.registration,
        );
        Ok(Self {
            lat_min_deg: spec.lat_min_deg,
            lon_min_deg: spec.lon_min_deg,
            dlat_deg: spec.dlat_deg,
            dlon_deg: spec.dlon_deg,
            n_lat: spec.n_lat,
            n_lon: spec.n_lon,
            values_m,
            nodata_mask,
            registration: spec.registration,
            reference: spec.reference.clone(),
            proj_extent,
        })
    }

    /// Build a cell-centred (`PixelIsArea`) geoid grid in SI metres from
    /// south-to-north row-major samples.
    ///
    /// `south_edge_deg` and `west_edge_deg` are the outer southwest edge of
    /// cell `(0, 0)`. Sample `(i, j)` lies at cell centre
    /// `(south_edge_deg + (i + 0.5) * dlat_deg, west_edge_deg + (j + 0.5) * dlon_deg)`.
    pub fn new_cell_centered(
        south_edge_deg: f64,
        west_edge_deg: f64,
        dlat_deg: f64,
        dlon_deg: f64,
        n_lat: usize,
        n_lon: usize,
        values_m: Vec<f64>,
    ) -> Result<Self, GeoidError> {
        let mut spec = GeoidGridSpec::new(
            south_edge_deg,
            west_edge_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
        );
        spec.registration = GridRegistration::CellCentered;
        Self::from_samples(&spec, &values_m, None)
    }

    /// Parse any global or regional PROJ / NOAA `.gtx` vertical-shift grid from
    /// raw bytes (assuming samples in SI metres).
    ///
    /// The `.gtx` header is 40 big-endian bytes: four `f64` values
    /// (`south_deg`, `west_deg`, `dlat_deg`, `dlon_deg`) followed by two `i32`
    /// dimensions (`n_lat`, `n_lon`), then `n_lat * n_lon` big-endian `f32`
    /// samples stored south-to-north, west-to-east.
    ///
    /// Samples equal to [`PROJ_GTX_NODATA`] (`-88.8888`) or with scaled
    /// magnitude above `1000` m (matching PROJ's `GTXVerticalShiftGrid::isNodata`)
    /// are recorded in the no-data mask so lookups never synthesize a height
    /// from the marker. Non-finite samples (`NaN`, `±∞`) return
    /// [`GeoidError::NonFiniteValue`]. Declared dimensions are checked against
    /// `bytes.len()` before allocating.
    ///
    /// PROJ prescribes bilinear interpolation (`vgridshift`) for `.gtx` grids;
    /// evaluate with [`GeoidGrid::undulation_proj_rad`] or
    /// [`GeoidGrid::undulation_checked_rad`] using [`GeoidInterpolation::Bilinear`]
    /// or [`GeoidInterpolation::BilinearProjFused`]. Because `.gtx` headers do
    /// not carry datum identifiers, attach the grid's frame and vertical datum
    /// via [`GeoidGrid::with_reference`] before frame-checked height conversion.
    ///
    /// # Examples
    ///
    /// ```
    /// use sidereon_core::geoid::{GeoidGrid, GeoidInterpolation, PROJ_GTX_NODATA};
    ///
    /// let mut bytes = Vec::new();
    /// for field in [40.0_f64, -105.0, 0.5, 0.5] {
    ///     bytes.extend_from_slice(&field.to_be_bytes());
    /// }
    /// bytes.extend_from_slice(&2_i32.to_be_bytes());
    /// bytes.extend_from_slice(&2_i32.to_be_bytes());
    /// for sample in [-17.0_f32, -16.0, -15.0, PROJ_GTX_NODATA] {
    ///     bytes.extend_from_slice(&sample.to_be_bytes());
    /// }
    /// let grid = GeoidGrid::from_proj_gtx(&bytes).unwrap();
    /// assert!(grid.has_nodata());
    /// assert_eq!(
    ///     grid.undulation_or_gap_deg(40.25, -104.75, GeoidInterpolation::Bilinear),
    ///     Ok(None)
    /// );
    /// ```
    pub fn from_proj_gtx(bytes: &[u8]) -> Result<Self, GeoidError> {
        Self::from_proj_gtx_with_unit(bytes, GeoidLengthUnit::Meters)
    }

    /// Parse a PROJ / NOAA `.gtx` vertical-shift grid whose samples are stored
    /// in `unit` (for example [`GeoidLengthUnit::Millimeters`] for legacy
    /// `vertcon*.gtx` files).
    pub fn from_proj_gtx_with_unit(
        bytes: &[u8],
        unit: GeoidLengthUnit,
    ) -> Result<Self, GeoidError> {
        if bytes.len() < GTX_HEADER_BYTES {
            return Err(GeoidError::Parse {
                reason: format!(
                    "PROJ .gtx header requires at least {GTX_HEADER_BYTES} bytes, got {}",
                    bytes.len()
                ),
            });
        }

        let south_deg = read_f64_endian(bytes, 0, RasterEndian::Big);
        let west_deg = read_f64_endian(bytes, 8, RasterEndian::Big);
        let dlat_deg = read_f64_endian(bytes, 16, RasterEndian::Big);
        let dlon_deg = read_f64_endian(bytes, 24, RasterEndian::Big);
        let n_lat_i32 = read_i32_endian(bytes, 32, RasterEndian::Big);
        let n_lon_i32 = read_i32_endian(bytes, 36, RasterEndian::Big);

        let (n_lat, n_lon) = parse_positive_i32_dims(n_lat_i32, n_lon_i32, "PROJ .gtx")?;
        validate_spacing(south_deg, west_deg, dlat_deg, dlon_deg)?;
        validate_geographic_extents(
            south_deg,
            west_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            "PROJ .gtx",
        )?;

        let count = n_lat.checked_mul(n_lon).ok_or_else(|| GeoidError::Parse {
            reason: "PROJ .gtx grid dimensions overflow".to_string(),
        })?;
        let expected_bytes = count
            .checked_mul(4)
            .and_then(|n| n.checked_add(GTX_HEADER_BYTES))
            .ok_or_else(|| GeoidError::Parse {
                reason: "PROJ .gtx byte length overflows".to_string(),
            })?;
        if bytes.len() != expected_bytes {
            return Err(GeoidError::Parse {
                reason: format!(
                    "PROJ .gtx expected {expected_bytes} bytes ({n_lat} x {n_lon} f32 samples), got {}",
                    bytes.len()
                ),
            });
        }

        let scale = unit.to_meters_factor();
        let mut values_m = vec![0.0_f64; count];
        let mut nodata_mask: Option<Vec<bool>> = None;

        for (index, chunk) in bytes[GTX_HEADER_BYTES..]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let raw = f32::from_be_bytes(*chunk);
            if !raw.is_finite() {
                return Err(GeoidError::NonFiniteValue { index });
            }
            let scaled = f64::from(raw) * scale;
            if raw == PROJ_GTX_NODATA
                || scaled > PROJ_GTX_MAX_VALID_M
                || scaled < -PROJ_GTX_MAX_VALID_M
            {
                let mask = nodata_mask.get_or_insert_with(|| vec![false; count]);
                mask[index] = true;
            } else {
                values_m[index] = scaled;
            }
        }

        let mut reference = GeoidReference::unspecified();
        reference.prescribed_interpolation = Some(GeoidInterpolation::Bilinear);

        let proj_extent = super::compute_proj_extent(
            south_deg,
            west_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            GridRegistration::NodeCentered,
        );
        Ok(Self {
            lat_min_deg: south_deg,
            lon_min_deg: west_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            values_m,
            nodata_mask,
            registration: GridRegistration::NodeCentered,
            reference,
            proj_extent,
        })
    }

    /// Parse a NOAA NGS binary `.bin` geoid grid (GEOID18, GEOID12B, GEOID09,
    /// GEOID03, GEOID99) in either little-endian (`Format_pc`) or big-endian
    /// (`Format_unix`) byte order.
    ///
    /// The 44-byte header stores four `f64` values (`glamn`, `glomn`, `dgla`,
    /// `dglo`) and three `i32` values (`nla`, `nlo`, `ikind`), followed by
    /// `nla * nlo` `f32` samples in metres, ordered south-to-north and
    /// west-to-east. Byte order is detected exclusively from `ikind == 1` at
    /// bytes `40..44` as the NOAA NGS format defines (`[1, 0, 0, 0]` for
    /// little-endian, `[0, 0, 0, 1]` for big-endian); any other `ikind` value
    /// returns [`GeoidError::Parse`] and byte order is never guessed silently.
    ///
    /// Samples equal to [`NGS_BIN_NODATA`] (`999.0`) or [`NGS_BIN_NODATA_NEG`]
    /// (`-999.0`) are recorded in the no-data mask; non-finite samples return
    /// [`GeoidError::NonFiniteValue`]. Declared dimensions are verified against
    /// `bytes.len()` before allocating.
    ///
    /// Because `.bin` headers do not store the horizontal or vertical datum,
    /// use [`GeoidGrid::from_ngs_bin_with_reference`] or
    /// [`GeoidGrid::with_reference`] to record the model's frame (for example
    /// [`GeoidReference::geoid18_conus`] for `NAD 83(2011)` / `NAVD 88`).
    ///
    /// # Examples
    ///
    /// ```
    /// use sidereon_core::geoid::{GeoidGrid, GeoidReference};
    ///
    /// let mut bytes = Vec::new();
    /// for field in [18.0_f64, 293.0, 0.5, 0.5] {
    ///     bytes.extend_from_slice(&field.to_le_bytes());
    /// }
    /// for field in [3_i32, 3, 1] {
    ///     bytes.extend_from_slice(&field.to_le_bytes());
    /// }
    /// for sample in [-40.0_f32; 9] {
    ///     bytes.extend_from_slice(&sample.to_le_bytes());
    /// }
    /// let grid = GeoidGrid::from_ngs_bin_with_reference(
    ///     &bytes,
    ///     GeoidReference::geoid18_prvi(),
    /// )
    /// .unwrap();
    /// assert_eq!(grid.undulation_biquadratic_deg(18.5, -66.5), Ok(-40.0));
    /// ```
    pub fn from_ngs_bin(bytes: &[u8]) -> Result<Self, GeoidError> {
        let mut reference = GeoidReference::unspecified();
        reference.prescribed_interpolation = Some(GeoidInterpolation::NgsIntgSpline);
        Self::from_ngs_bin_with_reference(bytes, reference)
    }

    /// Parse a NOAA NGS binary `.bin` geoid grid and attach `reference` datum
    /// metadata (for example [`GeoidReference::geoid18_conus`] or
    /// [`GeoidReference::geoid12b_alaska`]).
    pub fn from_ngs_bin_with_reference(
        bytes: &[u8],
        reference: GeoidReference,
    ) -> Result<Self, GeoidError> {
        if bytes.len() < NGS_BIN_HEADER_BYTES {
            return Err(GeoidError::Parse {
                reason: format!(
                    "NOAA NGS .bin header requires at least {NGS_BIN_HEADER_BYTES} bytes, got {}",
                    bytes.len()
                ),
            });
        }

        let ikind_bytes = [bytes[40], bytes[41], bytes[42], bytes[43]];
        let endian = match (
            i32::from_le_bytes(ikind_bytes),
            i32::from_be_bytes(ikind_bytes),
        ) {
            (1, _) => RasterEndian::Little,
            (_, 1) => RasterEndian::Big,
            (le, be) => {
                return Err(GeoidError::Parse {
                    reason: format!(
                        "NOAA NGS .bin header has invalid ikind (le={le}, be={be}; expected 1)"
                    ),
                });
            }
        };

        let glamn = read_f64_endian(bytes, 0, endian);
        let glomn = read_f64_endian(bytes, 8, endian);
        let dgla = read_f64_endian(bytes, 16, endian);
        let dglo = read_f64_endian(bytes, 24, endian);
        let nla_i32 = read_i32_endian(bytes, 32, endian);
        let nlo_i32 = read_i32_endian(bytes, 36, endian);

        let (n_lat, n_lon) = parse_positive_i32_dims(nla_i32, nlo_i32, "NOAA NGS .bin")?;
        validate_spacing(glamn, glomn, dgla, dglo)?;
        validate_geographic_extents(glamn, glomn, dgla, dglo, n_lat, n_lon, "NOAA NGS .bin")?;

        let count = n_lat.checked_mul(n_lon).ok_or_else(|| GeoidError::Parse {
            reason: "NOAA NGS .bin grid dimensions overflow".to_string(),
        })?;
        let expected_bytes = count
            .checked_mul(4)
            .and_then(|n| n.checked_add(NGS_BIN_HEADER_BYTES))
            .ok_or_else(|| GeoidError::Parse {
                reason: "NOAA NGS .bin byte length overflows".to_string(),
            })?;
        if bytes.len() != expected_bytes {
            return Err(GeoidError::Parse {
                reason: format!(
                    "NOAA NGS .bin expected {expected_bytes} bytes ({n_lat} x {n_lon} f32 samples), got {}",
                    bytes.len()
                ),
            });
        }

        let mut values_m = vec![0.0_f64; count];
        let mut nodata_mask: Option<Vec<bool>> = None;

        for (index, chunk) in bytes[NGS_BIN_HEADER_BYTES..]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let raw = endian.read_f32(*chunk);
            if !raw.is_finite() {
                return Err(GeoidError::NonFiniteValue { index });
            }
            if raw == NGS_BIN_NODATA || raw == NGS_BIN_NODATA_NEG {
                let mask = nodata_mask.get_or_insert_with(|| vec![false; count]);
                mask[index] = true;
            } else {
                values_m[index] = f64::from(raw);
            }
        }

        let proj_extent = super::compute_proj_extent(
            glamn,
            glomn,
            dgla,
            dglo,
            n_lat,
            n_lon,
            GridRegistration::NodeCentered,
        );
        Ok(Self {
            lat_min_deg: glamn,
            lon_min_deg: glomn,
            dlat_deg: dgla,
            dlon_deg: dglo,
            n_lat,
            n_lon,
            values_m,
            nodata_mask,
            registration: GridRegistration::NodeCentered,
            reference,
            proj_extent,
        })
    }

    /// Parse an International Service for the Geoid (ISG) version 2.0 text grid
    /// (`.isg`) from raw bytes.
    ///
    /// Supports:
    /// - both row orderings (`N-to-S` / `N-S` and `S-to-N` / `S-N`) and both
    ///   column orderings (`W-to-E` / `W-E` and `E-to-W` / `E-W`), normalized
    ///   internally to south-to-north, west-to-east;
    /// - both geodetic coordinate unit styles (`dms`, including full `D°M'S"`,
    ///   minute-second `M'S"`, and second-only `S"`, as well as decimal `deg`);
    /// - both undulation data units (`meters` and international `feet`, scaled
    ///   to SI metres);
    /// - header-declared `nodata` sentinels (checked before unit scaling and
    ///   stored in the no-data mask);
    /// - automatic extraction of `ref frame`, `height datum`, `model name`,
    ///   `model year`, `ref ellipsoid`, `tide system`, and `EPSG code` into
    ///   [`GeoidGrid::reference`].
    ///
    /// Sparse point clouds (`data format : sparse`), projected grids
    /// (`coord type : projected`), non-2.0 ISG files, truncated data sections,
    /// inconsistent row/column counts, and non-finite sample tokens return
    /// typed [`GeoidError`] variants without large allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// use sidereon_core::geoid::{GeoidGrid, GeoidReferenceFrame, VerticalDatum};
    ///
    /// let isg = "\
    /// begin_of_head ================================================
    /// model name     : DEMO
    /// model year     : 2024
    /// model type     : gravimetric
    /// data type      : geoid
    /// data format    : grid
    /// data units     : meters
    /// data ordering  : S-to-N, W-to-E
    /// ref ellipsoid  : GRS80
    /// ref frame      : ITRF2014
    /// height datum   : ---
    /// tide system    : tide-free
    /// coord type     : geodetic
    /// coord units    : deg
    /// map projection : ---
    /// EPSG code      : 7912
    /// lat min        =   40.000000
    /// lat max        =   41.000000
    /// lon min        =  -10.000000
    /// lon max        =   -9.000000
    /// delta lat      =    1.000000
    /// delta lon      =    1.000000
    /// nrows          =           2
    /// ncols          =           2
    /// nodata         =  -9999.0000
    /// creation date  =  01/01/2024
    /// ISG format     =         2.0
    /// end_of_head ==================================================
    ///    10.0000    20.0000
    ///    30.0000    40.0000
    /// ";
    /// let grid = GeoidGrid::from_isg(isg.as_bytes()).unwrap();
    /// assert_eq!(grid.reference().reference_frame, GeoidReferenceFrame::Itrf2014);
    /// assert_eq!(grid.reference().vertical_datum, VerticalDatum::Unspecified);
    /// assert_eq!(grid.undulation_deg(40.0, -10.0), 10.0);
    /// ```
    pub fn from_isg(bytes: &[u8]) -> Result<Self, GeoidError> {
        let text = decode_isg_text(bytes)?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);

        let mut lines = text.lines();
        let mut found_begin = false;
        for line in lines.by_ref() {
            if is_isg_delimiter(line, "begin_of_head") {
                found_begin = true;
                break;
            }
        }
        if !found_begin {
            return Err(GeoidError::Parse {
                reason: "ISG 2.0 header missing begin_of_head".to_string(),
            });
        }

        let mut headers: BTreeMap<String, String> = BTreeMap::new();
        let mut found_end = false;
        let mut header_end_byte_offset: Option<usize> = None;
        let base_ptr = text.as_ptr() as usize;

        for line in lines {
            if is_isg_delimiter(line, "end_of_head") {
                found_end = true;
                let line_end = (line.as_ptr() as usize - base_ptr) + line.len();
                header_end_byte_offset = Some(line_end);
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((key, value)) = split_isg_header_line(trimmed) else {
                return Err(GeoidError::Parse {
                    reason: format!("malformed ISG 2.0 header line: {trimmed:?}"),
                });
            };
            headers.insert(key, value);
        }

        if !found_end {
            return Err(GeoidError::Parse {
                reason: "ISG 2.0 header missing end_of_head".to_string(),
            });
        }

        let version = require_isg_header(&headers, "isg format")?;
        if version != "2.0" && version != "2.00" {
            return Err(GeoidError::Parse {
                reason: format!("unsupported ISG format version {version:?} (expected 2.0)"),
            });
        }

        let data_format = require_isg_header(&headers, "data format")?;
        if !data_format.eq_ignore_ascii_case("grid") {
            return Err(GeoidError::Parse {
                reason: format!(
                    "unsupported ISG 2.0 data format {data_format:?} (only \"grid\" is supported)"
                ),
            });
        }

        let coord_type = require_isg_header(&headers, "coord type")?;
        if !coord_type.eq_ignore_ascii_case("geodetic") {
            return Err(GeoidError::Parse {
                reason: format!(
                    "unsupported ISG 2.0 coord type {coord_type:?} (only \"geodetic\" is supported)"
                ),
            });
        }

        let unit = parse_isg_data_units(require_isg_header(&headers, "data units")?)?;
        let coord_units = parse_isg_coord_units(require_isg_header(&headers, "coord units")?)?;
        let (row_order, col_order) = match headers.get("data ordering") {
            Some(ordering) if !is_isg_missing_sentinel(ordering) => parse_isg_ordering(ordering)?,
            _ => (GridRowOrder::NorthToSouth, IsgColOrder::WestToEast),
        };

        let lat_min_deg = parse_isg_angle(
            require_isg_header(&headers, "lat min")?,
            coord_units,
            "lat min",
        )?;
        let lat_max_deg = parse_isg_angle(
            require_isg_header(&headers, "lat max")?,
            coord_units,
            "lat max",
        )?;
        let lon_min_deg = parse_isg_angle(
            require_isg_header(&headers, "lon min")?,
            coord_units,
            "lon min",
        )?;
        let lon_max_deg = parse_isg_angle(
            require_isg_header(&headers, "lon max")?,
            coord_units,
            "lon max",
        )?;
        let dlat_deg = parse_isg_angle(
            require_isg_header(&headers, "delta lat")?,
            coord_units,
            "delta lat",
        )?;
        let dlon_deg = parse_isg_angle(
            require_isg_header(&headers, "delta lon")?,
            coord_units,
            "delta lon",
        )?;

        let n_lat = parse_isg_usize(require_isg_header(&headers, "nrows")?, "nrows")?;
        let n_lon = parse_isg_usize(require_isg_header(&headers, "ncols")?, "ncols")?;
        if n_lat == 0 || n_lon == 0 {
            return Err(GeoidError::InvalidDimensions {
                expected: 1,
                found: 0,
            });
        }

        validate_spacing(lat_min_deg, lon_min_deg, dlat_deg, dlon_deg)?;
        if lat_max_deg < lat_min_deg - 1.0e-9 {
            return Err(GeoidError::Parse {
                reason: format!(
                    "ISG 2.0 lat max ({lat_max_deg}) is less than lat min ({lat_min_deg})"
                ),
            });
        }
        if (n_lon > 1 && lon_max_deg <= lon_min_deg) || lon_max_deg < lon_min_deg - 1.0e-9 {
            return Err(GeoidError::Parse {
                reason: format!(
                    "ISG 2.0 lon max ({lon_max_deg}) must exceed lon min ({lon_min_deg})"
                ),
            });
        }
        let dlat_deg = resolve_isg_axis_step(
            lat_min_deg,
            lat_max_deg,
            dlat_deg,
            n_lat,
            coord_units,
            "nrows",
        )?;
        let dlon_deg = resolve_isg_axis_step(
            lon_min_deg,
            lon_max_deg,
            dlon_deg,
            n_lon,
            coord_units,
            "ncols",
        )?;
        validate_geographic_extents(
            lat_min_deg,
            lon_min_deg,
            dlat_deg,
            dlon_deg,
            n_lat,
            n_lon,
            "ISG 2.0",
        )?;

        let nodata = match headers.get("nodata") {
            Some(val) if !is_isg_missing_sentinel(val) => {
                let parsed = val.parse::<f64>().map_err(|_| GeoidError::Parse {
                    reason: format!("ISG 2.0 nodata is not a number: {val:?}"),
                })?;
                if !parsed.is_finite() {
                    return Err(GeoidError::Parse {
                        reason: format!("ISG 2.0 nodata must be finite, got {val:?}"),
                    });
                }
                Some(parsed)
            }
            _ => None,
        };

        let body = &text[header_end_byte_offset.unwrap_or(text.len())..];
        let expected = n_lat.checked_mul(n_lon).ok_or_else(|| GeoidError::Parse {
            reason: "ISG 2.0 grid dimensions overflow".to_string(),
        })?;
        // Each whitespace-separated numeric token takes at least 2 bytes (1 digit + 1 separator)
        // except possibly the final token. Refuse impossible dimensions before allocating.
        let max_possible_tokens = body.len().saturating_add(1) / 2;
        if expected > max_possible_tokens {
            return Err(GeoidError::Parse {
                reason: format!(
                    "ISG 2.0 declares {n_lat} x {n_lon} ({expected}) samples, exceeding the data section size"
                ),
            });
        }

        let mut values_m = vec![0.0_f64; expected];
        let mut nodata_mask: Option<Vec<bool>> = None;
        let scale = unit.to_meters_factor();
        let mut src_row = 0usize;

        for line in body.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if src_row >= n_lat {
                return Err(GeoidError::Parse {
                    reason: format!("ISG 2.0 data section has more than {n_lat} rows"),
                });
            }
            let dst_row = match row_order {
                GridRowOrder::NorthToSouth => n_lat - 1 - src_row,
                GridRowOrder::SouthToNorth => src_row,
            };
            let mut src_col = 0usize;
            for token in line.split_whitespace() {
                if src_col >= n_lon {
                    return Err(GeoidError::Parse {
                        reason: format!("ISG 2.0 row {src_row} has more than {n_lon} columns"),
                    });
                }
                let dst_col = match col_order {
                    IsgColOrder::WestToEast => src_col,
                    IsgColOrder::EastToWest => n_lon - 1 - src_col,
                };
                let dst_idx = dst_row * n_lon + dst_col;
                let raw = token.parse::<f64>().map_err(|_| GeoidError::Parse {
                    reason: format!(
                        "ISG 2.0 sample at row {src_row}, col {src_col} is not a number: {token:?}"
                    ),
                })?;
                if !raw.is_finite() {
                    return Err(GeoidError::NonFiniteValue { index: dst_idx });
                }
                if nodata.is_some_and(|nd| raw == nd) {
                    let mask = nodata_mask.get_or_insert_with(|| vec![false; expected]);
                    mask[dst_idx] = true;
                } else {
                    let scaled = raw * scale;
                    if !scaled.is_finite() {
                        return Err(GeoidError::NonFiniteValue { index: dst_idx });
                    }
                    values_m[dst_idx] = scaled;
                }
                src_col += 1;
            }
            if src_col != n_lon {
                return Err(GeoidError::Parse {
                    reason: format!(
                        "ISG 2.0 row {src_row} has {src_col} columns, expected {n_lon}"
                    ),
                });
            }
            src_row += 1;
        }

        if src_row != n_lat {
            return Err(GeoidError::Parse {
                reason: format!("ISG 2.0 data section has {src_row} rows, expected {n_lat}"),
            });
        }

        let reference = GeoidReference {
            reference_frame: headers
                .get("ref frame")
                .map(|s| GeoidReferenceFrame::parse_label(s))
                .unwrap_or(GeoidReferenceFrame::Unspecified),
            vertical_datum: headers
                .get("height datum")
                .map(|s| VerticalDatum::parse_label(s))
                .unwrap_or(VerticalDatum::Unspecified),
            model_name: optional_isg_text(&headers, "model name"),
            model_year: optional_isg_text(&headers, "model year"),
            reference_ellipsoid: optional_isg_text(&headers, "ref ellipsoid"),
            tide_system: optional_isg_text(&headers, "tide system"),
            epsg_code: optional_isg_text(&headers, "epsg code"),
            prescribed_interpolation: None,
        };

        let proj_extent = super::compute_proj_extent(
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
            nodata_mask,
            registration: GridRegistration::NodeCentered,
            reference,
            proj_extent,
        })
    }
}

pub(super) fn validate_spacing(
    lat_min_deg: f64,
    lon_min_deg: f64,
    dlat_deg: f64,
    dlon_deg: f64,
) -> Result<(), GeoidError> {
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
    Ok(())
}

fn validate_geographic_extents(
    south_deg: f64,
    west_deg: f64,
    dlat_deg: f64,
    dlon_deg: f64,
    n_lat: usize,
    n_lon: usize,
    format: &str,
) -> Result<(), GeoidError> {
    let north_deg = south_deg + (n_lat as f64 - 1.0) * dlat_deg;
    if !north_deg.is_finite() || south_deg < -90.0 - 1.0e-6 || north_deg > 90.0 + 1.0e-6 {
        return Err(GeoidError::Parse {
            reason: format!(
                "{format} latitude extent [{south_deg}, {north_deg}] exceeds [-90, 90]"
            ),
        });
    }
    let lon_span_deg = (n_lon as f64 - 1.0) * dlon_deg;
    if !lon_span_deg.is_finite()
        || west_deg < -360.0 - 1.0e-6
        || west_deg > 360.0 + 1.0e-6
        || lon_span_deg > 360.0 + 1.0e-4
    {
        return Err(GeoidError::Parse {
            reason: format!(
                "{format} longitude extent west={west_deg}, span={lon_span_deg} is out of range"
            ),
        });
    }
    Ok(())
}

fn parse_positive_i32_dims(
    n_lat: i32,
    n_lon: i32,
    format: &str,
) -> Result<(usize, usize), GeoidError> {
    if n_lat <= 0 || n_lon <= 0 {
        return Err(GeoidError::Parse {
            reason: format!("{format} dimensions must be positive, got ({n_lat}, {n_lon})"),
        });
    }
    let rows = usize::try_from(n_lat).map_err(|_| GeoidError::Parse {
        reason: format!("{format} row count {n_lat} overflows usize"),
    })?;
    let cols = usize::try_from(n_lon).map_err(|_| GeoidError::Parse {
        reason: format!("{format} column count {n_lon} overflows usize"),
    })?;
    Ok((rows, cols))
}

fn read_f64_endian(bytes: &[u8], offset: usize, endian: RasterEndian) -> f64 {
    let raw: [u8; 8] = bytes[offset..offset + 8]
        .try_into()
        .expect("validated header length");
    match endian {
        RasterEndian::Little => f64::from_le_bytes(raw),
        RasterEndian::Big => f64::from_be_bytes(raw),
    }
}

fn read_i32_endian(bytes: &[u8], offset: usize, endian: RasterEndian) -> i32 {
    let raw: [u8; 4] = bytes[offset..offset + 4]
        .try_into()
        .expect("validated header length");
    match endian {
        RasterEndian::Little => i32::from_le_bytes(raw),
        RasterEndian::Big => i32::from_be_bytes(raw),
    }
}

fn decode_isg_text(bytes: &[u8]) -> Result<Cow<'_, str>, GeoidError> {
    if bytes.contains(&0) {
        return Err(GeoidError::Parse {
            reason: "ISG 2.0 input contains NUL bytes".to_string(),
        });
    }
    if let Ok(s) = core::str::from_utf8(bytes) {
        return Ok(Cow::Borrowed(s));
    }
    // Some legacy ISG exporters encode the degree sign as ISO-8859-1 0xB0.
    // Accept only valid ASCII + 0xB0 degree bytes when UTF-8 decoding fails.
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if b < 0x80 {
            out.push(b as char);
        } else if b == 0xB0 {
            out.push('°');
        } else {
            return Err(GeoidError::Parse {
                reason: "ISG 2.0 input is not valid UTF-8".to_string(),
            });
        }
    }
    Ok(Cow::Owned(out))
}

fn is_isg_delimiter(line: &str, keyword: &str) -> bool {
    let trimmed = line.trim();
    match trimmed.strip_prefix(keyword) {
        Some(rest) => rest.is_empty() || rest.starts_with([' ', '\t', '=']),
        None => false,
    }
}

fn split_isg_header_line(trimmed: &str) -> Option<(String, String)> {
    let sep_idx = trimmed.find([':', '='])?;
    let key = trimmed[..sep_idx].trim().to_ascii_lowercase();
    let value = trimmed[sep_idx + 1..].trim().to_string();
    if key.is_empty() {
        return None;
    }
    Some((key, value))
}

fn require_isg_header<'a>(
    headers: &'a BTreeMap<String, String>,
    key: &str,
) -> Result<&'a str, GeoidError> {
    headers
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| GeoidError::Parse {
            reason: format!("ISG 2.0 header missing required field {key:?}"),
        })
}

fn is_isg_missing_sentinel(val: &str) -> bool {
    let t = val.trim();
    t.is_empty() || t.bytes().all(|b| b == b'-')
}

fn optional_isg_text(headers: &BTreeMap<String, String>, key: &str) -> Option<String> {
    headers
        .get(key)
        .filter(|v| !is_isg_missing_sentinel(v))
        .map(|v| v.trim().to_string())
}

fn parse_isg_data_units(val: &str) -> Result<GeoidLengthUnit, GeoidError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "meters" | "metres" | "meter" | "metre" | "m" => Ok(GeoidLengthUnit::Meters),
        "feet" | "foot" | "ft" => Ok(GeoidLengthUnit::Feet),
        _ => Err(GeoidError::Parse {
            reason: format!(
                "unsupported ISG 2.0 data units {val:?} (expected \"meters\" or \"feet\")"
            ),
        }),
    }
}

fn parse_isg_coord_units(val: &str) -> Result<IsgCoordUnits, GeoidError> {
    match val.trim().to_ascii_lowercase().as_str() {
        "deg" | "degrees" | "degree" => Ok(IsgCoordUnits::Deg),
        "dms" => Ok(IsgCoordUnits::Dms),
        _ => Err(GeoidError::Parse {
            reason: format!(
                "unsupported ISG 2.0 coord units {val:?} (expected \"deg\" or \"dms\")"
            ),
        }),
    }
}

fn parse_isg_ordering(val: &str) -> Result<(GridRowOrder, IsgColOrder), GeoidError> {
    let mut parts = val.split(',');
    let row_part = parts
        .next()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let col_part = parts
        .next()
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if parts.next().is_some() {
        return Err(GeoidError::Parse {
            reason: format!("unsupported ISG 2.0 data ordering {val:?}"),
        });
    }
    let row_order = match row_part.as_str() {
        "n-to-s" | "n-s" => GridRowOrder::NorthToSouth,
        "s-to-n" | "s-n" => GridRowOrder::SouthToNorth,
        _ => {
            return Err(GeoidError::Parse {
                reason: format!("unsupported ISG 2.0 row ordering {val:?}"),
            });
        }
    };
    let col_order = match col_part.as_str() {
        "w-to-e" | "w-e" => IsgColOrder::WestToEast,
        "e-to-w" | "e-w" => IsgColOrder::EastToWest,
        _ => {
            return Err(GeoidError::Parse {
                reason: format!("unsupported ISG 2.0 column ordering {val:?}"),
            });
        }
    };
    Ok((row_order, col_order))
}

fn parse_isg_usize(val: &str, field: &'static str) -> Result<usize, GeoidError> {
    val.trim().parse::<usize>().map_err(|_| GeoidError::Parse {
        reason: format!("ISG 2.0 {field} must be a positive integer, got {val:?}"),
    })
}

fn parse_isg_angle(
    val: &str,
    units: IsgCoordUnits,
    field: &'static str,
) -> Result<f64, GeoidError> {
    match units {
        IsgCoordUnits::Deg => {
            let parsed = val.trim().parse::<f64>().map_err(|_| GeoidError::Parse {
                reason: format!("ISG 2.0 {field} is not a decimal degree value: {val:?}"),
            })?;
            if !parsed.is_finite() {
                return Err(GeoidError::Parse {
                    reason: format!("ISG 2.0 {field} must be finite, got {val:?}"),
                });
            }
            Ok(parsed)
        }
        IsgCoordUnits::Dms => parse_isg_dms(val, field),
    }
}

fn parse_isg_dms(val: &str, field: &'static str) -> Result<f64, GeoidError> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Err(GeoidError::Parse {
            reason: format!("ISG 2.0 {field} DMS value is empty"),
        });
    }
    let (sign, mut rest) = if let Some(s) = trimmed.strip_prefix('-') {
        (-1.0_f64, s.trim_start())
    } else if let Some(s) = trimmed.strip_prefix('+') {
        (1.0_f64, s.trim_start())
    } else {
        (1.0_f64, trimmed)
    };

    let mut deg = 0.0_f64;
    let mut min = 0.0_f64;
    let mut sec = 0.0_f64;
    let mut has_deg = false;
    let mut has_min = false;
    let mut has_any = false;

    if let Some(pos) = rest.find('°') {
        let part = rest[..pos].trim();
        deg = parse_nonneg_dms_part(part, field, val)?;
        rest = rest[pos + '°'.len_utf8()..].trim_start();
        has_deg = true;
        has_any = true;
    }

    if let Some(pos) = rest.find(['\'', '\u{2019}', '\u{2032}']) {
        let ch = rest[pos..].chars().next().expect("matched char");
        let part = rest[..pos].trim();
        min = parse_nonneg_dms_part(part, field, val)?;
        if has_deg && min >= 60.0 {
            return Err(GeoidError::Parse {
                reason: format!("ISG 2.0 {field} DMS minutes out of range: {val:?}"),
            });
        }
        rest = rest[pos + ch.len_utf8()..].trim_start();
        has_min = true;
        has_any = true;
    }

    if let Some(pos) = rest.find(['"', '\u{201d}', '\u{2033}']) {
        let ch = rest[pos..].chars().next().expect("matched char");
        let part = rest[..pos].trim();
        sec = parse_nonneg_dms_part(part, field, val)?;
        if (has_deg || has_min) && sec >= 60.0 {
            return Err(GeoidError::Parse {
                reason: format!("ISG 2.0 {field} DMS seconds out of range: {val:?}"),
            });
        }
        rest = rest[pos + ch.len_utf8()..].trim_start();
        has_any = true;
    }

    if !has_any || !rest.is_empty() {
        return Err(GeoidError::Parse {
            reason: format!("ISG 2.0 {field} is not a valid DMS angle: {val:?}"),
        });
    }

    let result = sign * (deg + min / 60.0 + sec / 3600.0);
    if !result.is_finite() {
        return Err(GeoidError::Parse {
            reason: format!("ISG 2.0 {field} DMS angle is not finite: {val:?}"),
        });
    }
    Ok(result)
}

fn parse_nonneg_dms_part(part: &str, field: &'static str, full: &str) -> Result<f64, GeoidError> {
    if part.is_empty() || part.starts_with(['+', '-']) {
        return Err(GeoidError::Parse {
            reason: format!("ISG 2.0 {field} has malformed DMS component in {full:?}"),
        });
    }
    let parsed = part.parse::<f64>().map_err(|_| GeoidError::Parse {
        reason: format!("ISG 2.0 {field} has non-numeric DMS component in {full:?}"),
    })?;
    if !parsed.is_finite() || parsed < 0.0 {
        return Err(GeoidError::Parse {
            reason: format!("ISG 2.0 {field} has invalid DMS component in {full:?}"),
        });
    }
    Ok(parsed)
}

fn resolve_isg_axis_step(
    min_deg: f64,
    max_deg: f64,
    header_delta_deg: f64,
    count: usize,
    coord_units: IsgCoordUnits,
    field: &'static str,
) -> Result<f64, GeoidError> {
    if count == 1 {
        if (max_deg - min_deg).abs() > 1.0e-4 {
            return Err(GeoidError::Parse {
                reason: format!(
                    "ISG 2.0 {field}=1 inconsistent with extent [{min_deg}, {max_deg}]"
                ),
            });
        }
        return Ok(header_delta_deg);
    }
    let n_steps = (count - 1) as f64;
    let span = max_deg - min_deg;
    let implied_delta = span / n_steps;
    if !implied_delta.is_finite() || implied_delta <= 0.0 {
        return Err(GeoidError::Parse {
            reason: format!(
                "ISG 2.0 {field}={count} inconsistent with extent [{min_deg}, {max_deg}] and step {header_delta_deg}"
            ),
        });
    }
    match coord_units {
        IsgCoordUnits::Deg => {
            // ISG 2.0 formats decimal-degree coordinates and steps as `%11.6f`
            // (rounding error up to 5e-7 deg on each header field).
            let tol = (5.5e-7 + 1.1e-6 / n_steps).min(0.05 * header_delta_deg);
            if (implied_delta - header_delta_deg).abs() > tol {
                return Err(GeoidError::Parse {
                    reason: format!(
                        "ISG 2.0 {field}={count} inconsistent with extent [{min_deg}, {max_deg}] and step {header_delta_deg} (implies step {implied_delta:.9})"
                    ),
                });
            }
            // Refine the step to `(max - min) / (count - 1)` when the 6-decimal
            // header step accumulates drift over `count - 1` steps, preserving
            // exact geographic extents (such as [-90, 90] and 360-degree spans).
            if (span - n_steps * header_delta_deg).abs() > 1.0e-9 {
                Ok(implied_delta)
            } else {
                Ok(header_delta_deg)
            }
        }
        IsgCoordUnits::Dms => {
            let expected = span / header_delta_deg + 1.0;
            if !expected.is_finite() || (expected - count as f64).abs() > 0.02 {
                return Err(GeoidError::Parse {
                    reason: format!(
                        "ISG 2.0 {field}={count} inconsistent with extent [{min_deg}, {max_deg}] and step {header_delta_deg} (implies {expected:.4})"
                    ),
                });
            }
            Ok(header_delta_deg)
        }
    }
}
