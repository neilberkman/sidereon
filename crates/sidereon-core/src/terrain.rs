//! DTED tile reader and bilinear terrain lookup.
//!
//! Tiles are read as MIL-PRF-89020B one-degree cells with full profiles: the
//! UHL origin is a whole degree with the hemisphere letters of its axis, any
//! stated UHL data interval spans one degree over the posting count, and every
//! data record declares the longitude count of its position and latitude count
//! zero. The partial profiles of magnetic-tape cells are refused by name. A
//! posting holding the null value is an unknown elevation: a lookup that
//! weights it returns [`Error::UnknownTerrainElevation`], never a height. When
//! the posting a nearest lookup selects is a null on the tile edge, a
//! neighbouring tile's posting at exactly the same coordinates answers; a
//! bilinear query exactly on a shared edge is answered by the neighbouring tile
//! when the first gives it an unknown elevation.
//!
//! A tile keeps the horizontal datum its DSI record states
//! ([`DtedTile::horizontal_datum`]). Cells compiled on an earlier WGS, such as
//! WGS72 (MIL-PRF-89020B DSI note n), read as tiles, but [`DtedTerrain`]
//! answers WGS84 geodetic queries and refuses such a tile rather than
//! transforming it; a blank datum field is read as WGS84, as before.
//!
//! Some producers wrote negative postings in two's complement instead of
//! signed magnitude. As GDAL's DTED driver does (`dted_api.c`, citing
//! `w_069_s50.dt0`), a negative signed-magnitude value below -16000 m other
//! than the null is reinterpreted as two's complement; no conforming posting
//! lies there, since MIL-PRF-89020B 3.11.2 bounds terrain at -12,000 m.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::Error;

pub(crate) const UHL_SIZE: usize = 80;
pub(crate) const DSI_SIZE: usize = 648;
pub(crate) const ACC_SIZE: usize = 2700;
pub(crate) const DATA_OFFSET: usize = UHL_SIZE + DSI_SIZE + ACC_SIZE;
pub(crate) const DATA_SENTINEL: u8 = 0xAA;
/// Raw DTED posting with every bit set: the null (unknown) elevation of
/// MIL-PRF-89020B 3.11.3.1. Under signed magnitude it reads as -32767.
pub(crate) const DTED_NULL_POSTING_RAW: u16 = 0xFFFF;
/// Arc length of one tile side in tenths of an arc second, the unit of the UHL
/// data interval fields.
const ONE_DEGREE_TENTHS_ARCSEC: u64 = 36_000;
/// Offset of the DSI horizontal datum code (DSI character 145).
const DSI_HORIZONTAL_DATUM: std::ops::Range<usize> = UHL_SIZE + 144..UHL_SIZE + 149;
pub(crate) const DTED_SUFFIX: &str = concat!("_1arc_v3.d", "t", "2");
const MIN_LOOKUP_LATITUDE_DEG: f64 = -90.0;
const MAX_LOOKUP_LATITUDE_DEG: f64 = 90.0;
const MIN_LOOKUP_LONGITUDE_DEG: f64 = -180.0;
const MAX_LOOKUP_LONGITUDE_DEG: f64 = 180.0;

/// Error returned when a DTED tile cannot be read, validated, or queried.
///
/// Equality compares the coordinates of [`DtedTileError::Outside`] bit for
/// bit, so it is an equivalence relation (a NaN coordinate equals itself) and
/// the type is [`Eq`].
#[derive(Clone, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DtedTileError {
    /// The tile could not be read from disk.
    #[error("{path}: {message}")]
    Io {
        /// Display string of the path passed to [`DtedTile::from_path`].
        path: String,
        /// Text returned by the underlying filesystem read error.
        message: String,
    },
    /// The tile does not contain the fixed DTED header area.
    #[error("{path} is too short for DTED headers")]
    TooShort {
        /// Display string of the path passed to [`DtedTile::from_path`].
        path: String,
    },
    /// The tile does not start with the DTED UHL1 marker.
    #[error("{path} missing UHL1 header")]
    MissingUhl1 {
        /// Display string of the path passed to [`DtedTile::from_path`].
        path: String,
    },
    /// A fixed-width field was not valid UTF-8.
    #[error("{0}")]
    InvalidEncoding(String),
    /// A numeric field could not be parsed.
    #[error("{0}")]
    InvalidField(String),
    /// The tile dimensions are too small to define a grid cell.
    #[error(
        "{path} has invalid DTED dimensions lon_count={lon_count} lat_count={lat_count}; both must be at least 2"
    )]
    InvalidDimensions {
        /// Display string of the path passed to [`DtedTile::from_path`].
        path: String,
        /// Longitude block count parsed from header bytes `47..51`.
        lon_count: usize,
        /// Latitude posting count parsed from header bytes `51..55`.
        lat_count: usize,
    },
    /// The tile ends before its declared data blocks end.
    #[error("{path} has {actual} bytes but expected at least {expected}")]
    Truncated {
        /// Display string of the path passed to [`DtedTile::from_path`].
        path: String,
        /// Total number of bytes returned by `fs::read`.
        actual: usize,
        /// Minimum length computed from the fixed data offset and declared blocks.
        expected: usize,
    },
    /// A query is outside this tile's one-degree extent.
    #[error("point ({longitude},{latitude}) is outside DTED tile ({origin_longitude},{origin_latitude})")]
    Outside {
        /// Longitude supplied to [`DtedTile::get_elevation`].
        longitude: f64,
        /// Latitude supplied to [`DtedTile::get_elevation`].
        latitude: f64,
        /// Parsed tile origin longitude used by the containment check.
        origin_longitude: f64,
        /// Parsed tile origin latitude used by the containment check.
        origin_latitude: f64,
    },
    /// A rounded query did not map to a declared posting.
    #[error("posting index out of bounds lon={longitude_index} lat={latitude_index}")]
    PostingIndexOutOfBounds {
        /// Nearest longitude posting index computed from the query offset.
        longitude_index: usize,
        /// Nearest latitude posting index computed from the query offset.
        latitude_index: usize,
    },
    /// A DTED data block is missing its sentinel byte.
    #[error("DTED block {longitude_index} missing data sentinel")]
    MissingDataSentinel {
        /// Zero-based longitude data-block index whose first byte was not `0xAA`.
        longitude_index: usize,
    },
    /// A DTED data block checksum does not match its contents.
    #[error("DTED checksum failed for block {longitude_index}: expected {checksum}, found {sum}")]
    Checksum {
        /// Zero-based longitude data-block index whose checksum comparison failed.
        longitude_index: usize,
        /// Signed big-endian `i32` decoded from the block's final four bytes.
        checksum: i32,
        /// Signed `i32` sum of the bytes before the final four checksum bytes.
        sum: i32,
    },
    /// A coordinate field is empty.
    #[error("empty DTED coordinate")]
    EmptyCoordinate,
    /// A coordinate field has an unsupported hemisphere suffix.
    #[error("invalid DTED hemisphere {hemisphere}")]
    InvalidHemisphere {
        /// Final coordinate-field character that was not `N`, `E`, `S`, or `W`.
        hemisphere: char,
    },
    /// The rounded coordinate is negative and cannot be a posting index.
    #[error("cannot round negative posting index {index}")]
    NegativePostingIndex {
        /// Signed nearest posting index that could not convert to `usize`.
        index: i64,
    },
    /// A UHL origin field states degrees outside its axis, or minutes or
    /// seconds outside `0..60`.
    #[error("DTED {field} {text:?} is out of range")]
    CoordinateOutOfRange {
        /// Name of the UHL field.
        field: &'static str,
        /// Field text as read.
        text: String,
    },
    /// A UHL origin field carries a hemisphere letter of the other axis.
    #[error("DTED {field} has hemisphere {hemisphere}, expected {expected}")]
    WrongHemisphere {
        /// Name of the UHL field.
        field: &'static str,
        /// Hemisphere letter found in the field.
        hemisphere: char,
        /// Hemisphere letters the field allows.
        expected: &'static str,
    },
    /// A UHL origin is not a whole degree. MIL-PRF-89020B states the UHL
    /// origin as a full degree value, and every lookup assumes a tile spans
    /// exactly one degree from it.
    #[error("DTED {field} {text:?} is not a whole degree")]
    OriginNotWholeDegree {
        /// Name of the UHL field.
        field: &'static str,
        /// Field text as read.
        text: String,
    },
    /// A UHL data interval and posting count do not span one degree, so the
    /// postings are not where the reader places them.
    #[error(
        "DTED {field} of {interval_tenths_arcsec} tenths of an arc second over {count} postings does not span one degree"
    )]
    IntervalCountMismatch {
        /// Name of the UHL interval field.
        field: &'static str,
        /// Interval in tenths of an arc second.
        interval_tenths_arcsec: u32,
        /// Posting count on the same axis.
        count: usize,
    },
    /// A data record's longitude count does not match its position in the
    /// file, so its postings belong to a different meridian.
    #[error("DTED block {longitude_index} declares longitude count {declared}")]
    ProfileLongitudeCountMismatch {
        /// Zero-based position of the data record in the file.
        longitude_index: usize,
        /// Longitude count declared by the record.
        declared: i32,
    },
    /// A data record's latitude count is not zero. Only full profiles, whose
    /// first posting lies on the origin parallel, are read; the partial
    /// profiles MIL-PRF-89020B allows on magnetic tape (3.11.3.2.2) are
    /// refused rather than read at the wrong latitudes.
    #[error(
        "DTED block {longitude_index} is a partial profile starting at latitude count {first_latitude_index}"
    )]
    UnsupportedPartialProfile {
        /// Zero-based position of the data record in the file.
        longitude_index: usize,
        /// Latitude count declared by the record.
        first_latitude_index: i32,
    },
    /// The posting holds the DTED null value (all bits set, MIL-PRF-89020B
    /// 3.11.3.1), an unknown elevation rather than a height.
    #[error(
        "DTED posting lon={longitude_index} lat={latitude_index} is a null (unknown) elevation"
    )]
    NullPosting {
        /// Zero-based longitude posting (profile) index.
        longitude_index: usize,
        /// Zero-based latitude posting index.
        latitude_index: usize,
    },
}

impl PartialEq for DtedTileError {
    fn eq(&self, other: &Self) -> bool {
        use DtedTileError as E;
        match (self, other) {
            (
                E::Io { path, message },
                E::Io {
                    path: p,
                    message: m,
                },
            ) => path == p && message == m,
            (E::TooShort { path }, E::TooShort { path: p })
            | (E::MissingUhl1 { path }, E::MissingUhl1 { path: p }) => path == p,
            (E::InvalidEncoding(a), E::InvalidEncoding(b))
            | (E::InvalidField(a), E::InvalidField(b)) => a == b,
            (
                E::InvalidDimensions {
                    path,
                    lon_count,
                    lat_count,
                },
                E::InvalidDimensions {
                    path: p,
                    lon_count: lo,
                    lat_count: la,
                },
            ) => path == p && lon_count == lo && lat_count == la,
            (
                E::Truncated {
                    path,
                    actual,
                    expected,
                },
                E::Truncated {
                    path: p,
                    actual: a,
                    expected: e,
                },
            ) => path == p && actual == a && expected == e,
            (
                E::Outside {
                    longitude,
                    latitude,
                    origin_longitude,
                    origin_latitude,
                },
                E::Outside {
                    longitude: lo,
                    latitude: la,
                    origin_longitude: olo,
                    origin_latitude: ola,
                },
            ) => {
                longitude.to_bits() == lo.to_bits()
                    && latitude.to_bits() == la.to_bits()
                    && origin_longitude.to_bits() == olo.to_bits()
                    && origin_latitude.to_bits() == ola.to_bits()
            }
            (
                E::PostingIndexOutOfBounds {
                    longitude_index,
                    latitude_index,
                },
                E::PostingIndexOutOfBounds {
                    longitude_index: lo,
                    latitude_index: la,
                },
            )
            | (
                E::NullPosting {
                    longitude_index,
                    latitude_index,
                },
                E::NullPosting {
                    longitude_index: lo,
                    latitude_index: la,
                },
            ) => longitude_index == lo && latitude_index == la,
            (
                E::MissingDataSentinel { longitude_index },
                E::MissingDataSentinel {
                    longitude_index: lo,
                },
            ) => longitude_index == lo,
            (
                E::Checksum {
                    longitude_index,
                    checksum,
                    sum,
                },
                E::Checksum {
                    longitude_index: lo,
                    checksum: c,
                    sum: s,
                },
            ) => longitude_index == lo && checksum == c && sum == s,
            (E::EmptyCoordinate, E::EmptyCoordinate) => true,
            (E::InvalidHemisphere { hemisphere }, E::InvalidHemisphere { hemisphere: h }) => {
                hemisphere == h
            }
            (E::NegativePostingIndex { index }, E::NegativePostingIndex { index: i }) => index == i,
            (
                E::CoordinateOutOfRange { field, text },
                E::CoordinateOutOfRange { field: f, text: t },
            )
            | (
                E::OriginNotWholeDegree { field, text },
                E::OriginNotWholeDegree { field: f, text: t },
            ) => field == f && text == t,
            (
                E::WrongHemisphere {
                    field,
                    hemisphere,
                    expected,
                },
                E::WrongHemisphere {
                    field: f,
                    hemisphere: h,
                    expected: e,
                },
            ) => field == f && hemisphere == h && expected == e,
            (
                E::IntervalCountMismatch {
                    field,
                    interval_tenths_arcsec,
                    count,
                },
                E::IntervalCountMismatch {
                    field: f,
                    interval_tenths_arcsec: i,
                    count: c,
                },
            ) => field == f && interval_tenths_arcsec == i && count == c,
            (
                E::ProfileLongitudeCountMismatch {
                    longitude_index,
                    declared,
                },
                E::ProfileLongitudeCountMismatch {
                    longitude_index: lo,
                    declared: d,
                },
            ) => longitude_index == lo && declared == d,
            (
                E::UnsupportedPartialProfile {
                    longitude_index,
                    first_latitude_index,
                },
                E::UnsupportedPartialProfile {
                    longitude_index: lo,
                    first_latitude_index: f,
                },
            ) => longitude_index == lo && first_latitude_index == f,
            _ => false,
        }
    }
}

impl Eq for DtedTileError {}

#[cfg(test)]
mod error_display_tests {
    use super::{parse_dted_coord, DtedTileError};

    #[test]
    fn dted_error_display_preserves_parser_messages() {
        let cases = [
            (
                DtedTileError::Io {
                    path: "tile.dt2".to_string(),
                    message: "permission denied".to_string(),
                },
                "tile.dt2: permission denied",
            ),
            (
                DtedTileError::TooShort {
                    path: "tile.dt2".to_string(),
                },
                "tile.dt2 is too short for DTED headers",
            ),
            (
                DtedTileError::MissingUhl1 {
                    path: "tile.dt2".to_string(),
                },
                "tile.dt2 missing UHL1 header",
            ),
            (
                DtedTileError::InvalidEncoding("invalid utf-8".to_string()),
                "invalid utf-8",
            ),
            (
                DtedTileError::InvalidField("invalid digit".to_string()),
                "invalid digit",
            ),
            (
                DtedTileError::InvalidDimensions {
                    path: "tile.dt2".to_string(),
                    lon_count: 1,
                    lat_count: 0,
                },
                "tile.dt2 has invalid DTED dimensions lon_count=1 lat_count=0; both must be at least 2",
            ),
            (
                DtedTileError::Truncated {
                    path: "tile.dt2".to_string(),
                    actual: 10,
                    expected: 20,
                },
                "tile.dt2 has 10 bytes but expected at least 20",
            ),
            (
                DtedTileError::Outside {
                    longitude: 2.0,
                    latitude: 3.0,
                    origin_longitude: 0.0,
                    origin_latitude: 1.0,
                },
                "point (2,3) is outside DTED tile (0,1)",
            ),
            (
                DtedTileError::PostingIndexOutOfBounds {
                    longitude_index: 4,
                    latitude_index: 5,
                },
                "posting index out of bounds lon=4 lat=5",
            ),
            (
                DtedTileError::MissingDataSentinel { longitude_index: 6 },
                "DTED block 6 missing data sentinel",
            ),
            (
                DtedTileError::Checksum {
                    longitude_index: 7,
                    checksum: 8,
                    sum: 9,
                },
                "DTED checksum failed for block 7: expected 8, found 9",
            ),
            (DtedTileError::EmptyCoordinate, "empty DTED coordinate"),
            (
                DtedTileError::InvalidHemisphere { hemisphere: 'X' },
                "invalid DTED hemisphere X",
            ),
            (
                DtedTileError::NegativePostingIndex { index: -1 },
                "cannot round negative posting index -1",
            ),
            (
                DtedTileError::NullPosting {
                    longitude_index: 2,
                    latitude_index: 3,
                },
                "DTED posting lon=2 lat=3 is a null (unknown) elevation",
            ),
            (
                DtedTileError::ProfileLongitudeCountMismatch {
                    longitude_index: 1,
                    declared: 2,
                },
                "DTED block 1 declares longitude count 2",
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn dted_error_equality_is_reflexive_for_every_variant() {
        let every = [
            DtedTileError::Io {
                path: "a".to_string(),
                message: "b".to_string(),
            },
            DtedTileError::TooShort {
                path: "a".to_string(),
            },
            DtedTileError::MissingUhl1 {
                path: "a".to_string(),
            },
            DtedTileError::InvalidEncoding("a".to_string()),
            DtedTileError::InvalidField("a".to_string()),
            DtedTileError::InvalidDimensions {
                path: "a".to_string(),
                lon_count: 1,
                lat_count: 1,
            },
            DtedTileError::Truncated {
                path: "a".to_string(),
                actual: 1,
                expected: 2,
            },
            DtedTileError::Outside {
                longitude: f64::NAN,
                latitude: -0.0,
                origin_longitude: 0.0,
                origin_latitude: 1.0,
            },
            DtedTileError::PostingIndexOutOfBounds {
                longitude_index: 1,
                latitude_index: 2,
            },
            DtedTileError::MissingDataSentinel { longitude_index: 1 },
            DtedTileError::Checksum {
                longitude_index: 1,
                checksum: 2,
                sum: 3,
            },
            DtedTileError::EmptyCoordinate,
            DtedTileError::InvalidHemisphere { hemisphere: 'X' },
            DtedTileError::NegativePostingIndex { index: -1 },
            DtedTileError::CoordinateOutOfRange {
                field: "a",
                text: "b".to_string(),
            },
            DtedTileError::WrongHemisphere {
                field: "a",
                hemisphere: 'N',
                expected: "EW",
            },
            DtedTileError::OriginNotWholeDegree {
                field: "a",
                text: "b".to_string(),
            },
            DtedTileError::IntervalCountMismatch {
                field: "a",
                interval_tenths_arcsec: 1,
                count: 2,
            },
            DtedTileError::ProfileLongitudeCountMismatch {
                longitude_index: 1,
                declared: 2,
            },
            DtedTileError::UnsupportedPartialProfile {
                longitude_index: 1,
                first_latitude_index: 2,
            },
            DtedTileError::NullPosting {
                longitude_index: 1,
                latitude_index: 2,
            },
        ];
        for (i, a) in every.iter().enumerate() {
            for (j, b) in every.iter().enumerate() {
                assert_eq!(a == b, i == j, "{a:?} vs {b:?}");
            }
            assert_eq!(a, &a.clone());
        }
        // Coordinates compare bit for bit: -0.0 and 0.0 differ.
        let at = |latitude: f64| DtedTileError::Outside {
            longitude: 1.0,
            latitude,
            origin_longitude: 0.0,
            origin_latitude: 0.0,
        };
        assert_ne!(at(0.0), at(-0.0));
    }

    #[test]
    fn malformed_coordinate_returns_typed_error() {
        assert!(matches!(
            parse_dted_coord("N"),
            Err(DtedTileError::InvalidField(_))
        ));
    }
}

/// Interpolation mode for DTED terrain lookups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtedInterpolation {
    /// Return the nearest DTED posting as an orthometric height in metres.
    NearestPosting,
    /// Bilinearly interpolate the four surrounding DTED postings as an
    /// orthometric height in metres.
    Bilinear,
}

impl DtedInterpolation {
    /// The label of this choice: `nearest_posting` or `bilinear`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::NearestPosting => "nearest_posting",
            Self::Bilinear => "bilinear",
        }
    }

    /// The choice with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "nearest_posting" => Some(Self::NearestPosting),
            "bilinear" => Some(Self::Bilinear),
            _ => None,
        }
    }
}

/// Lookup options for DTED terrain queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DtedLookupOptions {
    /// Interpolation mode used for each orthometric height query.
    pub interpolation: DtedInterpolation,
}

impl Default for DtedLookupOptions {
    fn default() -> Self {
        Self {
            interpolation: DtedInterpolation::Bilinear,
        }
    }
}

impl DtedLookupOptions {
    /// Set [`Self::interpolation`].
    #[must_use]
    pub const fn with_interpolation(mut self, interpolation: DtedInterpolation) -> Self {
        self.interpolation = interpolation;
        self
    }
}

/// Lazy DTED terrain reader backed by raw `.dt2` tile bytes.
///
/// Heights returned by this reader are orthometric metres, `H`, above the
/// EGM96 mean sea level geoid used by DTED/SRTM terrain products. They are not
/// ellipsoidal heights above the WGS84 reference ellipsoid.
#[derive(Debug)]
pub struct DtedTerrain {
    root: PathBuf,
    tiles: HashMap<(i32, i32), DtedTile>,
}

impl DtedTerrain {
    /// Build a terrain reader rooted at a directory containing DTED `.dt2`
    /// tiles, either directly or under the repository's block directories.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            tiles: HashMap::new(),
        }
    }

    /// Return the bilinearly interpolated orthometric height `H` in metres at a
    /// longitude-first geodetic position in degrees.
    pub fn height_m(&mut self, longitude_deg: f64, latitude_deg: f64) -> crate::Result<f64> {
        self.height_m_with_options(longitude_deg, latitude_deg, DtedLookupOptions::default())
    }

    /// Return the orthometric height `H` in metres at a longitude-first
    /// geodetic position in degrees using explicit lookup options.
    ///
    /// A missing tile reads as sea level, `0.0`; a tile file or directory that
    /// cannot be examined is an error. A lookup that gives nonzero
    /// weight to a null posting returns [`Error::UnknownTerrainElevation`],
    /// unless a neighbouring present tile knows the height at the same place.
    /// For a nearest lookup that is the neighbour's posting at exactly the
    /// coordinates of a null edge posting. For a bilinear lookup exactly on a
    /// shared edge it is the neighbour's interpolation there: every weighted
    /// posting lies on that edge, so both tiles describe the same point. A
    /// tile whose DSI names a horizontal datum other than WGS84 is refused with
    /// [`Error::NonWgs84TerrainTile`], since queries are WGS84 positions.
    pub fn height_m_with_options(
        &mut self,
        longitude_deg: f64,
        latitude_deg: f64,
        options: DtedLookupOptions,
    ) -> crate::Result<f64> {
        validate_lookup_coordinates(longitude_deg, latitude_deg)?;
        self.height_from_candidates(longitude_deg, latitude_deg, options)
            .1
    }

    /// Evaluate `(longitude_deg, latitude_deg)` points in order using one
    /// mutable borrow of the resident tile cache.
    ///
    /// The tuple order is intentionally longitude-first, matching
    /// [`Self::height_m_with_options`], even though geoid batch helpers use
    /// latitude-first points. Each result equals the scalar lookup's.
    pub fn height_batch(
        &mut self,
        points: &[(f64, f64)],
        options: DtedLookupOptions,
    ) -> Vec<crate::Result<f64>> {
        let mut out = Vec::with_capacity(points.len());
        let mut current = None;

        for &(longitude_deg, latitude_deg) in points {
            if let Err(err) = validate_lookup_coordinates(longitude_deg, latitude_deg) {
                out.push(Err(err));
                continue;
            }

            // The primary grid is always the first candidate, so its tile
            // answers unless it gives the point an unknown elevation.
            let primary_grid = terrain_grid(longitude_deg, latitude_deg);
            if current == Some(primary_grid) {
                if let Some(tile) = self.tiles.get(&primary_grid) {
                    if tile.contains(longitude_deg, latitude_deg) {
                        let result = height_from_tile(tile, longitude_deg, latitude_deg, options);
                        if !matches!(result, Err(Error::UnknownTerrainElevation { .. })) {
                            out.push(result);
                            continue;
                        }
                    }
                }
            }

            let (grid, result) = self.height_from_candidates(longitude_deg, latitude_deg, options);
            current = grid;
            out.push(result);
        }

        out
    }

    /// Answer a query from the tiles that contain it, in candidate order.
    ///
    /// Returns the first containing tile's grid, if any, with the result. No
    /// containing tile at all reads as sea level.
    ///
    /// When the first tile gives the point an unknown elevation, a nearest
    /// lookup takes the value of a neighbouring tile's posting at exactly the
    /// coordinates of the null posting, when that posting lies on the tile
    /// edge ([`edge_neighbour_grids`], [`coincident_posting`]). A bilinear
    /// lookup defers to the next containing candidate, which exists only for a
    /// point on a tile edge, where every weighted posting lies on that edge.
    /// A neighbouring tile is consulted only because the first tile gave an
    /// unknown elevation, so a neighbour that cannot be read, or that states
    /// another datum, leaves that unknown standing rather than replacing it
    /// with an error about a different tile, and the remaining candidates are
    /// still tried.
    fn height_from_candidates(
        &mut self,
        longitude: f64,
        latitude: f64,
        options: DtedLookupOptions,
    ) -> (Option<(i32, i32)>, crate::Result<f64>) {
        let mut first_grid = None;
        let mut unknown = None;
        for grid_idx in terrain_grid_candidates(longitude, latitude) {
            match self.load_tile(grid_idx) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(_) if unknown.is_some() => continue,
                Err(err) => return (first_grid, Err(err)),
            }
            let Some(tile) = self.tiles.get(&grid_idx) else {
                continue;
            };
            if !tile.contains(longitude, latitude) {
                continue;
            }
            if first_grid.is_none() {
                first_grid = Some(grid_idx);
            }
            let result = height_from_tile(tile, longitude, latitude, options);
            let unknown_at = result.as_ref().err().and_then(unknown_posting);
            let Some((lon_posting, lat_posting)) = unknown_at else {
                // A later candidate is consulted only because an earlier one
                // gave an unknown elevation; its failure leaves that unknown
                // standing and the remaining candidates still get a turn.
                if unknown.is_some() && result.is_err() {
                    continue;
                }
                return (first_grid, result);
            };
            if options.interpolation == DtedInterpolation::NearestPosting {
                let neighbour =
                    self.nearest_from_edge_neighbours(grid_idx, lon_posting, lat_posting);
                return (first_grid, neighbour.map_or(result, Ok));
            }
            if unknown.is_none() {
                unknown = result.err();
            }
        }
        (first_grid, unknown.map_or(Ok(0.0), Err))
    }

    /// Value of a neighbouring tile's posting at exactly the coordinates of
    /// the null posting `(lon_posting, lat_posting)` of the tile at `grid`,
    /// when that posting lies on the tile edge and a neighbour holds a known
    /// height there.
    fn nearest_from_edge_neighbours(
        &mut self,
        grid: (i32, i32),
        lon_posting: usize,
        lat_posting: usize,
    ) -> Option<f64> {
        let primary = self.tiles.get(&grid)?.grid();
        for neighbour_grid in edge_neighbour_grids(primary, lon_posting, lat_posting) {
            if !matches!(self.load_tile(neighbour_grid), Ok(true)) {
                continue;
            }
            let Some(neighbour) = self.tiles.get(&neighbour_grid) else {
                continue;
            };
            let Some((lon_index, lat_index)) =
                coincident_posting(primary, lon_posting, lat_posting, neighbour.grid())
            else {
                continue;
            };
            if let Ok(value) = neighbour.posting(lon_index, lat_index) {
                return Some(f64::from(value));
            }
        }
        None
    }

    /// Load the tile for `grid_idx` into the cache if its file is present,
    /// reporting whether it is cached.
    pub(crate) fn load_tile(&mut self, grid_idx: (i32, i32)) -> crate::Result<bool> {
        if !(-90..=89).contains(&grid_idx.0) || !(-180..=179).contains(&grid_idx.1) {
            return Ok(false);
        }
        if !self.tiles.contains_key(&grid_idx) {
            let tile_error = |error| Error::TerrainTile {
                lat_index: grid_idx.0,
                lon_index: grid_idx.1,
                error: Box::new(error),
            };
            let Some(path) = self
                .terrain_path_for_grid(grid_idx.0, grid_idx.1)
                .map_err(tile_error)?
            else {
                return Ok(false);
            };
            let tile = DtedTile::from_path(&path).map_err(tile_error)?;
            if tile.origin_latitude != f64::from(grid_idx.0)
                || tile.origin_longitude != f64::from(grid_idx.1)
            {
                // The origin is a validated whole degree inside [-180, 180].
                return Err(Error::TerrainTileOrigin {
                    path,
                    lat_index: grid_idx.0,
                    lon_index: grid_idx.1,
                    origin_latitude: tile.origin_latitude as i32,
                    origin_longitude: tile.origin_longitude as i32,
                });
            }
            if !tile.horizontal_datum.is_wgs84_compatible() {
                return Err(Error::NonWgs84TerrainTile {
                    lat_index: grid_idx.0,
                    lon_index: grid_idx.1,
                    datum: tile.horizontal_datum.clone(),
                });
            }
            self.tiles.insert(grid_idx, tile);
        }
        Ok(true)
    }

    /// Path of the tile file for a grid cell, or `None` when no such file
    /// exists. The tile is looked up in the root, in its block directory below
    /// the root, and in its block directory beside the root. A location that
    /// cannot be examined is an error unless a later one holds the tile.
    fn terrain_path_for_grid(
        &self,
        latitude_index: i32,
        longitude_index: i32,
    ) -> Result<Option<PathBuf>, DtedTileError> {
        let tile_name = format!(
            "{}_{}{}",
            format_lat(latitude_index),
            format_lon(longitude_index),
            DTED_SUFFIX
        );
        let block_dir = terrain_block_dir(latitude_index, longitude_index);

        let mut failure = None;
        let locations = [
            Some((self.root.as_path(), None)),
            Some((self.root.as_path(), Some(&block_dir))),
            self.root.parent().map(|parent| (parent, Some(&block_dir))),
        ];
        for (base, block) in locations.into_iter().flatten() {
            let dir = block.map_or_else(|| base.to_path_buf(), |block| base.join(block));
            let path = dir.join(&tile_name);
            let found = is_present_file(&path).and_then(|present| {
                Ok(present
                    && match block {
                        Some(block) => dir_has_exact_entry(base, block)?,
                        None => true,
                    }
                    && dir_has_exact_entry(&dir, &tile_name)?)
            });
            match found {
                Ok(true) => return Ok(Some(path)),
                Ok(false) => {}
                Err(error) => failure = failure.or(Some(error)),
            }
        }
        failure.map_or(Ok(None), Err)
    }

    /// Borrow a tile already loaded into the cache.
    pub(crate) fn cached_tile(&self, grid_idx: (i32, i32)) -> Option<&DtedTile> {
        self.tiles.get(&grid_idx)
    }
}

fn io_error(path: &Path, error: &std::io::Error) -> DtedTileError {
    DtedTileError::Io {
        path: path.display().to_string(),
        message: error.to_string(),
    }
}

/// Whether an I/O error states that the named entry does not exist.
fn is_absent(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
    )
}

/// Whether `path` names an existing file. Only an entry that does not exist,
/// or one that is no file, gives `false`.
fn is_present_file(path: &Path) -> Result<bool, DtedTileError> {
    match fs::metadata(path) {
        Ok(metadata) => Ok(metadata.is_file()),
        Err(error) if is_absent(&error) => Ok(false),
        Err(error) => Err(io_error(path, &error)),
    }
}

/// Checks that the existing entry `expected_name` of `dir` has exactly that
/// name on disk, keeping lookup behavior identical on case-sensitive and
/// case-insensitive file systems.
///
/// The directory is listed only when neither a lookup of the uppercase name
/// nor the resolved path settles the question.
fn dir_has_exact_entry(dir: &Path, expected_name: &str) -> Result<bool, DtedTileError> {
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let uppercase = dir.join(expected_name.to_ascii_uppercase());
    match fs::symlink_metadata(uppercase) {
        // Names that differ only in case are distinct entries here.
        Err(error) if is_absent(&error) => return Ok(true),
        _ => {}
    }
    let path = dir.join(expected_name);
    // Resolving a path gives the name on disk on these systems only; others
    // keep the name as given.
    if cfg!(any(target_os = "macos", windows))
        && fs::symlink_metadata(&path).is_ok_and(|metadata| !metadata.is_symlink())
        && fs::canonicalize(&path).is_ok_and(|resolved| {
            resolved
                .file_name()
                .is_some_and(|name| name == expected_name)
        })
    {
        return Ok(true);
    }
    for entry in fs::read_dir(dir).map_err(|error| io_error(dir, &error))? {
        if entry.map_err(|error| io_error(dir, &error))?.file_name() == expected_name {
            return Ok(true);
        }
    }
    Ok(false)
}

fn height_from_tile(
    tile: &DtedTile,
    longitude_deg: f64,
    latitude_deg: f64,
    options: DtedLookupOptions,
) -> crate::Result<f64> {
    if options.interpolation == DtedInterpolation::NearestPosting {
        return tile
            .get_elevation(longitude_deg, latitude_deg)
            .map(f64::from)
            .map_err(|error| tile_lookup_error(tile, error));
    }

    tile.grid()
        .bilinear_height(longitude_deg, latitude_deg, |x, y| {
            tile.posting(x, y)
                .map_err(|error| tile_lookup_error(tile, error))
        })
}

/// Map a tile lookup failure to the crate error: a null posting as an unknown
/// elevation, anything else as the tile's typed error.
fn tile_lookup_error(tile: &DtedTile, error: DtedTileError) -> Error {
    match error {
        DtedTileError::NullPosting {
            longitude_index,
            latitude_index,
        } => Error::UnknownTerrainElevation {
            // The origin is a validated whole degree inside [-180, 180).
            lat_index: tile.origin_latitude as i32,
            lon_index: tile.origin_longitude as i32,
            latitude_posting: latitude_index,
            longitude_posting: longitude_index,
        },
        other => Error::TerrainTile {
            lat_index: tile.origin_latitude as i32,
            lon_index: tile.origin_longitude as i32,
            error: Box::new(other),
        },
    }
}

/// Posting indices `(longitude, latitude)` of an unknown-elevation error.
pub(crate) fn unknown_posting(error: &Error) -> Option<(usize, usize)> {
    match error {
        Error::UnknownTerrainElevation {
            latitude_posting,
            longitude_posting,
            ..
        } => Some((*longitude_posting, *latitude_posting)),
        _ => None,
    }
}

/// Whole-degree origin and posting counts of a one-degree tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileGrid {
    pub(crate) lat_index: i32,
    pub(crate) lon_index: i32,
    pub(crate) lon_count: usize,
    pub(crate) lat_count: usize,
}

impl TileGrid {
    /// GDAL 3.10.3 DTED geotransform and GDALRasterInterpolateAtPoint.
    pub(crate) fn bilinear_height(
        self,
        longitude: f64,
        latitude: f64,
        posting: impl Fn(usize, usize) -> crate::Result<i16>,
    ) -> crate::Result<f64> {
        let west = f64::from(self.lon_index);
        let south = f64::from(self.lat_index);
        let dx = 1.0 / (self.lon_count - 1) as f64;
        let dy = 1.0 / (self.lat_count - 1) as f64;
        let left = west - 0.5 * dx;
        let top = south - 0.5 * dy + self.lat_count as f64 * dy;

        // Invert the corner-based transform, then shift to posting centres.
        // On an exact tile edge only the edge postings have weight.
        let column = posting_coordinate(longitude, west, west + 1.0, left, dx, self.lon_count);
        let line = posting_coordinate(latitude, south + 1.0, south, top, -dy, self.lat_count);
        let (west_x, east_x, fx) = kernel_postings(column, self.lon_count);
        let (north_row, south_row, fy) = kernel_postings(line, self.lat_count);
        let north = self.lat_count - 1 - north_row;
        let south_y = self.lat_count - 1 - south_row;

        // Read weighted postings in DTED profile order so the first unknown
        // elevation identifies the same posting for raw and mapped tiles.
        let profile = |x| -> crate::Result<(f64, f64)> {
            let lower = if fy == 0.0 {
                0.0
            } else {
                f64::from(posting(x, south_y)?)
            };
            Ok((f64::from(posting(x, north)?), lower))
        };
        let (nw, sw) = profile(west_x)?;
        let (ne, se) = if fx == 0.0 {
            (0.0, 0.0)
        } else {
            profile(east_x)?
        };
        let upper = nw * (1.0 - fx) + ne * fx;
        let lower = sw * (1.0 - fx) + se * fx;
        Ok(upper * (1.0 - fy) + lower * fy)
    }

    /// Precompute the affine inverse-geotransform constants once per tile so
    /// batch lookups avoid repeating four divisions per sample while remaining
    /// bit-for-bit identical to [`Self::bilinear_height`].
    pub(crate) fn prepare(self) -> PreparedTileGrid {
        let west = f64::from(self.lon_index);
        let south = f64::from(self.lat_index);
        let dx = 1.0 / (self.lon_count - 1) as f64;
        let dy = 1.0 / (self.lat_count - 1) as f64;
        let left = west - 0.5 * dx;
        let top = south - 0.5 * dy + self.lat_count as f64 * dy;
        PreparedTileGrid {
            grid: self,
            west,
            east: west + 1.0,
            south,
            north: south + 1.0,
            lon_offset: -left / dx,
            lon_scale: 1.0 / dx,
            lat_offset: -top / (-dy),
            lat_scale: 1.0 / (-dy),
        }
    }
}

/// Precomputed GDAL 3.10.3 DTED inverse-geotransform constants for one tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PreparedTileGrid {
    pub(crate) grid: TileGrid,
    pub(crate) west: f64,
    pub(crate) east: f64,
    pub(crate) south: f64,
    pub(crate) north: f64,
    lon_offset: f64,
    lon_scale: f64,
    lat_offset: f64,
    lat_scale: f64,
}

impl PreparedTileGrid {
    /// Posting indices `(west_x, east_x, fx, north_y, south_y, fy)` matching
    /// [`TileGrid::bilinear_height`] bit for bit.
    #[inline]
    pub(crate) fn bilinear_kernel(
        self,
        longitude: f64,
        latitude: f64,
    ) -> (usize, usize, f64, usize, usize, f64) {
        let column = if longitude == self.west {
            0.0
        } else if longitude == self.east {
            (self.grid.lon_count - 1) as f64
        } else {
            self.lon_offset + self.lon_scale * longitude - 0.5
        };
        let line = if latitude == self.north {
            0.0
        } else if latitude == self.south {
            (self.grid.lat_count - 1) as f64
        } else {
            self.lat_offset + self.lat_scale * latitude - 0.5
        };
        let (west_x, east_x, fx) = kernel_postings(column, self.grid.lon_count);
        let (north_row, south_row, fy) = kernel_postings(line, self.grid.lat_count);
        let north_y = self.grid.lat_count - 1 - north_row;
        let south_y = self.grid.lat_count - 1 - south_row;
        (west_x, east_x, fx, north_y, south_y, fy)
    }

    /// Nearest posting indices `(lon_idx, lat_idx)` matching
    /// [`DtedTile::get_elevation`] bit for bit.
    #[inline]
    pub(crate) fn nearest_kernel(
        self,
        longitude: f64,
        latitude: f64,
    ) -> Result<(usize, usize), DtedTileError> {
        let lat_idx = nearest_posting_index(latitude - self.south, self.grid.lat_count - 1)?;
        let lon_idx = nearest_posting_index(longitude - self.west, self.grid.lon_count - 1)?;
        if lat_idx >= self.grid.lat_count || lon_idx >= self.grid.lon_count {
            return Err(DtedTileError::PostingIndexOutOfBounds {
                longitude_index: lon_idx,
                latitude_index: lat_idx,
            });
        }
        Ok((lon_idx, lat_idx))
    }
}

/// Position in postings from the first posting centre along one axis: the
/// inverse geotransform's pixel coordinate less half a pixel. A whole-degree
/// coordinate lies on the tile's first or last posting, so a lookup on a
/// shared edge weights only that edge's postings. GDAL's inverse can leave
/// such a coordinate a few ulps inside the tile (line 0.5 + 7.8e-14 at
/// latitude 0.0 in a 1201-posting tile); there the height differs from GDAL's.
fn posting_coordinate(
    coordinate: f64,
    first: f64,
    last: f64,
    corner: f64,
    step: f64,
    count: usize,
) -> f64 {
    if coordinate == first {
        return 0.0;
    }
    if coordinate == last {
        return (count - 1) as f64;
    }
    -corner / step + (1.0 / step) * coordinate - 0.5
}

/// The two postings of the bilinear kernel along one axis and the weight of
/// the second. Where rounding places the position past the first or last
/// posting centre, both postings are that edge posting, as GDAL repeats the
/// border row or column.
fn kernel_postings(position: f64, count: usize) -> (usize, usize, f64) {
    let floor = position.floor();
    let posting = |index: f64| {
        if index <= 0.0 {
            0
        } else {
            (index as usize).min(count - 1)
        }
    };
    (posting(floor), posting(floor + 1.0), position - floor)
}

/// Tiles other than `tile` that share the location of its posting
/// `(lon_posting, lat_posting)`: none unless the posting lies on the tile
/// edge, up to three at a corner. Latitude-major order.
pub(crate) fn edge_neighbour_grids(
    tile: TileGrid,
    lon_posting: usize,
    lat_posting: usize,
) -> Vec<(i32, i32)> {
    let axis = |index: i32, posting: usize, count: usize| {
        if posting == 0 {
            vec![index, index - 1]
        } else if posting + 1 == count {
            vec![index, index + 1]
        } else {
            vec![index]
        }
    };
    let lats = axis(tile.lat_index, lat_posting, tile.lat_count);
    let lons = axis(tile.lon_index, lon_posting, tile.lon_count);
    let mut out = Vec::new();
    for &lat in &lats {
        for &lon in &lons {
            if (lat, lon) != (tile.lat_index, tile.lon_index) {
                out.push((lat, lon));
            }
        }
    }
    out
}

/// Posting indices `(longitude, latitude)` in `neighbour` at exactly the
/// coordinates of posting `(lon_posting, lat_posting)` of `tile`, if it has a
/// posting there.
///
/// Posting `i` of an axis with origin `o` and count `c` lies at
/// `o + i / (c - 1)` degrees; the comparison is on those rationals in integer
/// arithmetic, so neighbours with a different posting interval match only
/// where their postings coincide.
pub(crate) fn coincident_posting(
    tile: TileGrid,
    lon_posting: usize,
    lat_posting: usize,
    neighbour: TileGrid,
) -> Option<(usize, usize)> {
    Some((
        coincident_index(
            tile.lon_index,
            lon_posting,
            tile.lon_count,
            neighbour.lon_index,
            neighbour.lon_count,
        )?,
        coincident_index(
            tile.lat_index,
            lat_posting,
            tile.lat_count,
            neighbour.lat_index,
            neighbour.lat_count,
        )?,
    ))
}

/// Index `k` with `other_origin + k / (other_count - 1)` equal to
/// `origin + index / (count - 1)`, if one exists.
fn coincident_index(
    origin: i32,
    index: usize,
    count: usize,
    other_origin: i32,
    other_count: usize,
) -> Option<usize> {
    let intervals = count as i128 - 1;
    let other_intervals = other_count as i128 - 1;
    if intervals <= 0 || other_intervals <= 0 {
        return None;
    }
    // k = ((origin - other_origin) * intervals + index) * other_intervals / intervals
    let numerator = ((i128::from(origin) - i128::from(other_origin)) * intervals + index as i128)
        * other_intervals;
    if numerator % intervals != 0 {
        return None;
    }
    let k = numerator / intervals;
    if (0..=other_intervals).contains(&k) {
        usize::try_from(k).ok()
    } else {
        None
    }
}

pub(crate) fn validate_lookup_coordinates(
    longitude_deg: f64,
    latitude_deg: f64,
) -> crate::Result<()> {
    if !longitude_deg.is_finite() {
        return Err(Error::InvalidInput(
            "longitude_deg must be finite".to_string(),
        ));
    }
    if !latitude_deg.is_finite() {
        return Err(Error::InvalidInput(
            "latitude_deg must be finite".to_string(),
        ));
    }
    if !(MIN_LOOKUP_LONGITUDE_DEG..=MAX_LOOKUP_LONGITUDE_DEG).contains(&longitude_deg) {
        return Err(Error::InvalidInput(
            "longitude_deg must be within [-180, 180]".to_string(),
        ));
    }
    if !(MIN_LOOKUP_LATITUDE_DEG..=MAX_LOOKUP_LATITUDE_DEG).contains(&latitude_deg) {
        return Err(Error::InvalidInput(
            "latitude_deg must be within [-90, 90]".to_string(),
        ));
    }
    Ok(())
}

/// Horizontal datum stated by a DTED tile's DSI record (DSI character 145).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DtedHorizontalDatum {
    /// `WGS84`, the datum MIL-PRF-89020B 3.2.1 requires.
    Wgs84,
    /// `WGS72`, stated by cells compiled on the earlier World Geodetic System.
    Wgs72,
    /// The field is blank or zero-filled.
    Unstated,
    /// Any other field content, as read (lossily decoded if not UTF-8).
    Other(String),
}

impl DtedHorizontalDatum {
    /// Classify the five-byte DSI horizontal datum field. The codes compare
    /// without regard to ASCII case, as GDAL's DTED driver compares them.
    fn from_dsi_field(bytes: &[u8]) -> Self {
        if bytes.iter().all(|&b| b == b' ' || b == 0) {
            Self::Unstated
        } else if bytes.eq_ignore_ascii_case(b"WGS84") {
            Self::Wgs84
        } else if bytes.eq_ignore_ascii_case(b"WGS72") {
            Self::Wgs72
        } else {
            Self::Other(String::from_utf8_lossy(bytes).into_owned())
        }
    }

    /// Whether positions in this tile are WGS84 positions: the field states
    /// WGS84 or is blank.
    #[must_use]
    pub fn is_wgs84_compatible(&self) -> bool {
        matches!(self, Self::Wgs84 | Self::Unstated)
    }
}

impl core::fmt::Display for DtedHorizontalDatum {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Wgs84 => f.write_str("WGS84"),
            Self::Wgs72 => f.write_str("WGS72"),
            Self::Unstated => f.write_str("unstated"),
            Self::Other(text) => write!(f, "{text:?}"),
        }
    }
}

/// Parsed DTED tile backed by raw `.dt2` bytes.
///
/// Posting values are decoded lazily from DTED signed-magnitude samples.
/// Returned heights are orthometric metres, `H`, above the EGM96 mean sea level
/// geoid, on the horizontal datum [`Self::horizontal_datum`] reports.
#[derive(Debug)]
pub struct DtedTile {
    origin_latitude: f64,
    origin_longitude: f64,
    lon_count: usize,
    lat_count: usize,
    data_block_length: usize,
    horizontal_datum: DtedHorizontalDatum,
    bytes: Vec<u8>,
}

impl DtedTile {
    /// Read and parse a DTED `.dt2` tile from disk.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, DtedTileError> {
        let path = path.as_ref();
        let path_display = path.display().to_string();
        let bytes = fs::read(path).map_err(|error| DtedTileError::Io {
            path: path_display.clone(),
            message: error.to_string(),
        })?;
        if bytes.len() < DATA_OFFSET {
            return Err(DtedTileError::TooShort { path: path_display });
        }
        if &bytes[0..4] != b"UHL1" {
            return Err(DtedTileError::MissingUhl1 { path: path_display });
        }

        let origin_longitude = parse_origin(&bytes[4..12], OriginAxis::Longitude)?;
        let origin_latitude = parse_origin(&bytes[12..20], OriginAxis::Latitude)?;
        let lon_count = parse_ascii_usize(&bytes[47..51])?;
        let lat_count = parse_ascii_usize(&bytes[51..55])?;
        if lon_count < 2 || lat_count < 2 {
            return Err(DtedTileError::InvalidDimensions {
                path: path_display,
                lon_count,
                lat_count,
            });
        }
        validate_interval(&bytes[20..24], "longitude data interval", lon_count)?;
        validate_interval(&bytes[24..28], "latitude data interval", lat_count)?;
        let horizontal_datum = DtedHorizontalDatum::from_dsi_field(&bytes[DSI_HORIZONTAL_DATUM]);
        let data_block_length = 12 + 2 * lat_count;
        let expected_len = DATA_OFFSET + lon_count * data_block_length;
        if bytes.len() < expected_len {
            return Err(DtedTileError::Truncated {
                path: path_display,
                actual: bytes.len(),
                expected: expected_len,
            });
        }

        Ok(Self {
            origin_latitude,
            origin_longitude,
            lon_count,
            lat_count,
            data_block_length,
            horizontal_datum,
            bytes,
        })
    }

    /// Horizontal datum stated by the tile's DSI record.
    #[must_use]
    pub fn horizontal_datum(&self) -> &DtedHorizontalDatum {
        &self.horizontal_datum
    }

    /// Return the nearest orthometric posting value in metres for a
    /// longitude-first geodetic position in degrees.
    ///
    /// A posting holding the DTED null value returns
    /// [`DtedTileError::NullPosting`].
    pub fn get_elevation(&self, longitude: f64, latitude: f64) -> Result<i16, DtedTileError> {
        if !self.contains(longitude, latitude) {
            return Err(DtedTileError::Outside {
                longitude,
                latitude,
                origin_longitude: self.origin_longitude,
                origin_latitude: self.origin_latitude,
            });
        }

        let latitude_index =
            nearest_posting_index(latitude - self.origin_latitude, self.lat_count - 1)?;
        let longitude_index =
            nearest_posting_index(longitude - self.origin_longitude, self.lon_count - 1)?;
        if latitude_index >= self.lat_count || longitude_index >= self.lon_count {
            return Err(DtedTileError::PostingIndexOutOfBounds {
                longitude_index,
                latitude_index,
            });
        }

        self.posting(longitude_index, latitude_index)
    }

    /// Decoded posting `(longitude_index, latitude_index)`, or
    /// [`DtedTileError::NullPosting`] for the null value.
    pub(crate) fn posting(
        &self,
        longitude_index: usize,
        latitude_index: usize,
    ) -> Result<i16, DtedTileError> {
        if latitude_index >= self.lat_count || longitude_index >= self.lon_count {
            return Err(DtedTileError::PostingIndexOutOfBounds {
                longitude_index,
                latitude_index,
            });
        }
        let block = self.validated_block(longitude_index)?;
        posting_value(block, latitude_index).ok_or(DtedTileError::NullPosting {
            longitude_index,
            latitude_index,
        })
    }

    /// Whole-degree origin and posting counts. The origin is validated as a
    /// whole degree inside the coordinate domain, so the casts are exact.
    pub(crate) fn grid(&self) -> TileGrid {
        TileGrid {
            lat_index: self.origin_latitude as i32,
            lon_index: self.origin_longitude as i32,
            lon_count: self.lon_count,
            lat_count: self.lat_count,
        }
    }

    pub(crate) fn origin_latitude(&self) -> f64 {
        self.origin_latitude
    }

    pub(crate) fn origin_longitude(&self) -> f64 {
        self.origin_longitude
    }

    pub(crate) fn lon_count(&self) -> usize {
        self.lon_count
    }

    pub(crate) fn lat_count(&self) -> usize {
        self.lat_count
    }

    /// Decode every posting directly into little-endian `i16` bytes in
    /// longitude-major order, writing [`crate::terrain_store::TERRAIN_STORE_NULL_POSTING`]
    /// for null postings.
    pub(crate) fn decode_postings_le_bytes_into(
        &self,
        out: &mut [u8],
    ) -> Result<(), DtedTileError> {
        let col_bytes = self.lat_count * 2;
        debug_assert_eq!(out.len(), self.lon_count * col_bytes);
        for longitude_index in 0..self.lon_count {
            let block = self.validated_block(longitude_index)?;
            let col_start = longitude_index * col_bytes;
            let (src_chunks, _) = block[8..8 + col_bytes].as_chunks::<2>();
            let (dst_chunks, _) = out[col_start..col_start + col_bytes].as_chunks_mut::<2>();
            for (&s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                *d = decode_posting_or_sentinel(
                    u16::from_be_bytes(s),
                    crate::terrain_store::TERRAIN_STORE_NULL_POSTING,
                )
                .to_le_bytes();
            }
        }
        Ok(())
    }

    /// Validate one DTED profile (longitude column) once and decode all of its
    /// postings in latitude-ascending order, storing `null_sentinel` for null
    /// postings. Matches [`Self::posting`] bit for bit.
    pub(crate) fn decode_validated_column(
        &self,
        longitude_index: usize,
        null_sentinel: i16,
    ) -> Result<Vec<i16>, DtedTileError> {
        if longitude_index >= self.lon_count {
            return Err(DtedTileError::PostingIndexOutOfBounds {
                longitude_index,
                latitude_index: 0,
            });
        }
        let block = self.validated_block(longitude_index)?;
        let (src_chunks, _) = block[8..8 + self.lat_count * 2].as_chunks::<2>();
        let mut out = Vec::with_capacity(self.lat_count);
        for &s in src_chunks {
            out.push(decode_posting_or_sentinel(
                u16::from_be_bytes(s),
                null_sentinel,
            ));
        }
        Ok(out)
    }

    fn contains(&self, longitude: f64, latitude: f64) -> bool {
        latitude >= self.origin_latitude
            && latitude <= self.origin_latitude + 1.0
            && longitude >= self.origin_longitude
            && longitude <= self.origin_longitude + 1.0
    }

    fn validated_block(&self, longitude_index: usize) -> Result<&[u8], DtedTileError> {
        let block_start = DATA_OFFSET + longitude_index * self.data_block_length;
        let block_end = block_start + self.data_block_length;
        let block = &self.bytes[block_start..block_end];
        if block[0] != DATA_SENTINEL {
            return Err(DtedTileError::MissingDataSentinel { longitude_index });
        }
        let checksum = i32::from_be_bytes([
            block[block.len() - 4],
            block[block.len() - 3],
            block[block.len() - 2],
            block[block.len() - 1],
        ]);
        let sum = block_checksum_i32(&block[..block.len() - 4]);
        if sum != checksum {
            return Err(DtedTileError::Checksum {
                longitude_index,
                checksum,
                sum,
            });
        }
        // The data block count (bytes 1..4) is a tape sequencing counter that
        // no lookup depends on, and is not checked. The longitude and latitude
        // counts place the record's postings.
        let declared_longitude = signed_magnitude_field(block[4], block[5]);
        if i64::from(declared_longitude) != longitude_index as i64 {
            return Err(DtedTileError::ProfileLongitudeCountMismatch {
                longitude_index,
                declared: declared_longitude,
            });
        }
        let first_latitude_index = signed_magnitude_field(block[6], block[7]);
        if first_latitude_index != 0 {
            return Err(DtedTileError::UnsupportedPartialProfile {
                longitude_index,
                first_latitude_index,
            });
        }
        Ok(block)
    }
}

/// Posting `latitude_index` of a validated data record, or `None` for the
/// null value.
fn posting_value(block: &[u8], latitude_index: usize) -> Option<i16> {
    let sample_start = 8 + latitude_index * 2;
    let raw = u16::from_be_bytes([block[sample_start], block[sample_start + 1]]);
    (raw != DTED_NULL_POSTING_RAW).then(|| convert_signed_magnitude(raw as i16))
}

#[inline(always)]
fn decode_posting_or_sentinel(raw: u16, null_sentinel: i16) -> i16 {
    if raw == DTED_NULL_POSTING_RAW {
        null_sentinel
    } else {
        convert_signed_magnitude(raw as i16)
    }
}

#[inline]
fn block_checksum_i32(bytes: &[u8]) -> i32 {
    let mut sum = 0u32;
    for &b in bytes {
        sum = sum.wrapping_add(u32::from(b));
    }
    sum as i32
}

/// A two-byte signed-magnitude record count ("Fixed Binary" in
/// MIL-PRF-89020B).
fn signed_magnitude_field(high: u8, low: u8) -> i32 {
    let raw = u16::from_be_bytes([high, low]);
    let magnitude = i32::from(raw & 0x7fff);
    if raw & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub(crate) fn terrain_grid(longitude: f64, latitude: f64) -> (i32, i32) {
    (latitude.floor() as i32, longitude.floor() as i32)
}

pub(crate) fn terrain_grid_candidates(longitude: f64, latitude: f64) -> Vec<(i32, i32)> {
    let (lat, lon) = terrain_grid(longitude, latitude);
    let mut out = vec![(lat, lon)];
    let on_lat_edge = latitude == latitude.floor();
    let on_lon_edge = longitude == longitude.floor();
    if on_lat_edge {
        out.push((lat - 1, lon));
    }
    if on_lon_edge {
        out.push((lat, lon - 1));
    }
    if on_lat_edge && on_lon_edge {
        out.push((lat - 1, lon - 1));
    }
    out
}

pub(crate) fn format_lat(latitude_index: i32) -> String {
    if latitude_index >= 0 {
        format!("n{latitude_index:02}")
    } else {
        format!("s{:02}", -latitude_index)
    }
}

pub(crate) fn format_lon(longitude_index: i32) -> String {
    if longitude_index >= 0 {
        format!("e{longitude_index:03}")
    } else {
        format!("w{:03}", -longitude_index)
    }
}

pub(crate) fn terrain_block_dir(latitude_index: i32, longitude_index: i32) -> String {
    format!(
        "{}_{}",
        format_block_lat(latitude_index),
        format_block_lon(longitude_index)
    )
}

fn format_block_lat(latitude_index: i32) -> String {
    let origin = block_origin(latitude_index);
    if latitude_index >= 0 {
        format!("n{origin:02}")
    } else {
        format!("s{origin:02}")
    }
}

fn format_block_lon(longitude_index: i32) -> String {
    let origin = block_origin(longitude_index);
    if longitude_index >= 0 {
        format!("e{origin:03}")
    } else {
        format!("w{origin:03}")
    }
}

pub(crate) fn block_origin(index: i32) -> u32 {
    (index.unsigned_abs() / 10) * 10
}

fn parse_ascii_usize(bytes: &[u8]) -> Result<usize, DtedTileError> {
    std::str::from_utf8(bytes)
        .map_err(|error| DtedTileError::InvalidEncoding(error.to_string()))?
        .trim()
        .parse::<usize>()
        .map_err(|error| DtedTileError::InvalidField(error.to_string()))
}

/// Degrees, minutes, seconds and hemisphere of a DTED coordinate field, as
/// written; ranges are checked by the caller, which knows the axis.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DtedCoordinate {
    degree: u32,
    minute: u32,
    second: f64,
    hemisphere: char,
}

/// Split a `D..DMMSS[.S]H` coordinate field into its subfields. Every subfield
/// must be unsigned decimal digits.
fn parse_dted_coord(input: &str) -> Result<DtedCoordinate, DtedTileError> {
    let invalid = || DtedTileError::InvalidField("invalid DTED coordinate".to_string());
    let (hemi_start, hemisphere) = input
        .char_indices()
        .last()
        .ok_or(DtedTileError::EmptyCoordinate)?;
    if !matches!(hemisphere, 'N' | 'S' | 'E' | 'W') {
        return Err(DtedTileError::InvalidHemisphere { hemisphere });
    }
    let coord = &input[..hemi_start];
    if !coord.is_ascii() {
        return Err(invalid());
    }
    let seconds_index = if coord.as_bytes().get(coord.len().saturating_sub(2)) == Some(&b'.') {
        coord.len().checked_sub(4)
    } else {
        coord.len().checked_sub(2)
    }
    .ok_or_else(invalid)?;
    let minutes_index = seconds_index
        .checked_sub(2)
        .filter(|&index| index > 0)
        .ok_or_else(invalid)?;
    let degree_text = &coord[..minutes_index];
    let minute_text = &coord[minutes_index..seconds_index];
    let second_text = &coord[seconds_index..];
    let seconds_are_digits = second_text
        .split('.')
        .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()));
    if !all_ascii_digits(degree_text) || !all_ascii_digits(minute_text) || !seconds_are_digits {
        return Err(invalid());
    }
    let degree = degree_text
        .parse::<u32>()
        .map_err(|error| DtedTileError::InvalidField(error.to_string()))?;
    let minute = minute_text
        .parse::<u32>()
        .map_err(|error| DtedTileError::InvalidField(error.to_string()))?;
    let second = second_text
        .parse::<f64>()
        .map_err(|error| DtedTileError::InvalidField(error.to_string()))?;
    Ok(DtedCoordinate {
        degree,
        minute,
        second,
        hemisphere,
    })
}

fn all_ascii_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

#[derive(Clone, Copy, Debug)]
enum OriginAxis {
    Longitude,
    Latitude,
}

impl OriginAxis {
    const fn field(self) -> &'static str {
        match self {
            Self::Longitude => "longitude of origin",
            Self::Latitude => "latitude of origin",
        }
    }

    /// Positive and negative hemisphere letters.
    const fn hemispheres(self) -> (char, char) {
        match self {
            Self::Longitude => ('E', 'W'),
            Self::Latitude => ('N', 'S'),
        }
    }

    const fn expected(self) -> &'static str {
        match self {
            Self::Longitude => "E or W",
            Self::Latitude => "N or S",
        }
    }

    /// Largest whole-degree origin on each side of zero for a one-degree tile:
    /// the tile must end at or before 90 N / 180 E and start at or after
    /// 90 S / 180 W.
    const fn max_degrees(self) -> (u32, u32) {
        match self {
            Self::Longitude => (179, 180),
            Self::Latitude => (89, 90),
        }
    }
}

/// Parse and validate a UHL origin field as signed whole degrees.
fn parse_origin(bytes: &[u8], axis: OriginAxis) -> Result<f64, DtedTileError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| DtedTileError::InvalidEncoding(error.to_string()))?;
    let coordinate = parse_dted_coord(text)?;
    let field = axis.field();
    let (positive, negative) = axis.hemispheres();
    let is_negative = if coordinate.hemisphere == positive {
        false
    } else if coordinate.hemisphere == negative {
        true
    } else {
        return Err(DtedTileError::WrongHemisphere {
            field,
            hemisphere: coordinate.hemisphere,
            expected: axis.expected(),
        });
    };
    let (max_positive, max_negative) = axis.max_degrees();
    let max_degree = if is_negative {
        max_negative
    } else {
        max_positive
    };
    if coordinate.minute >= 60 || coordinate.second >= 60.0 || coordinate.degree > max_degree {
        return Err(DtedTileError::CoordinateOutOfRange {
            field,
            text: text.to_string(),
        });
    }
    if coordinate.minute != 0 || coordinate.second != 0.0 {
        return Err(DtedTileError::OriginNotWholeDegree {
            field,
            text: text.to_string(),
        });
    }
    let degrees = f64::from(coordinate.degree);
    Ok(if is_negative { -degrees } else { degrees })
}

/// Check a UHL data interval against the posting count on the same axis.
///
/// The reader places posting `i` at `origin + i / (count - 1)` degrees, so a
/// stated interval must make `count - 1` intervals span exactly one degree. A
/// blank interval field states nothing and leaves that placement in force.
fn validate_interval(bytes: &[u8], field: &'static str, count: usize) -> Result<(), DtedTileError> {
    if bytes.iter().all(|&b| b == b' ') {
        return Ok(());
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|error| DtedTileError::InvalidEncoding(error.to_string()))?
        .trim();
    if !all_ascii_digits(text) {
        return Err(DtedTileError::InvalidField(format!(
            "invalid DTED {field} {text:?}"
        )));
    }
    let interval_tenths_arcsec = text
        .parse::<u32>()
        .map_err(|error| DtedTileError::InvalidField(error.to_string()))?;
    let span = u64::from(interval_tenths_arcsec) * (count as u64 - 1);
    if span != ONE_DEGREE_TENTHS_ARCSEC {
        return Err(DtedTileError::IntervalCountMismatch {
            field,
            interval_tenths_arcsec,
            count,
        });
    }
    Ok(())
}

/// Exact `postings_per_degree * offset` for a non-negative `offset`, as an
/// integer part and a remainder over a power of two.
// invariant: callers pass a non-negative in-tile offset and a positive posting
// count, so the scaled significand fits u128.
#[allow(clippy::expect_used)]
fn exact_scaled_parts(offset: f64, postings_per_degree: usize) -> (i64, u128, u32) {
    debug_assert!(offset.is_finite());
    debug_assert!(offset >= 0.0);
    debug_assert!(postings_per_degree > 0);

    let bits = offset.to_bits();
    let exponent_bits = ((bits >> 52) & 0x7ff) as i32;
    let stored_significand = bits & ((1_u64 << 52) - 1);
    let (significand, exponent) = if exponent_bits == 0 {
        (stored_significand, -1074)
    } else {
        (
            stored_significand | (1_u64 << 52),
            exponent_bits - 1023 - 52,
        )
    };
    if significand == 0 {
        return (0, 0, 0);
    }

    let numerator = u128::from(significand) * postings_per_degree as u128;
    if exponent >= 0 {
        let magnitude = numerator
            .checked_shl(exponent as u32)
            .expect("in-tile scaled coordinate must fit u128");
        let magnitude =
            i64::try_from(magnitude).expect("in-tile scaled coordinate must fit a posting index");
        return (magnitude, 0, 0);
    }

    let denominator_exponent = (-exponent) as u32;
    if denominator_exponent >= 128 {
        return (0, numerator, denominator_exponent);
    }
    let integer = i64::try_from(numerator >> denominator_exponent)
        .expect("in-tile scaled coordinate must fit a posting index");
    let remainder = numerator & ((1_u128 << denominator_exponent) - 1);
    (integer, remainder, denominator_exponent)
}

pub(crate) fn nearest_posting_index<E>(offset: f64, postings_per_degree: usize) -> Result<usize, E>
where
    E: From<DtedTileError>,
{
    let (integer, remainder, shift) = exact_scaled_parts(offset.abs(), postings_per_degree);
    let mut index = integer;
    if (1..128).contains(&shift) {
        let half = 1_u128 << (shift - 1);
        if remainder > half || (remainder == half && integer % 2 != 0) {
            index += 1;
        }
    }
    if offset < 0.0 && index != 0 {
        return Err(DtedTileError::NegativePostingIndex { index: -index }.into());
    }
    Ok(index as usize)
}

impl From<DtedTileError> for String {
    fn from(error: DtedTileError) -> Self {
        error.to_string()
    }
}

/// Lowest decoded signed-magnitude value GDAL keeps; below it a negative
/// posting is read as two's complement.
const TWOS_COMPLEMENT_THRESHOLD_M: i32 = -16_000;

/// Decode a non-null posting.
///
/// Signed magnitude per MIL-PRF-89020B, except that a negative value below
/// -16000 is reinterpreted as two's complement, matching GDAL's
/// `DTEDReadProfileEx` and `DTEDReadPoint` for producers that wrote negatives
/// that way (GDAL cites `w_069_s50.dt0`). The null pattern never reaches this
/// function.
fn convert_signed_magnitude(raw: i16) -> i16 {
    if raw >= 0 {
        return raw;
    }
    let signed_magnitude = -32768i32 - i32::from(raw);
    if signed_magnitude < TWOS_COMPLEMENT_THRESHOLD_M {
        raw
    } else {
        signed_magnitude as i16
    }
}

#[cfg(test)]
mod decode_fastpath_tests {
    use super::{block_checksum_i32, decode_posting_or_sentinel, posting_value};
    use crate::terrain_store::TERRAIN_STORE_NULL_POSTING;

    #[test]
    fn decode_posting_or_sentinel_matches_posting_value_for_all_u16() {
        let mut block = [0u8; 10];
        for raw in 0u16..=u16::MAX {
            block[8..10].copy_from_slice(&raw.to_be_bytes());
            let want = posting_value(&block, 0).unwrap_or(TERRAIN_STORE_NULL_POSTING);
            let got = decode_posting_or_sentinel(raw, TERRAIN_STORE_NULL_POSTING);
            assert_eq!(got, want, "raw={raw:#06x}");
        }
        block[8..10].copy_from_slice(&super::DTED_NULL_POSTING_RAW.to_be_bytes());
        assert_eq!(
            decode_posting_or_sentinel(super::DTED_NULL_POSTING_RAW, -9999),
            -9999
        );
    }

    #[test]
    fn block_checksum_i32_matches_i32_fold() {
        let data: Vec<u8> = (0..7210usize)
            .map(|i| ((i * 73 + 19) & 0xff) as u8)
            .collect();
        let want = data.iter().fold(0i32, |acc, b| acc + i32::from(*b));
        assert_eq!(block_checksum_i32(&data), want);
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    //! DTED batch fixture provenance: adjacent synthetic tiles under
    //! `tests/fixtures/dted/tiles` are written by
    //! `crates/sidereon-core/fixtures-generators/generate_dted_points.py` using
    //! the public DTED UHL/DSI/ACC/data-record layout. Tests compare
    //! `f64::to_bits` exactly, never tolerances.

    use std::fs;
    use std::path::Path;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::Value;

    use crate::test_parity::f64_from_hex;
    use crate::Error;

    use super::{coincident_posting, edge_neighbour_grids, kernel_postings, TileGrid};
    use super::{
        nearest_posting_index, terrain_block_dir, DtedHorizontalDatum, DtedInterpolation,
        DtedLookupOptions, DtedTerrain, DtedTile, DtedTileError, DATA_OFFSET, DATA_SENTINEL,
        DTED_SUFFIX,
    };

    #[test]
    fn nearest_posting_rounds_the_exact_product_instead_of_the_binary64_product() {
        let half_posting = 1.5_f64 / 3600.0;
        let coordinate = f64::from_bits(half_posting.to_bits() - 1);
        assert!(coordinate < half_posting);
        assert_eq!(coordinate * 3600.0, 1.5);

        assert_eq!(
            nearest_posting_index::<DtedTileError>(coordinate, 3600),
            Ok(1)
        );
    }

    #[test]
    fn nearest_posting_ties_and_subnormals() {
        for (offset, index) in [
            (0.125, 0),
            (0.375, 2),
            (0.625, 2),
            (0.875, 4),
            (0.0, 0),
            (1.0, 4),
            (f64::from_bits(1), 0),
        ] {
            assert_eq!(nearest_posting_index::<DtedTileError>(offset, 4), Ok(index));
        }
    }

    /// GDAL's two-point kernel repeats the border posting for a position
    /// before the first or after the last posting centre, keeping the
    /// position's own fraction as the weight.
    #[test]
    fn bilinear_kernel_repeats_border_postings() {
        let below = -f64::EPSILON;
        assert_eq!(kernel_postings(below, 5), (0, 0, below + 1.0));
        assert_eq!(kernel_postings(0.0, 5), (0, 1, 0.0));
        assert_eq!(kernel_postings(2.25, 5), (2, 3, 0.25));
        assert_eq!(kernel_postings(3.75, 5), (3, 4, 0.75));
        assert_eq!(kernel_postings(4.0, 5), (4, 4, 0.0));
        assert_eq!(kernel_postings(4.25, 5), (4, 4, 0.25));
    }

    #[test]
    fn terrain_block_dir_matches_reference_bucket_names() {
        assert_eq!(terrain_block_dir(36, -107), "n30_w100");
        assert_eq!(terrain_block_dir(32, -117), "n30_w110");
        assert_eq!(terrain_block_dir(43, -112), "n40_w110");
        assert_eq!(terrain_block_dir(20, -103), "n20_w100");
        assert_eq!(terrain_block_dir(36, 107), "n30_e100");
        assert_eq!(terrain_block_dir(-1, -1), "s00_w000");
        assert_eq!(terrain_block_dir(1, 1), "n00_e000");
        assert_eq!(terrain_block_dir(-1, 1), "s00_e000");
        assert_eq!(terrain_block_dir(32, -110), "n30_w110");
        assert_eq!(terrain_block_dir(32, -111), "n30_w110");
        assert_eq!(terrain_block_dir(32, -1), "n30_w000");
        assert_eq!(terrain_block_dir(32, -10), "n30_w010");
    }

    #[test]
    fn negative_tile_indices_resolve_to_negative_block_dir() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time after epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "sidereon-dted-negative-block-{}-{nonce}",
            std::process::id()
        ));
        let tile_dir = root.join("s00_w000");
        let tile_path = tile_dir.join("s01_w001_1arc_v3.dt2");
        fs::create_dir_all(&tile_dir).expect("create nested DTED block dir");
        fs::write(&tile_path, []).expect("create nested DTED tile path");

        let terrain = DtedTerrain::new(&root);
        let got = terrain
            .terrain_path_for_grid(-1, -1)
            .expect("readable directories")
            .expect("negative nested tile path");
        assert_eq!(got, tile_path);

        fs::remove_dir_all(root).expect("remove temp DTED block dir");
    }

    #[test]
    fn dted_terrain_requires_exact_lowercase_tile_and_block_names() {
        let root = temp_path("dted-exact-case");
        fs::create_dir_all(&root).expect("create root");

        let wrong_direct = root.join("N37_W122_1arc_v3.dt2");
        fs::write(&wrong_direct, []).expect("create uppercase tile");
        let terrain = DtedTerrain::new(&root);
        assert_eq!(terrain.terrain_path_for_grid(37, -122), Ok(None));

        let wrong_ext = root.join("n38_w122_1arc_v3.DT2");
        fs::write(&wrong_ext, []).expect("create uppercase extension tile");
        assert_eq!(terrain.terrain_path_for_grid(38, -122), Ok(None));

        let wrong_block_dir = root.join("S00_W000");
        fs::create_dir_all(&wrong_block_dir).expect("create uppercase block dir");
        fs::write(wrong_block_dir.join("s01_w001_1arc_v3.dt2"), [])
            .expect("create tile in uppercase block dir");
        assert_eq!(terrain.terrain_path_for_grid(-1, -1), Ok(None));

        let exact_direct = root.join("n39_w122_1arc_v3.dt2");
        fs::write(&exact_direct, []).expect("create exact lowercase tile");
        assert_eq!(
            terrain.terrain_path_for_grid(39, -122),
            Ok(Some(exact_direct))
        );

        fs::remove_dir_all(root).expect("remove temp DTED exact-case dir");
    }

    #[cfg(unix)]
    #[test]
    fn a_directory_that_cannot_be_listed_still_gives_its_tiles() {
        use std::os::unix::fs::PermissionsExt;

        let mode = |path: &Path, mode| {
            fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("set mode");
        };
        let root = temp_path("dted-search-only");
        let block = root.join(terrain_block_dir(36, -106));
        fs::create_dir_all(&block).expect("create block dir");
        write_synthetic_dted_tile(&root.join("n36_w107_1arc_v3.dt2"), 2, 2, |_, _| 1500);
        write_synthetic_dted_tile_at(
            &block.join("n36_w106_1arc_v3.dt2"),
            b"1060000W",
            b"0360000N",
            2,
            2,
            |_, _| 1600,
        );

        // Search permission alone: entries open by name, listing fails.
        mode(&block, 0o311);
        mode(&root, 0o311);
        let mut terrain = DtedTerrain::new(&root);
        let direct = terrain.height_m(-106.5, 36.5);
        let nested = terrain.height_m(-105.5, 36.5);
        let absent = terrain.height_m(-105.5, 38.5);

        // Without search permission nothing is known about the entries.
        mode(&root, 0o600);
        let searchable = fs::metadata(root.join("n36_w107_1arc_v3.dt2")).is_ok();
        let unknown = DtedTerrain::new(&root).height_m(-106.5, 36.5);

        mode(&root, 0o755);
        mode(&block, 0o755);
        fs::remove_dir_all(&root).expect("remove temp DTED dir");

        assert_eq!(direct, Ok(1500.0));
        assert_eq!(nested, Ok(1600.0));
        assert_eq!(absent, Ok(0.0));
        // A privileged user is not refused.
        if !searchable {
            assert!(
                matches!(
                    &unknown,
                    Err(Error::TerrainTile { lat_index: 36, lon_index: -107, error })
                        if matches!(**error, DtedTileError::Io { .. })
                ),
                "{unknown:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_tile_path_that_cannot_be_resolved_is_an_error() {
        let root = temp_path("dted-link-loop");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let link = root.join("n36_w107_1arc_v3.dt2");
        std::os::unix::fs::symlink(&link, &link).expect("create link to itself");
        let height = DtedTerrain::new(&root).height_m(-106.5, 36.5);
        fs::remove_dir_all(&root).expect("remove temp DTED dir");
        assert!(
            matches!(&height, Err(Error::TerrainTile { .. })),
            "{height:?}"
        );
    }

    #[test]
    fn dted_terrain_sibling_lookup_handles_relative_root_and_exact_case() {
        use std::sync::Mutex;

        static CWD_LOCK: Mutex<()> = Mutex::new(());
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        struct CwdGuard(PathBuf);
        impl Drop for CwdGuard {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }

        let base = temp_path("dted-sibling-rel-case");
        let root = base.join("n30_w120");
        let wrong_sibling_dir = base.join("N40_W120");
        let ok_sibling_dir = base.join("n50_w120");
        fs::create_dir_all(&root).expect("create root block dir");
        fs::create_dir_all(&wrong_sibling_dir).expect("create uppercase sibling block dir");
        fs::create_dir_all(&ok_sibling_dir).expect("create lowercase sibling block dir");
        let _temp_guard = TempDirGuard(base.clone());

        fs::write(wrong_sibling_dir.join("n41_w120_1arc_v3.dt2"), [])
            .expect("create tile in uppercase sibling block dir");
        fs::write(ok_sibling_dir.join("N51_W120_1arc_v3.dt2"), [])
            .expect("create uppercase tile in lowercase sibling block dir");
        let exact_sibling = ok_sibling_dir.join("n52_w120_1arc_v3.dt2");
        fs::write(&exact_sibling, []).expect("create exact lowercase sibling tile");

        // Absolute root: reject wrong-case sibling directory and wrong-case sibling file.
        let abs_terrain = DtedTerrain::new(&root);
        assert_eq!(abs_terrain.terrain_path_for_grid(41, -120), Ok(None));
        assert_eq!(abs_terrain.terrain_path_for_grid(51, -120), Ok(None));
        assert_eq!(
            abs_terrain.terrain_path_for_grid(52, -120),
            Ok(Some(exact_sibling))
        );

        // Single-component relative root (`parent() == Some("")`): sibling lookup
        // must still resolve against the current directory while enforcing exact case.
        let _lock = CWD_LOCK.lock().expect("lock cwd");
        let orig_cwd = std::env::current_dir().expect("read cwd");
        std::env::set_current_dir(&base).expect("enter temp base");
        let cwd_guard = CwdGuard(orig_cwd);

        let rel_terrain = DtedTerrain::new("n30_w120");
        assert_eq!(rel_terrain.terrain_path_for_grid(41, -120), Ok(None));
        assert_eq!(rel_terrain.terrain_path_for_grid(51, -120), Ok(None));
        assert_eq!(
            rel_terrain.terrain_path_for_grid(52, -120),
            Ok(Some(PathBuf::from("n50_w120").join("n52_w120_1arc_v3.dt2")))
        );

        drop(cwd_guard);
    }

    fn fixture_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("dted")
            .join(name)
    }

    fn bits(v: &Value) -> f64 {
        f64_from_hex(v.as_str().expect("hex-bit string")).expect("valid f64 bits")
    }

    fn temp_path(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!("sidereon-{name}-{}-{nonce}", std::process::id()))
    }

    fn scalar_loop(
        root: &Path,
        points: &[(f64, f64)],
        options: DtedLookupOptions,
    ) -> Vec<crate::Result<f64>> {
        let mut terrain = DtedTerrain::new(root);
        points
            .iter()
            .map(|&(lon, lat)| terrain.height_m_with_options(lon, lat, options))
            .collect()
    }

    fn assert_height_results_match(
        got: &[crate::Result<f64>],
        want: &[crate::Result<f64>],
        context: &str,
    ) {
        assert_eq!(got.len(), want.len(), "{context} result length");
        for (idx, (got, want)) in got.iter().zip(want).enumerate() {
            match (got, want) {
                (Ok(got), Ok(want)) => assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{context} index {idx} height bits"
                ),
                (Err(got), Err(want)) => {
                    assert_eq!(got, want, "{context} index {idx} error")
                }
                (got, want) => panic!("{context} index {idx} mismatch: {got:?} != {want:?}"),
            }
        }
    }

    fn copy_fixture_tile(root: &Path, tile_name: &str) {
        fs::copy(
            fixture_path(&format!("tiles/{tile_name}")),
            root.join(tile_name),
        )
        .expect("copy DTED fixture tile");
    }

    fn copy_primary_fixture_root(name: &str) -> PathBuf {
        let root = temp_path(name);
        fs::create_dir_all(&root).expect("create temp DTED dir");
        copy_fixture_tile(&root, "n36_w107_1arc_v3.dt2");
        root
    }

    fn write_synthetic_dted_tile(
        path: &Path,
        lon_count: usize,
        lat_count: usize,
        sample: impl Fn(usize, usize) -> i16,
    ) {
        write_synthetic_dted_tile_at(path, b"1070000W", b"0360000N", lon_count, lat_count, sample);
    }

    fn write_synthetic_dted_tile_at(
        path: &Path,
        longitude_origin: &[u8; 8],
        latitude_origin: &[u8; 8],
        lon_count: usize,
        lat_count: usize,
        sample: impl Fn(usize, usize) -> i16,
    ) {
        let data_block_length = 12 + 2 * lat_count;
        let mut bytes = vec![b' '; DATA_OFFSET];
        bytes[0..4].copy_from_slice(b"UHL1");
        bytes[4..12].copy_from_slice(longitude_origin);
        bytes[12..20].copy_from_slice(latitude_origin);
        bytes[47..51].copy_from_slice(format!("{lon_count:04}").as_bytes());
        bytes[51..55].copy_from_slice(format!("{lat_count:04}").as_bytes());

        for lon_index in 0..lon_count {
            let mut block = vec![0u8; data_block_length];
            block[0] = DATA_SENTINEL;
            // MIL-PRF-89020B data record: block count, then the longitude
            // count naming this profile's meridian, then latitude count 0 for
            // a full profile.
            block[1..4].copy_from_slice(&(lon_index as u32).to_be_bytes()[1..4]);
            block[4..6].copy_from_slice(&(lon_index as u16).to_be_bytes());
            for lat_index in 0..lat_count {
                let sample_start = 8 + lat_index * 2;
                block[sample_start..sample_start + 2]
                    .copy_from_slice(&sample(lon_index, lat_index).to_be_bytes());
            }
            let checksum = block[..block.len() - 4]
                .iter()
                .fold(0i32, |acc, b| acc + i32::from(*b));
            let checksum_start = block.len() - 4;
            block[checksum_start..].copy_from_slice(&checksum.to_be_bytes());
            bytes.extend(block);
        }

        fs::write(path, bytes).expect("write synthetic DTED tile");
    }

    #[test]
    fn dted_rejects_degenerate_header_counts() {
        let root = temp_path("dted-degenerate-counts");
        fs::create_dir_all(&root).expect("create temp DTED dir");

        for (lon_count, lat_count) in [(0, 2), (1, 2), (2, 0), (2, 1)] {
            let tile_path = root.join(format!("tile-{lon_count}-{lat_count}.dt2"));
            write_synthetic_dted_tile(&tile_path, lon_count, lat_count, |_, _| 0);

            let err = DtedTile::from_path(&tile_path).expect_err("degenerate counts must error");
            assert!(
                err.to_string().contains("invalid DTED dimensions"),
                "unexpected error for lon_count={lon_count} lat_count={lat_count}: {err}"
            );
        }

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn dted_lookup_rejects_nonfinite_coordinates() {
        let root = temp_path("dted-nonfinite-coordinates");
        let mut terrain = DtedTerrain::new(&root);

        for (lon, lat, field) in [
            (f64::NAN, 36.5, "longitude_deg"),
            (f64::INFINITY, 36.5, "longitude_deg"),
            (f64::NEG_INFINITY, 36.5, "longitude_deg"),
            (-106.5, f64::NAN, "latitude_deg"),
            (-106.5, f64::INFINITY, "latitude_deg"),
            (-106.5, f64::NEG_INFINITY, "latitude_deg"),
        ] {
            assert_eq!(
                terrain
                    .height_m_with_options(lon, lat, DtedLookupOptions::default())
                    .expect_err("non-finite DTED coordinate must error"),
                Error::InvalidInput(format!("{field} must be finite"))
            );
        }

        assert_eq!(
            terrain
                .height_m(f64::NAN, 36.5)
                .expect_err("height_m must also reject non-finite coordinates"),
            Error::InvalidInput("longitude_deg must be finite".to_string())
        );
    }

    #[test]
    fn dted_lookup_rejects_out_of_range_coordinates() {
        let root = temp_path("dted-out-of-range-coordinates");
        let mut terrain = DtedTerrain::new(&root);

        for (lon, lat, error) in [
            (
                -106.5,
                91.0,
                Error::InvalidInput("latitude_deg must be within [-90, 90]".to_string()),
            ),
            (
                -106.5,
                -90.5,
                Error::InvalidInput("latitude_deg must be within [-90, 90]".to_string()),
            ),
            (
                200.0,
                36.5,
                Error::InvalidInput("longitude_deg must be within [-180, 180]".to_string()),
            ),
            (
                -180.5,
                36.5,
                Error::InvalidInput("longitude_deg must be within [-180, 180]".to_string()),
            ),
        ] {
            assert_eq!(
                terrain
                    .height_m_with_options(lon, lat, DtedLookupOptions::default())
                    .expect_err("out-of-range DTED coordinate must error"),
                error
            );
        }

        assert_eq!(
            terrain
                .height_m(-106.5, 36.5)
                .expect("missing in-range tile keeps sea-level fallback"),
            0.0
        );
    }

    #[test]
    fn dted_valid_minimum_tile_parses_and_interpolates() {
        let root = temp_path("dted-valid-minimum");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let tile_path = root.join("n36_w107_1arc_v3.dt2");
        write_synthetic_dted_tile(&tile_path, 2, 2, |lon_index, lat_index| {
            match (lon_index, lat_index) {
                (0, 0) => 10,
                (0, 1) => 30,
                (1, 0) => 50,
                (1, 1) => 70,
                _ => unreachable!("2x2 synthetic tile"),
            }
        });

        DtedTile::from_path(&tile_path).expect("valid 2x2 DTED tile");
        let mut terrain = DtedTerrain::new(&root);
        assert_eq!(
            terrain
                .height_m_with_options(
                    -106.5,
                    36.5,
                    DtedLookupOptions {
                        interpolation: DtedInterpolation::Bilinear,
                    },
                )
                .expect("bilinear height"),
            40.0
        );

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn dted_lookup_matches_gdal_bilinear_bits() {
        let raw =
            std::fs::read_to_string(fixture_path("dted_points.json")).expect("read dted fixture");
        let doc: Value = serde_json::from_str(&raw).expect("parse dted fixture");
        assert_eq!(doc["schema"], "gnss-dted-points-v1");

        let root = copy_primary_fixture_root("dted-fixture-single-scalar");
        let mut terrain = DtedTerrain::new(&root);
        let nearest = DtedLookupOptions {
            interpolation: DtedInterpolation::NearestPosting,
        };
        let mut checked = 0usize;
        for case in doc["nearest_cases"].as_array().expect("nearest_cases") {
            let lon = bits(&case["longitude_bits"]);
            let lat = bits(&case["latitude_bits"]);
            let got = terrain
                .height_m_with_options(lon, lat, nearest)
                .expect("nearest DTED height");
            let want = bits(&case["elevation_bits"]);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "nearest DTED {},{}",
                lon,
                lat
            );
            checked += 1;
        }

        for case in doc["bilinear_cases"].as_array().expect("bilinear_cases") {
            let lon = bits(&case["longitude_bits"]);
            let lat = bits(&case["latitude_bits"]);
            let got = terrain.height_m(lon, lat).expect("bilinear DTED height");
            let want = bits(&case["elevation_bits"]);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "bilinear DTED {},{}",
                lon,
                lat
            );
            checked += 1;
        }
        assert_eq!(checked, 36);
        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn height_batch_matches_scalar_loop_on_fixture_bits() {
        let raw =
            std::fs::read_to_string(fixture_path("dted_points.json")).expect("read dted fixture");
        let doc: Value = serde_json::from_str(&raw).expect("parse dted fixture");
        assert_eq!(doc["schema"], "gnss-dted-points-v1");

        let points: Vec<(f64, f64)> = ["nearest_cases", "bilinear_cases"]
            .into_iter()
            .flat_map(|cases_key| {
                doc[cases_key]
                    .as_array()
                    .expect(cases_key)
                    .iter()
                    .map(|case| (bits(&case["longitude_bits"]), bits(&case["latitude_bits"])))
            })
            .collect();

        for options in [
            DtedLookupOptions {
                interpolation: DtedInterpolation::NearestPosting,
            },
            DtedLookupOptions {
                interpolation: DtedInterpolation::Bilinear,
            },
        ] {
            let root = copy_primary_fixture_root("dted-fixture-single-batch");
            let want = scalar_loop(&root, &points, options);
            let mut terrain = DtedTerrain::new(&root);
            let got = terrain.height_batch(&points, options);
            assert_height_results_match(&got, &want, "single-tile fixture batch");
            fs::remove_dir_all(root).expect("remove temp DTED dir");
        }
    }

    #[test]
    fn height_batch_matches_scalar_loop_across_adjacent_tiles_bits() {
        let root = fixture_path("tiles");
        let options = DtedLookupOptions {
            interpolation: DtedInterpolation::Bilinear,
        };
        let raw =
            std::fs::read_to_string(fixture_path("dted_points.json")).expect("read dted fixture");
        let doc: Value = serde_json::from_str(&raw).expect("parse dted fixture");
        for case in doc["multi_tile_cases"]
            .as_array()
            .expect("multi_tile_cases")
        {
            let lon = bits(&case["longitude_bits"]);
            let lat = bits(&case["latitude_bits"]);
            let expected = bits(&case["bilinear_bits"]);
            let mut terrain = DtedTerrain::new(&root);
            let got = terrain
                .height_m_with_options(lon, lat, options)
                .expect("multi-tile generated bilinear height");
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "multi-tile generated case {}",
                case["case_id"].as_str().expect("case_id")
            );
        }

        let sequences = [
            (
                "all_in_a_then_all_in_b",
                vec![
                    (-106.875, 36.125),
                    (-106.625, 36.375),
                    (-105.875, 36.125),
                    (-105.625, 36.375),
                ],
            ),
            (
                "interleaved_a_b_a_b",
                vec![
                    (-106.875, 36.625),
                    (-105.875, 36.625),
                    (-106.625, 36.125),
                    (-105.625, 36.125),
                ],
            ),
            (
                "boundary_after_a_then_missing",
                vec![
                    (-106.875, 36.5),
                    (-106.0, 36.5),
                    (-104.5, 36.5),
                    (-105.875, 36.5),
                ],
            ),
        ];

        for (name, points) in sequences {
            let want = scalar_loop(&root, &points, options);
            let mut terrain = DtedTerrain::new(&root);
            let got = terrain.height_batch(&points, options);
            assert_height_results_match(&got, &want, name);
        }

        let mut terrain = DtedTerrain::new(&root);
        let missing = terrain.height_batch(&[(-104.5, 36.5)], options);
        assert_eq!(
            missing[0].as_ref().map(|v| v.to_bits()),
            Ok(0.0f64.to_bits())
        );
    }

    #[test]
    fn height_batch_places_errors_at_input_indices() {
        let root = temp_path("dted-batch-errors");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        copy_fixture_tile(&root, "n36_w107_1arc_v3.dt2");
        copy_fixture_tile(&root, "n36_w106_1arc_v3.dt2");
        fs::write(root.join("n37_w107_1arc_v3.dt2"), b"not a DTED tile")
            .expect("write corrupt DTED tile");

        let points = [
            (-106.875, 36.125),
            (-106.5, f64::NAN),
            (-105.875, 36.125),
            (-106.5, 37.5),
            (-106.625, 36.375),
        ];
        let options = DtedLookupOptions {
            interpolation: DtedInterpolation::Bilinear,
        };
        let want = scalar_loop(&root, &points, options);
        let mut terrain = DtedTerrain::new(&root);
        let got = terrain.height_batch(&points, options);
        assert_height_results_match(&got, &want, "batch error placement");

        assert!(got[0].is_ok(), "index 0 remains valid");
        assert_eq!(
            got[1],
            Err(Error::InvalidInput(
                "latitude_deg must be finite".to_string()
            ))
        );
        assert!(got[2].is_ok(), "index 2 remains valid");
        assert!(
            matches!(&got[3], Err(Error::TerrainTile { error, .. })
                if matches!(**error, DtedTileError::TooShort { .. })),
            "index 3 is the corrupt-tile error: {:?}",
            got[3]
        );
        assert!(got[4].is_ok(), "index 4 remains valid");

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    const FIXTURE_COUNT: usize = 5;

    fn fixture_block_start(lon_index: usize) -> usize {
        DATA_OFFSET + lon_index * (12 + 2 * FIXTURE_COUNT)
    }

    /// Recompute the byte-sum checksum of one data record of the committed
    /// 5x5 fixture tile after its bytes were edited.
    fn rewrite_fixture_checksum(bytes: &mut [u8], lon_index: usize) {
        let start = fixture_block_start(lon_index);
        let checksum_start = start + 12 + 2 * FIXTURE_COUNT - 4;
        let sum = bytes[start..checksum_start]
            .iter()
            .fold(0i32, |acc, b| acc + i32::from(*b));
        bytes[checksum_start..checksum_start + 4].copy_from_slice(&sum.to_be_bytes());
    }

    fn primary_fixture_bytes() -> Vec<u8> {
        fs::read(fixture_path("tiles/n36_w107_1arc_v3.dt2")).expect("read DTED fixture tile")
    }

    /// The committed n36_w107 fixture with posting (lon 2, lat 3) replaced by
    /// the null bit pattern and that profile's checksum recomputed.
    fn fixture_with_null_posting() -> Vec<u8> {
        let mut bytes = primary_fixture_bytes();
        let sample = fixture_block_start(2) + 8 + 2 * 3;
        bytes[sample..sample + 2].copy_from_slice(&[0xFF, 0xFF]);
        rewrite_fixture_checksum(&mut bytes, 2);
        bytes
    }

    #[test]
    fn null_posting_is_an_unknown_elevation_not_a_height() {
        let root = temp_path("dted-null-posting");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let tile_path = root.join("n36_w107_1arc_v3.dt2");
        fs::write(&tile_path, fixture_with_null_posting()).expect("write null-posting tile");

        let tile = DtedTile::from_path(&tile_path).expect("null postings are valid DTED");
        assert_eq!(
            tile.get_elevation(-106.5, 36.75),
            Err(DtedTileError::NullPosting {
                longitude_index: 2,
                latitude_index: 3,
            })
        );
        // Posting (lon 3, lat 3) is -20 + 7*3 - 5*3 + 3*3 = -5.
        assert_eq!(tile.get_elevation(-106.25, 36.75), Ok(-5));

        let unknown = Err(Error::UnknownTerrainElevation {
            lat_index: 36,
            lon_index: -107,
            latitude_posting: 3,
            longitude_posting: 2,
        });
        let nearest = DtedLookupOptions {
            interpolation: DtedInterpolation::NearestPosting,
        };
        let bilinear = DtedLookupOptions {
            interpolation: DtedInterpolation::Bilinear,
        };
        let cases = [
            // The null posting itself, and a point that rounds to it.
            ((-106.5, 36.75), nearest, unknown.clone()),
            ((-106.52, 36.74), nearest, unknown.clone()),
            ((-106.5, 36.75), bilinear, unknown.clone()),
            // Interiors of cells with the null posting as a corner.
            ((-106.375, 36.625), bilinear, unknown.clone()),
            ((-106.625, 36.875), bilinear, unknown.clone()),
            ((-106.5, 36.7), bilinear, unknown.clone()),
            // A known posting next to it gives the null posting zero weight.
            ((-106.25, 36.75), bilinear, Ok(-5.0)),
            ((-106.25, 36.75), nearest, Ok(-5.0)),
            // A cell that does not touch it.
            ((-106.875, 36.125), nearest, Ok(-20.0)),
        ];
        let mut terrain = DtedTerrain::new(&root);
        for ((lon, lat), options, want) in &cases {
            assert_eq!(
                &terrain.height_m_with_options(*lon, *lat, *options),
                want,
                "height at ({lon}, {lat}) with {options:?}"
            );
        }
        for options in [nearest, bilinear] {
            let points = cases
                .iter()
                .filter(|(_, case_options, _)| *case_options == options)
                .map(|(point, _, _)| *point)
                .collect::<Vec<_>>();
            let want = cases
                .iter()
                .filter(|(_, case_options, _)| *case_options == options)
                .map(|(_, _, want)| want.clone())
                .collect::<Vec<_>>();
            assert_eq!(DtedTerrain::new(&root).height_batch(&points, options), want);
        }

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    /// Negative postings written in two's complement are read as GDAL reads
    /// them: a signed-magnitude value below -16000 m, other than the null, is
    /// reinterpreted as two's complement.
    #[test]
    fn twos_complement_negative_postings_are_read_as_gdal_reads_them() {
        use crate::terrain_store::{dted_tree_to_mmap_store, MmapTerrain};

        let root = temp_path("dted-twos-complement");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let mut bytes = primary_fixture_bytes();
        let block = fixture_block_start(1);
        for (lat_index, raw) in [
            // -5 in two's complement; as signed magnitude it would be -32763.
            (1, [0xFF, 0xFB]),
            // -16000 in signed magnitude, at the threshold: kept.
            (2, [0xBE, 0x80]),
            // Signed magnitude -16001, below the threshold: 0xBE81 in two's
            // complement is -16767.
            (3, [0xBE, 0x81]),
            // -5 in signed magnitude.
            (4, [0x80, 0x05]),
        ] {
            let sample = block + 8 + 2 * lat_index;
            bytes[sample..sample + 2].copy_from_slice(&raw);
        }
        rewrite_fixture_checksum(&mut bytes, 1);
        fs::write(root.join("n36_w107_1arc_v3.dt2"), bytes).expect("write tile");

        let tile = DtedTile::from_path(root.join("n36_w107_1arc_v3.dt2")).expect("tile reads");
        let store = dted_tree_to_mmap_store(&root).expect("convert tile");
        let mapped = MmapTerrain::from_bytes(&store).expect("parse store");
        let nearest = DtedLookupOptions {
            interpolation: DtedInterpolation::NearestPosting,
        };
        for (latitude, want) in [(36.25, -5), (36.5, -16000), (36.75, -16767), (37.0, -5)] {
            assert_eq!(
                tile.get_elevation(-106.75, latitude),
                Ok(want),
                "{latitude}"
            );
            assert_eq!(
                mapped
                    .orthometric_height_m_with_options(-106.75, latitude, nearest)
                    .map(|height| height.metres()),
                Ok(f64::from(want)),
                "{latitude}"
            );
        }

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn edge_postings_map_to_coincident_neighbour_postings_in_integers() {
        let tile = |lat_index, lon_index, lon_count, lat_count| TileGrid {
            lat_index,
            lon_index,
            lon_count,
            lat_count,
        };
        let east = tile(36, -106, 5, 5);
        // Interior postings have no neighbours; edges have one; corners three.
        assert!(edge_neighbour_grids(east, 2, 2).is_empty());
        assert_eq!(edge_neighbour_grids(east, 0, 2), vec![(36, -107)]);
        assert_eq!(edge_neighbour_grids(east, 4, 2), vec![(36, -105)]);
        assert_eq!(edge_neighbour_grids(east, 2, 4), vec![(37, -106)]);
        assert_eq!(
            edge_neighbour_grids(east, 0, 0),
            vec![(36, -107), (35, -106), (35, -107)]
        );

        let west = tile(36, -107, 5, 5);
        assert_eq!(coincident_posting(east, 0, 2, west), Some((4, 2)));
        assert_eq!(
            coincident_posting(east, 0, 0, tile(35, -107, 5, 5)),
            Some((4, 4))
        );
        // A neighbour with twice the longitude interval along a parallel edge
        // shares every other posting.
        let north_coarse = tile(37, -106, 3, 5);
        assert_eq!(coincident_posting(east, 2, 4, north_coarse), Some((1, 0)));
        assert_eq!(coincident_posting(east, 1, 4, north_coarse), None);
        // Postings off the neighbour's extent have no counterpart.
        assert_eq!(coincident_posting(east, 2, 2, west), None);
    }

    fn origin_result(longitude: &[u8; 8], latitude: &[u8; 8]) -> Result<(), DtedTileError> {
        let root = temp_path("dted-origin-field");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let tile_path = root.join("tile.dt2");
        write_synthetic_dted_tile_at(&tile_path, longitude, latitude, 2, 2, |_, _| 0);
        let result = DtedTile::from_path(&tile_path).map(|_| ());
        fs::remove_dir_all(root).expect("remove temp DTED dir");
        result
    }

    #[test]
    fn uhl_origin_fields_are_validated_per_axis() {
        let out_of_range = |field: &'static str, text: &str| -> Result<(), DtedTileError> {
            Err(DtedTileError::CoordinateOutOfRange {
                field,
                text: text.to_string(),
            })
        };
        let lon = "longitude of origin";
        let lat = "latitude of origin";

        assert_eq!(
            origin_result(b"0006000E", b"0360000N"),
            out_of_range(lon, "0006000E")
        );
        assert_eq!(
            origin_result(b"1070060W", b"0360000N"),
            out_of_range(lon, "1070060W")
        );
        assert_eq!(
            origin_result(b"1810000W", b"0360000N"),
            out_of_range(lon, "1810000W")
        );
        assert_eq!(
            origin_result(b"1800000E", b"0360000N"),
            out_of_range(lon, "1800000E")
        );
        assert_eq!(
            origin_result(b"1070000W", b"0900000N"),
            out_of_range(lat, "0900000N")
        );
        assert_eq!(
            origin_result(b"1070000W", b"0910000S"),
            out_of_range(lat, "0910000S")
        );
        assert_eq!(
            origin_result(b"1070000W", b"0360000E"),
            Err(DtedTileError::WrongHemisphere {
                field: lat,
                hemisphere: 'E',
                expected: "N or S",
            })
        );
        assert_eq!(
            origin_result(b"1070000N", b"0360000N"),
            Err(DtedTileError::WrongHemisphere {
                field: lon,
                hemisphere: 'N',
                expected: "E or W",
            })
        );
        assert_eq!(
            origin_result(b"1070030W", b"0360000N"),
            Err(DtedTileError::OriginNotWholeDegree {
                field: lon,
                text: "1070030W".to_string(),
            })
        );
        assert!(matches!(
            origin_result(b"-070000W", b"0360000N"),
            Err(DtedTileError::InvalidField(_))
        ));

        // Every whole-degree tile origin on both axes is accepted, including
        // the edges of the coordinate domain.
        for (longitude, latitude) in [
            (b"1800000W", b"0900000S"),
            (b"1790000E", b"0890000N"),
            (b"0000000E", b"0000000N"),
            (b"0000000W", b"0000000S"),
        ] {
            assert_eq!(origin_result(longitude, latitude), Ok(()));
        }
    }

    fn with_uhl_patch(range: std::ops::Range<usize>, text: &[u8]) -> Result<(), DtedTileError> {
        let root = temp_path("dted-uhl-patch");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let tile_path = root.join("n36_w107_1arc_v3.dt2");
        let mut bytes = primary_fixture_bytes();
        bytes[range].copy_from_slice(text);
        fs::write(&tile_path, bytes).expect("write patched tile");
        let result = DtedTile::from_path(&tile_path).map(|_| ());
        fs::remove_dir_all(root).expect("remove temp DTED dir");
        result
    }

    #[test]
    fn uhl_intervals_must_span_one_degree_over_the_counts() {
        // Five postings at 900 arc seconds (9000 tenths) span one degree.
        assert_eq!(with_uhl_patch(20..28, b"90009000"), Ok(()));
        // A blank interval leaves the spacing implicit.
        assert_eq!(with_uhl_patch(20..28, b"        "), Ok(()));
        assert_eq!(
            with_uhl_patch(20..28, b"90000030"),
            Err(DtedTileError::IntervalCountMismatch {
                field: "latitude data interval",
                interval_tenths_arcsec: 30,
                count: 5,
            })
        );
        assert_eq!(
            with_uhl_patch(20..24, b"0010"),
            Err(DtedTileError::IntervalCountMismatch {
                field: "longitude data interval",
                interval_tenths_arcsec: 10,
                count: 5,
            })
        );
        assert!(matches!(
            with_uhl_patch(20..24, b"9X00"),
            Err(DtedTileError::InvalidField(_))
        ));
    }

    fn tile_with_datum(root: &Path, datum: &[u8; 5]) -> PathBuf {
        let tile_path = root.join("n36_w107_1arc_v3.dt2");
        let mut bytes = primary_fixture_bytes();
        bytes[224..229].copy_from_slice(datum);
        fs::write(&tile_path, bytes).expect("write datum tile");
        tile_path
    }

    #[test]
    fn dsi_horizontal_datum_is_kept_on_the_tile_and_refused_for_wgs84_queries() {
        let cases = [
            (b"WGS84", DtedHorizontalDatum::Wgs84),
            (b"wgs84", DtedHorizontalDatum::Wgs84),
            (b"     ", DtedHorizontalDatum::Unstated),
            (b"\0\0\0\0\0", DtedHorizontalDatum::Unstated),
            (b"WGS72", DtedHorizontalDatum::Wgs72),
            (b"NAD27", DtedHorizontalDatum::Other("NAD27".to_string())),
        ];
        for (field, datum) in cases {
            let root = temp_path("dted-datum");
            fs::create_dir_all(&root).expect("create temp DTED dir");
            let tile_path = tile_with_datum(&root, field);

            // The tile itself reads, whatever datum it states.
            let tile = DtedTile::from_path(&tile_path).expect("tile reads");
            assert_eq!(tile.horizontal_datum(), &datum);
            assert_eq!(tile.get_elevation(-107.0, 36.0), Ok(-20));

            // A WGS84 query is answered only from a WGS84 or blank tile.
            let got = DtedTerrain::new(&root).height_m(-106.875, 36.125);
            if datum.is_wgs84_compatible() {
                assert!(got.is_ok(), "{datum:?}: {got:?}");
            } else {
                assert_eq!(
                    got,
                    Err(Error::NonWgs84TerrainTile {
                        lat_index: 36,
                        lon_index: -107,
                        datum: datum.clone(),
                    })
                );
            }
            fs::remove_dir_all(root).expect("remove temp DTED dir");
        }
    }

    #[test]
    fn swapped_profiles_are_refused_by_their_longitude_counts() {
        let root = temp_path("dted-swapped-profiles");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let tile_path = root.join("n36_w107_1arc_v3.dt2");
        let mut bytes = primary_fixture_bytes();
        let block_len = 12 + 2 * FIXTURE_COUNT;
        let one = fixture_block_start(1);
        let two = fixture_block_start(2);
        let first = bytes[one..one + block_len].to_vec();
        let second = bytes[two..two + block_len].to_vec();
        bytes[one..one + block_len].copy_from_slice(&second);
        bytes[two..two + block_len].copy_from_slice(&first);
        fs::write(&tile_path, bytes).expect("write swapped tile");

        let tile = DtedTile::from_path(&tile_path).expect("headers are intact");
        assert_eq!(
            tile.get_elevation(-106.75, 36.0),
            Err(DtedTileError::ProfileLongitudeCountMismatch {
                longitude_index: 1,
                declared: 2,
            })
        );
        assert_eq!(
            tile.get_elevation(-106.5, 36.0),
            Err(DtedTileError::ProfileLongitudeCountMismatch {
                longitude_index: 2,
                declared: 1,
            })
        );
        assert_eq!(tile.get_elevation(-107.0, 36.0), Ok(-20));
        let err = DtedTerrain::new(&root)
            .height_m(-106.625, 36.5)
            .expect_err("a swapped profile must not be read");
        assert!(
            matches!(&err, Error::TerrainTile { lat_index: 36, lon_index: -107, error }
                if matches!(**error, DtedTileError::ProfileLongitudeCountMismatch { .. })),
            "{err:?}"
        );

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn partial_profiles_are_refused_by_name() {
        let root = temp_path("dted-partial-profile");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let tile_path = root.join("n36_w107_1arc_v3.dt2");
        let mut bytes = primary_fixture_bytes();
        let start = fixture_block_start(0);
        bytes[start + 6..start + 8].copy_from_slice(&1u16.to_be_bytes());
        rewrite_fixture_checksum(&mut bytes, 0);
        fs::write(&tile_path, bytes).expect("write partial-profile tile");

        let tile = DtedTile::from_path(&tile_path).expect("headers are intact");
        assert_eq!(
            tile.get_elevation(-107.0, 36.5),
            Err(DtedTileError::UnsupportedPartialProfile {
                longitude_index: 0,
                first_latitude_index: 1,
            })
        );
        assert_eq!(tile.get_elevation(-106.75, 36.0), Ok(-13));

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn a_tile_whose_origin_disagrees_with_its_name_is_refused() {
        let root = temp_path("dted-origin-name");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        write_synthetic_dted_tile_at(
            &root.join(format!("n36_w107{DTED_SUFFIX}")),
            b"1060000W",
            b"0360000N",
            2,
            2,
            |_, _| 7,
        );
        let err = DtedTerrain::new(&root)
            .height_m(-106.5, 36.5)
            .expect_err("a misnamed tile must not read as sea level");
        assert_eq!(
            err,
            Error::TerrainTileOrigin {
                path: root.join(format!("n36_w107{DTED_SUFFIX}")),
                lat_index: 36,
                lon_index: -107,
                origin_latitude: 36,
                origin_longitude: -106,
            }
        );
        assert!(err.to_string().contains("does not match tile (36,-107)"));
        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    #[test]
    fn mapped_and_raw_bilinear_match_gdal_near_postings() {
        use crate::terrain_store::{dted_tile_list_to_mmap_store, DtedTileListEntry, MmapTerrain};

        let root = temp_path("dted-mapped-parity");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let postings = 1200;
        let checkerboard = |lon_index: usize, lat_index: usize| {
            if (lon_index + lat_index).is_multiple_of(2) {
                0
            } else {
                8849
            }
        };
        let tiles: [(&[u8; 8], &[u8; 8], i32, i32); 4] = [
            (b"0010000W", b"0010000S", -1, -1),
            (b"0000000E", b"0000000N", 0, 0),
            (b"0010000W", b"0510000N", 51, -1),
            (b"1070000W", b"0360000N", 36, -107),
        ];
        let mut entries = Vec::new();
        for (longitude, latitude, lat_index, lon_index) in tiles {
            let name = format!(
                "{}_{}{DTED_SUFFIX}",
                super::format_lat(lat_index),
                super::format_lon(lon_index)
            );
            let path = root.join(name);
            write_synthetic_dted_tile_at(
                &path,
                longitude,
                latitude,
                postings + 1,
                postings + 1,
                checkerboard,
            );
            entries.push(DtedTileListEntry::from_indices(lat_index, lon_index, path));
        }
        let store = dted_tile_list_to_mmap_store(&entries).expect("build store");
        let mapped = MmapTerrain::from_bytes(&store).expect("parse store");
        let mut raw = DtedTerrain::new(&root);
        let bilinear = DtedLookupOptions {
            interpolation: DtedInterpolation::Bilinear,
        };

        // Coordinates on either side of posting boundaries at four tile origins.
        const COORDINATES: &[(u64, f64)] = &[
            (0xbf1a36e2eb1c432d, -1.0),
            (0xbf1a36e2eb1c432c, -1.0),
            (0xbfd73a99165fe501, -1.0),
            (0xbfdfedcba9876543, -1.0),
            (0xbfeffffffff24190, -1.0),
            (0xbd719799812dea11, -1.0),
            (0xbfe8000000000001, -1.0),
            (0xbfd0000000000002, -1.0),
            (0xbfeccccccccccccd, -1.0),
            (0x3f1a36e2eb1c432d, 0.0),
            (0x3fd73a99165fe501, 0.0),
            (0x3fdfedcba9876543, 0.0),
            (0x3feffffffff24190, 0.0),
            (0x3d719799812dea11, 0.0),
            (0x3fd0000000000002, 0.0),
            (0x4049800346dc5d64, 51.0),
            (0x4049ae75322cbfca, 51.0),
            (0x4049bfdb97530ecb, 51.0),
            (0x4049ffffffffc906, 51.0),
            (0xc05a8001a36e2eb2, -107.0),
            (0xc05a973a99165fe5, -107.0),
            (0xc05abfedcba98765, -107.0),
        ];
        let mut points = Vec::new();
        for &(bits, origin) in COORDINATES {
            let coordinate = f64::from_bits(bits);
            // Both axes in the tiles at (-1, -1) and (0, 0); latitude in the
            // tile at (51, -1); longitude in the tile at (36, -107).
            let point = if origin == -1.0 || origin == 0.0 {
                (coordinate, coordinate)
            } else if origin == 51.0 {
                (-0.5, coordinate)
            } else {
                (coordinate, 36.5)
            };
            points.push(point);
        }
        let raw_cases = fs::read(fixture_path("dted_points.json")).expect("DTED points");
        let doc: Value = serde_json::from_slice(&raw_cases).expect("DTED fixture");
        let cases = doc["checkerboard_cases"]
            .as_array()
            .expect("checkerboard cases");
        assert!(!cases.is_empty());
        for case in cases {
            let point = (bits(&case["longitude_bits"]), bits(&case["latitude_bits"]));
            let expected = bits(&case["elevation_bits"]);
            let height = mapped
                .orthometric_height_m_with_options(point.0, point.1, bilinear)
                .expect("mapped checkerboard height")
                .metres();
            assert_eq!(
                height.to_bits(),
                expected.to_bits(),
                "GDAL height at {point:?}"
            );
            points.push(point);
        }

        for (lon, lat) in points {
            let raw_height = raw
                .height_m_with_options(lon, lat, bilinear)
                .expect("raw bilinear height");
            let mapped_height = mapped
                .orthometric_height_m_with_options(lon, lat, bilinear)
                .expect("mapped bilinear height")
                .metres();
            assert_eq!(
                mapped_height.to_bits(),
                raw_height.to_bits(),
                "raw/mapped bilinear at ({lon:e}, {lat:e})"
            );
        }

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    /// Regression lock of the whole-degree edge rule, kept apart from the GDAL
    /// cases. A whole-degree coordinate lies exactly on the tile's first or
    /// last posting on that axis, so a lookup on a shared edge weights only
    /// postings on that edge. In this tile GDAL's inverse geotransform puts
    /// latitude 0.0 at line 0.5 + 7.8e-14 and gives the next row a small
    /// weight. Each lock is GDAL's kernel with the edge axis at the edge
    /// posting centre (see `generate_dted_points.py`); the fixture records
    /// GDAL's own height beside it.
    #[test]
    fn whole_degree_bilinear_lookup_weights_only_edge_postings() {
        use crate::terrain_store::{dted_tile_list_to_mmap_store, DtedTileListEntry, MmapTerrain};

        let root = temp_path("dted-edge-lock");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let path = root.join(format!(
            "{}_{}{DTED_SUFFIX}",
            super::format_lat(-1),
            super::format_lon(-1)
        ));
        write_synthetic_dted_tile_at(&path, b"0010000W", b"0010000S", 1201, 1201, |lon, lat| {
            if (lon + lat).is_multiple_of(2) {
                0
            } else {
                8849
            }
        });
        let store = dted_tile_list_to_mmap_store(&[DtedTileListEntry::from_indices(-1, -1, path)])
            .expect("build store");
        let mapped = MmapTerrain::from_bytes(&store).expect("parse store");
        let mut raw = DtedTerrain::new(&root);
        let bilinear = DtedLookupOptions {
            interpolation: DtedInterpolation::Bilinear,
        };

        let raw_cases = fs::read(fixture_path("dted_points.json")).expect("DTED points");
        let doc: Value = serde_json::from_slice(&raw_cases).expect("DTED fixture");
        let locks = doc["edge_lock_cases"].as_array().expect("edge lock cases");
        let mut gdal_differs = Vec::new();
        for case in locks {
            let point = (bits(&case["longitude_bits"]), bits(&case["latitude_bits"]));
            let lock = bits(&case["elevation_bits"]);
            let gdal = bits(&case["gdal_elevation_bits"]);
            let raw_height = raw
                .height_m_with_options(point.0, point.1, bilinear)
                .expect("raw edge height");
            let mapped_height = mapped
                .orthometric_height_m_with_options(point.0, point.1, bilinear)
                .expect("mapped edge height")
                .metres();
            for height in [raw_height, mapped_height] {
                assert_eq!(
                    height.to_bits(),
                    lock.to_bits(),
                    "edge regression lock at {point:?}; GDAL gives {gdal:e}"
                );
            }
            if gdal.to_bits() != lock.to_bits() {
                gdal_differs.push(point);
            }
        }
        // GDAL's inverse is exact on the other three edges of this tile.
        assert_eq!(
            gdal_differs,
            [(f64::from_bits(0xbfd73a99165fe501), 0.0), (-1.0, 0.0)]
        );

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }

    /// Whether a null neighbour of a posting carries bilinear weight follows
    /// the rounding of GDAL's inverse geotransform. In a 1201-posting tile at
    /// (-0.5°, -0.5°) the column is exactly posting 600 but the line lies
    /// 1.1e-13 postings south of 600, so the posting one row south carries
    /// weight. At longitude -1 + 1/1200, whose exact offset is 2.3e-14
    /// postings east of posting 1, the column rounds to exactly 1, so the
    /// posting east of it carries none.
    #[test]
    fn bilinear_null_neighbour_weight_follows_gdal_inverse_transform() {
        use crate::terrain_store::{dted_tile_list_to_mmap_store, DtedTileListEntry, MmapTerrain};

        let root = temp_path("dted-null-neighbour");
        fs::create_dir_all(&root).expect("create temp DTED dir");
        let path = root.join(format!(
            "{}_{}{DTED_SUFFIX}",
            super::format_lat(-1),
            super::format_lon(-1)
        ));
        let null = i16::from_be_bytes(super::DTED_NULL_POSTING_RAW.to_be_bytes());
        write_synthetic_dted_tile_at(&path, b"0010000W", b"0010000S", 1201, 1201, |lon, lat| {
            if (lon, lat) == (600, 599) || (lon, lat) == (2, 0) {
                null
            } else {
                100
            }
        });
        let store = dted_tile_list_to_mmap_store(&[DtedTileListEntry::from_indices(-1, -1, path)])
            .expect("build store");
        let mapped = MmapTerrain::from_bytes(&store).expect("parse store");
        let bilinear = DtedLookupOptions {
            interpolation: DtedInterpolation::Bilinear,
        };

        let after_posting_one = f64::from_bits(0xbfeff92c5f92c5f9);
        assert_eq!(after_posting_one, -1.0 + 1.0 / 1200.0);
        let cases = [
            (
                (-0.5, -0.5),
                Err(Error::UnknownTerrainElevation {
                    lat_index: -1,
                    lon_index: -1,
                    latitude_posting: 599,
                    longitude_posting: 600,
                }),
            ),
            ((after_posting_one, -1.0), Ok(100.0)),
        ];
        let mut raw = DtedTerrain::new(&root);
        for ((lon, lat), want) in &cases {
            assert_eq!(
                &raw.height_m_with_options(*lon, *lat, bilinear),
                want,
                "raw height at ({lon:e}, {lat:e})"
            );
            assert_eq!(
                &mapped
                    .orthometric_height_m_with_options(*lon, *lat, bilinear)
                    .map(|height| height.metres()),
                want,
                "mapped height at ({lon:e}, {lat:e})"
            );
        }
        let points = cases.iter().map(|(point, _)| *point).collect::<Vec<_>>();
        let want = cases
            .iter()
            .map(|(_, want)| want.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            DtedTerrain::new(&root).height_batch(&points, bilinear),
            want
        );

        fs::remove_dir_all(root).expect("remove temp DTED dir");
    }
}
