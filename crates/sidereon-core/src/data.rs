//! Data product filename, cache path, and archive URL catalog.
//!
//! This module is sans-IO: it performs no network access, reads no files, and
//! writes no cache entries. It only turns cataloged product inputs into
//! canonical archive filenames, URLs, cache relative paths, and deterministic
//! converted bytes for pure terrain ingestion.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use core::fmt;
use core::str::FromStr;
use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::astro::time::civil::{civil_from_julian_day_number, day_of_year_int, days_in_month};
use crate::astro::time::gnss::{week_epoch_julian_day_number, week_from_calendar};
use crate::astro::time::model::TimeScale;
use crate::astro::time::scales::julian_day_number;
use crate::astro::{omm, tle};
use crate::constellation::celestrak_group;
use crate::id::GnssSystem;
use crate::terrain;

// invariant: GPST is one of the built-in time scales and always has a week epoch.
#[allow(clippy::expect_used)]
fn gpst_week_epoch_julian_day_number() -> i64 {
    week_epoch_julian_day_number(TimeScale::Gpst).expect("GPST has a week-numbering epoch")
}

/// Analysis-center code supported by the data-product catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AnalysisCenter {
    /// `igs`.
    Igs,
    /// `cod_rap`.
    CodRap,
    /// `cod_prd1`.
    CodPrd1,
    /// `cod_prd2`.
    CodPrd2,
    /// `esa`.
    Esa,
    /// `cod`.
    Cod,
    /// `gfz`.
    Gfz,
    /// `igs_ult`.
    IgsUlt,
    /// `cod_ult`.
    CodUlt,
    /// `esa_ult`.
    EsaUlt,
    /// `gfz_ult`.
    GfzUlt,
    /// `wum_nrt`.
    WumNrt,
}

impl AnalysisCenter {
    /// The lower-case catalog code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Igs => "igs",
            Self::CodRap => "cod_rap",
            Self::CodPrd1 => "cod_prd1",
            Self::CodPrd2 => "cod_prd2",
            Self::Esa => "esa",
            Self::Cod => "cod",
            Self::Gfz => "gfz",
            Self::IgsUlt => "igs_ult",
            Self::CodUlt => "cod_ult",
            Self::EsaUlt => "esa_ult",
            Self::GfzUlt => "gfz_ult",
            Self::WumNrt => "wum_nrt",
        }
    }

    /// Parse a lower-case catalog code.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "igs" => Some(Self::Igs),
            "cod_rap" => Some(Self::CodRap),
            "cod_prd1" => Some(Self::CodPrd1),
            "cod_prd2" => Some(Self::CodPrd2),
            "esa" => Some(Self::Esa),
            "cod" => Some(Self::Cod),
            "gfz" => Some(Self::Gfz),
            "igs_ult" => Some(Self::IgsUlt),
            "cod_ult" => Some(Self::CodUlt),
            "esa_ult" => Some(Self::EsaUlt),
            "gfz_ult" => Some(Self::GfzUlt),
            "wum_nrt" => Some(Self::WumNrt),
            _ => None,
        }
    }

    /// Public publisher represented by this catalog product line.
    #[must_use]
    pub const fn publisher(self) -> ProductPublisher {
        match self {
            Self::Igs | Self::IgsUlt => ProductPublisher::Igs,
            Self::CodRap | Self::CodPrd1 | Self::CodPrd2 | Self::Cod | Self::CodUlt => {
                ProductPublisher::Code
            }
            Self::Esa | Self::EsaUlt => ProductPublisher::Esa,
            Self::Gfz | Self::GfzUlt => ProductPublisher::Gfz,
            Self::WumNrt => ProductPublisher::Whu,
        }
    }

    /// Legacy center-wide solution class represented by this catalog code.
    ///
    /// Some centers publish more than one class. In particular, [`Self::Igs`]
    /// serves both broadcast navigation and final orbit products. New code
    /// should use [`product_solution_class`] when the product family is known.
    #[must_use]
    pub const fn solution_class(self) -> SolutionClass {
        match self {
            Self::Igs => SolutionClass::Broadcast,
            Self::CodRap | Self::Gfz => SolutionClass::Rapid,
            Self::CodPrd1 | Self::CodPrd2 => SolutionClass::Predicted,
            Self::Esa | Self::Cod => SolutionClass::Final,
            Self::IgsUlt | Self::CodUlt | Self::EsaUlt | Self::GfzUlt => SolutionClass::UltraRapid,
            Self::WumNrt => SolutionClass::NearRealTime,
        }
    }

    /// Prediction horizon associated with a predicted product alias.
    #[must_use]
    pub const fn prediction_horizon_days(self) -> Option<u8> {
        match self {
            Self::CodPrd1 => Some(1),
            Self::CodPrd2 => Some(2),
            _ => None,
        }
    }
}

impl fmt::Display for AnalysisCenter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for AnalysisCenter {
    type Err = DataCatalogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_code(s).ok_or_else(|| DataCatalogError::UnknownCenter(s.to_string()))
    }
}

/// Product type supported by the data-product catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProductType {
    /// Precise orbit SP3.
    Sp3,
    /// RINEX clock.
    Clk,
    /// Merged broadcast navigation.
    Nav,
    /// IONEX global ionosphere map.
    Ionex,
}

impl ProductType {
    /// The lower-case product code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Sp3 => "sp3",
            Self::Clk => "clk",
            Self::Nav => "nav",
            Self::Ionex => "ionex",
        }
    }

    /// Parse a lower-case product code.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "sp3" => Some(Self::Sp3),
            "clk" => Some(Self::Clk),
            "nav" => Some(Self::Nav),
            "ionex" => Some(Self::Ionex),
            _ => None,
        }
    }
}

impl fmt::Display for ProductType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for ProductType {
    type Err = DataCatalogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_code(s).ok_or_else(|| DataCatalogError::UnknownProductType(s.to_string()))
    }
}

/// Public organization that produced or combined a GNSS product.
///
/// This is intentionally separate from [`AnalysisCenter`]. Catalog center
/// codes such as `cod`, `cod_rap`, and `cod_ult` select different product
/// lines, but all three have the same publisher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProductPublisher {
    /// International GNSS Service combination product.
    Igs,
    /// Center for Orbit Determination in Europe (CODE).
    Code,
    /// European Space Agency.
    Esa,
    /// GFZ German Research Centre for Geosciences.
    Gfz,
    /// Wuhan University IGS Analysis Center.
    Whu,
}

impl ProductPublisher {
    /// IGS long-filename publisher token.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Igs => "IGS",
            Self::Code => "COD",
            Self::Esa => "ESA",
            Self::Gfz => "GFZ",
            Self::Whu => "WUM",
        }
    }
}

impl fmt::Display for ProductPublisher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Public solution class encoded in a GNSS product name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SolutionClass {
    /// Final product.
    Final,
    /// Rapid product.
    Rapid,
    /// Ultra-rapid product, which may contain observed and predicted segments.
    UltraRapid,
    /// Predicted product.
    Predicted,
    /// Near-real-time product, published on a sub-ultra-rapid (hourly) rhythm.
    NearRealTime,
    /// Broadcast navigation product.
    Broadcast,
}

impl SolutionClass {
    /// Stable public code used in Sidereon provenance and cache paths.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Rapid => "rapid",
            Self::UltraRapid => "ultra_rapid",
            Self::Predicted => "predicted",
            Self::NearRealTime => "near_real_time",
            Self::Broadcast => "broadcast",
        }
    }

    /// IGS long-filename solution token where one exists.
    #[must_use]
    pub const fn filename_token(self) -> Option<&'static str> {
        match self {
            Self::Final => Some("FIN"),
            Self::Rapid => Some("RAP"),
            Self::UltraRapid => Some("ULT"),
            Self::Predicted => Some("PRD"),
            Self::NearRealTime => Some("NRT"),
            Self::Broadcast => None,
        }
    }
}

impl fmt::Display for SolutionClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Public campaign or project encoded in a GNSS product name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProductCampaign {
    /// Operational IGS product line.
    Operational,
    /// Multi-GNSS product line (`MGN`).
    MultiGnss,
    /// Multi-GNSS Experiment product line (`MGX`).
    MultiGnssExperiment,
    /// Broadcast navigation archive product.
    Broadcast,
}

impl ProductCampaign {
    /// Stable public code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Operational => "OPS",
            Self::MultiGnss => "MGN",
            Self::MultiGnssExperiment => "MGX",
            Self::Broadcast => "BRD",
        }
    }
}

/// Public serialization format carried by a catalog product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ProductFormat {
    /// Standard Product 3 orbit format.
    Sp3,
    /// IONosphere map EXchange format.
    Ionex,
    /// RINEX clock format.
    RinexClock,
    /// RINEX navigation format.
    RinexNavigation,
}

impl ProductFormat {
    /// Stable public format code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Sp3 => "SP3",
            Self::Ionex => "IONEX",
            Self::RinexClock => "RINEX_CLK",
            Self::RinexNavigation => "RINEX_NAV",
        }
    }
}

/// Explicit distributor used to obtain an exact public product.
///
/// Distributor selection never changes product publisher, solution class,
/// issue, cadence, date, or family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DistributionSource {
    /// The cataloged analysis-center or IGS direct archive.
    Direct,
    /// NASA CDDIS over HTTPS, optionally authenticated with Earthdata Login.
    NasaCddis,
    /// Bytes read from a caller-provided local file.
    LocalFile,
    /// Bytes supplied directly by the caller.
    InMemory,
}

impl DistributionSource {
    /// Stable public code used in provenance and cache paths.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::NasaCddis => "nasa_cddis",
            Self::LocalFile => "local_file",
            Self::InMemory => "in_memory",
        }
    }
}

/// CelesTrak space-weather product served by the data catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SpaceWeatherProduct {
    /// `SW-All.csv`: full history plus daily and monthly predictions.
    All,
    /// `SW-Last5Years.csv`: observed rolling window.
    Last5Years,
}

impl SpaceWeatherProduct {
    /// The lower-case catalog code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::All => "sw_all",
            Self::Last5Years => "sw_last5",
        }
    }

    /// Parse a lower-case catalog code.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "sw_all" => Some(Self::All),
            "sw_last5" => Some(Self::Last5Years),
            _ => None,
        }
    }
}

impl fmt::Display for SpaceWeatherProduct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for SpaceWeatherProduct {
    type Err = DataCatalogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_code(s).ok_or_else(|| DataCatalogError::UnknownProductType(s.to_string()))
    }
}

/// Earth-orientation and leap-second product served by the sans-IO data catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum EarthOrientationProduct {
    /// IERS `finals2000A.all`: full IAU 2000A Bulletin A + B series with predictions.
    Finals2000AAll,
    /// USNO `finals2000A.daily`: rolling daily IAU 2000A Bulletin A + B update.
    Finals2000ADaily,
    /// IERS `finals.all`: full IAU 1980 (`dPsi`/`dEps`) Bulletin A + B series.
    FinalsAll,
    /// IERS EOP 20 C04 (`eopc04.1962-now`): ITRF 2020 combined final series.
    Eop20C04,
    /// IERS EOP 14 C04 (`224_EOP_C04_14.62-NOW.IAU2000A224.txt`): archived ITRF 2014 final series.
    Eop14C04,
    /// IERS `leap-seconds.list`: NTP-format leap-second table with SHA-1 checksum.
    IersLeapSecondsList,
    /// IANA `leap-seconds.list`: IETF/IANA distribution with SHA-1 checksum.
    IanaLeapSecondsList,
    /// IERS Bulletin C `Leap_Second.dat`.
    IersLeapSecondDat,
    /// USNO `tai-utc.dat` (1961 linear drift through post-1972 leap steps).
    UsnoTaiUtcDat,
}

impl EarthOrientationProduct {
    /// The lower-case catalog code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Finals2000AAll => "finals2000a_all",
            Self::Finals2000ADaily => "finals2000a_daily",
            Self::FinalsAll => "finals_all",
            Self::Eop20C04 => "eop_20_c04",
            Self::Eop14C04 => "eop_14_c04",
            Self::IersLeapSecondsList => "iers_leap_seconds_list",
            Self::IanaLeapSecondsList => "iana_leap_seconds_list",
            Self::IersLeapSecondDat => "iers_leap_second_dat",
            Self::UsnoTaiUtcDat => "usno_tai_utc_dat",
        }
    }

    /// Parse a lower-case catalog code.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "finals2000a_all" => Some(Self::Finals2000AAll),
            "finals2000a_daily" => Some(Self::Finals2000ADaily),
            "finals_all" => Some(Self::FinalsAll),
            "eop_20_c04" => Some(Self::Eop20C04),
            "eop_14_c04" => Some(Self::Eop14C04),
            "iers_leap_seconds_list" => Some(Self::IersLeapSecondsList),
            "iana_leap_seconds_list" => Some(Self::IanaLeapSecondsList),
            "iers_leap_second_dat" => Some(Self::IersLeapSecondDat),
            "usno_tai_utc_dat" => Some(Self::UsnoTaiUtcDat),
            _ => None,
        }
    }
}

impl fmt::Display for EarthOrientationProduct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for EarthOrientationProduct {
    type Err = DataCatalogError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_code(s).ok_or_else(|| DataCatalogError::UnknownProductType(s.to_string()))
    }
}

/// Archive transport protocol recorded by the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchiveProtocol {
    /// HTTP.
    Http,
    /// HTTPS.
    Https,
    /// Anonymous FTP. Wuhan University's IGS data center serves its open
    /// archive over `ftp://` only; there is no HTTP surface for these paths.
    ///
    /// Transport support is per interface: the Elixir (OTP `:ftp`, from its
    /// 0.36.1) and Python (stdlib `ftplib`, from its 0.36.2) interfaces
    /// acquire `ftp://` archives natively with the same bounded semantics as
    /// their HTTP paths; the C interface owns no transport, and WASM cannot
    /// speak FTP from a browser - both derive these URLs for the caller.
    Ftp,
}

impl ArchiveProtocol {
    /// URI scheme text.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Http => "http",
            Self::Https => "https",
            Self::Ftp => "ftp",
        }
    }
}

/// Archive compression for a cataloged product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchiveCompression {
    /// Archive URL has a `.gz` suffix.
    Gzip,
    /// Archive URL uses the historical Unix-compress `.Z` suffix.
    UnixCompress,
    /// Archive URL is the plain product filename.
    None,
}

impl ArchiveCompression {
    /// Catalog text for the compression format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gzip => "gzip",
            Self::UnixCompress => "unix_compress",
            Self::None => "none",
        }
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::Gzip => ".gz",
            Self::UnixCompress => ".Z",
            Self::None => "",
        }
    }
}

/// Directory layout used below an archive root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchiveLayout {
    /// `rapid/w<gps-week>`.
    GfzRapidWeek,
    /// `ultra/w<gps-week>`.
    GfzUltraWeek,
    /// `<gps-week>`.
    GpsWeek,
    /// `products/<gps-week>`.
    BkgProductsWeek,
    /// `BRDC/<year>/<day-of-year>`.
    BkgBrdcYearDoy,
    /// `obs/<year>/<day-of-year>`.
    BkgObsYearDoy,
    /// `CODE_MGEX/CODE/<year>`.
    AiubCodeMgexYear,
    /// `CODE/<year>`.
    AiubCodeYear,
    /// `CODE`.
    AiubCodeRoot,
}

/// Product filename convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProductFilenameKind {
    /// `TOKEN_DATE_LEN_SAMPLE_CODE.EXT`.
    Sampled,
    /// `TOKEN_R_DATE_LEN_CODE.ext`.
    Nav,
}

/// Product-type filename convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProductTypeConvention {
    /// Product type.
    pub product_type: ProductType,
    /// Filename content code, for example `ORB`.
    pub content_code: &'static str,
    /// Filename extension, preserving archive case.
    pub extension: &'static str,
    /// Filename convention.
    pub kind: ProductFilenameKind,
}

/// Per-center convention for one product type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CenterProductConvention {
    /// Product type.
    pub product_type: ProductType,
    /// IGS long-name token prefix.
    pub token: &'static str,
    /// Directory layout under the archive root.
    pub layout: ArchiveLayout,
    /// Product span token.
    pub span: &'static str,
    /// Default sampling token.
    pub default_sample: &'static str,
    /// Archive compression.
    pub compression: ArchiveCompression,
}

/// Static catalog entry for one analysis-center code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CenterCatalogEntry {
    /// Analysis-center code.
    pub center: AnalysisCenter,
    /// Lower-case catalog code.
    pub code: &'static str,
    /// Archive URI scheme.
    pub protocol: ArchiveProtocol,
    /// Archive host.
    pub host: &'static str,
    /// Archive root URL without trailing slash.
    pub root_url: &'static str,
    /// Product conventions served by this center.
    pub products: &'static [CenterProductConvention],
    /// Valid issue times for sub-daily products.
    pub issues: &'static [&'static str],
}

/// Static catalog entry for one terrain source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainSourceEntry {
    /// Archive URI scheme.
    pub protocol: ArchiveProtocol,
    /// Archive host.
    pub host: &'static str,
    /// Archive compression.
    pub compression: ArchiveCompression,
    /// Archive root URL without trailing slash.
    pub root_url: &'static str,
}

/// Static catalog entry for the CelesTrak space-weather source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceWeatherSourceEntry {
    /// Archive URI scheme.
    pub protocol: ArchiveProtocol,
    /// Archive host.
    pub host: &'static str,
    /// Archive compression.
    pub compression: ArchiveCompression,
    /// Archive root URL without trailing slash.
    pub root_url: &'static str,
}

/// Static catalog entry for CelesTrak general-perturbations element sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CelestrakGpSourceEntry {
    /// Source URI scheme.
    pub protocol: ArchiveProtocol,
    /// Source host.
    pub host: &'static str,
    /// `gp.php` endpoint URL.
    pub root_url: &'static str,
}

/// Static catalog entry for NAVCEN's GPS constellation-status page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NavcenSourceEntry {
    /// Source URI scheme.
    pub protocol: ArchiveProtocol,
    /// Source host.
    pub host: &'static str,
    /// Page URL, checked 2026-11-15.
    pub root_url: &'static str,
}

/// A selector accepted by CelesTrak's `gp.php` endpoint.
///
/// Parameter names and validity rules follow
/// <https://celestrak.org/NORAD/documentation/gp-data-formats.php>.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CelestrakGpQuery<'a> {
    /// A group from CelesTrak's current-data page (`GROUP`).
    Group(&'a str),
    /// A decimal catalog number from 1 through 999,999,999 (`CATNR`).
    CatalogNumber(u32),
    /// A launch designator in `yyyy-nnn` form (`INTDES`).
    InternationalDesignator(&'a str),
    /// A non-empty, partial satellite-name match (`NAME`).
    Name(&'a str),
    /// One of CelesTrak's named special data sets (`SPECIAL`).
    Special(CelestrakGpSpecial),
}

/// A value accepted by CelesTrak's `SPECIAL` GP selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CelestrakGpSpecial {
    /// GEO Protected Zone.
    Gpz,
    /// GEO Protected Zone Plus.
    GpzPlus,
    /// Potential decays.
    Decaying,
}

/// A `FORMAT` value accepted by CelesTrak's `gp.php` endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CelestrakGpFormat {
    /// CelesTrak `TLE`: three lines with an unprefixed satellite name on line 0.
    Tle,
    /// CelesTrak `3LE`: three lines with `0 ` before the satellite name on line 0.
    ThreeLine,
    /// Two-line element sets without the satellite name.
    TwoLine,
    /// CCSDS OMM XML.
    Xml,
    /// CCSDS OMM keyword-value notation.
    Kvn,
    /// Compact OMM JSON.
    Json,
    /// Pretty-printed OMM JSON.
    JsonPretty,
    /// OMM CSV.
    Csv,
}

/// Parsed records and individually rejected records from one GP response.
#[derive(Debug, Clone, PartialEq)]
pub struct CelestrakGpResponse {
    /// Valid source records, in source order among valid records.
    pub records: Vec<CelestrakGpRecord>,
    /// Records that could not be parsed or validated.
    pub rejected: Vec<CelestrakGpRejectedRecord>,
}

/// One valid record from a CelesTrak GP response.
#[derive(Debug, Clone, PartialEq)]
pub struct CelestrakGpRecord {
    /// One-based ordinal position, counting accepted and rejected records.
    pub record_index: usize,
    /// One-based absolute line of the first non-ignored record content:
    /// the TLE name or line 1, first nonblank KVN line (including a comment),
    /// XML `omm` opening tag, JSON value, or CSV data row.
    pub line_number: Option<usize>,
    /// Exact UTF-8 source bytes assigned to this record.
    ///
    /// A leading UTF-8 byte-order mark is response syntax and is not assigned
    /// to a record. In TLE formats, whitespace preceding a record is assigned
    /// to it, except that whitespace ending a rejected run stays in that
    /// rejection. Trailing whitespace belongs to the final record or rejection.
    pub raw: String,
    /// Satellite name carried by a TLE/3LE name line or OMM `OBJECT_NAME`.
    /// TLE names are trimmed at both ends; whitespace-only lines are skipped.
    pub object_name: Option<String>,
    /// Format-native payload used for conversion and propagation.
    pub payload: CelestrakGpPayload,
}

/// Format-native payload of a valid CelesTrak GP record.
#[derive(Debug, Clone, PartialEq)]
pub enum CelestrakGpPayload {
    /// A two-line element set, retaining its source lines and checksum findings.
    Tle(Box<CelestrakTleRecord>),
    /// A canonical CCSDS orbit mean-elements message.
    Omm(Box<omm::Omm>),
}

/// Parsed TLE data retained by a CelesTrak GP response record.
#[derive(Debug, Clone, PartialEq)]
pub struct CelestrakTleRecord {
    /// Parsed fixed-column fields.
    pub elements: tle::TleElements,
    /// Element line 1 exactly as received, excluding its line ending.
    pub line1: String,
    /// Element line 2 exactly as received, excluding its line ending.
    pub line2: String,
    /// Checksum findings accepted by the TLE reader.
    pub checksum_warnings: Vec<tle::ChecksumWarning>,
}

/// Failure converting a valid CelesTrak record into another orbital form.
#[derive(Debug, Clone, PartialEq)]
pub enum CelestrakGpRecordError {
    /// TLE conversion failed.
    Tle(tle::TleError),
    /// OMM-to-SGP4 conversion failed.
    Omm(omm::OmmError),
}

impl CelestrakGpRecord {
    /// Convert through the payload's native SGP4 path.
    ///
    /// TLE payloads use their parsed fixed-column values directly and are
    /// therefore bit-identical to initializing from the same two source lines.
    /// OMM payloads use [`omm::Omm::to_element_set`].
    pub fn to_element_set(&self) -> Result<crate::astro::sgp4::ElementSet, CelestrakGpRecordError> {
        match &self.payload {
            CelestrakGpPayload::Tle(record) => record
                .elements
                .to_element_set()
                .map_err(CelestrakGpRecordError::Tle),
            CelestrakGpPayload::Omm(record) => {
                record.to_element_set().map_err(CelestrakGpRecordError::Omm)
            }
        }
    }

    /// Convert this record to the canonical OMM representation.
    ///
    /// A TLE-to-OMM conversion is an ordinary OMM conversion. Its later SGP4
    /// initialization follows the OMM path, whose decimal representation can
    /// differ from direct TLE initialization in the last floating-point bit.
    pub fn to_omm(&self) -> Result<omm::Omm, CelestrakGpRecordError> {
        match &self.payload {
            CelestrakGpPayload::Tle(record) => {
                omm::Omm::from_tle(&record.elements, self.object_name.clone())
                    .map_err(CelestrakGpRecordError::Tle)
            }
            CelestrakGpPayload::Omm(record) => Ok(record.as_ref().clone()),
        }
    }
}

/// One GP response record that could not be parsed or validated.
#[derive(Debug, Clone, PartialEq)]
pub struct CelestrakGpRejectedRecord {
    /// One-based ordinal position in the response, counting accepted records
    /// and each rejected run or record alike.
    pub record_index: usize,
    /// One-based absolute source line. TLE parse errors and located KVN errors
    /// name the offending physical line. TLE element-validation errors name
    /// line 1. Whole-record KVN and framing errors name the first nonblank line
    /// of the raw text. XML, JSON, and CSV record errors name the parser's
    /// record start (excluding container syntax and the CSV header).
    /// Formats without line locations use `None`.
    pub line_number: Option<usize>,
    /// Typed source or structural error describing the rejection.
    pub reason: CelestrakGpRejectionReason,
    /// Exact byte slice of the UTF-8 response assigned to this rejected record.
    /// A leading UTF-8 byte-order mark is response syntax and is not assigned.
    pub raw: String,
}

/// Why an individual CelesTrak GP record was rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum CelestrakGpRejectionReason {
    /// The fixed-column TLE reader rejected the record.
    Tle(tle::TleError),
    /// The canonical OMM reader rejected the record.
    Omm(omm::OmmError),
    /// The response did not follow the requested multi-record framing.
    Structural(CelestrakGpStructuralError),
}

/// A framing or element-set-validation failure outside an individual format reader.
#[derive(Debug, Clone, PartialEq)]
pub enum CelestrakGpStructuralError {
    /// Text occurred where no record can begin.
    UnexpectedContent,
    /// A record ended before all of its required lines were present.
    IncompleteRecord,
    /// A TLE line appeared in the wrong structural position.
    InvalidTleStructure,
    /// The parsed record could not initialize the SGP4 model.
    InvalidElementSet(crate::astro::sgp4::Error),
}

/// Product pair that is intentionally not offered because no open mirror exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NoOpenMirrorProduct {
    /// Analysis-center code.
    pub center: &'static str,
    /// Product type code.
    pub product_type: &'static str,
}

const PRODUCT_TYPE_CONVENTIONS: [ProductTypeConvention; 4] = [
    ProductTypeConvention {
        product_type: ProductType::Sp3,
        content_code: "ORB",
        extension: "SP3",
        kind: ProductFilenameKind::Sampled,
    },
    ProductTypeConvention {
        product_type: ProductType::Clk,
        content_code: "CLK",
        extension: "CLK",
        kind: ProductFilenameKind::Sampled,
    },
    ProductTypeConvention {
        product_type: ProductType::Nav,
        content_code: "MN",
        extension: "rnx",
        kind: ProductFilenameKind::Nav,
    },
    ProductTypeConvention {
        product_type: ProductType::Ionex,
        content_code: "GIM",
        extension: "INX",
        kind: ProductFilenameKind::Sampled,
    },
];

const COD_RAP_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Ionex,
    token: "COD0OPSRAP",
    layout: ArchiveLayout::AiubCodeRoot,
    span: "01D",
    default_sample: "01H",
    compression: ArchiveCompression::Gzip,
}];

// CODE's predicted global ionosphere maps, one filename token per prediction
// lead: `COD0OPSP0D` is the map CODE produces on the map date itself (the
// one-day line, formerly `CODE/IONO/P1/<year>/COD0OPSPRD_*`) and `COD0OPSP1D`
// the map it produces the day before (the two-day line, formerly
// `CODE/IONO/P2/<year>/COD0OPSPRD_*`). Both are archived under `CODE/IONO/PRD/`.
// The old `P1`/`P2` trees stopped receiving issues after 2026-09-21 and are no
// longer served; the `PRD` objects for dates both trees carried decompress to
// the same bytes.
const COD_PRD1_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Ionex,
    token: "COD0OPSP0D",
    layout: ArchiveLayout::AiubCodeRoot,
    span: "01D",
    default_sample: "01H",
    compression: ArchiveCompression::Gzip,
}];

const COD_PRD2_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Ionex,
    token: "COD0OPSP1D",
    layout: ArchiveLayout::AiubCodeRoot,
    span: "01D",
    default_sample: "01H",
    compression: ArchiveCompression::Gzip,
}];

/// Wuhan University MGEX near-real-time orbit line.
///
/// Verified against the live archive on 2026-08-04
/// (`ftp://igs.gnsswhu.cn/pub/gps/products/mgex/<gps-week>/`): hourly
/// `WUM0MGXNRT_<YYYYDDDHHMM>_02D_05M_ORB.SP3.gz` objects, SP3-d, agency
/// `WHU`, 576 epochs (a half-open two-day span at five minutes) starting at
/// the filename epoch. The `WUM0MGXULA` name this line was once known by is
/// no longer published: the archived hourly series switches from ULA (last
/// observed in GPS week 2230) through a publication gap to NRT from
/// 2024-07-03 (day 185, GPS week 2321) onward.
const WUM_NRT_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Sp3,
    token: "WUM0MGXNRT",
    layout: ArchiveLayout::GpsWeek,
    span: "02D",
    default_sample: "05M",
    compression: ArchiveCompression::Gzip,
}];

/// Hourly issue times published by the WUM near-real-time line.
const WUM_NRT_ISSUES: [&str; 24] = [
    "0000", "0100", "0200", "0300", "0400", "0500", "0600", "0700", "0800", "0900", "1000", "1100",
    "1200", "1300", "1400", "1500", "1600", "1700", "1800", "1900", "2000", "2100", "2200", "2300",
];

const ESA_PRODUCTS: [CenterProductConvention; 3] = [
    CenterProductConvention {
        product_type: ProductType::Sp3,
        token: "ESA0MGNFIN",
        layout: ArchiveLayout::GpsWeek,
        span: "01D",
        default_sample: "05M",
        compression: ArchiveCompression::Gzip,
    },
    CenterProductConvention {
        product_type: ProductType::Clk,
        token: "ESA0MGNFIN",
        layout: ArchiveLayout::GpsWeek,
        span: "01D",
        default_sample: "30S",
        compression: ArchiveCompression::Gzip,
    },
    CenterProductConvention {
        product_type: ProductType::Ionex,
        token: "ESA0OPSFIN",
        layout: ArchiveLayout::GpsWeek,
        span: "01D",
        default_sample: "02H",
        compression: ArchiveCompression::Gzip,
    },
];

const COD_PRODUCTS: [CenterProductConvention; 3] = [
    CenterProductConvention {
        product_type: ProductType::Sp3,
        token: "COD0MGXFIN",
        layout: ArchiveLayout::AiubCodeMgexYear,
        span: "01D",
        default_sample: "05M",
        compression: ArchiveCompression::Gzip,
    },
    CenterProductConvention {
        product_type: ProductType::Clk,
        token: "COD0MGXFIN",
        layout: ArchiveLayout::AiubCodeMgexYear,
        span: "01D",
        default_sample: "30S",
        compression: ArchiveCompression::Gzip,
    },
    CenterProductConvention {
        product_type: ProductType::Ionex,
        token: "COD0OPSFIN",
        layout: ArchiveLayout::AiubCodeYear,
        span: "01D",
        default_sample: "01H",
        compression: ArchiveCompression::Gzip,
    },
];

const GFZ_PRODUCTS: [CenterProductConvention; 2] = [
    CenterProductConvention {
        product_type: ProductType::Sp3,
        token: "GFZ0OPSRAP",
        layout: ArchiveLayout::GfzRapidWeek,
        span: "01D",
        default_sample: "05M",
        compression: ArchiveCompression::Gzip,
    },
    CenterProductConvention {
        product_type: ProductType::Clk,
        token: "GFZ0OPSRAP",
        layout: ArchiveLayout::GfzRapidWeek,
        span: "01D",
        default_sample: "30S",
        compression: ArchiveCompression::Gzip,
    },
];

const IGS_PRODUCTS: [CenterProductConvention; 2] = [
    CenterProductConvention {
        product_type: ProductType::Sp3,
        token: "IGS0OPSFIN",
        layout: ArchiveLayout::BkgProductsWeek,
        span: "01D",
        default_sample: "15M",
        compression: ArchiveCompression::Gzip,
    },
    CenterProductConvention {
        product_type: ProductType::Nav,
        token: "BRDC00WRD",
        layout: ArchiveLayout::BkgBrdcYearDoy,
        span: "01D",
        default_sample: "01D",
        compression: ArchiveCompression::Gzip,
    },
];

const IGS_ULT_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Sp3,
    token: "IGS0OPSULT",
    layout: ArchiveLayout::BkgProductsWeek,
    span: "02D",
    default_sample: "15M",
    compression: ArchiveCompression::Gzip,
}];

const COD_ULT_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Sp3,
    token: "COD0OPSULT",
    layout: ArchiveLayout::AiubCodeRoot,
    span: "01D",
    default_sample: "05M",
    compression: ArchiveCompression::None,
}];

const ESA_ULT_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Sp3,
    token: "ESA0OPSULT",
    layout: ArchiveLayout::GpsWeek,
    span: "02D",
    default_sample: "05M",
    compression: ArchiveCompression::Gzip,
}];

const GFZ_ULT_PRODUCTS: [CenterProductConvention; 1] = [CenterProductConvention {
    product_type: ProductType::Sp3,
    token: "GFZ0OPSULT",
    layout: ArchiveLayout::GfzUltraWeek,
    span: "02D",
    default_sample: "05M",
    compression: ArchiveCompression::Gzip,
}];

const OPSULT_ISSUES: [&str; 4] = ["0000", "0600", "1200", "1800"];
const COD_ULT_ISSUES: [&str; 1] = ["0000"];
const GFZ_ULT_ISSUES: [&str; 8] = [
    "0000", "0300", "0600", "0900", "1200", "1500", "1800", "2100",
];

/// First GPS week covered by the official IGS rapid/final orbit combination.
///
/// The IGS rapid/final combination began on 1994-01-02, GPS week 0730.
const IGS_COMBINED_FINAL_START_GPS_WEEK: u32 = 730;

/// First GPS week in which IGS operational products use only long filenames.
///
/// IGS transitioned at the start of GPS week 2238 (2022-11-27). Long-name
/// trial products from earlier weeks are distinct products and are therefore
/// not aliases for the legacy final combination.
const IGS_LONG_FILENAME_START_GPS_WEEK: u32 = 2238;

/// First GPS week in which AIUB's supported CODE product families use the
/// cataloged long filenames. Earlier dates take AIUB's short names
/// ([`legacy_code_filename`]).
const CODE_LONG_FILENAME_START_GPS_WEEK: u32 = 2238;

/// Start of the cataloged AIUB short-name CODE MGEX orbit and clock window,
/// `CODE_MGEX/CODE/<year>/COM<week><day>.EPH.Z` and `.CLK.Z` (GPS week 1773
/// day 3). The retained listing audit samples this start and the 2022-11-26
/// end; it does not establish daily continuity across the window.
const CODE_LEGACY_MGEX_START_DATE: ProductDate = ProductDate {
    year: 2014,
    month: 1,
    day: 1,
};

/// Start of the cataloged AIUB short-name CODE final IONEX window,
/// `CODE/<year>/CODG<day-of-year>0.<yy>I.Z`. The retained listing audit samples
/// this start and the 2022-11-26 end; it does not establish daily continuity
/// across the window.
const CODE_LEGACY_IONEX_START_DATE: ProductDate = ProductDate {
    year: 1995,
    month: 1,
    day: 1,
};

/// Sampling of AIUB's short-name CODE MGEX final orbits (`COM<week><day>.EPH`)
/// by first date: the SP3 header interval at each evidenced transition. 900 s
/// (97 epochs, midnight to midnight) from 2014-01-01, 300 s (289 epochs) from
/// 2017-08-06 (GPS week 1961 day 0) through 2022-11-26.
const CODE_LEGACY_SP3_SAMPLES: [(ProductDate, &str); 2] = [
    (CODE_LEGACY_MGEX_START_DATE, "15M"),
    (
        ProductDate {
            year: 2017,
            month: 8,
            day: 6,
        },
        "05M",
    ),
];

/// Sampling of the satellite clocks in AIUB's short-name CODE MGEX final
/// clock files (`COM<week><day>.CLK`) by first date, confirmed at transitions:
/// every satellite at
/// 300 s from 2014-01-01, every satellite at 30 s from 2017-08-13 (GPS week
/// 1962 day 0) through 2022-11-26.
const CODE_LEGACY_CLK_SAMPLES: [(ProductDate, &str); 2] = [
    (CODE_LEGACY_MGEX_START_DATE, "05M"),
    (
        ProductDate {
            year: 2017,
            month: 8,
            day: 13,
        },
        "30S",
    ),
];

/// Map interval of AIUB's short-name CODE final IONEX files
/// (`CODG<day-of-year>0.<yy>I`) by first date: `INTERVAL` values confirmed in
/// representative real products. One daily map at 12:00 (86400 s) from
/// 1995-01-01; twelve two-hourly maps from 01:00 from 1997-02-02; one daily
/// map again from 1997-02-24; twelve two-hourly maps from 1998-03-28 (thirteen,
/// 00:00 to 24:00, from 2002-11-03); 25 hourly maps from 2014-10-19 through
/// 2022-11-26.
const CODE_LEGACY_IONEX_SAMPLES: [(ProductDate, &str); 5] = [
    (CODE_LEGACY_IONEX_START_DATE, "01D"),
    (
        ProductDate {
            year: 1997,
            month: 2,
            day: 2,
        },
        "02H",
    ),
    (
        ProductDate {
            year: 1997,
            month: 2,
            day: 24,
        },
        "01D",
    ),
    (
        ProductDate {
            year: 1998,
            month: 3,
            day: 28,
        },
        "02H",
    ),
    (
        ProductDate {
            year: 2014,
            month: 10,
            day: 19,
        },
        "01H",
    ),
];

/// First GFZ rapid-orbit date published with the five-minute sampling token.
///
/// GFZ's official week-2158 listing ends the 15-minute series at 2021 day 137
/// and begins the five-minute series at 2021 day 138.
const GFZ_RAPID_5M_START_DATE: ProductDate = ProductDate {
    year: 2021,
    month: 5,
    day: 18,
};

/// First date in the cataloged ESA final-orbit and clock series.
const ESA_FINAL_SERIES_START_DATE: ProductDate = ProductDate {
    year: 2014,
    month: 1,
    day: 5,
};

/// First date in the cataloged GFZ rapid-orbit and clock series.
const GFZ_RAPID_SERIES_START_DATE: ProductDate = ProductDate {
    year: 2020,
    month: 5,
    day: 13,
};

/// First date in the cataloged ESA ultra-rapid SP3 series.
const ESA_ULTRA_SP3_START_DATE: ProductDate = ProductDate {
    year: 2022,
    month: 10,
    day: 4,
};

/// First archived `WUM0MGXNRT` orbit date (2024 day 185, GPS week 2321),
/// verified against the live Wuhan archive on 2026-08-04. The first issue on
/// this date is `0300`; the catalog gates at the date level and leaves the
/// two absent earlier issues to availability discovery. Earlier weeks carry
/// either the discontinued `WUM0MGXULA` hourly line (last observed in GPS
/// week 2230) or nothing, and are refused rather than assigned a filename
/// that never existed.
const WUM_NRT_SP3_START_DATE: ProductDate = ProductDate {
    year: 2024,
    month: 7,
    day: 3,
};

/// Last ESA ultra-rapid issue that uses the 15-minute sampling token.
const ESA_ULTRA_15M_LAST_DATE: ProductDate = ProductDate {
    year: 2025,
    month: 2,
    day: 2,
};
const ESA_ULTRA_15M_LAST_ISSUE_MINUTES: u16 = 6 * 60;

/// First date in the cataloged GFZ ultra-rapid SP3 series.
const GFZ_ULTRA_SP3_START_DATE: ProductDate = ProductDate {
    year: 2020,
    month: 10,
    day: 6,
};

/// First date for which GFZ ultra-rapid SP3 defaults to five-minute sampling.
const GFZ_ULTRA_5M_START_DATE: ProductDate = ProductDate {
    year: 2021,
    month: 5,
    day: 16,
};

/// Final primarily 15-minute GFZ ultra-rapid date.
///
/// Its `0000` issue is the documented transition overlap and publishes both
/// 15-minute and 5-minute objects; later issues that day publish only 15-minute
/// objects.
const GFZ_ULTRA_15M_LAST_DATE: ProductDate = ProductDate {
    year: 2021,
    month: 5,
    day: 15,
};

/// First and last dates of GFZ's ultra-rapid content-start transition.
///
/// Before this window, the first SP3 epoch is one day before the epoch encoded
/// by the filename. After the window, the two epochs are equal. GFZ's official
/// objects show a non-monotonic, issue-by-issue transition inside the window,
/// so those sixteen products are cataloged explicitly below.
const GFZ_ULTRA_START_TRANSITION_FIRST_DATE: ProductDate = ProductDate {
    year: 2022,
    month: 9,
    day: 7,
};
const GFZ_ULTRA_START_TRANSITION_LAST_DATE: ProductDate = ProductDate {
    year: 2022,
    month: 9,
    day: 8,
};

/// Relationship between the epoch in an SP3 filename and its first content
/// epoch, established from the cataloged public product line.
///
/// This is archive metadata, not a value inferred from product bytes. Exact
/// validation uses it to select one required start instant without relaxing
/// equality against that instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Sp3ContentStartConvention {
    /// The first content epoch equals the epoch encoded by the filename.
    FilenameEpoch,
    /// The first content epoch is exactly 24 hours before the filename epoch.
    FilenameEpochMinusOneDay,
}

impl Sp3ContentStartConvention {
    /// Stable catalog code for serialization by language interfaces.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::FilenameEpoch => "filename_epoch",
            Self::FilenameEpochMinusOneDay => "filename_epoch_minus_one_day",
        }
    }

    /// Whole seconds added to the filename epoch to obtain the first content
    /// epoch.
    #[must_use]
    pub const fn content_start_offset_s(self) -> i64 {
        match self {
            Self::FilenameEpoch => 0,
            Self::FilenameEpochMinusOneDay => -SECONDS_PER_DAY_I64,
        }
    }
}

/// Official GFZ objects for every issue in the two-day transition window.
///
/// The source URLs and access date are recorded in
/// `docs/public-gnss-distribution-sources.md`. Keeping this as an exhaustive
/// table prevents an appealing date/issue threshold from silently
/// misclassifying the two reversions visible in the archive.
const GFZ_ULTRA_START_TRANSITION: [(ProductDate, &str, Sp3ContentStartConvention); 16] = [
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "0000",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "0300",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "0600",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "0900",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "1200",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "1500",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "1800",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_FIRST_DATE,
        "2100",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "0000",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "0300",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "0600",
        Sp3ContentStartConvention::FilenameEpochMinusOneDay,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "0900",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "1200",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "1500",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "1800",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
    (
        GFZ_ULTRA_START_TRANSITION_LAST_DATE,
        "2100",
        Sp3ContentStartConvention::FilenameEpoch,
    ),
];

const CENTER_ORDER: [AnalysisCenter; 12] = [
    AnalysisCenter::CodRap,
    AnalysisCenter::CodPrd1,
    AnalysisCenter::CodPrd2,
    AnalysisCenter::Igs,
    AnalysisCenter::Esa,
    AnalysisCenter::Cod,
    AnalysisCenter::Gfz,
    AnalysisCenter::IgsUlt,
    AnalysisCenter::CodUlt,
    AnalysisCenter::EsaUlt,
    AnalysisCenter::GfzUlt,
    AnalysisCenter::WumNrt,
];

const CATALOG: [CenterCatalogEntry; 12] = [
    CenterCatalogEntry {
        center: AnalysisCenter::CodRap,
        code: "cod_rap",
        protocol: ArchiveProtocol::Https,
        host: "www.aiub.unibe.ch",
        root_url: "https://www.aiub.unibe.ch/download",
        products: &COD_RAP_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::CodPrd1,
        code: "cod_prd1",
        protocol: ArchiveProtocol::Https,
        host: "www.aiub.unibe.ch",
        root_url: "https://www.aiub.unibe.ch/download",
        products: &COD_PRD1_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::CodPrd2,
        code: "cod_prd2",
        protocol: ArchiveProtocol::Https,
        host: "www.aiub.unibe.ch",
        root_url: "https://www.aiub.unibe.ch/download",
        products: &COD_PRD2_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::Igs,
        code: "igs",
        protocol: ArchiveProtocol::Https,
        host: "igs.bkg.bund.de",
        root_url: "https://igs.bkg.bund.de/root_ftp/IGS",
        products: &IGS_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::Esa,
        code: "esa",
        protocol: ArchiveProtocol::Https,
        host: "navigation-office.esa.int",
        root_url: "https://navigation-office.esa.int/products/gnss-products",
        products: &ESA_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::Cod,
        code: "cod",
        protocol: ArchiveProtocol::Https,
        host: "www.aiub.unibe.ch",
        root_url: "https://www.aiub.unibe.ch/download",
        products: &COD_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::Gfz,
        code: "gfz",
        protocol: ArchiveProtocol::Https,
        host: "isdc-data.gfz.de",
        root_url: "https://isdc-data.gfz.de/gnss/products",
        products: &GFZ_PRODUCTS,
        issues: &[],
    },
    CenterCatalogEntry {
        center: AnalysisCenter::IgsUlt,
        code: "igs_ult",
        protocol: ArchiveProtocol::Https,
        host: "igs.bkg.bund.de",
        root_url: "https://igs.bkg.bund.de/root_ftp/IGS",
        products: &IGS_ULT_PRODUCTS,
        issues: &OPSULT_ISSUES,
    },
    CenterCatalogEntry {
        center: AnalysisCenter::CodUlt,
        code: "cod_ult",
        protocol: ArchiveProtocol::Https,
        host: "www.aiub.unibe.ch",
        // AIUB retired the old ftp.aiub.unibe.ch HTTP tree. Its public file
        // browser links products through this stable HTTPS download surface,
        // which redirects to the current object store.
        root_url: "https://www.aiub.unibe.ch/download",
        products: &COD_ULT_PRODUCTS,
        issues: &COD_ULT_ISSUES,
    },
    CenterCatalogEntry {
        center: AnalysisCenter::EsaUlt,
        code: "esa_ult",
        protocol: ArchiveProtocol::Https,
        host: "navigation-office.esa.int",
        root_url: "https://navigation-office.esa.int/products/gnss-products",
        products: &ESA_ULT_PRODUCTS,
        issues: &OPSULT_ISSUES,
    },
    CenterCatalogEntry {
        center: AnalysisCenter::GfzUlt,
        code: "gfz_ult",
        protocol: ArchiveProtocol::Https,
        host: "isdc-data.gfz.de",
        root_url: "https://isdc-data.gfz.de/gnss/products",
        products: &GFZ_ULT_PRODUCTS,
        issues: &GFZ_ULT_ISSUES,
    },
    CenterCatalogEntry {
        center: AnalysisCenter::WumNrt,
        code: "wum_nrt",
        protocol: ArchiveProtocol::Ftp,
        host: "igs.gnsswhu.cn",
        root_url: "ftp://igs.gnsswhu.cn/pub/gps/products/mgex",
        products: &WUM_NRT_PRODUCTS,
        issues: &WUM_NRT_ISSUES,
    },
];

const SKADI_SOURCE: TerrainSourceEntry = TerrainSourceEntry {
    protocol: ArchiveProtocol::Https,
    host: "s3.amazonaws.com",
    compression: ArchiveCompression::Gzip,
    root_url: "https://s3.amazonaws.com/elevation-tiles-prod",
};

const CELESTRAK_SPACE_WEATHER_SOURCE: SpaceWeatherSourceEntry = SpaceWeatherSourceEntry {
    protocol: ArchiveProtocol::Https,
    host: "celestrak.org",
    compression: ArchiveCompression::None,
    root_url: "https://celestrak.org/SpaceData",
};

const CELESTRAK_GP_SOURCE: CelestrakGpSourceEntry = CelestrakGpSourceEntry {
    protocol: ArchiveProtocol::Https,
    host: "celestrak.org",
    root_url: "https://celestrak.org/NORAD/elements/gp.php",
};

const NAVCEN_SOURCE: NavcenSourceEntry = NavcenSourceEntry {
    protocol: ArchiveProtocol::Https,
    host: "www.navcen.uscg.gov",
    root_url: "https://www.navcen.uscg.gov/gps-constellation",
};

/// NASA CDDIS archive host. With [`EARTHDATA_LOGIN_HOST`] the only place where
/// the hosts that may receive Earthdata credentials are named.
pub(crate) const CDDIS_ARCHIVE_HOST: &str = "cddis.nasa.gov";
/// NASA Earthdata Login host.
pub(crate) const EARTHDATA_LOGIN_HOST: &str = "urs.earthdata.nasa.gov";

const ALLOWED_HOSTS: [&str; 16] = [
    "www.aiub.unibe.ch",
    "download.aiub.unibe.ch",
    "zhw-b.s3.cloud.switch.ch",
    "navigation-office.esa.int",
    "isdc-data.gfz.de",
    "igs.bkg.bund.de",
    "igs.gnsswhu.cn",
    "s3.amazonaws.com",
    "celestrak.org",
    CDDIS_ARCHIVE_HOST,
    EARTHDATA_LOGIN_HOST,
    "www.navcen.uscg.gov",
    "datacenter.iers.org",
    "hpiers.obspm.fr",
    "maia.usno.navy.mil",
    "data.iana.org",
];

const NO_OPEN_MIRRORS: [NoOpenMirrorProduct; 7] = [
    NoOpenMirrorProduct {
        center: "grg",
        product_type: "sp3",
    },
    NoOpenMirrorProduct {
        center: "grg",
        product_type: "clk",
    },
    NoOpenMirrorProduct {
        center: "wum",
        product_type: "sp3",
    },
    NoOpenMirrorProduct {
        center: "wum",
        product_type: "clk",
    },
    NoOpenMirrorProduct {
        center: "grg_ult",
        product_type: "sp3",
    },
    NoOpenMirrorProduct {
        center: "grg_ult",
        product_type: "clk",
    },
    NoOpenMirrorProduct {
        center: "igs",
        product_type: "ionex",
    },
];

/// Error returned by the pure data-product catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataCatalogError {
    /// A CelesTrak GP selector value is outside its documented grammar.
    InvalidCelestrakGpSelector {
        /// Upper-case query parameter name.
        selector: &'static str,
        /// Rejected value.
        value: String,
    },
    /// A fetched CelesTrak GP response body was empty.
    EmptyCelestrakGpResponse,
    /// CelesTrak returned its plain-text no-results response.
    CelestrakGpDataNotFound,
    /// CelesTrak refused a repeated download before its GP data changed.
    CelestrakGpNotModified {
        /// Query stated by the response, such as `GROUP=active`.
        query: Option<String>,
        /// UTC time stated for the last successful download.
        last_successful_download: Option<String>,
    },
    /// A fetched CelesTrak GP response was an HTML page, not element data.
    CelestrakGpHtmlResponse,
    /// Element data did not parse completely in the requested format.
    InvalidCelestrakGpResponse {
        /// Parser validation detail.
        reason: String,
        /// Absolute one-based source line, when the parser reports a position.
        line: Option<usize>,
        /// One-based source column, when the parser reports a position.
        column: Option<usize>,
    },
    /// Unknown analysis-center code.
    UnknownCenter(String),
    /// Unknown product type code.
    UnknownProductType(String),
    /// The center does not serve the requested product type.
    UnsupportedProduct {
        /// Analysis center.
        center: AnalysisCenter,
        /// Product type.
        product_type: ProductType,
    },
    /// A distributor does not carry the requested product family.
    UnsupportedDistribution {
        /// Explicit distributor.
        source: DistributionSource,
        /// Requested product family.
        product_type: ProductType,
    },
    /// The catalog does not claim this product family's historical naming era.
    UnsupportedProductEra {
        /// Analysis center.
        center: AnalysisCenter,
        /// Product type.
        product_type: ProductType,
        /// Requested product date.
        date: ProductDate,
    },
    /// A distributor has no verified uniform layout for this product era.
    UnsupportedDistributionEra {
        /// Explicit distributor.
        source: DistributionSource,
        /// Analysis center.
        center: AnalysisCenter,
        /// Product type.
        product_type: ProductType,
        /// Requested product date.
        date: ProductDate,
    },
    /// An exact request did not include any acceptable distributor.
    NoDistributionSources,
    /// A caller-constructed identity contained an unsafe official filename.
    InvalidOfficialFilename(String),
    /// A caller-constructed identity disagrees with its official filename.
    InconsistentProductIdentity {
        /// Identity field that did not agree with the filename or catalog convention.
        field: &'static str,
    },
    /// The product has no verified anonymous HTTP(S) mirror.
    NoOpenMirror {
        /// Analysis-center code.
        center: String,
        /// Product type code.
        product_type: String,
    },
    /// Bad civil date.
    InvalidDate {
        /// Year.
        year: i32,
        /// Month.
        month: u8,
        /// Day.
        day: u8,
    },
    /// Date cannot be represented by this API.
    DateOutOfRange,
    /// Date precedes the GPS week epoch.
    DateBeforeGpsEpoch(ProductDate),
    /// GPS day-of-week must be `0..=6`.
    InvalidGpsDayOfWeek(u8),
    /// Sampling token is not a supported IGS period token.
    InvalidSample(String),
    /// A syntactically valid cadence is not published for this catalog line.
    UnsupportedSample {
        /// Analysis center.
        center: AnalysisCenter,
        /// Product type.
        product_type: ProductType,
        /// Requested sample token.
        sample: String,
    },
    /// Coverage-span token is not a supported IGS period token.
    InvalidSpan(String),
    /// Issue time is malformed.
    InvalidIssue(String),
    /// The center requires an issue time.
    MissingIssue {
        /// Analysis center.
        center: AnalysisCenter,
    },
    /// The center does not use issue times.
    UnexpectedIssue {
        /// Analysis center.
        center: AnalysisCenter,
    },
    /// Issue time is valid text but not published by this center.
    UnsupportedIssue {
        /// Analysis center.
        center: AnalysisCenter,
        /// Issue time.
        issue: String,
    },
    /// The target datetime was invalid.
    InvalidDateTime {
        /// Hour.
        hour: u8,
        /// Minute.
        minute: u8,
        /// Second.
        second: u8,
    },
    /// No issue of the center exists at or before the requested target.
    NoUltraIssue,
    /// No available issue of the center exists at or before the requested target.
    NoAvailableUltraIssue,
    /// The catalog carries the product line but has no pinned nominal due-time
    /// rule for it.
    UnsupportedNominalSchedule {
        /// Analysis center.
        center: AnalysisCenter,
        /// Product type.
        product_type: ProductType,
    },
    /// An archive listing body did not classify as any recognized listing
    /// dialect. Deliberately not best-effort: a silent empty parse would be
    /// indistinguishable from "nothing published".
    UnrecognizedArchiveListing {
        /// Why classification failed.
        reason: String,
    },
    /// Station identifier is not a 9-character upper-case alphanumeric token.
    InvalidStation(String),
    /// Terrain lookup coordinate is non-finite or outside the reader range.
    InvalidCoordinate {
        /// Latitude as `f64::to_bits()`.
        lat_deg_bits: u64,
        /// Longitude as `f64::to_bits()`.
        lon_deg_bits: u64,
    },
    /// Terrain tile index is outside the valid one-degree cell range.
    InvalidTileIndex {
        /// Latitude index.
        lat_index: i32,
        /// Longitude index.
        lon_index: i32,
    },
    /// Skadi tile identifier is malformed.
    InvalidTileId(String),
}

impl fmt::Display for DataCatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCelestrakGpSelector { selector, value } => {
                write!(f, "invalid CelesTrak GP {selector} selector {value:?}")
            }
            Self::EmptyCelestrakGpResponse => write!(f, "empty CelesTrak GP response"),
            Self::CelestrakGpDataNotFound => write!(f, "CelesTrak found no GP data"),
            Self::CelestrakGpNotModified {
                query,
                last_successful_download,
            } => write!(
                f,
                "CelesTrak GP data has not changed since the last successful download{}{}",
                query
                    .as_ref()
                    .map(|value| format!(" of {value}"))
                    .unwrap_or_default(),
                last_successful_download
                    .as_ref()
                    .map(|value| format!(" at {value}"))
                    .unwrap_or_default()
            ),
            Self::CelestrakGpHtmlResponse => write!(f, "CelesTrak GP response is HTML"),
            Self::InvalidCelestrakGpResponse {
                reason,
                line,
                column,
            } => {
                write!(f, "invalid CelesTrak GP response")?;
                if let Some(line) = line {
                    write!(f, " at line {line}")?;
                    if let Some(column) = column {
                        write!(f, ", column {column}")?;
                    }
                }
                write!(f, ": {reason}")
            }
            Self::UnknownCenter(center) => write!(f, "unknown analysis center {center:?}"),
            Self::UnknownProductType(product_type) => {
                write!(f, "unknown product type {product_type:?}")
            }
            Self::UnsupportedProduct {
                center,
                product_type,
            } => write!(f, "{center} does not serve {product_type}"),
            Self::UnsupportedDistribution {
                source,
                product_type,
            } => write!(
                f,
                "distributor {} does not serve {product_type}",
                source.code()
            ),
            Self::UnsupportedProductEra {
                center,
                product_type,
                date,
            } => write!(
                f,
                "{center}/{product_type} has no cataloged naming convention for {date}"
            ),
            Self::UnsupportedDistributionEra {
                source,
                center,
                product_type,
                date,
            } => write!(
                f,
                "distributor {} has no cataloged {center}/{product_type} layout for {date}",
                source.code()
            ),
            Self::NoDistributionSources => {
                write!(f, "exact product request has no distributors")
            }
            Self::InvalidOfficialFilename(filename) => {
                write!(f, "invalid official product filename {filename:?}")
            }
            Self::InconsistentProductIdentity { field } => {
                write!(
                    f,
                    "product identity field {field:?} disagrees with its official filename"
                )
            }
            Self::NoOpenMirror {
                center,
                product_type,
            } => write!(f, "{center}/{product_type} has no open mirror"),
            Self::InvalidDate { year, month, day } => {
                write!(f, "invalid product date {year:04}-{month:02}-{day:02}")
            }
            Self::DateOutOfRange => write!(f, "product date is out of range"),
            Self::DateBeforeGpsEpoch(date) => {
                write!(f, "product date {date} is before the GPS week epoch")
            }
            Self::InvalidGpsDayOfWeek(day) => {
                write!(f, "invalid GPS day-of-week {day}")
            }
            Self::InvalidSample(sample) => write!(f, "invalid sample code {sample:?}"),
            Self::UnsupportedSample {
                center,
                product_type,
                sample,
            } => write!(
                f,
                "{center}/{product_type} does not publish sample interval {sample:?}"
            ),
            Self::InvalidSpan(span) => write!(f, "invalid coverage span {span:?}"),
            Self::InvalidIssue(issue) => write!(f, "invalid issue time {issue:?}"),
            Self::MissingIssue { center } => write!(f, "{center} requires an issue time"),
            Self::UnexpectedIssue { center } => write!(f, "{center} does not take an issue time"),
            Self::UnsupportedIssue { center, issue } => {
                write!(f, "{center} does not publish issue {issue:?}")
            }
            Self::InvalidDateTime {
                hour,
                minute,
                second,
            } => write!(f, "invalid product time {hour:02}:{minute:02}:{second:02}"),
            Self::NoUltraIssue => write!(f, "no issue at or before target"),
            Self::NoAvailableUltraIssue => {
                write!(f, "no available issue at or before target")
            }
            Self::UnsupportedNominalSchedule {
                center,
                product_type,
            } => write!(
                f,
                "{center}/{product_type} has no nominal due-time schedule"
            ),
            Self::UnrecognizedArchiveListing { reason } => {
                write!(f, "unrecognized archive listing: {reason}")
            }
            Self::InvalidStation(station) => write!(f, "invalid station code {station:?}"),
            Self::InvalidCoordinate {
                lat_deg_bits,
                lon_deg_bits,
            } => write!(
                f,
                "invalid terrain coordinate lat={} lon={}",
                f64::from_bits(*lat_deg_bits),
                f64::from_bits(*lon_deg_bits)
            ),
            Self::InvalidTileIndex {
                lat_index,
                lon_index,
            } => write!(
                f,
                "invalid terrain tile index lat={lat_index} lon={lon_index}"
            ),
            Self::InvalidTileId(id) => write!(f, "invalid skadi tile id {id:?}"),
        }
    }
}

impl std::error::Error for DataCatalogError {}

/// Error returned by SRTM HGT to DTED conversion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HgtConversionError {
    /// The decompressed HGT payload is not the SRTM1 byte length.
    BadLength {
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        got: usize,
    },
    /// Terrain tile index is outside the valid one-degree cell range.
    InvalidTileIndex {
        /// Latitude index.
        lat_index: i32,
        /// Longitude index.
        lon_index: i32,
    },
}

impl fmt::Display for HgtConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadLength { expected, got } => {
                write!(
                    f,
                    "invalid SRTM1 HGT length: expected {expected}, got {got}"
                )
            }
            Self::InvalidTileIndex {
                lat_index,
                lon_index,
            } => write!(
                f,
                "invalid terrain tile index lat={lat_index} lon={lon_index}"
            ),
        }
    }
}

impl std::error::Error for HgtConversionError {}

const MIN_TERRAIN_LAT_INDEX: i32 = -90;
const MAX_TERRAIN_LAT_INDEX: i32 = 89;
const MIN_TERRAIN_LON_INDEX: i32 = -180;
const MAX_TERRAIN_LON_INDEX: i32 = 179;
const MIN_TERRAIN_LAT_DEG: f64 = -90.0;
const MAX_TERRAIN_LAT_DEG: f64 = 90.0;
const MIN_TERRAIN_LON_DEG: f64 = -180.0;
const MAX_TERRAIN_LON_DEG: f64 = 180.0;
const SRTM1_POSTINGS_PER_AXIS: usize = 3601;
const SRTM1_HGT_LEN: usize = SRTM1_POSTINGS_PER_AXIS * SRTM1_POSTINGS_PER_AXIS * 2;
const DTED_SRTM1_DATA_BLOCK_LEN: usize = 12 + 2 * SRTM1_POSTINGS_PER_AXIS;
const DTED_SRTM1_LEN: usize =
    terrain::DATA_OFFSET + SRTM1_POSTINGS_PER_AXIS * DTED_SRTM1_DATA_BLOCK_LEN;

/// Civil UTC date used by product archive names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProductDate {
    /// Year.
    pub year: i32,
    /// Month in `1..=12`.
    pub month: u8,
    /// Day of month.
    pub day: u8,
}

impl ProductDate {
    /// Build and validate a civil date.
    pub fn new(year: i32, month: u8, day: u8) -> Result<Self, DataCatalogError> {
        let days = days_in_month(i64::from(year), i64::from(month));
        if !(1..=9999).contains(&year) || days == 0 || day == 0 || i64::from(day) > days {
            return Err(DataCatalogError::InvalidDate { year, month, day });
        }
        Ok(Self { year, month, day })
    }

    /// Build a date from GPS week and day-of-week (`0` = Sunday).
    pub fn from_gps_week_day(week: u32, day_of_week: u8) -> Result<Self, DataCatalogError> {
        if day_of_week > 6 {
            return Err(DataCatalogError::InvalidGpsDayOfWeek(day_of_week));
        }
        let epoch_jdn = gpst_week_epoch_julian_day_number();
        let offset_days = i64::from(week)
            .checked_mul(7)
            .and_then(|days| days.checked_add(i64::from(day_of_week)))
            .ok_or(DataCatalogError::DateOutOfRange)?;
        product_date_from_jdn(
            epoch_jdn
                .checked_add(offset_days)
                .ok_or(DataCatalogError::DateOutOfRange)?,
        )
    }

    /// GPS week for this date.
    pub fn gps_week(self) -> Result<u32, DataCatalogError> {
        week_from_calendar(
            TimeScale::Gpst,
            i64::from(self.year),
            i64::from(self.month),
            i64::from(self.day),
        )
        .ok_or(DataCatalogError::DateBeforeGpsEpoch(self))
    }

    /// GPS day of week (`0` = Sunday, `6` = Saturday) for this date.
    pub fn gps_day_of_week(self) -> Result<u8, DataCatalogError> {
        let epoch_jdn = gpst_week_epoch_julian_day_number();
        let days = self
            .julian_day_number()
            .checked_sub(epoch_jdn)
            .ok_or(DataCatalogError::DateOutOfRange)?;
        if days < 0 {
            return Err(DataCatalogError::DateBeforeGpsEpoch(self));
        }
        u8::try_from(days.rem_euclid(7)).map_err(|_| DataCatalogError::DateOutOfRange)
    }

    /// Day-of-year in `1..=366`.
    #[must_use]
    pub fn day_of_year(self) -> u16 {
        day_of_year_int(self.year, i32::from(self.month), i32::from(self.day)) as u16
    }

    fn add_days(self, days: i64) -> Result<Self, DataCatalogError> {
        product_date_from_jdn(
            self.julian_day_number()
                .checked_add(days)
                .ok_or(DataCatalogError::DateOutOfRange)?,
        )
    }

    fn julian_day_number(self) -> i64 {
        julian_day_number(self.year, i32::from(self.month), i32::from(self.day))
    }
}

impl fmt::Display for ProductDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

/// Civil UTC date and time used to select an issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProductDateTime {
    /// Date.
    pub date: ProductDate,
    /// Hour in `0..=23`.
    pub hour: u8,
    /// Minute in `0..=59`.
    pub minute: u8,
    /// Second in `0..=59`.
    pub second: u8,
}

impl ProductDateTime {
    /// Build and validate a civil date and time.
    pub fn new(
        date: ProductDate,
        hour: u8,
        minute: u8,
        second: u8,
    ) -> Result<Self, DataCatalogError> {
        if hour > 23 || minute > 59 || second > 59 {
            return Err(DataCatalogError::InvalidDateTime {
                hour,
                minute,
                second,
            });
        }
        Ok(Self {
            date,
            hour,
            minute,
            second,
        })
    }

    fn ordering_minutes(self) -> i64 {
        self.date.julian_day_number() * 1_440 + i64::from(self.hour) * 60 + i64::from(self.minute)
    }

    fn ordering_seconds(self) -> i64 {
        self.date.julian_day_number() * SECONDS_PER_DAY_I64
            + i64::from(self.hour) * 3_600
            + i64::from(self.minute) * 60
            + i64::from(self.second)
    }
}

impl fmt::Display for ProductDateTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}T{:02}:{:02}:{:02}Z",
            self.date, self.hour, self.minute, self.second
        )
    }
}

/// Half-open nominal coverage interval, `[from, until)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NominalCoverageInterval {
    /// First covered instant.
    pub from: ProductDateTime,
    /// First instant not covered.
    pub until: ProductDateTime,
}

/// Nominal observed and predicted portions of one issue.
///
/// Ultra-rapid SP3 identities populate both fields. Ordinary final and rapid
/// products populate only `observed`; predicted IONEX products populate only
/// `predicted`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NominalCoverage {
    /// Observed-data interval, when the line carries one.
    pub observed: Option<NominalCoverageInterval>,
    /// Predicted-data interval, when the line carries one.
    pub predicted: Option<NominalCoverageInterval>,
}

/// The next catalog issue nominally due at or after a query instant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NominalIssue {
    /// Exact product identity expected at the due time.
    pub identity: ProductIdentity,
    /// Nominal publication deadline in UTC.
    pub due_at: ProductDateTime,
    /// Nominal observed and predicted coverage named by the identity.
    pub covers: NominalCoverage,
}

/// Date and `HHMM` time of an issue of a center whose catalog entry lists issues:
/// the ultra-rapid centers and the near-real-time center `wum_nrt`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UltraIssue {
    /// Product date.
    pub date: ProductDate,
    /// Issue time.
    pub issue: String,
}

impl UltraIssue {
    /// Build and validate an issue.
    pub fn new(date: ProductDate, issue: &str) -> Result<Self, DataCatalogError> {
        validate_issue(issue)?;
        Ok(Self {
            date,
            issue: issue.to_string(),
        })
    }
}

/// One generated SP3 archive candidate of a product with several issues a day.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UltraSp3Location {
    /// Stable catalog label identifying the primary or overlapping dated rule.
    pub pattern: String,
    /// Product span token used by the candidate.
    pub span: String,
    /// Sampling token used by the candidate.
    pub sample: String,
    /// Archive filename without a transport compression suffix.
    pub filename: String,
    /// Full archive URL, including its compression suffix when applicable.
    pub url: String,
    /// Archive compression for this candidate.
    pub compression: ArchiveCompression,
}

/// Root of the product cache layout, relative to the cache directory.
///
/// Every path of [`ProductIdentity::cache_product_relpath`] and
/// [`ProductIdentity::cache_relpath`] is below it.
pub const PRODUCT_CACHE_LAYOUT_ROOT: &str = "products/v1";

/// Exact identity of one public GNSS product, independent of distributor.
///
/// The official filename is part of the identity. Transport compression and
/// URL belong to [`DistributionLocation`] because two distributors may package
/// the same decompressed product differently.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProductIdentity {
    /// Product family.
    pub family: ProductType,
    /// Catalog analysis-center product line.
    pub analysis_center: AnalysisCenter,
    /// Producing or combining organization.
    pub publisher: ProductPublisher,
    /// Solution class or tier.
    pub solution: SolutionClass,
    /// Campaign or project.
    pub campaign: ProductCampaign,
    /// Product-line version encoded by the long filename.
    pub version: u8,
    /// Product epoch encoded by the official filename.
    ///
    /// This is also the content start for most SP3 products. Cataloged
    /// historical products whose first epoch differs retain the filename epoch
    /// here; exact validation derives their required content start separately.
    pub date: ProductDate,
    /// Optional `HHMM` issue/epoch time encoded by the official filename.
    pub issue: Option<String>,
    /// Intended coverage period token, for example `01D`.
    pub span: String,
    /// Sampling interval token, for example `05M`.
    pub sample: String,
    /// Official filename without transport compression suffix.
    pub official_filename: String,
    /// Public serialization format.
    pub format: ProductFormat,
    /// Parsed serialization revision when the request constrains one.
    ///
    /// Catalog identities leave this unset because the revision is carried by
    /// product content rather than the official filename. A resolved identity
    /// may set it after parsing the product.
    pub format_version: Option<String>,
    /// Prediction horizon when the product line encodes one.
    pub prediction_horizon_days: Option<u8>,
}

impl ProductIdentity {
    /// Validate that every identity field agrees with the official filename.
    ///
    /// This is required for caller-constructed values before using them in a
    /// request, URL, or cache path. Catalog-produced identities are validated
    /// before they are returned.
    pub fn validate(&self) -> Result<(), DataCatalogError> {
        validate_official_filename(&self.official_filename)?;
        ProductDate::new(self.date.year, self.date.month, self.date.day)?;
        validate_sample(&self.sample)?;
        validate_span(&self.span)?;
        if let Some(issue) = self.issue.as_deref() {
            validate_issue(issue)?;
        }

        // Establish catalog support before deriving any URL. A syntactically
        // plausible caller-built identity is not evidence that the selected
        // center publishes that product family.
        let convention = product_convention(self.analysis_center, self.family)?;
        validate_product_date(self.analysis_center, self.family, self.date)?;
        if self.span != convention.span {
            return Err(DataCatalogError::InconsistentProductIdentity { field: "span" });
        }
        validate_catalog_sample(
            self.analysis_center,
            self.family,
            self.date,
            &self.sample,
            self.issue.as_deref(),
        )?;

        if self.format != product_format(self.family) {
            return Err(DataCatalogError::InconsistentProductIdentity { field: "format" });
        }

        if self
            .format_version
            .as_deref()
            .is_some_and(|value| value.is_empty() || value.as_bytes().contains(&0))
        {
            return Err(DataCatalogError::InconsistentProductIdentity {
                field: "format_version",
            });
        }

        let horizon_valid = match (self.publisher, self.solution, self.prediction_horizon_days) {
            (ProductPublisher::Code, SolutionClass::Predicted, Some(1 | 2)) => true,
            (_, SolutionClass::Predicted, _) => false,
            (_, _, None) => true,
            (_, _, Some(_)) => false,
        };
        if !horizon_valid {
            return Err(DataCatalogError::InconsistentProductIdentity {
                field: "prediction_horizon_days",
            });
        }
        let descriptor = product_type_convention(self.family);
        let legacy_igs_final =
            uses_legacy_igs_final_name(self.analysis_center, self.family, self.date)?;
        let legacy_code = uses_legacy_code_name(self.analysis_center, self.family, self.date)?;
        let legacy = legacy_igs_final || legacy_code;
        if !legacy && descriptor.kind == ProductFilenameKind::Sampled {
            let entry = required_center_catalog(self.analysis_center);
            let issue_valid = if entry.issues.is_empty() {
                self.issue.as_deref() == Some("0000")
            } else {
                self.issue
                    .as_deref()
                    .is_some_and(|issue| entry.issues.contains(&issue))
            };
            if !issue_valid {
                return Err(DataCatalogError::InconsistentProductIdentity { field: "issue" });
            }
        }
        let expected = if legacy_igs_final {
            let fields_valid = self.publisher == ProductPublisher::Igs
                && self.solution == SolutionClass::Final
                && self.campaign == ProductCampaign::Operational
                && self.version == 0
                && self.issue.as_deref() == Some("0000")
                && self.span == convention.span
                && self.sample == convention.default_sample;
            if !fields_valid {
                return Err(DataCatalogError::InconsistentProductIdentity {
                    field: "legacy_igs_final",
                });
            }
            format!(
                "igs{:04}{}.sp3",
                self.date.gps_week()?,
                self.date.gps_day_of_week()?
            )
        } else if legacy_code {
            // The short name states no campaign, version, issue, span or
            // sampling; they are those of the product line, and the sampling
            // is the one AIUB published that day (checked above).
            let fields_valid = self.publisher == ProductPublisher::Code
                && self.solution == SolutionClass::Final
                && Some(self.campaign) == convention_campaign(convention)
                && self.version == 0
                && self.issue.as_deref() == Some("0000")
                && self.span == convention.span;
            if !fields_valid {
                return Err(DataCatalogError::InconsistentProductIdentity {
                    field: "legacy_code_final",
                });
            }
            legacy_code_filename(self.family, self.date)?
        } else {
            match descriptor.kind {
                ProductFilenameKind::Sampled => {
                    let solution_token =
                        sampled_solution_token(self.solution, self.prediction_horizon_days)?;
                    format!(
                        "{}{}{}{}_{}_{}_{}_{}.{}",
                        self.publisher.code(),
                        self.version,
                        self.campaign.code(),
                        solution_token,
                        date_block(self.date, self.issue.as_deref()),
                        self.span,
                        self.sample,
                        descriptor.content_code,
                        descriptor.extension
                    )
                }
                ProductFilenameKind::Nav => {
                    let nav_fields_valid = self.publisher == ProductPublisher::Igs
                        && self.solution == SolutionClass::Broadcast
                        && self.campaign == ProductCampaign::Broadcast
                        && self.version == 0
                        && self.issue.is_none()
                        && self.span == "01D"
                        && self.sample == "01D";
                    if !nav_fields_valid {
                        return Err(DataCatalogError::InconsistentProductIdentity {
                            field: "broadcast_navigation",
                        });
                    }
                    format!(
                        "BRDC00WRD_R_{}_{}_{}.{}",
                        date_block(self.date, None),
                        self.span,
                        descriptor.content_code,
                        descriptor.extension
                    )
                }
            }
        };
        if expected != self.official_filename {
            return Err(DataCatalogError::InconsistentProductIdentity {
                field: "official_filename",
            });
        }
        if self.publisher != self.analysis_center.publisher()
            || self.solution != product_solution_class(self.analysis_center, self.family)?
            || self.prediction_horizon_days != self.analysis_center.prediction_horizon_days()
        {
            return Err(DataCatalogError::InconsistentProductIdentity {
                field: "analysis_center",
            });
        }

        if !legacy && descriptor.kind == ProductFilenameKind::Sampled {
            let expected_catalog_filename = format!(
                "{}_{}_{}_{}_{}.{}",
                convention.token,
                date_block(self.date, self.issue.as_deref()),
                self.span,
                self.sample,
                descriptor.content_code,
                descriptor.extension
            );
            if expected_catalog_filename != self.official_filename {
                return Err(DataCatalogError::InconsistentProductIdentity {
                    field: "analysis_center",
                });
            }
        }
        Ok(())
    }

    /// Deterministic identity key suitable for a portable cache layout.
    pub fn key(&self) -> Result<String, DataCatalogError> {
        use sha2::{Digest, Sha256};

        let canonical = self.canonical_bytes()?;
        let digest = Sha256::digest(canonical);
        Ok(format!(
            "{}-{}-{}",
            self.publisher.code().to_ascii_lowercase(),
            self.solution.code(),
            digest[..10]
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        ))
    }

    /// Canonical, unambiguous bytes containing every exact identity field.
    ///
    /// The encoding is ASCII/UTF-8 field text separated by NUL bytes. It is a
    /// stable cross-interface input to cache identity hashing, not a display
    /// or interchange document.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>, DataCatalogError> {
        self.canonical_bytes_with_format_version(self.format_version.as_deref().unwrap_or_default())
    }

    /// [`canonical_bytes`](Self::canonical_bytes) of this validated identity
    /// with another format version; an empty one is the unstated version.
    fn canonical_bytes_with_format_version(
        &self,
        format_version: &str,
    ) -> Result<Vec<u8>, DataCatalogError> {
        self.validate()?;
        let date = format!(
            "{:04}-{:02}-{:02}",
            self.date.year, self.date.month, self.date.day
        );
        let version = self.version.to_string();
        let prediction = self
            .prediction_horizon_days
            .map(|days| days.to_string())
            .unwrap_or_default();
        let fields = [
            self.family.code(),
            self.analysis_center.code(),
            self.publisher.code(),
            self.solution.code(),
            self.campaign.code(),
            version.as_str(),
            date.as_str(),
            self.issue.as_deref().unwrap_or_default(),
            self.span.as_str(),
            self.sample.as_str(),
            self.official_filename.as_str(),
            self.format.code(),
            format_version,
            prediction.as_str(),
        ];
        if fields.iter().any(|field| field.as_bytes().contains(&0)) {
            return Err(DataCatalogError::InconsistentProductIdentity {
                field: "canonical_encoding",
            });
        }
        Ok(fields.join("\0").into_bytes())
    }

    /// Deterministic cache path for this identity and distributor.
    ///
    /// This short path is not the layout of the product fetch functions; that
    /// one is [`cache_product_relpath`](Self::cache_product_relpath).
    pub fn cache_relpath(&self, source: DistributionSource) -> Result<String, DataCatalogError> {
        Ok(format!(
            "{PRODUCT_CACHE_LAYOUT_ROOT}/{}/{}",
            source.code(),
            self.key()?
        ))
    }

    /// Stable path of this identity and distributor below a product cache root.
    ///
    /// The path is
    /// `products/v1/<source>/<family>/<key>/<official filename>` with `/` as
    /// separator, as the product fetch functions use it. It names the entry of
    /// this identity; normally there is no file at the path itself. The
    /// committed files are below
    /// `<its directory>/.sidereon-cache-v3/entries/<entry id>/` and change with
    /// every commit, so read them through [`crate::exact_cache`]. An identity
    /// with and one without a format version have different paths.
    pub fn cache_product_relpath(
        &self,
        source: DistributionSource,
    ) -> Result<String, DataCatalogError> {
        Ok(format!(
            "{PRODUCT_CACHE_LAYOUT_ROOT}/{}/{}/{}/{}",
            source.code(),
            self.family.code(),
            self.key()?,
            self.official_filename
        ))
    }

    /// This identity without its format version, as the catalog gives it.
    #[must_use]
    pub fn without_format_version(&self) -> Self {
        Self {
            format_version: None,
            ..self.clone()
        }
    }

    /// Whether `available` is a product that this request asks for.
    ///
    /// Every field except the format version has to be equal. Without a format
    /// version this identity accepts any version, also an unknown one. A stated
    /// version accepts exactly the same version and never an unknown one.
    #[must_use]
    pub fn is_satisfied_by(&self, available: &ProductIdentity) -> bool {
        let version_accepted =
            self.format_version.is_none() || self.format_version == available.format_version;
        version_accepted && self.without_format_version() == available.without_format_version()
    }

    /// Whether a cached entry may serve this request from `source`.
    ///
    /// `entry_source` and `entry_resolved` are the distributor and the resolved
    /// identity that the provenance of the entry states. The distributor has to
    /// be equal and the resolved identity has to satisfy this one
    /// ([`is_satisfied_by`](Self::is_satisfied_by)), so an entry whose format
    /// version is unknown never serves a request that states one. The caller
    /// still verifies the bytes and the commit record.
    #[must_use]
    pub fn is_served_by_cached(
        &self,
        source: DistributionSource,
        entry_source: DistributionSource,
        entry_resolved: &ProductIdentity,
    ) -> bool {
        source == entry_source && self.is_satisfied_by(entry_resolved)
    }

    /// Other identities whose cached entry may hold the product of this request.
    ///
    /// The format version is part of the cache key, so a product that was
    /// fetched without a stated version has another entry than the same product
    /// fetched with one. After this identity's own entry is absent, read the
    /// entries of the returned identities in the returned order, and take the
    /// first that is complete and that
    /// [`is_served_by_cached`](Self::is_served_by_cached) accepts. An entry that
    /// is damaged or not accepted is passed over and left as it is.
    ///
    /// - A stated version gives the identity without one.
    /// - Without a version, SP3 gives versions d, c, b and a, and IONEX gives 1.1
    ///   and 1.0. The newest known version therefore comes first, whatever the
    ///   order in which the entries were written or a directory lists them.
    ///   Entries of other versions are not found this way.
    /// - Other product families without a version give no alternative.
    pub fn cache_lookup_alternatives(&self) -> Result<Vec<ProductIdentity>, DataCatalogError> {
        self.validate()?;
        if self.format_version.is_some() {
            return Ok(vec![self.without_format_version()]);
        }
        let versions: &[&str] = match self.family {
            ProductType::Sp3 => &["SP3-d", "SP3-c", "SP3-b", "SP3-a"],
            ProductType::Ionex => &["IONEX-1.1", "IONEX-1.0"],
            ProductType::Clk | ProductType::Nav => &[],
        };
        Ok(versions
            .iter()
            .map(|version| Self {
                format_version: Some((*version).to_string()),
                ..self.clone()
            })
            .collect())
    }
}

/// Required first-content offset for a validated exact SP3 identity.
///
/// This is catalog data, not a property inferred from the bytes under test.
/// Keeping the lookup identity-based prevents a caller from weakening exact
/// start validation with an arbitrary override.
pub(crate) fn exact_sp3_content_start_offset_s(
    identity: &ProductIdentity,
) -> Result<i64, DataCatalogError> {
    identity.validate()?;
    if identity.family != ProductType::Sp3 {
        return Err(DataCatalogError::InconsistentProductIdentity { field: "family" });
    }

    let entry = required_center_catalog(identity.analysis_center);
    // Sampled non-issue identities encode midnight as `Some("0000")`, while
    // the public catalog query follows ProductSpec construction and accepts no
    // issue for those centers.
    let catalog_issue = if entry.issues.is_empty() {
        None
    } else {
        identity.issue.as_deref()
    };
    Ok(
        sp3_content_start_convention(identity.analysis_center, identity.date, catalog_issue)?
            .content_start_offset_s(),
    )
}

/// Return the official content-start convention for one cataloged SP3 product.
///
/// `issue` follows the same rules as [`product`]: it is required for centers with
/// issue times (the ultra-rapid ones and `wum_nrt`), must be one of that center's
/// published issues, and must be absent for product lines without issue times.
/// Sampling cadence is not an input because the cataloged content-start convention
/// is shared by every supported cadence of the same product issue.
pub fn sp3_content_start_convention(
    center: AnalysisCenter,
    date: ProductDate,
    issue: Option<&str>,
) -> Result<Sp3ContentStartConvention, DataCatalogError> {
    ProductDate::new(date.year, date.month, date.day)?;
    product_convention(center, ProductType::Sp3)?;
    validate_product_date(center, ProductType::Sp3, date)?;
    validate_issue_for_center(center, issue)?;

    sp3_content_start_convention_inner(center, date, issue).ok_or_else(|| {
        DataCatalogError::UnsupportedIssue {
            center,
            issue: issue.unwrap_or_default().to_owned(),
        }
    })
}

fn sp3_content_start_convention_inner(
    center: AnalysisCenter,
    date: ProductDate,
    issue: Option<&str>,
) -> Option<Sp3ContentStartConvention> {
    if center != AnalysisCenter::GfzUlt {
        return Some(Sp3ContentStartConvention::FilenameEpoch);
    }
    if date < GFZ_ULTRA_START_TRANSITION_FIRST_DATE {
        return Some(Sp3ContentStartConvention::FilenameEpochMinusOneDay);
    }
    if date > GFZ_ULTRA_START_TRANSITION_LAST_DATE {
        return Some(Sp3ContentStartConvention::FilenameEpoch);
    }

    let issue = issue?;
    GFZ_ULTRA_START_TRANSITION
        .iter()
        .find(|(entry_date, entry_issue, _)| *entry_date == date && *entry_issue == issue)
        .map(|(_, _, convention)| *convention)
}

/// Distribution metadata for an exact product identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributionLocation {
    /// Selected distributor.
    pub source: DistributionSource,
    /// Original public URL. Local and in-memory sources have no URL.
    pub original_url: Option<String>,
    /// Archive filename as served, including transport compression suffix.
    pub archive_filename: String,
    /// Compression applied by this distributor.
    pub compression: ArchiveCompression,
}

/// Exact product request with an ordered, caller-controlled distributor list.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ProductRequest {
    /// Exact requested identity.
    pub identity: ProductIdentity,
    /// Ordered acceptable distributors for that identity only.
    pub distributors: Vec<DistributionSource>,
}

/// Complete-set validation failure for exact product identities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactProductSetError {
    /// A complete set must declare at least one expected product.
    EmptyExpected,
    /// One expected identity was not internally consistent.
    InvalidExpected {
        /// Zero-based position in the expected identity list.
        index: usize,
        /// Identity validation failure.
        source: DataCatalogError,
    },
    /// One available identity was not internally consistent.
    InvalidAvailable {
        /// Zero-based position in the available identity list.
        index: usize,
        /// Identity validation failure.
        source: DataCatalogError,
    },
    /// The available identities were not exactly the expected set.
    Mismatch {
        /// Expected identities that were not available.
        missing: Vec<ProductIdentity>,
        /// Available identities that were not expected.
        unexpected: Vec<ProductIdentity>,
        /// Identities declared more than once in the expected list.
        duplicate_expected: Vec<ProductIdentity>,
        /// Identities declared more than once in the available list.
        duplicate_available: Vec<ProductIdentity>,
    },
}

impl fmt::Display for ExactProductSetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyExpected => write!(f, "exact product set has no expected products"),
            Self::InvalidExpected { index, source } => {
                write!(f, "expected product {index} is invalid: {source}")
            }
            Self::InvalidAvailable { index, source } => {
                write!(f, "available product {index} is invalid: {source}")
            }
            Self::Mismatch {
                missing,
                unexpected,
                duplicate_expected,
                duplicate_available,
            } => {
                write!(
                    f,
                    "exact product set mismatch (missing: {}; unexpected: {}; duplicate expected: {}; duplicate available: {})",
                    identity_list(missing, missing_label),
                    identity_list(unexpected, identity_label),
                    identity_list(duplicate_expected, identity_label),
                    identity_list(duplicate_available, identity_label),
                )?;
                for open in missing.iter().filter(|item| item.format_version.is_none()) {
                    let versions: Vec<&str> = unexpected
                        .iter()
                        .filter(|available| open.is_satisfied_by(available))
                        .map(|available| {
                            available
                                .format_version
                                .as_deref()
                                .unwrap_or("no format version")
                        })
                        .collect();
                    if versions.len() > 1 {
                        write!(
                            f,
                            "; {} with any format version matches more than one available product: {}",
                            open.official_filename,
                            versions.join(", ")
                        )?;
                    }
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ExactProductSetError {}

/// Require an available product inventory to match an expected exact set.
///
/// Every identity is validated before comparison. The expected list must be
/// non-empty, neither list may contain duplicates, every expected identity must
/// be available, and no undeclared identity may be present. Comparison uses the
/// complete [`ProductIdentity`], not only its filename, so metadata that
/// distinguishes otherwise identical archive names remains authoritative.
///
/// # Format version
///
/// An expected identity without a format version accepts the one available
/// identity that is equal in every other field. Such a set was refused before
/// 4.8.0. The check stays one to one and does not depend on the order of the
/// lists:
///
/// - An expected identity that states a version needs exactly that version. An
///   available identity without a version does not satisfy it.
/// - Stated versions are served first. An expected identity without a version
///   takes what is left of its product. If more than one is left, none is
///   chosen: the expected identity is missing and all of them are unexpected.
/// - The same identity twice in one list is a duplicate. Two versions of one
///   product are not.
///
/// The lists of [`ExactProductSetError::Mismatch`] are sorted by identity.
///
/// This function is a sans-IO completion gate: pass only identities from
/// successfully validated acquisitions, and do not start dependent processing
/// unless it returns `Ok(())`. For SP3 observed/predicted timing, use
/// [`crate::sp3::Sp3::prediction_summary`]; issue times and catalog fields are
/// not substitutes for the record flags in the product itself.
pub fn validate_exact_product_set(
    expected: &[ProductIdentity],
    available: &[ProductIdentity],
) -> Result<(), ExactProductSetError> {
    if expected.is_empty() {
        return Err(ExactProductSetError::EmptyExpected);
    }
    let mut products: BTreeMap<Vec<u8>, ProductVersions<'_>> = BTreeMap::new();
    for (index, identity) in expected.iter().enumerate() {
        let product = identity
            .canonical_bytes_with_format_version("")
            .map_err(|source| ExactProductSetError::InvalidExpected { index, source })?;
        products
            .entry(product)
            .or_default()
            .expected
            .entry(identity.format_version.as_deref())
            .or_default()
            .push(identity);
    }
    for (index, identity) in available.iter().enumerate() {
        let product = identity
            .canonical_bytes_with_format_version("")
            .map_err(|source| ExactProductSetError::InvalidAvailable { index, source })?;
        products
            .entry(product)
            .or_default()
            .available
            .entry(identity.format_version.as_deref())
            .or_default()
            .push(identity);
    }

    let mut missing = Vec::new();
    let mut unexpected = Vec::new();
    let mut duplicate_expected = Vec::new();
    let mut duplicate_available = Vec::new();
    for ProductVersions {
        expected,
        mut available,
    } in products.into_values()
    {
        duplicate_expected.extend(repeated(&expected));
        duplicate_available.extend(repeated(&available));

        let mut open = None;
        let mut stated_missing = Vec::new();
        for (version, identities) in expected {
            let Some(identity) = identities.first().copied() else {
                continue;
            };
            if version.is_none() {
                open = Some(identity);
            } else if available.remove(&version).is_none() {
                stated_missing.push(identity.clone());
            }
        }
        if let Some(open) = open {
            if available.len() == 1 {
                available.clear();
            } else {
                missing.push(open.clone());
            }
        }
        missing.extend(stated_missing);
        unexpected.extend(
            available
                .values()
                .filter_map(|identities| identities.first())
                .map(|identity| (*identity).clone()),
        );
    }

    if missing.is_empty()
        && unexpected.is_empty()
        && duplicate_expected.is_empty()
        && duplicate_available.is_empty()
    {
        Ok(())
    } else {
        Err(ExactProductSetError::Mismatch {
            missing,
            unexpected,
            duplicate_expected,
            duplicate_available,
        })
    }
}

/// Entries of one product in both lists of a set check, by format version.
#[derive(Default)]
struct ProductVersions<'a> {
    expected: IdentitiesByVersion<'a>,
    available: IdentitiesByVersion<'a>,
}

/// The unstated version sorts first.
type IdentitiesByVersion<'a> = BTreeMap<Option<&'a str>, Vec<&'a ProductIdentity>>;

fn repeated<'a>(
    identities: &'a IdentitiesByVersion<'a>,
) -> impl Iterator<Item = ProductIdentity> + 'a {
    identities
        .values()
        .filter(|same| same.len() > 1)
        .filter_map(|same| same.first())
        .map(|identity| (*identity).clone())
}

fn identity_list(
    identities: &[ProductIdentity],
    label: impl Fn(&ProductIdentity) -> String,
) -> String {
    if identities.is_empty() {
        return "none".to_string();
    }
    identities.iter().map(label).collect::<Vec<_>>().join(", ")
}

fn identity_label(identity: &ProductIdentity) -> String {
    identity
        .key()
        .unwrap_or_else(|_| identity.official_filename.clone())
}

fn missing_label(identity: &ProductIdentity) -> String {
    let label = identity_label(identity);
    if identity.format_version.is_some() {
        return label;
    }
    format!(
        "{label} ({}, any format version)",
        identity.official_filename
    )
}

impl ProductRequest {
    /// Build an exact request. At least one distributor is required.
    pub fn new(
        identity: ProductIdentity,
        distributors: Vec<DistributionSource>,
    ) -> Result<Self, DataCatalogError> {
        if distributors.is_empty() {
            return Err(DataCatalogError::NoDistributionSources);
        }
        identity.validate()?;
        Ok(Self {
            identity,
            distributors,
        })
    }
}

/// A pure product specification that resolves to one archive filename and URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductSpec {
    /// Analysis center.
    pub center: AnalysisCenter,
    /// Product type.
    pub product_type: ProductType,
    /// Product date.
    pub date: ProductDate,
    /// Sampling token.
    pub sample: String,
    /// Optional issue time, for products with several issues a day.
    pub issue: Option<String>,
}

impl ProductSpec {
    /// Build a product specification and validate it against the catalog.
    pub fn new(
        center: AnalysisCenter,
        product_type: ProductType,
        date: ProductDate,
        sample: &str,
        issue: Option<&str>,
    ) -> Result<Self, DataCatalogError> {
        ProductDate::new(date.year, date.month, date.day)?;
        validate_product(center, product_type, date, sample, issue)?;
        Ok(Self {
            center,
            product_type,
            date,
            sample: sample.to_string(),
            issue: issue.map(ToOwned::to_owned),
        })
    }

    /// GPS week for the product date.
    pub fn gps_week(&self) -> Result<u32, DataCatalogError> {
        self.date.gps_week()
    }

    /// Day-of-year for the product date.
    #[must_use]
    pub fn day_of_year(&self) -> u16 {
        self.date.day_of_year()
    }

    /// Canonical official filename without archive compression suffix.
    ///
    /// IGS combined final SP3 products use the historical
    /// `igs<week><day>.sp3` convention before GPS week 2238 and the IGS long
    /// filename convention from week 2238 onward. CODE's final orbit, clock and
    /// IONEX lines take AIUB's short names before week 2238:
    /// `COM<week><day>.EPH`, `COM<week><day>.CLK` and `CODG<day-of-year>0.<yy>I`.
    pub fn canonical_filename(&self) -> Result<String, DataCatalogError> {
        ProductDate::new(self.date.year, self.date.month, self.date.day)?;
        let convention = validate_product(
            self.center,
            self.product_type,
            self.date,
            &self.sample,
            self.issue.as_deref(),
        )?;
        if let Some(filename) = legacy_filename(self.center, self.product_type, self.date)? {
            return Ok(filename);
        }
        let descriptor = product_type_convention(self.product_type);
        Ok(match descriptor.kind {
            ProductFilenameKind::Sampled => format!(
                "{}_{}_{}_{}_{}.{}",
                convention.token,
                date_block(self.date, self.issue.as_deref()),
                convention.span,
                self.sample,
                descriptor.content_code,
                descriptor.extension
            ),
            ProductFilenameKind::Nav => format!(
                "{}_R_{}_{}_{}.{}",
                convention.token,
                date_block(self.date, None),
                convention.span,
                descriptor.content_code,
                descriptor.extension
            ),
        })
    }

    /// Full archive URL, including its cataloged transport-compression suffix.
    pub fn archive_url(&self) -> Result<String, DataCatalogError> {
        ProductDate::new(self.date.year, self.date.month, self.date.day)?;
        let convention = validate_product(
            self.center,
            self.product_type,
            self.date,
            &self.sample,
            self.issue.as_deref(),
        )?;
        if uses_legacy_igs_final_name(self.center, self.product_type, self.date)? {
            return Err(DataCatalogError::UnsupportedDistributionEra {
                source: DistributionSource::Direct,
                center: self.center,
                product_type: self.product_type,
                date: self.date,
            });
        }
        let entry = required_center_catalog(self.center);
        let filename = self.canonical_filename()?;
        let compression = product_archive_compression(
            self.center,
            self.product_type,
            self.date,
            convention.compression,
        )?;
        Ok(format!(
            "{}/{}/{}{}",
            entry.root_url,
            product_dir_path(self.center, convention.layout, self.date)?,
            filename,
            compression.suffix()
        ))
    }

    /// Exact product identity, independent of distributor.
    pub fn identity(&self) -> Result<ProductIdentity, DataCatalogError> {
        let convention = validate_product(
            self.center,
            self.product_type,
            self.date,
            &self.sample,
            self.issue.as_deref(),
        )?;
        let descriptor = product_type_convention(self.product_type);
        let campaign = match descriptor.kind {
            ProductFilenameKind::Nav => ProductCampaign::Broadcast,
            ProductFilenameKind::Sampled => convention_campaign(convention)
                .ok_or(DataCatalogError::InconsistentProductIdentity { field: "campaign" })?,
        };
        let identity = ProductIdentity {
            family: self.product_type,
            analysis_center: self.center,
            publisher: self.center.publisher(),
            solution: product_solution_class(self.center, self.product_type)?,
            campaign,
            version: 0,
            date: self.date,
            issue: match descriptor.kind {
                ProductFilenameKind::Sampled => {
                    Some(self.issue.clone().unwrap_or_else(|| "0000".to_string()))
                }
                ProductFilenameKind::Nav => None,
            },
            span: convention.span.to_string(),
            sample: self.sample.clone(),
            official_filename: self.canonical_filename()?,
            format: product_format(self.product_type),
            format_version: None,
            prediction_horizon_days: self.center.prediction_horizon_days(),
        };
        identity.validate()?;
        Ok(identity)
    }

    /// Resolve one explicit distributor without changing product identity.
    pub fn distribution_location(
        &self,
        source: DistributionSource,
    ) -> Result<DistributionLocation, DataCatalogError> {
        let identity = self.identity()?;
        distribution_location_for_identity(&identity, source)
    }
}

/// A pure station observation specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StationObservationSpec {
    /// 9-character RINEX 3 site identifier.
    pub station: String,
    /// Observation date.
    pub date: ProductDate,
    /// Sampling token.
    pub sample: String,
}

impl StationObservationSpec {
    /// Build and validate a daily station observation product.
    pub fn new(station: &str, date: ProductDate, sample: &str) -> Result<Self, DataCatalogError> {
        validate_station(station)?;
        validate_sample(sample)?;
        Ok(Self {
            station: station.to_string(),
            date,
            sample: sample.to_string(),
        })
    }

    /// Canonical RINEX 3 CRINEX filename without archive compression suffix.
    pub fn canonical_filename(&self) -> Result<String, DataCatalogError> {
        station_obs_filename(&self.station, self.date, &self.sample)
    }

    /// Full archive URL, including `.gz`.
    pub fn archive_url(&self) -> Result<String, DataCatalogError> {
        station_obs_url(&self.station, self.date, &self.sample)
    }
}

/// Static catalog entries, in the same order as the binding data catalog.
#[must_use]
pub const fn catalog() -> &'static [CenterCatalogEntry] {
    &CATALOG
}

/// Supported center codes, in catalog order.
#[must_use]
pub const fn centers() -> &'static [AnalysisCenter] {
    &CENTER_ORDER
}

/// Supported product types.
#[must_use]
pub const fn product_types() -> &'static [ProductTypeConvention] {
    &PRODUCT_TYPE_CONVENTIONS
}

/// Archive hosts present in the catalog.
#[must_use]
pub const fn allowed_hosts() -> &'static [&'static str] {
    &ALLOWED_HOSTS
}

/// Catalog entry for the Skadi SRTM terrain source.
#[must_use]
pub const fn skadi_source_entry() -> TerrainSourceEntry {
    SKADI_SOURCE
}

/// Catalog entry for the CelesTrak CSSI space-weather source.
#[must_use]
pub const fn space_weather_source_entry() -> SpaceWeatherSourceEntry {
    CELESTRAK_SPACE_WEATHER_SOURCE
}

/// Catalog entry for CelesTrak's general-perturbations query endpoint.
#[must_use]
pub const fn celestrak_gp_source_entry() -> CelestrakGpSourceEntry {
    CELESTRAK_GP_SOURCE
}

/// Catalog entry for NAVCEN's GPS constellation-status page.
#[must_use]
pub const fn navcen_source_entry() -> NavcenSourceEntry {
    NAVCEN_SOURCE
}

/// Return NAVCEN's GPS constellation-status page URL.
#[must_use]
pub const fn navcen_constellation_url() -> &'static str {
    NAVCEN_SOURCE.root_url
}

impl CelestrakGpSpecial {
    /// The exact `SPECIAL` value used by CelesTrak.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gpz => "GPZ",
            Self::GpzPlus => "GPZ-PLUS",
            Self::Decaying => "DECAYING",
        }
    }
}

impl CelestrakGpFormat {
    /// The exact `FORMAT` value used by CelesTrak.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tle => "TLE",
            Self::ThreeLine => "3LE",
            Self::TwoLine => "2LE",
            Self::Xml => "XML",
            Self::Kvn => "KVN",
            Self::Json => "JSON",
            Self::JsonPretty => "JSON-PRETTY",
            Self::Csv => "CSV",
        }
    }
}

/// Build a documented CelesTrak `gp.php` query URL.
///
/// The query and format names follow
/// <https://celestrak.org/NORAD/documentation/gp-data-formats.php>. `NAME` is
/// UTF-8 percent-encoded; the other selector grammars are validated before a
/// URL is produced.
pub fn celestrak_gp_url(
    query: CelestrakGpQuery<'_>,
    format: CelestrakGpFormat,
) -> Result<String, DataCatalogError> {
    let (parameter, value) = match query {
        CelestrakGpQuery::Group(group) => {
            if group.is_empty()
                || !group
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            {
                return Err(invalid_gp_selector("GROUP", group));
            }
            ("GROUP", group.to_string())
        }
        CelestrakGpQuery::CatalogNumber(number) => {
            if !(1..=999_999_999).contains(&number) {
                return Err(invalid_gp_selector("CATNR", &number.to_string()));
            }
            ("CATNR", number.to_string())
        }
        CelestrakGpQuery::InternationalDesignator(designator) => {
            let bytes = designator.as_bytes();
            if bytes.len() != 8
                || !bytes[..4].iter().all(u8::is_ascii_digit)
                || bytes[4] != b'-'
                || !bytes[5..].iter().all(u8::is_ascii_digit)
            {
                return Err(invalid_gp_selector("INTDES", designator));
            }
            ("INTDES", designator.to_string())
        }
        CelestrakGpQuery::Name(name) => {
            if name.trim().is_empty() || name.chars().any(char::is_control) {
                return Err(invalid_gp_selector("NAME", name));
            }
            ("NAME", percent_encode_query_value(name))
        }
        CelestrakGpQuery::Special(special) => ("SPECIAL", special.as_str().to_string()),
    };
    Ok(format!(
        "{}?{parameter}={value}&FORMAT={}",
        CELESTRAK_GP_SOURCE.root_url,
        format.as_str()
    ))
}

/// Build the CelesTrak feed URL used as the identity base for a GNSS system.
///
/// QZSS and NavIC have no dedicated GP groups and therefore use the combined
/// `gnss` group; callers filter that response to the requested system. SBAS
/// uses its dedicated `sbas` group.
pub fn celestrak_constellation_url(
    system: GnssSystem,
    format: CelestrakGpFormat,
) -> Result<String, DataCatalogError> {
    celestrak_gp_url(CelestrakGpQuery::Group(celestrak_group(system)), format)
}

/// Parse and validate bytes returned by CelesTrak for a requested GP format.
///
/// Empty bodies, CelesTrak's documented no-data and repeat-download responses,
/// and HTML pages are typed response errors. Individual malformed records or
/// records that cannot initialize SGP4 are returned in
/// [`CelestrakGpResponse::rejected`] without discarding valid records. All
/// TLE formats retain their parsed fixed-column payload, source lines and
/// checksum findings; OMM formats retain the canonical [`omm::Omm`]. Callers
/// can derive either an element set or an OMM from [`CelestrakGpRecord`].
///
/// The three TLE formats compare trimmed lines and skip whitespace-only lines,
/// like the crate's TLE-file reader. Here physical lines end at CR, LF, CRLF,
/// or LFCR, whereas that reader uses [`str::lines`]; physical line numbers
/// therefore need not agree when bare CRs occur. A bare CR embedded in a
/// file-reader name also separates name lines here. For files with equivalent
/// logical lines, accepted satellites and names agree (except that only `3LE`
/// strips `0 ` here). Whitespace-only
/// lines are skipped everywhere. Whitespace is included in the following
/// record's `raw`, except that whitespace at the end of a rejected run stays
/// in that rejection. Trailing whitespace belongs to the final record or
/// rejection, so all response bytes except an optional leading UTF-8 BOM are
/// accounted for exactly once. `2LE` records are line-1/line-2 pairs. `TLE`
/// records have an optional unprefixed, trimmed name followed by that pair.
/// A line starting with `1 ` or `2 ` after trimming is never consumed as a
/// name, including a line with invalid fields or a bad checksum.
/// A whitespace-only name is skipped rather than consuming the name slot.
/// `3LE` requires a name line equal to `0` or beginning with `0 `; only this
/// format strips that prefix, and `0` or `0 ` gives an absent name. Recovery
/// resumes only
/// at a complete format-shaped record whose element pair parses, has matching
/// catalog numbers, and satisfies the checksum policy. Every line between the
/// failed position and that record is one rejection; an incomplete final run
/// is one rejection through the end of the response.
///
/// KVN comments and adjacent blank lines before a version keyword belong to
/// the following message; trailing comments belong to the last message. A
/// headerless message has no unambiguous delimiter, so consecutive headerless
/// messages are parsed as the single message the underlying KVN grammar sees.
///
/// If no record is accepted, the body must still contain a record structure:
/// a consecutive nonblank line-1/line-2 attempt with the TLE reader's minimum
/// trimmed lengths (64 and 68 bytes) for TLE formats; a mandatory OMM keyword for KVN; an object
/// with any OMM key for JSON; any OMM header column for CSV; or an `omm`
/// element under an `omm`/`ndm` XML root. Otherwise the response is
/// [`DataCatalogError::InvalidCelestrakGpResponse`] with a body excerpt.
/// An empty, well-formed JSON array or XML `ndm` container, like a header-only
/// OMM CSV table, returns [`DataCatalogError::CelestrakGpDataNotFound`].
pub fn parse_celestrak_gp_response(
    bytes: &[u8],
    format: CelestrakGpFormat,
) -> Result<CelestrakGpResponse, DataCatalogError> {
    let text = core::str::from_utf8(bytes).map_err(invalid_gp_response)?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(DataCatalogError::EmptyCelestrakGpResponse);
    }
    if trimmed.starts_with("No GP data found") {
        return Err(DataCatalogError::CelestrakGpDataNotFound);
    }
    if let Some(error) = parse_gp_not_modified(trimmed) {
        return Err(error);
    }
    let lowercase = trimmed
        .get(..trimmed.len().min(256))
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    if lowercase.starts_with("<!doctype html") || lowercase.starts_with("<html") {
        return Err(DataCatalogError::CelestrakGpHtmlResponse);
    }

    let empty = || CelestrakGpResponse {
        records: Vec::new(),
        rejected: Vec::new(),
    };
    let (response, recognizable) = match format {
        CelestrakGpFormat::Tle | CelestrakGpFormat::ThreeLine | CelestrakGpFormat::TwoLine => {
            let lines = source_lines(text)
                .into_iter()
                .filter(|line| !line.text.trim().is_empty())
                .collect::<Vec<_>>();
            let recognizable = lines.windows(2).any(|pair| {
                tle::element_line_label(pair[0].text) == Some(1)
                    && tle::element_line_label(pair[1].text) == Some(2)
                    && pair[0].text.trim().len() >= tle::LINE1_MIN_LEN
                    && pair[1].text.trim().len() >= tle::LINE2_MIN_LEN
            });
            (parse_gp_tles(text, format), recognizable)
        }
        CelestrakGpFormat::Xml => {
            let byte_offset = text.len() - text.trim_start().len();
            match omm::parse_xml_all_omm_document(trimmed)
                .map_err(|error| invalid_gp_response_at(error, text, byte_offset))?
            {
                Some(parsed) => (omm_array_response(Ok(parsed), text, byte_offset)?, true),
                None => (empty(), false),
            }
        }
        CelestrakGpFormat::Kvn => {
            let recognizable = source_lines(text).iter().any(|line| matches!(
                crate::astro::ndm::classify(line.text),
                crate::astro::ndm::KvnLine::Assignment { key, .. } if omm::is_mandatory_omm_keyword(key)));
            (parse_gp_kvn(text), recognizable)
        }
        CelestrakGpFormat::Json | CelestrakGpFormat::JsonPretty => {
            let (parsed, recognizable) = omm::parse_json_array_with_structure(text)
                .map_err(|error| invalid_gp_response_at(error, text, 0))?;
            let recognizable = recognizable || parsed.spans.is_empty();
            (omm_array_response(Ok(parsed), text, 0)?, recognizable)
        }
        CelestrakGpFormat::Csv => {
            let recognizable = is_gp_csv_document(trimmed);
            let response = if recognizable {
                omm_array_response(
                    omm::parse_csv_array(trimmed),
                    text,
                    text.len() - text.trim_start().len(),
                )?
            } else {
                empty()
            };
            (response, recognizable)
        }
    };
    response_with_record_or_error(response, text, recognizable)
}

fn is_gp_csv_document(text: &str) -> bool {
    let header_end = text
        .as_bytes()
        .iter()
        .position(|byte| matches!(byte, b'\r' | b'\n'))
        .unwrap_or(text.len());
    text[..header_end]
        .split(',')
        .any(|column| omm::is_omm_keyword(column.trim().trim_matches('"')))
}

fn parse_gp_not_modified(body: &str) -> Option<DataCatalogError> {
    let words = body
        .split_whitespace()
        .scan(0usize, |search, word| {
            let relative = body[*search..].find(word)?;
            let start = *search + relative;
            *search = start + word.len();
            Some((start, *search, word))
        })
        .collect::<Vec<_>>();
    const PREFIX: &[&str] = &[
        "GP",
        "data",
        "has",
        "not",
        "updated",
        "since",
        "your",
        "last",
        "successful",
        "download",
        "of",
    ];
    if words.len() < PREFIX.len()
        || !words
            .iter()
            .zip(PREFIX)
            .all(|((_, _, actual), expected)| actual == expected)
    {
        return None;
    }
    let utc = words
        .iter()
        .position(|(_, _, word)| *word == "UTC." || *word == "UTC")?;
    let at = (PREFIX.len()..utc)
        .rev()
        .find(|index| words[*index].2 == "at");
    let (query, time) = at.map_or((None, None), |at| {
        let query_start = words[PREFIX.len() - 1].1;
        let query = &body[query_start..words[at].0];
        let query = query.trim_matches(char::is_whitespace);
        let time = body[words[at + 1].0..words[utc].1].trim_end_matches('.');
        (nonempty_owned_exact(query), nonempty_owned_exact(time))
    });
    Some(DataCatalogError::CelestrakGpNotModified {
        query,
        last_successful_download: time,
    })
}

fn nonempty_owned_exact(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_string())
}

fn invalid_gp_selector(selector: &'static str, value: &str) -> DataCatalogError {
    DataCatalogError::InvalidCelestrakGpSelector {
        selector,
        value: value.to_string(),
    }
}

fn invalid_gp_response(error: impl fmt::Display) -> DataCatalogError {
    DataCatalogError::InvalidCelestrakGpResponse {
        reason: error.to_string(),
        line: None,
        column: None,
    }
}

fn percent_encode_query_value(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(HEX[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

fn omm_array_response(
    parsed: Result<omm::OmmArray, omm::OmmError>,
    text: &str,
    byte_offset: usize,
) -> Result<CelestrakGpResponse, DataCatalogError> {
    let array = parsed.map_err(|error| invalid_gp_response_at(error, text, byte_offset))?;
    let mut skipped = array.skipped.into_iter().peekable();
    let mut response = CelestrakGpResponse {
        records: Vec::new(),
        rejected: Vec::new(),
    };
    let spans = array.spans;
    let mut accepted_spans = Vec::new();
    for (position, span) in spans.iter().enumerate() {
        let index = span.index;
        let record_start = byte_offset + span.byte_start;
        let start = if position == 0 { 0 } else { record_start };
        let end = spans
            .get(position + 1)
            .map_or(text.len(), |next| byte_offset + next.byte_start);
        let raw = &text[start..end];
        let line = omm::source_line_number(text, record_start);
        if let Some(item) = skipped.next_if(|item| item.index == index) {
            response.rejected.push(CelestrakGpRejectedRecord {
                record_index: index + 1,
                line_number: Some(line),
                reason: CelestrakGpRejectionReason::Omm(item.reason),
                raw: raw.to_string(),
            });
        } else {
            accepted_spans.push((index + 1, line, raw));
        }
    }
    // Every parser appends either an OMM or a skipped entry at the same point
    // that it appends its span, so these two sequences have equal lengths.
    if accepted_spans.len() != array.omms.len() || skipped.next().is_some() {
        return Err(invalid_gp_response(
            "inconsistent OMM records and source spans",
        ));
    }
    for ((record_index, line, raw), record) in accepted_spans.into_iter().zip(array.omms) {
        match validate_gp_omm(record, record_index, Some(line), raw) {
            Ok(record) => response.records.push(record),
            Err(reason) => {
                response.rejected.push(CelestrakGpRejectedRecord {
                    record_index,
                    line_number: Some(line),
                    reason,
                    raw: raw.to_string(),
                });
            }
        }
    }
    response.rejected.sort_by_key(|record| record.record_index);
    Ok(response)
}

fn invalid_gp_response_at(
    error: omm::OmmError,
    text: &str,
    byte_offset: usize,
) -> DataCatalogError {
    let excerpt = text.chars().take(160).collect::<String>();
    let reason = format!("{error}; response excerpt: {excerpt:?}");
    let position = match error {
        omm::OmmError::MalformedDocument {
            byte_offset: Some(relative),
            ..
        } => source_position(text, byte_offset.saturating_add(relative)),
        _ => None,
    };
    DataCatalogError::InvalidCelestrakGpResponse {
        reason,
        line: position.map(|value| value.0),
        column: position.map(|value| value.1),
    }
}

fn source_position(text: &str, byte_offset: usize) -> Option<(usize, usize)> {
    if byte_offset > text.len() || !text.is_char_boundary(byte_offset) {
        return None;
    }
    let lines = source_lines(text);
    let line = lines
        .iter()
        .find(|line| byte_offset >= line.start && byte_offset < line.end)
        .or_else(|| lines.last())?;
    if byte_offset == text.len() && line.start + line.text.len() < line.end {
        return Some((line.number + 1, 1));
    }
    let content_offset = byte_offset.min(line.start + line.text.len());
    let column = text[line.start..content_offset].chars().count() + 1;
    Some((line.number, column))
}

fn validate_gp_omm(
    record: omm::Omm,
    record_index: usize,
    line_number: Option<usize>,
    raw: &str,
) -> Result<CelestrakGpRecord, CelestrakGpRejectionReason> {
    crate::astro::sgp4::Satellite::from_omm(&record).map_err(|error| {
        CelestrakGpRejectionReason::Structural(CelestrakGpStructuralError::InvalidElementSet(error))
    })?;
    Ok(CelestrakGpRecord {
        record_index,
        line_number,
        raw: raw.to_string(),
        object_name: record.object_name.clone(),
        payload: CelestrakGpPayload::Omm(Box::new(record)),
    })
}

fn structural_rejection(
    record_index: usize,
    line_number: Option<usize>,
    raw: &str,
    reason: CelestrakGpStructuralError,
) -> CelestrakGpRejectedRecord {
    CelestrakGpRejectedRecord {
        record_index,
        line_number,
        reason: CelestrakGpRejectionReason::Structural(reason),
        raw: raw.to_string(),
    }
}

fn response_with_record_or_error(
    response: CelestrakGpResponse,
    body: &str,
    recognizable: bool,
) -> Result<CelestrakGpResponse, DataCatalogError> {
    if recognizable && response.records.is_empty() && response.rejected.is_empty() {
        Err(DataCatalogError::CelestrakGpDataNotFound)
    } else if recognizable || !response.records.is_empty() {
        Ok(response)
    } else {
        let excerpt = body.chars().take(160).collect::<String>();
        Err(invalid_gp_response(format_args!(
            "response contains no record in the requested format: {excerpt:?}"
        )))
    }
}

fn parse_gp_kvn(text: &str) -> CelestrakGpResponse {
    let lines = source_lines(text);
    let significant_start = lines
        .iter()
        .position(|line| !line.text.trim().is_empty())
        .unwrap_or(lines.len());
    let significant_end = lines
        .iter()
        .rposition(|line| !line.text.trim().is_empty())
        .map_or(significant_start, |index| index + 1);
    let lines = &lines[significant_start..significant_end];
    let markers: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(index, line)| {
            matches!(
                crate::astro::ndm::classify(line.text),
                crate::astro::ndm::KvnLine::Assignment {
                    key: "CCSDS_OMM_VERS",
                    ..
                }
            )
            .then_some(index)
        })
        .collect();
    let mut response = CelestrakGpResponse {
        records: Vec::new(),
        rejected: Vec::new(),
    };
    if markers.is_empty() {
        append_kvn_segment(&mut response, text, 1, 1);
        return response;
    }
    let marker_starts = markers
        .iter()
        .map(|marker| {
            let mut start = *marker;
            while start > 0 {
                match crate::astro::ndm::classify(lines[start - 1].text) {
                    crate::astro::ndm::KvnLine::Blank | crate::astro::ndm::KvnLine::Comment(_) => {
                        start -= 1
                    }
                    _ => break,
                }
            }
            start
        })
        .collect::<Vec<_>>();
    let mut record_index = 1;
    let first_start = marker_starts[0];
    if first_start > 0 {
        let end = lines[first_start].start;
        append_kvn_segment(&mut response, &text[..end], record_index, 1);
        record_index += 1;
    }
    for position in 0..markers.len() {
        let segment_line = marker_starts[position];
        let start = if record_index == 1 && position == 0 {
            0
        } else {
            lines[segment_line].start
        };
        let end = marker_starts
            .get(position + 1)
            .map_or(text.len(), |next| lines[*next].start);
        let start_line = crate::astro::ndm::source_line_number(text, start);
        append_kvn_segment(&mut response, &text[start..end], record_index, start_line);
        record_index += 1;
    }
    response
}

fn append_kvn_segment(
    response: &mut CelestrakGpResponse,
    raw: &str,
    record_index: usize,
    start_line: usize,
) {
    let first_line = source_lines(raw)
        .into_iter()
        .find(|line| !line.text.trim().is_empty())
        .map_or(start_line, |line| start_line + line.number - 1);
    match omm::parse_kvn(raw) {
        Err(reason) => {
            let line_number = omm_error_line(&reason, raw)
                .map(|relative| start_line + relative.saturating_sub(1));
            let line_number = line_number.or(Some(first_line));
            response.rejected.push(CelestrakGpRejectedRecord {
                record_index,
                line_number,
                reason: CelestrakGpRejectionReason::Omm(reason),
                raw: raw.to_string(),
            });
        }
        Ok(record) => append_validated_kvn(response, record, record_index, first_line, raw),
    }
}

fn append_validated_kvn(
    response: &mut CelestrakGpResponse,
    record: omm::Omm,
    record_index: usize,
    start_line: usize,
    raw: &str,
) {
    match validate_gp_omm(record, record_index, Some(start_line), raw) {
        Ok(record) => response.records.push(record),
        Err(reason) => response.rejected.push(CelestrakGpRejectedRecord {
            record_index,
            line_number: Some(start_line),
            reason,
            raw: raw.to_string(),
        }),
    }
}

fn parse_gp_tles(text: &str, format: CelestrakGpFormat) -> CelestrakGpResponse {
    let all = source_lines(text);
    let lines = all
        .iter()
        .filter(|line| !line.text.trim().is_empty())
        .copied()
        .collect::<Vec<_>>();
    let mut response = CelestrakGpResponse {
        records: Vec::new(),
        rejected: Vec::new(),
    };
    let mut cursor = 0;
    let mut record_index = 1;
    let mut segment_start = 0usize;
    while cursor < lines.len() {
        let group_size = tle_record_size(&lines, cursor, format);
        if !tle_record_candidate(&lines, cursor, format, false) {
            let next = (cursor + 1..lines.len())
                .find(|index| tle_record_candidate(&lines, *index, format, true))
                .unwrap_or(lines.len());
            let end = if next < lines.len() {
                lines[next].start
            } else {
                text.len()
            };
            response.rejected.push(structural_rejection(
                record_index,
                Some(lines[cursor].number),
                &text[segment_start..end],
                if format == CelestrakGpFormat::TwoLine
                    && lines[cursor..next]
                        .iter()
                        .all(|line| tle::element_line_label(line.text).is_none())
                {
                    CelestrakGpStructuralError::UnexpectedContent
                } else if lines.len() - cursor < group_size {
                    CelestrakGpStructuralError::IncompleteRecord
                } else {
                    CelestrakGpStructuralError::InvalidTleStructure
                },
            ));
            record_index += 1;
            cursor = next;
            segment_start = end;
            continue;
        }
        let group = &lines[cursor..cursor + group_size];
        let raw_end = if cursor + group_size == lines.len() {
            text.len()
        } else {
            group[group_size - 1].end
        };
        let raw = &text[segment_start..raw_end];
        let (name, line1, line2, line1_number) = if group_size == 2 {
            (
                None,
                group[0].text.trim(),
                group[1].text.trim(),
                group[0].number,
            )
        } else {
            let name_line = group[0].text.trim();
            let name = if format == CelestrakGpFormat::ThreeLine {
                name_line
                    .strip_prefix("0 ")
                    .or_else(|| (name_line == "0").then_some(""))
                    .unwrap_or(name_line)
            } else {
                name_line
            };
            (
                (!name.trim().is_empty()).then(|| name.trim().to_string()),
                group[1].text.trim(),
                group[2].text.trim(),
                group[1].number,
            )
        };
        let line2_number = group[group_size - 1].number;
        let parsed = tle::parse(line1, line2);
        let error_line = parsed.as_ref().err().map_or(line1_number, |error| {
            if tle::error_line(line1, line2, error) == 2 {
                line2_number
            } else {
                line1_number
            }
        });
        match parsed {
            Err(reason) => response.rejected.push(CelestrakGpRejectedRecord {
                record_index,
                line_number: Some(error_line),
                reason: CelestrakGpRejectionReason::Tle(reason),
                raw: raw.to_string(),
            }),
            Ok(parsed) => match parsed.elements.to_element_set() {
                Err(reason) => response.rejected.push(CelestrakGpRejectedRecord {
                    record_index,
                    line_number: Some(line1_number),
                    reason: CelestrakGpRejectionReason::Tle(reason),
                    raw: raw.to_string(),
                }),
                Ok(_) => response.records.push(CelestrakGpRecord {
                    record_index,
                    line_number: Some(group[0].number),
                    raw: raw.to_string(),
                    object_name: name,
                    payload: CelestrakGpPayload::Tle(Box::new(CelestrakTleRecord {
                        elements: parsed.elements,
                        line1: group[group_size - 2].text.to_string(),
                        line2: group[group_size - 1].text.to_string(),
                        checksum_warnings: parsed.checksum_warnings,
                    })),
                }),
            },
        }
        record_index += 1;
        cursor += group_size;
        segment_start = raw_end;
    }
    response
}

type SourceLine<'a> = crate::astro::ndm::PhysicalLine<'a>;

fn source_lines(text: &str) -> Vec<SourceLine<'_>> {
    crate::astro::ndm::physical_lines(text)
}

fn tle_record_candidate(
    lines: &[SourceLine<'_>],
    start: usize,
    format: CelestrakGpFormat,
    resynchronizing: bool,
) -> bool {
    let size = tle_record_size(lines, start, format);
    if start + size > lines.len() {
        return false;
    }
    if size == 3 {
        let name = lines[start].text.trim();
        if format == CelestrakGpFormat::ThreeLine && !(name == "0" || name.starts_with("0 ")) {
            return false;
        }
        if tle::element_line_label(name).is_some() {
            return false;
        }
    }
    let line1 = lines[start + size - 2].text.trim();
    let line2 = lines[start + size - 1].text.trim();
    let structural = line1.starts_with("1 ")
        && line2.starts_with("2 ")
        && line1.get(2..7).is_some()
        && line1.get(2..7) == line2.get(2..7);
    structural && (!resynchronizing || tle::parse(line1, line2).is_ok())
}

fn tle_record_size(lines: &[SourceLine<'_>], start: usize, format: CelestrakGpFormat) -> usize {
    if format == CelestrakGpFormat::TwoLine
        || (format == CelestrakGpFormat::Tle
            && tle::element_line_label(lines[start].text) == Some(1))
    {
        2
    } else {
        3
    }
}

fn omm_error_line(error: &omm::OmmError, raw: &str) -> Option<usize> {
    match error {
        omm::OmmError::MalformedLine { line, .. } => Some(*line),
        omm::OmmError::InvalidField {
            field: "civil datetime",
            ..
        } => kvn_field_line(raw, "EPOCH", false),
        omm::OmmError::InvalidField { field, .. } => kvn_field_line(raw, field, false),
        omm::OmmError::DuplicateField { field, .. } => kvn_field_line(raw, field, true),
        omm::OmmError::UnitMismatch { field, .. } => kvn_field_line(raw, field, false),
        omm::OmmError::Epoch(_) => kvn_field_line(raw, "EPOCH", false),
        _ => None,
    }
}

fn kvn_field_line(raw: &str, field: &str, last: bool) -> Option<usize> {
    let mut matches = source_lines(raw).into_iter().filter_map(|line| {
        line.text
            .trim_start()
            .strip_prefix(field)
            .is_some_and(|rest| rest.trim_start().starts_with('='))
            .then_some(line.number)
    });
    if last {
        matches.next_back()
    } else {
        matches.next()
    }
}

/// Filename for a CelesTrak space-weather product.
#[must_use]
pub const fn space_weather_filename(product: SpaceWeatherProduct) -> &'static str {
    match product {
        SpaceWeatherProduct::All => "SW-All.csv",
        SpaceWeatherProduct::Last5Years => "SW-Last5Years.csv",
    }
}

/// Build the CelesTrak archive URL for a space-weather product.
#[must_use]
pub fn space_weather_archive_url(product: SpaceWeatherProduct) -> String {
    format!(
        "{}/{}",
        CELESTRAK_SPACE_WEATHER_SOURCE.root_url,
        space_weather_filename(product)
    )
}

/// Build the cache relative path for a space-weather product.
#[must_use]
pub fn space_weather_cache_relpath(product: SpaceWeatherProduct) -> String {
    format!("space-weather/{}", space_weather_filename(product))
}

/// Filename for an Earth-orientation or leap-second product.
#[must_use]
pub const fn earth_orientation_filename(product: EarthOrientationProduct) -> &'static str {
    match product {
        EarthOrientationProduct::Finals2000AAll => "finals2000A.all",
        EarthOrientationProduct::Finals2000ADaily => "finals2000A.daily",
        EarthOrientationProduct::FinalsAll => "finals.all",
        EarthOrientationProduct::Eop20C04 => "eopc04.1962-now",
        EarthOrientationProduct::Eop14C04 => "224_EOP_C04_14.62-NOW.IAU2000A224.txt",
        EarthOrientationProduct::IersLeapSecondsList
        | EarthOrientationProduct::IanaLeapSecondsList => "leap-seconds.list",
        EarthOrientationProduct::IersLeapSecondDat => "Leap_Second.dat",
        EarthOrientationProduct::UsnoTaiUtcDat => "tai-utc.dat",
    }
}

/// Official HTTPS URL for an Earth-orientation or leap-second product.
#[must_use]
pub const fn earth_orientation_archive_url(product: EarthOrientationProduct) -> &'static str {
    match product {
        EarthOrientationProduct::Finals2000AAll => {
            "https://datacenter.iers.org/data/9/finals2000A.all"
        }
        EarthOrientationProduct::Finals2000ADaily => {
            "https://maia.usno.navy.mil/ser7/finals2000A.daily"
        }
        EarthOrientationProduct::FinalsAll => "https://datacenter.iers.org/data/7/finals.all",
        EarthOrientationProduct::Eop20C04 => {
            "https://hpiers.obspm.fr/iers/eop/eopc04/eopc04.1962-now"
        }
        EarthOrientationProduct::Eop14C04 => {
            "https://datacenter.iers.org/data/latestVersion/224_EOP_C04_14.62-NOW.IAU2000A224.txt"
        }
        EarthOrientationProduct::IersLeapSecondsList => {
            "https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list"
        }
        EarthOrientationProduct::IanaLeapSecondsList => {
            "https://data.iana.org/time-zones/data/leap-seconds.list"
        }
        EarthOrientationProduct::IersLeapSecondDat => {
            "https://hpiers.obspm.fr/iers/bul/bulc/Leap_Second.dat"
        }
        EarthOrientationProduct::UsnoTaiUtcDat => "https://maia.usno.navy.mil/ser7/tai-utc.dat",
    }
}

/// Build the cache relative path for an Earth-orientation or leap-second product.
#[must_use]
pub fn earth_orientation_cache_relpath(product: EarthOrientationProduct) -> String {
    match product {
        EarthOrientationProduct::IersLeapSecondsList => "eop/iers/leap-seconds.list".to_string(),
        EarthOrientationProduct::IanaLeapSecondsList => "eop/iana/leap-seconds.list".to_string(),
        _ => format!("eop/{}", earth_orientation_filename(product)),
    }
}

/// Build the Skadi SRTM tile id, for example `N36W107`.
pub fn skadi_tile_id(lat_index: i32, lon_index: i32) -> Result<String, DataCatalogError> {
    validate_terrain_tile_index(lat_index, lon_index)?;
    let lat_hemi = if lat_index >= 0 { 'N' } else { 'S' };
    let lon_hemi = if lon_index >= 0 { 'E' } else { 'W' };
    Ok(format!(
        "{lat_hemi}{:02}{lon_hemi}{:03}",
        lat_index.abs(),
        lon_index.abs()
    ))
}

/// Build the Skadi latitude band directory, for example `N36`.
pub fn skadi_band(lat_index: i32) -> Result<String, DataCatalogError> {
    validate_terrain_lat_index(lat_index)?;
    let lat_hemi = if lat_index >= 0 { 'N' } else { 'S' };
    Ok(format!("{lat_hemi}{:02}", lat_index.abs()))
}

/// Build the Skadi SRTM archive URL for a tile.
pub fn skadi_archive_url(lat_index: i32, lon_index: i32) -> Result<String, DataCatalogError> {
    let band = skadi_band(lat_index)?;
    let tile_id = skadi_tile_id(lat_index, lon_index)?;
    Ok(format!(
        "{}/skadi/{}/{}.hgt{}",
        SKADI_SOURCE.root_url,
        band,
        tile_id,
        SKADI_SOURCE.compression.suffix()
    ))
}

/// Build the DTED tile filename read by the terrain module.
pub fn dted_tile_filename(lat_index: i32, lon_index: i32) -> Result<String, DataCatalogError> {
    validate_terrain_tile_index(lat_index, lon_index)?;
    Ok(format!(
        "{}_{}{}",
        terrain::format_lat(lat_index),
        terrain::format_lon(lon_index),
        terrain::DTED_SUFFIX
    ))
}

/// Build the DTED ten-degree cache block directory read by the terrain module.
pub fn dted_block_dir(lat_index: i32, lon_index: i32) -> Result<String, DataCatalogError> {
    validate_terrain_tile_index(lat_index, lon_index)?;
    Ok(terrain::terrain_block_dir(lat_index, lon_index))
}

/// Build the DTED cache relative path read by the terrain module.
pub fn dted_cache_relpath(lat_index: i32, lon_index: i32) -> Result<String, DataCatalogError> {
    Ok(format!(
        "{}/{}",
        dted_block_dir(lat_index, lon_index)?,
        dted_tile_filename(lat_index, lon_index)?
    ))
}

/// Parse a Skadi SRTM tile id into `(lat_index, lon_index)`.
pub fn parse_skadi_tile_id(id: &str) -> Result<(i32, i32), DataCatalogError> {
    let bytes = id.as_bytes();
    if bytes.len() != 7
        || !matches!(bytes[0], b'N' | b'S')
        || !matches!(bytes[3], b'E' | b'W')
        || !bytes[1..3].iter().all(u8::is_ascii_digit)
        || !bytes[4..7].iter().all(u8::is_ascii_digit)
    {
        return Err(DataCatalogError::InvalidTileId(id.to_string()));
    }

    let lat_abs = id[1..3]
        .parse::<i32>()
        .map_err(|_| DataCatalogError::InvalidTileId(id.to_string()))?;
    let lon_abs = id[4..7]
        .parse::<i32>()
        .map_err(|_| DataCatalogError::InvalidTileId(id.to_string()))?;
    if (bytes[0] == b'S' && lat_abs == 0) || (bytes[3] == b'W' && lon_abs == 0) {
        return Err(DataCatalogError::InvalidTileId(id.to_string()));
    }

    let lat_index = if bytes[0] == b'N' { lat_abs } else { -lat_abs };
    let lon_index = if bytes[3] == b'E' { lon_abs } else { -lon_abs };
    validate_terrain_tile_index(lat_index, lon_index)?;
    Ok((lat_index, lon_index))
}

/// Derive the terrain tile index covering a latitude/longitude coordinate.
pub fn terrain_tile_index(lat_deg: f64, lon_deg: f64) -> Result<(i32, i32), DataCatalogError> {
    if !lat_deg.is_finite()
        || !lon_deg.is_finite()
        || !(MIN_TERRAIN_LAT_DEG..=MAX_TERRAIN_LAT_DEG).contains(&lat_deg)
        || !(MIN_TERRAIN_LON_DEG..=MAX_TERRAIN_LON_DEG).contains(&lon_deg)
    {
        return Err(DataCatalogError::InvalidCoordinate {
            lat_deg_bits: lat_deg.to_bits(),
            lon_deg_bits: lon_deg.to_bits(),
        });
    }

    let (mut lat_index, mut lon_index) = terrain::terrain_grid(lon_deg, lat_deg);
    if lat_index == MAX_TERRAIN_LAT_DEG as i32 {
        lat_index = MAX_TERRAIN_LAT_INDEX;
    }
    if lon_index == MAX_TERRAIN_LON_DEG as i32 {
        lon_index = MAX_TERRAIN_LON_INDEX;
    }
    validate_terrain_tile_index(lat_index, lon_index)?;
    Ok((lat_index, lon_index))
}

/// Convert decompressed SRTM1 HGT bytes into deterministic DTED `.dt2` bytes.
///
/// The HGT payload must be 3601 by 3601 big-endian `i16` samples in row-major
/// order. HGT rows run north to south; DTED data records are longitude columns
/// with postings south to north, so output posting `(i, j)` reads source sample
/// `hgt[r = 3600 - i][c = j]`. SRTM void samples (`-32768`) are written as the
/// DTED null value (all bits set), as MIL-PRF-89020B 3.10.9.1 requires of voids
/// in SRTM DTED, so terrain lookups report them as unknown elevations rather
/// than as sea level.
pub fn hgt_to_dted(
    lat_index: i32,
    lon_index: i32,
    hgt: &[u8],
) -> Result<Vec<u8>, HgtConversionError> {
    validate_hgt_tile_index(lat_index, lon_index)?;
    if hgt.len() != SRTM1_HGT_LEN {
        return Err(HgtConversionError::BadLength {
            expected: SRTM1_HGT_LEN,
            got: hgt.len(),
        });
    }

    let mut out = vec![0u8; DTED_SRTM1_LEN];
    out[..terrain::DATA_OFFSET].fill(b' ');
    out[0..4].copy_from_slice(b"UHL1");
    out[4..12].copy_from_slice(dted_coord_field(lon_index, true).as_bytes());
    out[12..20].copy_from_slice(dted_coord_field(lat_index, false).as_bytes());
    out[47..51].copy_from_slice(b"3601");
    out[51..55].copy_from_slice(b"3601");

    for lon_posting in 0..SRTM1_POSTINGS_PER_AXIS {
        let block_start = terrain::DATA_OFFSET + lon_posting * DTED_SRTM1_DATA_BLOCK_LEN;
        let checksum_start = block_start + DTED_SRTM1_DATA_BLOCK_LEN - 4;
        out[block_start] = terrain::DATA_SENTINEL;

        let count = (lon_posting as u32).to_be_bytes();
        out[block_start + 1..block_start + 4].copy_from_slice(&count[1..4]);
        out[block_start + 4..block_start + 6].copy_from_slice(&(lon_posting as u16).to_be_bytes());
        out[block_start + 6..block_start + 8].copy_from_slice(&0u16.to_be_bytes());

        for lat_posting in 0..SRTM1_POSTINGS_PER_AXIS {
            let hgt_row = SRTM1_POSTINGS_PER_AXIS - 1 - lat_posting;
            let hgt_sample_start = 2 * (hgt_row * SRTM1_POSTINGS_PER_AXIS + lon_posting);
            let sample = i16::from_be_bytes([hgt[hgt_sample_start], hgt[hgt_sample_start + 1]]);
            let encoded = encode_dted_signed_magnitude(sample).to_be_bytes();
            let dted_sample_start = block_start + 8 + 2 * lat_posting;
            out[dted_sample_start..dted_sample_start + 2].copy_from_slice(&encoded);
        }

        let checksum = out[block_start..checksum_start]
            .iter()
            .fold(0i32, |acc, byte| acc + i32::from(*byte));
        out[checksum_start..checksum_start + 4].copy_from_slice(&checksum.to_be_bytes());
    }

    debug_assert_eq!(out.len(), 25_981_042);
    Ok(out)
}

/// Product pairs intentionally withheld because no open mirror is known.
#[must_use]
pub const fn no_open_mirrors() -> &'static [NoOpenMirrorProduct] {
    &NO_OPEN_MIRRORS
}

/// Confirm that a center/product pair has an open catalog mirror.
pub fn open_mirror(
    center: AnalysisCenter,
    product_type: ProductType,
) -> Result<(), DataCatalogError> {
    open_mirror_code(center.code(), product_type.code())
}

/// Confirm that a center/product code pair is not in the no-open-mirror list.
pub fn open_mirror_code(center: &str, product_type: &str) -> Result<(), DataCatalogError> {
    if NO_OPEN_MIRRORS
        .iter()
        .any(|entry| entry.center == center && entry.product_type == product_type)
    {
        Err(DataCatalogError::NoOpenMirror {
            center: center.to_string(),
            product_type: product_type.to_string(),
        })
    } else {
        Ok(())
    }
}

/// Look up a center's static catalog entry.
#[must_use]
pub fn center_catalog(center: AnalysisCenter) -> Option<&'static CenterCatalogEntry> {
    CATALOG.iter().find(|entry| entry.center == center)
}

// invariant: every AnalysisCenter enum variant represented by this catalog has
// exactly one static catalog entry.
#[allow(clippy::expect_used)]
fn required_center_catalog(center: AnalysisCenter) -> &'static CenterCatalogEntry {
    center_catalog(center).expect("catalog entry exists for enum variant")
}

/// Look up the convention for one center and product type.
pub fn product_convention(
    center: AnalysisCenter,
    product_type: ProductType,
) -> Result<&'static CenterProductConvention, DataCatalogError> {
    open_mirror(center, product_type)?;
    let entry = required_center_catalog(center);
    entry
        .products
        .iter()
        .find(|product| product.product_type == product_type)
        .ok_or(DataCatalogError::UnsupportedProduct {
            center,
            product_type,
        })
}

/// Return the solution class for a supported center/product family.
///
/// This product-aware API resolves the ambiguity in the legacy
/// [`AnalysisCenter::solution_class`] method. For example, IGS merged
/// broadcast navigation is [`SolutionClass::Broadcast`], while IGS combined
/// final SP3 is [`SolutionClass::Final`]. Unsupported combinations are
/// rejected before callers derive a filename or attempt acquisition.
pub fn product_solution_class(
    center: AnalysisCenter,
    product_type: ProductType,
) -> Result<SolutionClass, DataCatalogError> {
    product_convention(center, product_type)?;
    Ok(match (center, product_type) {
        (AnalysisCenter::Igs, ProductType::Sp3) => SolutionClass::Final,
        _ => center.solution_class(),
    })
}

/// Current default sampling token for a center/product pair.
///
/// This preserves the original date-free query and reports the current catalog
/// convention. Use [`default_sample_for_date`] when deriving a historical
/// product whose published cadence may have changed.
pub fn default_sample(
    center: AnalysisCenter,
    product_type: ProductType,
) -> Result<&'static str, DataCatalogError> {
    Ok(product_convention(center, product_type)?.default_sample)
}

/// Published default sampling token for a center/product pair on a date.
///
/// Most catalog families use one sampling token across their modeled history.
/// For issue-based products this date-only query represents the `0000` issue;
/// product construction uses its actual issue and can therefore select a
/// within-day transition. GFZ rapid and ultra-rapid SP3 and ESA ultra-rapid SP3
/// have cataloged cadence transitions.
pub fn default_sample_for_date(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
) -> Result<&'static str, DataCatalogError> {
    default_sample_for_product_issue(center, product_type, date, None)
}

/// GPS week number for a product date.
pub fn gps_week(date: ProductDate) -> Result<u32, DataCatalogError> {
    date.gps_week()
}

/// Day-of-year in `1..=366` for a product date.
#[must_use]
pub fn day_of_year(date: ProductDate) -> u16 {
    date.day_of_year()
}

/// Build a product specification for any center/product/date combination.
pub fn product(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    let sample = match sample {
        Some(sample) => sample,
        None => default_sample_for_product_issue(center, product_type, date, issue)?,
    };
    ProductSpec::new(center, product_type, date, sample, issue)
}

/// Build the canonical IGS long-name filename for a product.
pub fn canonical_filename(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
) -> Result<String, DataCatalogError> {
    product(center, product_type, date, sample, issue)?.canonical_filename()
}

/// Build the full archive URL for a product.
pub fn archive_url(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
) -> Result<String, DataCatalogError> {
    product(center, product_type, date, sample, issue)?.archive_url()
}

/// Build the exact identity for a catalog product.
pub fn product_identity(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
) -> Result<ProductIdentity, DataCatalogError> {
    product(center, product_type, date, sample, issue)?.identity()
}

/// Resolve an explicit distributor for a catalog product.
pub fn distribution_location(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
    source: DistributionSource,
) -> Result<DistributionLocation, DataCatalogError> {
    product(center, product_type, date, sample, issue)?.distribution_location(source)
}

/// Resolve one explicit distributor from a complete exact product identity.
///
/// Unlike [`distribution_location`], this retains the already validated exact
/// center, date, issue, cadence, span, and filename carried by `identity`
/// instead of reconstructing a default product specification. The function
/// performs no network or file IO.
pub fn distribution_location_for_identity(
    identity: &ProductIdentity,
    source: DistributionSource,
) -> Result<DistributionLocation, DataCatalogError> {
    identity.validate()?;
    match source {
        DistributionSource::Direct => {
            let convention = product_convention(identity.analysis_center, identity.family)?;
            if uses_legacy_igs_final_name(identity.analysis_center, identity.family, identity.date)?
            {
                return Err(DataCatalogError::UnsupportedDistributionEra {
                    source,
                    center: identity.analysis_center,
                    product_type: identity.family,
                    date: identity.date,
                });
            }
            let entry = required_center_catalog(identity.analysis_center);
            let compression = product_archive_compression(
                identity.analysis_center,
                identity.family,
                identity.date,
                convention.compression,
            )?;
            let url = format!(
                "{}/{}/{}{}",
                entry.root_url,
                product_dir_path(identity.analysis_center, convention.layout, identity.date)?,
                identity.official_filename,
                compression.suffix()
            );
            Ok(DistributionLocation {
                source,
                original_url: Some(url),
                archive_filename: format!("{}{}", identity.official_filename, compression.suffix()),
                compression,
            })
        }
        DistributionSource::NasaCddis => {
            validate_cddis_distribution_era(identity)?;
            let compression = product_archive_compression(
                identity.analysis_center,
                identity.family,
                identity.date,
                ArchiveCompression::Gzip,
            )?;
            Ok(DistributionLocation {
                source,
                original_url: Some(cddis_archive_url(identity)?),
                archive_filename: format!("{}{}", identity.official_filename, compression.suffix()),
                compression,
            })
        }
        DistributionSource::LocalFile | DistributionSource::InMemory => Ok(DistributionLocation {
            source,
            original_url: None,
            archive_filename: identity.official_filename.clone(),
            compression: ArchiveCompression::None,
        }),
    }
}

/// Build the official NASA CDDIS HTTPS URL for an exact SP3 or IONEX identity.
///
/// CDDIS stores supported current SP3 products by GPS week and current IONEX
/// products by year/day-of-year. The decompressed official filename is
/// unchanged. Before GPS week 2238, only the modeled IGS combined-final legacy
/// short-name SP3 series has a verified mapping; unmodeled long-name SP3 and
/// IONEX identities are rejected. ESA's `ESA0MGNFIN` final SP3 line is not
/// projected onto CDDIS because no exact CDDIS mapping is cataloged for it.
pub fn cddis_archive_url(identity: &ProductIdentity) -> Result<String, DataCatalogError> {
    identity.validate()?;
    validate_cddis_distribution_era(identity)?;
    match identity.family {
        ProductType::Sp3 => {
            let compression = product_archive_compression(
                identity.analysis_center,
                identity.family,
                identity.date,
                ArchiveCompression::Gzip,
            )?;
            Ok(format!(
                "https://{CDDIS_ARCHIVE_HOST}/archive/gnss/products/{:04}/{}{}",
                identity.date.gps_week()?,
                identity.official_filename,
                compression.suffix()
            ))
        }
        ProductType::Ionex => Ok(format!(
            "https://{CDDIS_ARCHIVE_HOST}/archive/gnss/products/ionex/{}/{:03}/{}.gz",
            identity.date.year,
            identity.date.day_of_year(),
            identity.official_filename
        )),
        product_type => Err(DataCatalogError::UnsupportedDistribution {
            source: DistributionSource::NasaCddis,
            product_type,
        }),
    }
}

/// Build a clock product for a center and date.
pub fn mgex_clk(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    product(center, ProductType::Clk, date, sample, None)
}

/// Build a merged broadcast-navigation product for a center and date.
pub fn mgex_nav(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    product(center, ProductType::Nav, date, sample, None)
}

/// Build an IONEX product for a center and date.
pub fn mgex_ionex(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    product(center, ProductType::Ionex, date, sample, None)
}

/// Build the CODE rapid IONEX product for a date.
pub fn rapid_ionex(
    date: ProductDate,
    sample: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    product(
        AnalysisCenter::CodRap,
        ProductType::Ionex,
        date,
        sample,
        None,
    )
}

/// Day offset for predicted IONEX aliases.
#[must_use]
pub const fn predicted_day_offset(center: AnalysisCenter) -> i64 {
    match center {
        AnalysisCenter::CodPrd2 => 1,
        _ => 0,
    }
}

/// Build a CODE predicted IONEX product for a target date.
pub fn predicted_ionex(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    match center {
        AnalysisCenter::CodPrd1 | AnalysisCenter::CodPrd2 => {
            let target = date.add_days(predicted_day_offset(center))?;
            product(center, ProductType::Ionex, target, sample, None)
        }
        other => Err(DataCatalogError::UnsupportedProduct {
            center: other,
            product_type: ProductType::Ionex,
        }),
    }
}

/// Build an SP3 product for a center and date.
pub fn mgex_sp3(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    product(center, ProductType::Sp3, date, sample, None)
}

/// Build the OPS SP3 product of a center with several issues a day, for a date and
/// issue time.
pub fn ops_ultra_sp3(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    let issue = issue.unwrap_or("0000");
    product(center, ProductType::Sp3, date, sample, Some(issue))
}

/// Generate the officially cataloged SP3 locations for one issue of a center with
/// several issues a day.
///
/// The dated locations use only spans and sampling intervals evidenced for the
/// exact center, date, and issue. A second dated location is returned only for
/// an archive-observed overlap such as GFZ's 2021-05-15 `0000` issue. Moving
/// latest-product snapshots are not exact dated identities and are therefore
/// outside this API. Callers should try the next location only when the prior
/// URL is absent; transport and retry policy remain outside the pure core
/// catalog.
pub fn ultra_sp3_locations(
    center: AnalysisCenter,
    date: ProductDate,
    issue: &str,
) -> Result<Vec<UltraSp3Location>, DataCatalogError> {
    validate_issue_for_center(center, Some(issue))?;
    validate_product_date(center, ProductType::Sp3, date)?;
    match center {
        AnalysisCenter::IgsUlt
        | AnalysisCenter::CodUlt
        | AnalysisCenter::EsaUlt
        | AnalysisCenter::GfzUlt
        | AnalysisCenter::WumNrt => {}
        other => {
            return Err(DataCatalogError::UnsupportedProduct {
                center: other,
                product_type: ProductType::Sp3,
            })
        }
    };
    let default_sample =
        default_sample_for_product_issue(center, ProductType::Sp3, date, Some(issue))?;
    let mut samples = supported_samples(center, ProductType::Sp3, date, Some(issue))?.to_vec();
    samples.sort_by_key(|sample| *sample != default_sample);

    samples
        .into_iter()
        .map(|sample| {
            // Reuse the single-product catalog path so candidate enumeration
            // cannot drift from canonical filename, URL, identity, or
            // date-dependent compression derivation.
            let spec = ops_ultra_sp3(center, date, Some(sample), Some(issue))?;
            let identity = spec.identity()?;
            let filename = spec.canonical_filename()?;
            let url = spec.archive_url()?;
            let convention = product_convention(center, ProductType::Sp3)?;
            let compression = product_archive_compression(
                center,
                ProductType::Sp3,
                date,
                convention.compression,
            )?;
            Ok(UltraSp3Location {
                pattern: if sample == default_sample {
                    format!("primary_{}_{}", identity.span, sample)
                } else {
                    format!("alternate_{}_{}", identity.span, sample)
                },
                span: identity.span,
                sample: sample.to_string(),
                url,
                filename,
                compression,
            })
        })
        .collect()
}

/// Build an ultra-rapid OPS clock product for a date and issue time.
pub fn ops_ultra_clk(
    center: AnalysisCenter,
    date: ProductDate,
    sample: Option<&str>,
    issue: Option<&str>,
) -> Result<ProductSpec, DataCatalogError> {
    let issue = issue.unwrap_or("0000");
    product(center, ProductType::Clk, date, sample, Some(issue))
}

/// Select the latest SP3 issue of a center with listed issues at or before a target
/// time.
pub fn latest_ops_ultra_sp3(
    center: AnalysisCenter,
    target: ProductDateTime,
    sample: Option<&str>,
    available_issues: Option<&[UltraIssue]>,
) -> Result<ProductSpec, DataCatalogError> {
    let selected = latest_ultra_issue(center, target, available_issues)?;
    ops_ultra_sp3(center, selected.date, sample, Some(&selected.issue))
}

/// Candidate issues of a center with listed issues at or before a target time,
/// newest first.
pub fn ultra_issue_candidates(
    center: AnalysisCenter,
    target: ProductDateTime,
) -> Result<Vec<UltraIssue>, DataCatalogError> {
    let entry = required_center_catalog(center);
    let _ = product_convention(center, ProductType::Sp3)?;
    if entry.issues.is_empty() {
        return Err(DataCatalogError::UnsupportedProduct {
            center,
            product_type: ProductType::Sp3,
        });
    }
    validate_product_date(center, ProductType::Sp3, target.date)?;

    let mut candidates = Vec::new();
    for date in [target.date, target.date.add_days(-1)?] {
        match validate_product_date(center, ProductType::Sp3, date) {
            Ok(()) => {}
            Err(DataCatalogError::UnsupportedProductEra { .. }) => continue,
            Err(error) => return Err(error),
        }
        for issue in entry.issues.iter().rev() {
            if issue_ordering_minutes(date, issue)? <= target.ordering_minutes() {
                candidates.push(UltraIssue::new(date, issue)?);
            }
        }
    }
    Ok(candidates)
}

/// Latest issue of a center with listed issues at or before a target time.
pub fn latest_ultra_issue(
    center: AnalysisCenter,
    target: ProductDateTime,
    available_issues: Option<&[UltraIssue]>,
) -> Result<UltraIssue, DataCatalogError> {
    let candidates = ultra_issue_candidates(center, target)?;
    if candidates.is_empty() {
        return Err(DataCatalogError::NoUltraIssue);
    }
    if let Some(available) = available_issues {
        candidates
            .into_iter()
            .find(|candidate| {
                available
                    .iter()
                    .any(|issue| issue.date == candidate.date && issue.issue == candidate.issue)
            })
            .ok_or(DataCatalogError::NoAvailableUltraIssue)
    } else {
        Ok(candidates[0].clone())
    }
}

/// Ordered cross-line candidates for one predicted IONEX map date.
///
/// CODE publishes two predicted global ionosphere lines for every map date:
/// the one-day prediction `CODE/IONO/PRD/COD0OPSP0D_*` and the two-day
/// prediction `CODE/IONO/PRD/COD0OPSP1D_*`. The filename date is the map date
/// in both lines; they are distinct artifacts with distinct exact identities
/// and cache paths. Because the two-day line for map date `M` is produced a
/// day earlier than the one-day line, the two-day map for `M` is routinely
/// published while the one-day map for `M` is still absent whenever CODE runs
/// behind schedule.
///
/// This walk mirrors [`ultra_issue_candidates`]: it enumerates genuine
/// artifacts, ordered by preference (one-day first, two-day second), and the caller
/// acquires the first available one, cache-first. Hard rules:
///
/// - Every candidate is for the SAME map date. The walk never substitutes a
///   neighboring date's map; date fallback remains a separate, explicit
///   decision via [`gim_date_candidates`].
/// - Each candidate keeps its own exact identity ([`AnalysisCenter::CodPrd1`]
///   or [`AnalysisCenter::CodPrd2`] with its prediction horizon), so resolved
///   provenance names the line actually served and a cached two-day artifact
///   is never re-labelled as one-day.
/// - The walk is opt-in. A single-line request through [`predicted_ionex`]
///   keeps its fail-closed behavior.
///
/// Note the argument is the map date itself, unlike [`predicted_ionex`],
/// whose date argument is offset by [`predicted_day_offset`] for the two-day
/// line. A map date whose two-day production day falls outside the supported
/// calendar (its previous civil day is invalid) is rejected rather than
/// silently narrowed to one candidate.
pub fn predicted_ionex_line_candidates(
    map_date: ProductDate,
    sample: Option<&str>,
) -> Result<Vec<ProductSpec>, DataCatalogError> {
    let one_day = predicted_ionex(AnalysisCenter::CodPrd1, map_date, sample)?;
    let two_day_production_date = map_date.add_days(-1)?;
    let two_day = predicted_ionex(AnalysisCenter::CodPrd2, two_day_production_date, sample)?;
    // The same-map-date rule is the walk's contract, so it is enforced at
    // runtime in every build - not debug-asserted - even though only a
    // catalog bug could violate it.
    if one_day.date != map_date || two_day.date != map_date {
        return Err(DataCatalogError::InconsistentProductIdentity {
            field: "predicted_ionex_map_date",
        });
    }
    Ok(vec![one_day, two_day])
}

/// Candidate IONEX dates at or before a target date, newest first.
pub fn gim_date_candidates(
    center: AnalysisCenter,
    target: ProductDate,
    lookback: u32,
) -> Result<Vec<ProductDate>, DataCatalogError> {
    let _ = product_convention(center, ProductType::Ionex)?;
    let base = target.add_days(predicted_day_offset(center))?;
    // The calendar ends long before the largest `lookback`, so its value is not
    // the length to reserve.
    let mut out = Vec::new();
    for back in 0..=lookback {
        out.push(base.add_days(-i64::from(back))?);
    }
    Ok(out)
}

// --- Publication status -----------------------------------------------------
//
// Doctrine for this section, deliberate and load-bearing:
//
// - The purity split is the design, not an accident. Everything here -
//   listing parsing, newest-issue selection, listing-URL derivation, age
//   arithmetic - is pure and network-free, exactly like the rest of the
//   catalog. The one networked call composing these pieces lives in the
//   scoreboard (`sidereon-scoreboard::publication_status`), behind its
//   existing fetcher trait so tests inject recorded bodies. Do not "fix"
//   this by adding transport here: the purity boundary is what lets every
//   interface reuse these semantics with its own acquisition stack, and
//   what keeps CI free of live-network dependence.
// - `observed_at` stays verbatim archive text forever. The archives disagree
//   on format and time zone (Apache indexes report server-local wall time
//   with no zone, AIUB's CSV reports ISO-8601 UTC, FTP LIST reports
//   `Mon DD HH:MM` with a year only for old files); parsing these into
//   instants would fabricate precision the archive never published. Lag
//   arithmetic therefore uses the filename's nominal issue epoch
//   ([`published_issue_age_minutes`]), which IS well-defined, and callers
//   who want the archive's own text get it untouched.
//
/// One object observed in an archive listing.
///
/// `path` is the object path exactly as the listing reported it: a bare
/// filename for an HTML autoindex or FTP directory listing, a slash-separated
/// archive path for a whole-tree listing such as AIUB's `full_listing.csv`.
/// `observed_at` is the archive-reported modification text, verbatim; archives
/// disagree on format and time zone, so Sidereon never reinterprets it (see
/// the section doctrine above).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedObject {
    /// Object path as listed.
    pub path: String,
    /// Archive-reported modification text, verbatim, when the listing has one.
    pub observed_at: Option<String>,
}

/// Newest published issue of one center + product line, as evidenced by an
/// archive listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedProduct {
    /// Product date encoded by the newest published official filename.
    pub date: ProductDate,
    /// `HHMM` issue time encoded by that filename.
    pub issue: String,
    /// Official filename without transport compression suffix.
    pub filename: String,
    /// Archive-reported publication text for that object, verbatim.
    pub observed_at: Option<String>,
}

/// Position index backing archive-listing deduplication.
///
/// Keyed by the hash of the path rather than by an owned copy of it, so a
/// 426k-row listing does not pay for a second copy of every archive path. A
/// hash is not an identity: every candidate is confirmed against the actual
/// stored path, so two distinct paths that hash alike remain distinct objects
/// and only a genuine repeat is merged.
#[derive(Default)]
struct ListingIndex {
    buckets: HashMap<u64, Vec<u32>>,
}

impl ListingIndex {
    /// Record `path`, or merge it into the first occurrence already recorded.
    ///
    /// The first occurrence keeps its output position. A later duplicate only
    /// supplies `observed_at` when the first occurrence lacks one; it never
    /// overwrites an `observed_at` already present.
    fn push(
        &mut self,
        seen: &mut Vec<PublishedObject>,
        hash_of: fn(&str) -> u64,
        path: String,
        observed_at: Option<String>,
    ) {
        let candidates = self.buckets.entry(hash_of(&path)).or_default();
        if let Some(&at) = candidates
            .iter()
            .find(|&&at| seen[at as usize].path == path)
        {
            let existing = &mut seen[at as usize];
            if existing.observed_at.is_none() {
                existing.observed_at = observed_at;
            }
        } else {
            candidates.push(seen.len() as u32);
            seen.push(PublishedObject { path, observed_at });
        }
    }
}

fn default_path_hash(path: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    hasher.finish()
}

/// Parse the object entries out of an archive listing body.
///
/// Dialect detection is closed: the body must classify as exactly one of the
/// listing surfaces the catalog's archives actually serve, each verified live
/// on 2026-08-04 and recorded as a fixture, and a body that fits none of them
/// is [`DataCatalogError::UnrecognizedArchiveListing`] - never a best-effort
/// empty result. An error page, a login interstitial, or a format change at
/// an archive must surface as "this is not a listing I understand", because a
/// silent empty parse is indistinguishable from "nothing published" and would
/// convert an archive change into a false publication-gap report.
///
/// - Apache `<pre>` autoindex and its older table flavor (GFZ
///   `isdc-data.gfz.de`, BKG `igs.bkg.bund.de`) and the ESA XHTML table
///   autoindex (`navigation-office.esa.int`): recognized by the autoindex
///   `Index of` marker; objects are relative anchors, with the row's
///   `YYYY-MM-DD HH:MM` text captured verbatim.
/// - AIUB whole-tree CSV (`www.aiub.unibe.ch/download/full_listing.csv`):
///   `path;bytes;ISO-8601;md5` rows; every non-empty row must fit that
///   grammar.
/// - Anonymous-FTP `LIST` output (WHU `igs.gnsswhu.cn`): Unix `ls -l` rows
///   (an optional leading `total` line allowed); every other non-empty row
///   must fit that grammar.
///
/// Within a recognized dialect, rows that by the dialect's own rules do not
/// name an object (parent links, sort links, directories, symlinks) are
/// skipped. The result preserves nothing but object paths and verbatim
/// modification text; interpretation belongs to
/// [`newest_published_product`].
pub fn parse_archive_listing(body: &str) -> Result<Vec<PublishedObject>, DataCatalogError> {
    let mut seen: Vec<PublishedObject> = Vec::new();
    // Listings are large (AIUB's whole-tree CSV is ~426k rows) and a row may
    // repeat a path already listed. Deduplicating by scanning `seen` is
    // quadratic and takes minutes on that listing, so each path's position is
    // indexed instead. `seen` still carries listing order; the index only
    // answers "have I already pushed this path, and where".
    //
    // The index is keyed by the path's hash rather than by an owned copy of
    // the path, so a 426k-row listing does not pay for a second copy of every
    // archive path. A hash is not an identity: each candidate is confirmed by
    // comparing the actual path, so two distinct paths that hash alike stay
    // distinct objects.
    let mut positions: ListingIndex = ListingIndex::default();
    let mut push = |path: String, observed_at: Option<String>| {
        positions.push(&mut seen, default_path_hash, path, observed_at);
    };
    let unrecognized = |reason: &str| DataCatalogError::UnrecognizedArchiveListing {
        reason: reason.to_string(),
    };

    let non_empty: Vec<&str> = body
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .collect();
    if non_empty.is_empty() {
        return Err(unrecognized("empty body"));
    }
    let has_markup = body.contains('<');

    // AIUB whole-tree CSV.
    if !has_markup && non_empty[0].matches(';').count() >= 3 {
        for line in &non_empty {
            if line.matches(';').count() < 3 {
                return Err(unrecognized("CSV row without its four fields"));
            }
            let mut fields = line.split(';');
            let (Some(path), Some(_bytes), Some(observed)) =
                (fields.next(), fields.next(), fields.next())
            else {
                return Err(unrecognized("CSV row without its four fields"));
            };
            if path.is_empty() {
                return Err(unrecognized("CSV row without an archive path"));
            }
            // A space is legal path content: `;` is the field delimiter, so
            // the four-field structure above is the malformed-row signal.
            // AIUB's live whole-tree listing carries unrelated objects with
            // spaces in their names (conference PDFs, tarballs); rejecting
            // them rejected the entire 426k-row listing. They are ordinary
            // listed objects that simply never match a product filename.
            // Directory rows carry `-1` sentinels and a trailing slash.
            if path.ends_with('/') {
                continue;
            }
            let observed_at =
                (!observed.is_empty() && observed != "-1").then(|| observed.to_string());
            push(path.to_string(), observed_at);
        }
        return Ok(seen);
    }

    // Anonymous-FTP `LIST` (Unix `ls -l`) output.
    if !has_markup && non_empty[0].starts_with(['-', 'd', 'l']) {
        for (index, line) in non_empty.iter().enumerate() {
            if index == 0 && line.starts_with("total ") {
                continue;
            }
            let mode_shaped = line.len() > 10
                && line.starts_with(['-', 'd', 'l'])
                && line.as_bytes()[1..10]
                    .iter()
                    .all(|byte| matches!(byte, b'r' | b'w' | b'x' | b'-' | b's' | b't'));
            if !mode_shaped {
                return Err(unrecognized("FTP LIST row without a Unix mode field"));
            }
            // Directories and symlinks are not objects.
            if !line.starts_with('-') {
                continue;
            }
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 9 {
                return Err(unrecognized("FTP LIST file row without nine fields"));
            }
            push(fields[8..].join(" "), Some(fields[5..8].join(" ")));
        }
        return Ok(seen);
    }

    // HTML autoindex flavors, recognized by the shared `Index of` marker.
    if has_markup && body.contains("Index of") {
        for line in &non_empty {
            // Anchors, one or more per physical row. Sort links (`?C=`),
            // absolute parent links, and directories are not objects.
            let mut rest = *line;
            while let Some(start) = rest.find("<a href=\"") {
                rest = &rest[start + 9..];
                let Some(end) = rest.find('"') else { break };
                let target = &rest[..end];
                rest = &rest[end..];
                if target.is_empty()
                    || target.starts_with('?')
                    || target.starts_with('/')
                    || target.starts_with('#')
                    || target.contains("://")
                    || target.ends_with('/')
                {
                    continue;
                }
                let observed_at = find_listing_datetime(rest).map(str::to_string);
                push(target.to_string(), observed_at);
            }
        }
        return Ok(seen);
    }

    Err(unrecognized(if has_markup {
        "markup without an autoindex marker"
    } else {
        "no known listing grammar"
    }))
}

/// First `YYYY-MM-DD HH:MM` datetime text in the remainder of a listing row.
fn find_listing_datetime(rest: &str) -> Option<&str> {
    let bytes = rest.as_bytes();
    let is_digit = |index: usize| bytes.get(index).is_some_and(u8::is_ascii_digit);
    for start in 0..bytes.len().saturating_sub(15) {
        let shape_matches = is_digit(start)
            && is_digit(start + 1)
            && is_digit(start + 2)
            && is_digit(start + 3)
            && bytes[start + 4] == b'-'
            && is_digit(start + 5)
            && is_digit(start + 6)
            && bytes[start + 7] == b'-'
            && is_digit(start + 8)
            && is_digit(start + 9)
            && bytes[start + 10] == b' '
            && is_digit(start + 11)
            && is_digit(start + 12)
            && bytes[start + 13] == b':'
            && is_digit(start + 14)
            && is_digit(start + 15);
        if shape_matches {
            return Some(&rest[start..start + 16]);
        }
    }
    None
}

/// Archive path marker a listed object must carry to be attributed to a
/// catalog line whose filenames also appear elsewhere in the same tree.
const fn center_path_marker(center: AnalysisCenter) -> Option<&'static str> {
    match center {
        AnalysisCenter::CodPrd1 | AnalysisCenter::CodPrd2 => Some("/IONO/PRD/"),
        _ => None,
    }
}

fn object_matches_center(center: AnalysisCenter, path: &str) -> bool {
    match center_path_marker(center) {
        // Whole-tree paths must carry the line's archive directory; a bare
        // filename or a rolling root copy is never accepted.
        Some(marker) => {
            let slashed = format!("/{path}");
            slashed.contains(marker)
        }
        None => true,
    }
}

/// Newest published issue for one center + product line among listed objects.
///
/// An object counts only when its name is exactly the line's official
/// filename convention (token, span, catalog-supported sample, content code,
/// extension, and the line's archive-compression suffix) and, for the CODE
/// predicted ionosphere lines, when its listed path carries their archive
/// directory `CODE/IONO/PRD/` (CODE also keeps rolling copies of the newest
/// maps at the tree root, which are not the archived objects). The newest
/// object is selected by filename date and issue time; the archive-reported
/// modification text rides along verbatim.
///
/// `Ok(None)` means the listing was readable but contained no published
/// object of this line - the "nothing published here" answer, distinct from
/// an unreachable archive, which the transport layer reports instead.
pub fn newest_published_product(
    center: AnalysisCenter,
    product_type: ProductType,
    objects: &[PublishedObject],
) -> Result<Option<PublishedProduct>, DataCatalogError> {
    let convention = product_convention(center, product_type)?;
    let descriptor = product_type_convention(product_type);
    let suffix = format!(".{}", descriptor.extension);
    let tail = format!("_{}{}", descriptor.content_code, suffix);

    let mut newest: Option<(i64, PublishedProduct)> = None;
    for object in objects {
        if !object_matches_center(center, &object.path) {
            continue;
        }
        let listed_name = object.path.rsplit('/').next().unwrap_or(&object.path);
        let stripped = listed_name
            .strip_suffix(".gz")
            .or_else(|| listed_name.strip_suffix(".Z"))
            .unwrap_or(listed_name);
        let Some(after_token) = stripped
            .strip_prefix(convention.token)
            .and_then(|rest| rest.strip_prefix('_'))
        else {
            continue;
        };
        let Some(middle) = after_token.strip_suffix(&tail) else {
            continue;
        };
        let mut parts = middle.split('_');
        let (Some(block), Some(span), Some(sample), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if span != convention.span || block.len() != 11 || !block.is_ascii() {
            continue;
        }
        let (Ok(year), Ok(day_of_year)) = (block[0..4].parse::<i32>(), block[4..7].parse::<u16>())
        else {
            continue;
        };
        let issue = &block[7..11];
        let Ok(date) = product_date_from_year_day(year, day_of_year) else {
            continue;
        };
        if validate_issue(issue).is_err() {
            continue;
        }
        // The object must be one the catalog can re-derive for that date and
        // issue; anything else is not this line's product.
        let issue_argument = (!required_center_catalog(center).issues.is_empty()).then_some(issue);
        match product(center, product_type, date, Some(sample), issue_argument) {
            Ok(spec) => {
                if spec.canonical_filename()? != stripped {
                    continue;
                }
            }
            Err(_) => continue,
        }
        let ordering = issue_ordering_minutes(date, issue)?;
        let replace = newest
            .as_ref()
            .is_none_or(|(newest_ordering, _)| ordering > *newest_ordering);
        if replace {
            newest = Some((
                ordering,
                PublishedProduct {
                    date,
                    issue: issue.to_string(),
                    filename: stripped.to_string(),
                    observed_at: object.observed_at.clone(),
                },
            ));
        }
    }
    Ok(newest.map(|(_, product)| product))
}

/// Whole minutes from a published issue's nominal epoch to `now`.
///
/// This is the "N hours behind nominal" number for lag alerting: the newest
/// published issue's filename epoch compared with the caller's clock. It says
/// nothing about when the archive actually wrote the object; the verbatim
/// [`PublishedProduct::observed_at`] text carries that where the archive
/// exposes one.
pub fn published_issue_age_minutes(
    published: &PublishedProduct,
    now: ProductDateTime,
) -> Result<i64, DataCatalogError> {
    Ok(now.ordering_minutes() - issue_ordering_minutes(published.date, &published.issue)?)
}

/// Return the next catalog issue nominally due at or after `now`.
///
/// This is a pure catalog query. It performs no listing fetch and does not say
/// whether an archive has published the issue. The schedule rules are pinned
/// to the IGS product descriptions, the IGS Analysis Center Coordinator
/// schedule, and the relevant center descriptions in the committed nominal
/// schedule provenance fixture.
///
/// Rules represented here:
///
/// - IGS combined ultra-rapid SP3 is released 27 hours after the filename's
///   coverage start: 24 observed hours followed by the 03:00, 09:00, 15:00,
///   or 21:00 UTC release. Analysis-center ultra products use the 26 h 50 min
///   submission deadline. A two-day ultra identity names a 24-hour observed
///   interval followed by a 24-hour predicted interval.
/// - GFZ rapid SP3 and CLK use the daily 15:45 UTC analysis-center deadline for
///   the preceding UTC day. CODE rapid IONEX uses the published less-than-24 h
///   latency boundary, represented as 00:00 UTC following the map date.
/// - Final SP3 and CLK lines represent the newest daily identity in each weekly
///   batch. Analysis-center batches are due Wednesday at 05:00 UTC, 11 days
///   after the GPS week ends. The IGS combined final batch is due by Friday,
///   represented as 23:59:59 UTC, 13 days after the week ends. Final IONEX uses
///   the published approximately 11-day weekly latency, with a date-only
///   deadline represented as 23:59:59 UTC.
/// - CODE predicted IONEX is due at 00:00 UTC one or two days before its map
///   date, matching the line's cataloged prediction horizon.
///
/// Near-real-time WUM and broadcast navigation lines are outside these pinned
/// rules and return [`DataCatalogError::UnsupportedNominalSchedule`].
pub fn next_issue_due(
    center: AnalysisCenter,
    product_type: ProductType,
    now: ProductDateTime,
) -> Result<NominalIssue, DataCatalogError> {
    ProductDate::new(now.date.year, now.date.month, now.date.day)?;
    ProductDateTime::new(now.date, now.hour, now.minute, now.second)?;
    product_convention(center, product_type)?;
    if center == AnalysisCenter::WumNrt || product_type == ProductType::Nav {
        return Err(DataCatalogError::UnsupportedNominalSchedule {
            center,
            product_type,
        });
    }

    let mut next: Option<NominalIssue> = None;
    for offset_days in -28_i64..=42 {
        let Ok(identity_date) = now.date.add_days(offset_days) else {
            continue;
        };
        for candidate in nominal_issues_for_date(center, product_type, identity_date)? {
            if candidate.due_at < now {
                continue;
            }
            let replace = next.as_ref().is_none_or(|current| {
                candidate.due_at < current.due_at
                    || (candidate.due_at == current.due_at
                        && candidate.identity.official_filename
                            < current.identity.official_filename)
            });
            if replace {
                next = Some(candidate);
            }
        }
    }
    next.ok_or(DataCatalogError::DateOutOfRange)
}

fn nominal_issues_for_date(
    center: AnalysisCenter,
    product_type: ProductType,
    identity_date: ProductDate,
) -> Result<Vec<NominalIssue>, DataCatalogError> {
    let solution = product_solution_class(center, product_type)?;
    if solution == SolutionClass::Final && identity_date.gps_day_of_week()? != 6 {
        return Ok(Vec::new());
    }

    let entry = required_center_catalog(center);
    let issues: Vec<&str> = if matches!(solution, SolutionClass::UltraRapid) {
        entry.issues.to_vec()
    } else {
        vec!["0000"]
    };
    let mut out = Vec::with_capacity(issues.len());
    for issue in issues {
        let issue_argument = (!entry.issues.is_empty()).then_some(issue);
        let identity =
            match product_identity(center, product_type, identity_date, None, issue_argument) {
                Ok(identity) => identity,
                Err(DataCatalogError::UnsupportedProductEra { .. }) => continue,
                Err(error) => return Err(error),
            };
        let filename_epoch = ProductDateTime::new(
            identity_date,
            (issue_minutes(issue)? / 60) as u8,
            (issue_minutes(issue)? % 60) as u8,
            0,
        )?;
        let covers = nominal_coverage(&identity, filename_epoch)?;
        let due_at = nominal_due_at(center, product_type, solution, filename_epoch, covers)?;
        out.push(NominalIssue {
            identity,
            due_at,
            covers,
        });
    }
    Ok(out)
}

fn nominal_due_at(
    center: AnalysisCenter,
    product_type: ProductType,
    solution: SolutionClass,
    filename_epoch: ProductDateTime,
    covers: NominalCoverage,
) -> Result<ProductDateTime, DataCatalogError> {
    match solution {
        SolutionClass::UltraRapid => {
            let observed_until = covers
                .observed
                .ok_or(DataCatalogError::InconsistentProductIdentity {
                    field: "nominal_ultra_observed_coverage",
                })?
                .until;
            add_product_seconds(
                observed_until,
                if center == AnalysisCenter::IgsUlt {
                    3 * 3_600
                } else {
                    2 * 3_600 + 50 * 60
                },
            )
        }
        SolutionClass::Rapid if product_type == ProductType::Ionex => {
            add_product_seconds(filename_epoch, SECONDS_PER_DAY_I64)
        }
        SolutionClass::Rapid => {
            add_product_seconds(filename_epoch, SECONDS_PER_DAY_I64 + 15 * 3_600 + 45 * 60)
        }
        SolutionClass::Final if center == AnalysisCenter::Igs => add_product_seconds(
            filename_epoch,
            13 * SECONDS_PER_DAY_I64 + 23 * 3_600 + 59 * 60 + 59,
        ),
        SolutionClass::Final if product_type == ProductType::Ionex => add_product_seconds(
            filename_epoch,
            11 * SECONDS_PER_DAY_I64 + 23 * 3_600 + 59 * 60 + 59,
        ),
        SolutionClass::Final => {
            add_product_seconds(filename_epoch, 11 * SECONDS_PER_DAY_I64 + 5 * 3_600)
        }
        SolutionClass::Predicted => {
            let horizon = center.prediction_horizon_days().ok_or(
                DataCatalogError::UnsupportedNominalSchedule {
                    center,
                    product_type,
                },
            )?;
            add_product_seconds(filename_epoch, -i64::from(horizon) * SECONDS_PER_DAY_I64)
        }
        SolutionClass::NearRealTime | SolutionClass::Broadcast => {
            Err(DataCatalogError::UnsupportedNominalSchedule {
                center,
                product_type,
            })
        }
    }
}

fn nominal_coverage(
    identity: &ProductIdentity,
    filename_epoch: ProductDateTime,
) -> Result<NominalCoverage, DataCatalogError> {
    let content_offset_s = if identity.family == ProductType::Sp3 {
        let entry = required_center_catalog(identity.analysis_center);
        let issue = if entry.issues.is_empty() {
            None
        } else {
            identity.issue.as_deref()
        };
        sp3_content_start_convention(identity.analysis_center, identity.date, issue)?
            .content_start_offset_s()
    } else {
        0
    };
    let from = add_product_seconds(filename_epoch, content_offset_s)?;
    let duration_s = match identity.span.as_str() {
        "01D" => SECONDS_PER_DAY_I64,
        "02D" => 172_800,
        _ => {
            return Err(DataCatalogError::InconsistentProductIdentity {
                field: "nominal_coverage_span",
            })
        }
    };
    let until = add_product_seconds(from, duration_s)?;

    if identity.solution == SolutionClass::UltraRapid && duration_s == 172_800 {
        let split = add_product_seconds(from, SECONDS_PER_DAY_I64)?;
        Ok(NominalCoverage {
            observed: Some(NominalCoverageInterval { from, until: split }),
            predicted: Some(NominalCoverageInterval { from: split, until }),
        })
    } else if identity.solution == SolutionClass::Predicted {
        Ok(NominalCoverage {
            observed: None,
            predicted: Some(NominalCoverageInterval { from, until }),
        })
    } else {
        Ok(NominalCoverage {
            observed: Some(NominalCoverageInterval { from, until }),
            predicted: None,
        })
    }
}

fn add_product_seconds(
    datetime: ProductDateTime,
    seconds: i64,
) -> Result<ProductDateTime, DataCatalogError> {
    let total = datetime
        .ordering_seconds()
        .checked_add(seconds)
        .ok_or(DataCatalogError::DateOutOfRange)?;
    let jdn = total.div_euclid(SECONDS_PER_DAY_I64);
    let seconds_of_day = total.rem_euclid(SECONDS_PER_DAY_I64);
    ProductDateTime::new(
        product_date_from_jdn(jdn)?,
        u8::try_from(seconds_of_day / 3_600).map_err(|_| DataCatalogError::DateOutOfRange)?,
        u8::try_from((seconds_of_day % 3_600) / 60)
            .map_err(|_| DataCatalogError::DateOutOfRange)?,
        u8::try_from(seconds_of_day % 60).map_err(|_| DataCatalogError::DateOutOfRange)?,
    )
}

/// Archive listing URLs that can answer "what is the newest published issue"
/// for one center + product line, ordered newest-directory-first.
///
/// This is a bounded enumeration, not a poll: at most two URLs. Week-layout
/// archives get the week directory containing `around` plus the previous week
/// (a late archive may not have created the current week's directory yet -
/// the recorded 2026-08-04 BKG state). Year-layout archives are served
/// through AIUB's whole-tree CSV listing, one URL. The caller fetches in
/// order and interprets each body with [`parse_archive_listing`] and
/// [`newest_published_product`].
///
/// Transport note for callers wiring their own fetch: AIUB's listing URL
/// 302-redirects to its object store (the same redirect its product
/// downloads use), so the fetch must follow bounded redirects; treating the
/// 3xx as failure misreports every CODE line as unreachable. WUM listing
/// URLs are `ftp://` directory listings whose `LIST` text
/// [`parse_archive_listing`] parses directly.
pub fn publication_listing_urls(
    center: AnalysisCenter,
    product_type: ProductType,
    around: ProductDate,
) -> Result<Vec<String>, DataCatalogError> {
    let convention = product_convention(center, product_type)?;
    let entry = required_center_catalog(center);
    match convention.layout {
        ArchiveLayout::AiubCodeRoot
        | ArchiveLayout::AiubCodeYear
        | ArchiveLayout::AiubCodeMgexYear => {
            Ok(vec![format!("{}/full_listing.csv", entry.root_url)])
        }
        _ => {
            let current = format!(
                "{}/{}/",
                entry.root_url,
                product_dir_path(center, convention.layout, around)?
            );
            let previous_week_date = around.add_days(-7)?;
            let previous = format!(
                "{}/{}/",
                entry.root_url,
                product_dir_path(center, convention.layout, previous_week_date)?
            );
            let mut urls = vec![current];
            if !urls.contains(&previous) {
                urls.push(previous);
            }
            Ok(urls)
        }
    }
}

/// Index of the first candidate whose exact archive object is present among
/// listed objects.
///
/// This is the pure availability step of a candidate walk such as
/// [`predicted_ionex_line_candidates`]: candidates stay in preference order,
/// an object counts only when it is exactly the candidate's official archive
/// filename (with the line's compression suffix) on the candidate's line, and
/// the returned index preserves the candidate's own identity - resolved
/// provenance therefore names the line actually served.
pub fn resolve_first_published(
    candidates: &[ProductSpec],
    objects: &[PublishedObject],
) -> Result<Option<usize>, DataCatalogError> {
    for (index, candidate) in candidates.iter().enumerate() {
        let filename = candidate.canonical_filename()?;
        let convention = product_convention(candidate.center, candidate.product_type)?;
        let compression = product_archive_compression(
            candidate.center,
            candidate.product_type,
            candidate.date,
            convention.compression,
        )?;
        let archive_name = format!("{filename}{}", compression.suffix());
        // AIUB's short names repeat across its tree: the Bernese-format clock
        // files under `CODE_MGEX/BSWUSER52/<year>` carry the clock product's
        // `COM<week><day>.CLK.Z`. A listed path of a short-name CODE product
        // must therefore be the product's own; a bare filename is a listing
        // of that directory.
        let legacy_dir =
            if uses_legacy_code_name(candidate.center, candidate.product_type, candidate.date)? {
                Some(product_dir_path(
                    candidate.center,
                    convention.layout,
                    candidate.date,
                )?)
            } else {
                None
            };
        let found = objects.iter().any(|object| {
            if !object_matches_center(candidate.center, &object.path) {
                return false;
            }
            if let Some(dir) = legacy_dir.as_deref() {
                let listed = object.path.trim_start_matches('/');
                if listed.contains('/') {
                    return listed == format!("{dir}/{archive_name}")
                        || listed == format!("{dir}/{filename}");
                }
            }
            let listed_name = object.path.rsplit('/').next().unwrap_or(&object.path);
            listed_name == archive_name || listed_name == filename
        });
        if found {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

fn product_date_from_year_day(
    year: i32,
    day_of_year: u16,
) -> Result<ProductDate, DataCatalogError> {
    if day_of_year == 0 {
        return Err(DataCatalogError::DateOutOfRange);
    }
    ProductDate::new(year, 1, 1)?
        .add_days(i64::from(day_of_year) - 1)
        .and_then(|date| {
            if date.year == year {
                Ok(date)
            } else {
                Err(DataCatalogError::DateOutOfRange)
            }
        })
}

/// Build a daily station observation product.
pub fn station_obs(
    station: &str,
    date: ProductDate,
    sample: Option<&str>,
) -> Result<StationObservationSpec, DataCatalogError> {
    StationObservationSpec::new(station, date, sample.unwrap_or("30S"))
}

/// Build the canonical RINEX 3 CRINEX filename for a daily station observation.
pub fn station_obs_filename(
    station: &str,
    date: ProductDate,
    sample: &str,
) -> Result<String, DataCatalogError> {
    validate_station(station)?;
    validate_sample(sample)?;
    Ok(format!(
        "{}_R_{}_01D_{}_MO.crx",
        station,
        date_block(date, None),
        sample
    ))
}

/// Build the full BKG IGS archive URL for a daily station observation.
pub fn station_obs_url(
    station: &str,
    date: ProductDate,
    sample: &str,
) -> Result<String, DataCatalogError> {
    let filename = station_obs_filename(station, date, sample)?;
    Ok(format!(
        "https://igs.bkg.bund.de/root_ftp/IGS/{}/{}.gz",
        dir_path(ArchiveLayout::BkgObsYearDoy, date)?,
        filename
    ))
}

/// The transfer protocol for the daily station observation archive.
#[must_use]
pub const fn station_obs_protocol() -> ArchiveProtocol {
    ArchiveProtocol::Https
}

fn validate_terrain_lat_index(lat_index: i32) -> Result<(), DataCatalogError> {
    if (MIN_TERRAIN_LAT_INDEX..=MAX_TERRAIN_LAT_INDEX).contains(&lat_index) {
        Ok(())
    } else {
        Err(DataCatalogError::InvalidTileIndex {
            lat_index,
            lon_index: 0,
        })
    }
}

fn validate_terrain_tile_index(lat_index: i32, lon_index: i32) -> Result<(), DataCatalogError> {
    if (MIN_TERRAIN_LAT_INDEX..=MAX_TERRAIN_LAT_INDEX).contains(&lat_index)
        && (MIN_TERRAIN_LON_INDEX..=MAX_TERRAIN_LON_INDEX).contains(&lon_index)
    {
        Ok(())
    } else {
        Err(DataCatalogError::InvalidTileIndex {
            lat_index,
            lon_index,
        })
    }
}

fn validate_hgt_tile_index(lat_index: i32, lon_index: i32) -> Result<(), HgtConversionError> {
    if (MIN_TERRAIN_LAT_INDEX..=MAX_TERRAIN_LAT_INDEX).contains(&lat_index)
        && (MIN_TERRAIN_LON_INDEX..=MAX_TERRAIN_LON_INDEX).contains(&lon_index)
    {
        Ok(())
    } else {
        Err(HgtConversionError::InvalidTileIndex {
            lat_index,
            lon_index,
        })
    }
}

fn dted_coord_field(index: i32, is_longitude: bool) -> String {
    let hemi = match (is_longitude, index >= 0) {
        (true, true) => 'E',
        (true, false) => 'W',
        (false, true) => 'N',
        (false, false) => 'S',
    };
    format!("{:03}0000{hemi}", index.abs())
}

/// Raw DTED null (unknown elevation) posting, MIL-PRF-89020B 3.11.3.1.
const DTED_NULL_POSTING: u16 = 0xFFFF;

fn encode_dted_signed_magnitude(sample: i16) -> u16 {
    if sample == i16::MIN {
        DTED_NULL_POSTING
    } else if sample >= 0 {
        sample as u16
    } else {
        0x8000 | (-i32::from(sample) as u16)
    }
}

// invariant: every ProductType enum variant has a cataloged filename convention.
#[allow(clippy::expect_used)]
fn product_type_convention(product_type: ProductType) -> &'static ProductTypeConvention {
    PRODUCT_TYPE_CONVENTIONS
        .iter()
        .find(|descriptor| descriptor.product_type == product_type)
        .expect("product descriptor exists for enum variant")
}

const fn product_format(product_type: ProductType) -> ProductFormat {
    match product_type {
        ProductType::Sp3 => ProductFormat::Sp3,
        ProductType::Ionex => ProductFormat::Ionex,
        ProductType::Clk => ProductFormat::RinexClock,
        ProductType::Nav => ProductFormat::RinexNavigation,
    }
}

fn validate_official_filename(filename: &str) -> Result<(), DataCatalogError> {
    if filename.is_empty()
        || filename == "."
        || filename == ".."
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains('\0')
        || filename.contains("..")
    {
        Err(DataCatalogError::InvalidOfficialFilename(
            filename.to_string(),
        ))
    } else {
        Ok(())
    }
}

fn validate_product(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: &str,
    issue: Option<&str>,
) -> Result<&'static CenterProductConvention, DataCatalogError> {
    let convention = product_convention(center, product_type)?;
    validate_sample(sample)?;
    validate_issue_for_center(center, issue)?;
    validate_product_date(center, product_type, date)?;
    validate_catalog_sample(center, product_type, date, sample, issue)?;
    Ok(convention)
}

fn validate_catalog_sample(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    sample: &str,
    issue: Option<&str>,
) -> Result<(), DataCatalogError> {
    let supported = supported_samples_inner(center, product_type, date, issue)?;
    if supported.contains(&sample) {
        return Ok(());
    }
    Err(DataCatalogError::UnsupportedSample {
        center,
        product_type,
        sample: sample.to_string(),
    })
}

/// Officially evidenced sampling tokens for one exact catalog product.
///
/// Syntax alone is not publication evidence: this query reports only cadences
/// backed by the official product line for the selected center, family, date,
/// and issue. Constructors enforce the same result before deriving a filename,
/// URL, identity, or cache key.
///
/// For issue-based product lines, omitting `issue` selects the `0000` issue,
/// matching [`default_sample_for_date`]. Product construction itself still
/// requires an explicit issue.
pub fn supported_samples(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    issue: Option<&str>,
) -> Result<&'static [&'static str], DataCatalogError> {
    ProductDate::new(date.year, date.month, date.day)?;
    product_convention(center, product_type)?;
    validate_product_date(center, product_type, date)?;

    let entry = required_center_catalog(center);
    if entry.issues.is_empty() {
        validate_issue_for_center(center, issue)?;
    } else {
        validate_issue_for_center(center, Some(issue.unwrap_or("0000")))?;
    }
    supported_samples_inner(center, product_type, date, issue)
}

fn supported_samples_inner(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    issue: Option<&str>,
) -> Result<&'static [&'static str], DataCatalogError> {
    if uses_legacy_code_name(center, product_type, date)? {
        return Ok(match legacy_code_sample(product_type, date) {
            Some("15M") => &["15M"],
            Some("05M") => &["05M"],
            Some("30S") => &["30S"],
            Some("01D") => &["01D"],
            Some("02H") => &["02H"],
            Some("01H") => &["01H"],
            _ => &[],
        });
    }
    if product_type != ProductType::Sp3 {
        let convention = product_convention(center, product_type)?;
        return Ok(match convention.default_sample {
            "30S" => &["30S"],
            "01H" => &["01H"],
            "02H" => &["02H"],
            "01D" => &["01D"],
            _ => &[],
        });
    }

    Ok(match center {
        AnalysisCenter::Igs | AnalysisCenter::IgsUlt => &["15M"],
        AnalysisCenter::Esa
        | AnalysisCenter::Cod
        | AnalysisCenter::CodUlt
        | AnalysisCenter::WumNrt => &["05M"],
        AnalysisCenter::Gfz => {
            if date < GFZ_RAPID_5M_START_DATE {
                &["15M"]
            } else {
                &["05M"]
            }
        }
        AnalysisCenter::EsaUlt => {
            let issue = issue.unwrap_or("0000");
            let at_or_before_last_15m = date < ESA_ULTRA_15M_LAST_DATE
                || (date == ESA_ULTRA_15M_LAST_DATE
                    && issue_minutes(issue)? <= ESA_ULTRA_15M_LAST_ISSUE_MINUTES);
            if at_or_before_last_15m {
                &["15M"]
            } else {
                &["05M"]
            }
        }
        AnalysisCenter::GfzUlt => {
            if date < GFZ_ULTRA_15M_LAST_DATE {
                &["15M"]
            } else if date == GFZ_ULTRA_15M_LAST_DATE {
                if issue.unwrap_or("0000") == "0000" {
                    &["15M", "05M"]
                } else {
                    &["15M"]
                }
            } else {
                &["05M"]
            }
        }
        AnalysisCenter::CodRap | AnalysisCenter::CodPrd1 | AnalysisCenter::CodPrd2 => &[],
    })
}

fn validate_product_date(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
) -> Result<(), DataCatalogError> {
    // The official IGS rapid/final orbit combination began at GPS week 0730.
    // Earlier dates must not be assigned a syntactically plausible legacy
    // filename for a combined final product that did not yet exist.
    if center == AnalysisCenter::Igs
        && product_type == ProductType::Sp3
        && date.gps_week()? < IGS_COMBINED_FINAL_START_GPS_WEEK
    {
        return Err(DataCatalogError::UnsupportedProductEra {
            center,
            product_type,
            date,
        });
    }

    // Before week 2238 AIUB publishes CODE's final lines under short names
    // (`legacy_code_filename`): the MGEX orbits and clocks from 2014-01-01, the
    // final IONEX from 1995-01-01. Earlier dates have no product.
    if uses_legacy_code_name(center, product_type, date)? {
        let first = match product_type {
            ProductType::Ionex => CODE_LEGACY_IONEX_START_DATE,
            _ => CODE_LEGACY_MGEX_START_DATE,
        };
        if date < first {
            return Err(DataCatalogError::UnsupportedProductEra {
                center,
                product_type,
                date,
            });
        }
    }

    let start_date = match (center, product_type) {
        (AnalysisCenter::Esa, ProductType::Sp3 | ProductType::Clk) => {
            Some(ESA_FINAL_SERIES_START_DATE)
        }
        (AnalysisCenter::Gfz, ProductType::Sp3 | ProductType::Clk) => {
            Some(GFZ_RAPID_SERIES_START_DATE)
        }
        (AnalysisCenter::EsaUlt, ProductType::Sp3) => Some(ESA_ULTRA_SP3_START_DATE),
        (AnalysisCenter::GfzUlt, ProductType::Sp3) => Some(GFZ_ULTRA_SP3_START_DATE),
        (AnalysisCenter::WumNrt, ProductType::Sp3) => Some(WUM_NRT_SP3_START_DATE),
        _ => None,
    };
    let before_long_name_start = matches!(center, AnalysisCenter::IgsUlt | AnalysisCenter::CodUlt)
        && product_type == ProductType::Sp3
        && date.gps_week()? < IGS_LONG_FILENAME_START_GPS_WEEK;
    if before_long_name_start || start_date.is_some_and(|start| date < start) {
        return Err(DataCatalogError::UnsupportedProductEra {
            center,
            product_type,
            date,
        });
    }
    Ok(())
}

fn default_sample_for_product_issue(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    issue: Option<&str>,
) -> Result<&'static str, DataCatalogError> {
    ProductDate::new(date.year, date.month, date.day)?;
    let current = default_sample(center, product_type)?;
    validate_product_date(center, product_type, date)?;

    if uses_legacy_code_name(center, product_type, date)? {
        return legacy_code_sample(product_type, date).ok_or(
            DataCatalogError::UnsupportedProductEra {
                center,
                product_type,
                date,
            },
        );
    }
    if product_type != ProductType::Sp3 {
        return Ok(current);
    }
    match center {
        AnalysisCenter::Gfz if date < GFZ_RAPID_5M_START_DATE => Ok("15M"),
        AnalysisCenter::EsaUlt => {
            // A date-only query represents the 0000/start-of-day issue. Product
            // construction supplies the actual issue and therefore observes
            // the within-day transition on 2025-02-02.
            let issue = issue.unwrap_or("0000");
            validate_issue_for_center(center, Some(issue))?;
            let at_or_before_last_15m = date < ESA_ULTRA_15M_LAST_DATE
                || (date == ESA_ULTRA_15M_LAST_DATE
                    && issue_minutes(issue)? <= ESA_ULTRA_15M_LAST_ISSUE_MINUTES);
            if at_or_before_last_15m {
                Ok("15M")
            } else {
                Ok(current)
            }
        }
        AnalysisCenter::GfzUlt if date < GFZ_ULTRA_5M_START_DATE => Ok("15M"),
        _ => Ok(current),
    }
}

fn validate_cddis_distribution_era(identity: &ProductIdentity) -> Result<(), DataCatalogError> {
    let gps_week = identity.date.gps_week()?;
    let esa_mgex_final_sp3 =
        identity.analysis_center == AnalysisCenter::Esa && identity.family == ProductType::Sp3;
    // The Wuhan near-real-time hourly line is served from the WHU archive
    // only; no exact CDDIS mapping is cataloged for it, so it is not
    // projected onto CDDIS (same rule as the ESA `ESA0MGNFIN` line).
    if identity.analysis_center == AnalysisCenter::WumNrt {
        return Err(DataCatalogError::UnsupportedDistributionEra {
            source: DistributionSource::NasaCddis,
            center: identity.analysis_center,
            product_type: identity.family,
            date: identity.date,
        });
    }
    let unmodeled_pretransition_sp3 = identity.family == ProductType::Sp3
        && gps_week < IGS_LONG_FILENAME_START_GPS_WEEK
        && !uses_legacy_igs_final_name(identity.analysis_center, identity.family, identity.date)?;
    let unmodeled_pretransition_ionex =
        identity.family == ProductType::Ionex && gps_week < IGS_LONG_FILENAME_START_GPS_WEEK;
    if esa_mgex_final_sp3 || unmodeled_pretransition_sp3 || unmodeled_pretransition_ionex {
        Err(DataCatalogError::UnsupportedDistributionEra {
            source: DistributionSource::NasaCddis,
            center: identity.analysis_center,
            product_type: identity.family,
            date: identity.date,
        })
    } else {
        Ok(())
    }
}

fn validate_issue_for_center(
    center: AnalysisCenter,
    issue: Option<&str>,
) -> Result<(), DataCatalogError> {
    let entry = required_center_catalog(center);
    match (entry.issues.is_empty(), issue) {
        (true, None) => Ok(()),
        (true, Some(_)) => Err(DataCatalogError::UnexpectedIssue { center }),
        (false, None) => Err(DataCatalogError::MissingIssue { center }),
        (false, Some(issue)) => {
            validate_issue(issue)?;
            if entry.issues.contains(&issue) {
                Ok(())
            } else {
                Err(DataCatalogError::UnsupportedIssue {
                    center,
                    issue: issue.to_string(),
                })
            }
        }
    }
}

fn validate_sample(sample: &str) -> Result<(), DataCatalogError> {
    if validate_period_token(sample) {
        Ok(())
    } else {
        Err(DataCatalogError::InvalidSample(sample.to_string()))
    }
}

fn validate_span(span: &str) -> Result<(), DataCatalogError> {
    if validate_period_token(span) {
        Ok(())
    } else {
        Err(DataCatalogError::InvalidSpan(span.to_string()))
    }
}

fn validate_period_token(token: &str) -> bool {
    let bytes = token.as_bytes();
    if bytes.len() != 3 || !bytes[0].is_ascii_digit() || !bytes[1].is_ascii_digit() {
        return false;
    }
    let amount = u16::from(bytes[0] - b'0') * 10 + u16::from(bytes[1] - b'0');
    match bytes[2] {
        // Reject exact smaller-unit spellings where the public guideline
        // unambiguously provides the next sub-day unit. Do not normalize D to
        // W or L to Y: official IGS filenames use values such as 07D, and the
        // public convention treats those calendar-oriented units as valid.
        b'S' | b'M' => amount > 0 && amount % 60 != 0,
        b'H' => amount > 0 && amount % 24 != 0,
        b'D' | b'W' | b'L' | b'Y' => amount > 0,
        // IGS reserves 00U for an unspecified interval. Exact-SP3 validation
        // rejects it because it cannot represent a positive cadence.
        b'U' => amount == 0,
        _ => false,
    }
}

fn validate_issue(issue: &str) -> Result<(), DataCatalogError> {
    let bytes = issue.as_bytes();
    let valid_digits = bytes.len() == 4 && bytes.iter().all(u8::is_ascii_digit);
    if !valid_digits {
        return Err(DataCatalogError::InvalidIssue(issue.to_string()));
    }
    let hour = issue[0..2]
        .parse::<u8>()
        .map_err(|_| DataCatalogError::InvalidIssue(issue.to_string()))?;
    let minute = issue[2..4]
        .parse::<u8>()
        .map_err(|_| DataCatalogError::InvalidIssue(issue.to_string()))?;
    if hour <= 23 && minute <= 59 {
        Ok(())
    } else {
        Err(DataCatalogError::InvalidIssue(issue.to_string()))
    }
}

fn validate_station(station: &str) -> Result<(), DataCatalogError> {
    let bytes = station.as_bytes();
    let valid = bytes.len() == 9
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit());
    if valid {
        Ok(())
    } else {
        Err(DataCatalogError::InvalidStation(station.to_string()))
    }
}

fn issue_minutes(issue: &str) -> Result<u16, DataCatalogError> {
    validate_issue(issue)?;
    let hour = issue[0..2]
        .parse::<u16>()
        .map_err(|_| DataCatalogError::InvalidIssue(issue.to_string()))?;
    let minute = issue[2..4]
        .parse::<u16>()
        .map_err(|_| DataCatalogError::InvalidIssue(issue.to_string()))?;
    Ok(hour * 60 + minute)
}

fn issue_ordering_minutes(date: ProductDate, issue: &str) -> Result<i64, DataCatalogError> {
    Ok(date.julian_day_number() * 1_440 + i64::from(issue_minutes(issue)?))
}

fn date_block(date: ProductDate, issue: Option<&str>) -> String {
    format!(
        "{}{:03}{}",
        date.year,
        date.day_of_year(),
        issue.unwrap_or("0000")
    )
}

fn dir_path(layout: ArchiveLayout, date: ProductDate) -> Result<String, DataCatalogError> {
    Ok(match layout {
        ArchiveLayout::GfzRapidWeek => format!("rapid/w{}", date.gps_week()?),
        ArchiveLayout::GfzUltraWeek => format!("ultra/w{}", date.gps_week()?),
        ArchiveLayout::GpsWeek => date.gps_week()?.to_string(),
        ArchiveLayout::BkgProductsWeek => format!("products/{}", date.gps_week()?),
        ArchiveLayout::BkgBrdcYearDoy => {
            format!("BRDC/{}/{:03}", date.year, date.day_of_year())
        }
        ArchiveLayout::BkgObsYearDoy => format!("obs/{}/{:03}", date.year, date.day_of_year()),
        ArchiveLayout::AiubCodeMgexYear => format!("CODE_MGEX/CODE/{}", date.year),
        ArchiveLayout::AiubCodeYear => format!("CODE/{}", date.year),
        ArchiveLayout::AiubCodeRoot => "CODE".to_string(),
    })
}

/// Solution token of a sampled long filename.
///
/// CODE names each predicted ionosphere line by its lead in whole days before
/// the map date (`P0D` for the one-day line, `P1D` for the two-day line), so a
/// predicted identity with a prediction horizon takes its token from that
/// horizon. Every other solution class uses its fixed IGS token.
fn sampled_solution_token(
    solution: SolutionClass,
    prediction_horizon_days: Option<u8>,
) -> Result<String, DataCatalogError> {
    match (solution, prediction_horizon_days) {
        (SolutionClass::Predicted, Some(horizon)) => match horizon.checked_sub(1) {
            Some(lead) => Ok(format!("P{lead}D")),
            None => Err(DataCatalogError::InconsistentProductIdentity {
                field: "prediction_horizon_days",
            }),
        },
        (solution, _) => solution
            .filename_token()
            .map(str::to_string)
            .ok_or(DataCatalogError::InconsistentProductIdentity { field: "solution" }),
    }
}

fn product_dir_path(
    center: AnalysisCenter,
    layout: ArchiveLayout,
    date: ProductDate,
) -> Result<String, DataCatalogError> {
    match center {
        AnalysisCenter::CodPrd1 | AnalysisCenter::CodPrd2 => Ok("CODE/IONO/PRD".to_string()),
        _ => dir_path(layout, date),
    }
}

fn uses_legacy_igs_final_name(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
) -> Result<bool, DataCatalogError> {
    Ok(center == AnalysisCenter::Igs
        && product_type == ProductType::Sp3
        && date.gps_week()? < IGS_LONG_FILENAME_START_GPS_WEEK)
}

/// Campaign a sampled product line's long-name token states (`OPS`, `MGN`,
/// `MGX` in characters 5 to 7).
fn convention_campaign(convention: &CenterProductConvention) -> Option<ProductCampaign> {
    match convention.token.get(4..7) {
        Some("OPS") => Some(ProductCampaign::Operational),
        Some("MGN") => Some(ProductCampaign::MultiGnss),
        Some("MGX") => Some(ProductCampaign::MultiGnssExperiment),
        _ => None,
    }
}

/// Whether a CODE product takes AIUB's short name: the final orbit, clock and
/// IONEX lines before GPS week 2238.
fn uses_legacy_code_name(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
) -> Result<bool, DataCatalogError> {
    Ok(center == AnalysisCenter::Cod
        && matches!(
            product_type,
            ProductType::Sp3 | ProductType::Clk | ProductType::Ionex
        )
        && date.gps_week()? < CODE_LONG_FILENAME_START_GPS_WEEK)
}

/// AIUB's short name, without the `.Z` it is archived under, for a CODE final
/// product before GPS week 2238 (AIUB_AFTP.TXT, "CODE product files" and "Files
/// from the CODE MGEX processing"): the MGEX orbit `COM<week><day>.EPH` and
/// clock `COM<week><day>.CLK` under `CODE_MGEX/CODE/<year>`, and the final
/// IONEX `CODG<day-of-year>0.<yy>I` under `CODE/<year>`.
fn legacy_code_filename(
    product_type: ProductType,
    date: ProductDate,
) -> Result<String, DataCatalogError> {
    match product_type {
        ProductType::Sp3 => Ok(format!(
            "COM{:04}{}.EPH",
            date.gps_week()?,
            date.gps_day_of_week()?
        )),
        ProductType::Clk => Ok(format!(
            "COM{:04}{}.CLK",
            date.gps_week()?,
            date.gps_day_of_week()?
        )),
        ProductType::Ionex => Ok(format!(
            "CODG{:03}0.{:02}I",
            date.day_of_year(),
            date.year.rem_euclid(100)
        )),
        product_type => Err(DataCatalogError::UnsupportedProduct {
            center: AnalysisCenter::Cod,
            product_type,
        }),
    }
}

/// The sampling AIUB published for a short-name CODE product on `date`, from a
/// table of `(first date, sample)` runs in date order.
fn legacy_code_sample(product_type: ProductType, date: ProductDate) -> Option<&'static str> {
    let runs: &[(ProductDate, &'static str)] = match product_type {
        ProductType::Sp3 => &CODE_LEGACY_SP3_SAMPLES,
        ProductType::Clk => &CODE_LEGACY_CLK_SAMPLES,
        ProductType::Ionex => &CODE_LEGACY_IONEX_SAMPLES,
        _ => return None,
    };
    runs.iter()
        .rev()
        .find(|(first, _)| date >= *first)
        .map(|(_, sample)| *sample)
}

/// The short name of a legacy IGS final or CODE product, or `None` for a
/// product with an IGS long name.
fn legacy_filename(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
) -> Result<Option<String>, DataCatalogError> {
    if uses_legacy_igs_final_name(center, product_type, date)? {
        Ok(Some(format!(
            "igs{:04}{}.sp3",
            date.gps_week()?,
            date.gps_day_of_week()?
        )))
    } else if uses_legacy_code_name(center, product_type, date)? {
        legacy_code_filename(product_type, date).map(Some)
    } else {
        Ok(None)
    }
}

fn product_archive_compression(
    center: AnalysisCenter,
    product_type: ProductType,
    date: ProductDate,
    default: ArchiveCompression,
) -> Result<ArchiveCompression, DataCatalogError> {
    if uses_legacy_igs_final_name(center, product_type, date)?
        || uses_legacy_code_name(center, product_type, date)?
    {
        Ok(ArchiveCompression::UnixCompress)
    } else {
        Ok(default)
    }
}

fn product_date_from_jdn(jdn: i64) -> Result<ProductDate, DataCatalogError> {
    let (year, month, day) = civil_from_julian_day_number(jdn);
    let year = i32::try_from(year).map_err(|_| DataCatalogError::DateOutOfRange)?;
    let month = u8::try_from(month).map_err(|_| DataCatalogError::DateOutOfRange)?;
    let day = u8::try_from(day).map_err(|_| DataCatalogError::DateOutOfRange)?;
    ProductDate::new(year, month, day).map_err(|_| DataCatalogError::DateOutOfRange)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod content_start_tests {
    use super::*;

    #[test]
    fn gp_array_response_refuses_inconsistent_spans() {
        let mut array =
            omm::parse_json_array(include_str!("../tests/fixtures/omm/24876.json")).unwrap();
        array.spans.clear();
        assert!(matches!(omm_array_response(Ok(array), "[]", 0),
            Err(DataCatalogError::InvalidCelestrakGpResponse { reason, .. })
                if reason == "inconsistent OMM records and source spans"));
    }

    const GFZ_ISSUES: [&str; 8] = [
        "0000", "0300", "0600", "0900", "1200", "1500", "1800", "2100",
    ];

    fn date(year: i32, month: u8, day: u8) -> ProductDate {
        ProductDate::new(year, month, day).expect("test date")
    }

    fn offset(
        center: AnalysisCenter,
        product_date: ProductDate,
        sample: &str,
        issue: Option<&str>,
    ) -> i64 {
        let identity =
            product_identity(center, ProductType::Sp3, product_date, Some(sample), issue)
                .expect("cataloged SP3 identity");
        exact_sp3_content_start_offset_s(&identity).expect("content-start convention")
    }

    #[test]
    fn gfz_ultra_pre_transition_issues_start_one_day_before_filename_epoch() {
        for issue in GFZ_ISSUES {
            assert_eq!(
                offset(AnalysisCenter::GfzUlt, date(2022, 9, 6), "05M", Some(issue)),
                -86_400,
                "2022-09-06 issue {issue}"
            );
        }
    }

    #[test]
    fn gfz_ultra_transition_is_cataloged_per_issue() {
        let day_seven = [
            0, -86_400, -86_400, -86_400, -86_400, -86_400, -86_400, -86_400,
        ];
        let day_eight = [0, -86_400, -86_400, 0, 0, 0, 0, 0];

        for (product_day, expected) in [(7, day_seven), (8, day_eight)] {
            for (issue, expected_offset) in GFZ_ISSUES.iter().zip(expected) {
                assert_eq!(
                    offset(
                        AnalysisCenter::GfzUlt,
                        date(2022, 9, product_day),
                        "05M",
                        Some(issue)
                    ),
                    expected_offset,
                    "2022-09-{product_day:02} issue {issue}"
                );
            }
        }
    }

    #[test]
    fn gfz_ultra_post_transition_and_other_product_lines_use_filename_epoch() {
        for issue in GFZ_ISSUES {
            assert_eq!(
                offset(AnalysisCenter::GfzUlt, date(2022, 9, 9), "05M", Some(issue)),
                0,
                "2022-09-09 issue {issue}"
            );
        }

        let current = date(2026, 7, 20);
        let cases = [
            (AnalysisCenter::Igs, "15M", None),
            (AnalysisCenter::Esa, "05M", None),
            (AnalysisCenter::Cod, "05M", None),
            (AnalysisCenter::Gfz, "05M", None),
            (AnalysisCenter::IgsUlt, "15M", Some("1200")),
            (AnalysisCenter::CodUlt, "05M", Some("0000")),
            (AnalysisCenter::EsaUlt, "05M", Some("1800")),
            (AnalysisCenter::GfzUlt, "05M", Some("2100")),
        ];
        for (center, sample, issue) in cases {
            assert_eq!(offset(center, current, sample, issue), 0, "{center:?}");
        }
    }

    /// AIUB's short-name CODE MGEX orbits start at midnight of their filename
    /// day: every `COM<week><day>.EPH` header states that day at 00:00 and
    /// its GPS week and seconds of week.
    #[test]
    fn code_short_name_sp3_starts_at_its_filename_epoch() {
        for (product_date, sample) in [
            (date(2014, 1, 1), "15M"),
            (date(2017, 8, 6), "05M"),
            (date(2022, 11, 26), "05M"),
        ] {
            assert_eq!(
                offset(AnalysisCenter::Cod, product_date, sample, None),
                0,
                "{product_date:?}"
            );
        }
    }

    #[test]
    fn gfz_ultra_content_start_is_independent_of_its_cadence_transition() {
        assert_eq!(
            offset(
                AnalysisCenter::GfzUlt,
                date(2021, 5, 15),
                "15M",
                Some("0000")
            ),
            -86_400
        );
        assert_eq!(
            offset(
                AnalysisCenter::GfzUlt,
                date(2021, 5, 16),
                "05M",
                Some("0000")
            ),
            -86_400
        );
    }

    #[test]
    fn public_content_start_query_enforces_center_issue_rules() {
        assert_eq!(
            sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 7), Some("0130")),
            Err(DataCatalogError::UnsupportedIssue {
                center: AnalysisCenter::GfzUlt,
                issue: "0130".to_owned(),
            })
        );
        assert_eq!(
            sp3_content_start_convention(AnalysisCenter::Gfz, date(2022, 9, 7), Some("0000")),
            Err(DataCatalogError::UnexpectedIssue {
                center: AnalysisCenter::Gfz,
            })
        );
        assert_eq!(
            sp3_content_start_convention(AnalysisCenter::GfzUlt, date(2022, 9, 7), None),
            Err(DataCatalogError::MissingIssue {
                center: AnalysisCenter::GfzUlt,
            })
        );
    }

    /// Every path hashes to the same bucket here, which is the worst case a
    /// hash-keyed index can face. Distinct paths must still be distinct
    /// objects: the index confirms each candidate against the stored path, so
    /// a collision costs a comparison and never merges two archive objects.
    #[test]
    fn listing_index_keeps_distinct_paths_apart_under_total_hash_collision() {
        fn collide_everything(_path: &str) -> u64 {
            0
        }

        let mut seen: Vec<PublishedObject> = Vec::new();
        let mut index = ListingIndex::default();
        for (path, observed_at) in [
            ("CODE/a.SP3", None),
            ("CODE/b.SP3", Some("2026-01-02 03:04:05".to_string())),
            ("CODE/c.SP3", None),
        ] {
            index.push(&mut seen, collide_everything, path.to_string(), observed_at);
        }
        assert_eq!(seen.len(), 3, "distinct paths merged under collision");

        // A genuine repeat still merges, and still fills only an absent mtime.
        index.push(
            &mut seen,
            collide_everything,
            "CODE/a.SP3".to_string(),
            Some("2026-05-05 05:05:05".to_string()),
        );
        index.push(
            &mut seen,
            collide_everything,
            "CODE/b.SP3".to_string(),
            Some("2026-09-09 09:09:09".to_string()),
        );
        assert_eq!(seen.len(), 3, "repeat was not merged");

        let paths: Vec<&str> = seen.iter().map(|object| object.path.as_str()).collect();
        assert_eq!(paths, ["CODE/a.SP3", "CODE/b.SP3", "CODE/c.SP3"]);
        assert_eq!(seen[0].observed_at.as_deref(), Some("2026-05-05 05:05:05"));
        assert_eq!(seen[1].observed_at.as_deref(), Some("2026-01-02 03:04:05"));
        assert_eq!(seen[2].observed_at, None);
    }
}
