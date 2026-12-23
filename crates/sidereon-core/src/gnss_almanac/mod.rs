//! Sans-I/O SEM (`.al3`) and YUMA (`.alm`) GNSS almanac parsing, writing,
//! 1024-week rollover resolution, health interpretation, and Keplerian
//! position/clock evaluation.
//!
//! Supported formats:
//! - **SEM (`.al3`)**: USCG NAVCEN System Effectiveness Model ASCII almanac
//!   files (angles in semi-circles; inclination stored as offset from `0.3`
//!   semi-circles, scaled with IS-GPS-200 `pi = 3.1415926535898`).
//! - **YUMA (`.alm`)**: YUMA Proving Ground / USCG NAVCEN / QZSS Cabinet Office
//!   ASCII almanac files (angles in radians), including combined GPS + QZSS
//!   almanacs (`PRN 1..=32` GPS and `PRN 193..=202` QZSS) and caller-selected
//!   constellations (`Galileo`, `BeiDou`, `Navic`, `Qzss`, `Gps`).
//!
//! ## Week rollover
//!
//! Both SEM and YUMA conventionally store 10-bit week numbers modulo 1024
//! (for example GPS week 2450 is stored as `402`). Parsers never consult the
//! system clock; callers always supply a reference [`Instant`] or explicit
//! reference week, and [`resolve_week_rollover`] maps a modulo-1024 week to
//! the continuous week nearest the reference. Full continuous week numbers
//! (`>= 1024`) are preserved verbatim.
//!
//! ## Orbit and clock evaluation
//!
//! [`AlmanacRecord::satellite_state_at`] evaluates ECEF position and satellite
//! clock bias (`af0 + af1 * tk`) following RTKLIB `alm2pos` statement for
//! statement with portable `libm` transcendentals. Undefined or non-convergent
//! orbits return a typed [`AlmanacError`] rather than zeroes or NaN.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

mod eval;
mod sem;
mod yuma;

use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::scales::{
    tai_utc_offset_s, tdb_minus_tt_seconds, TDB_TCB_OFFSET_TDB0_S, TDB_TCB_RATE_L_B,
    TT_TCG_RATE_L_G,
};
use crate::astro::time::RtklibEpoch;
use crate::constants::SECONDS_PER_WEEK;
use crate::frame::ItrfPositionM;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::validate::FieldError;

pub use eval::AlmanacState;

/// IS-GPS-200 semi-circle to radian conversion factor (`pi` per IS-GPS-200 Table 20-IV
/// and RTKLIB `SC2RAD`).
#[allow(clippy::approx_constant)]
pub const SEMICIRCLE_TO_RAD: f64 = 3.141_592_653_589_8;

/// Nominal inclination offset in SEM almanac files (semi-circles; `0.3 * pi` = 54 deg).
pub const SEM_NOMINAL_INCLINATION_SEMICIRCLES: f64 = 0.3;

/// Seconds from the GPS time origin (1980-01-06 00:00:00 GPST) to J2000
/// (2000-01-01 12:00:00).
const GPS_ORIGIN_TO_J2000_S: i64 = 630_763_200;

/// Seconds from J2000 (2000-01-01 12:00:00) to the BeiDou time origin
/// (2006-01-01 00:00:00 BDT).
const J2000_TO_BDT_ORIGIN_S: i64 = 189_345_600;

/// Errors returned while parsing, validating, writing, or evaluating a GNSS almanac.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum AlmanacError {
    /// The input contained no almanac records or was empty.
    #[error("empty almanac input")]
    EmptyInput,
    /// Input bytes were not valid UTF-8.
    #[error("almanac input is not valid UTF-8")]
    InvalidUtf8,
    /// A line violated the expected SEM or YUMA syntax.
    #[error("malformed almanac line {line}: {reason}")]
    MalformedLine {
        /// One-based line number where the error occurred.
        line: usize,
        /// Static description of the syntax violation.
        reason: &'static str,
    },
    /// A required field was missing from a record.
    #[error("missing almanac field {field} in record {record}")]
    MissingField {
        /// One-based record index.
        record: usize,
        /// Name of the missing field.
        field: &'static str,
    },
    /// A typed field failed strict numeric parsing or range validation.
    #[error("malformed almanac field on line {line}: {error}")]
    MalformedField {
        /// One-based line number.
        line: usize,
        /// Underlying validation error.
        error: FieldError,
    },
    /// The SEM header record count did not match the number of parsed records.
    #[error("SEM record count mismatch: header declared {declared}, found {actual}")]
    RecordCountMismatch {
        /// Record count stated in line 1 of the SEM file.
        declared: usize,
        /// Actual number of satellite records present in the file.
        actual: usize,
    },
    /// A satellite PRN cannot be mapped into the target GNSS constellation.
    #[error("unsupported PRN {prn} for system {system:?}")]
    UnsupportedPrn {
        /// Raw PRN integer from the almanac file.
        prn: u16,
        /// Constellation context used to interpret the PRN.
        system: GnssSystem,
    },
    /// The caller-supplied reference time could not be converted into a non-negative GNSS week.
    #[error("invalid reference time: {reason}")]
    InvalidReferenceTime {
        /// Reason the reference epoch was rejected.
        reason: &'static str,
    },
    /// An orbital or clock parameter is non-finite or outside its physical domain.
    #[error("invalid almanac orbit parameter {field}: {reason}")]
    InvalidOrbit {
        /// Parameter name.
        field: &'static str,
        /// Reason the value is invalid.
        reason: &'static str,
    },
    /// Kepler's equation did not converge within the RTKLIB iteration limit.
    #[error("Kepler solver did not converge for {satellite}")]
    KeplerDidNotConverge {
        /// Satellite whose eccentric anomaly failed to converge.
        satellite: GnssSatelliteId,
    },
    /// Writing SEM failed because the records do not share a common header week/TOA or the title is invalid.
    #[error("cannot write SEM almanac: {reason}")]
    InvalidSemWrite {
        /// Reason the almanac cannot be represented in SEM format.
        reason: &'static str,
    },
}

/// Source format of a parsed GNSS almanac.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlmanacFormat {
    /// USCG NAVCEN SEM (`.al3`) format.
    Sem,
    /// YUMA (`.alm`) format.
    Yuma,
}

/// Options controlling constellation mapping and week-rollover modulus during
/// SEM/YUMA parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlmanacParseOptions {
    /// Default constellation for standard PRN numbers (`1..=32` for GPS, `1..=36`
    /// for Galileo, `1..=63` for BeiDou, `1..=14` for NavIC, `1..=10` or
    /// `193..=202` for QZSS). Defaults to [`GnssSystem::Gps`].
    pub default_system: GnssSystem,
    /// When `default_system` is [`GnssSystem::Gps`], automatically classify PRNs
    /// `193..=202` as [`GnssSystem::Qzss`] (`Q01..=Q10`), supporting combined
    /// GPS + QZSS YUMA files (`qgYYYYddd.alm`). Defaults to `true`.
    pub auto_detect_qzss_prns: bool,
    /// Week rollover cycle length used when the file stores a truncated week
    /// (`raw_week < rollover_modulus`). Defaults to `1024` (10-bit GPS week).
    pub rollover_modulus: u32,
}

impl Default for AlmanacParseOptions {
    fn default() -> Self {
        Self {
            default_system: GnssSystem::Gps,
            auto_detect_qzss_prns: true,
            rollover_modulus: 1024,
        }
    }
}

impl AlmanacParseOptions {
    /// Creates default options (`Gps`, `auto_detect_qzss_prns: true`,
    /// `rollover_modulus: 1024`).
    pub const fn new() -> Self {
        Self {
            default_system: GnssSystem::Gps,
            auto_detect_qzss_prns: true,
            rollover_modulus: 1024,
        }
    }

    /// Sets the default constellation for PRN resolution.
    pub const fn with_default_system(mut self, system: GnssSystem) -> Self {
        self.default_system = system;
        self
    }

    /// Sets whether PRNs `193..=202` auto-resolve to QZSS under a GPS default.
    pub const fn with_auto_detect_qzss_prns(mut self, enabled: bool) -> Self {
        self.auto_detect_qzss_prns = enabled;
        self
    }

    /// Sets the rollover cycle length (must be non-zero; defaults to `1024`).
    pub const fn with_rollover_modulus(mut self, modulus: u32) -> Self {
        self.rollover_modulus = modulus;
        self
    }
}

/// Options controlling week formatting when writing SEM or YUMA almanacs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct AlmanacWriteOptions {
    /// Emit week numbers modulo `1024` (matching USCG NAVCEN and QZSS archives)
    /// when `true`, or emit full continuous week numbers when `false`.
    /// Defaults to `true`.
    pub week_modulo_1024: bool,
}

impl Default for AlmanacWriteOptions {
    fn default() -> Self {
        Self {
            week_modulo_1024: true,
        }
    }
}

impl AlmanacWriteOptions {
    /// Creates default write options (`week_modulo_1024: true`).
    pub const fn new() -> Self {
        Self {
            week_modulo_1024: true,
        }
    }

    /// Controls whether week numbers are reduced modulo 1024 on output.
    pub const fn with_week_modulo_1024(mut self, modulo: bool) -> Self {
        self.week_modulo_1024 = modulo;
        self
    }
}

/// High-level health classification for an almanac satellite record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AlmanacHealth {
    /// All navigation data and signal components are marked healthy (`health == 0`).
    Healthy,
    /// Some signal components are healthy while others are unavailable
    /// (for example QZSS health `001`, where L1 C/A, L2C, L5, and L1C are
    /// healthy and only L1C/B is marked unavailable).
    PartiallyHealthy,
    /// The satellite is marked unhealthy, out of service, or absent.
    Unhealthy,
}

/// Decoded IS-GPS-200 8-bit almanac health word (Tables 20-VII and 20-VIII).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpsAlmanacHealth {
    /// Raw 8-bit almanac health word.
    pub raw: u8,
    /// Upper 3-bit navigation data health summary (`raw >> 5`; `0` means all nav data OK).
    pub nav_data_health: u8,
    /// Lower 5-bit signal component health code (`raw & 0x1F`; `0` means all signals OK).
    pub signal_health: u8,
    /// True when both navigation data and all signal components are healthy (`raw == 0`).
    pub all_ok: bool,
    /// True when the health word indicates a dummy or non-existent satellite (`0x3F` or `0xFF`).
    pub satellite_absent: bool,
}

impl GpsAlmanacHealth {
    /// Decodes an 8-bit GPS almanac health word.
    pub const fn decode(raw: u8) -> Self {
        let nav_data_health = raw >> 5;
        let signal_health = raw & 0x1F;
        Self {
            raw,
            nav_data_health,
            signal_health,
            all_ok: raw == 0,
            satellite_absent: raw == 0x3F || raw == 0xFF,
        }
    }
}

/// Decoded IS-QZSS-PNT 5-bit almanac signal health word.
///
/// Each bit is `0` when the corresponding PNT signal is healthy and `1` when
/// unavailable: bit 4 = L1 C/A, bit 3 = L2C, bit 2 = L5, bit 1 = L1C,
/// bit 0 = L1C/B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct QzssAlmanacHealth {
    /// Raw health byte from the almanac record.
    pub raw: u8,
    /// L1 C/A signal health (`true` = healthy, bit 4 == 0).
    pub l1ca_healthy: bool,
    /// L2C signal health (`true` = healthy, bit 3 == 0).
    pub l2c_healthy: bool,
    /// L5 signal health (`true` = healthy, bit 2 == 0).
    pub l5_healthy: bool,
    /// L1C signal health (`true` = healthy, bit 1 == 0).
    pub l1c_healthy: bool,
    /// L1C/B signal health (`true` = healthy, bit 0 == 0).
    pub l1cb_healthy: bool,
}

impl QzssAlmanacHealth {
    /// Decodes a QZSS 5-bit almanac health word stored in `raw`.
    pub const fn decode(raw: u8) -> Self {
        let upper_clear = (raw & !0x1F) == 0;
        Self {
            raw,
            l1ca_healthy: upper_clear && (raw & 0x10) == 0,
            l2c_healthy: upper_clear && (raw & 0x08) == 0,
            l5_healthy: upper_clear && (raw & 0x04) == 0,
            l1c_healthy: upper_clear && (raw & 0x02) == 0,
            l1cb_healthy: upper_clear && (raw & 0x01) == 0,
        }
    }

    /// Returns `true` when at least one QZSS PNT signal is marked healthy.
    pub const fn any_signal_healthy(self) -> bool {
        self.l1ca_healthy
            || self.l2c_healthy
            || self.l5_healthy
            || self.l1c_healthy
            || self.l1cb_healthy
    }
}

/// One satellite entry decoded from a SEM or YUMA almanac file.
///
/// Angles are always stored in SI radians; semi-major axis is stored as `sqrt(A)`
/// in `m^(1/2)`; clock offset is in seconds and clock drift in `s/s`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AlmanacRecord {
    /// Resolved GNSS constellation and PRN identifier.
    pub satellite: GnssSatelliteId,
    /// Raw PRN integer as written in the source file (for example `194` for QZSS `Q02`).
    pub prn: u16,
    /// Optional Satellite Vehicle Number (present in SEM `.al3` files, absent in YUMA `.alm`).
    pub svn: Option<u16>,
    /// Optional average URA index (present in SEM `.al3` files, absent in YUMA `.alm`).
    pub ura: Option<u8>,
    /// Raw satellite health word (`0..=255`).
    pub health: u8,
    /// Optional 4-bit satellite configuration / anti-spoof code (present in SEM `.al3` files).
    pub satellite_config: Option<u8>,
    /// Resolved continuous GNSS week number (1980-01-06 origin for GPS/QZSS/Galileo/NavIC,
    /// 2006-01-01 origin for BeiDou).
    pub week: u32,
    /// Raw week number as it appeared in the source file (typically modulo 1024).
    pub raw_week: u32,
    /// Time of applicability within `week`, seconds (`0.0..=604800.0`).
    pub toa_s: f64,
    /// Orbital eccentricity (dimensionless).
    pub eccentricity: f64,
    /// Orbital inclination at `toa_s`, radians.
    pub inclination_rad: f64,
    /// Rate of right ascension of ascending node, rad/s.
    pub omega_dot_rad_s: f64,
    /// Square root of semi-major axis, `m^(1/2)`.
    pub sqrt_a_m_sqrt: f64,
    /// Longitude of ascending node at weekly epoch, radians.
    pub omega0_rad: f64,
    /// Argument of perigee, radians.
    pub argument_of_perigee_rad: f64,
    /// Mean anomaly at `toa_s`, radians.
    pub mean_anomaly_rad: f64,
    /// Satellite clock bias at `toa_s`, seconds.
    pub af0_s: f64,
    /// Satellite clock drift, s/s.
    pub af1_s_s: f64,
}

impl AlmanacRecord {
    /// Creates a new [`AlmanacRecord`] for `satellite` at continuous `week`
    /// and time of applicability `toa_s` (seconds in `[0, 604800]`).
    ///
    /// Defaults `prn` to the canonical file PRN (`192 + prn` for QZSS,
    /// `100 + prn` for SBAS, and `prn` for all other constellations),
    /// `raw_week` to `week % 1024`, `health` to `0` (all signals healthy),
    /// optional SEM metadata fields to `None`, and orbital/clock parameters to
    /// `0.0`. Populate the public orbital and clock fields before calling
    /// [`Self::satellite_state_at`] or serializing.
    ///
    /// ```
    /// use sidereon_core::gnss_almanac::AlmanacRecord;
    /// use sidereon_core::{GnssSatelliteId, GnssSystem};
    ///
    /// let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    /// let mut rec = AlmanacRecord::new(sat, 2450, 147_456.0).unwrap();
    /// rec.sqrt_a_m_sqrt = 5153.669921875;
    /// rec.inclination_rad = 0.955;
    /// assert_eq!(rec.prn, 1);
    /// assert_eq!(rec.raw_week, 402);
    /// ```
    pub fn new(satellite: GnssSatelliteId, week: u32, toa_s: f64) -> Result<Self, AlmanacError> {
        if !toa_s.is_finite() || !(0.0..=SECONDS_PER_WEEK).contains(&toa_s) {
            return Err(AlmanacError::InvalidOrbit {
                field: "toa_s",
                reason: "must be finite and in [0, 604800]",
            });
        }
        Ok(Self {
            satellite,
            prn: canonical_file_prn(satellite),
            svn: None,
            ura: None,
            health: 0,
            satellite_config: None,
            week,
            raw_week: week % 1024,
            toa_s,
            eccentricity: 0.0,
            inclination_rad: 0.0,
            omega_dot_rad_s: 0.0,
            sqrt_a_m_sqrt: 0.0,
            omega0_rad: 0.0,
            argument_of_perigee_rad: 0.0,
            mean_anomaly_rad: 0.0,
            af0_s: 0.0,
            af1_s_s: 0.0,
        })
    }

    /// Sets the optional SEM-specific metadata fields (`svn`, `ura`, and
    /// `satellite_config`).
    pub const fn with_sem_metadata(mut self, svn: u16, ura: u8, satellite_config: u8) -> Self {
        self.svn = Some(svn);
        self.ura = Some(ura);
        self.satellite_config = Some(satellite_config);
        self
    }

    /// Returns `true` when the raw health word is zero (all signals healthy).
    pub const fn is_all_signals_healthy(&self) -> bool {
        self.health == 0
    }

    /// Classifies satellite health according to its constellation's almanac
    /// health definition.
    pub const fn health_status(&self) -> AlmanacHealth {
        if self.health == 0 {
            return AlmanacHealth::Healthy;
        }
        match self.satellite.system {
            GnssSystem::Qzss => {
                let q = QzssAlmanacHealth::decode(self.health);
                if q.any_signal_healthy() {
                    AlmanacHealth::PartiallyHealthy
                } else {
                    AlmanacHealth::Unhealthy
                }
            }
            _ => AlmanacHealth::Unhealthy,
        }
    }

    /// Decodes the GPS 8-bit almanac health word when this record belongs to GPS.
    pub const fn gps_health(&self) -> Option<GpsAlmanacHealth> {
        if matches!(self.satellite.system, GnssSystem::Gps) {
            Some(GpsAlmanacHealth::decode(self.health))
        } else {
            None
        }
    }

    /// Decodes the QZSS 5-bit almanac health word when this record belongs to QZSS.
    pub const fn qzss_health(&self) -> Option<QzssAlmanacHealth> {
        if matches!(self.satellite.system, GnssSystem::Qzss) {
            Some(QzssAlmanacHealth::decode(self.health))
        } else {
            None
        }
    }

    /// Returns the time of applicability as a scale-tagged [`Instant`]
    /// (`TimeScale::Bdt` for BeiDou; `TimeScale::Gpst` for GPS, QZSS, Galileo,
    /// and NavIC).
    pub fn toa_instant(&self) -> Result<Instant, AlmanacError> {
        let scale = almanac_time_scale(self.satellite.system);
        let ep = week_tow_to_rtklib_epoch(scale, self.week, self.toa_s)?;
        let (whole_j2000_s, frac_s) = ep.parts();
        let nanos = i128::from(whole_j2000_s)
            .checked_mul(1_000_000_000)
            .and_then(|base| base.checked_add((frac_s * 1.0e9).round() as i128))
            .ok_or(AlmanacError::InvalidOrbit {
                field: "toa_s",
                reason: "time of applicability overflows Instant nanoseconds",
            })?;
        Ok(Instant::from_nanos(scale, nanos))
    }

    /// Evaluates the ECEF satellite position and clock bias at `epoch` following
    /// RTKLIB `alm2pos` bit for bit.
    ///
    /// `epoch` may be in any supported [`TimeScale`]; it is converted to the
    /// almanac's native time scale (`GPST` for GPS/QZSS/Galileo/NavIC, `BDT`
    /// for BeiDou) before computing `tk = t - toa`.
    ///
    /// The `:60` label of an SP3 or RINEX clock epoch, held on the boundary
    /// after it with a negative fraction, is read one second early.
    pub fn satellite_state_at(&self, epoch: Instant) -> Result<AlmanacState, AlmanacError> {
        eval::evaluate_almanac_record(self, epoch)
    }

    /// Convenience helper returning just the ECEF position at `epoch`.
    ///
    /// The `:60` label of an SP3 or RINEX clock epoch, held on the boundary
    /// after it with a negative fraction, is read one second early.
    pub fn position_ecef_at(&self, epoch: Instant) -> Result<ItrfPositionM, AlmanacError> {
        Ok(self.satellite_state_at(epoch)?.position_ecef_m)
    }
}

/// A parsed SEM or YUMA GNSS almanac file.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GnssAlmanac {
    /// Format from which the almanac was decoded.
    pub format: AlmanacFormat,
    /// Optional title from the SEM header line (for example `"CURRENT.ALM"`).
    pub title: Option<String>,
    /// Satellite almanac entries in file order.
    pub records: Vec<AlmanacRecord>,
}

impl GnssAlmanac {
    /// Creates a new [`GnssAlmanac`] programmatically from its format tag and
    /// satellite records.
    ///
    /// ```
    /// use sidereon_core::gnss_almanac::{AlmanacFormat, AlmanacRecord, GnssAlmanac};
    /// use sidereon_core::{GnssSatelliteId, GnssSystem};
    ///
    /// let sat = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
    /// let mut rec = AlmanacRecord::new(sat, 2450, 147_456.0)
    ///     .unwrap()
    ///     .with_sem_metadata(80, 0, 12);
    /// rec.sqrt_a_m_sqrt = 5153.669921875;
    /// rec.inclination_rad = 0.955;
    /// let alm = GnssAlmanac::new(AlmanacFormat::Sem, vec![rec]).with_title("CUSTOM.ALM");
    /// assert!(alm.to_sem("CUSTOM.ALM").unwrap().starts_with("1  CUSTOM.ALM\n"));
    /// assert!(alm.to_yuma().unwrap().contains("PRN-01"));
    /// ```
    pub fn new(format: AlmanacFormat, records: Vec<AlmanacRecord>) -> Self {
        Self {
            format,
            title: None,
            records,
        }
    }

    /// Attaches an optional SEM title string to this almanac.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Parses a SEM (`.al3`) almanac from UTF-8 text, resolving 1024-week
    /// rollover against the caller-supplied `reference` epoch.
    ///
    /// ```
    /// use sidereon_core::astro::time::Instant;
    /// use sidereon_core::gnss_almanac::GnssAlmanac;
    ///
    /// let sem = "\
    /// 1  SAMPLE.ALM
    /// 402 147456
    ///
    /// 1
    /// 80
    /// 0
    ///  2.42519378662109E-03  4.15039062500000E-03 -2.65936250798404E-09
    ///  5.15366992187500E+03 -6.77625417709351E-01  4.97312545776367E-02
    /// -4.50058460235596E-01  1.02996826171875E-04 -7.27595761418343E-12
    /// 0
    /// 12
    /// ";
    /// let reference = Instant::from_utc_civil(2026, 12, 19, 0, 0, 0.0).unwrap();
    /// let alm = GnssAlmanac::parse_sem(sem, reference).unwrap();
    /// assert_eq!(alm.records.len(), 1);
    /// assert_eq!(alm.records[0].week, 2450);
    /// assert_eq!(alm.records[0].satellite.to_string(), "G01");
    /// ```
    ///
    /// A `reference` that holds the `:60` label of an SP3 or RINEX clock epoch
    /// is read one second early.
    pub fn parse_sem(text: &str, reference: Instant) -> Result<Self, AlmanacError> {
        Self::parse_sem_with_options(text, reference, AlmanacParseOptions::default())
    }

    /// Parses a SEM (`.al3`) almanac from raw bytes, resolving 1024-week
    /// rollover against `reference`.
    ///
    /// A `reference` that holds the `:60` label of an SP3 or RINEX clock epoch
    /// is read one second early.
    pub fn parse_sem_bytes(bytes: &[u8], reference: Instant) -> Result<Self, AlmanacError> {
        let text = std::str::from_utf8(bytes).map_err(|_| AlmanacError::InvalidUtf8)?;
        Self::parse_sem(text, reference)
    }

    /// Parses a SEM (`.al3`) almanac from UTF-8 text with explicit constellation
    /// and rollover options.
    ///
    /// A `reference` that holds the `:60` label of an SP3 or RINEX clock epoch
    /// is read one second early.
    pub fn parse_sem_with_options(
        text: &str,
        reference: Instant,
        options: AlmanacParseOptions,
    ) -> Result<Self, AlmanacError> {
        let reference_week = reference_week_from_instant(reference, options.default_system)?;
        Self::parse_sem_with_reference_week(text, reference_week, options)
    }

    /// Parses a SEM (`.al3`) almanac from UTF-8 text using an explicit
    /// continuous reference week number.
    pub fn parse_sem_with_reference_week(
        text: &str,
        reference_week: u32,
        options: AlmanacParseOptions,
    ) -> Result<Self, AlmanacError> {
        sem::parse_sem(text, reference_week, options)
    }

    /// Parses a YUMA (`.alm`) almanac from UTF-8 text, resolving 1024-week
    /// rollover against the caller-supplied `reference` epoch.
    ///
    /// ```
    /// use sidereon_core::astro::time::Instant;
    /// use sidereon_core::gnss_almanac::GnssAlmanac;
    ///
    /// let yuma = "\
    /// ******** Week 269 almanac for PRN-194 ********
    /// ID:                         194
    /// Health:                     001
    /// Eccentricity:               7.559829712E-02
    /// Time of Applicability(s):   348160.0000
    /// Orbital Inclination(rad):   0.7091904772
    /// Rate of Right Ascen(r/s):  -1.920079979E-09
    /// SQRT(A)  (m 1/2):           6493.070801
    /// Right Ascen at Week(rad):   5.300135817E-02
    /// Argument of Perigee(rad):  -1.585021976
    /// Mean Anom(rad):            -2.044322639E+00
    /// Af0(s):                     0.000000000E+00
    /// Af1(s/s):                   0.000000000E+00
    /// week:                        269
    /// ";
    /// let reference = Instant::from_utc_civil(2024, 6, 3, 0, 0, 0.0).unwrap();
    /// let alm = GnssAlmanac::parse_yuma(yuma, reference).unwrap();
    /// assert_eq!(alm.records[0].week, 2317);
    /// assert_eq!(alm.records[0].satellite.to_string(), "J02");
    /// ```
    ///
    /// A `reference` that holds the `:60` label of an SP3 or RINEX clock epoch
    /// is read one second early.
    pub fn parse_yuma(text: &str, reference: Instant) -> Result<Self, AlmanacError> {
        Self::parse_yuma_with_options(text, reference, AlmanacParseOptions::default())
    }

    /// Parses a YUMA (`.alm`) almanac from raw bytes, resolving 1024-week
    /// rollover against `reference`.
    ///
    /// A `reference` that holds the `:60` label of an SP3 or RINEX clock epoch
    /// is read one second early.
    pub fn parse_yuma_bytes(bytes: &[u8], reference: Instant) -> Result<Self, AlmanacError> {
        let text = std::str::from_utf8(bytes).map_err(|_| AlmanacError::InvalidUtf8)?;
        Self::parse_yuma(text, reference)
    }

    /// Parses a YUMA (`.alm`) almanac from UTF-8 text with explicit
    /// constellation and rollover options.
    ///
    /// A `reference` that holds the `:60` label of an SP3 or RINEX clock epoch
    /// is read one second early.
    pub fn parse_yuma_with_options(
        text: &str,
        reference: Instant,
        options: AlmanacParseOptions,
    ) -> Result<Self, AlmanacError> {
        let reference_week = reference_week_from_instant(reference, options.default_system)?;
        Self::parse_yuma_with_reference_week(text, reference_week, options)
    }

    /// Parses a YUMA (`.alm`) almanac from UTF-8 text using an explicit
    /// continuous reference week number.
    pub fn parse_yuma_with_reference_week(
        text: &str,
        reference_week: u32,
        options: AlmanacParseOptions,
    ) -> Result<Self, AlmanacError> {
        yuma::parse_yuma(text, reference_week, options)
    }

    /// Serializes this almanac in YUMA (`.alm`) format using default options
    /// (week numbers emitted modulo 1024).
    pub fn to_yuma(&self) -> Result<String, AlmanacError> {
        self.to_yuma_with_options(AlmanacWriteOptions::default())
    }

    /// Serializes this almanac in YUMA (`.alm`) format using explicit write options.
    pub fn to_yuma_with_options(
        &self,
        options: AlmanacWriteOptions,
    ) -> Result<String, AlmanacError> {
        yuma::write_yuma(self, options)
    }

    /// Serializes this almanac in SEM (`.al3`) format using default options
    /// (week numbers emitted modulo 1024).
    ///
    /// All records must share the same `(week, toa_s)` because SEM stores one
    /// common header epoch for the entire file.
    pub fn to_sem(&self, title: &str) -> Result<String, AlmanacError> {
        self.to_sem_with_options(title, AlmanacWriteOptions::default())
    }

    /// Serializes this almanac in SEM (`.al3`) format using explicit write options.
    pub fn to_sem_with_options(
        &self,
        title: &str,
        options: AlmanacWriteOptions,
    ) -> Result<String, AlmanacError> {
        sem::write_sem(self, title, options)
    }

    /// Looks up the first almanac record matching `satellite`.
    pub fn record(&self, satellite: GnssSatelliteId) -> Option<&AlmanacRecord> {
        self.records
            .iter()
            .find(|record| record.satellite == satellite)
    }
}

/// Resolves a truncated GNSS week number (`raw_week < modulus`) against a
/// caller-supplied continuous `reference_week` by choosing the representable
/// `u32` week `raw_week + k * modulus` nearest to `reference_week`.
///
/// Values already at or above `modulus` are returned unchanged. When `modulus`
/// is `0`, `raw_week` is returned unchanged.
///
/// ```
/// use sidereon_core::gnss_almanac::resolve_week_rollover;
///
/// // Pre- and post-April-2019 GPS week 2048 rollover:
/// assert_eq!(resolve_week_rollover(0, 2047, 1024), 2048);
/// assert_eq!(resolve_week_rollover(1023, 2048, 1024), 2047);
/// // Modern week 2450 stored as 402:
/// assert_eq!(resolve_week_rollover(402, 2450, 1024), 2450);
/// // Already unrolled full week passes through:
/// assert_eq!(resolve_week_rollover(2450, 2000, 1024), 2450);
/// // Upper u32 boundary stays inside u32 without wrapping:
/// assert_eq!(resolve_week_rollover(0, u32::MAX, 1024), 4_294_966_272);
/// ```
pub const fn resolve_week_rollover(raw_week: u32, reference_week: u32, modulus: u32) -> u32 {
    if modulus == 0 || raw_week >= modulus {
        return raw_week;
    }
    let m = modulus as i64;
    let half = m / 2;
    let ref_w = reference_week as i64;
    let raw = raw_week as i64;
    let base = (ref_w / m) * m + raw;
    let candidate = if base - ref_w > half {
        base - m
    } else if ref_w - base > half {
        base + m
    } else {
        base
    };
    let clamped = if candidate < 0 {
        candidate + m
    } else if candidate > u32::MAX as i64 {
        candidate - m
    } else {
        candidate
    };
    clamped as u32
}

const fn canonical_file_prn(satellite: GnssSatelliteId) -> u16 {
    let prn = satellite.prn as u16;
    match satellite.system {
        GnssSystem::Qzss => 192 + prn,
        GnssSystem::Sbas => 100 + prn,
        _ => prn,
    }
}

pub(crate) fn almanac_time_scale(system: GnssSystem) -> TimeScale {
    match system {
        GnssSystem::BeiDou => TimeScale::Bdt,
        _ => TimeScale::Gpst,
    }
}

pub(crate) fn resolve_satellite_id(
    prn: u16,
    options: AlmanacParseOptions,
) -> Result<GnssSatelliteId, AlmanacError> {
    let (system, normalized_prn) = match options.default_system {
        GnssSystem::Gps => {
            if (1..=32).contains(&prn) {
                (GnssSystem::Gps, prn)
            } else if options.auto_detect_qzss_prns && (193..=202).contains(&prn) {
                (GnssSystem::Qzss, prn - 192)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::Gps,
                });
            }
        }
        GnssSystem::Qzss => {
            if (193..=202).contains(&prn) {
                (GnssSystem::Qzss, prn - 192)
            } else if (1..=10).contains(&prn) {
                (GnssSystem::Qzss, prn)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::Qzss,
                });
            }
        }
        GnssSystem::Galileo => {
            if (1..=36).contains(&prn) {
                (GnssSystem::Galileo, prn)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::Galileo,
                });
            }
        }
        GnssSystem::BeiDou => {
            if (1..=63).contains(&prn) {
                (GnssSystem::BeiDou, prn)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::BeiDou,
                });
            }
        }
        GnssSystem::Navic => {
            if (1..=14).contains(&prn) {
                (GnssSystem::Navic, prn)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::Navic,
                });
            }
        }
        GnssSystem::Glonass => {
            if (1..=32).contains(&prn) {
                (GnssSystem::Glonass, prn)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::Glonass,
                });
            }
        }
        GnssSystem::Sbas => {
            if (120..=158).contains(&prn) {
                (GnssSystem::Sbas, prn - 100)
            } else if (20..=58).contains(&prn) {
                (GnssSystem::Sbas, prn)
            } else {
                return Err(AlmanacError::UnsupportedPrn {
                    prn,
                    system: GnssSystem::Sbas,
                });
            }
        }
    };
    let prn_u8 =
        u8::try_from(normalized_prn).map_err(|_| AlmanacError::UnsupportedPrn { prn, system })?;
    GnssSatelliteId::new(system, prn_u8).map_err(|_| AlmanacError::UnsupportedPrn { prn, system })
}

pub(crate) fn instant_to_rtklib_epoch_in_scale(
    instant: Instant,
    target_scale: TimeScale,
) -> Result<RtklibEpoch, AlmanacError> {
    let invalid = |reason: &'static str| AlmanacError::InvalidReferenceTime { reason };
    let target_minus_tai_s = match target_scale {
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => -19.0,
        TimeScale::Bdt => -33.0,
        _ => return Err(invalid("unsupported target almanac time scale")),
    };

    if instant.scale == target_scale
        || (matches!(
            instant.scale,
            TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst
        ) && matches!(
            target_scale,
            TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst
        ))
    {
        return RtklibEpoch::from_instant(instant)
            .ok_or_else(|| invalid("epoch outside representable range"));
    }

    match instant.scale {
        TimeScale::Tai => {
            let base = RtklibEpoch::from_instant(instant)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            base.checked_add_seconds(target_minus_tai_s)
                .ok_or_else(|| invalid("epoch overflow"))
        }
        TimeScale::Tt => {
            let base = RtklibEpoch::from_instant(instant)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            base.checked_add_seconds(target_minus_tai_s - 32.184)
                .ok_or_else(|| invalid("epoch overflow"))
        }
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => {
            let base = RtklibEpoch::from_instant(instant)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            // target is BDT (GPST - 14 s)
            base.checked_add_seconds(-14.0)
                .ok_or_else(|| invalid("epoch overflow"))
        }
        TimeScale::Bdt => {
            let base = RtklibEpoch::from_instant(instant)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            // target is GPST (BDT + 14 s)
            base.checked_add_seconds(14.0)
                .ok_or_else(|| invalid("epoch overflow"))
        }
        TimeScale::Utc | TimeScale::Glonasst => {
            let mut base = RtklibEpoch::from_instant(instant)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            if instant.scale == TimeScale::Glonasst {
                base = base
                    .checked_shift_seconds(-10_800)
                    .ok_or_else(|| invalid("epoch overflow"))?;
            }
            let (whole, frac) = base.parts();
            let whole_adj = i128::from(whole) + i128::from(frac >= 1.0);
            let day = (whole_adj + 43_200).div_euclid(86_400);
            let jd_utc = 2_451_544.5 + day as f64;
            let tai_minus_utc = tai_utc_offset_s(jd_utc);
            base.checked_add_seconds(tai_minus_utc + target_minus_tai_s)
                .ok_or_else(|| invalid("epoch overflow"))
        }
        TimeScale::Tdb | TimeScale::Tcg | TimeScale::Tcb => {
            let raw = RtklibEpoch::from_instant(instant)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            let tt_epoch = coordinate_epoch_to_tt(raw, instant.scale)
                .ok_or_else(|| invalid("epoch outside representable range"))?;
            tt_epoch
                .checked_add_seconds(target_minus_tai_s - 32.184)
                .ok_or_else(|| invalid("epoch overflow"))
        }
    }
}

fn coordinate_epoch_to_tt(raw: RtklibEpoch, scale: TimeScale) -> Option<RtklibEpoch> {
    let reference = RtklibEpoch::from_valid_civil(1977, 1, 1, 0, 0, 32.184)?;
    let tt_of_tdb = |tdb: RtklibEpoch| {
        let (w, f) = tdb.parts();
        let tdb_s = w as f64 + f;
        let mut tdb_minus_tt = 0.0;
        for _ in 0..3 {
            tdb_minus_tt = tdb_minus_tt_seconds(tdb_s - tdb_minus_tt);
        }
        tdb.checked_add_seconds(-tdb_minus_tt)
    };
    match scale {
        TimeScale::Tcg => {
            let offset = -raw.seconds_since(reference) * TT_TCG_RATE_L_G;
            raw.checked_add_seconds(offset)
        }
        TimeScale::Tdb => tt_of_tdb(raw),
        TimeScale::Tcb => {
            let offset = -raw.seconds_since(reference) * TDB_TCB_RATE_L_B;
            let tdb = raw
                .checked_add_seconds(offset)?
                .checked_add_seconds(TDB_TCB_OFFSET_TDB0_S)?;
            tt_of_tdb(tdb)
        }
        _ => None,
    }
}

pub(crate) fn reference_week_from_instant(
    reference: Instant,
    default_system: GnssSystem,
) -> Result<u32, AlmanacError> {
    let target_scale = almanac_time_scale(default_system);
    let epoch = instant_to_rtklib_epoch_in_scale(reference, target_scale)?;
    let (whole_j2000_s, frac_s) = epoch.parts();
    let whole_adj = i128::from(whole_j2000_s) + i128::from(frac_s >= 1.0);
    let elapsed_s = match target_scale {
        TimeScale::Bdt => whole_adj - i128::from(J2000_TO_BDT_ORIGIN_S),
        _ => whole_adj + i128::from(GPS_ORIGIN_TO_J2000_S),
    };
    if elapsed_s < 0 {
        return Err(AlmanacError::InvalidReferenceTime {
            reason: "reference epoch precedes the constellation week origin",
        });
    }
    let week = elapsed_s / 604_800;
    u32::try_from(week).map_err(|_| AlmanacError::InvalidReferenceTime {
        reason: "reference week exceeds u32 range",
    })
}

pub(crate) fn week_tow_to_rtklib_epoch(
    scale: TimeScale,
    week: u32,
    tow_s: f64,
) -> Result<RtklibEpoch, AlmanacError> {
    if !tow_s.is_finite() || !(0.0..=SECONDS_PER_WEEK).contains(&tow_s) {
        return Err(AlmanacError::InvalidOrbit {
            field: "toa_s",
            reason: "must be finite and in [0, 604800]",
        });
    }
    let origin_offset_j2000_s: i128 = match scale {
        TimeScale::Bdt => i128::from(J2000_TO_BDT_ORIGIN_S),
        _ => -i128::from(GPS_ORIGIN_TO_J2000_S),
    };
    let whole_tow = tow_s.floor() as i128;
    let frac_tow = tow_s - whole_tow as f64;
    let whole_j2000 = origin_offset_j2000_s + i128::from(week) * 604_800 + whole_tow;
    let whole_j2000_i64 = i64::try_from(whole_j2000).map_err(|_| AlmanacError::InvalidOrbit {
        field: "week",
        reason: "epoch exceeds representable range",
    })?;
    RtklibEpoch::new(whole_j2000_i64, frac_tow).ok_or(AlmanacError::InvalidOrbit {
        field: "toa_s",
        reason: "invalid fractional seconds",
    })
}

pub(crate) fn validate_record_parameters(record: &AlmanacRecord) -> Result<(), AlmanacError> {
    let check_finite = |val: f64, field: &'static str| {
        if val.is_finite() {
            Ok(())
        } else {
            Err(AlmanacError::InvalidOrbit {
                field,
                reason: "must be finite",
            })
        }
    };
    check_finite(record.toa_s, "toa_s")?;
    if !(0.0..=SECONDS_PER_WEEK).contains(&record.toa_s) {
        return Err(AlmanacError::InvalidOrbit {
            field: "toa_s",
            reason: "must be in [0, 604800]",
        });
    }
    check_finite(record.eccentricity, "eccentricity")?;
    check_finite(record.inclination_rad, "inclination_rad")?;
    check_finite(record.omega_dot_rad_s, "omega_dot_rad_s")?;
    check_finite(record.sqrt_a_m_sqrt, "sqrt_a_m_sqrt")?;
    check_finite(record.omega0_rad, "omega0_rad")?;
    check_finite(record.argument_of_perigee_rad, "argument_of_perigee_rad")?;
    check_finite(record.mean_anomaly_rad, "mean_anomaly_rad")?;
    check_finite(record.af0_s, "af0_s")?;
    check_finite(record.af1_s_s, "af1_s_s")?;
    Ok(())
}
