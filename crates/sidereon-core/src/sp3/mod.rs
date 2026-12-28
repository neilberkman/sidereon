//! SP3-c / SP3-d precise-ephemeris parser.
//!
//! Parses the IGS SP3 precise orbit/clock format, both **SP3-c** and **SP3-d**
//! (Hilla 2016), into a typed [`Sp3`] product. The parser is multi-GNSS,
//! handles position/clock records plus optional velocity records,
//! missing-value sentinels, predicted / clock-event / maneuver flags, and a
//! system-aware [`GnssSatelliteId`]; the product's time system is read from the
//! header.
//!
//! # Build vs adopt
//!
//! The spec permits using the `sp3` crate (MPL-2.0) as a deterministic byte
//! reader, OR hand-rolling the record parsing. **This module hand-rolls it**,
//! deliberately:
//!
//! - The `refs/sp3` crate hard-depends on `hifitime` for its `Epoch`,
//!   `TimeScale`, and `Duration`, and on `flate2`. `sidereon-core` models time
//!   with the **core crate's own** [`Instant`] / [`TimeScale`]
//!   family, which is hifitime-free; adopting the `sp3` crate would
//!   invert that and pull a parallel time stack into the GNSS layer.
//! - The `sp3` crate also carries its own `SV` / `Constellation` identifiers
//!   that duplicate this crate's [`GnssSatelliteId`] / [`GnssSystem`].
//! - The SP3 record grammar is small, fixed-column, and fully specified, so a
//!   byte reader is low-risk. (Note: the `refs/sp3` velocity parser at
//!   `parsing.rs:241-245` has an axis bug - it reuses the Y component for X;
//!   this module reads each axis independently and is unit-tested for it.)
//!
//! Parsing only is adopted-grade work; it is **not** a contested float recipe.
//! The interpolation that consumes this product is built
//! separately to match the `scipy.interpolate` reference and is out of scope
//! for this module.
//!
//! # Units
//!
//! SP3 stores positions in **kilometers** and clock offsets in **microseconds**
//! (velocities in dm/s, clock-rate in 1e-4 us/s). This parser converts at parse
//! time to the crate's internal SI base units - positions in **meters**
//! (`km * 1000.0`), clocks in **seconds** (`us * 1e-6`), velocities in **m/s**
//! (`(dm/s) * 1e-1`), clock-rate in **s/s** (`(1e-4 us/s) * 1e-10`). Each scale
//! factor is applied as a single multiply so the operation order is fixed for
//! the clock-unit-conversion golden test.
//!
//! # Frames
//!
//! Positions/velocities are returned as frame-tagged [`ItrfPositionM`] /
//! [`ItrfVelocityMS`], never a bare `position_m`.

#![warn(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use std::collections::{BTreeMap, HashSet};
use std::sync::OnceLock;

use crate::astro::time::civil::{
    days_from_seconds, j2000_seconds, split_julian_date, J2000_NOON_OFFSET_S,
};
use crate::astro::time::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
use crate::astro::time::RtklibEpoch;

use crate::astro::time::scales::julian_day_number;
use crate::constants::{KM_TO_M, SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE, US_TO_S};
use crate::format::columns::{
    char_at, fixed_record, raw_field as field, raw_field_from as field_from, strict_f64,
};
use crate::format::{Diagnostics, RecordRef, Skip, SkipReason};
use crate::frame::{ItrfPositionM, ItrfVelocityMS};
use crate::id::{is_shared_token_prn, GnssSatelliteId, GnssSystem};
use crate::validate;
use crate::{Error, Result};

/// SP3 missing/bad position component sentinel, in kilometers.
///
/// SP3 writes a satellite with no usable orbit as a position record of exactly
/// `0.000000 0.000000 0.000000`. We treat an all-zero position as "missing"
/// (matching the `refs/sp3` validity guard at `parsing.rs:186`): a satellite is
/// never legitimately at the geocenter.
const MISSING_POSITION_KM: f64 = 0.0;
/// SP3 missing velocity component sentinel, in decimeters per second.
///
/// Velocity products still carry a `V` record for each `P` record. When no
/// velocity estimate exists, the record uses the all-zero vector sentinel rather
/// than being omitted; do not surface that as a fabricated stationary satellite.
const MISSING_VELOCITY_DM_S: f64 = 0.0;

/// SP3 bad-clock sentinel, in microseconds: `999999.999999`.
///
/// A clock value at or above this magnitude means "no clock estimate"; it is
/// surfaced as `clock_s = None`, not converted.
const BAD_CLOCK_US: f64 = 999_999.999_999;

/// SP3 velocity records are in decimeters per second; dm/s -> m/s is `* 0.1`.
const DM_S_TO_M_S: f64 = 1.0e-1;
/// SP3 clock-rate is in 1e-4 microseconds/second; -> s/s is `* 1e-10`.
const CLOCK_RATE_TO_S_PER_S: f64 = 1.0e-10;
/// Columns and decimal places of an SP3 record value field (`F14.6`): positions
/// in km, velocities in dm/s, clock and clock-rate in microseconds.
const RECORD_VALUE_WIDTH: usize = 14;
const RECORD_VALUE_DECIMALS: usize = 6;
/// Columns and decimals of the header line-2 (`##`) seconds-of-week (`F15.8`),
/// epoch-interval (`F14.8`), and MJD-fraction (13 decimals, unbounded columns
/// as the last field on the line) values.
const LINE2_SECONDS_OF_WEEK_WIDTH: usize = 15;
const LINE2_SECONDS_OF_WEEK_DECIMALS: usize = 8;
const LINE2_INTERVAL_WIDTH: usize = 14;
const LINE2_INTERVAL_DECIMALS: usize = 8;
const LINE2_MJD_FRACTION_DECIMALS: usize = 13;
/// Columns and decimals of the epoch-record (`*`) seconds field (`F11.8`).
const EPOCH_SECONDS_WIDTH: usize = 11;
const EPOCH_SECONDS_DECIMALS: usize = 8;
/// Canonical columns and decimals of the first float header line (`%f`) pos/vel
/// base (`F10.7`) and clock/rate base (`F12.9`) values. The reader accepts any
/// finite value its source field carried; these are the widths the writer emits
/// them in, and what it measures a base against before refusing to write it.
const LINE_PF_POS_VEL_BASE_WIDTH: usize = 10;
const LINE_PF_POS_VEL_BASE_DECIMALS: usize = 7;
const LINE_PF_CLOCK_RATE_BASE_WIDTH: usize = 12;
const LINE_PF_CLOCK_RATE_BASE_DECIMALS: usize = 9;

/// SP3 format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sp3Version {
    /// SP3-a (legacy, GPS-only).
    A,
    /// SP3-b.
    B,
    /// SP3-c.
    C,
    /// SP3-d (multi-GNSS, Hilla 2016).
    D,
}

impl Sp3Version {
    fn from_char(c: char) -> Result<Self> {
        match c {
            'a' | 'A' => Ok(Sp3Version::A),
            'b' | 'B' => Ok(Sp3Version::B),
            'c' | 'C' => Ok(Sp3Version::C),
            'd' | 'D' => Ok(Sp3Version::D),
            other => Err(Error::Parse(format!("unknown SP3 version '{other}'"))),
        }
    }
}

/// What kind of records the file carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sp3DataType {
    /// Position + clock records only (`#?P...`).
    Position,
    /// Position + velocity (+ clock + clock-rate) records (`#?V...`).
    Velocity,
}

impl Sp3DataType {
    fn from_char(c: char) -> Result<Self> {
        match c {
            'P' => Ok(Sp3DataType::Position),
            'V' => Ok(Sp3DataType::Velocity),
            other => Err(Error::Parse(format!("unknown SP3 data type '{other}'"))),
        }
    }
}

/// SP3 time-system labels from the `%c` descriptor.
///
/// The core [`TimeScale`] model does not distinguish every SP3 label as its own
/// global scale. Keep the exact SP3 label here so products using GLONASS, QZSS,
/// or IRNSS time are accepted and can be serialized without being silently
/// relabeled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sp3TimeSystem {
    /// GPS time (`GPS`).
    Gps,
    /// GLONASS UTC time system (`GLO`).
    Glonass,
    /// Galileo system time (`GAL`).
    Galileo,
    /// International Atomic Time (`TAI`).
    Tai,
    /// Coordinated Universal Time (`UTC`).
    Utc,
    /// QZSS time (`QZS`).
    Qzss,
    /// BeiDou time (`BDT`).
    Beidou,
    /// IRNSS / NavIC time (`IRN`).
    Irnss,
}

impl Sp3TimeSystem {
    /// Canonical three-character SP3 label.
    pub fn label(self) -> &'static str {
        match self {
            Sp3TimeSystem::Gps => "GPS",
            Sp3TimeSystem::Glonass => "GLO",
            Sp3TimeSystem::Galileo => "GAL",
            Sp3TimeSystem::Tai => "TAI",
            Sp3TimeSystem::Utc => "UTC",
            Sp3TimeSystem::Qzss => "QZS",
            Sp3TimeSystem::Beidou => "BDT",
            Sp3TimeSystem::Irnss => "IRN",
        }
    }

    /// Core time scale used to tag parsed [`Instant`] values.
    ///
    /// For labels the core model has exactly, this is the direct equivalent:
    /// `GLO` epochs are GLONASS system time, [`TimeScale::Glonasst`] (UTC(SU)
    /// plus three hours), never UTC. IRNSS has no distinct core scale and is
    /// tagged GPST; the exact product label remains available through
    /// [`Sp3Header::time_system`].
    pub fn time_scale(self) -> TimeScale {
        match self {
            Sp3TimeSystem::Gps | Sp3TimeSystem::Irnss => TimeScale::Gpst,
            // QZSST is the exact core scale for the SP3 "QZS" label (nominally
            // synchronous with GPST); IRNSS has no distinct core scale yet.
            Sp3TimeSystem::Qzss => TimeScale::Qzsst,
            // GLONASST = UTC(SU) + 3 h: a GLO epoch record states Moscow-time
            // civil fields, three hours from the UTC instant of the same fields.
            Sp3TimeSystem::Glonass => TimeScale::Glonasst,
            Sp3TimeSystem::Utc => TimeScale::Utc,
            Sp3TimeSystem::Galileo => TimeScale::Gst,
            Sp3TimeSystem::Tai => TimeScale::Tai,
            Sp3TimeSystem::Beidou => TimeScale::Bdt,
        }
    }

    fn civil_second_policy(self) -> validate::CivilSecondPolicy {
        match self {
            Sp3TimeSystem::Utc => validate::CivilSecondPolicy::Utc,
            Sp3TimeSystem::Glonass => validate::CivilSecondPolicy::Glonass,
            Sp3TimeSystem::Gps
            | Sp3TimeSystem::Galileo
            | Sp3TimeSystem::Tai
            | Sp3TimeSystem::Qzss
            | Sp3TimeSystem::Beidou
            | Sp3TimeSystem::Irnss => validate::CivilSecondPolicy::Continuous,
        }
    }
}

/// Per-record quality / status flags (SP3-c columns 75-80, SP3-d same layout).
///
/// All four flags are independent and any combination may appear (e.g. a
/// predicted orbit during a maneuver). They are surfaced verbatim from the
/// record and never alter the parsed numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Sp3Flags {
    /// `E` in the clock-event column: a clock discontinuity occurred near this
    /// epoch; clock interpolation across it is unsafe.
    pub clock_event: bool,
    /// `P` in the clock-prediction column: the clock is predicted, not fitted.
    pub clock_predicted: bool,
    /// `M` in the maneuver column: the satellite was being maneuvered; the
    /// state is not suitable for precise navigation.
    pub maneuver: bool,
    /// `P` in the orbit-prediction column: the orbit is predicted, not fitted.
    pub orbit_predicted: bool,
}

/// A single satellite state at one SP3 epoch.
///
/// This is the spec's `Sp3State { position: ItrfPositionM, clock_s, velocity?,
/// clock_rate?, flags }`. The frame/units are encoded in the
/// member types; missing optional values are `None` rather than sentinels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sp3State {
    /// Satellite position in the ITRF/IGS ECEF frame, meters.
    pub position: ItrfPositionM,
    /// Satellite clock offset in **seconds** (`None` if the bad-clock sentinel
    /// `999999.999999` us was recorded).
    pub clock_s: Option<f64>,
    /// Satellite velocity in the ITRF/IGS ECEF frame, m/s (present only for
    /// velocity products).
    pub velocity: Option<ItrfVelocityMS>,
    /// Satellite clock rate in **seconds per second** (present only for
    /// velocity products that carry a clock-rate field).
    pub clock_rate_s_s: Option<f64>,
    /// Per-record status flags.
    pub flags: Sp3Flags,
}

/// A retained clock-only record for a satellite at one SP3 epoch where orbit
/// coordinates are absent (`0.0, 0.0, 0.0`) but a valid clock estimate was
/// recorded.
///
/// Kept separately from [`Sp3State`] so consumers requiring valid orbit vectors
/// never encounter a fabricated geocenter position or interpolate across absent
/// coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sp3ClockRecord {
    /// Satellite clock offset in **seconds**.
    pub clock_s: f64,
    /// Satellite clock offset in native SP3 **microseconds**, exact ASCII->f64.
    pub clock_us: f64,
    /// Satellite velocity in the ITRF/IGS ECEF frame, m/s (present if the
    /// paired velocity record carried a non-zero velocity estimate).
    pub velocity: Option<ItrfVelocityMS>,
    /// Satellite clock rate in **seconds per second** (present if the paired
    /// velocity record carried a clock-rate estimate).
    pub clock_rate_s_s: Option<f64>,
    /// Satellite clock rate in native SP3 units (1e-4 us/s), exact ASCII->f64.
    pub clock_rate_raw: Option<f64>,
    /// Per-record status flags.
    pub flags: Sp3Flags,
}

/// One decoded SP3 accuracy quantity, expressed in the SI units of its field.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Sp3AccuracyValue {
    /// A finite, non-negative value in the units documented by its accessor.
    Known(f64),
    /// The record field was blank or had no declared exponent.
    Unknown,
    /// The SP3 per-record exponent used its field-width sentinel.
    TooLarge,
    /// The exponent was ordinary, but its declared base cannot define a deviation.
    InvalidBase,
    /// The exponent and base overflowed or underflowed the representable result.
    Overflow,
}

impl Sp3AccuracyValue {
    /// Square a known standard deviation, returning variance in the squared SI
    /// units of its field. Zero remains a known zero; non-known outcomes remain
    /// typed, while a non-finite or positively underflowed square is
    /// [`Sp3AccuracyValue::Overflow`].
    pub fn variance(self) -> Self {
        match self {
            Self::Known(sigma) => {
                if sigma == 0.0 {
                    return Self::Known(0.0);
                }
                let variance = sigma * sigma;
                if variance.is_finite() && variance > 0.0 {
                    Self::Known(variance)
                } else {
                    Self::Overflow
                }
            }
            other => other,
        }
    }
}

/// Decoded P-record position and clock standard deviations.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Sp3PositionClockAccuracy {
    /// X, Y, and Z standard deviations in metres.
    pub position_sigma_m: [Sp3AccuracyValue; 3],
    /// Clock standard deviation converted to metres.
    pub clock_sigma_m: Sp3AccuracyValue,
}

impl Sp3PositionClockAccuracy {
    /// Position-component variances in square metres.
    pub fn position_variance_m2(self) -> [Sp3AccuracyValue; 3] {
        self.position_sigma_m.map(Sp3AccuracyValue::variance)
    }

    /// Clock variance in square metres.
    pub fn clock_variance_m2(self) -> Sp3AccuracyValue {
        self.clock_sigma_m.variance()
    }
}

/// Decoded V-record velocity and clock-rate standard deviations.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Sp3VelocityAccuracy {
    /// X, Y, and Z velocity standard deviations in metres per second.
    pub velocity_sigma_m_s: [Sp3AccuracyValue; 3],
    /// Clock-rate standard deviation converted to metres per second.
    pub clock_rate_sigma_m_s: Sp3AccuracyValue,
}

impl Sp3VelocityAccuracy {
    /// Velocity-component variances in square metres per second squared.
    pub fn velocity_variance_m2_s2(self) -> [Sp3AccuracyValue; 3] {
        self.velocity_sigma_m_s.map(Sp3AccuracyValue::variance)
    }

    /// Clock-rate variance in square metres per second squared.
    pub fn clock_rate_variance_m2_s2(self) -> Sp3AccuracyValue {
        self.clock_rate_sigma_m_s.variance()
    }
}

/// Effective uncertainty decoded from a retained P/V record pair.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Sp3RecordAccuracy {
    /// Accuracy carried by the P record, absent when no P accuracy group was retained.
    pub p: Option<Sp3PositionClockAccuracy>,
    /// Accuracy carried by the V record, absent when no V accuracy group was retained.
    pub v: Option<Sp3VelocityAccuracy>,
}

/// Parsed signed exponent codes and the `%f` bases used to interpret them.
///
/// This exposes the numeric fields, not their original whitespace or byte
/// padding. Use it when callers need the source basis, signed exponent, blank,
/// or sentinel rather than only the decoded standard deviation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Sp3AccuracyCodeGroup {
    /// X, Y, and Z signed exponent codes; `None` preserves a blank field.
    pub axis_exponents: [Option<i16>; 3],
    /// Clock or clock-rate signed exponent; `None` preserves a blank field.
    pub clock_exponent: Option<i16>,
    /// Position/velocity base from the source `%f` record.
    pub position_velocity_base: Option<f64>,
    /// Clock/clock-rate base from the source `%f` record.
    pub clock_rate_base: Option<f64>,
}

/// Raw P/V exponent groups for one retained satellite record.
///
/// `None` means that record group was not retained; `Some` with blank
/// exponents means the record group was retained but its accuracy fields were
/// blank. This distinction is preserved by [`Sp3::record_accuracy_codes`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Sp3RawRecordAccuracy {
    /// P-record exponent codes and their source bases.
    pub p: Option<Sp3AccuracyCodeGroup>,
    /// V-record exponent codes and their source bases.
    pub v: Option<Sp3AccuracyCodeGroup>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Sp3AccuracyBase {
    position_velocity: Option<f64>,
    clock_rate: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StoredAccuracyCodeGroup {
    basis_index: usize,
    exponents: [Option<i16>; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Sp3RecordAccuracyCodes {
    p: Option<StoredAccuracyCodeGroup>,
    v: Option<StoredAccuracyCodeGroup>,
}

/// Prediction status aggregated over every satellite record at one SP3 epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct Sp3EpochPrediction {
    /// The parsed epoch.
    pub epoch: Instant,
    /// Satellites whose orbit record is marked predicted at this epoch.
    pub orbit_predicted_satellites: Vec<GnssSatelliteId>,
    /// Satellites whose clock record is marked predicted at this epoch.
    pub clock_predicted_satellites: Vec<GnssSatelliteId>,
}

impl Sp3EpochPrediction {
    /// True when no position or clock record at this epoch is marked predicted.
    pub fn is_observed(&self) -> bool {
        self.orbit_predicted_satellites.is_empty() && self.clock_predicted_satellites.is_empty()
    }
}

/// Product-wide observed/predicted metadata derived from SP3 record flags.
#[derive(Debug, Clone, PartialEq)]
pub struct Sp3PredictionSummary {
    /// Per-epoch prediction status in parsed epoch order.
    pub epochs: Vec<Sp3EpochPrediction>,
    /// Last epoch before the first epoch containing any predicted record. This
    /// is the product's truthful contiguous observed-through boundary. It is
    /// `None` when the first epoch is already predicted or the product is empty.
    pub observed_through: Option<Instant>,
}

/// Parsed SP3 header.
#[derive(Debug, Clone, PartialEq)]
pub struct Sp3Header {
    /// SP3 format version (`a`/`b`/`c`/`d`).
    pub version: Sp3Version,
    /// Whether the file carries velocity records.
    pub data_type: Sp3DataType,
    /// Number of parsed epochs in the canonical product.
    pub num_epochs: u64,
    /// Data-used descriptor from header line 1, columns 41-45 (`A5`, e.g.
    /// `MIXED`, `ORBIT`). `None` when the field is absent or blank.
    pub data_used: Option<String>,
    /// Coordinate-system / IGS-realization label (e.g. `IGS14`, `ITRF2`).
    pub coordinate_system: String,
    /// Orbit-type label (e.g. `FIT`, `BHN`).
    pub orbit_type: String,
    /// Producing agency.
    pub agency: String,
    /// GNSS week number (in the file's time system).
    pub gnss_week: u32,
    /// Seconds of week of the first epoch.
    pub seconds_of_week: f64,
    /// Nominal epoch spacing in seconds.
    pub epoch_interval_s: f64,
    /// Modified Julian Day of the first epoch (integer part).
    pub mjd: u32,
    /// Fractional day of the first epoch.
    pub mjd_fraction: f64,
    /// File-type descriptor from the first `%c` line, columns 4-5 (`A2`, e.g.
    /// `G`, `M`). `None` when the field is absent or blank.
    pub file_type: Option<String>,
    /// Time system label the epochs are expressed in. For SP3-b/c/d this is read
    /// strictly from the first `%c` descriptor (a missing/short/blank descriptor
    /// is a parse error, never a silent GPST default); SP3-a is implicitly GPST.
    pub time_system: Sp3TimeSystem,
    /// Core [`TimeScale`] used to tag parsed [`Instant`] values. See
    /// [`Sp3Header::time_system`] for the exact SP3 label when the product uses
    /// a standard SP3 time system that is not modeled as a distinct core scale.
    pub time_scale: TimeScale,
    /// Floating-point base for the satellite position/velocity standard
    /// deviations, from the first `%f` line, columns 4-13 (mm and 10^-4 mm/s).
    /// `None` when the field is absent or blank; `Some(0.0)` for an explicit
    /// numeric zero, whose sign is preserved.
    ///
    /// Any finite value the field carried is kept, including one finer than the
    /// `F10.7` the canonical layout writes it back in. Serialization is where
    /// that is reported, as [`Sp3WriteError::PrecisionNotRepresentable`] - a
    /// value the source file stated plainly is never refused at read time.
    pub pos_vel_base: Option<f64>,
    /// Floating-point base for the satellite clock/clock-rate standard
    /// deviations, from the first `%f` line, columns 15-26 (ps and 10^-4 ps/s).
    /// `None` when the field is absent or blank; `Some(0.0)` for an explicit
    /// numeric zero, whose sign is preserved.
    ///
    /// Read on the same terms as [`Sp3Header::pos_vel_base`]: any finite value
    /// the field carried, with the canonical `F12.9` width enforced by the
    /// writer rather than the reader.
    pub clock_rate_base: Option<f64>,
    /// The satellite list declared in the `+` header lines.
    pub satellites: Vec<GnssSatelliteId>,
    /// Per-satellite accuracy exponent codes from the `++` header lines,
    /// index-aligned with [`Sp3Header::satellites`].
    pub satellite_accuracy_codes: Vec<u16>,
}

/// Lazily built dense index cache that clears on [`Clone`] so cloning an
/// [`Sp3`] before mutating fields never reuses stale precomputed tables.
#[derive(Debug, Default)]
struct DenseIndexCache(OnceLock<rtklib::Sp3DenseIndex>);

impl DenseIndexCache {
    fn new() -> Self {
        Self(OnceLock::new())
    }

    fn get_or_init(&self, f: impl FnOnce() -> rtklib::Sp3DenseIndex) -> &rtklib::Sp3DenseIndex {
        self.0.get_or_init(f)
    }
}

impl Clone for DenseIndexCache {
    fn clone(&self) -> Self {
        Self::new()
    }
}

/// A parsed SP3 precise-ephemeris product.
///
/// Construct with [`Sp3::parse`]. Epochs are stored in file order; exact-product
/// consumers can use [`validate_exact_sp3`] to require a strictly increasing,
/// regular requested-cadence grid. Each epoch maps satellite -> [`Sp3State`].
/// Per-satellite/per-epoch access is via [`Sp3::state`]; arbitrary-epoch
/// interpolation is available via [`Sp3::position`].
#[derive(Debug, Clone)]
pub struct Sp3 {
    /// The parsed header.
    pub header: Sp3Header,
    /// Epochs in file order, tagged with the header time scale.
    pub epochs: Vec<Instant>,
    /// Epoch count declared on SP3 header line 1. Kept separately from
    /// [`Sp3Header::num_epochs`], which intentionally remains the number of
    /// epoch records actually parsed for backward compatibility.
    declared_num_epochs: u64,
    /// Start epoch declared on SP3 header line 1, expressed as seconds since
    /// J2000 in the product time scale. `None` means the legacy permissive
    /// parser could not interpret those otherwise-unused line-1 fields; exact
    /// product validation rejects that condition.
    declared_start_j2000_s: Option<f64>,
    /// Line-1 start on the epoch record's 10 ns axis. Kept separately because
    /// reducing a civil epoch near J2000 to one `f64` loses distinctions the
    /// F11.8 field carries.
    declared_start_tick: Option<i128>,
    /// Whether the line-1 start is a `:60` label. Its tick is then that of the
    /// `:00` after it.
    declared_start_leap: bool,
    /// Exact-integrity facts about the logical terminal record. The general
    /// parser remains permissive; exact validation interprets this state.
    terminal_record: TerminalRecordState,
    /// Raw mandatory header-record counts retained for exact validation.
    satellite_header_lines: usize,
    accuracy_header_lines: usize,
    time_system_header_lines: usize,
    float_header_lines: usize,
    integer_header_lines: usize,
    header_comment_lines: usize,
    /// Raw line-3 satellite count and record sequences retained only for exact
    /// acquisition validation. Tokens include declarations the typed parser
    /// cannot represent, so exact validation can still prove count and order.
    declared_satellite_count: Option<usize>,
    declared_satellite_tokens: Vec<String>,
    epoch_position_tokens: Vec<Vec<String>>,
    epoch_velocity_tokens: Vec<Vec<String>>,
    epoch_state_record_sequence: Vec<Vec<(char, String)>>,
    /// Exact seconds since J2000 for each parsed epoch, in the product time
    /// scale, formed from the epoch record's civil fields with integer
    /// whole-second arithmetic.
    epoch_j2000_s: Vec<f64>,
    /// Snapshot of `epochs` at construction time so interpolation can skip
    /// re-projecting every epoch when the caller has not mutated `epochs`.
    parsed_epochs: Vec<Instant>,
    /// Lazily built dense per-satellite orbit/clock table and cached epoch axes.
    dense_index: DenseIndexCache,
    /// Split epochs with usable position or clock fields and their product indices.
    epoch_rtklib: Vec<(RtklibEpoch, usize)>,
    rtklib_epochs_increasing: bool,
    rtklib_sentinel_clocks_us: BTreeMap<(usize, GnssSatelliteId), f64>,
    /// `epoch_index -> (satellite -> state)`. Parallel to [`Sp3::epochs`].
    states: Vec<BTreeMap<GnssSatelliteId, Sp3State>>,
    /// `epoch_index -> (satellite -> clock_record)`. Parallel to [`Sp3::epochs`].
    /// Retains records where orbit coordinates are absent (`0.0, 0.0, 0.0`) but a
    /// valid clock estimate was present.
    clock_records: Vec<BTreeMap<GnssSatelliteId, Sp3ClockRecord>>,
    /// `epoch_index -> satellite -> retained P/V accuracy codes and source basis`.
    record_accuracy_codes: Vec<BTreeMap<GnssSatelliteId, Sp3RecordAccuracyCodes>>,
    /// Interned `%f` basis pairs referenced by retained accuracy code groups.
    accuracy_bases: Vec<Sp3AccuracyBase>,
    /// `epoch_index -> (satellite -> native-unit node)`. Parallel to
    /// [`Sp3::epochs`]; populated **only** from genuine position records. The
    /// interpolants read kilometres and microseconds directly from these nodes.
    /// Converting metres back to kilometres can change a node by one ULP.
    interp_raw: Vec<BTreeMap<GnssSatelliteId, RawNode>>,
    /// How node series are interpreted for interpolation. Not part of the
    /// SP3 text and excluded from equality; see [`Sp3InterpolationOptions`].
    interpolation: Sp3InterpolationOptions,
    /// Free-form `/*` comment lines (notice retained for provenance).
    pub comments: Vec<String>,
    /// Count of entries skipped because their satellite token did not parse to a
    /// representable [`GnssSatelliteId`]: position/velocity records, plus
    /// `+`-header satellite declarations. The satellite-token range is `01..=99`
    /// for every GNSS system letter, so what lands here is a token naming
    /// something this library has no constellation for - an SP3-d `Lnn`
    /// Low-Earth Orbiter, say, or one of the other satellite types the format
    /// reserves further letters for. `EP`/`EV` correlation records, and a `V`
    /// record carrying a velocity or clock rate with no `P` record for its
    /// satellite at that epoch, are counted here too, since neither is held in
    /// the product. Lets callers tell a clean file
    /// (`skipped_records == 0`) apart from one carrying unsupported satellites,
    /// without aborting the whole parse on one such entry. Mirrors
    /// [`crate::astro::sgp4::TleFile::skipped`].
    pub skipped_records: usize,
}

// Preserve the parser's existing canonical-product equality contract. Raw
// line-1 declarations are retained only as acquisition-integrity evidence and
// are intentionally excluded: serialization canonicalizes them to the actual
// body count and first epoch.
impl PartialEq for Sp3 {
    fn eq(&self, other: &Self) -> bool {
        self.header == other.header
            && self.epochs == other.epochs
            && self.epoch_j2000_s == other.epoch_j2000_s
            && self.states == other.states
            && self.clock_records == other.clock_records
            && self.record_accuracy_codes == other.record_accuracy_codes
            && self.accuracy_bases == other.accuracy_bases
            && self.interp_raw == other.interp_raw
            && self.comments == other.comments
            && self.skipped_records == other.skipped_records
    }
}

/// Native-unit interpolation node: the file's own km / microseconds, kept
/// verbatim from the ASCII so the spline fit is bit-identical to the reference.
/// Private - the public surface is meters/seconds via [`Sp3State`].
#[derive(Debug, Clone, Copy, PartialEq)]
struct RawNode {
    /// ECEF position in native SP3 kilometers (X/Y/Z), exact ASCII->f64.
    km: [f64; 3],
    /// Clock offset in native SP3 microseconds (`None` for the bad-clock
    /// sentinel), exact ASCII->f64.
    clock_us: Option<f64>,
    /// Whether this epoch carried the clock-event (`E`) flag (clock-arc split).
    clock_event: bool,
}

impl Sp3 {
    /// Parse an SP3-c or SP3-d byte buffer into a typed product.
    ///
    /// `bytes` is the full file content (already decompressed; this crate does
    /// not do gzip - that is a caller-layer I/O concern). Returns
    /// [`Error::Parse`] with a human-readable reason on malformed input.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| Error::Parse(format!("SP3 is not valid UTF-8: {e}")))?;
        Self::parse_str(text)
    }

    /// Parse from a `&str` (the UTF-8 fast path used by [`Sp3::parse`]).
    pub fn parse_str(text: &str) -> Result<Self> {
        if !text.is_ascii() {
            return Err(Error::Parse("SP3 product text must be ASCII".into()));
        }
        let mut parser = Parser::new();
        for (index, raw) in text.lines().enumerate() {
            parser.feed(raw, index + 1)?;
        }
        parser.finish()
    }

    /// The interpretation policy this product's node series are read with.
    pub fn interpolation_options(&self) -> Sp3InterpolationOptions {
        self.interpolation
    }

    /// Return the product with a different interpretation policy.
    ///
    /// Everything that selects nodes from the product reads it: position
    /// interpolation, the window-scoped reach through
    /// [`StencilExtent::for_sp3`], and a mapped store written from it. The
    /// policy is not SP3 text, so `to_sp3_string` followed by `parse` yields
    /// the default again, and `merge` output carries the default.
    pub fn with_interpolation_options(mut self, options: Sp3InterpolationOptions) -> Self {
        self.interpolation = options;
        self
    }

    /// The satellites present in this product (from the header satellite list).
    pub fn satellites(&self) -> &[GnssSatelliteId] {
        &self.header.satellites
    }

    /// Number of parsed epochs.
    pub fn epoch_count(&self) -> usize {
        self.epochs.len()
    }

    /// Epoch count written in SP3 header line 1.
    ///
    /// This can differ from [`Sp3::epoch_count`] when a truncated or otherwise
    /// inconsistent file is parsed through the deliberately permissive base
    /// parser. Use [`validate_exact_sp3`] when those fields must agree.
    pub fn declared_epoch_count(&self) -> u64 {
        self.declared_num_epochs
    }

    /// Start epoch written in SP3 header line 1, as seconds since J2000 in the
    /// product time scale.
    ///
    /// The base parser historically ignored these civil fields, so malformed
    /// values are represented as `None` rather than changing `Sp3::parse`
    /// compatibility. Exact product validation requires `Some` and checks it
    /// against both the request and the first parsed epoch.
    pub fn declared_start_j2000_s(&self) -> Option<f64> {
        self.declared_start_j2000_s
    }

    /// The state of `sat` at the parsed epoch with index `epoch_index`.
    ///
    /// Returns [`Error::EpochOutOfRange`] if the index is past the end, or
    /// [`Error::UnknownSatellite`] if the satellite has no record at that epoch.
    pub fn state(&self, sat: GnssSatelliteId, epoch_index: usize) -> Result<Sp3State> {
        let per_epoch = self.states.get(epoch_index).ok_or(Error::EpochOutOfRange)?;
        per_epoch
            .get(&sat)
            .copied()
            .ok_or(Error::UnknownSatellite(sat))
    }

    /// All `(satellite, state)` pairs recorded at `epoch_index`, in ascending
    /// satellite order.
    pub fn states_at(&self, epoch_index: usize) -> Result<&BTreeMap<GnssSatelliteId, Sp3State>> {
        self.states.get(epoch_index).ok_or(Error::EpochOutOfRange)
    }

    /// The retained clock-only record of `sat` at the parsed epoch with index `epoch_index`.
    ///
    /// Returns [`Error::EpochOutOfRange`] if the index is past the end, or
    /// [`Error::UnknownSatellite`] if the satellite has no clock-only record at that epoch.
    pub fn clock_record(&self, sat: GnssSatelliteId, epoch_index: usize) -> Result<Sp3ClockRecord> {
        let per_epoch = self
            .clock_records
            .get(epoch_index)
            .ok_or(Error::EpochOutOfRange)?;
        per_epoch
            .get(&sat)
            .copied()
            .ok_or(Error::UnknownSatellite(sat))
    }

    /// All `(satellite, clock_record)` pairs recorded at `epoch_index`, in ascending
    /// satellite order.
    pub fn clock_records_at(
        &self,
        epoch_index: usize,
    ) -> Result<&BTreeMap<GnssSatelliteId, Sp3ClockRecord>> {
        self.clock_records
            .get(epoch_index)
            .ok_or(Error::EpochOutOfRange)
    }

    /// Return the parsed signed P/V accuracy exponents and each group's source bases.
    ///
    /// Blank exponent columns remain `None`; zero and signed exponents are kept
    /// verbatim, including the field-width sentinels 99 and 999. The bases are
    /// the exact parsed `%f` values associated with those codes, even after a
    /// merge of products with different bases.
    pub fn record_accuracy_codes(
        &self,
        sat: GnssSatelliteId,
        epoch_index: usize,
    ) -> Result<Sp3RawRecordAccuracy> {
        let epoch = self
            .record_accuracy_codes
            .get(epoch_index)
            .ok_or(Error::EpochOutOfRange)?;
        if !self
            .states
            .get(epoch_index)
            .is_some_and(|states| states.contains_key(&sat))
            && !self
                .clock_records
                .get(epoch_index)
                .is_some_and(|records| records.contains_key(&sat))
        {
            return Err(Error::UnknownSatellite(sat));
        }
        let codes = epoch.get(&sat).copied().unwrap_or_default();
        Ok(Sp3RawRecordAccuracy {
            p: codes.p.map(|group| self.public_accuracy_codes(group)),
            v: codes.v.map(|group| self.public_accuracy_codes(group)),
        })
    }

    /// Return SI standard deviations decoded from the retained record codes.
    ///
    /// Use [`Sp3::record_accuracy_codes`] to inspect the original signed codes
    /// and source bases. A missing P or V group is `None`; blank fields in a
    /// present group decode as [`Sp3AccuracyValue::Unknown`]. This accessor
    /// reports standard deviations, not variances.
    pub fn record_accuracy(
        &self,
        sat: GnssSatelliteId,
        epoch_index: usize,
    ) -> Result<Sp3RecordAccuracy> {
        let epoch = self
            .record_accuracy_codes
            .get(epoch_index)
            .ok_or(Error::EpochOutOfRange)?;
        if !self
            .states
            .get(epoch_index)
            .is_some_and(|states| states.contains_key(&sat))
            && !self
                .clock_records
                .get(epoch_index)
                .is_some_and(|records| records.contains_key(&sat))
        {
            return Err(Error::UnknownSatellite(sat));
        }
        let codes = epoch.get(&sat).copied().unwrap_or_default();
        Ok(Sp3RecordAccuracy {
            p: codes
                .p
                .map(|group| self.decode_position_clock_accuracy(group)),
            v: codes.v.map(|group| self.decode_velocity_accuracy(group)),
        })
    }

    fn public_accuracy_codes(&self, group: StoredAccuracyCodeGroup) -> Sp3AccuracyCodeGroup {
        let basis = self.accuracy_bases[group.basis_index];
        Sp3AccuracyCodeGroup {
            axis_exponents: [group.exponents[0], group.exponents[1], group.exponents[2]],
            clock_exponent: group.exponents[3],
            position_velocity_base: basis.position_velocity,
            clock_rate_base: basis.clock_rate,
        }
    }

    fn decode_position_clock_accuracy(
        &self,
        group: StoredAccuracyCodeGroup,
    ) -> Sp3PositionClockAccuracy {
        let basis = self.accuracy_bases[group.basis_index];
        Sp3PositionClockAccuracy {
            position_sigma_m: [
                decode_accuracy(group.exponents[0], 99, basis.position_velocity, 1.0e-3),
                decode_accuracy(group.exponents[1], 99, basis.position_velocity, 1.0e-3),
                decode_accuracy(group.exponents[2], 99, basis.position_velocity, 1.0e-3),
            ],
            clock_sigma_m: decode_accuracy(
                group.exponents[3],
                999,
                basis.clock_rate,
                crate::constants::C_M_S * 1.0e-12,
            ),
        }
    }

    fn decode_velocity_accuracy(&self, group: StoredAccuracyCodeGroup) -> Sp3VelocityAccuracy {
        let basis = self.accuracy_bases[group.basis_index];
        Sp3VelocityAccuracy {
            velocity_sigma_m_s: [
                decode_accuracy(group.exponents[0], 99, basis.position_velocity, 1.0e-7),
                decode_accuracy(group.exponents[1], 99, basis.position_velocity, 1.0e-7),
                decode_accuracy(group.exponents[2], 99, basis.position_velocity, 1.0e-7),
            ],
            clock_rate_sigma_m_s: decode_accuracy(
                group.exponents[3],
                999,
                basis.clock_rate,
                crate::constants::C_M_S * 1.0e-16,
            ),
        }
    }

    /// Aggregate the per-record SP3 orbit/clock prediction flags by epoch and
    /// compute the contiguous observed-through boundary.
    ///
    /// This uses the actual `P` flags carried by position records; it never
    /// assumes a fixed ultra-rapid observed duration. Individual cell flags
    /// remain available through [`Sp3::state`], [`Sp3::states_at`], and
    /// [`Sp3::clock_records_at`].
    pub fn prediction_summary(&self) -> Sp3PredictionSummary {
        let epochs: Vec<Sp3EpochPrediction> = self
            .epochs
            .iter()
            .copied()
            .zip(self.states.iter())
            .zip(self.clock_records.iter())
            .map(|((epoch, states), clock_records)| {
                let mut clock_predicted_satellites: Vec<GnssSatelliteId> = states
                    .iter()
                    .filter_map(|(satellite, state)| {
                        state.flags.clock_predicted.then_some(*satellite)
                    })
                    .collect();
                for (sat, rec) in clock_records {
                    if rec.flags.clock_predicted && !clock_predicted_satellites.contains(sat) {
                        clock_predicted_satellites.push(*sat);
                    }
                }
                clock_predicted_satellites.sort_unstable();
                Sp3EpochPrediction {
                    epoch,
                    orbit_predicted_satellites: states
                        .iter()
                        .filter_map(|(satellite, state)| {
                            state.flags.orbit_predicted.then_some(*satellite)
                        })
                        .collect(),
                    clock_predicted_satellites,
                }
            })
            .collect();
        let first_predicted = epochs.iter().position(|epoch| !epoch.is_observed());
        let observed_through = match first_predicted {
            Some(0) => None,
            Some(index) => self.epochs.get(index - 1).copied(),
            None => self.epochs.last().copied(),
        };

        Sp3PredictionSummary {
            epochs,
            observed_through,
        }
    }
}

impl core::str::FromStr for Sp3 {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

#[cfg(test)]
impl Sp3 {}

/// Parse an SP3 time-system label.
///
/// SP3-c/-d encode the time system in the `%c` descriptor line (chars 9-12).
/// SP3-a is implicitly GPST. Unknown labels return an error.
fn time_system_from_label(label: &str) -> Result<Sp3TimeSystem> {
    match label.trim() {
        "GPS" => Ok(Sp3TimeSystem::Gps),
        "GLO" => Ok(Sp3TimeSystem::Glonass),
        "GAL" => Ok(Sp3TimeSystem::Galileo),
        "TAI" => Ok(Sp3TimeSystem::Tai),
        "UTC" => Ok(Sp3TimeSystem::Utc),
        "QZS" => Ok(Sp3TimeSystem::Qzss),
        "BDT" | "BDS" => Ok(Sp3TimeSystem::Beidou),
        "IRN" => Ok(Sp3TimeSystem::Irnss),
        trimmed => Err(Error::Parse(format!(
            "unsupported SP3 time system '{trimmed}'"
        ))),
    }
}

/// Compute the integer-day / fraction split Julian date from a Gregorian UTC-ish
/// civil epoch, with the day fraction carried separately (Skyfield split
/// convention, matching [`JulianDateSplit`]).
///
/// SP3 epoch lines are civil dates in the file's *own* time system; we keep
/// them in that scale (no leap-second shifting here - that is a conversion
/// concern handled by the core `scales` machinery, not the parser). The
/// algorithm is the standard Fliegel-Van Flandern Gregorian-to-JDN, then the
/// time-of-day fraction. JDN is computed in integer arithmetic so the whole-day
/// boundary is exact; the fraction is the `f64` nearest to the exact fraction
/// of the day the epoch line states, rounded once ([`split_julian_date`]).
fn civil_to_julian_split(civil: validate::ValidCivil) -> Result<JulianDateSplit> {
    // Canonical civil-to-split conversion: the integer JDN places the `*.5`
    // civil-midnight boundary and the within-day clock fields become the
    // fraction. SP3 epochs are civil days in the file's own scale (no leap
    // second).
    let (jd_whole, fraction) = split_julian_date(
        civil.year as i32,
        civil.month as i32,
        civil.day as i32,
        civil.hour as i32,
        civil.minute as i32,
        civil.second,
    );
    let (jd_whole, fraction) = if civil.second >= 60.0 {
        // A leap label uses the following minute's boundary and a negative
        // residual. The boundary is midnight for UTC and 03:00 for GLONASS.
        let clock_seconds = i64::from(civil.hour) * 3_600 + i64::from(civil.minute) * 60;
        (
            jd_whole + (clock_seconds + 60) as f64 / SECONDS_PER_DAY,
            days_from_seconds(-61, civil.second),
        )
    } else {
        (jd_whole, fraction)
    };
    JulianDateSplit::new(jd_whole, fraction)
        .map_err(|error| Error::Parse(format!("invalid SP3 epoch Julian date: {error}")))
}

/// The split Julian date the reader built for an epoch line before 3.0.0: the
/// clock fields summed in `f64` and divided by the day, which rounds twice, so
/// an epoch with a fractional second could land a unit in the last place of
/// the fraction from [`civil_to_julian_split`]'s. Kept only so the writer can
/// restate an instant a 2.x reader produced from the same line.
fn civil_to_julian_split_2x(civil: validate::ValidCivil) -> Option<JulianDateSplit> {
    let mut jd_whole =
        julian_day_number(civil.year as i32, civil.month as i32, civil.day as i32) as f64 - 0.5;
    let day_seconds = civil.hour as f64 * SECONDS_PER_HOUR
        + civil.minute as f64 * SECONDS_PER_MINUTE
        + civil.second;
    let mut fraction = day_seconds / SECONDS_PER_DAY;
    if fraction > 1.0 {
        let carry = fraction.floor();
        jd_whole += carry;
        fraction -= carry;
    }
    JulianDateSplit::new(jd_whole, fraction).ok()
}

/// Conservative maximum for one logical SP3 record.
///
/// SP3-d defines the EOF field as `EOF` in columns 1-3 (`A3`) but does not
/// explicitly prescribe padding after column 3. Official ESA products pad the
/// record with ASCII spaces through column 80, official GFZ products have also
/// been observed padding through column 40, and other official products stop
/// at column 3. Sidereon accepts those interoperable forms while bounding the
/// record at the conventional 80-column width.
const SP3_RECORD_WIDTH: usize = 80;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EofRecordKind {
    Valid,
    Malformed,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MalformedEofRecord {
    line_number: usize,
    record_length: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TerminalRecordState {
    had_valid_record: bool,
    first_malformed_record: Option<MalformedEofRecord>,
    had_trailing_content: bool,
}

impl TerminalRecordState {
    const fn valid() -> Self {
        Self {
            had_valid_record: true,
            first_malformed_record: None,
            had_trailing_content: false,
        }
    }
}

/// Classify a complete logical record without performing a substring search.
fn classify_eof_record(line: &str) -> EofRecordKind {
    if let Some(padding) = line.strip_prefix("EOF") {
        if line.len() <= SP3_RECORD_WIDTH && padding.bytes().all(|byte| byte == b' ') {
            EofRecordKind::Valid
        } else {
            EofRecordKind::Malformed
        }
    } else if line
        .trim_start_matches(|character: char| character.is_ascii_whitespace())
        .starts_with("EOF")
    {
        EofRecordKind::Malformed
    } else {
        EofRecordKind::Other
    }
}

/// Incremental line-driven SP3 parser state machine.
struct Parser {
    version: Option<Sp3Version>,
    data_type: Option<Sp3DataType>,
    num_epochs: u64,
    /// Header line 1, whose start epoch is read once `%c` names the time
    /// system.
    line1: String,
    coordinate_system: String,
    orbit_type: String,
    agency: String,
    data_used: Option<String>,
    gnss_week: u32,
    seconds_of_week: f64,
    epoch_interval_s: f64,
    mjd: u32,
    mjd_fraction: f64,
    file_type: Option<String>,
    time_system: Option<Sp3TimeSystem>,
    pos_vel_base: Option<f64>,
    clock_rate_base: Option<f64>,
    /// `+`-line declared satellites, in file order.
    sat_list: Vec<GnssSatelliteId>,
    /// O(1) membership index mirroring [`Self::sat_list`].
    sat_set: HashSet<GnssSatelliteId>,
    declared_satellite_count: Option<usize>,
    declared_satellite_tokens: Vec<String>,
    /// `++`-line per-satellite accuracy codes, in satellite-list order.
    sat_accuracy_codes: Vec<u16>,
    /// Number of real (non-padding) `+`-line satellite slots seen, including any
    /// dropped because their token was unrepresentable. The `++` accuracy codes
    /// are positionally aligned with these declaration slots, so this is the axis
    /// the accuracy parser walks (not the filtered [`Self::sat_list`]).
    declared_sat_slots: usize,
    /// Declaration-slot indices (into the `declared_sat_slots` axis) whose token
    /// was unrepresentable and dropped from [`Self::sat_list`]. Their `++`
    /// accuracy columns must be skipped so the surviving satellites keep their own
    /// codes. Empty for every well-formed file, making the accuracy parse a no-op
    /// realignment in the common case.
    dropped_sat_slots: Vec<usize>,
    /// Cursor along the declaration-slot axis consumed by the `++` accuracy
    /// parser across one or more `++` lines.
    accuracy_slot_cursor: usize,
    /// `%c` descriptor lines seen so far (the first carries the time system).
    pc_count: u32,
    satellite_header_lines: usize,
    accuracy_header_lines: usize,
    float_header_lines: usize,
    integer_header_lines: usize,
    header_comment_lines: usize,
    /// Header line 1 parsed?
    have_line1: bool,
    /// Header line 2 parsed?
    have_line2: bool,
    /// Epoch currently being filled.
    current_epoch: Option<Instant>,
    epochs: Vec<Instant>,
    epoch_j2000_s: Vec<f64>,
    current_rtklib_epoch: Option<RtklibEpoch>,
    epoch_rtklib: Vec<(RtklibEpoch, usize)>,
    rtklib_sentinel_clocks_us: BTreeMap<(usize, GnssSatelliteId), f64>,
    states: Vec<BTreeMap<GnssSatelliteId, Sp3State>>,
    clock_records: Vec<BTreeMap<GnssSatelliteId, Sp3ClockRecord>>,
    record_accuracy_codes: Vec<BTreeMap<GnssSatelliteId, Sp3RecordAccuracyCodes>>,
    interp_raw: Vec<BTreeMap<GnssSatelliteId, RawNode>>,
    epoch_position_tokens: Vec<Vec<String>>,
    epoch_velocity_tokens: Vec<Vec<String>>,
    epoch_state_record_sequence: Vec<Vec<(char, String)>>,
    comments: Vec<String>,
    diagnostics: Diagnostics,
    terminal_record: TerminalRecordState,
}

impl Parser {
    fn new() -> Self {
        Self {
            version: None,
            data_type: None,
            num_epochs: 0,
            line1: String::new(),
            coordinate_system: String::new(),
            orbit_type: String::new(),
            agency: String::new(),
            data_used: None,
            gnss_week: 0,
            seconds_of_week: 0.0,
            epoch_interval_s: 0.0,
            mjd: 0,
            mjd_fraction: 0.0,
            file_type: None,
            time_system: None,
            pos_vel_base: None,
            clock_rate_base: None,
            sat_list: Vec::new(),
            sat_set: HashSet::new(),
            declared_satellite_count: None,
            declared_satellite_tokens: Vec::new(),
            sat_accuracy_codes: Vec::new(),
            declared_sat_slots: 0,
            dropped_sat_slots: Vec::new(),
            accuracy_slot_cursor: 0,
            pc_count: 0,
            satellite_header_lines: 0,
            accuracy_header_lines: 0,
            float_header_lines: 0,
            integer_header_lines: 0,
            header_comment_lines: 0,
            have_line1: false,
            have_line2: false,
            current_epoch: None,
            epochs: Vec::new(),
            epoch_j2000_s: Vec::new(),
            current_rtklib_epoch: None,
            epoch_rtklib: Vec::new(),
            rtklib_sentinel_clocks_us: BTreeMap::new(),
            states: Vec::new(),
            clock_records: Vec::new(),
            record_accuracy_codes: Vec::new(),
            interp_raw: Vec::new(),
            epoch_position_tokens: Vec::new(),
            epoch_velocity_tokens: Vec::new(),
            epoch_state_record_sequence: Vec::new(),
            comments: Vec::new(),
            diagnostics: Diagnostics::new(),
            terminal_record: TerminalRecordState::default(),
        }
    }

    fn feed(&mut self, raw: &str, line_number: usize) -> Result<()> {
        if self.terminal_record.had_valid_record {
            if !raw.bytes().all(|byte| byte == b' ') {
                self.terminal_record.had_trailing_content = true;
            }
            return Ok(());
        }
        // `str::lines` removes one LF or one CRLF separator. Any remaining CR,
        // LF, leading whitespace, or other byte is record content; SP3 columns
        // are significant, so it must not be trimmed here.
        let line = raw;

        match classify_eof_record(line) {
            EofRecordKind::Valid => {
                self.terminal_record.had_valid_record = true;
                return Ok(());
            }
            EofRecordKind::Malformed => {
                self.terminal_record
                    .first_malformed_record
                    .get_or_insert(MalformedEofRecord {
                        line_number,
                        record_length: line.len(),
                    });
                return Ok(());
            }
            EofRecordKind::Other => {}
        }
        if line.starts_with("/*") {
            if self.integer_header_lines >= 2 && self.epochs.is_empty() {
                self.header_comment_lines += 1;
            }
            // Comment line; columns 4.. are the text.
            // Blank records are mandatory structural padding, not semantic
            // comments. Count them above but do not add empty strings to the
            // public `comments` collection.
            if line.len() > 3 {
                let comment = line[3..].trim_end();
                if !comment.is_empty() {
                    self.comments.push(comment.to_string());
                }
            }
            return Ok(());
        }
        // Header line 2 (`##`) must be tested before line 1 (`#`).
        if line.starts_with("##") {
            self.parse_line2(line)?;
            return Ok(());
        }
        if line.starts_with('#') {
            self.parse_line1(line)?;
            return Ok(());
        }
        if line.starts_with('+') {
            if line.starts_with("++") {
                self.accuracy_header_lines += 1;
            } else {
                self.satellite_header_lines += 1;
            }
            self.parse_plus_line(line, line_number)?;
            return Ok(());
        }
        if line.starts_with("%c") {
            self.parse_pc_line(line)?;
            return Ok(());
        }
        if line.starts_with("%f") {
            self.parse_pf_line(line)?;
            return Ok(());
        }
        if line.starts_with("%i") {
            self.integer_header_lines += 1;
            // Float/int accuracy descriptor lines - not needed for the typed
            // state; skipped deterministically.
            return Ok(());
        }
        if line.starts_with('*') {
            self.parse_epoch_line(line)?;
            return Ok(());
        }
        if line.starts_with('P') {
            self.parse_position_line(line, line_number)?;
            return Ok(());
        }
        if line.starts_with('V') {
            self.parse_velocity_line(line, line_number)?;
            return Ok(());
        }
        if line.starts_with("EP") {
            self.diagnostics.push_skip(Skip {
                at: RecordRef::at_line(line_number),
                reason: SkipReason::UnsupportedRecordType("EP"),
            });
            return Ok(());
        }
        if line.starts_with("EV") {
            self.diagnostics.push_skip(Skip {
                at: RecordRef::at_line(line_number),
                reason: SkipReason::UnsupportedRecordType("EV"),
            });
            return Ok(());
        }
        if line.starts_with("/*")
            || line.starts_with("EOF")
            || line.starts_with("%/")
            || line.trim().is_empty()
        {
            return Ok(());
        }
        Err(Error::Parse(format!(
            "unrecognized SP3 line at line {line_number}: {line:?}"
        )))
    }

    /// Header line 1: `#cP2020 ...` / `#dV...`.
    fn parse_line1(&mut self, line: &str) -> Result<()> {
        // Minimum well-formed line-1 length per the standard.
        if line.len() < 55 {
            return Err(Error::Parse(format!(
                "SP3 header line 1 too short: {line:?}"
            )));
        }
        let chars: Vec<char> = line.chars().collect();
        let version = Sp3Version::from_char(chars[1])?;
        self.version = Some(version);
        self.data_type = Some(Sp3DataType::from_char(chars[2])?);
        // SP3-a predates the %c time-system descriptor and is implicitly GPST.
        // Set it here so a (correct) SP3-a file with no %c line still resolves,
        // while SP3-b/c/d are left as None until a valid %c line proves the
        // scale (a missing %c then becomes a hard error, not a GPST default).
        if matches!(version, Sp3Version::A) {
            self.time_system = Some(Sp3TimeSystem::Gps);
        }

        // Column layout per the SP3 standard, matching the (round-trip-tested)
        // refs/sp3 line-1 reader: num_epochs 32..40, observables 40..45,
        // coord_system 45..51, orbit_type 51..55, agency 55...
        self.num_epochs = field(line, 32, 40)
            .trim()
            .parse::<u64>()
            .map_err(|_| Error::Parse(format!("SP3 num_epochs unparsable in {line:?}")))?;
        // Keep line-1 start metadata for exact-product validation. These fields
        // were historically cosmetic to the base parser, so `finish` reads them
        // best-effort: malformed values remain parse-compatible but are
        // rejected by the exact validator as unavailable declared metadata.
        // Line 1 comes before `%c`, so the start is read once the time system
        // is known, under that system's civil-second policy.
        self.line1 = line.to_string();
        let raw_data_used = field(line, 40, 45).trim();
        self.data_used = if raw_data_used.is_empty() {
            None
        } else {
            Some(raw_data_used.to_string())
        };
        self.coordinate_system = field(line, 45, 51).trim().to_string();
        self.orbit_type = field(line, 51, 55).trim().to_string();
        self.agency = field_from(line, 55).trim().to_string();
        self.have_line1 = true;
        Ok(())
    }

    /// Header line 2: `## 2276  21600.00000000   900.00000000 60176 0.25...`.
    fn parse_line2(&mut self, line: &str) -> Result<()> {
        self.gnss_week = field(line, 3, 7)
            .trim()
            .parse::<u32>()
            .map_err(|_| Error::Parse(format!("SP3 GNSS week unparsable in {line:?}")))?;
        let seconds_of_week = field(line, 8, 23)
            .trim()
            .parse::<f64>()
            .map_err(|_| Error::Parse(format!("SP3 seconds-of-week unparsable in {line:?}")))?;
        self.seconds_of_week = exact_in_field(
            seconds_of_week,
            Some(LINE2_SECONDS_OF_WEEK_WIDTH),
            LINE2_SECONDS_OF_WEEK_DECIMALS,
            "seconds-of-week",
            line,
        )?;
        let epoch_interval_s = field(line, 24, 38)
            .trim()
            .parse::<f64>()
            .map_err(|_| Error::Parse(format!("SP3 epoch interval unparsable in {line:?}")))?;
        self.epoch_interval_s = exact_in_field(
            epoch_interval_s,
            Some(LINE2_INTERVAL_WIDTH),
            LINE2_INTERVAL_DECIMALS,
            "epoch interval",
            line,
        )?;
        self.mjd = field(line, 39, 44)
            .trim()
            .parse::<u32>()
            .map_err(|_| Error::Parse(format!("SP3 MJD unparsable in {line:?}")))?;
        let mjd_fraction = strict_f64(field_from(line, 45), "mjd_fraction")
            .map_err(|error| map_field_error(error, line))?;
        self.mjd_fraction = exact_in_field(
            mjd_fraction,
            None,
            LINE2_MJD_FRACTION_DECIMALS,
            "MJD fraction",
            line,
        )?;
        self.have_line2 = true;
        Ok(())
    }

    /// `+` satellite-list line: `+   32   G01G02...` (3-char SV tokens from
    /// column 9 in groups of 17). Continuation `+` lines append more tokens.
    fn parse_plus_line(&mut self, line: &str, line_number: usize) -> Result<()> {
        if line.starts_with("++") {
            return self.parse_accuracy_line(line);
        }
        if self.satellite_header_lines == 1 {
            self.declared_satellite_count = field(line, 3, 6).trim().parse::<usize>().ok();
        }
        // SV tokens start at column 9 (0-based), each 3 chars, up to 17 per line.
        let mut col = 9;
        while col + 3 <= line.len() {
            let token = field(line, col, col + 3);
            let trimmed = token.trim();
            // Unused satellite slots are zero-filled, not a declaration. The
            // SP3 zero-fill varies between producers (`  0`, ` 00`, `000`), so
            // any all-zero (or blank) token is padding - never a satellite,
            // whose token is a system letter + PRN (or, in SP3-a, a non-zero
            // numeric PRN). Misreading ` 00` as an unrepresentable satellite
            // inflates `skipped_records` and breaks the parse/write/parse
            // round trip (the writer re-emits the canonical `  0`).
            if trimmed.is_empty() || trimmed.bytes().all(|b| b == b'0') {
                col += 3;
                continue;
            }
            // This is a real declaration slot; the `++` accuracy codes are aligned
            // to this axis, so track its index whether or not the token resolves.
            let slot_index = self.declared_sat_slots;
            self.declared_sat_slots += 1;
            self.declared_satellite_tokens.push(trimmed.to_owned());
            if let Some(id) = parse_sv_token(token, self.version) {
                if self.sat_set.insert(id) {
                    self.sat_list.push(id);
                }
            } else {
                // A declared satellite whose token names no GNSS constellation
                // (an SP3-d `Lnn` Low-Earth Orbiter, say) is dropped from the
                // satellite list, but counted rather than dropped
                // silently - consistent with the position/velocity record paths
                // (see `Sp3::skipped_records`). Record the slot so its accuracy
                // column is skipped, keeping the surviving codes aligned.
                self.push_unrepresentable_satellite_skip(line_number, token);
                self.dropped_sat_slots.push(slot_index);
            }
            col += 3;
        }
        Ok(())
    }

    /// `++` per-satellite accuracy-code line: 3-char integer fields from column
    /// 9, aligned with the `+` declaration slots.
    ///
    /// The columns track the `+` declaration order, so a column whose declaration
    /// slot was dropped (an unrepresentable satellite) is read and discarded, not
    /// pushed - otherwise the surviving satellites would inherit a neighbour's
    /// accuracy code. With no dropped slots this is exactly the 1:1 push as before.
    fn parse_accuracy_line(&mut self, line: &str) -> Result<()> {
        let mut col = 9;
        while col + 3 <= line.len() && self.accuracy_slot_cursor < self.declared_sat_slots {
            let token = field(line, col, col + 3);
            let trimmed = token.trim();
            let code = if trimmed.is_empty() {
                0
            } else {
                validate::strict_int::<u16>(trimmed, "satellite_accuracy_code")
                    .map_err(|error| map_field_error(error, line))?
            };
            if !self.dropped_sat_slots.contains(&self.accuracy_slot_cursor) {
                self.sat_accuracy_codes.push(code);
            }
            self.accuracy_slot_cursor += 1;
            col += 3;
        }
        Ok(())
    }

    /// `%c` descriptor: the first one (chars 9-12) carries the time system.
    fn parse_pc_line(&mut self, line: &str) -> Result<()> {
        if self.pc_count == 0 {
            // SP3-a is implicitly GPST regardless of descriptor content.
            if matches!(self.version, Some(Sp3Version::A)) {
                self.time_system = Some(Sp3TimeSystem::Gps);
            } else if line.len() >= 12 {
                let label = field(line, 9, 12);
                let trimmed = label.trim();
                // STRICT: a blank time-system field on the first %c is not GPST,
                // it is malformed. Reject rather than silently defaulting so a
                // precise pipeline never mis-attributes an epoch's scale.
                if trimmed.is_empty() {
                    return Err(Error::Parse(format!(
                        "SP3 %c time system is blank in {line:?}"
                    )));
                }
                self.time_system = Some(time_system_from_label(label)?);
            } else {
                // STRICT: a short %c line for SP3-b/c/d carries no time system
                // we can trust. Reject rather than defaulting to GPST.
                return Err(Error::Parse(format!(
                    "SP3 %c descriptor too short to carry a time system: {line:?}"
                )));
            }

            let raw_file_type = field(line, 3, 5).trim();
            self.file_type = if raw_file_type.is_empty() {
                None
            } else {
                Some(raw_file_type.to_string())
            };
        }
        self.pc_count += 1;
        Ok(())
    }

    /// `%f` floating-point descriptor line: the first one carries the pos/vel
    /// and clock/rate standard-deviation bases in columns 4-13 and 15-26.
    ///
    /// A blank field is "no base declared"; a present one must be a finite
    /// number, and is then kept exactly as written. The canonical layout states
    /// these as `F10.7` and `F12.9`, but the fields themselves are ten and
    /// twelve bytes of decimal text: a source writing `1.25000001` there stated
    /// a value that reads back unambiguously, and rejecting it would refuse a
    /// file that says what it means. Whether the canonical columns can restate
    /// such a value is the writer's question, answered by
    /// [`Sp3WriteError::PrecisionNotRepresentable`].
    fn parse_pf_line(&mut self, line: &str) -> Result<()> {
        if self.float_header_lines == 0 {
            self.pos_vel_base = parse_pf_base(line, 3, 13, "pos_vel_base")?;
            self.clock_rate_base = parse_pf_base(line, 14, 26, "clock_rate_base")?;
        }
        self.float_header_lines += 1;
        Ok(())
    }

    /// Epoch line: `*  2020  6 24  0  0  0.00000000`.
    fn parse_epoch_line(&mut self, line: &str) -> Result<()> {
        // STRICT: by the time we reach data, the time system must be known -
        // implicitly GPST for SP3-a (set at line 1), or from a valid first %c
        // line for SP3-b/c/d. A missing/blank/short %c is an error, never GPST.
        let time_system = self.time_system.ok_or_else(|| {
            Error::Parse("SP3 epoch encountered with no time system (missing %c descriptor)".into())
        })?;
        let scale = time_system.time_scale();
        const EPOCH_COLUMNS: [(usize, usize); 7] = [
            (0, 1),   // `*`
            (3, 7),   // Year: cols 4..7 (I4)
            (8, 10),  // Month: cols 9..10 (I2)
            (11, 13), // Day: cols 12..13 (I2)
            (14, 16), // Hour: cols 15..16 (I2)
            (17, 19), // Minute: cols 18..19 (I2)
            (20, 31), // Second: cols 21..31 (F11.8)
        ];

        let (year, month, day, hour, minute, seconds) =
            if let Some([_, y_str, mo_str, d_str, h_str, mi_str, s_str]) =
                fixed_record(line, EPOCH_COLUMNS)
            {
                let year = y_str
                    .parse::<i64>()
                    .map_err(|_| Error::Parse(format!("SP3 epoch year {y_str:?} unparsable")))?;
                let month = mo_str
                    .parse::<i64>()
                    .map_err(|_| Error::Parse(format!("SP3 epoch month {mo_str:?} unparsable")))?;
                let day = d_str
                    .parse::<i64>()
                    .map_err(|_| Error::Parse(format!("SP3 epoch day {d_str:?} unparsable")))?;
                let hour = h_str
                    .parse::<i64>()
                    .map_err(|_| Error::Parse(format!("SP3 epoch hour {h_str:?} unparsable")))?;
                let minute = mi_str
                    .parse::<i64>()
                    .map_err(|_| Error::Parse(format!("SP3 epoch minute {mi_str:?} unparsable")))?;
                let seconds = s_str
                    .parse::<f64>()
                    .map_err(|_| Error::Parse(format!("SP3 epoch seconds {s_str:?} unparsable")))?;
                (year, month, day, hour, minute, seconds)
            } else {
                let body = &line[1..];
                let mut it = body.split_whitespace();
                let year: i64 = next_field(&mut it, "epoch year")?;
                let month: i64 = next_field(&mut it, "epoch month")?;
                let day: i64 = next_field(&mut it, "epoch day")?;
                let hour: i64 = next_field(&mut it, "epoch hour")?;
                let minute: i64 = next_field(&mut it, "epoch minute")?;
                let seconds: f64 = next_field(&mut it, "epoch seconds")?;
                (year, month, day, hour, minute, seconds)
            };
        // The epoch instant is written back through this same `F11.8` field, so
        // seconds carrying more precision than it expresses would re-parse as a
        // different instant and shift the epoch (`0.0000009999` re-emits as
        // `0.00000100`). Same rule the record and header line-2 values apply.
        let seconds = exact_in_field(
            seconds,
            Some(EPOCH_SECONDS_WIDTH),
            EPOCH_SECONDS_DECIMALS,
            "epoch seconds",
            line,
        )?;

        let civil = validate::civil_datetime_with_second_policy(
            year,
            month,
            day,
            hour,
            minute,
            seconds,
            time_system.civil_second_policy(),
        )
        .map_err(|error| map_field_error(error, line))?;
        let split = civil_to_julian_split(civil)?;
        let epoch_j2000_s = j2000_seconds(
            civil.year as i32,
            civil.month as i32,
            civil.day as i32,
            civil.hour as i32,
            civil.minute as i32,
            civil.second,
        );
        let epoch = Instant {
            scale,
            repr: InstantRepr::JulianDate(split),
        };
        self.epochs.push(epoch);
        self.epoch_j2000_s.push(epoch_j2000_s);
        self.current_rtklib_epoch = Some(
            RtklibEpoch::from_valid_civil(
                civil.year as i32,
                civil.month as i32,
                civil.day as i32,
                civil.hour as i32,
                civil.minute as i32,
                civil.second,
            )
            .ok_or(Error::EpochOutOfRange)?,
        );
        let sat_cap = self.sat_list.len();
        self.states.push(BTreeMap::new());
        self.clock_records.push(BTreeMap::new());
        self.record_accuracy_codes.push(BTreeMap::new());
        self.interp_raw.push(BTreeMap::new());
        self.epoch_position_tokens.push(Vec::with_capacity(sat_cap));
        self.epoch_velocity_tokens.push(Vec::new());
        self.epoch_state_record_sequence
            .push(Vec::with_capacity(sat_cap));
        self.current_epoch = Some(epoch);
        Ok(())
    }

    /// Position+clock record: `PG01  x  y  z  clk  ...flags`.
    // invariant: current_epoch is checked immediately before the synchronized raw lists.
    #[allow(clippy::expect_used)]
    fn parse_position_line(&mut self, line: &str, line_number: usize) -> Result<()> {
        if self.current_epoch.is_none() {
            return Err(Error::Parse(
                "SP3 position record before any epoch line".into(),
            ));
        }
        if line.len() < 46 {
            return Err(Error::Parse(format!(
                "SP3 position record truncated before vector fields in {line:?}"
            )));
        }
        let token = field(line, 1, 4);
        let trimmed_token = validate::trim_fast(token);
        self.epoch_position_tokens
            .last_mut()
            .expect("current epoch has a raw position-token list")
            .push(trimmed_token.to_owned());
        self.epoch_state_record_sequence
            .last_mut()
            .expect("current epoch has a raw state-record sequence")
            .push(('P', trimmed_token.to_owned()));
        let Some(sat) = parse_sv_token(token, self.version) else {
            // A token that does not parse to a representable `GnssSatelliteId`
            // (an SP3-d `Lnn` Low-Earth Orbiter, say) is an independent,
            // unsupported record. One such record must
            // not reject the whole file - skip and count it, mirroring nav
            // `parse_glonass` and `parse_tle_file`.
            self.push_unrepresentable_satellite_skip(line_number, token);
            return Ok(());
        };

        // The header `+` lines are the authoritative satellite declaration; a
        // position record for an undeclared satellite is malformed. Accepting it
        // would store a state the writer (which emits only declared satellites)
        // cannot reproduce, breaking parse/encode/parse round-tripping.
        if !self.sat_set.contains(&sat) {
            return Err(Error::Parse(format!(
                "SP3 position record for satellite {token:?} not in the header satellite list"
            )));
        }

        let x_km = parse_coord(line, 4, 18)?;
        let y_km = parse_coord(line, 18, 32)?;
        let z_km = parse_coord(line, 32, 46)?;
        let raw_clock_us = parse_clock_us(line)?;
        if [x_km, y_km, z_km, raw_clock_us.unwrap_or(0.0)]
            .into_iter()
            .any(rtklib::readsp3_field_present)
        {
            if let Some(epoch) = self.current_rtklib_epoch.take() {
                self.epoch_rtklib.push((epoch, self.states.len() - 1));
            }
        }
        let clock_us = raw_clock_us.filter(|us| us.abs() < BAD_CLOCK_US);
        if let Some(value) = raw_clock_us
            .filter(|&value| clock_us.is_none() && (value - BAD_CLOCK_US).abs() >= 1.0e-6)
        {
            let index = self.states.len() - 1;
            self.rtklib_sentinel_clocks_us.insert((index, sat), value);
        }

        // All-zero position is the missing-orbit sentinel. If a valid clock estimate
        // is present, retain it independently as a clock-only record without fabricating
        // a zero orbit or interpolation node. If clock is absent as well, the satellite
        // is absent and skipped without diagnostic warning.
        if x_km == MISSING_POSITION_KM && y_km == MISSING_POSITION_KM && z_km == MISSING_POSITION_KM
        {
            if let Some(us) = clock_us {
                let flags = parse_flags(line);
                let clock_rec = Sp3ClockRecord {
                    clock_s: us * US_TO_S,
                    clock_us: us,
                    velocity: None,
                    clock_rate_s_s: None,
                    clock_rate_raw: None,
                    flags,
                };
                let idx = self.clock_records.len() - 1;
                self.clock_records[idx].insert(sat, clock_rec);
                self.record_accuracy_codes[idx].insert(
                    sat,
                    Sp3RecordAccuracyCodes {
                        p: Some(StoredAccuracyCodeGroup {
                            basis_index: 0,
                            exponents: parse_accuracy_codes(line)?,
                        }),
                        v: None,
                    },
                );
            }
            return Ok(());
        }

        let clock_s = clock_us.map(|us| us * US_TO_S);

        let flags = parse_flags(line);

        let position = ItrfPositionM::new(x_km * KM_TO_M, y_km * KM_TO_M, z_km * KM_TO_M)
            .map_err(|e| Error::Parse(format!("SP3 invalid position record: {e}")))?;
        let state = Sp3State {
            position,
            clock_s,
            velocity: None,
            clock_rate_s_s: None,
            flags,
        };
        let idx = self.states.len() - 1;
        self.states[idx].insert(sat, state);
        self.record_accuracy_codes[idx].insert(
            sat,
            Sp3RecordAccuracyCodes {
                p: Some(StoredAccuracyCodeGroup {
                    basis_index: 0,
                    exponents: parse_accuracy_codes(line)?,
                }),
                v: None,
            },
        );
        // Keep the native-unit node for the interpolation path (see RawNode):
        // the spline must fit the file's own km/us, not the km->m->km round trip.
        self.interp_raw[idx].insert(
            sat,
            RawNode {
                km: [x_km, y_km, z_km],
                clock_us,
                clock_event: flags.clock_event,
            },
        );
        Ok(())
    }

    /// Velocity record: `VG01  vx  vy  vz  clkrate ...`. Augments the matching
    /// position or clock record at the current epoch (must follow it).
    // invariant: current_epoch is checked immediately before the synchronized raw lists.
    #[allow(clippy::expect_used)]
    fn parse_velocity_line(&mut self, line: &str, line_number: usize) -> Result<()> {
        if self.current_epoch.is_none() {
            return Err(Error::Parse(
                "SP3 velocity record before any epoch line".into(),
            ));
        }
        if line.len() < 46 {
            return Err(Error::Parse(format!(
                "SP3 velocity record truncated before vector fields in {line:?}"
            )));
        }
        let token = field(line, 1, 4);
        self.epoch_velocity_tokens
            .last_mut()
            .expect("current epoch has a raw velocity-token list")
            .push(token.trim().to_owned());
        self.epoch_state_record_sequence
            .last_mut()
            .expect("current epoch has a raw state-record sequence")
            .push(('V', token.trim().to_owned()));
        let Some(sat) = parse_sv_token(token, self.version) else {
            // Unparsable / out-of-range satellite token: skip and count, same
            // as the position-record path above.
            self.push_unrepresentable_satellite_skip(line_number, token);
            return Ok(());
        };

        // SP3 velocity is in dm/s; read each axis independently (the refs/sp3
        // crate has a bug here that reuses Y for X - we do not).
        let vx_dm_s = parse_coord(line, 4, 18)?;
        let vy_dm_s = parse_coord(line, 18, 32)?;
        let vz_dm_s = parse_coord(line, 32, 46)?;

        let missing_velocity = vx_dm_s == MISSING_VELOCITY_DM_S
            && vy_dm_s == MISSING_VELOCITY_DM_S
            && vz_dm_s == MISSING_VELOCITY_DM_S;
        let velocity = ItrfVelocityMS::new(
            vx_dm_s * DM_S_TO_M_S,
            vy_dm_s * DM_S_TO_M_S,
            vz_dm_s * DM_S_TO_M_S,
        )
        .map_err(|e| Error::Parse(format!("SP3 invalid velocity record: {e}")))?;

        // Clock-rate field shares the clock column; bad-clock sentinel applies.
        let clock_rate_raw = parse_clock_us(line)?.filter(|value| value.abs() < BAD_CLOCK_US);
        let clock_rate_s_s = clock_rate_raw.map(|rate| rate * CLOCK_RATE_TO_S_PER_S);

        let idx = self.states.len() - 1;
        let retained_record =
            self.states[idx].contains_key(&sat) || self.clock_records[idx].contains_key(&sat);
        let v_accuracy_codes = if retained_record {
            Some(parse_accuracy_codes(line)?)
        } else {
            None
        };
        if let Some(state) = self.states[idx].get_mut(&sat) {
            if !missing_velocity {
                state.velocity = Some(velocity);
            }
            if clock_rate_s_s.is_some() {
                state.clock_rate_s_s = clock_rate_s_s;
            }
            if let Some(exponents) = v_accuracy_codes {
                self.record_accuracy_codes[idx].entry(sat).or_default().v =
                    Some(StoredAccuracyCodeGroup {
                        basis_index: 0,
                        exponents,
                    });
            }
        } else if let Some(clock_rec) = self.clock_records[idx].get_mut(&sat) {
            if !missing_velocity {
                clock_rec.velocity = Some(velocity);
            }
            if clock_rate_s_s.is_some() {
                clock_rec.clock_rate_s_s = clock_rate_s_s;
                clock_rec.clock_rate_raw = clock_rate_raw;
            }
            if let Some(exponents) = v_accuracy_codes {
                self.record_accuracy_codes[idx].entry(sat).or_default().v =
                    Some(StoredAccuracyCodeGroup {
                        basis_index: 0,
                        exponents,
                    });
            }
        } else {
            // A V-record always follows its P-record for the same satellite
            // at the same epoch (SP3 format invariant). With no preceding
            // P-record this satellite has NO valid position or clock at this epoch;
            // synthesizing one (e.g. the geocenter (0,0,0)) would fabricate
            // an orbit that the all-zero missing-orbit guard exists to
            // reject, and would leak through the public state()/states_at().
            // Treat it as malformed and skip - consistent with the parser's
            // tolerant skipping of other malformed records. No state is
            // inserted, so the satellite stays UnknownSatellite at this
            // epoch and no (0,0,0) position is ever exposed. A record carrying
            // a velocity or a clock rate is counted as skipped, so that value
            // is not lost silently. One carrying only the missing-velocity and
            // bad-clock-rate sentinels states nothing, which is how the format
            // writes the `V` line of a satellite absent at this epoch, and is
            // not a skip.
            if !missing_velocity || clock_rate_s_s.is_some() {
                self.diagnostics.push_skip(Skip {
                    at: RecordRef::at_line(line_number).with_satellite(token),
                    reason: SkipReason::InconsistentRecord(
                        "velocity record with no position record for its satellite at this epoch",
                    ),
                });
            }
        }
        Ok(())
    }

    fn push_unrepresentable_satellite_skip(&mut self, line_number: usize, token: &str) {
        self.diagnostics.push_skip(Skip {
            at: RecordRef::at_line(line_number).with_satellite(token),
            reason: SkipReason::UnrepresentableSatellite,
        });
    }

    fn finish(self) -> Result<Sp3> {
        if !self.have_line1 {
            return Err(Error::Parse("SP3 missing header line 1".into()));
        }
        if !self.have_line2 {
            return Err(Error::Parse("SP3 missing header line 2".into()));
        }
        let version = self
            .version
            .ok_or_else(|| Error::Parse("SP3 version not determined".into()))?;
        let data_type = self
            .data_type
            .ok_or_else(|| Error::Parse("SP3 data type not determined".into()))?;
        // STRICT: SP3-a is implicitly GPST (set at line 1); SP3-b/c/d must have
        // proved their scale from a valid first %c line. Never default here.
        let time_system = self.time_system.ok_or_else(|| {
            Error::Parse(
                "SP3 time system not determined (missing/short/blank %c descriptor)".into(),
            )
        })?;
        let time_scale = time_system.time_scale();
        let start_policy = time_system.civil_second_policy();
        let declared_start_j2000_s = parse_declared_start_j2000_s(&self.line1, start_policy);
        let declared_start = parse_declared_start_label(&self.line1, start_policy);

        let mut satellite_accuracy_codes = self.sat_accuracy_codes;
        satellite_accuracy_codes.truncate(self.sat_list.len());
        satellite_accuracy_codes.resize(self.sat_list.len(), 0);
        let skipped_records = self.diagnostics.skips.len();
        let accuracy_bases = vec![Sp3AccuracyBase {
            position_velocity: self.pos_vel_base,
            clock_rate: self.clock_rate_base,
        }];

        let header = Sp3Header {
            version,
            data_type,
            num_epochs: self.epochs.len() as u64,
            data_used: self.data_used,
            coordinate_system: self.coordinate_system,
            orbit_type: self.orbit_type,
            agency: self.agency,
            gnss_week: self.gnss_week,
            seconds_of_week: self.seconds_of_week,
            epoch_interval_s: self.epoch_interval_s,
            mjd: self.mjd,
            mjd_fraction: self.mjd_fraction,
            file_type: self.file_type,
            time_system,
            time_scale,
            pos_vel_base: self.pos_vel_base,
            clock_rate_base: self.clock_rate_base,
            satellites: self.sat_list,
            satellite_accuracy_codes,
        };

        let parsed_epochs = self.epochs.clone();
        Ok(Sp3 {
            header,
            epochs: self.epochs,
            declared_num_epochs: self.num_epochs,
            declared_start_j2000_s,
            declared_start_tick: declared_start.map(|label| label.tick),
            declared_start_leap: declared_start.is_some_and(|label| label.leap),
            terminal_record: self.terminal_record,
            satellite_header_lines: self.satellite_header_lines,
            accuracy_header_lines: self.accuracy_header_lines,
            time_system_header_lines: self.pc_count as usize,
            float_header_lines: self.float_header_lines,
            integer_header_lines: self.integer_header_lines,
            header_comment_lines: self.header_comment_lines,
            declared_satellite_count: self.declared_satellite_count,
            declared_satellite_tokens: self.declared_satellite_tokens,
            epoch_position_tokens: self.epoch_position_tokens,
            epoch_velocity_tokens: self.epoch_velocity_tokens,
            epoch_state_record_sequence: self.epoch_state_record_sequence,
            epoch_j2000_s: self.epoch_j2000_s,
            parsed_epochs,
            dense_index: DenseIndexCache::new(),
            rtklib_epochs_increasing: self
                .epoch_rtklib
                .windows(2)
                .all(|pair| pair[1].0.seconds_since(pair[0].0) > 0.0),
            epoch_rtklib: self.epoch_rtklib,
            rtklib_sentinel_clocks_us: self.rtklib_sentinel_clocks_us,
            states: self.states,
            clock_records: self.clock_records,
            record_accuracy_codes: self.record_accuracy_codes,
            accuracy_bases,
            interp_raw: self.interp_raw,
            interpolation: Sp3InterpolationOptions::default(),
            comments: self.comments,
            skipped_records,
        })
    }
}

/// Best-effort parse of the civil start epoch carried on SP3 header line 1,
/// a label in the product time system read under that system's `policy`.
///
/// Exact validation treats `None` as an integrity failure. Keeping this helper
/// non-fallible preserves the long-standing permissive behavior of `Sp3::parse`
/// for callers that only consume epoch records.
fn parse_declared_start_j2000_s(line: &str, policy: validate::CivilSecondPolicy) -> Option<f64> {
    let year = field(line, 3, 7).trim().parse::<i64>().ok()?;
    let month = field(line, 8, 10).trim().parse::<i64>().ok()?;
    let day = field(line, 11, 13).trim().parse::<i64>().ok()?;
    let hour = field(line, 14, 16).trim().parse::<i64>().ok()?;
    let minute = field(line, 17, 19).trim().parse::<i64>().ok()?;
    let second = field(line, 20, 31).trim().parse::<f64>().ok()?;
    let civil =
        validate::civil_datetime_with_second_policy(year, month, day, hour, minute, second, policy)
            .ok()?;
    Some(j2000_seconds(
        civil.year as i32,
        civil.month as i32,
        civil.day as i32,
        civil.hour as i32,
        civil.minute as i32,
        civil.second,
    ))
}

/// Parse line 1's civil start directly onto the epoch record's 10 ns axis,
/// under the product time system's `policy`. The whole civil second is
/// converted in integer calendar arithmetic; the F11.8 seconds text supplies
/// subsecond ticks without adding it to a large floating J2000 origin.
fn parse_declared_start_label(
    line: &str,
    policy: validate::CivilSecondPolicy,
) -> Option<grid::EpochLabel> {
    use self::grid::{TICKS_PER_DAY, TICKS_PER_SECOND};

    let year = field(line, 3, 7).trim().parse::<i32>().ok()?;
    let month = field(line, 8, 10).trim().parse::<i32>().ok()?;
    let day = field(line, 11, 13).trim().parse::<i32>().ok()?;
    let hour = field(line, 14, 16).trim().parse::<i32>().ok()?;
    let minute = field(line, 17, 19).trim().parse::<i32>().ok()?;
    let raw_second = field(line, 20, 31).trim();
    let second = raw_second.parse::<f64>().ok()?;
    let civil = validate::civil_datetime_with_second_policy(
        i64::from(year),
        i64::from(month),
        i64::from(day),
        i64::from(hour),
        i64::from(minute),
        second,
        policy,
    )
    .ok()?;
    let fractional_ticks = decimal_seconds_to_ticks(raw_second)?;
    let day_delta = crate::astro::time::scales::julian_day_number(
        civil.year as i32,
        civil.month as i32,
        civil.day as i32,
    ) as i128
        - crate::astro::time::scales::julian_day_number(2000, 1, 1) as i128;
    Some(grid::EpochLabel {
        tick: day_delta * TICKS_PER_DAY - (J2000_NOON_OFFSET_S as i128) * TICKS_PER_SECOND
            + i128::from(civil.hour) * 3_600 * TICKS_PER_SECOND
            + i128::from(civil.minute) * 60 * TICKS_PER_SECOND
            + fractional_ticks,
        leap: civil.second >= 60.0,
    })
}

/// Convert a nonnegative decimal second token to exact 10 ns ticks. Tokens
/// beyond F11.8 precision are unavailable to exact validation, while the base
/// parser remains permissive.
fn decimal_seconds_to_ticks(raw: &str) -> Option<i128> {
    let (whole, fraction) = raw.split_once('.').unwrap_or((raw, ""));
    if (whole.is_empty() && fraction.is_empty()) || !whole.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    if !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let significant_fraction = fraction.trim_end_matches('0');
    if significant_fraction.len() > 8 {
        return None;
    }
    let whole = if whole.is_empty() {
        0
    } else {
        whole.parse::<i128>().ok()?
    };
    let fraction_value = if significant_fraction.is_empty() {
        0
    } else {
        significant_fraction.parse::<i128>().ok()?
            * 10_i128.pow((8 - significant_fraction.len()) as u32)
    };
    Some(whole * 100_000_000 + fraction_value)
}

/// Parse a fixed-column float coordinate, mapping failures to a parse error
/// that names the offending text.
fn parse_coord(line: &str, start: usize, end: usize) -> Result<f64> {
    let raw = validate::trim_fast(field(line, start, end));
    let value = strict_f64(raw, "coordinate").map_err(|error| map_field_error(error, line))?;
    exact_in_field_from_raw(
        raw,
        value,
        Some(RECORD_VALUE_WIDTH),
        RECORD_VALUE_DECIMALS,
        "coordinate",
        line,
    )
}

fn exact_in_field_from_raw(
    raw: &str,
    value: f64,
    width: Option<usize>,
    decimals: usize,
    what: &str,
    line: &str,
) -> Result<f64> {
    if !value.is_finite() {
        return Ok(value);
    }
    if !validate::representable_in_fixed_field_from_raw(raw, value, width, decimals) {
        let field = match width {
            Some(width) => format!("F{width}.{decimals}"),
            None => format!("F.{decimals}"),
        };
        return Err(Error::Parse(format!(
            "SP3 {what} {value} is not representable in its {field} field in {line:?}"
        )));
    }
    Ok(value)
}

/// Reject a value the record's fixed-column field cannot re-emit unchanged.
///
/// Every parsed value is written back through the same `Fw.d` format, so one
/// carrying more precision than the field expresses - or one too wide for its
/// columns - re-parses as a different number and the parse -> write -> parse
/// identity breaks. This is the same rule the satellite-list check applies:
/// never accept a record the writer cannot reproduce. `width` is `None` for a
/// field the format does not column-bound.
///
/// Non-finite values are left to the callers that already model them: the
/// record fields reject them through [`strict_f64`], and the permissive header
/// path carries them to exact validation, which reports them as the typed
/// non-finite start-metadata / cadence integrity failures.
fn exact_in_field(
    value: f64,
    width: Option<usize>,
    decimals: usize,
    what: &str,
    line: &str,
) -> Result<f64> {
    if !value.is_finite() {
        return Ok(value);
    }
    if !validate::representable_in_fixed_field(value, width, decimals) {
        let field = match width {
            Some(width) => format!("F{width}.{decimals}"),
            None => format!("F.{decimals}"),
        };
        return Err(Error::Parse(format!(
            "SP3 {what} {value} is not representable in its {field} field in {line:?}"
        )));
    }
    Ok(value)
}

/// Parse the clock column (chars 46..60), retaining its numeric sentinel.
fn parse_clock_us(line: &str) -> Result<Option<f64>> {
    if line.len() <= 46 {
        return Ok(None);
    }
    let raw = validate::trim_fast(field(line, 46, 60));
    if raw.is_empty() {
        return Ok(None);
    }
    let value = strict_f64(raw, "clock").map_err(|error| map_field_error(error, line))?;
    if value.abs() >= BAD_CLOCK_US {
        return Ok(Some(value));
    }
    exact_in_field_from_raw(
        raw,
        value,
        Some(RECORD_VALUE_WIDTH),
        RECORD_VALUE_DECIMALS,
        "clock",
        line,
    )
    .map(Some)
}

fn parse_accuracy_codes(line: &str) -> Result<[Option<i16>; 4]> {
    let mut exponents = [None; 4];
    for (index, (start, end)) in [(61, 63), (64, 66), (67, 69), (70, 73)]
        .into_iter()
        .enumerate()
    {
        let raw = validate::trim_fast(field(line, start, end));
        if !raw.is_empty() {
            exponents[index] = Some(
                validate::strict_int::<i16>(raw, "record_accuracy_exponent")
                    .map_err(|error| map_field_error(error, line))?,
            );
        }
    }
    Ok(exponents)
}

fn decode_accuracy(
    exponent: Option<i16>,
    too_large_code: i16,
    base: Option<f64>,
    unit_scale: f64,
) -> Sp3AccuracyValue {
    let Some(exponent) = exponent else {
        return Sp3AccuracyValue::Unknown;
    };
    if exponent == too_large_code {
        return Sp3AccuracyValue::TooLarge;
    }
    let Some(base) = base.filter(|value| value.is_finite() && *value > 0.0) else {
        return Sp3AccuracyValue::InvalidBase;
    };
    let native_sigma = crate::astro::math::powi(base, i32::from(exponent));
    let sigma = if native_sigma.is_finite() && native_sigma > 0.0 {
        native_sigma * unit_scale
    } else {
        scaled_integer_power(base, exponent, unit_scale)
    };
    if !sigma.is_finite() || sigma <= 0.0 {
        Sp3AccuracyValue::Overflow
    } else {
        Sp3AccuracyValue::Known(sigma)
    }
}

fn scaled_integer_power(base: f64, exponent: i16, unit_scale: f64) -> f64 {
    let power = i32::from(exponent).unsigned_abs();
    let (mut factor_mantissa, mut factor_exponent) = normalized_binary(base);
    if exponent < 0 {
        factor_mantissa = factor_mantissa.recip();
        factor_exponent = -factor_exponent;
        if factor_mantissa < 1.0 {
            factor_mantissa *= 2.0;
            factor_exponent -= 1;
        }
    }
    let mut result = (1.0, 0_i32);
    let mut factor = (factor_mantissa, factor_exponent);
    let mut remaining_power = power;
    while remaining_power != 0 {
        if remaining_power & 1 != 0 {
            result = multiply_normalized(result, factor);
        }
        remaining_power >>= 1;
        if remaining_power != 0 {
            factor = multiply_normalized(factor, factor);
        }
    }
    let scaled = multiply_normalized(result, normalized_binary(unit_scale));
    scale_normalized_binary(scaled.0, scaled.1)
}

fn normalized_binary(value: f64) -> (f64, i32) {
    let mut bits = value.to_bits();
    let mut binary_exponent = ((bits >> 52) & 0x7ff) as i32;
    if binary_exponent == 0 {
        let scaled = value * 18_014_398_509_481_984.0;
        bits = scaled.to_bits();
        binary_exponent = (((bits >> 52) & 0x7ff) as i32) - 54 - 1023;
    } else {
        binary_exponent -= 1023;
    }
    let mantissa_bits = (1023_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    (f64::from_bits(mantissa_bits), binary_exponent)
}

fn multiply_normalized(left: (f64, i32), right: (f64, i32)) -> (f64, i32) {
    let product = left.0 * right.0;
    if product >= 4.0 {
        (product * 0.25, left.1 + right.1 + 2)
    } else if product >= 2.0 {
        (product * 0.5, left.1 + right.1 + 1)
    } else {
        (product, left.1 + right.1)
    }
}

fn scale_normalized_binary(mantissa: f64, exponent: i32) -> f64 {
    if exponent >= -1022 {
        if exponent > 1023 {
            return f64::INFINITY;
        }
        return mantissa * crate::astro::math::powi(2.0, exponent);
    }

    let shift = (-1022 - exponent) as u32;
    if shift > 53 {
        return 0.0;
    }
    let bits = mantissa.to_bits();
    let significand = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1));
    let quotient = significand >> shift;
    let remainder = significand & ((1_u64 << shift) - 1);
    let halfway = 1_u64 << (shift - 1);
    let rounded = if remainder > halfway || (remainder == halfway && quotient & 1 != 0) {
        quotient + 1
    } else {
        quotient
    };
    f64::from_bits(rounded)
}

fn intern_accuracy_base(bases: &mut Vec<Sp3AccuracyBase>, basis: Sp3AccuracyBase) -> usize {
    let key = |value: Option<f64>| value.map(f64::to_bits);
    if let Some(index) = bases.iter().position(|existing| {
        key(existing.position_velocity) == key(basis.position_velocity)
            && key(existing.clock_rate) == key(basis.clock_rate)
    }) {
        index
    } else {
        let index = bases.len();
        bases.push(basis);
        index
    }
}

/// Read one `%f` standard-deviation base column.
///
/// A blank field is "no base declared". A present one must be a finite number,
/// and is then kept exactly as the field stated it; see
/// [`Parser::parse_pf_line`] for why the canonical width is not imposed here.
fn parse_pf_base(line: &str, start: usize, end: usize, what: &'static str) -> Result<Option<f64>> {
    let raw = field(line, start, end).trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let value = strict_f64(raw, what).map_err(|error| map_field_error(error, line))?;
    Ok(Some(value))
}

fn map_field_error(error: validate::FieldError, line: &str) -> Error {
    Error::Parse(format!("SP3 {error} in {line:?}"))
}

/// Parse the four status flags from their fixed columns (SP3-c/-d shared
/// layout): clock-event col 74 = `E`, clock-prediction col 75 = `P`,
/// maneuver col 78 = `M`, orbit-prediction col 79 = `P`.
fn parse_flags(line: &str) -> Sp3Flags {
    let at = |col: usize, want: char| -> bool { char_at(line, col) == Some(want) };
    Sp3Flags {
        clock_event: at(74, 'E'),
        clock_predicted: at(75, 'P'),
        maneuver: at(78, 'M'),
        orbit_predicted: at(79, 'P'),
    }
}

/// Parse a 3-char SV token (e.g. `G01`, `C30`, or a bare `  1` in SP3-a) into a
/// [`GnssSatelliteId`]. Returns `None` on an unrecognized token.
///
/// Both branches take the shared `1..=99` satellite-token range, which is the
/// range SP3-d states for the lettered identifier. The format-specific parts
/// stay here: only the GPS-only SP3-a version accepts a bare numeric PRN with no
/// system letter, and the fixed three-column field is what bounds the token
/// text in the first place.
fn parse_sv_token(token: &str, version: Option<Sp3Version>) -> Option<GnssSatelliteId> {
    let token = token.trim();
    if token.is_empty() {
        return None;
    }
    let first = token.chars().next()?;
    if first.is_ascii_digit() {
        // SP3-a GPS-only: bare numeric PRN, optionally space-padded.
        if matches!(version, Some(Sp3Version::A)) || version.is_none() {
            let prn = token.parse::<u8>().ok()?;
            if !is_shared_token_prn(prn) {
                return None;
            }
            return GnssSatelliteId::new(GnssSystem::Gps, prn).ok();
        }
        return None;
    }
    token.parse::<GnssSatelliteId>().ok()
}

/// Pull and parse the next whitespace-delimited field from an iterator.
fn next_field<T: std::str::FromStr>(
    it: &mut std::str::SplitWhitespace<'_>,
    what: &str,
) -> Result<T> {
    let tok = it
        .next()
        .ok_or_else(|| Error::Parse(format!("SP3 missing {what}")))?;
    tok.parse::<T>()
        .map_err(|_| Error::Parse(format!("SP3 {what} {tok:?} unparsable")))
}

mod combine;
mod continuity;
mod coverage;
mod exact;
mod grid;
mod interp;
pub(crate) use combine::{decimal_year as sp3_decimal_year, sp3_coordinate_label_frame};
pub(crate) use continuity::{hold_out_predictions, HoldOutVerdict};
pub(crate) use interp::{
    instant_to_j2000_seconds, peph2pos_clock_relativity, peph2pos_relativity_s,
    peph2pos_state_clock_relativity, peph2pos_step_velocity, peph2pos_velocity,
    sp3_epoch_j2000_seconds,
};
mod interpolant;
mod interpolant_store;
mod provenance;
mod rtklib;
pub(crate) use rtklib::PreparedSp3;
mod sample_axis;
mod samples;
mod verify;
mod write;
pub(crate) use write::{leap_record_epoch, record_epoch_j2000_seconds, record_epoch_tt};

pub use combine::{
    align_clock_reference, clock_reference_offset, merge, AgreementMetric, CellProvenance,
    CellSelection, ClockOmission, ClockOmissionReason, ClockReferenceOffset, ContributorCoverage,
    DroppedEpochReason, DroppedInputEpoch, EpochAgreement, MergeCombine, MergeContinuityCell,
    MergeContinuityCellRole, MergeContinuityReport, MergeContinuityViolation, MergeFlag,
    MergeOptions, MergePrecedenceScope, MergeProvenance, MergeReport, MergeToleranceError,
    MergeToleranceField, OutlierRejectOptions, PrecedenceTransition, ProvenanceMode,
    Sp3FrameLabelSet, Sp3FrameReconciliation, Sp3FrameReconciliationMethod,
    Sp3FrameReconciliationOptions, TransitionReason, DEFAULT_CLOCK_MIN_COMMON,
    DEFAULT_CLOCK_TOLERANCE_S, DEFAULT_POSITION_TOLERANCE_M,
};
pub use continuity::{
    assess_continuity, check_continuity, untested_continuity_samples, ContinuityAssessment,
    ContinuityCheck, ContinuityDefect, ContinuityOptionRejection, ContinuityOptions,
    ContinuityOptionsError, ContinuityReport, EpochWindow, InterpolationNodes, OrbitClass,
    OrbitLimits, OrbitResidualTolerance, SpeedBound, StencilExtent, UntestedContinuitySample,
    UntestedSampleReason, UnusableSampleReason, WindowContinuityDecision, WindowContinuityVerdict,
};
pub use coverage::{
    Sp3ChannelCoverage, Sp3Coverage, Sp3CoverageGap, Sp3CoverageSpan, Sp3SatelliteCoverage,
};
pub use exact::{
    parse_exact_sp3, validate_exact_sp3, ExactSp3Coverage, ExactSp3Request, ExactSp3ValidationError,
};
pub use grid::{Sp3EpochGrid, Sp3EpochIntervalError, Sp3EpochIntervalRejection};
pub use interp::{Sp3InterpolationOptions, DEFAULT_GAP_THRESHOLD_FACTOR};
pub use interpolant::{PreciseEphemerisInterpolant, PreciseInterpolantError};
pub use interpolant_store::{
    precise_interpolant_store_checksum64, MmapPreciseEphemerisInterpolant,
    PreciseInterpolantStoreError, PreciseStoreEpochError, PreciseStoreRecord,
};
pub use provenance::{
    Sp3ArtifactIdentity, Sp3MergeInputIdentity, Sp3MergeInputIdentityError,
    SP3_MERGE_INPUT_ID_PREFIX, SP3_MERGE_INPUT_SCHEMA_VERSION,
};
pub use samples::{
    sp3_ecef_state_to_eci, PreciseEphemerisAccuracySample, PreciseEphemerisSample,
    PreciseEphemerisSamples, PreciseEphemerisStateSample, PreciseSamplesError,
};
pub use verify::{
    compare_position_series, InterpolationComparison, InterpolationDivergence, ReferenceState,
};
pub use write::{
    Sp3AccuracyRoundingPolicy, Sp3AccuracyRoundingReport, Sp3DetailedRoundingReport,
    Sp3RoundingReport, Sp3WriteError,
};

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod parse_whitespace_tests {
    use super::{parse_accuracy_codes, parse_clock_us, parse_coord};

    #[test]
    fn sp3_field_parsers_treat_vertical_tab_as_whitespace() {
        let line = concat!(
            "PG01",
            "\x0b 12345.678901",
            "\x0b 23456.789012",
            "\x0b-34567.890123",
            "\x0b    12.345678",
            " \x0b4 \x0b5 \x0b6 \x0b 7",
        );
        assert_eq!(parse_coord(line, 4, 18).expect("x"), 12345.678901);
        assert_eq!(parse_coord(line, 18, 32).expect("y"), 23456.789012);
        assert_eq!(parse_coord(line, 32, 46).expect("z"), -34567.890123);
        assert_eq!(parse_clock_us(line).expect("clock"), Some(12.345678));
        assert_eq!(
            parse_accuracy_codes(line).expect("accuracy codes"),
            [Some(4), Some(5), Some(6), Some(7)]
        );
    }
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests;

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod accuracy_tests;
