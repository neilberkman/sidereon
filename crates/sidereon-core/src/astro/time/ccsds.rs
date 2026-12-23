//! CCSDS 301.0-B-4 binary time code codecs: Day Segmented (CDS) and
//! Unsegmented (CUC).
//!
//! Implements Section 3.2 (CUC), Section 3.3 (CDS), Annex A (counter ranges
//! and leap seconds), and Annex B/D (epochs and TAI/UTC semantics) of
//! *CCSDS 301.0-B-4: Time Code Formats* (Blue Book, Issue 4, November 2010):
//!
//! - **CCSDS Day Segmented (CDS)** — UTC-based segmented binary counter with a
//!   16-bit or 24-bit day count from the standard 1958-01-01 epoch
//!   ([`CCSDS_EPOCH_MJD`] = `36204`, `JD 2436204.5`) or an agency-defined MJD
//!   epoch, a 32-bit milliseconds-of-day counter, and an optional
//!   sub-millisecond field (absent, 16-bit microseconds `0..=999`, or 32-bit
//!   picoseconds `0..=999_999_999`), plus explicit or implicit 1-octet P-field.
//! - **CCSDS Unsegmented (CUC)** — continuous unsegmented binary counter with
//!   `1..=7` octets of coarse seconds and `0..=10` octets of binary fractional
//!   seconds (`2^(-8 * fine_octets)` s) from the standard 1958-01-01 TAI epoch
//!   (Level 1) or an agency-defined continuous-scale epoch (Level 2), with
//!   explicit 1- or 2-octet P-field or implicit P-field.
//!
//! ## Leap-second behavior (CCSDS 301.0-B-4 Annex A & §3.2–3.3)
//!
//! - **CDS is UTC-based**: on an ordinary UTC day, `millis_of_day` runs over
//!   `0..=86_399_999`. On a UTC day ending with a positive leap second (e.g.
//!   `2016-12-31`, `MJD 57753`, 21,549 days after `1958-01-01`), `millis_of_day`
//!   extends through `86_400_000..=86_400_999` (CCSDS 301.0-B-4 Annex A),
//!   representing `23:59:60.000..=23:59:60.999` of that day and converting to
//!   and from Sidereon's stored UTC leap-second [`Instant`]. Values
//!   `>= 86_400_000` on days without a positive leap second (and pre-1972
//!   skipped UTC intervals) are refused with [`CcsdsTimeError::InvalidLeapSecond`].
//! - **CUC is unsegmented and continuous**: Level 1 CUC counts continuous TAI
//!   seconds since `1958-01-01T00:00:00 TAI` with no leap-second
//!   discontinuities (CCSDS 301.0-B-4 §3.2.1, Annex B3.1–B3.2, Annex D). A UTC
//!   leap second is simply the corresponding continuous TAI second (`T = U + L`).
//!   Converting UTC or GLONASST instants directly to or from CUC is refused
//!   with [`CcsdsTimeError::UnsupportedScale`].
//!
//! ## Note on the 1958 epoch Julian Date
//!
//! CCSDS 301.0-B-4 §3.3.1 defines the Level 1 epoch as **1958 January 1**
//! starting with day 0, which is Modified Julian Date `36204` (Julian Date
//! `2436204.5`), exactly `2922` days after `1950 January 1` (`MJD 33282`,
//! Annex B3.2). (Informative Annex B3.2 prints `2436203.5` in prose alongside
//! the exact `2922`-day difference; `2436204.5` / `MJD 36204` is the true
//! Julian Date of 1958 January 1.)

use core::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::civil::{
    civil_from_julian_day_number, split_civil_label, StatedEpoch, J2000_JULIAN_DAY_NUMBER,
    J2000_MJD, J2000_NOON_OFFSET_S, MJD_EPOCH_JDN, MJD_JD_OFFSET,
};
use super::exact::{nearest_ratio, ExactSeconds};
use super::iso8601::{f64_to_rational, fraction_reaches_minute_end};
use super::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
use super::scales::utc_day_last_minute_end_s_at_jd;
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::validate::ValidCivil;

/// Modified Julian Date of the CCSDS standard Level 1 epoch (`1958-01-01T00:00:00`).
pub const CCSDS_EPOCH_MJD: i32 = 36_204;

/// Julian Date of the CCSDS standard Level 1 epoch (`1958-01-01T00:00:00`).
pub const CCSDS_EPOCH_JD: f64 = 2_436_204.5;

/// Modified Julian Date of the `1950-01-01T00:00:00` agency epoch cited in
/// CCSDS 301.0-B-4 Annex B3.2 (exactly `2922` days before [`CCSDS_EPOCH_MJD`]).
pub const CCSDS_AGENCY_1950_EPOCH_MJD: i32 = 33_282;

const MILLIS_PER_ORDINARY_DAY: u32 = SECONDS_PER_DAY_I64 as u32 * 1_000;
const MAX_CDS_MILLIS_OF_DAY: u32 = MILLIS_PER_ORDINARY_DAY + 999;
const MAX_CDS_MICROS: u16 = 999;
const MAX_CDS_PICOS: u32 = 999_999_999;
const MAX_CDS_DAYS_16: u32 = 0xFFFF;
const MAX_CDS_DAYS_24: u32 = 0xFF_FFFF;

const PICOSECONDS_PER_SECOND: u128 = 1_000_000_000_000;
const PICOSECONDS_PER_MILLI: u128 = 1_000_000_000;
const PICOSECONDS_PER_MICRO: u128 = 1_000_000;
const NANOS_PER_SECOND: i128 = 1_000_000_000;
const TICKS_11_PER_DAY: i64 = SECONDS_PER_DAY_I64 * 100_000_000_000;

/// Error returned when decoding, encoding, or converting CCSDS 301.0-B-4
/// binary time codes.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CcsdsTimeError {
    /// Input byte slice was empty when a P-field or T-field was expected.
    #[error("empty CCSDS time buffer")]
    EmptyInput,
    /// Input byte slice was shorter than required by the P-field.
    #[error("truncated CCSDS time buffer: expected {expected} bytes, got {actual}")]
    Truncated {
        /// Required length in bytes.
        expected: usize,
        /// Actual slice length in bytes.
        actual: usize,
    },
    /// Input byte slice had extra bytes beyond the time code length.
    #[error("trailing bytes in CCSDS time buffer: expected {expected} bytes, got {actual}")]
    TrailingBytes {
        /// Exact length declared by the P-field.
        expected: usize,
        /// Actual slice length in bytes.
        actual: usize,
    },
    /// P-field time code identification (bits 1–3) does not match this codec.
    #[error("unsupported CCSDS time code identification bits: 0b{code_id:03b}")]
    UnsupportedCodeId {
        /// Three-bit time code identification extracted from P-field bits 1–3.
        code_id: u8,
    },
    /// P-field extension bit requested an unsupported additional P-field octet.
    #[error("unsupported CCSDS P-field extension octet")]
    UnsupportedExtension,
    /// CDS P-field bits 6–7 were set to the reserved value `0b11`.
    #[error("reserved CCSDS CDS sub-millisecond code 0b11 in P-field")]
    ReservedSubmillisCode,
    /// Agency-defined epoch metadata was missing when decoding a Level 2 code.
    #[error("CCSDS Level 2 agency-defined epoch requires an explicit agency epoch")]
    MissingAgencyEpoch,
    /// A counter field exceeded its CCSDS 301.0-B-4 allowed range.
    #[error("CCSDS counter {field} value {value} exceeds maximum {max}")]
    InvalidCounter {
        /// Name of the counter field.
        field: &'static str,
        /// Supplied value.
        value: u64,
        /// Maximum permitted value.
        max: u64,
    },
    /// Format width parameters (such as CUC octet counts) are out of specification.
    #[error("invalid CCSDS format parameter {field}: {reason}")]
    InvalidFormat {
        /// Name of the format parameter.
        field: &'static str,
        /// Reason the parameter was rejected.
        reason: &'static str,
    },
    /// Time scale is incompatible with the CCSDS time code (e.g., non-UTC for
    /// CDS, or UTC/GLONASST for unsegmented CUC).
    #[error("unsupported time scale {actual:?} for CCSDS time code: expected {expected}")]
    UnsupportedScale {
        /// Required scale description.
        expected: &'static str,
        /// Actual scale supplied.
        actual: TimeScale,
    },
    /// CDS time fell in a `:60` leap second on a day without one, or inside a
    /// pre-1972 skipped UTC interval.
    #[error(
        "invalid UTC leap-second or skipped-interval CDS time on MJD {mjd} at {millis_of_day} ms"
    )]
    InvalidLeapSecond {
        /// UTC Modified Julian Date of the CDS day.
        mjd: i64,
        /// Milliseconds of day.
        millis_of_day: u32,
    },
    /// Instant is non-finite, before the chosen epoch, or outside representable range.
    #[error("CCSDS time conversion out of range: {reason}")]
    OutOfRange {
        /// Reason the instant could not be converted.
        reason: &'static str,
    },
}

// ===========================================================================
// CCSDS Day Segmented Time Code (CDS — CCSDS 301.0-B-4 §3.3)
// ===========================================================================

/// Reference epoch for a CCSDS Day Segmented (CDS) time code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CdsEpoch {
    /// Level 1 CCSDS standard epoch: `1958-01-01T00:00:00 UTC` (`MJD 36204`,
    /// P-field bit 4 = `0`).
    #[default]
    Standard1958,
    /// Level 2 agency-defined epoch at `00:00:00 UTC` of the given Modified
    /// Julian Date (P-field bit 4 = `1`), e.g. [`CCSDS_AGENCY_1950_EPOCH_MJD`].
    Agency {
        /// Integer Modified Julian Date of the agency epoch.
        mjd: i32,
    },
}

impl CdsEpoch {
    /// Integer Modified Julian Date of this epoch.
    #[must_use]
    pub const fn mjd(self) -> i32 {
        match self {
            Self::Standard1958 => CCSDS_EPOCH_MJD,
            Self::Agency { mjd } => mjd,
        }
    }

    /// `true` for an agency-defined Level 2 epoch (P-field bit 4 = `1`).
    #[must_use]
    pub const fn is_agency(self) -> bool {
        matches!(self, Self::Agency { .. })
    }
}

/// Day-counter width in a CCSDS CDS T-field (P-field bit 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CdsDayWidth {
    /// 16-bit unsigned big-endian day counter (`0..=65_535`, P-field bit 5 = `0`).
    #[default]
    Bits16,
    /// 24-bit unsigned big-endian day counter (`0..=16_777_215`, P-field bit 5 = `1`).
    Bits24,
}

impl CdsDayWidth {
    /// The label of this value: `bits_16` or `bits_24`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Bits16 => "bits_16",
            Self::Bits24 => "bits_24",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "bits_16" => Some(Self::Bits16),
            "bits_24" => Some(Self::Bits24),
            _ => None,
        }
    }
}

impl CdsDayWidth {
    /// Maximum day counter value representable in this width.
    #[must_use]
    pub const fn max_days(self) -> u32 {
        match self {
            Self::Bits16 => MAX_CDS_DAYS_16,
            Self::Bits24 => MAX_CDS_DAYS_24,
        }
    }

    /// Number of T-field octets occupied by the day segment (`2` or `3`).
    #[must_use]
    pub const fn octets(self) -> usize {
        match self {
            Self::Bits16 => 2,
            Self::Bits24 => 3,
        }
    }
}

/// Sub-millisecond resolution selector for CDS P-fields and formatting
/// (P-field bits 6–7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CdsSubmillisResolution {
    /// No sub-millisecond field (millisecond resolution, bits 6–7 = `00`).
    #[default]
    None,
    /// 16-bit microsecond-of-millisecond field (`0..=999`, bits 6–7 = `01`).
    Microseconds,
    /// 32-bit picosecond-of-millisecond field (`0..=999_999_999`, bits 6–7 = `10`).
    Picoseconds,
}

impl CdsSubmillisResolution {
    /// The label of this value: `none`, `microseconds` or `picoseconds`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Microseconds => "microseconds",
            Self::Picoseconds => "picoseconds",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "none" => Some(Self::None),
            "microseconds" => Some(Self::Microseconds),
            "picoseconds" => Some(Self::Picoseconds),
            _ => None,
        }
    }
}

impl CdsSubmillisResolution {
    /// Number of T-field octets occupied by the sub-millisecond segment (`0`, `2`, or `4`).
    #[must_use]
    pub const fn octets(self) -> usize {
        match self {
            Self::None => 0,
            Self::Microseconds => 2,
            Self::Picoseconds => 4,
        }
    }
}

/// Sub-millisecond segment value of a CCSDS CDS timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CdsSubmillis {
    /// No sub-millisecond segment (millisecond resolution).
    #[default]
    None,
    /// Whole microseconds within the millisecond (`0..=999`).
    Microseconds(u16),
    /// Whole picoseconds within the millisecond (`0..=999_999_999`).
    Picoseconds(u32),
}

impl CdsSubmillis {
    /// Resolution variant corresponding to this sub-millisecond value.
    #[must_use]
    pub const fn resolution(self) -> CdsSubmillisResolution {
        match self {
            Self::None => CdsSubmillisResolution::None,
            Self::Microseconds(_) => CdsSubmillisResolution::Microseconds,
            Self::Picoseconds(_) => CdsSubmillisResolution::Picoseconds,
        }
    }
}

/// Decoded 1-octet preamble field (P-field) for CCSDS Day Segmented (CDS) time
/// (CCSDS 301.0-B-4 §3.3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CcsdsCdsPField {
    /// Bit 4: `false` = 1958-01-01 Level 1 epoch, `true` = agency Level 2 epoch.
    pub agency_epoch: bool,
    /// Bit 5: 16-bit or 24-bit day segment.
    pub day_width: CdsDayWidth,
    /// Bits 6–7: sub-millisecond segment resolution.
    pub submillis_resolution: CdsSubmillisResolution,
}

impl CcsdsCdsPField {
    /// Construct a CDS P-field descriptor.
    #[must_use]
    pub const fn new(
        agency_epoch: bool,
        day_width: CdsDayWidth,
        submillis_resolution: CdsSubmillisResolution,
    ) -> Self {
        Self {
            agency_epoch,
            day_width,
            submillis_resolution,
        }
    }

    /// Decode a CDS P-field octet per CCSDS 301.0-B-4 §3.3.2.
    pub fn from_byte(byte: u8) -> Result<Self, CcsdsTimeError> {
        if (byte & 0x80) != 0 {
            return Err(CcsdsTimeError::UnsupportedExtension);
        }
        let code_id = (byte >> 4) & 0x07;
        if code_id != 0b100 {
            return Err(CcsdsTimeError::UnsupportedCodeId { code_id });
        }
        let agency_epoch = (byte & 0x08) != 0;
        let day_width = if (byte & 0x04) != 0 {
            CdsDayWidth::Bits24
        } else {
            CdsDayWidth::Bits16
        };
        let submillis_resolution = match byte & 0x03 {
            0b00 => CdsSubmillisResolution::None,
            0b01 => CdsSubmillisResolution::Microseconds,
            0b10 => CdsSubmillisResolution::Picoseconds,
            _ => return Err(CcsdsTimeError::ReservedSubmillisCode),
        };
        Ok(Self {
            agency_epoch,
            day_width,
            submillis_resolution,
        })
    }

    /// Encode this CDS P-field descriptor to its wire octet.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        let mut byte = 0b0100_0000_u8; // Bit 0 = 0, Bits 1-3 = 100
        if self.agency_epoch {
            byte |= 0x08;
        }
        if matches!(self.day_width, CdsDayWidth::Bits24) {
            byte |= 0x04;
        }
        byte |= match self.submillis_resolution {
            CdsSubmillisResolution::None => 0b00,
            CdsSubmillisResolution::Microseconds => 0b01,
            CdsSubmillisResolution::Picoseconds => 0b10,
        };
        byte
    }

    /// Exact byte length of the accompanying CDS T-field (`6..=11`).
    #[must_use]
    pub const fn t_field_len(self) -> usize {
        self.day_width.octets() + 4 + self.submillis_resolution.octets()
    }
}

/// CCSDS 301.0-B-4 Day Segmented (CDS) UTC timestamp.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     decode_ccsds_cds, encode_ccsds_cds, CcsdsCdsTime, CdsDayWidth, CdsEpoch, CdsSubmillis,
///     CdsSubmillisResolution, Instant, Iso8601Options, TimeScale,
/// };
///
/// let utc = Instant::parse_iso8601(
///     "2016-12-31T23:59:60.500250Z",
///     TimeScale::Utc,
///     Iso8601Options::default(),
/// )
/// .unwrap();
/// let cds = utc
///     .to_ccsds_cds(
///         CdsEpoch::Standard1958,
///         CdsDayWidth::Bits16,
///         CdsSubmillisResolution::Microseconds,
///     )
///     .unwrap();
/// assert_eq!(cds.days, 21_549);
/// assert_eq!(cds.millis_of_day, 86_400_500);
/// assert_eq!(cds.sub_millis, CdsSubmillis::Microseconds(250));
///
/// let wire = encode_ccsds_cds(cds, true).unwrap();
/// assert_eq!(wire[0], 0x41);
/// assert_eq!(decode_ccsds_cds(&wire, None, None).unwrap(), cds);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CcsdsCdsTime {
    /// Reference epoch (`Standard1958` Level 1 or `Agency { mjd }` Level 2).
    pub epoch: CdsEpoch,
    /// Width of the day counter (`Bits16` or `Bits24`).
    pub day_width: CdsDayWidth,
    /// Whole UTC days elapsed since `epoch`.
    pub days: u32,
    /// Milliseconds elapsed within the UTC day (`0..=86_399_999`, or
    /// `0..=86_400_999` on a positive leap-second day).
    pub millis_of_day: u32,
    /// Optional sub-millisecond counter (`None`, `Microseconds(0..=999)`, or
    /// `Picoseconds(0..=999_999_999)`).
    pub sub_millis: CdsSubmillis,
}

impl CcsdsCdsTime {
    /// Construct and structurally validate a [`CcsdsCdsTime`].
    pub fn new(
        epoch: CdsEpoch,
        day_width: CdsDayWidth,
        days: u32,
        millis_of_day: u32,
        sub_millis: CdsSubmillis,
    ) -> Result<Self, CcsdsTimeError> {
        let cds = Self {
            epoch,
            day_width,
            days,
            millis_of_day,
            sub_millis,
        };
        cds.validate_structure()?;
        Ok(cds)
    }

    /// Return the corresponding CDS P-field descriptor.
    #[must_use]
    pub const fn p_field(&self) -> CcsdsCdsPField {
        CcsdsCdsPField::new(
            self.epoch.is_agency(),
            self.day_width,
            self.sub_millis.resolution(),
        )
    }

    /// Return the encoded 1-octet CDS P-field byte.
    #[must_use]
    pub const fn p_field_byte(&self) -> u8 {
        self.p_field().to_byte()
    }

    /// Integer Modified Julian Date of the reference epoch.
    #[must_use]
    pub const fn epoch_mjd(&self) -> i32 {
        self.epoch.mjd()
    }

    fn validate_structure(&self) -> Result<(), CcsdsTimeError> {
        let max_days = self.day_width.max_days();
        if self.days > max_days {
            return Err(CcsdsTimeError::InvalidCounter {
                field: "days",
                value: u64::from(self.days),
                max: u64::from(max_days),
            });
        }
        if self.millis_of_day > MAX_CDS_MILLIS_OF_DAY {
            return Err(CcsdsTimeError::InvalidCounter {
                field: "millis_of_day",
                value: u64::from(self.millis_of_day),
                max: u64::from(MAX_CDS_MILLIS_OF_DAY),
            });
        }
        match self.sub_millis {
            CdsSubmillis::None => {}
            CdsSubmillis::Microseconds(us) if us > MAX_CDS_MICROS => {
                return Err(CcsdsTimeError::InvalidCounter {
                    field: "microseconds",
                    value: u64::from(us),
                    max: u64::from(MAX_CDS_MICROS),
                });
            }
            CdsSubmillis::Picoseconds(ps) if ps > MAX_CDS_PICOS => {
                return Err(CcsdsTimeError::InvalidCounter {
                    field: "picoseconds",
                    value: u64::from(ps),
                    max: u64::from(MAX_CDS_PICOS),
                });
            }
            _ => {}
        }
        Ok(())
    }

    /// Convert this CDS timestamp into a [`TimeScale::Utc`] [`Instant`].
    ///
    /// Validates leap-second and pre-1972 day-end rules against the engine's
    /// UTC leap-second table.
    pub fn to_instant(&self) -> Result<Instant, CcsdsTimeError> {
        self.validate_structure()?;
        let mjd = i64::from(self.epoch.mjd()) + i64::from(self.days);
        // Ensure jd_whole remains exact on the *.5 grid.
        if mjd.unsigned_abs() > (1_u64 << 50) {
            return Err(CcsdsTimeError::OutOfRange {
                reason: "CDS instant exceeds split-Julian-date exact day range",
            });
        }
        let day_jd = MJD_JD_OFFSET + mjd as f64;
        let minute_end = utc_day_last_minute_end_s_at_jd(day_jd);

        let sub_ps: u128 = match self.sub_millis {
            CdsSubmillis::None => 0,
            CdsSubmillis::Microseconds(us) => u128::from(us) * PICOSECONDS_PER_MICRO,
            CdsSubmillis::Picoseconds(ps) => u128::from(ps),
        };
        let total_ps = u128::from(self.millis_of_day) * PICOSECONDS_PER_MILLI + sub_ps;

        // Check minute_end for last minute (86_340 s .. end of day).
        if self.millis_of_day >= 86_340_000 {
            if minute_end == 60.0 && self.millis_of_day >= MILLIS_PER_ORDINARY_DAY {
                return Err(CcsdsTimeError::InvalidLeapSecond {
                    mjd,
                    millis_of_day: self.millis_of_day,
                });
            }
            if minute_end != 60.0 && minute_end != 61.0 {
                let last_min_ps = total_ps - 86_340 * PICOSECONDS_PER_SECOND;
                if BigRational::new(
                    BigInt::from(last_min_ps),
                    BigInt::from(PICOSECONDS_PER_SECOND),
                ) >= shortest_decimal_rational(minute_end)
                {
                    return Err(CcsdsTimeError::InvalidLeapSecond {
                        mjd,
                        millis_of_day: self.millis_of_day,
                    });
                }
            }
        }

        if self.millis_of_day >= MILLIS_PER_ORDINARY_DAY {
            // Valid UTC leap second 23:59:60.xxx.
            let jdn = mjd
                .checked_add(MJD_EPOCH_JDN)
                .ok_or(CcsdsTimeError::OutOfRange {
                    reason: "MJD overflow",
                })?;
            let leap_ps = total_ps - SECONDS_PER_DAY_I64 as u128 * PICOSECONDS_PER_SECOND;
            let leap_sec = ExactSeconds::from_decimal(
                60 * PICOSECONDS_PER_SECOND as i128 + leap_ps as i128,
                12,
            )
            .to_f64();
            let (year, month, day) = civil_from_julian_day_number(jdn);
            let split = split_civil_label(
                ValidCivil {
                    year,
                    month: month as u32,
                    day: day as u32,
                    hour: 23,
                    minute: 59,
                    second: leap_sec,
                },
                TimeScale::Utc,
            )
            .map_err(|_| CcsdsTimeError::OutOfRange {
                reason: "failed to encode UTC leap second",
            })?;
            return Ok(Instant::from_julian_date(TimeScale::Utc, split));
        }

        let fraction = nearest_ratio(
            total_ps as i128,
            SECONDS_PER_DAY_I64 as u128 * PICOSECONDS_PER_SECOND,
        );
        if minute_end < 60.0 && fraction_reaches_minute_end(fraction, 86_340, minute_end) {
            return Ok(Instant::from_julian_date(
                TimeScale::Utc,
                JulianDateSplit {
                    jd_whole: day_jd + 1.0,
                    fraction: 0.0,
                },
            ));
        }
        if fraction >= 1.0 {
            if minute_end > 60.0 {
                return Ok(Instant::from_julian_date(
                    TimeScale::Utc,
                    JulianDateSplit {
                        jd_whole: day_jd,
                        fraction: 1.0,
                    },
                ));
            }
            return Ok(Instant::from_julian_date(
                TimeScale::Utc,
                JulianDateSplit {
                    jd_whole: day_jd + 1.0,
                    fraction: 0.0,
                },
            ));
        }
        Ok(Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit {
                jd_whole: day_jd,
                fraction,
            },
        ))
    }

    /// Convert a [`TimeScale::Utc`] [`Instant`] into a [`CcsdsCdsTime`],
    /// rounding half-up to the requested sub-millisecond resolution and
    /// carrying properly through leap seconds and midnight.
    ///
    /// Refuses non-UTC instants with [`CcsdsTimeError::UnsupportedScale`].
    pub fn from_instant(
        instant: Instant,
        epoch: CdsEpoch,
        day_width: CdsDayWidth,
        resolution: CdsSubmillisResolution,
    ) -> Result<Self, CcsdsTimeError> {
        if instant.scale != TimeScale::Utc {
            return Err(CcsdsTimeError::UnsupportedScale {
                expected: "TimeScale::Utc",
                actual: instant.scale,
            });
        }

        let (mut mjd, exact_sec_of_day, canonical_frac, is_leap) =
            decompose_utc_instant_for_cds(instant)?;

        let day_jd = MJD_JD_OFFSET + mjd as f64;
        let minute_end = utc_day_last_minute_end_s_at_jd(day_jd);

        // Reject instants manually placed inside a pre-1972 skipped UTC window.
        if !is_leap && minute_end < 60.0 {
            let skipped_start =
                BigRational::from_integer(86_340.into()) + shortest_decimal_rational(minute_end);
            if exact_sec_of_day >= skipped_start {
                return Err(CcsdsTimeError::InvalidLeapSecond {
                    mjd,
                    millis_of_day: 86_399_999,
                });
            }
        }

        let units_per_second: u128 = match resolution {
            CdsSubmillisResolution::None => 1_000,
            CdsSubmillisResolution::Microseconds => 1_000_000,
            CdsSubmillisResolution::Picoseconds => PICOSECONDS_PER_SECOND,
        };
        let units_per_milli: u128 = units_per_second / 1_000;

        // Use exact 11-digit civil tick fast path (10 ps grid; unique across
        // the entire day since 1 ULP <= 9.592 ps < 10 ps) only for millisecond
        // (3 digits) and microsecond (6 digits) resolutions so exact civil
        // labels do not drift by sub-ULP binary64 errors. Picosecond resolution
        // (12 digits, 1 ps) rounds exact_sec_of_day directly to keep 1-ps fidelity.
        let mut total_units: u128 = match resolution {
            CdsSubmillisResolution::None => {
                if let Some(ticks_11) = (!is_leap)
                    .then_some(canonical_frac)
                    .flatten()
                    .and_then(exact_11_digit_day_ticks)
                {
                    (ticks_11 as u128 + 50_000_000) / 100_000_000
                } else {
                    round_rational_to_units_half_up(&exact_sec_of_day, units_per_second)
                }
            }
            CdsSubmillisResolution::Microseconds => {
                if let Some(ticks_11) = (!is_leap)
                    .then_some(canonical_frac)
                    .flatten()
                    .and_then(exact_11_digit_day_ticks)
                {
                    (ticks_11 as u128 + 50_000) / 100_000
                } else {
                    round_rational_to_units_half_up(&exact_sec_of_day, units_per_second)
                }
            }
            CdsSubmillisResolution::Picoseconds => {
                round_rational_to_units_half_up(&exact_sec_of_day, units_per_second)
            }
        };

        // Check carry past end of day (respecting leap seconds and pre-1972 boundaries).
        let carries_to_next_day = if minute_end == 60.0 {
            total_units >= SECONDS_PER_DAY_I64 as u128 * units_per_second
        } else if minute_end == 61.0 {
            total_units >= 86_401 * units_per_second
        } else if total_units >= 86_340 * units_per_second {
            let rem_units = total_units - 86_340 * units_per_second;
            BigRational::new(BigInt::from(rem_units), BigInt::from(units_per_second))
                >= shortest_decimal_rational(minute_end)
        } else {
            false
        };

        if carries_to_next_day {
            mjd = mjd.checked_add(1).ok_or(CcsdsTimeError::OutOfRange {
                reason: "day carry overflow",
            })?;
            total_units = 0;
        }

        let elapsed_days = i128::from(mjd) - i128::from(epoch.mjd());
        if elapsed_days < 0 {
            return Err(CcsdsTimeError::OutOfRange {
                reason: "instant precedes the CDS reference epoch",
            });
        }
        let max_days = i128::from(day_width.max_days());
        if elapsed_days > max_days {
            return Err(CcsdsTimeError::OutOfRange {
                reason: "elapsed days exceed CDS day segment width",
            });
        }

        let millis_of_day = (total_units / units_per_milli) as u32;
        let rem_sub = (total_units % units_per_milli) as u32;
        let sub_millis = match resolution {
            CdsSubmillisResolution::None => CdsSubmillis::None,
            CdsSubmillisResolution::Microseconds => CdsSubmillis::Microseconds(rem_sub as u16),
            CdsSubmillisResolution::Picoseconds => CdsSubmillis::Picoseconds(rem_sub),
        };

        Self::new(
            epoch,
            day_width,
            elapsed_days as u32,
            millis_of_day,
            sub_millis,
        )
    }
}

/// Decode a CCSDS 301.0-B-4 Day Segmented (CDS) binary time code.
///
/// - When `implicit_p_field` is `None`, the first byte of `bytes` is parsed as
///   the explicit 1-octet P-field.
/// - When `implicit_p_field` is `Some(p)`, `p` supplies the implicit P-field
///   and the T-field starts at `bytes[0]`.
/// - When the P-field selects an agency-defined epoch (bit 4 = `1`),
///   `agency_epoch_mjd` must be `Some(mjd)`; otherwise
///   [`CcsdsTimeError::MissingAgencyEpoch`] is returned. When bit 4 = `0`,
///   [`CdsEpoch::Standard1958`] is used.
pub fn decode_ccsds_cds(
    bytes: &[u8],
    implicit_p_field: Option<u8>,
    agency_epoch_mjd: Option<i32>,
) -> Result<CcsdsCdsTime, CcsdsTimeError> {
    let (p_field, t_bytes) = match implicit_p_field {
        Some(p) => (CcsdsCdsPField::from_byte(p)?, bytes),
        None => {
            let (&first, rest) = bytes.split_first().ok_or(CcsdsTimeError::EmptyInput)?;
            (CcsdsCdsPField::from_byte(first)?, rest)
        }
    };
    let expected_t = p_field.t_field_len();
    let expected_total = expected_t + usize::from(implicit_p_field.is_none());
    if t_bytes.len() < expected_t {
        return Err(CcsdsTimeError::Truncated {
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if t_bytes.len() > expected_t {
        return Err(CcsdsTimeError::TrailingBytes {
            expected: expected_total,
            actual: bytes.len(),
        });
    }

    let epoch = if p_field.agency_epoch {
        let mjd = agency_epoch_mjd.ok_or(CcsdsTimeError::MissingAgencyEpoch)?;
        CdsEpoch::Agency { mjd }
    } else {
        CdsEpoch::Standard1958
    };

    let (days, rest) = match p_field.day_width {
        CdsDayWidth::Bits16 => {
            let d = u16::from_be_bytes([t_bytes[0], t_bytes[1]]);
            (u32::from(d), &t_bytes[2..])
        }
        CdsDayWidth::Bits24 => {
            let d = u32::from_be_bytes([0, t_bytes[0], t_bytes[1], t_bytes[2]]);
            (d, &t_bytes[3..])
        }
    };

    let millis_of_day = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]);
    let sub_bytes = &rest[4..];
    let sub_millis = match p_field.submillis_resolution {
        CdsSubmillisResolution::None => CdsSubmillis::None,
        CdsSubmillisResolution::Microseconds => {
            CdsSubmillis::Microseconds(u16::from_be_bytes([sub_bytes[0], sub_bytes[1]]))
        }
        CdsSubmillisResolution::Picoseconds => CdsSubmillis::Picoseconds(u32::from_be_bytes([
            sub_bytes[0],
            sub_bytes[1],
            sub_bytes[2],
            sub_bytes[3],
        ])),
    };

    CcsdsCdsTime::new(epoch, p_field.day_width, days, millis_of_day, sub_millis)
}

/// Encode a CCSDS 301.0-B-4 Day Segmented (CDS) time code into big-endian wire
/// bytes, optionally prepending the 1-octet P-field.
pub fn encode_ccsds_cds(
    time: CcsdsCdsTime,
    include_p_field: bool,
) -> Result<Vec<u8>, CcsdsTimeError> {
    time.validate_structure()?;
    let p_field = time.p_field();
    let mut out = Vec::with_capacity(usize::from(include_p_field) + p_field.t_field_len());
    if include_p_field {
        out.push(p_field.to_byte());
    }
    match time.day_width {
        CdsDayWidth::Bits16 => out.extend_from_slice(&(time.days as u16).to_be_bytes()),
        CdsDayWidth::Bits24 => {
            let b = time.days.to_be_bytes();
            out.extend_from_slice(&b[1..4]);
        }
    }
    out.extend_from_slice(&time.millis_of_day.to_be_bytes());
    match time.sub_millis {
        CdsSubmillis::None => {}
        CdsSubmillis::Microseconds(us) => out.extend_from_slice(&us.to_be_bytes()),
        CdsSubmillis::Picoseconds(ps) => out.extend_from_slice(&ps.to_be_bytes()),
    }
    Ok(out)
}

// ===========================================================================
// CCSDS Unsegmented Time Code (CUC — CCSDS 301.0-B-4 §3.2)
// ===========================================================================

/// Reference epoch and scale for a CCSDS Unsegmented (CUC) time code.
///
/// CUC is an unsegmented continuous binary counter and cannot represent UTC or
/// GLONASST directly (CCSDS 301.0-B-4 §3.2.1, Annex B3.1–B3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CucEpoch {
    /// Level 1 CCSDS standard epoch: `1958-01-01T00:00:00 TAI` (`MJD 36204`,
    /// P-field code ID = `001`).
    #[default]
    Standard1958Tai,
    /// Level 2 agency-defined epoch at `00:00:00` of `epoch_mjd` in a
    /// continuous time scale (P-field code ID = `010`).
    Agency {
        /// Continuous time scale (must not be [`TimeScale::Utc`] or [`TimeScale::Glonasst`]).
        scale: TimeScale,
        /// Integer Modified Julian Date of the agency epoch.
        epoch_mjd: i32,
    },
}

impl CucEpoch {
    /// Time scale associated with this CUC epoch.
    #[must_use]
    pub const fn scale(self) -> TimeScale {
        match self {
            Self::Standard1958Tai => TimeScale::Tai,
            Self::Agency { scale, .. } => scale,
        }
    }

    /// Integer Modified Julian Date of this epoch.
    #[must_use]
    pub const fn epoch_mjd(self) -> i32 {
        match self {
            Self::Standard1958Tai => CCSDS_EPOCH_MJD,
            Self::Agency { epoch_mjd, .. } => epoch_mjd,
        }
    }

    /// `true` for a Level 2 agency-defined epoch (P-field code ID = `010`).
    #[must_use]
    pub const fn is_agency(self) -> bool {
        matches!(self, Self::Agency { .. })
    }

    fn validate(self) -> Result<(), CcsdsTimeError> {
        let scale = self.scale();
        if matches!(scale, TimeScale::Utc | TimeScale::Glonasst) {
            return Err(CcsdsTimeError::UnsupportedScale {
                expected: "a continuous (non-UTC/non-GLONASST) time scale",
                actual: scale,
            });
        }
        Ok(())
    }
}

/// Decoded 1- or 2-octet preamble field (P-field) for CCSDS Unsegmented (CUC)
/// time (CCSDS 301.0-B-4 §3.2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CcsdsCucPField {
    /// `false` = Level 1 1958-01-01 TAI (`001`), `true` = Level 2 agency (`010`).
    pub agency_epoch: bool,
    /// Number of coarse (whole-second) octets (`1..=7`).
    pub coarse_octets: u8,
    /// Number of fine (fractional-second) octets (`0..=10`).
    pub fine_octets: u8,
    /// Mission-reserved bits 6–7 of the optional second P-field octet (`0..=3`).
    pub agency_reserved_bits: u8,
}

impl CcsdsCucPField {
    /// Construct and validate a CUC P-field descriptor (`coarse_octets` in
    /// `1..=7`, `fine_octets` in `0..=10`).
    pub fn new(
        agency_epoch: bool,
        coarse_octets: u8,
        fine_octets: u8,
    ) -> Result<Self, CcsdsTimeError> {
        validate_cuc_widths(coarse_octets, fine_octets, 0)?;
        Ok(Self {
            agency_epoch,
            coarse_octets,
            fine_octets,
            agency_reserved_bits: 0,
        })
    }

    /// Decode a 1- or 2-octet CUC P-field from the front of `bytes`, returning
    /// `(p_field, p_field_len)`.
    pub fn from_bytes(bytes: &[u8]) -> Result<(Self, usize), CcsdsTimeError> {
        let &octet1 = bytes.first().ok_or(CcsdsTimeError::EmptyInput)?;
        let extended = (octet1 & 0x80) != 0;
        let code_id = (octet1 >> 4) & 0x07;
        let agency_epoch = match code_id {
            0b001 => false,
            0b010 => true,
            _ => return Err(CcsdsTimeError::UnsupportedCodeId { code_id }),
        };
        let base_coarse = ((octet1 >> 2) & 0x03) + 1; // 1..=4
        let base_fine = octet1 & 0x03; // 0..=3

        if !extended {
            return Ok((
                Self {
                    agency_epoch,
                    coarse_octets: base_coarse,
                    fine_octets: base_fine,
                    agency_reserved_bits: 0,
                },
                1,
            ));
        }

        let &octet2 = bytes.get(1).ok_or(CcsdsTimeError::Truncated {
            expected: 2,
            actual: bytes.len(),
        })?;
        if (octet2 & 0x80) != 0 {
            return Err(CcsdsTimeError::UnsupportedExtension);
        }
        let extra_coarse = (octet2 >> 5) & 0x03; // 0..=3
        let extra_fine = (octet2 >> 2) & 0x07; // 0..=7
        let agency_reserved_bits = octet2 & 0x03;
        Ok((
            Self {
                agency_epoch,
                coarse_octets: base_coarse + extra_coarse,
                fine_octets: base_fine + extra_fine,
                agency_reserved_bits,
            },
            2,
        ))
    }

    /// Encode this CUC P-field descriptor to 1 octet (when `coarse_octets <= 4`,
    /// `fine_octets <= 3`, and `agency_reserved_bits == 0`) or 2 octets.
    pub fn to_bytes(self) -> Result<Vec<u8>, CcsdsTimeError> {
        validate_cuc_widths(
            self.coarse_octets,
            self.fine_octets,
            self.agency_reserved_bits,
        )?;
        let code_bits = if self.agency_epoch {
            0b0010_0000_u8
        } else {
            0b0001_0000_u8
        };
        if self.coarse_octets <= 4 && self.fine_octets <= 3 && self.agency_reserved_bits == 0 {
            let octet1 = code_bits | ((self.coarse_octets - 1) << 2) | self.fine_octets;
            return Ok(vec![octet1]);
        }
        let base_coarse = self.coarse_octets.min(4);
        let extra_coarse = self.coarse_octets - base_coarse;
        let base_fine = self.fine_octets.min(3);
        let extra_fine = self.fine_octets - base_fine;
        let octet1 = 0x80 | code_bits | ((base_coarse - 1) << 2) | base_fine;
        let octet2 = (extra_coarse << 5) | (extra_fine << 2) | (self.agency_reserved_bits & 0x03);
        Ok(vec![octet1, octet2])
    }

    /// Exact byte length of the accompanying CUC T-field (`1..=17`).
    #[must_use]
    pub const fn t_field_len(self) -> usize {
        self.coarse_octets as usize + self.fine_octets as usize
    }
}

/// CCSDS 301.0-B-4 Unsegmented (CUC) binary timestamp.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     decode_ccsds_cuc, encode_ccsds_cuc, CucEpoch, Instant, Iso8601Options, TimeScale,
/// };
///
/// // 2016-12-31T23:59:60Z UTC is 2017-01-01T00:00:36 TAI (continuous in CUC).
/// let tai = Instant::parse_iso8601(
///     "2017-01-01T00:00:36.5",
///     TimeScale::Tai,
///     Iso8601Options::default(),
/// )
/// .unwrap();
/// let cuc = tai.to_ccsds_cuc(CucEpoch::Standard1958Tai, 4, 2).unwrap();
/// assert_eq!(cuc.coarse_seconds, 1_861_920_036);
/// assert_eq!(cuc.fine_fraction, 0x8000);
///
/// let wire = encode_ccsds_cuc(cuc, true).unwrap();
/// assert_eq!(wire[0], 0x1E);
/// assert_eq!(decode_ccsds_cuc(&wire, None, None).unwrap(), cuc);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CcsdsCucTime {
    /// Reference epoch and continuous time scale.
    pub epoch: CucEpoch,
    /// Number of coarse (whole-second) octets (`1..=7`).
    pub coarse_octets: u8,
    /// Number of fine (fractional-second) octets (`0..=10`).
    pub fine_octets: u8,
    /// Elapsed whole seconds since `epoch` (`< 2^(8 * coarse_octets)`).
    pub coarse_seconds: u64,
    /// Binary fraction of a second (`fine_fraction * 2^(-8 * fine_octets)`).
    pub fine_fraction: u128,
}

impl CcsdsCucTime {
    /// Construct and validate a [`CcsdsCucTime`].
    pub fn new(
        epoch: CucEpoch,
        coarse_octets: u8,
        fine_octets: u8,
        coarse_seconds: u64,
        fine_fraction: u128,
    ) -> Result<Self, CcsdsTimeError> {
        let cuc = Self {
            epoch,
            coarse_octets,
            fine_octets,
            coarse_seconds,
            fine_fraction,
        };
        cuc.validate()?;
        Ok(cuc)
    }

    /// Return the corresponding CUC P-field descriptor.
    pub fn p_field(&self) -> Result<CcsdsCucPField, CcsdsTimeError> {
        CcsdsCucPField::new(self.epoch.is_agency(), self.coarse_octets, self.fine_octets)
    }

    fn validate(&self) -> Result<(), CcsdsTimeError> {
        self.epoch.validate()?;
        validate_cuc_widths(self.coarse_octets, self.fine_octets, 0)?;
        let max_coarse = max_uint_u64(self.coarse_octets);
        if self.coarse_seconds > max_coarse {
            return Err(CcsdsTimeError::InvalidCounter {
                field: "coarse_seconds",
                value: self.coarse_seconds,
                max: max_coarse,
            });
        }
        let max_fine = max_uint_u128(self.fine_octets);
        if self.fine_fraction > max_fine {
            return Err(CcsdsTimeError::InvalidCounter {
                field: "fine_fraction",
                value: u64::try_from(self.fine_fraction).unwrap_or(u64::MAX),
                max: u64::try_from(max_fine).unwrap_or(u64::MAX),
            });
        }
        Ok(())
    }

    /// Convert this CUC timestamp into a continuous-scale [`Instant`] at full
    /// split-Julian-date precision.
    pub fn to_instant(&self) -> Result<Instant, CcsdsTimeError> {
        self.validate()?;
        let days = self.coarse_seconds / SECONDS_PER_DAY_I64 as u64;
        let rem_s = self.coarse_seconds % SECONDS_PER_DAY_I64 as u64;
        let mjd = i64::from(self.epoch.epoch_mjd())
            .checked_add(days as i64)
            .ok_or(CcsdsTimeError::OutOfRange {
                reason: "CUC day count overflow",
            })?;
        // Ensure jd_whole remains exact on the *.5 grid.
        if mjd.unsigned_abs() > (1_u64 << 50) {
            return Err(CcsdsTimeError::OutOfRange {
                reason: "CUC instant exceeds split-Julian-date exact day range",
            });
        }
        let mut jd_whole = MJD_JD_OFFSET + mjd as f64;
        let sec = ExactSeconds::from_integer(i128::from(rem_s)).add(
            &ExactSeconds::from_dyadic_u128(self.fine_fraction, u32::from(self.fine_octets) * 8),
        );
        let mut fraction = sec.div_to_f64(SECONDS_PER_DAY_I64 as u64);
        if fraction >= 1.0 {
            jd_whole += 1.0;
            fraction = 0.0;
        }
        let split =
            JulianDateSplit::new(jd_whole, fraction).map_err(|_| CcsdsTimeError::OutOfRange {
                reason: "CUC instant out of JulianDateSplit range",
            })?;
        Ok(Instant::from_julian_date(self.epoch.scale(), split))
    }

    /// Convert a continuous-scale [`Instant`] into a [`CcsdsCucTime`] with
    /// `coarse_octets` (`1..=7`) and `fine_octets` (`0..=10`), rounding to the
    /// nearest `2^(-8 * fine_octets)` second (ties to even).
    ///
    /// Level 1 ([`CucEpoch::Standard1958Tai`]) requires [`TimeScale::Tai`];
    /// Level 2 ([`CucEpoch::Agency`]) requires `instant.scale == scale` and
    /// refuses [`TimeScale::Utc`] and [`TimeScale::Glonasst`].
    pub fn from_instant(
        instant: Instant,
        epoch: CucEpoch,
        coarse_octets: u8,
        fine_octets: u8,
    ) -> Result<Self, CcsdsTimeError> {
        epoch.validate()?;
        validate_cuc_widths(coarse_octets, fine_octets, 0)?;
        let expected_scale = epoch.scale();
        if instant.scale != expected_scale {
            return Err(CcsdsTimeError::UnsupportedScale {
                expected: expected_scale.abbrev(),
                actual: instant.scale,
            });
        }

        let elapsed_s = exact_seconds_since_mjd(instant, epoch.epoch_mjd())?;
        if elapsed_s.numer().sign() == num_bigint::Sign::Minus {
            return Err(CcsdsTimeError::OutOfRange {
                reason: "instant precedes the CUC reference epoch",
            });
        }

        let fine_bits = usize::from(fine_octets) * 8;
        let scale_factor = BigInt::one() << fine_bits;
        let scaled = elapsed_s * BigRational::from_integer(scale_factor);
        let total_ticks = round_nonneg_rational_ties_to_even(&scaled);

        let coarse_bi = &total_ticks >> fine_bits;
        let fine_mask = (BigInt::one() << fine_bits) - BigInt::one();
        let fine_bi = &total_ticks & fine_mask;

        let max_coarse = max_uint_u64(coarse_octets);
        let coarse_seconds = coarse_bi.to_u64().ok_or(CcsdsTimeError::OutOfRange {
            reason: "elapsed seconds exceed CUC coarse counter width",
        })?;
        if coarse_seconds > max_coarse {
            return Err(CcsdsTimeError::OutOfRange {
                reason: "elapsed seconds exceed CUC coarse counter width",
            });
        }
        let fine_fraction = fine_bi.to_u128().unwrap_or(0);
        Self::new(
            epoch,
            coarse_octets,
            fine_octets,
            coarse_seconds,
            fine_fraction,
        )
    }
}

/// Decode a CCSDS 301.0-B-4 Unsegmented (CUC) binary time code.
///
/// - When `implicit_p_field` is `None`, reads the explicit 1- or 2-octet
///   P-field from the start of `bytes`.
/// - When `implicit_p_field` is `Some(p)`, `p` supplies the implicit P-field
///   and the T-field starts at `bytes[0]`.
/// - When the P-field selects Level 2 (`agency_epoch == true`),
///   `agency_epoch` must provide `Some((scale, epoch_mjd))` with a continuous
///   scale; otherwise [`CcsdsTimeError::MissingAgencyEpoch`] is returned.
pub fn decode_ccsds_cuc(
    bytes: &[u8],
    implicit_p_field: Option<CcsdsCucPField>,
    agency_epoch: Option<(TimeScale, i32)>,
) -> Result<CcsdsCucTime, CcsdsTimeError> {
    let (p_field, p_len, t_bytes) = match implicit_p_field {
        Some(p) => {
            validate_cuc_widths(p.coarse_octets, p.fine_octets, p.agency_reserved_bits)?;
            (p, 0usize, bytes)
        }
        None => {
            let (p, len) = CcsdsCucPField::from_bytes(bytes)?;
            (p, len, &bytes[len..])
        }
    };

    let expected_t = p_field.t_field_len();
    let expected_total = p_len + expected_t;
    if t_bytes.len() < expected_t {
        return Err(CcsdsTimeError::Truncated {
            expected: expected_total,
            actual: bytes.len(),
        });
    }
    if t_bytes.len() > expected_t {
        return Err(CcsdsTimeError::TrailingBytes {
            expected: expected_total,
            actual: bytes.len(),
        });
    }

    let epoch = if p_field.agency_epoch {
        let (scale, epoch_mjd) = agency_epoch.ok_or(CcsdsTimeError::MissingAgencyEpoch)?;
        let e = CucEpoch::Agency { scale, epoch_mjd };
        e.validate()?;
        e
    } else {
        CucEpoch::Standard1958Tai
    };

    let c_len = usize::from(p_field.coarse_octets);
    let mut coarse_seconds = 0_u64;
    for &b in &t_bytes[..c_len] {
        coarse_seconds = (coarse_seconds << 8) | u64::from(b);
    }
    let mut fine_fraction = 0_u128;
    for &b in &t_bytes[c_len..] {
        fine_fraction = (fine_fraction << 8) | u128::from(b);
    }

    CcsdsCucTime::new(
        epoch,
        p_field.coarse_octets,
        p_field.fine_octets,
        coarse_seconds,
        fine_fraction,
    )
}

/// Encode a CCSDS 301.0-B-4 Unsegmented (CUC) binary time code into big-endian
/// wire bytes, optionally prepending its 1- or 2-octet P-field.
pub fn encode_ccsds_cuc(
    time: CcsdsCucTime,
    include_p_field: bool,
) -> Result<Vec<u8>, CcsdsTimeError> {
    time.validate()?;
    let p_bytes = if include_p_field {
        time.p_field()?.to_bytes()?
    } else {
        Vec::new()
    };
    let mut out = Vec::with_capacity(
        p_bytes.len() + usize::from(time.coarse_octets) + usize::from(time.fine_octets),
    );
    out.extend_from_slice(&p_bytes);
    let c_bytes = time.coarse_seconds.to_be_bytes();
    out.extend_from_slice(&c_bytes[8 - usize::from(time.coarse_octets)..]);
    if time.fine_octets > 0 {
        let f_bytes = time.fine_fraction.to_be_bytes();
        out.extend_from_slice(&f_bytes[16 - usize::from(time.fine_octets)..]);
    }
    Ok(out)
}

impl Instant {
    /// Convert a [`CcsdsCdsTime`] into a [`TimeScale::Utc`] [`Instant`].
    pub fn from_ccsds_cds(cds: CcsdsCdsTime) -> Result<Self, CcsdsTimeError> {
        cds.to_instant()
    }

    /// Convert this [`TimeScale::Utc`] [`Instant`] into a [`CcsdsCdsTime`], as
    /// [`CcsdsCdsTime::from_instant`] does.
    pub fn to_ccsds_cds(
        &self,
        epoch: CdsEpoch,
        day_width: CdsDayWidth,
        resolution: CdsSubmillisResolution,
    ) -> Result<CcsdsCdsTime, CcsdsTimeError> {
        CcsdsCdsTime::from_instant(*self, epoch, day_width, resolution)
    }

    /// Convert a [`CcsdsCucTime`] into a continuous-scale [`Instant`].
    pub fn from_ccsds_cuc(cuc: CcsdsCucTime) -> Result<Self, CcsdsTimeError> {
        cuc.to_instant()
    }

    /// Convert this continuous-scale [`Instant`] into a [`CcsdsCucTime`].
    pub fn to_ccsds_cuc(
        &self,
        epoch: CucEpoch,
        coarse_octets: u8,
        fine_octets: u8,
    ) -> Result<CcsdsCucTime, CcsdsTimeError> {
        CcsdsCucTime::from_instant(*self, epoch, coarse_octets, fine_octets)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn validate_cuc_widths(
    coarse_octets: u8,
    fine_octets: u8,
    agency_reserved_bits: u8,
) -> Result<(), CcsdsTimeError> {
    if !(1..=7).contains(&coarse_octets) {
        return Err(CcsdsTimeError::InvalidFormat {
            field: "coarse_octets",
            reason: "must be in 1..=7",
        });
    }
    if fine_octets > 10 {
        return Err(CcsdsTimeError::InvalidFormat {
            field: "fine_octets",
            reason: "must be in 0..=10",
        });
    }
    if agency_reserved_bits > 3 {
        return Err(CcsdsTimeError::InvalidFormat {
            field: "agency_reserved_bits",
            reason: "must be in 0..=3",
        });
    }
    Ok(())
}

const fn max_uint_u64(octets: u8) -> u64 {
    if octets >= 8 {
        u64::MAX
    } else {
        (1_u64 << (octets as u32 * 8)) - 1
    }
}

const fn max_uint_u128(octets: u8) -> u128 {
    if octets == 0 {
        0
    } else if octets >= 16 {
        u128::MAX
    } else {
        (1_u128 << (octets as u32 * 8)) - 1
    }
}

/// Decompose a UTC [`Instant`] into `(mjd, exact_sec_of_day, canonical_frac, is_leap_second)`.
fn decompose_utc_instant_for_cds(
    instant: Instant,
) -> Result<(i64, BigRational, Option<f64>, bool), CcsdsTimeError> {
    match instant.stated() {
        StatedEpoch::Nanos(nanos) => {
            let whole_s = nanos.div_euclid(NANOS_PER_SECOND);
            let sub_ns = nanos.rem_euclid(NANOS_PER_SECOND);
            let shifted_s = whole_s + i128::from(J2000_NOON_OFFSET_S);
            let days_from_j2000 = shifted_s.div_euclid(i128::from(SECONDS_PER_DAY_I64));
            let sec_of_day = shifted_s.rem_euclid(i128::from(SECONDS_PER_DAY_I64));
            let mjd_i128 = i128::from(J2000_JULIAN_DAY_NUMBER - MJD_EPOCH_JDN) + days_from_j2000;
            let mjd = i64::try_from(mjd_i128).map_err(|_| CcsdsTimeError::OutOfRange {
                reason: "instant outside integer MJD range",
            })?;
            let exact_sec = BigRational::new(
                BigInt::from(sec_of_day * NANOS_PER_SECOND + sub_ns),
                BigInt::from(NANOS_PER_SECOND),
            );
            Ok((mjd, exact_sec, None, false))
        }
        StatedEpoch::LeapSecond(label) => {
            let mjd = label.utc_day_number() - MJD_EPOCH_JDN;
            // Use the shortest decimal of the second so exact decimal leap labels
            // like 60.500250 round cleanly.
            let leap_rat = shortest_decimal_rational(label.second);
            let exact_sec = BigRational::from_integer(86_340.into()) + leap_rat;
            Ok((mjd, exact_sec, None, true))
        }
        StatedEpoch::Split(split) => {
            if !(split.jd_whole.is_finite() && split.fraction.is_finite()) {
                return Err(CcsdsTimeError::OutOfRange {
                    reason: "Julian date split must be finite",
                });
            }
            let approx_mjd = (split.jd_whole - MJD_JD_OFFSET) + split.fraction;
            if !approx_mjd.is_finite() || approx_mjd.abs() > 1.0e12 {
                return Err(CcsdsTimeError::OutOfRange {
                    reason: "instant outside CDS MJD range",
                });
            }
            let mjd_shift = split.jd_whole - MJD_JD_OFFSET;
            if split.jd_whole.fract().abs() == 0.5
                && mjd_shift.fract() == 0.0
                && mjd_shift + MJD_JD_OFFSET == split.jd_whole
                && (0.0..1.0).contains(&split.fraction)
            {
                let mjd = mjd_shift as i64;
                let frac = if split.fraction == 0.0 {
                    0.0
                } else {
                    split.fraction
                };
                let sec_rat =
                    f64_to_rational(frac) * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
                return Ok((mjd, sec_rat, Some(frac), false));
            }
            let mjd_origin = BigRational::new(4_800_001.into(), 2.into());
            let exact_mjd =
                f64_to_rational(split.jd_whole) + f64_to_rational(split.fraction) - mjd_origin;
            let floored = exact_mjd.floor();
            let mjd = floored
                .to_integer()
                .to_i64()
                .ok_or(CcsdsTimeError::OutOfRange {
                    reason: "instant outside CDS MJD range",
                })?;
            let rem_days = exact_mjd - floored;
            let sec_rat = rem_days * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
            Ok((mjd, sec_rat, None, false))
        }
    }
}

fn exact_seconds_since_mjd(
    instant: Instant,
    epoch_mjd: i32,
) -> Result<BigRational, CcsdsTimeError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => {
            let days_epoch_to_j2000 = i128::from(J2000_MJD - i64::from(epoch_mjd));
            let epoch_to_j2000_s = days_epoch_to_j2000 * i128::from(SECONDS_PER_DAY_I64)
                + i128::from(J2000_NOON_OFFSET_S);
            let total_ns = BigInt::from(nanos)
                + BigInt::from(epoch_to_j2000_s) * BigInt::from(NANOS_PER_SECOND);
            Ok(BigRational::new(total_ns, BigInt::from(NANOS_PER_SECOND)))
        }
        InstantRepr::JulianDate(split) => {
            if !(split.jd_whole.is_finite() && split.fraction.is_finite()) {
                return Err(CcsdsTimeError::OutOfRange {
                    reason: "Julian date split must be finite",
                });
            }
            let approx_days =
                (split.jd_whole - (MJD_JD_OFFSET + f64::from(epoch_mjd))) + split.fraction;
            // Max 7-octet CUC coarse seconds is 2^56 - 1 ≈ 7.2e16 s ≈ 8.34e11 days.
            if !approx_days.is_finite() || approx_days < -2.0 || approx_days > 1.0e12 {
                return Err(CcsdsTimeError::OutOfRange {
                    reason: "instant outside CUC counter range",
                });
            }
            let epoch_jd_rat = BigRational::new(
                BigInt::from(4_800_001_i64 + 2 * i64::from(epoch_mjd)),
                BigInt::from(2),
            );
            let elapsed_days =
                f64_to_rational(split.jd_whole) + f64_to_rational(split.fraction) - epoch_jd_rat;
            Ok(elapsed_days * BigRational::from_integer(SECONDS_PER_DAY_I64.into()))
        }
    }
}

fn exact_11_digit_day_ticks(fraction: f64) -> Option<i64> {
    if !(0.0..1.0).contains(&fraction) {
        return None;
    }
    let estimate = (fraction * TICKS_11_PER_DAY as f64).round() as i64;
    for delta in [0_i64, -1, 1] {
        let candidate = estimate + delta;
        if (0..TICKS_11_PER_DAY).contains(&candidate)
            && nearest_ratio(i128::from(candidate), TICKS_11_PER_DAY as u128).to_bits()
                == fraction.to_bits()
        {
            return Some(candidate);
        }
    }
    None
}

fn round_rational_to_units_half_up(value: &BigRational, units_per_second: u128) -> u128 {
    let scaled = value * BigRational::from_integer(BigInt::from(units_per_second));
    let half = BigRational::new(1.into(), 2.into());
    (scaled + half).floor().to_integer().to_u128().unwrap_or(0)
}

fn round_nonneg_rational_ties_to_even(value: &BigRational) -> BigInt {
    let floor = value.floor().to_integer();
    let frac = value - BigRational::from_integer(floor.clone());
    let half = BigRational::new(1.into(), 2.into());
    match frac.cmp(&half) {
        Ordering::Less => floor,
        Ordering::Greater => floor + BigInt::one(),
        Ordering::Equal => {
            if (&floor % 2_u32).is_zero() {
                floor
            } else {
                floor + BigInt::one()
            }
        }
    }
}

fn shortest_decimal_rational(x: f64) -> BigRational {
    let text = format!("{x}");
    let (neg, body) = match text.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, text.as_str()),
    };
    let (int_part, frac_part) = body.split_once('.').unwrap_or((body, ""));
    let mut num = BigInt::zero();
    for b in int_part.bytes().chain(frac_part.bytes()) {
        num = num * 10_u32 + i32::from(b - b'0');
    }
    if neg {
        num = -num;
    }
    let den = BigInt::from(10_u32).pow(frac_part.len() as u32);
    BigRational::new(num, den)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::astro::time::Iso8601Options;

    #[test]
    fn cds_p_field_encoding_matches_ccsds_301_0_b_4_section_3_3_2() {
        for (byte, agency, width, res, t_len) in [
            (
                0x40_u8,
                false,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::None,
                6,
            ),
            (
                0x41,
                false,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Microseconds,
                8,
            ),
            (
                0x42,
                false,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Picoseconds,
                10,
            ),
            (
                0x44,
                false,
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::None,
                7,
            ),
            (
                0x45,
                false,
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::Microseconds,
                9,
            ),
            (
                0x46,
                false,
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::Picoseconds,
                11,
            ),
            (
                0x48,
                true,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::None,
                6,
            ),
            (
                0x4D,
                true,
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::Microseconds,
                9,
            ),
            (
                0x4E,
                true,
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::Picoseconds,
                11,
            ),
        ] {
            let p = CcsdsCdsPField::from_byte(byte).unwrap();
            assert_eq!(p.agency_epoch, agency);
            assert_eq!(p.day_width, width);
            assert_eq!(p.submillis_resolution, res);
            assert_eq!(p.to_byte(), byte);
            assert_eq!(p.t_field_len(), t_len);
        }
        // Reserved submillis 0b11, extension bit set, wrong code ID.
        assert_eq!(
            CcsdsCdsPField::from_byte(0x43),
            Err(CcsdsTimeError::ReservedSubmillisCode)
        );
        assert_eq!(
            CcsdsCdsPField::from_byte(0xC0),
            Err(CcsdsTimeError::UnsupportedExtension)
        );
        assert_eq!(
            CcsdsCdsPField::from_byte(0x10),
            Err(CcsdsTimeError::UnsupportedCodeId { code_id: 0b001 })
        );
    }

    #[test]
    fn cds_round_trip_and_leap_second_behavior() {
        // CCSDS 301.0-B-4 §3.5.1.1 example: 1988-01-18T17:20:43.123456Z.
        // MJD of 1988-01-18 = 47178; days since 1958-01-01 (36204) = 10974 (0x2ADE).
        // 17*3600 + 20*60 + 43 = 62443 s -> 62443123 ms (0x03B8CE73), 456 us (0x01C8).
        let inst = Instant::parse_iso8601(
            "1988-01-18T17:20:43.123456Z",
            TimeScale::Utc,
            Iso8601Options::default(),
        )
        .unwrap();
        let cds = inst
            .to_ccsds_cds(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Microseconds,
            )
            .unwrap();
        assert_eq!(cds.days, 10_974);
        assert_eq!(cds.millis_of_day, 62_443_123);
        assert_eq!(cds.sub_millis, CdsSubmillis::Microseconds(456));

        let wire = encode_ccsds_cds(cds, true).unwrap();
        assert_eq!(
            wire,
            vec![0x41, 0x2A, 0xDE, 0x03, 0xB8, 0xCE, 0x73, 0x01, 0xC8]
        );
        assert_eq!(decode_ccsds_cds(&wire, None, None).unwrap(), cds);
        assert_eq!(decode_ccsds_cds(&wire[1..], Some(0x41), None).unwrap(), cds);
        assert_eq!(Instant::from_ccsds_cds(cds).unwrap(), inst);

        // Agency 1950-01-01 epoch differs by exactly 2922 days (Annex B3.2).
        let cds_1950 = inst
            .to_ccsds_cds(
                CdsEpoch::Agency {
                    mjd: CCSDS_AGENCY_1950_EPOCH_MJD,
                },
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::Picoseconds,
            )
            .unwrap();
        assert_eq!(cds_1950.days, 10_974 + 2_922);
        let wire_1950 = encode_ccsds_cds(cds_1950, true).unwrap();
        assert_eq!(wire_1950[0], 0x4E);
        assert_eq!(
            decode_ccsds_cds(&wire_1950, None, Some(CCSDS_AGENCY_1950_EPOCH_MJD)).unwrap(),
            cds_1950
        );
        assert_eq!(
            decode_ccsds_cds(&wire_1950, None, None),
            Err(CcsdsTimeError::MissingAgencyEpoch)
        );

        // Leap second on 2016-12-31 (MJD 57753 -> days 21549).
        let leap = CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            21_549,
            86_400_500,
            CdsSubmillis::Microseconds(250),
        )
        .unwrap();
        let leap_inst = Instant::from_ccsds_cds(leap).unwrap();
        assert_eq!(
            leap_inst.to_iso8601(6).unwrap(),
            "2016-12-31T23:59:60.500250Z"
        );
        assert_eq!(
            leap_inst
                .to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits16,
                    CdsSubmillisResolution::Microseconds
                )
                .unwrap(),
            leap
        );

        // Non-leap day rejects millis_of_day >= 86_400_000.
        let bad_leap = CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            21_550, // 2017-01-01
            86_400_000,
            CdsSubmillis::None,
        )
        .unwrap();
        assert!(matches!(
            Instant::from_ccsds_cds(bad_leap),
            Err(CcsdsTimeError::InvalidLeapSecond { .. })
        ));
    }

    #[test]
    fn cuc_1_and_2_octet_p_fields_and_round_trip() {
        // 4 coarse + 2 fine, Level 1 TAI -> P-field 0x1E (0b0_001_11_10).
        let p = CcsdsCucPField::new(false, 4, 2).unwrap();
        assert_eq!(p.to_bytes().unwrap(), vec![0x1E]);

        // 5 coarse + 4 fine, Level 2 agency -> 2-octet P-field:
        // Octet 1: 1_010_11_11 = 0xAF; Octet 2: 0_01_001_00 = 0x24.
        let p2 = CcsdsCucPField::new(true, 5, 4).unwrap();
        assert_eq!(p2.to_bytes().unwrap(), vec![0xAF, 0x24]);
        let (decoded, len) = CcsdsCucPField::from_bytes(&[0xAF, 0x24]).unwrap();
        assert_eq!(len, 2);
        assert_eq!(decoded, p2);

        // TAI instant at 2016-12-31T23:59:60.5Z UTC = 2017-01-01T00:00:36.5 TAI.
        let tai = Instant::parse_iso8601(
            "2017-01-01T00:00:36.5",
            TimeScale::Tai,
            Iso8601Options::default(),
        )
        .unwrap();
        let cuc = tai.to_ccsds_cuc(CucEpoch::Standard1958Tai, 4, 2).unwrap();
        assert_eq!(cuc.coarse_seconds, 21_550 * 86_400 + 36);
        assert_eq!(cuc.fine_fraction, 0x8000);
        let wire = encode_ccsds_cuc(cuc, true).unwrap();
        assert_eq!(decode_ccsds_cuc(&wire, None, None).unwrap(), cuc);
        assert_eq!(Instant::from_ccsds_cuc(cuc).unwrap(), tai);

        // UTC refused for CUC.
        let utc = Instant::parse_iso8601(
            "2017-01-01T00:00:00Z",
            TimeScale::Utc,
            Iso8601Options::default(),
        )
        .unwrap();
        assert!(matches!(
            utc.to_ccsds_cuc(CucEpoch::Standard1958Tai, 4, 0),
            Err(CcsdsTimeError::UnsupportedScale { .. })
        ));
    }

    #[test]
    fn cds_pre_1972_negative_step_picosecond_boundary_preserves_day() {
        // 1968-01-31 (MJD 39886 -> days 3682 from 1958-01-01), 23:59:59.899999999990.
        // Its split fraction 0x3feffffd929f231e has exact value 86399.899999999994549 s,
        // whose nearest picosecond is 999_999_995 ps and converts back identically.
        let cds_1968 = CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            3_682,
            86_399_899,
            CdsSubmillis::Picoseconds(999_999_990),
        )
        .unwrap();
        let inst_1968 = cds_1968.to_instant().unwrap();
        let split_1968 = inst_1968.julian_date().unwrap();
        assert_eq!(split_1968.jd_whole.to_bits(), 2_439_886.5_f64.to_bits());
        assert_eq!(split_1968.fraction.to_bits(), 0x3feffffd929f231e);
        let back_1968 = inst_1968
            .to_ccsds_cds(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Picoseconds,
            )
            .unwrap();
        assert_eq!(back_1968.days, 3_682);
        assert_eq!(back_1968.millis_of_day, 86_399_899);
        assert_eq!(back_1968.sub_millis, CdsSubmillis::Picoseconds(999_999_995));
        assert_eq!(back_1968.to_instant().unwrap(), inst_1968);

        // 1961-07-31 (MJD 37511 -> days 1307 from 1958-01-01), 23:59:59.949999999997.
        // Its split fraction 0x3feffffec94f918f has exact value 86399.949999999997274 s,
        // strictly below minute_end = 59.95, and must round-trip at 1-ps resolution
        // without snapping to 59.950000000000 and jumping +50 ms into 1961-08-01.
        let cds_1961 = CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            1_307,
            86_399_949,
            CdsSubmillis::Picoseconds(999_999_997),
        )
        .unwrap();
        let inst_1961 = cds_1961.to_instant().unwrap();
        let split_1961 = inst_1961.julian_date().unwrap();
        assert_eq!(split_1961.jd_whole.to_bits(), 2_437_511.5_f64.to_bits());
        assert_eq!(split_1961.fraction.to_bits(), 0x3feffffec94f918f);
        assert_eq!(
            inst_1961
                .to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits16,
                    CdsSubmillisResolution::Picoseconds,
                )
                .unwrap(),
            cds_1961
        );

        // 1968-01-31T23:59:59.899999999999 (1 ps below 59.9) still rounds to
        // 0x3feffffd929f231e (midpoint is ~0.654 ps below 86399.9) and stays on 1968-01-31.
        let cds_1ps = CcsdsCdsTime::new(
            CdsEpoch::Standard1958,
            CdsDayWidth::Bits16,
            3_682,
            86_399_899,
            CdsSubmillis::Picoseconds(999_999_999),
        )
        .unwrap();
        let split_1ps = cds_1ps.to_instant().unwrap().julian_date().unwrap();
        assert_eq!(split_1ps.jd_whole.to_bits(), 2_439_886.5_f64.to_bits());
        assert_eq!(split_1ps.fraction.to_bits(), 0x3feffffd929f231e);

        // Ordinary-day splits near 12:00:00 keep 1-ps fidelity rather than snapping to 10-ps ticks.
        // 0.5 + k * 2^-53 has exact offset k * 9.592326932761353 ps from 43_200 s.
        for (bits, expected_ps) in [
            (0x3fe0_0000_0000_0002_u64, 19_u32), // 19.185 ps -> 19 ps (not 20 ps)
            (0x3fe0_0000_0000_0003_u64, 29_u32), // 28.777 ps -> 29 ps (not 30 ps)
            (0x3fe0_0000_0000_0004_u64, 38_u32), // 38.369 ps -> 38 ps (not 40 ps)
        ] {
            let inst = Instant::from_julian_date(
                TimeScale::Utc,
                JulianDateSplit::new(2_451_544.5, f64::from_bits(bits)).unwrap(),
            );
            let cds = inst
                .to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits16,
                    CdsSubmillisResolution::Picoseconds,
                )
                .unwrap();
            assert_eq!(cds.days, 15_340);
            assert_eq!(cds.millis_of_day, 43_200_000);
            assert_eq!(cds.sub_millis, CdsSubmillis::Picoseconds(expected_ps));
            assert_eq!(cds.to_instant().unwrap(), inst);
        }
    }

    #[test]
    fn cds_from_instant_handles_extreme_nanos_without_overflow() {
        // Nanos values that land exactly on mjd == i64::MIN and mjd == i64::MAX.
        let days_min = i128::from(i64::MIN) - i128::from(J2000_JULIAN_DAY_NUMBER - 2_400_001);
        let nanos_min_mjd = (days_min * i128::from(SECONDS_PER_DAY_I64)
            - i128::from(J2000_NOON_OFFSET_S))
            * NANOS_PER_SECOND;
        let inst_min = Instant::from_nanos(TimeScale::Utc, nanos_min_mjd);
        assert!(matches!(
            inst_min.to_ccsds_cds(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::None,
            ),
            Err(CcsdsTimeError::OutOfRange { .. })
        ));

        let days_max = i128::from(i64::MAX) - i128::from(J2000_JULIAN_DAY_NUMBER - 2_400_001);
        let nanos_max_mjd = (days_max * i128::from(SECONDS_PER_DAY_I64)
            - i128::from(J2000_NOON_OFFSET_S))
            * NANOS_PER_SECOND;
        let inst_max = Instant::from_nanos(TimeScale::Utc, nanos_max_mjd);
        assert!(matches!(
            inst_max.to_ccsds_cds(
                CdsEpoch::Agency { mjd: -1 },
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::None,
            ),
            Err(CcsdsTimeError::OutOfRange { .. })
        ));
        assert!(matches!(
            inst_max.to_ccsds_cds(
                CdsEpoch::Agency { mjd: i32::MIN },
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::None,
            ),
            Err(CcsdsTimeError::OutOfRange { .. })
        ));

        for extreme in [i128::MIN, i128::MAX] {
            let inst = Instant::from_nanos(TimeScale::Utc, extreme);
            assert!(matches!(
                inst.to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits24,
                    CdsSubmillisResolution::None,
                ),
                Err(CcsdsTimeError::OutOfRange { .. })
            ));
        }
    }

    #[test]
    fn cds_to_instant_accepts_year_10000_plus_and_bce_agency_epochs() {
        // Carry from 9999-12-31T23:59:59.9999Z to 10000-01-01T00:00:00Z.
        let y9999 = Instant::parse_iso8601(
            "9999-12-31T23:59:59.9999Z",
            TimeScale::Utc,
            Iso8601Options::default(),
        )
        .unwrap();
        let cds_y10000 = y9999
            .to_ccsds_cds(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits24,
                CdsSubmillisResolution::None,
            )
            .unwrap();
        assert_eq!(cds_y10000.days, 2_937_280);
        assert_eq!(cds_y10000.millis_of_day, 0);
        let inst_y10000 = Instant::from_ccsds_cds(cds_y10000).unwrap();
        let split_y10000 = inst_y10000.julian_date().unwrap();
        assert_eq!(
            split_y10000.jd_whole.to_bits(),
            (MJD_JD_OFFSET + (i64::from(CCSDS_EPOCH_MJD) + 2_937_280) as f64).to_bits()
        );
        assert_eq!(split_y10000.fraction.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            inst_y10000
                .to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits24,
                    CdsSubmillisResolution::None,
                )
                .unwrap(),
            cds_y10000
        );

        // 24-bit CDS values beyond year 9999 (including max 24-bit day count).
        for days in [3_000_000_u32, 0xFF_FFFF] {
            let cds = CcsdsCdsTime::new(
                CdsEpoch::Standard1958,
                CdsDayWidth::Bits24,
                days,
                12_345_678,
                CdsSubmillis::Microseconds(789),
            )
            .unwrap();
            let inst = Instant::from_ccsds_cds(cds).unwrap();
            assert_eq!(
                inst.to_ccsds_cds(
                    CdsEpoch::Standard1958,
                    CdsDayWidth::Bits24,
                    CdsSubmillisResolution::Microseconds,
                )
                .unwrap(),
                cds
            );
        }

        // BCE and extreme i32 agency epochs.
        for (epoch_mjd, days) in [(-700_000_i32, 42_u32), (i32::MIN, 0), (i32::MAX, 0xFF_FFFF)] {
            let epoch = CdsEpoch::Agency { mjd: epoch_mjd };
            let cds = CcsdsCdsTime::new(
                epoch,
                CdsDayWidth::Bits24,
                days,
                43_200_000,
                CdsSubmillis::None,
            )
            .unwrap();
            let inst = Instant::from_ccsds_cds(cds).unwrap();
            let split = inst.julian_date().unwrap();
            assert_eq!(
                split.jd_whole.to_bits(),
                (MJD_JD_OFFSET + (i64::from(epoch_mjd) + i64::from(days)) as f64).to_bits()
            );
            assert_eq!(split.fraction.to_bits(), 0.5_f64.to_bits());
            assert_eq!(
                inst.to_ccsds_cds(epoch, CdsDayWidth::Bits24, CdsSubmillisResolution::None)
                    .unwrap(),
                cds
            );
        }
    }

    #[test]
    fn cds_non_canonical_splits_near_zero_and_negative_binades_preserve_offset() {
        // Near JD 0.5: (0.5 + 1e-10) - 2_400_000.5 == -2_400_000.0 in binary64,
        // so an unguarded fast path would drop the 8.640001 us sub-day offset.
        let near_zero = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(0.5 + 1.0e-10, 0.0).unwrap(),
        );
        let epoch_zero = CdsEpoch::Agency { mjd: -2_400_000 };
        let cds_us = near_zero
            .to_ccsds_cds(
                epoch_zero,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Microseconds,
            )
            .unwrap();
        assert_eq!(cds_us.days, 0);
        assert_eq!(cds_us.millis_of_day, 0);
        assert_eq!(cds_us.sub_millis, CdsSubmillis::Microseconds(9));

        let cds_ps = near_zero
            .to_ccsds_cds(
                epoch_zero,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Picoseconds,
            )
            .unwrap();
        assert_eq!(cds_ps.days, 0);
        assert_eq!(cds_ps.millis_of_day, 0);
        assert_eq!(cds_ps.sub_millis, CdsSubmillis::Picoseconds(8_640_001));

        // Negative binade -2^30: (-1_073_741_823.5).next_up() - 2_400_000.5
        // ties to even -1_076_141_824.0 in binary64, yet the exact residual is
        // 2^-23 day = 10.2996826171875 ms.
        let neg_binade = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new((-1_073_741_823.5_f64).next_up(), 0.0).unwrap(),
        );
        let epoch_neg = CdsEpoch::Agency {
            mjd: -1_076_141_824,
        };
        let cds_ms = neg_binade
            .to_ccsds_cds(epoch_neg, CdsDayWidth::Bits16, CdsSubmillisResolution::None)
            .unwrap();
        assert_eq!(cds_ms.days, 0);
        assert_eq!(cds_ms.millis_of_day, 10);
        assert_eq!(cds_ms.sub_millis, CdsSubmillis::None);

        let cds_neg_us = neg_binade
            .to_ccsds_cds(
                epoch_neg,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Microseconds,
            )
            .unwrap();
        assert_eq!(cds_neg_us.days, 0);
        assert_eq!(cds_neg_us.millis_of_day, 10);
        assert_eq!(cds_neg_us.sub_millis, CdsSubmillis::Microseconds(300));

        let cds_neg_ps = neg_binade
            .to_ccsds_cds(
                epoch_neg,
                CdsDayWidth::Bits16,
                CdsSubmillisResolution::Picoseconds,
            )
            .unwrap();
        assert_eq!(cds_neg_ps.days, 0);
        assert_eq!(cds_neg_ps.millis_of_day, 10);
        assert_eq!(
            cds_neg_ps.sub_millis,
            CdsSubmillis::Picoseconds(299_682_617)
        );
    }
}
