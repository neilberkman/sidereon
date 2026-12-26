//! ISO 8601 and RFC 3339 timestamp parsing and formatting.
//!
//! This module provides one public, scale-explicit parser and formatter for
//! complete ISO 8601 / RFC 3339 date-time strings:
//!
//! - Calendar (`YYYY-MM-DD`) and ordinal (`YYYY-DDD`) dates across proleptic
//!   Gregorian years `0000..=9999`.
//! - `'T'` (or `'t'`) and ASCII space `' '` date-time separators.
//! - Fractional seconds of any length, keeping every digit the engine's split
//!   Julian date can hold and rounding once to nearest (ties to even) beyond
//!   that.
//! - UTC suffixes (`Z`/`z`, `+hh:mm`, `-hh:mm`, `+hhmm`, `-hhmm`) allowed only
//!   with [`TimeScale::Utc`], and offset-free strings where the caller always
//!   names the [`TimeScale`] explicitly.
//! - End-of-day `24:00:00` (with optional all-zero fraction), normalized to
//!   `00:00:00` of the following calendar day before applying any UTC offset.
//! - Second `60` only where the engine's leap-second table defines one (UTC
//!   `23:59:60`, GLONASST `02:59:60`, and the pre-1972 ERFA `eraDtf2d`
//!   day-end boundaries).
//!
//! ## Surviving precision in split Julian dates
//!
//! An [`Instant`] stored as [`InstantRepr::JulianDate`](super::model::InstantRepr::JulianDate) holds a `*.5`
//! civil-midnight whole-day anchor and a `binary64` day fraction in `[0, 1)`.
//! In the second half of the day (`fraction` in `[0.5, 1)`), one unit in the
//! last place is `86400 * 2^-53 ≈ 9.592e-12` seconds (half-ULP `≈ 4.796 ps`),
//! so **[`ISO8601_GUARANTEED_FRACTIONAL_DIGITS`] (11) fractional digits**
//! (`10 ps` spacing) survive parse-and-format verbatim across the entire day.
//! Earlier in the day, binary floating-point scaling preserves additional
//! digits down to the subnormal floor (`~318` fractional digits near
//! `00:00:00`). On a UTC leap second (`23:59:60.x`), one ULP at `60.0` is
//! `2^-47 ≈ 7.105 fs`, so **[`ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS`]
//! (14) fractional digits** survive.
//!
//! Formatting with [`Iso8601Precision::Full`] (or
//! [`Instant::to_iso8601_full_precision`]) emits the shortest decimal that
//! parses back to the exact same [`Instant`] split bits.

use core::cmp::Ordering;
use core::fmt::Write as _;

use num_bigint::BigUint;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::civil::{
    civil_from_julian_day_number, day_of_year_int, days_in_month, is_leap_year,
    split_before_boundary, split_civil_label, LeapSecond, StatedEpoch, J2000_JULIAN_DAY_NUMBER,
    J2000_NOON_OFFSET_S,
};
use super::eop::CoverageError;
use super::exact::{nearest_ratio, ExactSeconds};
use super::model::{Instant, JulianDateSplit, TimeScale};
use super::scales::{julian_day_number, utc_minute_end_s, TimeScales};
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::validate::ValidCivil;

/// Number of fractional-second decimal digits guaranteed to survive verbatim
/// across the full 86,400-second day in [`JulianDateSplit`] (`10 ps` grid;
/// worst-case half-ULP in `[0.5, 1)` is `86400 * 2^-54 ≈ 4.796 ps < 5 ps`).
pub const ISO8601_GUARANTEED_FRACTIONAL_DIGITS: u8 = 11;

/// Number of fractional-second decimal digits guaranteed to survive verbatim
/// inside a UTC or GLONASST `:60` leap second (`0.1 ps` grid; `1 ULP` at
/// `60.0` is `2^-47 ≈ 7.105 fs`).
pub const ISO8601_LEAP_SECOND_GUARANTEED_FRACTIONAL_DIGITS: u8 = 14;

/// Maximum fixed fractional digit width accepted by [`Instant::to_iso8601`]
/// and [`Iso8601Precision::Fixed`] (attosecond resolution).
pub const ISO8601_MAX_FIXED_FRACTIONAL_DIGITS: u8 = 18;

const MIN_YEAR: i32 = 0;
const MAX_YEAR: i32 = 9999;
const ATTOSECONDS_PER_SECOND: u64 = 1_000_000_000_000_000_000;
const NANOS_PER_SECOND: i128 = 1_000_000_000;
const TICKS_11_PER_SECOND: u64 = 100_000_000_000;
const TICKS_11_PER_DAY: i64 = SECONDS_PER_DAY_I64 * TICKS_11_PER_SECOND as i64;

/// Error returned when parsing or formatting an ISO 8601 / RFC 3339 timestamp.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Iso8601Error {
    /// Input ended before a complete date-time timestamp was read.
    #[error("unexpected end of ISO 8601 timestamp at byte {position}: expected {expected}")]
    UnexpectedEnd {
        /// Zero-based byte offset in the input string.
        position: usize,
        /// Component expected at `position`.
        expected: &'static str,
    },
    /// Unexpected character or syntax at `position`.
    #[error("unexpected syntax in ISO 8601 timestamp at byte {position}: expected {expected}")]
    UnexpectedSyntax {
        /// Zero-based byte offset in the input string.
        position: usize,
        /// Token or character expected at `position`.
        expected: &'static str,
    },
    /// Unexpected characters appeared after a complete timestamp.
    #[error("trailing characters in ISO 8601 timestamp at byte {position}")]
    TrailingCharacters {
        /// Zero-based byte offset where trailing text begins.
        position: usize,
    },
    /// Calendar or ordinal date does not exist or lies outside `0000..=9999`.
    #[error("invalid ISO 8601 date at byte {position}: {reason}")]
    InvalidDate {
        /// Zero-based byte offset of the offending date field.
        position: usize,
        /// Explanation of why the date was rejected.
        reason: &'static str,
    },
    /// Clock fields or leap-second label are invalid for the date and scale.
    #[error("invalid ISO 8601 time at byte {position}: {reason}")]
    InvalidTime {
        /// Zero-based byte offset of the offending time field.
        position: usize,
        /// Explanation of why the time was rejected.
        reason: &'static str,
    },
    /// UTC offset syntax or range is invalid.
    #[error("invalid ISO 8601 UTC offset at byte {position}: {reason}")]
    InvalidOffset {
        /// Zero-based byte offset of the offset field.
        position: usize,
        /// Explanation of why the offset was rejected.
        reason: &'static str,
    },
    /// A UTC designator (`Z` or `±hh:mm`/`±hhmm`) was given with a non-UTC scale.
    #[error("UTC offset at byte {position} is only valid with TimeScale::Utc, got {scale:?}")]
    OffsetRequiresUtc {
        /// Zero-based byte offset of the UTC designator.
        position: usize,
        /// Non-UTC time scale supplied by the caller.
        scale: TimeScale,
    },
    /// Parsing options required a UTC designator (`Z` or numeric offset) but none was present.
    #[error("missing required UTC designator at byte {position}")]
    MissingUtcDesignator {
        /// Zero-based byte offset at the end of the time field.
        position: usize,
    },
    /// Instant cannot be represented as a valid `0000..=9999` ISO 8601 timestamp.
    #[error("instant cannot be formatted as ISO 8601: {reason}")]
    UnformattableInstant {
        /// Explanation of why the instant could not be formatted.
        reason: &'static str,
    },
    /// Fixed fractional digit count exceeds [`ISO8601_MAX_FIXED_FRACTIONAL_DIGITS`].
    #[error("invalid ISO 8601 fractional digit count {digits}: maximum is {max}")]
    InvalidPrecision {
        /// Requested fixed fractional digits.
        digits: u8,
        /// Maximum supported fixed fractional digits.
        max: u8,
    },
}

impl Iso8601Error {
    /// Zero-based byte offset in the input string for parse errors, or `None`
    /// for formatting errors.
    #[must_use]
    pub const fn position(&self) -> Option<usize> {
        match *self {
            Self::UnexpectedEnd { position, .. }
            | Self::UnexpectedSyntax { position, .. }
            | Self::TrailingCharacters { position }
            | Self::InvalidDate { position, .. }
            | Self::InvalidTime { position, .. }
            | Self::InvalidOffset { position, .. }
            | Self::OffsetRequiresUtc { position, .. }
            | Self::MissingUtcDesignator { position } => Some(position),
            Self::UnformattableInstant { .. } | Self::InvalidPrecision { .. } => None,
        }
    }
}

/// Options controlling ISO 8601 / RFC 3339 parsing.
///
/// By default, calendar (`YYYY-MM-DD`) and ordinal (`YYYY-DDD`) dates, `'T'`/`'t'`
/// and space `' '` separators, `24:00:00` end-of-day notation, and optional UTC
/// designators are all accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Iso8601Options {
    /// Whether `24:00:00` (with optional all-zero fraction) is accepted as the
    /// start of the following day.
    pub allow_24_hour: bool,
    /// Whether a UTC designator (`Z`/`z` or `±hh:mm`/`±hhmm`) is required.
    pub require_utc_designator: bool,
    /// Whether an ASCII space `' '` is accepted between date and time in
    /// addition to `'T'`.
    pub allow_space_separator: bool,
    /// Whether ISO 8601 ordinal dates (`YYYY-DDD`) are accepted.
    pub allow_ordinal_date: bool,
    /// Whether lowercase `'t'` and `'z'` (RFC 3339 §5.6) are accepted.
    pub allow_lowercase: bool,
}

impl Default for Iso8601Options {
    fn default() -> Self {
        Self::new()
    }
}

impl Iso8601Options {
    /// Default options accepting ISO 8601 and RFC 3339 complete timestamps.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allow_24_hour: true,
            require_utc_designator: false,
            allow_space_separator: true,
            allow_ordinal_date: true,
            allow_lowercase: true,
        }
    }

    /// Strict RFC 3339 profile: calendar dates only, UTC designator required,
    /// `24:00:00` disallowed, space separator and lowercase `t`/`z` allowed.
    #[must_use]
    pub const fn rfc3339() -> Self {
        Self {
            allow_24_hour: false,
            require_utc_designator: true,
            allow_space_separator: true,
            allow_ordinal_date: false,
            allow_lowercase: true,
        }
    }

    /// Set [`Self::allow_24_hour`].
    #[must_use]
    pub const fn with_allow_24_hour(mut self, allow: bool) -> Self {
        self.allow_24_hour = allow;
        self
    }

    /// Set [`Self::require_utc_designator`].
    #[must_use]
    pub const fn with_require_utc_designator(mut self, require: bool) -> Self {
        self.require_utc_designator = require;
        self
    }

    /// Set [`Self::allow_space_separator`].
    #[must_use]
    pub const fn with_allow_space_separator(mut self, allow: bool) -> Self {
        self.allow_space_separator = allow;
        self
    }

    /// Set [`Self::allow_ordinal_date`].
    #[must_use]
    pub const fn with_allow_ordinal_date(mut self, allow: bool) -> Self {
        self.allow_ordinal_date = allow;
        self
    }

    /// Set [`Self::allow_lowercase`].
    #[must_use]
    pub const fn with_allow_lowercase(mut self, allow: bool) -> Self {
        self.allow_lowercase = allow;
        self
    }
}

/// Date layout emitted by ISO 8601 formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Iso8601DateFormat {
    /// Extended calendar date `YYYY-MM-DD`.
    #[default]
    Calendar,
    /// Extended ordinal date `YYYY-DDD`.
    Ordinal,
}

impl Iso8601DateFormat {
    /// The label of this value: `calendar` or `ordinal`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Calendar => "calendar",
            Self::Ordinal => "ordinal",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "calendar" => Some(Self::Calendar),
            "ordinal" => Some(Self::Ordinal),
            _ => None,
        }
    }
}

/// Date-time separator emitted by ISO 8601 formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Iso8601Separator {
    /// ISO 8601 `'T'` separator.
    #[default]
    T,
    /// RFC 3339 ASCII space `' '` separator.
    Space,
}

impl Iso8601Separator {
    /// The label of this value: `t` or `space`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::T => "t",
            Self::Space => "space",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "t" => Some(Self::T),
            "space" => Some(Self::Space),
            _ => None,
        }
    }
}

/// Fractional-second precision policy for ISO 8601 formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Iso8601Precision {
    /// Emit a fixed number of fractional digits (`0..=18`), rounding half-up
    /// and carrying across seconds, leap seconds, minutes, hours, days, and
    /// years. `Fixed(0)` omits the decimal point.
    Fixed(u8),
    /// Emit the shortest decimal representation that reads back to the exact
    /// same [`Instant`] split bits (or exact nanosecond for
    /// [`InstantRepr::Nanos`](super::model::InstantRepr::Nanos)).
    Full,
}

/// UTC suffix policy for ISO 8601 formatting.
///
/// Non-UTC scales never receive a suffix under any variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Iso8601UtcSuffix {
    /// Append `'Z'` when the instant is in [`TimeScale::Utc`], and omit any
    /// suffix for all other scales.
    #[default]
    Auto,
    /// Omit the `'Z'` suffix even for [`TimeScale::Utc`].
    None,
}

impl Iso8601UtcSuffix {
    /// The label of this value: `auto` or `none`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "auto" => Some(Self::Auto),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// Formatting options for [`Instant::to_iso8601_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Iso8601FormatOptions {
    /// Calendar (`YYYY-MM-DD`) or ordinal (`YYYY-DDD`) date layout.
    pub date_format: Iso8601DateFormat,
    /// Separator character (`'T'` or `' '`).
    pub separator: Iso8601Separator,
    /// Fixed fractional digit count or full-precision shortest form.
    pub precision: Iso8601Precision,
    /// Whether to append `'Z'` for [`TimeScale::Utc`].
    pub utc_suffix: Iso8601UtcSuffix,
}

impl Default for Iso8601FormatOptions {
    fn default() -> Self {
        Self::full()
    }
}

impl Iso8601FormatOptions {
    /// Calendar date, `'T'` separator, fixed fractional digits, and `'Z'` for
    /// [`TimeScale::Utc`] only.
    #[must_use]
    pub const fn fixed(fractional_digits: u8) -> Self {
        Self {
            date_format: Iso8601DateFormat::Calendar,
            separator: Iso8601Separator::T,
            precision: Iso8601Precision::Fixed(fractional_digits),
            utc_suffix: Iso8601UtcSuffix::Auto,
        }
    }

    /// Calendar date, `'T'` separator, shortest full-precision representation,
    /// and `'Z'` for [`TimeScale::Utc`] only.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            date_format: Iso8601DateFormat::Calendar,
            separator: Iso8601Separator::T,
            precision: Iso8601Precision::Full,
            utc_suffix: Iso8601UtcSuffix::Auto,
        }
    }

    /// Set [`Self::date_format`].
    #[must_use]
    pub const fn with_date_format(mut self, date_format: Iso8601DateFormat) -> Self {
        self.date_format = date_format;
        self
    }

    /// Set [`Self::separator`].
    #[must_use]
    pub const fn with_separator(mut self, separator: Iso8601Separator) -> Self {
        self.separator = separator;
        self
    }

    /// Set [`Self::precision`].
    #[must_use]
    pub const fn with_precision(mut self, precision: Iso8601Precision) -> Self {
        self.precision = precision;
        self
    }

    /// Set [`Self::utc_suffix`].
    #[must_use]
    pub const fn with_utc_suffix(mut self, utc_suffix: Iso8601UtcSuffix) -> Self {
        self.utc_suffix = utc_suffix;
        self
    }
}

/// Validated civil date-time parsed from an ISO 8601 / RFC 3339 string.
///
/// Any UTC offset and end-of-day `24:00:00` normalization have already been
/// applied to the civil fields. The struct preserves up to 18 fractional
/// second digits (`attosecond`) for civil-component consumers, while
/// [`Self::to_instant`] retains the full precision of the engine's split
/// Julian date.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{Iso8601DateTime, Iso8601Options, TimeScale};
///
/// let dt = Iso8601DateTime::parse(
///     "2017-01-01T01:59:60.5+02:00",
///     TimeScale::Utc,
///     Iso8601Options::default(),
/// )
/// .unwrap();
/// assert_eq!((dt.year, dt.month, dt.day), (2016, 12, 31));
/// assert_eq!((dt.hour, dt.minute, dt.second), (23, 59, 60));
/// assert_eq!(dt.attosecond, 500_000_000_000_000_000);
/// assert_eq!(dt.offset_minutes, Some(120));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Iso8601DateTime {
    /// Explicit time scale supplied by the caller.
    pub scale: TimeScale,
    /// Proleptic Gregorian year (`0..=9999`), after offset and `24:00:00` normalization.
    pub year: i32,
    /// Calendar month (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=31`).
    pub day: u8,
    /// Hour of day (`0..=23`).
    pub hour: u8,
    /// Minute of hour (`0..=59`).
    pub minute: u8,
    /// Whole second of minute (`0..=60`).
    pub second: u8,
    /// Fractional second in attoseconds (`0..10^18`), rounded to nearest
    /// attosecond (ties to even) from the input digits.
    pub attosecond: u64,
    /// Parsed UTC offset in signed minutes (`Some(0)` for `Z`/`+00:00`/`-00:00`),
    /// or `None` when no suffix was present.
    pub offset_minutes: Option<i16>,
    /// `true` if the input used an ordinal date (`YYYY-DDD`).
    pub was_ordinal: bool,
    /// `true` if the input used end-of-day `24:00:00`.
    pub was_end_of_day: bool,
    instant: Instant,
}

impl Iso8601DateTime {
    /// Parse a complete ISO 8601 / RFC 3339 timestamp string in `scale`.
    ///
    /// The caller always names `scale`; an absent suffix never implies UTC.
    /// Any UTC designator (`Z`, `+hh:mm`, `-hh:mm`, `+hhmm`, `-hhmm`) is
    /// accepted only when `scale == TimeScale::Utc`.
    pub fn parse(
        text: &str,
        scale: TimeScale,
        options: Iso8601Options,
    ) -> Result<Self, Iso8601Error> {
        let bytes = text.as_bytes();
        let mut pos = 0usize;

        let year = parse_fixed_u32(bytes, &mut pos, 4, "4-digit year")? as i32;
        expect_byte(bytes, &mut pos, b'-', "'-'")?;

        let date_field_pos = pos;
        let run = count_ascii_digits(bytes, pos);
        let (mut year, mut month, mut day, was_ordinal) =
            if run == 2 && bytes.get(pos + 2) == Some(&b'-') {
                let month = parse_fixed_u32(bytes, &mut pos, 2, "2-digit month")?;
                pos += 1; // '-'
                let day_pos = pos;
                let day = parse_fixed_u32(bytes, &mut pos, 2, "2-digit day")?;
                if !(1..=12).contains(&month) {
                    return Err(Iso8601Error::InvalidDate {
                        position: date_field_pos,
                        reason: "month must be in 01..=12",
                    });
                }
                let max_day = days_in_month(i64::from(year), i64::from(month)) as u32;
                if !(1..=max_day).contains(&day) {
                    return Err(Iso8601Error::InvalidDate {
                        position: day_pos,
                        reason: "day is out of range for month",
                    });
                }
                (year, month as u8, day as u8, false)
            } else if run == 3 && !bytes.get(pos + 3).is_some_and(u8::is_ascii_digit) {
                if !options.allow_ordinal_date {
                    return Err(Iso8601Error::UnexpectedSyntax {
                        position: pos + 2,
                        expected: "'-'",
                    });
                }
                let doy = parse_fixed_u32(bytes, &mut pos, 3, "3-digit day of year")?;
                let (month, day) =
                    month_day_from_ordinal(year, doy).ok_or(Iso8601Error::InvalidDate {
                        position: date_field_pos,
                        reason: "day of year is out of range",
                    })?;
                (year, month, day, true)
            } else if pos == bytes.len() {
                return Err(Iso8601Error::UnexpectedEnd {
                    position: pos,
                    expected: "month or day of year",
                });
            } else if run == 2 && pos + 2 == bytes.len() {
                return Err(Iso8601Error::UnexpectedEnd {
                    position: pos + 2,
                    expected: "'-' and 2-digit day",
                });
            } else {
                let err_pos = if run < 2 {
                    pos + run
                } else if run == 2 {
                    pos + 2
                } else {
                    pos + 3
                };
                return Err(Iso8601Error::UnexpectedSyntax {
                    position: err_pos,
                    expected: "2-digit month ('MM-DD') or 3-digit day of year ('DDD')",
                });
            };

        // Date-time separator.
        match bytes.get(pos) {
            Some(&b'T') => pos += 1,
            Some(&b't') if options.allow_lowercase => pos += 1,
            Some(&b' ') if options.allow_space_separator => pos += 1,
            None => {
                return Err(Iso8601Error::UnexpectedEnd {
                    position: pos,
                    expected: "date-time separator",
                });
            }
            Some(_) => {
                return Err(Iso8601Error::UnexpectedSyntax {
                    position: pos,
                    expected: if options.allow_space_separator {
                        "'T' or space"
                    } else {
                        "'T'"
                    },
                });
            }
        }

        let time_pos = pos;
        let mut hour = parse_fixed_u32(bytes, &mut pos, 2, "2-digit hour")? as u8;
        expect_byte(bytes, &mut pos, b':', "':'")?;
        let minute_pos = pos;
        let mut minute = parse_fixed_u32(bytes, &mut pos, 2, "2-digit minute")? as u8;
        expect_byte(bytes, &mut pos, b':', "':'")?;
        let second_pos = pos;
        let second = parse_fixed_u32(bytes, &mut pos, 2, "2-digit second")? as u8;

        let frac_bytes = if bytes.get(pos) == Some(&b'.') {
            pos += 1;
            let frac_start = pos;
            let frac_len = count_ascii_digits(bytes, pos);
            if frac_len == 0 {
                return Err(if pos == bytes.len() {
                    Iso8601Error::UnexpectedEnd {
                        position: pos,
                        expected: "fractional second digits",
                    }
                } else {
                    Iso8601Error::UnexpectedSyntax {
                        position: pos,
                        expected: "fractional second digit",
                    }
                });
            }
            pos += frac_len;
            &bytes[frac_start..pos]
        } else {
            &[]
        };

        let offset_pos = pos;
        let offset_minutes = if pos == bytes.len() {
            if options.require_utc_designator {
                return Err(Iso8601Error::MissingUtcDesignator { position: pos });
            }
            None
        } else {
            let parsed_offset = match bytes[pos] {
                b'Z' => {
                    pos += 1;
                    0_i16
                }
                b'z' if options.allow_lowercase => {
                    pos += 1;
                    0_i16
                }
                b'+' | b'-' => {
                    let sign = if bytes[pos] == b'+' { 1_i16 } else { -1_i16 };
                    pos += 1;
                    let off_h = parse_fixed_u32(bytes, &mut pos, 2, "2-digit offset hour")?;
                    if bytes.get(pos) == Some(&b':') {
                        pos += 1;
                    }
                    let off_m = parse_fixed_u32(bytes, &mut pos, 2, "2-digit offset minute")?;
                    if off_h > 23 || off_m > 59 {
                        return Err(Iso8601Error::InvalidOffset {
                            position: offset_pos,
                            reason: "offset must be within -23:59..=+23:59",
                        });
                    }
                    sign * (off_h as i16 * 60 + off_m as i16)
                }
                _ => return Err(Iso8601Error::TrailingCharacters { position: pos }),
            };
            if pos != bytes.len() {
                return Err(Iso8601Error::TrailingCharacters { position: pos });
            }
            if scale != TimeScale::Utc {
                return Err(Iso8601Error::OffsetRequiresUtc {
                    position: offset_pos,
                    scale,
                });
            }
            Some(parsed_offset)
        };

        // End-of-day 24:00:00 handling and clock-field bounds.
        let mut jdn = julian_day_number(year, i32::from(month), i32::from(day));
        let was_end_of_day = if hour == 24 {
            if !options.allow_24_hour {
                return Err(Iso8601Error::InvalidTime {
                    position: time_pos,
                    reason: "hour 24 is not allowed by options",
                });
            }
            if minute != 0 || second != 0 || frac_bytes.iter().any(|&b| b != b'0') {
                return Err(Iso8601Error::InvalidTime {
                    position: time_pos,
                    reason: "hour 24 is only valid for 24:00:00",
                });
            }
            jdn += 1;
            hour = 0;
            minute = 0;
            true
        } else {
            if hour > 23 {
                return Err(Iso8601Error::InvalidTime {
                    position: time_pos,
                    reason: "hour must be in 00..=23",
                });
            }
            if minute > 59 {
                return Err(Iso8601Error::InvalidTime {
                    position: minute_pos,
                    reason: "minute must be in 00..=59",
                });
            }
            if second > 60 {
                return Err(Iso8601Error::InvalidTime {
                    position: second_pos,
                    reason: "second must be in 00..=60",
                });
            }
            false
        };

        // Apply UTC offset to (jdn, hour, minute) while keeping the second
        // untouched so local representations of a UTC leap second (e.g.
        // 2017-01-01T01:59:60+02:00) land in UTC 23:59:60.
        if let Some(off) = offset_minutes {
            if off != 0 {
                let total_minutes = i32::from(hour) * 60 + i32::from(minute) - i32::from(off);
                let day_shift = i64::from(total_minutes.div_euclid(1440));
                let rem_minutes = total_minutes.rem_euclid(1440);
                jdn += day_shift;
                hour = (rem_minutes / 60) as u8;
                minute = (rem_minutes % 60) as u8;
            }
        }

        let (norm_y, norm_m, norm_d) = civil_from_jdn_in_range(jdn, 0)?;
        year = norm_y;
        month = norm_m;
        day = norm_d;

        // Validate second against the minute length for this scale and date.
        let minute_end = scale_minute_end_s(scale, year, month, day, hour, minute);
        validate_second_in_minute(second, frac_bytes, minute_end, second_pos)?;

        // Build full-precision split Instant (rounding once to nearest, ties to even).
        let split = build_split_instant(
            scale, jdn, year, month, day, hour, minute, second, frac_bytes, minute_end,
        )?;
        let instant = Instant::from_julian_date(scale, split);

        // Build 18-digit attosecond civil fields (ties to even), carrying cleanly.
        let (civ_y, civ_m, civ_d, civ_h, civ_mi, civ_s, attosecond) =
            civil_fields_with_attoseconds(
                jdn, year, month, day, hour, minute, second, frac_bytes, minute_end,
            )?;

        Ok(Self {
            scale,
            year: civ_y,
            month: civ_m,
            day: civ_d,
            hour: civ_h,
            minute: civ_mi,
            second: civ_s,
            attosecond,
            offset_minutes,
            was_ordinal,
            was_end_of_day,
            instant,
        })
    }

    /// Return the scale-tagged [`Instant`] holding this parsed timestamp at
    /// full split-Julian-date precision.
    #[must_use]
    pub const fn to_instant(&self) -> Instant {
        self.instant
    }

    /// Day of year (`1..=366`) for the normalized civil date.
    #[must_use]
    pub fn day_of_year(&self) -> u16 {
        day_of_year_int(self.year, i32::from(self.month), i32::from(self.day)) as u16
    }

    /// Resolve [`TimeScales`] for this parsed timestamp via
    /// [`TimeScales::from_scale`].
    pub fn to_time_scales(&self) -> Result<TimeScales, CoverageError> {
        let mut year = self.year;
        let mut month = i32::from(self.month);
        let mut day = i32::from(self.day);
        let mut hour = i32::from(self.hour);
        let mut minute = i32::from(self.minute);
        let mut second_f64 = ExactSeconds::from_decimal(
            i128::from(self.second) * i128::from(ATTOSECONDS_PER_SECOND)
                + i128::from(self.attosecond),
            18,
        )
        .to_f64();
        let minute_end = scale_minute_end_s(
            self.scale,
            self.year,
            self.month,
            self.day,
            self.hour,
            self.minute,
        );
        if second_f64 >= minute_end {
            second_f64 = 0.0;
            minute += 1;
            if minute >= 60 {
                minute = 0;
                hour += 1;
                if hour >= 24 {
                    hour = 0;
                    let next_jdn = julian_day_number(year, month, day) + 1;
                    let (ny, nm, nd) = civil_from_julian_day_number(next_jdn);
                    year = ny as i32;
                    month = nm as i32;
                    day = nd as i32;
                }
            }
        }
        TimeScales::from_scale(self.scale, year, month, day, hour, minute, second_f64)
    }
}

impl Instant {
    /// Parse a complete ISO 8601 / RFC 3339 timestamp string into a
    /// scale-tagged [`Instant`].
    ///
    /// Calendar (`YYYY-MM-DD`) and ordinal (`YYYY-DDD`) dates, `'T'` or space
    /// separators, arbitrary-length fractional seconds, end-of-day `24:00:00`,
    /// UTC leap seconds (and pre-1972 boundaries), and `Z`/`±hh:mm`/`±hhmm`
    /// UTC offsets are supported. An offset is accepted only when
    /// `scale == TimeScale::Utc`.
    ///
    /// # Example
    ///
    /// ```
    /// use sidereon_core::astro::time::{Instant, Iso8601Options, TimeScale};
    ///
    /// let utc = Instant::parse_iso8601(
    ///     "2016-12-31T23:59:60.5Z",
    ///     TimeScale::Utc,
    ///     Iso8601Options::default(),
    /// )
    /// .unwrap();
    /// assert_eq!(utc.to_iso8601(3).unwrap(), "2016-12-31T23:59:60.500Z");
    ///
    /// let tai = Instant::parse_iso8601(
    ///     "2026-06-17 12:34:56.123456789",
    ///     TimeScale::Tai,
    ///     Iso8601Options::default(),
    /// )
    /// .unwrap();
    /// assert_eq!(tai.to_iso8601(9).unwrap(), "2026-06-17T12:34:56.123456789");
    /// ```
    pub fn parse_iso8601(
        text: &str,
        scale: TimeScale,
        options: Iso8601Options,
    ) -> Result<Self, Iso8601Error> {
        Iso8601DateTime::parse(text, scale, options).map(|dt| dt.to_instant())
    }

    /// Format this instant as calendar ISO 8601 (`YYYY-MM-DDThh:mm:ss[.fff][Z]`)
    /// with `fractional_digits` digits after the decimal point (`0..=18`).
    ///
    /// A `'Z'` suffix is appended only when `self.scale == TimeScale::Utc`.
    /// Rounding carries cleanly through `59.999...`, leap seconds, end of day,
    /// month, and year.
    ///
    /// # Example
    ///
    /// ```
    /// use sidereon_core::astro::time::{Instant, Iso8601Options, TimeScale};
    ///
    /// let before_leap = Instant::parse_iso8601(
    ///     "2016-12-31T23:59:59.9999Z",
    ///     TimeScale::Utc,
    ///     Iso8601Options::default(),
    /// )
    /// .unwrap();
    /// assert_eq!(before_leap.to_iso8601(3).unwrap(), "2016-12-31T23:59:60.000Z");
    /// ```
    pub fn to_iso8601(&self, fractional_digits: u8) -> Result<String, Iso8601Error> {
        self.to_iso8601_with_options(Iso8601FormatOptions::fixed(fractional_digits))
    }

    /// Format this instant using the shortest decimal representation that
    /// parses back to the exact same [`Instant`] split bits (or exact
    /// nanosecond for [`InstantRepr::Nanos`](super::model::InstantRepr::Nanos)).
    ///
    /// A `'Z'` suffix is appended only for [`TimeScale::Utc`]. The text of
    /// a `:60` label in an SP3 or RINEX clock epoch parses back to the label in
    /// the form of the parser, whose bits differ.
    ///
    /// # Example
    ///
    /// ```
    /// use sidereon_core::astro::time::{Instant, Iso8601Options, TimeScale};
    ///
    /// let instant = Instant::parse_iso8601(
    ///     "2026-06-17T23:59:59.12345678901",
    ///     TimeScale::Gpst,
    ///     Iso8601Options::default(),
    /// )
    /// .unwrap();
    /// let text = instant.to_iso8601_full_precision().unwrap();
    /// let back = Instant::parse_iso8601(&text, TimeScale::Gpst, Iso8601Options::default()).unwrap();
    /// assert_eq!(back, instant);
    /// ```
    pub fn to_iso8601_full_precision(&self) -> Result<String, Iso8601Error> {
        self.to_iso8601_with_options(Iso8601FormatOptions::full())
    }

    /// Format this instant as ISO 8601 / RFC 3339 with explicit layout,
    /// separator, precision, and UTC suffix options.
    ///
    /// Non-UTC scales never receive a `'Z'` suffix.
    pub fn to_iso8601_with_options(
        &self,
        options: Iso8601FormatOptions,
    ) -> Result<String, Iso8601Error> {
        if let Iso8601Precision::Fixed(digits) = options.precision {
            if digits > ISO8601_MAX_FIXED_FRACTIONAL_DIGITS {
                return Err(Iso8601Error::InvalidPrecision {
                    digits,
                    max: ISO8601_MAX_FIXED_FRACTIONAL_DIGITS,
                });
            }
        }
        format_instant(*self, options)
    }
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

fn count_ascii_digits(bytes: &[u8], start: usize) -> usize {
    bytes[start..]
        .iter()
        .take_while(|b| b.is_ascii_digit())
        .count()
}

fn expect_byte(
    bytes: &[u8],
    pos: &mut usize,
    expected_byte: u8,
    expected_name: &'static str,
) -> Result<(), Iso8601Error> {
    match bytes.get(*pos) {
        Some(&b) if b == expected_byte => {
            *pos += 1;
            Ok(())
        }
        None => Err(Iso8601Error::UnexpectedEnd {
            position: *pos,
            expected: expected_name,
        }),
        Some(_) => Err(Iso8601Error::UnexpectedSyntax {
            position: *pos,
            expected: expected_name,
        }),
    }
}

fn parse_fixed_u32(
    bytes: &[u8],
    pos: &mut usize,
    width: usize,
    expected: &'static str,
) -> Result<u32, Iso8601Error> {
    let mut value = 0_u32;
    for _ in 0..width {
        match bytes.get(*pos) {
            Some(&b) if b.is_ascii_digit() => {
                value = value * 10 + u32::from(b - b'0');
                *pos += 1;
            }
            None => {
                return Err(Iso8601Error::UnexpectedEnd {
                    position: *pos,
                    expected,
                });
            }
            Some(_) => {
                return Err(Iso8601Error::UnexpectedSyntax {
                    position: *pos,
                    expected,
                });
            }
        }
    }
    Ok(value)
}

fn month_day_from_ordinal(year: i32, day_of_year: u32) -> Option<(u8, u8)> {
    let max_days = if is_leap_year(i64::from(year)) {
        366
    } else {
        365
    };
    if !(1..=max_days).contains(&day_of_year) {
        return None;
    }
    let mut rem = i64::from(day_of_year);
    for month in 1..=12_i64 {
        let dim = days_in_month(i64::from(year), month);
        if rem <= dim {
            return Some((month as u8, rem as u8));
        }
        rem -= dim;
    }
    None
}

fn min_jdn() -> i64 {
    julian_day_number(MIN_YEAR, 1, 1)
}

fn max_jdn() -> i64 {
    julian_day_number(MAX_YEAR, 12, 31)
}

fn civil_from_jdn_in_range(jdn: i64, position: usize) -> Result<(i32, u8, u8), Iso8601Error> {
    if jdn < min_jdn() || jdn > max_jdn() {
        return Err(Iso8601Error::InvalidDate {
            position,
            reason: "date falls outside proleptic Gregorian years 0000..=9999",
        });
    }
    let (year, month, day) = civil_from_julian_day_number(jdn);
    Ok((year as i32, month as u8, day as u8))
}

/// Minute end in seconds for `(scale, year, month, day, hour, minute)`.
pub(crate) fn scale_minute_end_s(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
) -> f64 {
    match scale {
        TimeScale::Utc => utc_minute_end_s(
            year,
            i32::from(month),
            i32::from(day),
            i32::from(hour),
            i32::from(minute),
        ),
        TimeScale::Glonasst => {
            if hour != 2 || minute != 59 {
                return 60.0;
            }
            let prev_jdn = julian_day_number(year, i32::from(month), i32::from(day)) - 1;
            let (py, pm, pd) = civil_from_julian_day_number(prev_jdn);
            utc_minute_end_s(py as i32, pm as i32, pd as i32, 23, 59)
        }
        _ => 60.0,
    }
}

/// Bound a fractional-digit slice to at most `max_digits` plus a sticky `'1'`
/// when any trimmed nonzero digit lies past `max_digits`.
///
/// Every binary64 midpoint scaled by 86400 terminates at or before decimal
/// place 63 when `whole >= 1`, and at or before decimal place 1068 when
/// `whole == 0`; at `[60, 61)` every binary64 midpoint terminates by place 48.
/// Keeping `max_digits` plus a sticky digit therefore yields the exact same
/// single-rounded binary64 for fractions of any length.
fn exact_seconds_bounded(whole: u64, frac_bytes: &[u8], max_digits: usize) -> ExactSeconds {
    let trimmed_len = frac_bytes
        .iter()
        .rposition(|&b| b != b'0')
        .map_or(0, |idx| idx + 1);
    let trimmed = &frac_bytes[..trimmed_len];
    if trimmed.len() <= max_digits {
        return ExactSeconds::from_unsigned_decimal_digits(whole, trimmed);
    }
    let mut buf = Vec::with_capacity(max_digits + 1);
    buf.extend_from_slice(&trimmed[..max_digits]);
    buf.push(b'1');
    ExactSeconds::from_unsigned_decimal_digits(whole, &buf)
}

fn validate_second_in_minute(
    second: u8,
    frac_bytes: &[u8],
    minute_end: f64,
    second_pos: usize,
) -> Result<(), Iso8601Error> {
    if minute_end == 60.0 {
        if second >= 60 {
            return Err(Iso8601Error::InvalidTime {
                position: second_pos,
                reason: "leap second 60 is not defined for this date and time scale",
            });
        }
        return Ok(());
    }
    if minute_end == 61.0 {
        if second > 60 {
            return Err(Iso8601Error::InvalidTime {
                position: second_pos,
                reason: "second must be below 61",
            });
        }
        return Ok(());
    }
    // Pre-1972 fractional day-end step (e.g. 59.95, 59.9, 60.005, 60.1, 60.107758...).
    // Compare the exact decimal input against minute_end's shortest decimal so
    // valid timestamps strictly below the boundary are accepted and carried
    // cleanly by split and attosecond rounding.
    if decimal_is_at_least_f64_shortest(second, frac_bytes, minute_end) {
        return Err(Iso8601Error::InvalidTime {
            position: second_pos,
            reason: "second is at or past the end of this UTC minute",
        });
    }
    Ok(())
}

/// Exact comparison of a non-negative decimal `second.frac_bytes` against the
/// shortest decimal representation of a finite `limit` (exact for all pre-1972
/// UTC minute boundaries such as 59.9, 59.95, 60.005, 60.1).
fn decimal_is_at_least_f64_shortest(second: u8, frac_bytes: &[u8], limit: f64) -> bool {
    let text = format!("{limit}");
    let (int_str, frac_str) = text.split_once('.').unwrap_or((text.as_str(), ""));
    let Ok(limit_whole) = int_str.parse::<u8>() else {
        return f64::from(second) >= limit;
    };
    match second.cmp(&limit_whole) {
        Ordering::Less => return false,
        Ordering::Greater => return true,
        Ordering::Equal => {}
    }
    let limit_frac = frac_str.as_bytes();
    let max_len = frac_bytes.len().max(limit_frac.len());
    for i in 0..max_len {
        let a = frac_bytes.get(i).copied().unwrap_or(b'0');
        let b = limit_frac.get(i).copied().unwrap_or(b'0');
        match a.cmp(&b) {
            Ordering::Less => return false,
            Ordering::Greater => return true,
            Ordering::Equal => {}
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn build_split_instant(
    scale: TimeScale,
    jdn: i64,
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    frac_bytes: &[u8],
    minute_end: f64,
) -> Result<JulianDateSplit, Iso8601Error> {
    let day_jd = jdn as f64 - 0.5;
    if second == 60 {
        let rounded_s = exact_seconds_bounded(60, frac_bytes, 50).to_f64();
        if rounded_s >= minute_end {
            return carry_past_leap_minute(scale, jdn, day_jd);
        }
        return split_civil_label(
            ValidCivil {
                year: i64::from(year),
                month: u32::from(month),
                day: u32::from(day),
                hour: u32::from(hour),
                minute: u32::from(minute),
                second: rounded_s,
            },
            scale,
        )
        .map_err(|_| Iso8601Error::InvalidTime {
            position: 0,
            reason: "leap second could not be encoded",
        });
    }

    let whole_sec_of_day = u64::from(hour) * 3_600 + u64::from(minute) * 60 + u64::from(second);
    let max_digits = if whole_sec_of_day == 0 { 1070 } else { 65 };
    let fraction = exact_seconds_bounded(whole_sec_of_day, frac_bytes, max_digits)
        .div_to_f64(SECONDS_PER_DAY_I64 as u64);

    if scale == TimeScale::Utc && hour == 23 && minute == 59 {
        if minute_end > 60.0 && fraction >= 1.0 {
            return before_leap_second(day_jd, 1.0, second, frac_bytes);
        }
        if minute_end < 60.0 && fraction_reaches_minute_end(fraction, 86_340, minute_end) {
            return carry_to_next_day_midnight(jdn, day_jd);
        }
    } else if scale == TimeScale::Glonasst && hour == 2 && minute == 59 {
        if minute_end > 60.0 && fraction >= 0.125 {
            return before_leap_second(day_jd, 0.125, second, frac_bytes);
        }
        if minute_end < 60.0 && fraction_reaches_minute_end(fraction, 10_740, minute_end) {
            return Ok(JulianDateSplit {
                jd_whole: day_jd,
                fraction: 0.125,
            });
        }
    }

    if fraction >= 1.0 {
        return carry_to_next_day_midnight(jdn, day_jd);
    }

    Ok(JulianDateSplit {
        jd_whole: day_jd,
        fraction,
    })
}

/// A second below 60 whose nearest day fraction is that of the inserted second
/// `boundary` days after `day_jd`. The text states which of the two it is, so it
/// stays before the insertion, at the latest `f64` second there.
fn before_leap_second(
    day_jd: f64,
    boundary: f64,
    second: u8,
    frac_bytes: &[u8],
) -> Result<JulianDateSplit, Iso8601Error> {
    let second = exact_seconds_bounded(u64::from(second), frac_bytes, 65)
        .to_f64()
        .min(60.0_f64.next_down());
    split_before_boundary(day_jd, boundary, boundary, second).map_err(|_| {
        Iso8601Error::InvalidTime {
            position: 0,
            reason: "second before the leap second could not be encoded",
        }
    })
}

fn carry_past_leap_minute(
    scale: TimeScale,
    jdn: i64,
    day_jd: f64,
) -> Result<JulianDateSplit, Iso8601Error> {
    if scale == TimeScale::Glonasst {
        Ok(JulianDateSplit {
            jd_whole: day_jd,
            fraction: 0.125,
        })
    } else {
        carry_to_next_day_midnight(jdn, day_jd)
    }
}

fn carry_to_next_day_midnight(jdn: i64, day_jd: f64) -> Result<JulianDateSplit, Iso8601Error> {
    if jdn + 1 > max_jdn() {
        return Err(Iso8601Error::InvalidDate {
            position: 0,
            reason: "rounding carry exceeds year 9999",
        });
    }
    Ok(JulianDateSplit {
        jd_whole: day_jd + 1.0,
        fraction: 0.0,
    })
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn civil_fields_with_attoseconds(
    mut jdn: i64,
    year: i32,
    month: u8,
    day: u8,
    mut hour: u8,
    mut minute: u8,
    mut second: u8,
    frac_bytes: &[u8],
    minute_end: f64,
) -> Result<(i32, u8, u8, u8, u8, u8, u64), Iso8601Error> {
    let mut atto = 0_u64;
    for i in 0..18 {
        atto *= 10;
        if let Some(&b) = frac_bytes.get(i) {
            atto += u64::from(b - b'0');
        }
    }
    if let Some(&next) = frac_bytes.get(18) {
        let d = next - b'0';
        let has_tail = frac_bytes[19..].iter().any(|&b| b != b'0');
        let round_up = d > 5 || (d == 5 && (has_tail || atto % 2 == 1));
        if round_up {
            atto += 1;
        }
    }
    if atto == ATTOSECONDS_PER_SECOND {
        atto = 0;
        second += 1;
    }

    // Check minute carry (respecting leap seconds and pre-1972 boundaries).
    let carried_past_minute = if minute_end == 60.0 {
        second >= 60
    } else if minute_end == 61.0 {
        second >= 61
    } else {
        let frac = format!("{atto:018}");
        decimal_is_at_least_f64_shortest(second, frac.as_bytes(), minute_end)
    };

    if carried_past_minute {
        second = 0;
        atto = 0;
        minute += 1;
        if minute >= 60 {
            minute = 0;
            hour += 1;
            if hour >= 24 {
                hour = 0;
                jdn += 1;
            }
        }
        let (y, m, d) = civil_from_jdn_in_range(jdn, 0)?;
        return Ok((y, m, d, hour, minute, second, atto));
    }
    Ok((year, month, day, hour, minute, second, atto))
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

fn format_instant(instant: Instant, options: Iso8601FormatOptions) -> Result<String, Iso8601Error> {
    match instant.stated() {
        StatedEpoch::Nanos(nanos) => format_nanos_instant(instant.scale, nanos, options),
        StatedEpoch::Split(split) => format_split_instant(instant.scale, split, options),
        StatedEpoch::LeapSecond(label) => format_leap_label(instant.scale, label, options),
    }
}

fn format_nanos_instant(
    scale: TimeScale,
    nanos: i128,
    options: Iso8601FormatOptions,
) -> Result<String, Iso8601Error> {
    let whole_s = nanos.div_euclid(NANOS_PER_SECOND);
    let sub_ns = nanos.rem_euclid(NANOS_PER_SECOND) as u64;
    let shifted_s = whole_s + i128::from(J2000_NOON_OFFSET_S);
    let days_from_j2000 = shifted_s.div_euclid(i128::from(SECONDS_PER_DAY_I64));
    let sec_of_day = shifted_s.rem_euclid(i128::from(SECONDS_PER_DAY_I64)) as u32;
    let jdn_i128 = i128::from(J2000_JULIAN_DAY_NUMBER) + days_from_j2000;
    if jdn_i128 < i128::from(min_jdn()) || jdn_i128 > i128::from(max_jdn()) {
        return Err(Iso8601Error::UnformattableInstant {
            reason: "instant falls outside proleptic Gregorian years 0000..=9999",
        });
    }
    let jdn = jdn_i128 as i64;
    let (year, month, day) = civil_from_julian_day_number(jdn);
    let (year, month, day) = (year as i32, month as u8, day as u8);
    let hour = (sec_of_day / 3_600) as u8;
    let minute = ((sec_of_day % 3_600) / 60) as u8;
    let second = (sec_of_day % 60) as u8;

    let minute_end = scale_minute_end_s(scale, year, month, day, hour, minute);
    if minute_end < 60.0 {
        let frac = format!("{sub_ns:09}");
        if decimal_is_at_least_f64_shortest(second, frac.as_bytes(), minute_end) {
            return Err(Iso8601Error::UnformattableInstant {
                reason: "instant falls in a skipped pre-1972 UTC interval",
            });
        }
    }

    match options.precision {
        Iso8601Precision::Full => {
            let frac = format_trimmed_u64(sub_ns, 9);
            Ok(assemble_iso8601(
                scale, year, month, day, hour, minute, second, &frac, options,
            ))
        }
        Iso8601Precision::Fixed(digits) => {
            let (sec_rounded, frac_str) = if digits >= 9 {
                let mut frac = format!("{sub_ns:09}");
                for _ in 9..digits {
                    frac.push('0');
                }
                (u32::from(second), frac)
            } else {
                let scale_down = 10_u64.pow(u32::from(9 - digits));
                let rounded = (sub_ns + scale_down / 2) / scale_down;
                let max_frac = 10_u64.pow(u32::from(digits));
                if rounded >= max_frac {
                    (u32::from(second) + 1, "0".repeat(usize::from(digits)))
                } else if digits == 0 {
                    (u32::from(second), String::new())
                } else {
                    (
                        u32::from(second),
                        format!("{rounded:0width$}", width = usize::from(digits)),
                    )
                }
            };
            finish_fixed_format(
                scale,
                jdn,
                year,
                month,
                day,
                hour,
                minute,
                sec_rounded,
                &frac_str,
                minute_end,
                options,
            )
        }
    }
}

/// A stored UTC or GLONASST leap-second label.
fn format_leap_label(
    scale: TimeScale,
    label: LeapSecond,
    options: Iso8601FormatOptions,
) -> Result<String, Iso8601Error> {
    let (jdn, hour) = if scale == TimeScale::Glonasst {
        (label.utc_day_number() + 1, 2_u8)
    } else {
        (label.utc_day_number(), 23_u8)
    };
    let minute = 59_u8;
    let (year, month, day) =
        civil_from_jdn_in_range(jdn, 0).map_err(|_| Iso8601Error::UnformattableInstant {
            reason: "instant falls outside proleptic Gregorian years 0000..=9999",
        })?;
    let minute_end = scale_minute_end_s(scale, year, month, day, hour, minute);
    format_leap_second(
        scale,
        jdn,
        year,
        month,
        day,
        hour,
        minute,
        label.second,
        minute_end,
        options,
    )
}

fn format_split_instant(
    scale: TimeScale,
    split: JulianDateSplit,
    options: Iso8601FormatOptions,
) -> Result<String, Iso8601Error> {
    if !(split.jd_whole.is_finite() && split.fraction.is_finite()) {
        return Err(Iso8601Error::UnformattableInstant {
            reason: "Julian date split contains non-finite value",
        });
    }

    // Coarse range guard before exact rational arithmetic so huge floats in
    // untrusted inputs never allocate large integers.
    let approx_jd = split.jd_whole + split.fraction;
    if !approx_jd.is_finite()
        || approx_jd < min_jdn() as f64 - 2.0
        || approx_jd > max_jdn() as f64 + 2.0
    {
        return Err(Iso8601Error::UnformattableInstant {
            reason: "instant falls outside proleptic Gregorian years 0000..=9999",
        });
    }

    // Fast canonical path: exact *.5 civil-midnight anchor with fraction in [0, 1).
    let midnight_shift = split.jd_whole + 0.5;
    let is_canonical = split.jd_whole.fract() == 0.5
        && midnight_shift.fract() == 0.0
        && midnight_shift - 0.5 == split.jd_whole
        && (0.0..1.0).contains(&split.fraction)
        && midnight_shift >= min_jdn() as f64
        && midnight_shift <= max_jdn() as f64;

    let (jdn, exact_sec_of_day, canonical_fraction) = if is_canonical {
        let jdn = midnight_shift as i64;
        let sec_rat =
            f64_to_rational(split.fraction) * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
        (jdn, sec_rat, Some(split.fraction))
    } else {
        // General split: compute exact JD + 0.5, floor to civil JDN, and keep
        // the exact within-day fraction in [0, 1).
        let exact_jd_midnight = f64_to_rational(split.jd_whole)
            + f64_to_rational(split.fraction)
            + BigRational::new(1.into(), 2.into());
        let floored = exact_jd_midnight.floor();
        let jdn = floored
            .to_integer()
            .to_i64()
            .ok_or(Iso8601Error::UnformattableInstant {
                reason: "instant falls outside proleptic Gregorian years 0000..=9999",
            })?;
        if jdn < min_jdn() || jdn > max_jdn() {
            return Err(Iso8601Error::UnformattableInstant {
                reason: "instant falls outside proleptic Gregorian years 0000..=9999",
            });
        }
        let rem_days = exact_jd_midnight - floored;
        let sec_rat = rem_days * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
        (jdn, sec_rat, None)
    };

    let (year, month, day) = civil_from_julian_day_number(jdn);
    let (year, month, day) = (year as i32, month as u8, day as u8);

    // Check if the instant falls in a pre-1972 skipped UTC / GLONASST interval.
    let (skipped_start_s, skipped_end_s) = skipped_day_window_s(scale, year, month, day);
    if let Some((start_s, end_s)) = skipped_start_s.as_ref().zip(skipped_end_s.as_ref()) {
        if &exact_sec_of_day >= start_s && &exact_sec_of_day < end_s {
            return Err(Iso8601Error::UnformattableInstant {
                reason: "instant falls in a skipped pre-1972 UTC interval",
            });
        }
    }

    match options.precision {
        Iso8601Precision::Full => {
            if exact_sec_of_day.is_zero() {
                return Ok(assemble_iso8601(
                    scale, year, month, day, 0, 0, 0, "", options,
                ));
            }
            // Obtain the target canonical f64 fraction in [0, 1) that
            // parse_iso8601 will reconstruct.
            let target_frac = if let Some(f) = canonical_fraction {
                f
            } else {
                let f = rational_to_f64_nearest(
                    &(&exact_sec_of_day / BigRational::from_integer(SECONDS_PER_DAY_I64.into())),
                );
                if f >= 1.0 {
                    // Rounded up to next midnight (or UTC leap second).
                    let minute_end = scale_minute_end_s(scale, year, month, day, 23, 59);
                    if scale == TimeScale::Utc && minute_end > 60.0 {
                        return Ok(assemble_iso8601(
                            scale, year, month, day, 23, 59, 60, "", options,
                        ));
                    }
                    let (ny, nm, nd) = civil_from_jdn_in_range(jdn + 1, 0).map_err(|_| {
                        Iso8601Error::UnformattableInstant {
                            reason: "rounding carry exceeds year 9999",
                        }
                    })?;
                    return Ok(assemble_iso8601(scale, ny, nm, nd, 0, 0, 0, "", options));
                }
                if f == 0.0 {
                    return Ok(assemble_iso8601(
                        scale, year, month, day, 0, 0, 0, "", options,
                    ));
                }
                if scale == TimeScale::Glonasst
                    && f == 0.125
                    && exact_sec_of_day < BigRational::from_integer(10_800.into())
                {
                    let glonass_minute_end = scale_minute_end_s(scale, year, month, day, 2, 59);
                    if glonass_minute_end > 60.0 {
                        return Ok(assemble_iso8601(
                            scale, year, month, day, 2, 59, 60, "", options,
                        ));
                    }
                }
                if let Some((start_s, end_s)) = skipped_start_s.as_ref().zip(skipped_end_s.as_ref())
                {
                    let f_sec =
                        f64_to_rational(f) * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
                    if f_sec >= *start_s && f_sec < *end_s {
                        if scale == TimeScale::Glonasst {
                            return Ok(assemble_iso8601(
                                scale, year, month, day, 3, 0, 0, "", options,
                            ));
                        }
                        let (ny, nm, nd) = civil_from_jdn_in_range(jdn + 1, 0).map_err(|_| {
                            Iso8601Error::UnformattableInstant {
                                reason: "rounding carry exceeds year 9999",
                            }
                        })?;
                        return Ok(assemble_iso8601(scale, ny, nm, nd, 0, 0, 0, "", options));
                    }
                }
                f
            };

            let upper_limit_s = upper_valid_sec_of_day(scale, year, month, day, target_frac);
            let (sec_of_day_int, frac_str) =
                shortest_decimal_for_day_fraction(target_frac, &upper_limit_s);
            let hour = (sec_of_day_int / 3_600) as u8;
            let minute = ((sec_of_day_int % 3_600) / 60) as u8;
            let second = (sec_of_day_int % 60) as u8;
            Ok(assemble_iso8601(
                scale, year, month, day, hour, minute, second, &frac_str, options,
            ))
        }
        Iso8601Precision::Fixed(digits) => {
            // If this canonical fraction is the exact split reading of an
            // 11-digit civil decimal and digits <= 11, round that exact
            // decimal half-up so exact labels like 00:00:00.5 round cleanly
            // to 00:00:01 (matching ERFA d2dtf) rather than drifting by 1e-17 s.
            let (total_whole_s, frac_digits) = if digits <= ISO8601_GUARANTEED_FRACTIONAL_DIGITS {
                if let Some(ticks_11) = canonical_fraction.and_then(exact_11_digit_day_ticks) {
                    round_ticks_11_half_up(ticks_11, digits)
                } else {
                    round_rational_half_up(&exact_sec_of_day, digits)
                }
            } else {
                round_rational_half_up(&exact_sec_of_day, digits)
            };

            if total_whole_s >= SECONDS_PER_DAY_I64 as u64 {
                // Carried out of 23:59:59.999...; check UTC leap second first!
                let minute_end = scale_minute_end_s(scale, year, month, day, 23, 59);
                if scale == TimeScale::Utc && minute_end > 60.0 {
                    let frac_str = format_digits_u64(0, digits);
                    return Ok(assemble_iso8601(
                        scale, year, month, day, 23, 59, 60, &frac_str, options,
                    ));
                }
                let (ny, nm, nd) = civil_from_jdn_in_range(jdn + 1, 0).map_err(|_| {
                    Iso8601Error::UnformattableInstant {
                        reason: "rounding carry exceeds year 9999",
                    }
                })?;
                let frac_str = format_digits_u64(0, digits);
                return Ok(assemble_iso8601(
                    scale, ny, nm, nd, 0, 0, 0, &frac_str, options,
                ));
            }

            let hour = (total_whole_s / 3_600) as u8;
            let minute = ((total_whole_s % 3_600) / 60) as u8;
            let second = (total_whole_s % 60) as u32;
            let frac_str = format_digits_u64(frac_digits, digits);

            // Check GLONASST 02:59 -> 02:59:60 leap carry when 02:59:59.999...
            // rounded into 03:00:00!
            if scale == TimeScale::Glonasst
                && hour == 3
                && minute == 0
                && second == 0
                && frac_digits == 0
            {
                let glonass_minute_end = scale_minute_end_s(scale, year, month, day, 2, 59);
                if glonass_minute_end > 60.0
                    && exact_sec_of_day < BigRational::from_integer(10_800.into())
                {
                    return Ok(assemble_iso8601(
                        scale, year, month, day, 2, 59, 60, &frac_str, options,
                    ));
                }
            }

            let minute_end = scale_minute_end_s(scale, year, month, day, hour, minute);
            finish_fixed_format(
                scale, jdn, year, month, day, hour, minute, second, &frac_str, minute_end, options,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn format_leap_second(
    scale: TimeScale,
    jdn: i64,
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    leap_second: f64,
    minute_end: f64,
    options: Iso8601FormatOptions,
) -> Result<String, Iso8601Error> {
    match options.precision {
        Iso8601Precision::Full => {
            if leap_second == 60.0 {
                return Ok(assemble_iso8601(
                    scale, year, month, day, hour, minute, 60, "", options,
                ));
            }
            let frac_str = shortest_decimal_for_leap_second(leap_second, minute_end);
            Ok(assemble_iso8601(
                scale, year, month, day, hour, minute, 60, &frac_str, options,
            ))
        }
        Iso8601Precision::Fixed(digits) => {
            // Use the shortest decimal representation of leap_second (e.g.
            // 60.5 -> exact 60.5, 60.004 -> exact 60.004) so ties round cleanly.
            let sub_rat =
                shortest_decimal_rational(leap_second) - BigRational::from_integer(60.into());
            let sub_rat = if sub_rat.is_negative() {
                BigRational::zero()
            } else {
                sub_rat
            };
            let (whole_extra, frac_digits) = round_rational_half_up(&sub_rat, digits);
            let rounded_sec = 60_u32 + whole_extra as u32;
            let frac_str = format_digits_u64(frac_digits, digits);
            finish_fixed_format(
                scale,
                jdn,
                year,
                month,
                day,
                hour,
                minute,
                rounded_sec,
                &frac_str,
                minute_end,
                options,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_fixed_format(
    scale: TimeScale,
    mut jdn: i64,
    mut year: i32,
    mut month: u8,
    mut day: u8,
    mut hour: u8,
    mut minute: u8,
    mut second: u32,
    frac_str: &str,
    minute_end: f64,
    options: Iso8601FormatOptions,
) -> Result<String, Iso8601Error> {
    let digits = match options.precision {
        Iso8601Precision::Fixed(d) => d,
        Iso8601Precision::Full => 0,
    };
    let exceeds_minute = if minute_end == 60.0 {
        second >= 60
    } else if minute_end == 61.0 {
        second >= 61
    } else {
        match u8::try_from(second) {
            Ok(s) => decimal_is_at_least_f64_shortest(s, frac_str.as_bytes(), minute_end),
            Err(_) => true,
        }
    };

    let final_frac;
    let frac_slice = if exceeds_minute {
        second = 0;
        final_frac = format_digits_u64(0, digits);
        minute += 1;
        if minute >= 60 {
            minute = 0;
            hour += 1;
            if hour >= 24 {
                hour = 0;
                jdn += 1;
                let (ny, nm, nd) = civil_from_jdn_in_range(jdn, 0).map_err(|_| {
                    Iso8601Error::UnformattableInstant {
                        reason: "rounding carry exceeds year 9999",
                    }
                })?;
                year = ny;
                month = nm;
                day = nd;
            }
        }
        final_frac.as_str()
    } else {
        frac_str
    };

    Ok(assemble_iso8601(
        scale,
        year,
        month,
        day,
        hour,
        minute,
        second as u8,
        frac_slice,
        options,
    ))
}

#[allow(clippy::too_many_arguments)]
fn assemble_iso8601(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    frac: &str,
    options: Iso8601FormatOptions,
) -> String {
    let mut out = String::with_capacity(32 + frac.len());
    match options.date_format {
        Iso8601DateFormat::Calendar => {
            let _ = write!(out, "{year:04}-{month:02}-{day:02}");
        }
        Iso8601DateFormat::Ordinal => {
            let doy = day_of_year_int(year, i32::from(month), i32::from(day));
            let _ = write!(out, "{year:04}-{doy:03}");
        }
    }
    match options.separator {
        Iso8601Separator::T => out.push('T'),
        Iso8601Separator::Space => out.push(' '),
    }
    let _ = write!(out, "{hour:02}:{minute:02}:{second:02}");
    if !frac.is_empty() {
        out.push('.');
        out.push_str(frac);
    }
    if scale == TimeScale::Utc && options.utc_suffix == Iso8601UtcSuffix::Auto {
        out.push('Z');
    }
    out
}

fn format_digits_u64(value: u64, digits: u8) -> String {
    if digits == 0 {
        String::new()
    } else {
        format!("{value:0width$}", width = usize::from(digits))
    }
}

fn format_trimmed_u64(value: u64, width: usize) -> String {
    if value == 0 {
        return String::new();
    }
    let s = format!("{value:0width$}");
    s.trim_end_matches('0').to_string()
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

fn round_ticks_11_half_up(ticks_11: i64, digits: u8) -> (u64, u64) {
    let shift = u32::from(ISO8601_GUARANTEED_FRACTIONAL_DIGITS - digits);
    let divisor = 10_u64.pow(shift);
    let rounded = (ticks_11 as u64 + divisor / 2) / divisor;
    let frac_mod = 10_u64.pow(u32::from(digits));
    (rounded / frac_mod, rounded % frac_mod)
}

fn round_rational_half_up(value: &BigRational, digits: u8) -> (u64, u64) {
    let scale = BigUint::from(10_u32).pow(u32::from(digits));
    let scale_int = num_bigint::BigInt::from(scale);
    let scaled = value * BigRational::from_integer(scale_int.clone());
    let half = BigRational::new(1.into(), 2.into());
    let rounded = (scaled + half).floor().to_integer();
    let total_units = rounded.to_u128().unwrap_or(0);
    let frac_mod = 10_u128.pow(u32::from(digits));
    (
        (total_units / frac_mod) as u64,
        (total_units % frac_mod) as u64,
    )
}

/// Returns the skipped `(start_sec_of_day, end_sec_of_day)` window on a
/// pre-1972 UTC or GLONASST day that had a negative TAI-UTC step, or `(None, None)`.
pub(crate) fn skipped_day_window_s(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
) -> (Option<BigRational>, Option<BigRational>) {
    match scale {
        TimeScale::Utc => {
            let end = scale_minute_end_s(scale, year, month, day, 23, 59);
            if end < 60.0 {
                let start_s =
                    BigRational::from_integer(86_340.into()) + shortest_decimal_rational(end);
                let end_s = BigRational::from_integer(SECONDS_PER_DAY_I64.into());
                (Some(start_s), Some(end_s))
            } else {
                (None, None)
            }
        }
        TimeScale::Glonasst => {
            let end = scale_minute_end_s(scale, year, month, day, 2, 59);
            if end < 60.0 {
                let start_s =
                    BigRational::from_integer(10_740.into()) + shortest_decimal_rational(end);
                let end_s = BigRational::from_integer(10_800.into());
                (Some(start_s), Some(end_s))
            } else {
                (None, None)
            }
        }
        _ => (None, None),
    }
}

/// Strict upper bound in seconds-of-day so the shortest-decimal search never
/// picks `86400` or crosses into a pre-1972 skipped UTC / GLONASST interval.
fn upper_valid_sec_of_day(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
    fraction: f64,
) -> BigRational {
    let mut upper = BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    let two = BigRational::from_integer(2.into());
    if scale == TimeScale::Utc {
        let end = scale_minute_end_s(scale, year, month, day, 23, 59);
        if end < 60.0 {
            let safe_end = (f64_to_rational(end) + f64_to_rational(end.next_down())) / &two;
            let cand = BigRational::from_integer(86_340.into()) + safe_end;
            let raw_end = BigRational::from_integer(86_340.into()) + shortest_decimal_rational(end);
            if f64_to_rational(fraction) * BigRational::from_integer(SECONDS_PER_DAY_I64.into())
                < raw_end
            {
                upper = cand;
            }
        }
    } else if scale == TimeScale::Glonasst {
        let end = scale_minute_end_s(scale, year, month, day, 2, 59);
        if end < 60.0 {
            let safe_end = (f64_to_rational(end) + f64_to_rational(end.next_down())) / &two;
            let cand = BigRational::from_integer(10_740.into()) + safe_end;
            let raw_end = BigRational::from_integer(10_740.into()) + shortest_decimal_rational(end);
            if f64_to_rational(fraction) * BigRational::from_integer(SECONDS_PER_DAY_I64.into())
                < raw_end
            {
                upper = cand;
            }
        }
    }
    upper
}

/// Shortest decimal representation of `fraction * 86400` inside `fraction`'s
/// binary64 rounding interval (ties to even) and strictly below `upper_limit_s`,
/// returned as `(whole_seconds_of_day, trimmed_frac_digits)`.
fn shortest_decimal_for_day_fraction(fraction: f64, upper_limit_s: &BigRational) -> (u32, String) {
    let (lo_f, hi_f, closed) = f64_rounding_interval(fraction);
    let factor = BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    let val = f64_to_rational(fraction) * &factor;
    let lo = lo_f * &factor;
    let mut hi = hi_f * &factor;
    let mut closed_hi = closed;
    if &hi >= upper_limit_s {
        hi = upper_limit_s.clone();
        closed_hi = false;
    }
    shortest_decimal_in_interval(&val, &lo, closed, &hi, closed_hi)
}

/// Julian Day Number and femtoseconds of day of the split Julian date
/// `whole + fraction`, on days of 86,400 s.
///
/// The second is the shortest decimal inside `fraction`'s binary64 rounding
/// interval, so the split nearest to a whole second gives that second. If it
/// takes more than 15 digits, the exact value is rounded to femtoseconds.
pub(crate) fn femtoseconds_of_split(whole: f64, fraction: f64) -> (i64, i128) {
    const FEMTOSECOND_DIGITS: usize = 15;
    let day = BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    let half = BigRational::new(1.into(), 2.into());
    // Seconds from the midnight that starts Julian day number zero to `whole`.
    let start = (f64_to_rational(whole) + &half) * &day;
    let exact = &start + f64_to_rational(fraction) * &day;
    let per_second = BigRational::from_integer(10_i64.pow(FEMTOSECOND_DIGITS as u32).into());
    let mut femtoseconds = (&exact * &per_second).round().to_integer();
    if fraction != 0.0 && !exact.is_negative() {
        let (near, far, closed) = f64_rounding_interval(fraction.abs());
        let (low, high) = if fraction > 0.0 {
            (near, far)
        } else {
            (-far, -near)
        };
        let (low, high) = (&start + low * &day, &start + high * &day);
        // The search is on the seconds of one day, which fit a `u32`.
        let midnight = (&exact / &day).round() * &day;
        let midnight = if midnight >= low && midnight <= high {
            midnight
        } else {
            (&exact / &day).floor() * &day
        };
        if midnight >= low {
            femtoseconds = (&midnight * &per_second).to_integer();
        } else {
            let (second, digits) = shortest_decimal_in_interval(
                &(&exact - &midnight),
                &(&low - &midnight),
                closed,
                &(&high - &midnight),
                closed,
            );
            if digits.len() <= FEMTOSECOND_DIGITS {
                let stated = format!("{second}{digits:0<FEMTOSECOND_DIGITS$}");
                if let Ok(stated) = stated.parse::<num_bigint::BigInt>() {
                    femtoseconds = (&midnight * &per_second).to_integer() + stated;
                }
            }
        }
    }
    let per_day = (&day * &per_second).to_integer();
    let day_number = BigRational::new(femtoseconds.clone(), per_day.clone())
        .floor()
        .to_integer();
    let of_day = femtoseconds - &day_number * &per_day;
    (
        day_number.to_i64().unwrap_or_default(),
        of_day.to_i128().unwrap_or_default(),
    )
}

/// Shortest decimal representation of `leap_second - 60.0` inside `leap_second`'s
/// binary64 rounding interval and strictly below `minute_end`.
fn shortest_decimal_for_leap_second(leap_second: f64, minute_end: f64) -> String {
    let (lo_f, hi_f, closed) = f64_rounding_interval(leap_second);
    let sixty = BigRational::from_integer(60.into());
    let val = f64_to_rational(leap_second) - &sixty;
    let mut lo = lo_f - &sixty;
    let mut closed_lo = closed;
    if lo.is_negative() {
        lo = BigRational::zero();
        closed_lo = false;
    }
    let mut hi = hi_f - &sixty;
    let mut closed_hi = closed;
    let limit = if minute_end == 61.0 {
        BigRational::one()
    } else {
        (f64_to_rational(minute_end) + f64_to_rational(minute_end.next_down()))
            / BigRational::from_integer(2.into())
            - &sixty
    };
    if hi >= limit {
        hi = limit;
        closed_hi = false;
    }
    let (_, frac) = shortest_decimal_in_interval(&val, &lo, closed_lo, &hi, closed_hi);
    frac
}

/// Exact binary64 rounding interval `(lo, hi, endpoints_closed)` for a positive
/// finite `f64` under IEEE 754 round-to-nearest ties-to-even.
fn f64_rounding_interval(x: f64) -> (BigRational, BigRational, bool) {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let even = bits & 1 == 0;
    let lo =
        (f64_to_rational(x) + f64_to_rational(x.next_down())) / BigRational::from_integer(2.into());
    let hi =
        (f64_to_rational(x) + f64_to_rational(x.next_up())) / BigRational::from_integer(2.into());
    (lo, hi, even)
}

/// Exact rational check that `fraction` of an 86,400-second day has reached or
/// crossed `base_seconds + minute_end` (avoiding double rounding in `f64`).
pub(crate) fn fraction_reaches_minute_end(
    fraction: f64,
    base_seconds: i64,
    minute_end: f64,
) -> bool {
    f64_to_rational(fraction) * BigRational::from_integer(SECONDS_PER_DAY_I64.into())
        >= BigRational::from_integer(base_seconds.into()) + shortest_decimal_rational(minute_end)
}

/// Exact rational value of a finite `f64`.
pub(crate) fn f64_to_rational(x: f64) -> BigRational {
    if x == 0.0 {
        return BigRational::zero();
    }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let stored = bits & ((1_u64 << 52) - 1);
    let (mantissa, exp) = if biased == 0 {
        (stored, -1074)
    } else {
        (stored | (1_u64 << 52), biased - 1075)
    };
    let mut num = num_bigint::BigInt::from(mantissa);
    let den = if exp >= 0 {
        num <<= exp as usize;
        num_bigint::BigInt::one()
    } else {
        num_bigint::BigInt::one() << (-exp) as usize
    };
    if neg {
        num = -num;
    }
    BigRational::new(num, den)
}

fn shortest_decimal_rational(x: f64) -> BigRational {
    let text = format!("{x}");
    let (neg, body) = match text.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, text.as_str()),
    };
    let (int_part, frac_part) = body.split_once('.').unwrap_or((body, ""));
    let mut num = num_bigint::BigInt::zero();
    for b in int_part.bytes().chain(frac_part.bytes()) {
        num = num * 10_u32 + i32::from(b - b'0');
    }
    if neg {
        num = -num;
    }
    let den = num_bigint::BigInt::from(10_u32).pow(frac_part.len() as u32);
    BigRational::new(num, den)
}

/// Find the smallest non-negative decimal precision `k` with an integer `m`
/// such that `m / 10^k` lies in `(lo, hi)` (respecting `closed_lo`, `closed_hi`),
/// picking the candidate closest to `val` (ties to even).
fn shortest_decimal_in_interval(
    val: &BigRational,
    lo: &BigRational,
    closed_lo: bool,
    hi: &BigRational,
    closed_hi: bool,
) -> (u32, String) {
    let width = hi - lo;
    let width_f64 = rational_to_f64_nearest(&width);
    let mut k: u32 = if width_f64 > 0.0 && width_f64 < 1.0 {
        let est = (-libm::log10(width_f64)).floor() as i64;
        est.saturating_sub(1).max(0) as u32
    } else {
        0
    };

    let mut pow10 = num_bigint::BigInt::from(10_u32).pow(k);
    loop {
        let pow10_rat = BigRational::from_integer(pow10.clone());
        let lo_scaled = lo * &pow10_rat;
        let hi_scaled = hi * &pow10_rat;

        let min_int = if closed_lo || !lo_scaled.is_integer() {
            lo_scaled.ceil().to_integer()
        } else {
            lo_scaled.to_integer() + num_bigint::BigInt::one()
        };
        let max_int = if closed_hi || !hi_scaled.is_integer() {
            hi_scaled.floor().to_integer()
        } else {
            hi_scaled.to_integer() - num_bigint::BigInt::one()
        };

        if min_int <= max_int {
            let target = val * &pow10_rat;
            let best = if min_int == max_int {
                min_int
            } else {
                let floor_t = target.floor().to_integer();
                let cand_lo = floor_t.clone().max(min_int.clone()).min(max_int.clone());
                let cand_hi = (floor_t + num_bigint::BigInt::one())
                    .max(min_int)
                    .min(max_int);
                let dist_lo = (&target - BigRational::from_integer(cand_lo.clone())).abs();
                let dist_hi = (BigRational::from_integer(cand_hi.clone()) - &target).abs();
                match dist_lo.cmp(&dist_hi) {
                    Ordering::Less => cand_lo,
                    Ordering::Greater => cand_hi,
                    Ordering::Equal => {
                        if (&cand_lo % 2_u32).is_zero() {
                            cand_lo
                        } else {
                            cand_hi
                        }
                    }
                }
            };
            let whole = (&best / &pow10).to_u32().unwrap_or(0);
            let frac_int = &best % &pow10;
            if k == 0 || frac_int.is_zero() {
                return (whole, String::new());
            }
            let frac_raw = frac_int.to_string();
            let pad = (k as usize).saturating_sub(frac_raw.len());
            let mut frac = String::with_capacity(k as usize);
            for _ in 0..pad {
                frac.push('0');
            }
            frac.push_str(&frac_raw);
            let trimmed = frac.trim_end_matches('0').to_string();
            return (whole, trimmed);
        }

        k += 1;
        pow10 *= 10_u32;
    }
}

/// Convert a non-negative `BigRational` to the nearest `f64` (ties to even).
pub(crate) fn rational_to_f64_nearest(r: &BigRational) -> f64 {
    if r.is_zero() {
        return 0.0;
    }
    let neg = r.is_negative();
    let abs_r = r.abs();
    let numer = abs_r.numer().to_biguint().unwrap_or_default();
    let denom = abs_r.denom().to_biguint().unwrap_or_else(BigUint::one);

    let mut exp = numer.bits() as i64 - denom.bits() as i64;
    let below = if exp >= 0 {
        numer < (&denom << exp as usize)
    } else {
        (&numer << exp.unsigned_abs() as usize) < denom
    };
    if below {
        exp -= 1;
    }
    if exp > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let unit = (exp - 52).max(-1074);
    let (scaled_num, scaled_den) = if unit >= 0 {
        (numer, denom << unit as usize)
    } else {
        (numer << unit.unsigned_abs() as usize, denom)
    };
    let q = &scaled_num / &scaled_den;
    let rem = &scaled_num % &scaled_den;
    let mut mantissa = q.to_u64().unwrap_or(0);
    let twice_rem = rem << 1usize;
    match twice_rem.cmp(&scaled_den) {
        Ordering::Greater => mantissa += 1,
        Ordering::Equal if mantissa & 1 == 1 => mantissa += 1,
        _ => {}
    }
    let scale = if unit >= -1022 {
        f64::from_bits(((unit + 1023) as u64) << 52)
    } else {
        f64::from_bits(1_u64 << (unit + 1074))
    };
    let value = mantissa as f64 * scale;
    if neg {
        -value
    } else {
        value
    }
}

trait RationalAbs {
    fn abs(&self) -> Self;
    fn is_negative(&self) -> bool;
}

impl RationalAbs for BigRational {
    fn abs(&self) -> Self {
        if self.numer().sign() == num_bigint::Sign::Minus {
            -self.clone()
        } else {
            self.clone()
        }
    }

    fn is_negative(&self) -> bool {
        self.numer().sign() == num_bigint::Sign::Minus
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_calendar_ordinal_space_offsets_and_24_hour() {
        let opts = Iso8601Options::default();

        let cal =
            Instant::parse_iso8601("2020-03-04T10:34:41.4264Z", TimeScale::Utc, opts).unwrap();
        let ord = Instant::parse_iso8601("2020-064T10:34:41.4264Z", TimeScale::Utc, opts).unwrap();
        let sp = Instant::parse_iso8601("2020-03-04 10:34:41.4264z", TimeScale::Utc, opts).unwrap();
        let off_colon =
            Instant::parse_iso8601("2020-03-04T12:34:41.4264+02:00", TimeScale::Utc, opts).unwrap();
        let off_compact =
            Instant::parse_iso8601("2020-03-04T05:04:41.4264-0530", TimeScale::Utc, opts).unwrap();
        let off_plus_compact =
            Instant::parse_iso8601("2020-03-04T12:34:41.4264+0200", TimeScale::Utc, opts).unwrap();
        assert_eq!(cal, ord);
        assert_eq!(cal, sp);
        assert_eq!(cal, off_colon);
        assert_eq!(cal, off_compact);
        assert_eq!(cal, off_plus_compact);

        let end_of_day =
            Instant::parse_iso8601("2016-12-31T24:00:00Z", TimeScale::Utc, opts).unwrap();
        let next_day =
            Instant::parse_iso8601("2017-01-01T00:00:00Z", TimeScale::Utc, opts).unwrap();
        assert_eq!(end_of_day, next_day);

        let end_with_offset =
            Instant::parse_iso8601("2016-12-31T24:00:00+02:00", TimeScale::Utc, opts).unwrap();
        let shifted = Instant::parse_iso8601("2016-12-31T22:00:00Z", TimeScale::Utc, opts).unwrap();
        assert_eq!(end_with_offset, shifted);
    }

    #[test]
    fn offset_is_only_allowed_with_utc() {
        let opts = Iso8601Options::default();
        for scale in [
            TimeScale::Tai,
            TimeScale::Tt,
            TimeScale::Tdb,
            TimeScale::Gpst,
            TimeScale::Gst,
            TimeScale::Bdt,
            TimeScale::Glonasst,
        ] {
            for text in [
                "2026-06-17T12:00:00Z",
                "2026-06-17T12:00:00+00:00",
                "2026-06-17T12:00:00-05:00",
                "2026-06-17T12:00:00+0200",
            ] {
                let err = Instant::parse_iso8601(text, scale, opts).unwrap_err();
                assert_eq!(
                    err,
                    Iso8601Error::OffsetRequiresUtc {
                        position: 19,
                        scale
                    }
                );
            }
        }
    }

    #[test]
    fn refuses_partial_and_ambiguous_inputs_with_position() {
        let opts = Iso8601Options::default();
        let cases = [
            ("", 0),
            ("2026", 4),
            ("2026-06", 7),
            ("2026-06-17", 10),
            ("2026-168", 8),
            ("20260617T120000Z", 4),
            ("2026-6-17T12:00:00Z", 6),
            ("2026-06-17T12:00", 16),
            ("2026-06-17T12:00:00.", 20),
            ("2026-06-17T12:00:00.Z", 20),
            ("2026-06-17T12:00:00+05", 22),
            ("2026-06-17T12:00:00+24:00", 19),
            ("2026-06-17T12:00:00+00:60", 19),
            ("2026-06-17T12:00:00Z ", 20),
            (" 2026-06-17T12:00:00Z", 0),
            ("2026-06-17T24:00:01Z", 11),
            ("2026-06-17T24:00:00.1Z", 11),
            ("2026-06-17T12:00:00Zextra", 20),
        ];
        for (text, expected_pos) in cases {
            let err = Instant::parse_iso8601(text, TimeScale::Utc, opts).unwrap_err();
            assert_eq!(
                err.position(),
                Some(expected_pos),
                "input={text:?}, err={err:?}"
            );
        }
    }

    #[test]
    fn leap_second_and_pre_1972_rules_and_carry() {
        let opts = Iso8601Options::default();
        let leap = Instant::parse_iso8601("2016-12-31T23:59:60.5Z", TimeScale::Utc, opts).unwrap();
        assert_eq!(leap.to_iso8601(3).unwrap(), "2016-12-31T23:59:60.500Z");
        assert_eq!(leap.to_iso8601(0).unwrap(), "2017-01-01T00:00:00Z");

        let from_offset =
            Instant::parse_iso8601("2017-01-01T01:59:60.5+02:00", TimeScale::Utc, opts).unwrap();
        assert_eq!(from_offset, leap);

        let before =
            Instant::parse_iso8601("2016-12-31T23:59:59.9999Z", TimeScale::Utc, opts).unwrap();
        assert_eq!(before.to_iso8601(3).unwrap(), "2016-12-31T23:59:60.000Z");

        let after_leap =
            Instant::parse_iso8601("2016-12-31T23:59:60.9999Z", TimeScale::Utc, opts).unwrap();
        assert_eq!(
            after_leap.to_iso8601(3).unwrap(),
            "2017-01-01T00:00:00.000Z"
        );

        // Non-leap day carries straight across midnight.
        let ordinary =
            Instant::parse_iso8601("2016-06-30T23:59:59.9999Z", TimeScale::Utc, opts).unwrap();
        assert_eq!(ordinary.to_iso8601(3).unwrap(), "2016-07-01T00:00:00.000Z");
        assert!(Instant::parse_iso8601("2016-06-30T23:59:60Z", TimeScale::Utc, opts).is_err());

        // Continuous scales never accept :60.
        assert!(Instant::parse_iso8601("2016-12-31T23:59:60", TimeScale::Tai, opts).is_err());
        assert!(Instant::parse_iso8601("2016-12-31T23:59:60", TimeScale::Gpst, opts).is_err());

        // Pre-1972 rubber-second boundaries.
        assert!(Instant::parse_iso8601("1960-12-31T23:59:60.004Z", TimeScale::Utc, opts).is_ok());
        assert!(Instant::parse_iso8601("1960-12-31T23:59:60.005Z", TimeScale::Utc, opts).is_err());
        assert!(Instant::parse_iso8601("1961-07-31T23:59:59.94Z", TimeScale::Utc, opts).is_ok());
        assert!(Instant::parse_iso8601("1961-07-31T23:59:59.95Z", TimeScale::Utc, opts).is_err());
        assert!(Instant::parse_iso8601("1968-01-31T23:59:59.89Z", TimeScale::Utc, opts).is_ok());
        assert!(Instant::parse_iso8601("1968-01-31T23:59:59.9Z", TimeScale::Utc, opts).is_err());
        assert!(Instant::parse_iso8601("1971-12-31T23:59:60.107Z", TimeScale::Utc, opts).is_ok());
        assert!(Instant::parse_iso8601("1971-12-31T23:59:60.108Z", TimeScale::Utc, opts).is_err());
    }

    #[test]
    fn full_precision_round_trip_and_non_utc_has_no_suffix() {
        let opts = Iso8601Options::default();
        for (text, scale) in [
            ("0000-01-01T00:00:00Z", TimeScale::Utc),
            ("0000-02-29T12:34:56.12345678901", TimeScale::Tai),
            ("9999-12-31T23:59:59.99999999999", TimeScale::Tt),
            ("2016-12-31T23:59:60Z", TimeScale::Utc),
            ("2016-12-31T23:59:60.12345678901234Z", TimeScale::Utc),
            ("2026-06-17T00:00:00.000000000000000001", TimeScale::Gpst),
            ("1960-12-31T23:59:60.004Z", TimeScale::Utc),
        ] {
            let inst = Instant::parse_iso8601(text, scale, opts).unwrap();
            let written = inst.to_iso8601_full_precision().unwrap();
            assert_eq!(written.ends_with('Z'), scale == TimeScale::Utc, "{written}");
            let back = Instant::parse_iso8601(&written, scale, opts).unwrap();
            assert_eq!(back, inst, "text={text} written={written}");
        }
    }

    #[test]
    fn glonasst_non_canonical_splits_after_03_00_on_pre_1972_negative_step_days() {
        for (jd_noon, date) in [(2_437_513.0, "1961-08-01"), (2_439_888.0, "1968-02-01")] {
            let noon = Instant::from_julian_date(
                TimeScale::Glonasst,
                JulianDateSplit::new(jd_noon, 0.0).unwrap(),
            );
            assert_eq!(
                noon.to_iso8601_full_precision().unwrap(),
                format!("{date}T12:00:00")
            );
            assert_eq!(noon.to_iso8601(0).unwrap(), format!("{date}T12:00:00"));

            let at_03 = Instant::from_julian_date(
                TimeScale::Glonasst,
                JulianDateSplit::new(jd_noon, -0.375).unwrap(),
            );
            assert_eq!(
                at_03.to_iso8601_full_precision().unwrap(),
                format!("{date}T03:00:00")
            );

            let evening = Instant::from_julian_date(
                TimeScale::Glonasst,
                JulianDateSplit::new(jd_noon, 0.25).unwrap(),
            );
            assert_eq!(
                evening.to_iso8601_full_precision().unwrap(),
                format!("{date}T18:00:00")
            );
        }

        // A non-canonical GLONASST split strictly before 02:59:59.9 on 1968-02-01
        // whose nearest binary64 day fraction lands inside [02:59:59.9, 03:00:00)
        // carries cleanly to 03:00:00.
        let before_skip = Instant::from_julian_date(
            TimeScale::Glonasst,
            JulianDateSplit::new(2_439_887.5 + 0.125, -0.1 / 86_400.0 - 1.0e-19).unwrap(),
        );
        assert_eq!(
            before_skip.to_iso8601_full_precision().unwrap(),
            "1968-02-01T03:00:00"
        );
    }

    #[test]
    fn pre_1972_negative_step_boundary_exact_fraction_preserves_day() {
        let opts = Iso8601Options::default();

        // 1968-01-31 UTC (minute_end = 59.9): 11-digit label survives verbatim.
        let utc_1968_split =
            JulianDateSplit::new(2_439_886.5, f64::from_bits(0x3feffffd929f231e)).unwrap();
        let utc_1968_inst = Instant::from_julian_date(TimeScale::Utc, utc_1968_split);
        let utc_1968_text = utc_1968_inst.to_iso8601_full_precision().unwrap();
        assert_eq!(utc_1968_text, "1968-01-31T23:59:59.89999999999Z");
        assert_eq!(
            Instant::parse_iso8601(&utc_1968_text, TimeScale::Utc, opts).unwrap(),
            utc_1968_inst
        );

        // 1961-07-31 UTC (minute_end = 59.95): highest f64 fraction below 86399.95/86400.
        let utc_1961_split =
            JulianDateSplit::new(2_437_511.5, f64::from_bits(0x3feffffec94f918f)).unwrap();
        let utc_1961_inst = Instant::from_julian_date(TimeScale::Utc, utc_1961_split);
        let utc_1961_text = utc_1961_inst.to_iso8601_full_precision().unwrap();
        assert!(
            utc_1961_text.starts_with("1961-07-31T23:59:59.94999999999"),
            "unexpected {utc_1961_text}"
        );
        assert_eq!(
            Instant::parse_iso8601(&utc_1961_text, TimeScale::Utc, opts).unwrap(),
            utc_1961_inst
        );

        // 1968-02-01 GLONASST (minute_end = 59.9 at 02:59).
        let glo_1968_split =
            JulianDateSplit::new(2_439_887.5, f64::from_bits(0x3fbfffec94f918f4)).unwrap();
        let glo_1968_inst = Instant::from_julian_date(TimeScale::Glonasst, glo_1968_split);
        let glo_1968_text = glo_1968_inst.to_iso8601_full_precision().unwrap();
        assert!(
            glo_1968_text.starts_with("1968-02-01T02:59:59.89999999999"),
            "unexpected {glo_1968_text}"
        );
        assert_eq!(
            Instant::parse_iso8601(&glo_1968_text, TimeScale::Glonasst, opts).unwrap(),
            glo_1968_inst
        );

        // A string strictly below minute_end whose binary64 fraction rounds above
        // 86399.9/86400 (midpoint is ~0.654 ps below 86399.9) still carries cleanly
        // to the next valid label.
        let carries_utc =
            Instant::parse_iso8601("1968-01-31T23:59:59.8999999999995Z", TimeScale::Utc, opts)
                .unwrap();
        assert_eq!(
            carries_utc.to_iso8601_full_precision().unwrap(),
            "1968-02-01T00:00:00Z"
        );
    }

    #[test]
    fn glonasst_non_canonical_split_just_before_leap_second_formats_60_at_full_precision() {
        // 2017-01-01T03:00:00 is JD 2457754.625 (= 2457754.5 + 0.125).
        let before_leap = Instant::from_julian_date(
            TimeScale::Glonasst,
            JulianDateSplit::new(
                2_457_754.625_f64.next_down(),
                (2_457_754.625 - 2_457_754.625_f64.next_down()) - 1.0e-18,
            )
            .unwrap(),
        );
        // On the boundary a negative fraction is a label of the leap second,
        // here 8.64e-14 s before its end.
        let end = Instant::from_julian_date(
            TimeScale::Glonasst,
            JulianDateSplit::new(2_457_754.625, -1.0e-18).unwrap(),
        );
        assert_eq!(
            end.to_iso8601_full_precision().unwrap(),
            "2017-01-01T02:59:60.999999999999915"
        );
        assert_eq!(
            end.to_iso8601(12).unwrap(),
            "2017-01-01T03:00:00.000000000000"
        );
        assert_eq!(
            before_leap.to_iso8601_full_precision().unwrap(),
            "2017-01-01T02:59:60"
        );
        assert_eq!(
            before_leap.to_iso8601(12).unwrap(),
            "2017-01-01T02:59:60.000000000000"
        );

        let via_split_civil = Instant::from_julian_date(
            TimeScale::Glonasst,
            split_civil_label(
                ValidCivil {
                    year: 2017,
                    month: 1,
                    day: 1,
                    hour: 2,
                    minute: 59,
                    second: 59.999_999_999_999_99,
                },
                TimeScale::Glonasst,
            )
            .unwrap(),
        );
        assert_eq!(
            via_split_civil.to_iso8601_full_precision().unwrap(),
            "2017-01-01T02:59:60"
        );

        // Strictly after 03:00:00 on the same day must stay at 03:00:00.
        let after_leap = Instant::from_julian_date(
            TimeScale::Glonasst,
            JulianDateSplit::new(2_457_754.625, 1.0e-18).unwrap(),
        );
        assert_eq!(
            after_leap.to_iso8601_full_precision().unwrap(),
            "2017-01-01T03:00:00"
        );

        // On an ordinary GLONASST day without a leap second, just before 03:00:00
        // carries directly to 03:00:00.
        let ordinary_day = Instant::from_julian_date(
            TimeScale::Glonasst,
            JulianDateSplit::new(2_457_755.625, -1.0e-18).unwrap(),
        );
        assert_eq!(
            ordinary_day.to_iso8601_full_precision().unwrap(),
            "2017-01-02T03:00:00"
        );
    }

    #[test]
    fn pre_1972_sub_ulp_below_minute_end_accepted_and_carries() {
        let opts = Iso8601Options::default();

        // Each 15..=18-digit input lies strictly below its pre-1972 UTC
        // minute_end yet within half an f64 ULP below minute_end. Exact
        // 18-digit civil fields stay below minute_end on the original day,
        // while 19-digit inputs whose attosecond tie-break reaches minute_end
        // carry cleanly to 00:00:00 of the next day.
        for (
            valid_text,
            expected_split_text,
            expected_civil,
            carry_19_text,
            expected_carry_ymd,
            rejected_at_bound,
        ) in [
            (
                "1968-01-31T23:59:59.899999999999996Z",
                "1968-02-01T00:00:00Z",
                (
                    1968,
                    1_u8,
                    31_u8,
                    23_u8,
                    59_u8,
                    59_u8,
                    899_999_999_999_996_000_u64,
                ),
                "1968-01-31T23:59:59.8999999999999999996Z",
                (1968, 2_u8, 1_u8),
                "1968-01-31T23:59:59.9Z",
            ),
            (
                "1961-07-31T23:59:59.9499999999999995Z",
                "1961-07-31T23:59:59.949999999997Z",
                (
                    1961,
                    7_u8,
                    31_u8,
                    23_u8,
                    59_u8,
                    59_u8,
                    949_999_999_999_999_500_u64,
                ),
                "1961-07-31T23:59:59.9499999999999999996Z",
                (1961, 8_u8, 1_u8),
                "1961-07-31T23:59:59.95Z",
            ),
            (
                "1960-12-31T23:59:60.0049999999999995Z",
                "1961-01-01T00:00:00Z",
                (
                    1960,
                    12_u8,
                    31_u8,
                    23_u8,
                    59_u8,
                    60_u8,
                    4_999_999_999_999_500_u64,
                ),
                "1960-12-31T23:59:60.0049999999999999996Z",
                (1961, 1_u8, 1_u8),
                "1960-12-31T23:59:60.005Z",
            ),
            (
                "1963-10-31T23:59:60.099999999999999Z",
                "1963-11-01T00:00:00Z",
                (
                    1963,
                    10_u8,
                    31_u8,
                    23_u8,
                    59_u8,
                    60_u8,
                    99_999_999_999_999_000_u64,
                ),
                "1963-10-31T23:59:60.0999999999999999996Z",
                (1963, 11_u8, 1_u8),
                "1963-10-31T23:59:60.1Z",
            ),
            (
                "1971-12-31T23:59:60.107758000000003999Z",
                "1972-01-01T00:00:00Z",
                (
                    1971,
                    12_u8,
                    31_u8,
                    23_u8,
                    59_u8,
                    60_u8,
                    107_758_000_000_003_999_u64,
                ),
                "1971-12-31T23:59:60.1077580000000039996Z",
                (1972, 1_u8, 1_u8),
                "1971-12-31T23:59:60.107758000000004Z",
            ),
        ] {
            let dt = Iso8601DateTime::parse(valid_text, TimeScale::Utc, opts)
                .unwrap_or_else(|e| panic!("expected Ok for {valid_text}: {e}"));
            let formatted = dt.to_instant().to_iso8601_full_precision().unwrap();
            assert_eq!(formatted, expected_split_text, "input={valid_text}");
            assert_eq!(
                Instant::parse_iso8601(&formatted, TimeScale::Utc, opts).unwrap(),
                dt.to_instant(),
                "full-precision read-back failed for {valid_text}"
            );
            assert_eq!(
                (
                    dt.year,
                    dt.month,
                    dt.day,
                    dt.hour,
                    dt.minute,
                    dt.second,
                    dt.attosecond,
                ),
                expected_civil,
                "civil fields mismatch for {valid_text}"
            );
            assert!(dt.to_time_scales().is_ok(), "input={valid_text}");

            let dt_carry = Iso8601DateTime::parse(carry_19_text, TimeScale::Utc, opts)
                .unwrap_or_else(|e| panic!("expected Ok for {carry_19_text}: {e}"));
            assert_eq!(
                (
                    dt_carry.year,
                    dt_carry.month,
                    dt_carry.day,
                    dt_carry.hour,
                    dt_carry.minute,
                    dt_carry.second,
                    dt_carry.attosecond,
                ),
                (
                    expected_carry_ymd.0,
                    expected_carry_ymd.1,
                    expected_carry_ymd.2,
                    0,
                    0,
                    0,
                    0,
                ),
                "19-digit carry mismatch for {carry_19_text}"
            );
            assert!(dt_carry.to_time_scales().is_ok(), "input={carry_19_text}");

            let err = Iso8601DateTime::parse(rejected_at_bound, TimeScale::Utc, opts).unwrap_err();
            assert!(
                matches!(err, Iso8601Error::InvalidTime { position: 17, .. }),
                "expected InvalidTime at pos 17 for {rejected_at_bound}, got {err:?}"
            );
        }

        // Arbitrarily long fraction strictly below 59.9 on 1968-01-31 carries
        // both split and 18-digit civil fields cleanly.
        let long_below = format!("1968-01-31T23:59:59.8{}Z", "9".repeat(200));
        let dt_long = Iso8601DateTime::parse(&long_below, TimeScale::Utc, opts).unwrap();
        assert_eq!(
            dt_long.to_instant().to_iso8601_full_precision().unwrap(),
            "1968-02-01T00:00:00Z"
        );
        assert_eq!(
            (
                dt_long.year,
                dt_long.month,
                dt_long.day,
                dt_long.hour,
                dt_long.minute,
                dt_long.second,
                dt_long.attosecond,
            ),
            (1968, 2, 1, 0, 0, 0, 0)
        );
        let long_at_bound = format!("1968-01-31T23:59:59.9{}Z", "0".repeat(200));
        assert!(matches!(
            Iso8601DateTime::parse(&long_at_bound, TimeScale::Utc, opts),
            Err(Iso8601Error::InvalidTime { position: 17, .. })
        ));

        // Symmetric GLONASST 02:59 boundaries preserve 18-digit civil fields
        // strictly below minute_end and carry when 19 digits reach minute_end.
        let glo_neg = Iso8601DateTime::parse(
            "1968-02-01T02:59:59.899999999999996",
            TimeScale::Glonasst,
            opts,
        )
        .unwrap();
        assert_eq!(
            glo_neg.to_instant().to_iso8601_full_precision().unwrap(),
            "1968-02-01T03:00:00"
        );
        assert_eq!(
            (
                glo_neg.year,
                glo_neg.month,
                glo_neg.day,
                glo_neg.hour,
                glo_neg.minute,
                glo_neg.second,
                glo_neg.attosecond,
            ),
            (1968, 2, 1, 2, 59, 59, 899_999_999_999_996_000)
        );
        assert!(glo_neg.to_time_scales().is_ok());

        let glo_neg_carry = Iso8601DateTime::parse(
            "1968-02-01T02:59:59.8999999999999999996",
            TimeScale::Glonasst,
            opts,
        )
        .unwrap();
        assert_eq!(
            (
                glo_neg_carry.year,
                glo_neg_carry.month,
                glo_neg_carry.day,
                glo_neg_carry.hour,
                glo_neg_carry.minute,
                glo_neg_carry.second,
                glo_neg_carry.attosecond,
            ),
            (1968, 2, 1, 3, 0, 0, 0)
        );

        let glo_pos = Iso8601DateTime::parse(
            "1961-01-01T02:59:60.0049999999999995",
            TimeScale::Glonasst,
            opts,
        )
        .unwrap();
        assert_eq!(
            glo_pos.to_instant().to_iso8601_full_precision().unwrap(),
            "1961-01-01T03:00:00"
        );
        assert_eq!(
            (
                glo_pos.year,
                glo_pos.month,
                glo_pos.day,
                glo_pos.hour,
                glo_pos.minute,
                glo_pos.second,
                glo_pos.attosecond,
            ),
            (1961, 1, 1, 2, 59, 60, 4_999_999_999_999_500)
        );
        assert!(glo_pos.to_time_scales().is_ok());
    }

    #[test]
    fn non_canonical_binade_boundary_splits_preserve_subday_offset() {
        let opts = Iso8601Options::default();

        // At 2^21 (2_097_151.5.next_up() = 2_097_151.5 + 2^-32, year 1029-09-15)
        // and 2^22 (4_194_303.5.next_up() = 4_194_303.5 + 2^-31, year 6771-07-07),
        // jd_whole + 0.5 crosses a binary64 binade boundary and equals an exact
        // integer even though jd_whole is not *.5. Formatting must preserve the
        // 20.116568 us / 40.233135 us offset instead of taking the canonical path.
        let pow2m32 = 1.0_f64 / (1_u64 << 32) as f64;
        let pow2m31 = 1.0_f64 / (1_u64 << 31) as f64;
        for (jd_whole, fraction, expected_fixed12, expected_canon_jd, expected_canon_frac) in [
            (
                2_097_151.5_f64.next_up(),
                0.0,
                "1029-09-15T00:00:00.000020116568",
                2_097_151.5_f64,
                pow2m32,
            ),
            (
                2_097_151.5_f64.next_up(),
                0.5,
                "1029-09-15T12:00:00.000020116568",
                2_097_151.5,
                0.5 + pow2m32,
            ),
            (
                4_194_303.5_f64.next_up(),
                0.0,
                "6771-07-07T00:00:00.000040233135",
                4_194_303.5,
                pow2m31,
            ),
            (
                4_194_303.5_f64.next_up(),
                0.5,
                "6771-07-07T12:00:00.000040233135",
                4_194_303.5,
                0.5 + pow2m31,
            ),
            (
                2_097_151.5_f64.next_down(),
                0.0,
                "1029-09-14T23:59:59.999979883432",
                2_097_150.5,
                1.0 - pow2m32,
            ),
        ] {
            let inst = Instant::from_julian_date(
                TimeScale::Tai,
                JulianDateSplit::new(jd_whole, fraction).unwrap(),
            );
            assert_eq!(inst.to_iso8601(12).unwrap(), expected_fixed12);
            let full = inst.to_iso8601_full_precision().unwrap();
            let reparsed = Instant::parse_iso8601(&full, TimeScale::Tai, opts).unwrap();
            let split_back = reparsed.julian_date().unwrap();
            assert_eq!(split_back.jd_whole.to_bits(), expected_canon_jd.to_bits());
            assert_eq!(split_back.fraction.to_bits(), expected_canon_frac.to_bits());
        }
    }
}
