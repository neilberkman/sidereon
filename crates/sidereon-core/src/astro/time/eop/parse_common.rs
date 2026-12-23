//! Shared types and line/column helpers for sans-IO EOP and leap-second parsers.

use crate::astro::constants::time::{SECONDS_PER_DAY, TT_MINUS_TAI_S};
use crate::astro::time::civil::{
    civil_from_julian_day_number, days_in_month, J2000_NOON_OFFSET_S, MJD_JD_OFFSET,
};
use crate::astro::time::scales::{
    julian_day_number, tai_minus_utc_on_day_with_table, tdb_from_tt_j2000_seconds, LeapSecondEntry,
};

pub(crate) use crate::astro::time::civil::{J2000_MJD, MJD_EPOCH_JDN};
pub(crate) const ARCSEC_TO_RAD: f64 = core::f64::consts::TAU / 1_296_000.0;

/// Error returned when parsing or converting an EOP or leap-second file.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EopFileError {
    /// Input bytes are not valid UTF-8 text.
    #[error("EOP or leap-second input is not valid UTF-8")]
    NotUtf8,
    /// Input contained no data records.
    #[error("EOP or leap-second file contains no data records")]
    Empty,
    /// A line failed structural, column, or field parsing.
    #[error("malformed EOP or leap-second record at line {line}: {reason}")]
    MalformedLine {
        /// 1-based source line number.
        line: usize,
        /// Explanation of the malformed field or record.
        reason: String,
    },
    /// A parsed floating-point field was NaN or infinite.
    #[error("non-finite numeric value at line {line} in field {field}")]
    NonFinite {
        /// 1-based source line number.
        line: usize,
        /// Field name.
        field: &'static str,
    },
    /// A `leap-seconds.list` file lacked its required `#h` SHA-1 checksum line.
    #[error("leap-seconds.list is missing its #h SHA-1 checksum line")]
    MissingChecksum,
    /// The `#h` SHA-1 checksum in `leap-seconds.list` did not match the hashed data digits.
    #[error(
        "leap-seconds.list SHA-1 checksum mismatch at line {line}: expected {expected}, computed {computed}"
    )]
    ChecksumMismatch {
        /// 1-based line number of the `#h` line.
        line: usize,
        /// Digest recorded in the file's `#h` line.
        expected: String,
        /// Digest computed from the file's `#$`, `#@`, and data digits.
        computed: String,
    },
    /// A data row did not strictly follow the preceding row's epoch.
    #[error("non-monotonic epoch at line {line}: {reason}")]
    NonMonotonicEpoch {
        /// 1-based source line number.
        line: usize,
        /// Description of the ordering violation.
        reason: String,
    },
    /// Converting parsed rows into a time-table or Earth-orientation provider failed.
    #[error("cannot build provider from parsed EOP/leap-second table: {reason}")]
    Conversion {
        /// Explanation of why conversion failed.
        reason: String,
    },
}

/// Quality / prediction flag carried by Bulletin A columns in IERS `finals*` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EopFlag {
    /// IERS final or rapid combined value (`'I'`).
    Final,
    /// IERS predicted value (`'P'`).
    Predicted,
}

impl EopFlag {
    /// The label of this value: `final` or `predicted`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Final => "final",
            Self::Predicted => "predicted",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "final" => Some(Self::Final),
            "predicted" => Some(Self::Predicted),
            _ => None,
        }
    }
}

/// Source class of a resolved parameter from an IERS `finals*` row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FinalsValueSource {
    /// Bulletin B final combined value.
    BulletinB,
    /// Bulletin A final or rapid value (`'I'`).
    BulletinAFinal,
    /// Bulletin A predicted value (`'P'`).
    BulletinAPredicted,
}

impl FinalsValueSource {
    /// The label of this value: `bulletin_b`, `bulletin_a_final` or
    /// `bulletin_a_predicted`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::BulletinB => "bulletin_b",
            Self::BulletinAFinal => "bulletin_a_final",
            Self::BulletinAPredicted => "bulletin_a_predicted",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "bulletin_b" => Some(Self::BulletinB),
            "bulletin_a_final" => Some(Self::BulletinAFinal),
            "bulletin_a_predicted" => Some(Self::BulletinAPredicted),
            _ => None,
        }
    }
}

/// Precession-nutation celestial pole offset convention carried by an EOP file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CelestialPoleConvention {
    /// IAU 2000A / 2006 celestial intermediate pole offsets `dX`, `dY`.
    Iau2000A,
    /// IAU 1980 nutation in longitude and obliquity `dPsi`, `dEps`.
    Iau1980,
}

impl CelestialPoleConvention {
    /// The label of this value: `iau2000a` or `iau1980`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Iau2000A => "iau2000a",
            Self::Iau1980 => "iau1980",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "iau2000a" => Some(Self::Iau2000A),
            "iau1980" => Some(Self::Iau1980),
            _ => None,
        }
    }
}

/// Policy for handling optional EOP columns (`LOD` or `dX`/`dY`) left blank in a
/// row when building [`crate::astro::frames::Iers2010EopSample`] values.
///
/// Parsed rows always represent blank columns as `None`, never zero. IERS
/// `finals*` files leave `LOD` blank in every predicted row and `dX`/`dY` in the
/// later ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum MissingFieldPolicy {
    /// Skip any row where the optional field is blank.
    SkipRow,
    /// Substitute `0.0` for the blank optional field when converting to
    /// [`crate::astro::frames::Iers2010EopSample`], matching Orekit's
    /// `RapidDataAndPredictionColumnsLoader`. A zero `LOD` leaves an error of up
    /// to a few milliseconds per day in the rotation rate, and zero `dX`/`dY`
    /// leave a few tenths of a milliarcsecond in the direction of the pole.
    Zero,
    /// Keep the row and mark the value as missing, with
    /// [`crate::astro::frames::Iers2010EopSample::MISSING`]. `UT1 - UTC` and the
    /// pole of the row stay usable where the offsets are not needed, as in
    /// [`crate::astro::frames::iau2006::Iau2006Rotation`].
    /// [`crate::astro::frames::Iers2010EarthOrientationProvider`] takes a missing
    /// `LOD` from the daily `UT1 - UTC` values, and refuses epochs next to a row
    /// without `dX`/`dY`.
    #[default]
    Keep,
}

impl MissingFieldPolicy {
    /// The label of this value: `skip_row`, `zero` or `keep`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::SkipRow => "skip_row",
            Self::Zero => "zero",
            Self::Keep => "keep",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "skip_row" => Some(Self::SkipRow),
            "zero" => Some(Self::Zero),
            "keep" => Some(Self::Keep),
            _ => None,
        }
    }
}

pub(crate) fn malformed(line: usize, reason: impl Into<String>) -> EopFileError {
    EopFileError::MalformedLine {
        line,
        reason: reason.into(),
    }
}

/// Decode UTF-8 bytes into 1-based `(line_number, line_without_eol)` pairs,
/// tolerating both LF and CRLF and a missing final newline.
pub(crate) fn decode_lines(bytes: &[u8]) -> Result<Vec<(usize, &str)>, EopFileError> {
    let text = core::str::from_utf8(bytes).map_err(|_| EopFileError::NotUtf8)?;
    let mut lines: Vec<(usize, &str)> = text
        .split('\n')
        .enumerate()
        .map(|(idx, raw)| (idx + 1, raw.strip_suffix('\r').unwrap_or(raw)))
        .collect();
    if text.ends_with('\n') {
        lines.pop();
    }
    Ok(lines)
}

/// Strip trailing all-blank (ASCII space / tab) lines from a decoded line list.
pub(crate) fn trim_trailing_blank_lines(mut lines: Vec<(usize, &str)>) -> Vec<(usize, &str)> {
    while lines
        .last()
        .is_some_and(|(_, line)| line.bytes().all(|b| b == b' ' || b == b'\t'))
    {
        lines.pop();
    }
    lines
}

pub(crate) fn parse_finite_f64(
    text: &str,
    line: usize,
    field: &'static str,
) -> Result<f64, EopFileError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(malformed(line, format!("missing numeric field {field}")));
    }
    let value: f64 = trimmed
        .parse()
        .map_err(|_| malformed(line, format!("invalid float in {field}: {trimmed:?}")))?;
    if !value.is_finite() {
        return Err(EopFileError::NonFinite { line, field });
    }
    Ok(value)
}

/// Slice a fixed-column ASCII range `[start, end)` from `line`, returning `None`
/// when the range lies past the end of the line or contains only ASCII spaces.
pub(crate) fn fixed_slice(line: &str, start: usize, end: usize) -> Option<&str> {
    if start >= line.len() {
        return None;
    }
    let slice = &line[start..end.min(line.len())];
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

pub(crate) fn parse_optional_fixed_f64(
    line: &str,
    start: usize,
    end: usize,
    line_num: usize,
    field: &'static str,
) -> Result<Option<f64>, EopFileError> {
    match fixed_slice(line, start, end) {
        None => Ok(None),
        Some(text) => parse_finite_f64(text, line_num, field).map(Some),
    }
}

pub(crate) fn parse_required_fixed_i32(
    line: &str,
    start: usize,
    end: usize,
    line_num: usize,
    field: &'static str,
) -> Result<i32, EopFileError> {
    let Some(text) = fixed_slice(line, start, end) else {
        return Err(malformed(
            line_num,
            format!("missing integer field {field}"),
        ));
    };
    text.parse::<i32>()
        .map_err(|_| malformed(line_num, format!("invalid integer in {field}: {text:?}")))
}

pub(crate) fn parse_required_fixed_u8(
    line: &str,
    start: usize,
    end: usize,
    line_num: usize,
    field: &'static str,
) -> Result<u8, EopFileError> {
    let Some(text) = fixed_slice(line, start, end) else {
        return Err(malformed(
            line_num,
            format!("missing integer field {field}"),
        ));
    };
    text.parse::<u8>()
        .map_err(|_| malformed(line_num, format!("invalid integer in {field}: {text:?}")))
}

/// Check that a byte range in an ASCII fixed-column record contains only ASCII spaces.
pub(crate) fn require_spaces(
    line: &str,
    start: usize,
    end: usize,
    line_num: usize,
) -> Result<(), EopFileError> {
    if start >= line.len() {
        return Ok(());
    }
    let end = end.min(line.len());
    if line.as_bytes()[start..end].iter().any(|&b| b != b' ') {
        return Err(malformed(
            line_num,
            format!(
                "unexpected non-space content in reserved columns {}..={}",
                start + 1,
                end
            ),
        ));
    }
    Ok(())
}

/// Validate a Gregorian civil date `(year, month, day)` and verify that it matches `mjd_utc`.
pub(crate) fn validate_civil_matches_mjd(
    year: i32,
    month: u8,
    day: u8,
    mjd_utc: i32,
    line: usize,
) -> Result<(), EopFileError> {
    if !(1..=12).contains(&month) {
        return Err(malformed(line, format!("invalid month {month}")));
    }
    let max_day = days_in_month(i64::from(year), i64::from(month));
    if day < 1 || i64::from(day) > max_day {
        return Err(malformed(
            line,
            format!("invalid civil date {year:04}-{month:02}-{day:02}"),
        ));
    }
    let expected_mjd = julian_day_number(year, i32::from(month), i32::from(day)) - MJD_EPOCH_JDN;
    if expected_mjd != i64::from(mjd_utc) {
        return Err(malformed(
            line,
            format!(
                "civil date {year:04}-{month:02}-{day:02} gives MJD {expected_mjd}, not {mjd_utc}"
            ),
        ));
    }
    Ok(())
}

/// Resolve a civil date `(year, month, day)` from an integer UTC MJD.
///
/// Returns `None` when `mjd_utc` precedes Julian Day Number 0
/// (`i64::from(mjd_utc) + MJD_EPOCH_JDN < 0`), outside the domain of
/// [`civil_from_julian_day_number`].
pub(crate) fn civil_from_mjd(mjd_utc: i32) -> Option<(i32, u8, u8)> {
    let jdn = i64::from(mjd_utc) + MJD_EPOCH_JDN;
    if jdn < 0 {
        return None;
    }
    let (year, month, day) = civil_from_julian_day_number(jdn);
    Some((year as i32, month as u8, day as u8))
}

/// Parse an English month name or 3-letter abbreviation (case-insensitive) into `1..=12`.
pub(crate) fn parse_month_name(token: &str) -> Option<u8> {
    if token.len() < 3 || !token.is_ascii() {
        return None;
    }
    let mut prefix = [0u8; 3];
    for (dst, &src) in prefix.iter_mut().zip(token.as_bytes().iter().take(3)) {
        *dst = src.to_ascii_lowercase();
    }
    match &prefix {
        b"jan" => Some(1),
        b"feb" => Some(2),
        b"mar" => Some(3),
        b"apr" => Some(4),
        b"may" => Some(5),
        b"jun" => Some(6),
        b"jul" => Some(7),
        b"aug" => Some(8),
        b"sep" => Some(9),
        b"oct" => Some(10),
        b"nov" => Some(11),
        b"dec" => Some(12),
        _ => None,
    }
}

/// Validate a caller-supplied leap-second slice and look up `TAI - UTC` at UTC MJD `mjd_utc`.
pub(crate) fn validate_and_lookup_leap_seconds(
    leap_seconds: &[LeapSecondEntry],
) -> Result<(), EopFileError> {
    if leap_seconds.is_empty() {
        return Err(EopFileError::Conversion {
            reason: "leap-second table must not be empty".to_string(),
        });
    }
    for (idx, entry) in leap_seconds.iter().enumerate() {
        if !entry.tai_utc.is_finite() {
            return Err(EopFileError::Conversion {
                reason: "leap-second table contains a non-finite TAI-UTC offset".to_string(),
            });
        }
        if idx > 0 && entry.mjd <= leap_seconds[idx - 1].mjd {
            return Err(EopFileError::Conversion {
                reason: "leap-second table MJDs must be strictly increasing".to_string(),
            });
        }
    }
    Ok(())
}

/// Convert a UTC MJD and seconds-of-day into TDB seconds since J2000 using a
/// validated leap-second table. Standard post-1972 tables starting at MJD 41317
/// (`1972-01-01`, `10 s`) include the 1960-1971 rubber-second era; custom tables
/// starting elsewhere cover `mjd_utc >= leap_seconds[0].mjd`.
pub(crate) fn utc_mjd_to_tdb_j2000_seconds(
    mjd_utc: i32,
    seconds_of_day: f64,
    leap_seconds: &[LeapSecondEntry],
) -> Option<f64> {
    let midnight_jd = f64::from(mjd_utc) + MJD_JD_OFFSET;
    let tai_minus_utc = tai_minus_utc_on_day_with_table(
        midnight_jd,
        seconds_of_day / SECONDS_PER_DAY,
        leap_seconds,
    )
    .ok()?;
    let tai_s = ((i64::from(mjd_utc) - J2000_MJD) as f64) * SECONDS_PER_DAY
        - J2000_NOON_OFFSET_S as f64
        + seconds_of_day
        + tai_minus_utc;
    let tt_s = tai_s + TT_MINUS_TAI_S;
    let tdb_s = tdb_from_tt_j2000_seconds(tt_s);
    tdb_s.is_finite().then_some(tdb_s)
}
