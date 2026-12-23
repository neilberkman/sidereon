//! Sans-IO parsers for `leap-seconds.list` (NIST/IETF/IERS), IERS `Leap_Second.dat`,
//! and USNO `tai-utc.dat`.

use super::parse_common::{
    civil_from_mjd, decode_lines, malformed, parse_finite_f64, parse_month_name,
    validate_civil_matches_mjd, EopFileError, MJD_EPOCH_JDN,
};
use super::sha1::Sha1;
use super::LeapSecondTable;
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::astro::time::civil::MJD_JD_OFFSET;
use crate::astro::time::scales::{julian_day_number, LeapSecondEntry};

/// NTP epoch (1900-01-01 00:00:00 UTC) expressed as UTC Modified Julian Date.
const NTP_EPOCH_MJD: i64 = 15_020;
const SECONDS_PER_DAY_U64: u64 = SECONDS_PER_DAY_I64 as u64;

/// Source format of a parsed leap-second file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LeapSecondFileFormat {
    /// NIST / IETF / IANA / IERS `leap-seconds.list` (with `#h` SHA-1 checksum).
    LeapSecondsList,
    /// IERS Bulletin C `Leap_Second.dat`.
    IersLeapSecondDat,
    /// USNO `tai-utc.dat` (pre-1972 linear drift plus post-1972 integer steps).
    UsnoTaiUtcDat,
}

impl LeapSecondFileFormat {
    /// The label of this value: `leap_seconds_list`, `iers_leap_second_dat` or
    /// `usno_tai_utc_dat`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::LeapSecondsList => "leap_seconds_list",
            Self::IersLeapSecondDat => "iers_leap_second_dat",
            Self::UsnoTaiUtcDat => "usno_tai_utc_dat",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "leap_seconds_list" => Some(Self::LeapSecondsList),
            "iers_leap_second_dat" => Some(Self::IersLeapSecondDat),
            "usno_tai_utc_dat" => Some(Self::UsnoTaiUtcDat),
            _ => None,
        }
    }
}

/// Expiration state of a parsed leap-second file evaluated against a UTC date.
///
/// An expired leap-second file remains usable: callers may still inspect all
/// rows and convert them into [`LeapSecondEntry`] slices for
/// [`crate::astro::time::TimeTables`], while this status explicitly signals
/// that the file's declared validity horizon has passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LeapSecondExpirationStatus {
    /// The file's expiration date is on or after the reference UTC MJD.
    Valid {
        /// Declared expiration date as UTC MJD.
        expires_mjd: i32,
    },
    /// The file's expiration date precedes the reference UTC MJD.
    /// The table remains usable, but leap seconds after `expires_mjd` may be missing.
    Expired {
        /// Declared expiration date as UTC MJD.
        expires_mjd: i32,
        /// Whole days elapsed since `expires_mjd`.
        days_expired: i32,
    },
    /// The file format carries no expiration header (for example USNO `tai-utc.dat`).
    Unspecified,
}

/// One parsed entry from a leap-second file.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LeapSecondFileEntry {
    /// Effective UTC Modified Julian Date (00:00:00 UTC where this entry takes effect).
    pub mjd_utc: i32,
    /// Effective UTC calendar year.
    pub year: i32,
    /// Effective UTC calendar month (`1..=12`).
    pub month: u8,
    /// Effective UTC calendar day of month (`1..=31`).
    pub day: u8,
    /// Base `TAI - UTC` offset in seconds.
    ///
    /// When [`drift_rate_s_per_day`](Self::drift_rate_s_per_day) is absent or
    /// zero, this is the constant `TAI - UTC` offset from `mjd_utc` until the
    /// next entry. For pre-1972 rows in USNO `tai-utc.dat`,
    /// `TAI - UTC = tai_utc_s + (mjd - drift_ref_mjd) * drift_rate_s_per_day`.
    pub tai_utc_s: f64,
    /// NTP timestamp in seconds since 1900-01-01 00:00:00 UTC (`Some` for
    /// `leap-seconds.list`, `None` for `Leap_Second.dat` and `tai-utc.dat`).
    pub ntp_seconds: Option<u64>,
    /// Reference MJD for linear drift in USNO `tai-utc.dat` (`None` in other formats).
    pub drift_ref_mjd: Option<f64>,
    /// Linear drift rate of `TAI - UTC` in seconds per day (`Some` in USNO
    /// `tai-utc.dat`, `None` in other formats).
    pub drift_rate_s_per_day: Option<f64>,
}

/// Parsed leap-second table with expiration metadata and optional SHA-1 digest.
///
/// Expired files parse cleanly and remain usable; call
/// [`Self::is_expired_at_mjd`] or [`Self::expiration_status_at_mjd`] to check
/// whether the file's declared validity horizon precedes a given UTC date.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LeapSecondFile {
    /// Format the bytes were parsed from.
    pub format: LeapSecondFileFormat,
    /// All parsed entries in strictly increasing MJD order.
    pub entries: Vec<LeapSecondFileEntry>,
    /// Last-update NTP timestamp (`#$` line in `leap-seconds.list`), if present.
    pub updated_ntp_s: Option<u64>,
    /// Expiration NTP timestamp (`#@` line in `leap-seconds.list`), if present.
    pub expires_ntp_s: Option<u64>,
    /// Expiration date as UTC MJD, if declared by the file.
    pub expires_mjd: Option<i32>,
    /// Expiration date as UTC `(year, month, day)`, if declared by the file.
    pub expires_date: Option<(i32, u8, u8)>,
    /// Verified FIPS 180-4 SHA-1 digest words (`#h` line in `leap-seconds.list`), if present.
    pub sha1_digest: Option<[u32; 5]>,
}

impl LeapSecondFile {
    /// Return `Some(true)` if the file's declared expiration date precedes
    /// `mjd_utc`, `Some(false)` if `mjd_utc <= expires_mjd`, or `None` if the
    /// file declares no expiration date.
    #[must_use]
    pub fn is_expired_at_mjd(&self, mjd_utc: i32) -> Option<bool> {
        self.expires_mjd.map(|exp| mjd_utc > exp)
    }

    /// Return `Some(true)` if the file's declared expiration date precedes the
    /// UTC day of `jd_utc`, `Some(false)` if still within validity, or `None`
    /// if `jd_utc` is non-finite or the file declares no expiration date.
    #[must_use]
    pub fn is_expired_at_jd(&self, jd_utc: f64) -> Option<bool> {
        if !jd_utc.is_finite() {
            return None;
        }
        let exp = self.expires_mjd?;
        Some((jd_utc - MJD_JD_OFFSET).floor() > f64::from(exp))
    }

    /// Classify the file's expiration state relative to `mjd_utc`.
    #[must_use]
    pub fn expiration_status_at_mjd(&self, mjd_utc: i32) -> LeapSecondExpirationStatus {
        match self.expires_mjd {
            Some(expires_mjd) if mjd_utc > expires_mjd => LeapSecondExpirationStatus::Expired {
                expires_mjd,
                days_expired: mjd_utc.saturating_sub(expires_mjd),
            },
            Some(expires_mjd) => LeapSecondExpirationStatus::Valid { expires_mjd },
            None => LeapSecondExpirationStatus::Unspecified,
        }
    }

    /// Project constant-offset (post-1972 step) entries into [`LeapSecondEntry`]
    /// values ready for [`crate::astro::time::TimeTables::new`] and
    /// [`crate::astro::frames::Iers2010EarthOrientationProvider::new_with_leap_seconds`].
    ///
    /// Pre-1972 linear-drift segments from USNO `tai-utc.dat` (where
    /// `drift_rate_s_per_day != 0.0`) are excluded because [`LeapSecondEntry`]
    /// models step-constant offsets; use [`Self::tai_minus_utc_at_mjd`] to
    /// evaluate pre-1972 drifting segments directly.
    ///
    /// An expired file still returns all of its entries cleanly; callers can
    /// inspect [`Self::expiration_status_at_mjd`] alongside the result.
    #[must_use]
    pub fn to_leap_second_entries(&self) -> Vec<LeapSecondEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.drift_rate_s_per_day.unwrap_or(0.0) == 0.0)
            .map(|entry| LeapSecondEntry {
                mjd: entry.mjd_utc,
                tai_utc: entry.tai_utc_s,
            })
            .collect()
    }

    /// Build a [`LeapSecondTable`] summary describing the constant-step entries
    /// of this file.
    #[must_use]
    pub fn leap_second_table(&self) -> LeapSecondTable {
        let source = match self.format {
            LeapSecondFileFormat::LeapSecondsList => "parsed leap-seconds.list",
            LeapSecondFileFormat::IersLeapSecondDat => "parsed IERS Leap_Second.dat",
            LeapSecondFileFormat::UsnoTaiUtcDat => "parsed USNO tai-utc.dat",
        };
        let step_entries = self.to_leap_second_entries();
        LeapSecondTable {
            source,
            first_mjd: step_entries.first().map_or(0, |e| e.mjd),
            last_mjd: step_entries.last().map_or(0, |e| e.mjd),
            entries: step_entries.len(),
        }
    }

    /// Evaluate `TAI - UTC` in seconds at a fractional UTC MJD directly from
    /// this file's entries, including pre-1972 linear-drift segments in USNO
    /// `tai-utc.dat`.
    ///
    /// Returns `None` if `mjd_utc` is non-finite or precedes the first entry
    /// in the file.
    #[must_use]
    pub fn tai_minus_utc_at_mjd(&self, mjd_utc: f64) -> Option<f64> {
        if !mjd_utc.is_finite() {
            return None;
        }
        let first = self.entries.first()?;
        let day_floor = mjd_utc.floor();
        if day_floor < f64::from(first.mjd_utc) {
            return None;
        }
        let idx = self
            .entries
            .partition_point(|entry| f64::from(entry.mjd_utc) <= day_floor)
            .saturating_sub(1);
        let entry = &self.entries[idx];
        let value = match (entry.drift_ref_mjd, entry.drift_rate_s_per_day) {
            (Some(ref_mjd), Some(rate)) if rate != 0.0 => {
                entry.tai_utc_s + (mjd_utc - ref_mjd) * rate
            }
            _ => entry.tai_utc_s,
        };
        value.is_finite().then_some(value)
    }
}

/// Parse a NIST, IETF, IANA, or IERS `leap-seconds.list` file from raw bytes,
/// verifying its `#h` SHA-1 checksum.
///
/// The SHA-1 checksum is computed over all ASCII decimal digits appearing in
/// `#$`, `#@`, and non-comment data lines (stopping at any `#` comment on each
/// line), matching NIST's `sha-leapsec` specification. Missing or mismatched
/// `#h` lines return [`EopFileError::MissingChecksum`] or
/// [`EopFileError::ChecksumMismatch`].
///
/// Expired files parse cleanly; inspect [`LeapSecondFile::is_expired_at_mjd`]
/// or [`LeapSecondFile::expiration_status_at_mjd`] to check validity.
pub fn parse_leap_seconds_list(bytes: &[u8]) -> Result<LeapSecondFile, EopFileError> {
    let lines = decode_lines(bytes)?;
    let mut hasher = Sha1::new();
    let mut entries = Vec::new();
    let mut updated_ntp_s: Option<u64> = None;
    let mut expires_ntp_s: Option<u64> = None;
    let mut expires_from_ntp: Option<(i32, (i32, u8, u8))> = None;
    let mut comment_expires: Option<(i32, (i32, u8, u8))> = None;
    let mut declared_hash: Option<(usize, [u32; 5])> = None;

    for (line_num, line) in lines {
        if line.bytes().all(|b| b == b' ' || b == b'\t') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#h") {
            if declared_hash.is_some() {
                return Err(malformed(line_num, "duplicate #h checksum line"));
            }
            let words = parse_sha1_hex_words(rest, line_num)?;
            declared_hash = Some((line_num, words));
            continue;
        }
        if let Some(rest) = line.strip_prefix("#$") {
            if updated_ntp_s.is_some() {
                return Err(malformed(line_num, "duplicate #$ update timestamp line"));
            }
            let body = strip_inline_comment(rest);
            hash_ascii_digits(&mut hasher, body);
            let ts = parse_single_u64(body, line_num, "#$ update NTP timestamp")?;
            updated_ntp_s = Some(ts);
            continue;
        }
        if let Some(rest) = line.strip_prefix("#@") {
            if expires_ntp_s.is_some() {
                return Err(malformed(
                    line_num,
                    "duplicate #@ expiration timestamp line",
                ));
            }
            let body = strip_inline_comment(rest);
            hash_ascii_digits(&mut hasher, body);
            let ts = parse_single_u64(body, line_num, "#@ expiration NTP timestamp")?;
            let mjd_i64 = i64::try_from(ts / SECONDS_PER_DAY_U64)
                .ok()
                .and_then(|days| days.checked_add(NTP_EPOCH_MJD))
                .ok_or_else(|| malformed(line_num, "expiration NTP timestamp overflows MJD"))?;
            let mjd = i32::try_from(mjd_i64)
                .map_err(|_| malformed(line_num, "expiration MJD exceeds i32 range"))?;
            let date = civil_from_mjd(mjd).ok_or_else(|| {
                malformed(line_num, "expiration MJD precedes Julian Day Number 0")
            })?;
            expires_ntp_s = Some(ts);
            expires_from_ntp = Some((mjd, date));
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            if comment_expires.is_none() {
                comment_expires = parse_expires_comment(comment);
            }
            continue;
        }

        let body = strip_inline_comment(line);
        if body.trim().is_empty() {
            continue;
        }
        hash_ascii_digits(&mut hasher, body);

        let mut tokens = body.split_whitespace();
        let ntp_tok = tokens
            .next()
            .ok_or_else(|| malformed(line_num, "missing NTP timestamp"))?;
        let dtai_tok = tokens
            .next()
            .ok_or_else(|| malformed(line_num, "missing TAI-UTC offset"))?;
        if let Some(extra) = tokens.next() {
            return Err(malformed(
                line_num,
                format!("unexpected trailing token {extra:?}"),
            ));
        }

        let ntp_seconds: u64 = ntp_tok
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid NTP timestamp {ntp_tok:?}")))?;
        if !ntp_seconds.is_multiple_of(SECONDS_PER_DAY_U64) {
            return Err(malformed(
                line_num,
                format!("NTP timestamp {ntp_seconds} is not at UTC midnight"),
            ));
        }
        let mjd_i64 = i64::try_from(ntp_seconds / SECONDS_PER_DAY_U64)
            .ok()
            .and_then(|days| days.checked_add(NTP_EPOCH_MJD))
            .ok_or_else(|| malformed(line_num, "NTP timestamp overflows MJD"))?;
        let mjd_utc =
            i32::try_from(mjd_i64).map_err(|_| malformed(line_num, "MJD exceeds i32 range"))?;
        let tai_utc_i32: i32 = dtai_tok
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid TAI-UTC integer {dtai_tok:?}")))?;

        if let Some(prev) = entries.last() {
            let prev: &LeapSecondFileEntry = prev;
            if mjd_utc <= prev.mjd_utc {
                return Err(EopFileError::NonMonotonicEpoch {
                    line: line_num,
                    reason: format!("MJD {mjd_utc} does not follow {}", prev.mjd_utc),
                });
            }
        }

        let (year, month, day) = civil_from_mjd(mjd_utc)
            .ok_or_else(|| malformed(line_num, "MJD precedes Julian Day Number 0"))?;
        entries.push(LeapSecondFileEntry {
            mjd_utc,
            year,
            month,
            day,
            tai_utc_s: f64::from(tai_utc_i32),
            ntp_seconds: Some(ntp_seconds),
            drift_ref_mjd: None,
            drift_rate_s_per_day: None,
        });
    }

    if entries.is_empty() {
        return Err(EopFileError::Empty);
    }

    let (hash_line, expected_words) = declared_hash.ok_or(EopFileError::MissingChecksum)?;
    let computed_words = hasher.finalize();
    if computed_words != expected_words {
        return Err(EopFileError::ChecksumMismatch {
            line: hash_line,
            expected: format_sha1_words(expected_words),
            computed: format_sha1_words(computed_words),
        });
    }

    let (expires_mjd, expires_date) = match expires_from_ntp.or(comment_expires) {
        Some((mjd, date)) => (Some(mjd), Some(date)),
        None => (None, None),
    };

    Ok(LeapSecondFile {
        format: LeapSecondFileFormat::LeapSecondsList,
        entries,
        updated_ntp_s,
        expires_ntp_s,
        expires_mjd,
        expires_date,
        sha1_digest: Some(computed_words),
    })
}

/// Parse an IERS Bulletin C `Leap_Second.dat` file from raw bytes.
///
/// Expired files parse cleanly; inspect [`LeapSecondFile::is_expired_at_mjd`]
/// or [`LeapSecondFile::expiration_status_at_mjd`] to check validity.
pub fn parse_iers_leap_second_dat(bytes: &[u8]) -> Result<LeapSecondFile, EopFileError> {
    let lines = decode_lines(bytes)?;
    let mut entries = Vec::new();
    let mut expires_mjd = None;
    let mut expires_date = None;

    for (line_num, line) in lines {
        if line.bytes().all(|b| b == b' ' || b == b'\t') {
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            if expires_mjd.is_none() {
                if let Some((mjd, date)) = parse_expires_comment(comment) {
                    expires_mjd = Some(mjd);
                    expires_date = Some(date);
                }
            }
            continue;
        }

        let body = strip_inline_comment(line);
        let tokens: Vec<&str> = body.split_whitespace().collect();
        if tokens.len() != 5 {
            return Err(malformed(
                line_num,
                format!(
                    "expected 5 fields (MJD day month year TAI-UTC), found {}",
                    tokens.len()
                ),
            ));
        }

        let mjd_f = parse_finite_f64(tokens[0], line_num, "mjd")?;
        if mjd_f.fract() != 0.0 || mjd_f < f64::from(i32::MIN) || mjd_f > f64::from(i32::MAX) {
            return Err(malformed(
                line_num,
                format!("MJD must be an exact integer within i32 range, got {mjd_f}"),
            ));
        }
        let mjd_utc = mjd_f as i32;
        let day: u8 = tokens[1]
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid day {:?}", tokens[1])))?;
        let month: u8 = tokens[2]
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid month {:?}", tokens[2])))?;
        let year: i32 = tokens[3]
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid year {:?}", tokens[3])))?;
        validate_civil_matches_mjd(year, month, day, mjd_utc, line_num)?;

        let tai_utc_s = parse_finite_f64(tokens[4], line_num, "tai_utc_s")?;

        if let Some(prev) = entries.last() {
            let prev: &LeapSecondFileEntry = prev;
            if mjd_utc <= prev.mjd_utc {
                return Err(EopFileError::NonMonotonicEpoch {
                    line: line_num,
                    reason: format!("MJD {mjd_utc} does not follow {}", prev.mjd_utc),
                });
            }
        }

        entries.push(LeapSecondFileEntry {
            mjd_utc,
            year,
            month,
            day,
            tai_utc_s,
            ntp_seconds: None,
            drift_ref_mjd: None,
            drift_rate_s_per_day: None,
        });
    }

    if entries.is_empty() {
        return Err(EopFileError::Empty);
    }

    Ok(LeapSecondFile {
        format: LeapSecondFileFormat::IersLeapSecondDat,
        entries,
        updated_ntp_s: None,
        expires_ntp_s: None,
        expires_mjd,
        expires_date,
        sha1_digest: None,
    })
}

/// Parse a USNO `tai-utc.dat` file from raw bytes.
///
/// Preserves every historical pre-1972 linear-drift row (`drift_ref_mjd` and
/// `drift_rate_s_per_day`) alongside all post-1972 integer leap-second steps.
/// Tolerates the compact USNO formatting where the trailing `S` unit abuts the
/// drift-rate digits (for example `0.0011232S`).
pub fn parse_tai_utc_dat(bytes: &[u8]) -> Result<LeapSecondFile, EopFileError> {
    let lines = decode_lines(bytes)?;
    let mut entries = Vec::new();

    for (line_num, line) in lines {
        if line.bytes().all(|b| b == b' ' || b == b'\t') {
            continue;
        }
        if line.trim_start().starts_with('#') {
            continue;
        }

        let (date_part, after_jd_eq) = line
            .split_once("=JD")
            .ok_or_else(|| malformed(line_num, "missing '=JD' separator in tai-utc.dat"))?;

        let date_tokens: Vec<&str> = date_part.split_whitespace().collect();
        if date_tokens.len() != 3 {
            return Err(malformed(
                line_num,
                format!("expected 'YEAR MON DAY' before '=JD', got {date_part:?}"),
            ));
        }
        let year: i32 = date_tokens[0]
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid year {:?}", date_tokens[0])))?;
        let month = parse_month_name(date_tokens[1])
            .ok_or_else(|| malformed(line_num, format!("invalid month {:?}", date_tokens[1])))?;
        let day: u8 = date_tokens[2]
            .parse()
            .map_err(|_| malformed(line_num, format!("invalid day {:?}", date_tokens[2])))?;

        let (jd_part, after_tai_eq) = after_jd_eq
            .split_once("TAI-UTC=")
            .ok_or_else(|| malformed(line_num, "missing 'TAI-UTC=' separator in tai-utc.dat"))?;

        let jd = parse_finite_f64(jd_part, line_num, "jd")?;
        let mjd_f = jd - MJD_JD_OFFSET;
        if mjd_f.fract() != 0.0 || mjd_f < f64::from(i32::MIN) || mjd_f > f64::from(i32::MAX) {
            return Err(malformed(
                line_num,
                format!("JD {jd} does not fall on a UTC midnight MJD"),
            ));
        }
        let mjd_utc = mjd_f as i32;
        validate_civil_matches_mjd(year, month, day, mjd_utc, line_num)?;

        let (base_part, drift_part) = after_tai_eq
            .split_once('+')
            .ok_or_else(|| malformed(line_num, "missing '+' drift clause in tai-utc.dat"))?;
        let base_trimmed = base_part.trim();
        let base_num = base_trimmed
            .strip_suffix('S')
            .or_else(|| base_trimmed.strip_suffix('s'))
            .ok_or_else(|| {
                malformed(
                    line_num,
                    format!("missing 'S' unit after TAI-UTC base offset {base_trimmed:?}"),
                )
            })?;
        let tai_utc_s = parse_finite_f64(base_num, line_num, "tai_utc_s")?;

        let drift_trimmed = drift_part.trim();
        let inside_and_after = drift_trimmed
            .strip_prefix('(')
            .ok_or_else(|| malformed(line_num, "missing '(MJD - ref)' clause in tai-utc.dat"))?;
        let (paren_inner, after_paren) = inside_and_after
            .split_once(')')
            .ok_or_else(|| malformed(line_num, "unclosed '(MJD - ref)' clause in tai-utc.dat"))?;
        let paren_trimmed = paren_inner.trim();
        let after_mjd = paren_trimmed
            .strip_prefix("MJD")
            .ok_or_else(|| {
                malformed(
                    line_num,
                    format!("expected 'MJD - ref', got {paren_trimmed:?}"),
                )
            })?
            .trim();
        let ref_mjd_str = after_mjd.strip_prefix('-').ok_or_else(|| {
            malformed(line_num, format!("expected '- ref_mjd', got {after_mjd:?}"))
        })?;
        let drift_ref_mjd = parse_finite_f64(ref_mjd_str, line_num, "drift_ref_mjd")?;

        let after_paren_trimmed = after_paren.trim();
        let after_x = after_paren_trimmed
            .strip_prefix('X')
            .or_else(|| after_paren_trimmed.strip_prefix('x'))
            .ok_or_else(|| {
                malformed(
                    line_num,
                    format!("expected 'X <rate> S', got {after_paren_trimmed:?}"),
                )
            })?
            .trim();
        let rate_num = after_x
            .strip_suffix('S')
            .or_else(|| after_x.strip_suffix('s'))
            .ok_or_else(|| {
                malformed(
                    line_num,
                    format!("missing 'S' unit after drift rate {after_x:?}"),
                )
            })?;
        let drift_rate_s_per_day = parse_finite_f64(rate_num, line_num, "drift_rate_s_per_day")?;

        if let Some(prev) = entries.last() {
            let prev: &LeapSecondFileEntry = prev;
            if mjd_utc <= prev.mjd_utc {
                return Err(EopFileError::NonMonotonicEpoch {
                    line: line_num,
                    reason: format!("MJD {mjd_utc} does not follow {}", prev.mjd_utc),
                });
            }
        }

        entries.push(LeapSecondFileEntry {
            mjd_utc,
            year,
            month,
            day,
            tai_utc_s,
            ntp_seconds: None,
            drift_ref_mjd: Some(drift_ref_mjd),
            drift_rate_s_per_day: Some(drift_rate_s_per_day),
        });
    }

    if entries.is_empty() {
        return Err(EopFileError::Empty);
    }

    Ok(LeapSecondFile {
        format: LeapSecondFileFormat::UsnoTaiUtcDat,
        entries,
        updated_ntp_s: None,
        expires_ntp_s: None,
        expires_mjd: None,
        expires_date: None,
        sha1_digest: None,
    })
}

fn strip_inline_comment(s: &str) -> &str {
    match s.find('#') {
        Some(idx) => &s[..idx],
        None => s,
    }
}

fn hash_ascii_digits(hasher: &mut Sha1, s: &str) {
    let mut buf = [0u8; 64];
    let mut len = 0;
    for &b in s.as_bytes() {
        if b.is_ascii_digit() {
            buf[len] = b;
            len += 1;
            if len == buf.len() {
                hasher.update(&buf);
                len = 0;
            }
        }
    }
    if len > 0 {
        hasher.update(&buf[..len]);
    }
}

fn parse_single_u64(s: &str, line: usize, label: &str) -> Result<u64, EopFileError> {
    let mut tokens = s.split_whitespace();
    let tok = tokens
        .next()
        .ok_or_else(|| malformed(line, format!("missing {label}")))?;
    if let Some(extra) = tokens.next() {
        return Err(malformed(
            line,
            format!("unexpected trailing token {extra:?} in {label}"),
        ));
    }
    tok.parse::<u64>()
        .map_err(|_| malformed(line, format!("invalid integer {tok:?} in {label}")))
}

fn parse_sha1_hex_words(rest: &str, line: usize) -> Result<[u32; 5], EopFileError> {
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    if tokens.len() != 5 {
        return Err(malformed(
            line,
            format!("expected 5 hex words in #h line, found {}", tokens.len()),
        ));
    }
    let mut words = [0u32; 5];
    for (slot, tok) in words.iter_mut().zip(tokens) {
        if tok.is_empty() || tok.len() > 8 || !tok.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(malformed(
                line,
                format!("invalid SHA-1 hex word {tok:?} in #h line"),
            ));
        }
        *slot = u32::from_str_radix(tok, 16)
            .map_err(|_| malformed(line, format!("invalid SHA-1 hex word {tok:?}")))?;
    }
    Ok(words)
}

fn format_sha1_words(words: [u32; 5]) -> String {
    format!(
        "{:08x} {:08x} {:08x} {:08x} {:08x}",
        words[0], words[1], words[2], words[3], words[4]
    )
}

/// Extract `File expires on[: ] <day> <Month> <year>` from a `#` comment line.
fn parse_expires_comment(comment: &str) -> Option<(i32, (i32, u8, u8))> {
    let lower = comment.to_ascii_lowercase();
    let idx = lower.find("file expires on")?;
    let tail = comment[idx + "file expires on".len()..].trim_start_matches([':', ' ', '\t']);
    let mut tokens = tail.split_whitespace();
    let day: u8 = tokens.next()?.parse().ok()?;
    let month = parse_month_name(tokens.next()?)?;
    let year: i32 = tokens.next()?.parse().ok()?;
    if tokens.next().is_some() {
        return None;
    }
    let mjd_i64 = julian_day_number(year, i32::from(month), i32::from(day)) - MJD_EPOCH_JDN;
    let mjd = i32::try_from(mjd_i64).ok()?;
    validate_civil_matches_mjd(year, month, day, mjd, 0).ok()?;
    Some((mjd, (year, month, day)))
}
