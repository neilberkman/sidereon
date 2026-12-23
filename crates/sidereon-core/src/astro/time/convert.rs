//! Unified public time conversions for all caller-supplied representations.
//!
//! Timestamps arrive in many encodings: integer Unix counts, calendar fields
//! with fractional seconds, two-part Julian or Modified Julian dates, GNSS week
//! and seconds of week, and floating-point or whole seconds since J2000.
//! Writing these conversions by hand invites subtle defects such as missing the
//! `TT - GPST = 51.184 s` offset, failing to carry day fractions past `1.0`
//! during the 32.184 s window where Terrestrial Time crosses a day boundary
//! ahead of TAI, or shedding low mantissa bits by recombining split Julian
//! dates into a single `f64`.
//!
//! Every conversion in this module states its [`TimeScale`] explicitly in its
//! signature or type, uses exact integer or single-step nearest-`f64` (ties to
//! even) arithmetic with whole-day carries preserved, goes in both directions
//! where an inverse is defined, and reports invalid inputs with
//! [`TimeConversionError`] naming the offending field.
//!
//! Each conversion forms its result as one exact rational value and takes the
//! nearest `f64` of it once; its range check applies to that final value
//! after any whole-day or whole-week carry, never to an intermediate split.
//! Two kinds of result are defined by an existing engine path instead and
//! keep its bits: [`TimeScale::Tdb`], [`TimeScale::Tcg`] and
//! [`TimeScale::Tcb`] values come from the [`TimeScales`] models, which read a
//! UTC Unix microsecond as `second + microsecond / 1e6` like
//! [`crate::astro::passes::UtcInstant::try_time_scales`]; calendar seconds
//! are read as their shortest decimal like [`Instant::parse_iso8601`], with
//! the same bits except for a second so close to the end of a `23:59` UTC or
//! `02:59` GLONASST minute (within about `1e-11` s) that its nearest day
//! fraction is that of the boundary. [`instant_from_calendar`] keeps such a
//! label in its minute, where the parser gives the boundary.
//!
//! # How an extractor reads a split Julian date
//!
//! The splits this module produces sit on a `*.5` civil-midnight or `*.0`
//! Julian-noon `jd_whole` with `fraction` in `[0.0, 1.0)`. The exceptions are
//! UTC and GLONASST labels at an inserted second, which keep the engine's
//! stored form: the `:60` labels ([`instant_from_calendar`],
//! [`instant_from_julian_date_split`]) and the labels just before the end of a
//! minute named above. They are not on the two grids, and `23:59:60` UTC has
//! fraction `1.0`.
//!
//! A `*.5` or `*.0` split whose fraction is the nearest `f64` to a 0.1 ns tick
//! of its day stands for that tick in [`instant_to_calendar`],
//! [`instant_to_gnss_week_tow`], [`instant_to_j2000_seconds`],
//! [`instant_to_day_of_year`] and the `instant_to_rounded_*` functions. In
//! years `0..=9999` whole calendar, week and J2000 seconds come back exactly,
//! and so do calendar seconds with up to ten decimals. Fractional seconds of week and J2000 seconds are read as
//! the exact binary value of their `f64`, not as a decimal, and can come back
//! one unit in the last place away: GPS week 2300, `48.853` s gives
//! `48.85300000000001`.
//!
//! The whole-unit extractors (`instant_to_*unix_*`,
//! [`instant_to_whole_j2000_seconds`]) also accept a fraction that is the
//! nearest `f64` to a whole unit on a whole-unit `jd_whole`. Any other split
//! stands for the exact value of its two parts. The normalizers
//! ([`normalize_julian_date_split`], [`normalize_mjd_split`],
//! [`mjd_split_from_julian_date_split`], [`julian_date_split_from_mjd_split`],
//! [`instant_to_julian_date_split`], [`instant_to_mjd_split`]) always use the
//! exact value of the two parts.
//!
//! # `:60` labels
//!
//! The engine stores a `:60` label in two forms, both given at
//! [`instant_from_julian_date_split`]: that of [`instant_from_calendar`] and
//! the ISO 8601 parser, and that of SP3 and RINEX clock epochs. Every function
//! of this module that has the scale reads both. [`instant_to_calendar`]
//! returns the label. Counts and continuous dates cannot hold one apart from
//! the second after it, so every other extractor refuses it with
//! [`TimeConversionError::InvalidLeapSecond`]. The `instant_to_rounded_*`
//! functions count it as the second after it when called with
//! [`LeapSecondHandling::FollowingSecond`].
//!
//! The rest of the engine reads both forms as the time the label states. States,
//! clocks and orbits are on elapsed time, on which `23:59:59`, `23:59:60` and the
//! `00:00:00` after it are one second apart each. A quantity that counts days of
//! 86,400 s gives the label the value of the same fraction of the second after
//! it: [`crate::astro::time::civil::julian_date_from_instant`] and the functions
//! beside it, the date of [`crate::igs_erp::IgsErpFile::evaluate`], whose UT1 - UTC
//! steps at `00:00:00`, not at the label, and the second of day and
//! day of year in the troposphere and Klobuchar models.
//! [`ModifiedJulianDateSplit::from_instant`], the GPS coordinate functions, the
//! IONEX queries and [`crate::astro::passes::pass_instant_to_utc_epoch`] refuse
//! it. [`JulianDateSplit::to_jd`] has no scale and adds the two parts.
//!
//! The second form is a negative fraction on the boundary, less than a second
//! long, so an ordinary `:59` second written that way is read as the label. No
//! constructor that is given a civil label or a carried date writes one, and
//! [`ModifiedJulianDateSplit::to_instant`], [`Instant::from_utc_civil`],
//! [`instant_from_mjd_split`] and [`normalize_julian_date_split`] carry such a
//! fraction to the day before. [`JulianDateSplit::new`] keeps the two parts it is
//! given.
//!
//! # Guide by input kind
//!
//! | Input representation | Target / inverse | Function to call | Scale and error notes |
//! |---|---|---|---|
//! | Same-scale Unix integer seconds (`i64`) | [`Instant`] (`Nanos`) | [`instant_from_unix_seconds`] / [`instant_to_unix_seconds`] | Counts uniform 86,400 s days from `1970-01-01T00:00:00` in the supplied `scale`; no leap-second shift. Inverse rejects `:60` labels ([`TimeConversionError::InvalidLeapSecond`]) and fractional seconds ([`TimeConversionError::NotWholeUnit`]). |
//! | Same-scale Unix integer microseconds (`i64`) | [`Instant`] (`Nanos`) | [`instant_from_unix_microseconds`] / [`instant_to_unix_microseconds`] | Uniform 86,400 s days in `scale` (e.g. a UTC Unix microsecond handle kept in [`TimeScale::Utc`]). Inverse requires an exact microsecond. |
//! | Same-scale Unix integer nanoseconds (`i128`) | [`Instant`] (`Nanos`) | [`instant_from_unix_nanoseconds`] / [`instant_to_unix_nanoseconds`] | Uniform 86,400 s days in `scale`. Rejects `i128` overflow past the J2000 origin with [`TimeConversionError::OutOfRange`]. |
//! | UTC Unix integer seconds / microseconds / nanoseconds | [`Instant`] in any [`TimeScale`] (GPST, TAI, TT, GST, BDT, QZSST, GLONASST, TDB, TCG, TCB, UTC) | [`utc_unix_seconds_to_instant`] / [`utc_unix_microseconds_to_instant`] / [`utc_unix_nanoseconds_to_instant`] and [`instant_to_utc_unix_seconds`] / [`instant_to_utc_unix_microseconds`] / [`instant_to_utc_unix_nanoseconds`] | Leap-second aware. Post-1972 atomic scales (`TAI`, `TT`, `GPST`, `GST`, `BDT`, `QZSST`) use exact integer nanoseconds; 1960–1971 uses exact rational rubber-second drift into a normalized split Julian date; pre-1960 returns [`TimeConversionError::BeforeLeapSecondTable`]. Inverse rejects instants inside an inserted `:60` leap second with [`TimeConversionError::InvalidLeapSecond`]. |
//! | [`Instant`] with a finer fraction than the wanted unit, or at a `:60` label | Unix or J2000 count (`i64`) | [`instant_to_rounded_unix_seconds`], [`instant_to_rounded_unix_microseconds`], [`instant_to_rounded_utc_unix_seconds`], [`instant_to_rounded_utc_unix_microseconds`], [`instant_to_rounded_whole_j2000_seconds`] | [`TimeRounding::Nearest`] (a tie goes to the later unit) or [`TimeRounding::Floor`], once from the exact value. [`LeapSecondHandling`] refuses a `:60` label or counts it as the second after it. |
//! | UTC Unix integer seconds / microseconds / nanoseconds | [`TimeScales`] (UT1, TT, TDB, TCG, TCB) | [`TimeScales::from_utc_unix_seconds`], [`TimeScales::from_utc_unix_microseconds`], [`TimeScales::from_utc_unix_nanoseconds`] and their `_validated_with_tables` variants | Delegates to [`TimeScales::from_utc`] / [`TimeScales::from_utc_validated_with_tables`] without duplicating calendar decomposition, and refuses what they refuse: every time before 1960 and the labels skipped at the end of 1961-07-31 and 1968-01-31. |
//! | UTC Unix integer microseconds | [`crate::astro::passes::UtcInstant`] | [`crate::astro::passes::UtcInstant::from_unix_microseconds`] / [`crate::astro::passes::UtcInstant::unix_microseconds`] | The UTC time of pass, visibility and almanac searches; every `i64` is accepted. |
//! | UTC Unix integer microseconds | SGP4 [`crate::astro::sgp4::JulianDate`] | [`crate::astro::sgp4::JulianDate::from_unix_microseconds`] | Matches the SGP4 noon-anchored split used by pass prediction. |
//! | Calendar fields `(year, month, day, hour, minute, second)` with fractional `second` in any scale | [`Instant`] (`JulianDate`) and [`CalendarDateTime`] | [`instant_from_calendar`] / [`instant_to_calendar`] and [`CalendarDateTime::new`] / [`CalendarDateTime::to_instant`] / [`CalendarDateTime::from_instant`] | Validates Gregorian calendar (`0..=9999`) and per-scale minute length (`:60` accepted only on UTC / GLONASST positive leap-second boundaries, refused on continuous scales with [`TimeConversionError::InvalidLeapSecond`]). Also converts to [`TimeScales`] via [`CalendarDateTime::to_time_scales`]. |
//! | Two-part Julian date `(jd_whole, fraction)` (including single-`f64` JD as `(jd, 0.0)` and uncarried `TimeScales` fractions outside `[0, 1)`) | Normalized [`JulianDateSplit`] or [`Instant`] | [`normalize_julian_date_split`], [`instant_from_julian_date_split`], [`instant_to_julian_date_split`], and [`TimeScales::tt_julian_date_split`] / [`TimeScales::ut1_julian_date_split`] / [`TimeScales::tdb_julian_date_split`] / [`TimeScales::tcg_julian_date_split`] / [`TimeScales::tcb_julian_date_split`] | Carries whole days in exact rational arithmetic so `fraction` always lies in `[0.0, 1.0)` without recombining into a single `f64`, preserving `.5` midnight or `.0` noon anchors. [`instant_from_julian_date_split`] keeps a pair that stores a UTC or GLONASST `:60` label bit for bit; [`normalize_julian_date_split`] has no scale and must not be given one, and the inverse refuses it. Inverse also converts `InstantRepr::Nanos` to a civil-midnight split. |
//! | Two-part Modified Julian Date `(mjd_whole, fraction)` in any scale | Normalized [`ModifiedJulianDateSplit`], [`Instant`], or [`JulianDateSplit`] | [`normalize_mjd_split`], [`instant_from_mjd_split`], [`instant_to_mjd_split`], [`mjd_split_from_julian_date_split`], [`julian_date_split_from_mjd_split`] | `MJD = JD - 2_400_000.5`. Carries whole days so `mjd_whole` is an exact integer and `fraction` lies in `[0.0, 1.0)`. |
//! | Year and one-based fractional day of the year, as in a TLE epoch (UTC) | [`Instant`] | [`instant_from_day_of_year`] / [`instant_to_day_of_year`] | The day is read as its shortest decimal; days of 86,400 s. |
//! | GPS, Galileo, BeiDou, or QZSS week and seconds of week | [`Instant`] and [`GnssWeekTow`] | [`instant_from_gnss_week_tow`] / [`instant_to_gnss_week_tow`], [`instant_from_gps_week_tow`] / [`instant_to_gps_week_tow`], [`instant_from_galileo_week_tow`] / [`instant_to_galileo_week_tow`], [`instant_from_beidou_week_tow`] / [`instant_to_beidou_week_tow`] | Uses [`crate::astro::time::gnss::week_epoch_julian_day_number`]: `1980-01-06` for GPST/GST/QZSST (continuous RINEX Galileo week; broadcast week 0 at `1999-08-22` is continuous week `1024`) and `2006-01-01` for BDT. Carries/borrows `tow_s` exactly; rejects dates before week 0, weeks above `u32::MAX`, and non-GNSS scales. |
//! | Binary64 J2000 seconds (`f64`) | Civil-midnight [`JulianDateSplit`] and [`Instant`] | [`split_julian_date_from_binary_j2000_seconds`], [`instant_from_j2000_seconds`], [`instant_to_j2000_seconds`] | Splits the exact binary64 value at the opening `.5` civil midnight with the nearest binary64 day fraction (ties to even), matching [`crate::astro::time::ExactEpoch::split_julian_date`] on whole and dyadic seconds. Inverse handles both `JulianDate` and `Nanos`. |
//! | Exact whole J2000 seconds (`i64`) | [`Instant`] (`JulianDate` or `Nanos`) | [`instant_from_whole_j2000_seconds`] / [`instant_to_whole_j2000_seconds`] | Noon-anchored split matching [`crate::astro::time::split_julian_date_from_j2000_seconds`]. Inverse recovers exact whole seconds from both `Nanos` and split Julian dates (`*.0` or `*.5` anchors) with zero tolerance; rejects fractional seconds with [`TimeConversionError::NotWholeUnit`]. |
//! | Split Julian date (`*.0` or `*.5`) to continuous J2000 seconds (legacy float order) | `f64` | [`crate::astro::time::j2000_seconds_from_split`] / [`crate::astro::time::split_julian_date_add_seconds`] | Existing engine helpers for SGP4/SP3 scalar-second arithmetic; use [`instant_to_j2000_seconds`] for single-step exact reduction of any [`Instant`]. |
//! | ISO 8601 / RFC 3339 strings | [`Instant`] / [`crate::astro::time::Iso8601DateTime`] | [`Instant::parse_iso8601`] / [`Instant::to_iso8601_full_precision`] | Scale-explicit parser and formatter with UTC offset validation and leap-second support. |
//! | CCSDS CDS / CUC binary time codes | [`Instant`] | [`Instant::from_ccsds_cds`] / [`Instant::to_ccsds_cds`], [`Instant::from_ccsds_cuc`] / [`Instant::to_ccsds_cuc`] | CCSDS 301.0-B-4 binary codecs. |
//! | Scale-dependent GPS coordinate seconds or days | [`Instant`] | [`crate::astro::time::GpsCoordSeconds`] / [`crate::astro::time::GpsCoordDays`] | Continuous coordinates from `1980-01-06T00:00:00` in any scale. |
//! | Two-part UTC <-> TAI quasi-Julian dates | `[f64; 2]` | [`crate::astro::time::utc_to_tai_jd`] / [`crate::astro::time::tai_to_utc_jd`] | ERFA 2.0.1 two-part UTC/TAI conversion preserving part order. |
//! | Attosecond decimal labels / exact binary offsets | [`crate::astro::time::ExactEpoch`] / [`crate::astro::time::ExactEpochQuery`] | [`crate::astro::time::ExactEpoch::from_civil`], [`crate::astro::time::ExactEpoch::from_binary_j2000_seconds`] | Exact difference arithmetic before a single conversion to `f64`. |
//! | RTKLIB whole + fractional seconds | [`crate::astro::time::RtklibEpoch`] | [`crate::astro::time::RtklibEpoch::new`], [`crate::astro::time::RtklibEpoch::from_civil`] | Continuous J2000 whole-plus-fraction representation for RTKLIB pipelines. |

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use super::civil::{
    civil_from_j2000_seconds, civil_from_julian_day_number, days_in_month,
    exact_j2000_seconds_of_split, exact_seconds_of_split_parts, split_civil_label,
    split_julian_date_from_j2000_seconds, stored_leap_label, LeapSecond, StoredLeapLabel,
    J2000_JULIAN_DAY_NUMBER, J2000_MIDNIGHT_JD, J2000_NOON_OFFSET_S, MJD_EPOCH_JDN, MJD_JD_OFFSET,
};
use super::eop::{CoverageError, TimeScaleInputErrorKind, Validated, ValidityMode};
use super::exact::nearest_ratio;
use super::gnss::week_epoch_julian_day_number;
use super::gps_coord::{ModifiedJulianDateSplit, GPS_EPOCH_TO_J2000_WHOLE_S, MJD_EPOCH_TWICE_JD};
use super::iso8601::{
    f64_to_rational, fraction_reaches_minute_end, rational_to_f64_nearest, scale_minute_end_s,
    skipped_day_window_s,
};
use super::model::{GnssWeekTow, Instant, InstantRepr, JulianDateSplit, TimeModelError, TimeScale};
use super::scales::{
    embedded_leap_seconds, invert_rubber_second_tai_mjd, julian_day_number,
    rubber_second_tai_minus_utc_rational, tcb_to_tdb_jd, tcg_to_tt_jd, tt_from_tdb_j2000_seconds,
    utc_day_last_minute_end_s_at_jd, utc_minute_end_s, RubberSecondTaiInverse, TimeScales,
    TimeTables, EMBEDDED_UTC_START_MJD,
};
use crate::astro::constants::time::{
    BDT_MINUS_TAI_S, GPST_MINUS_TAI_S, J2000_JD, SECONDS_PER_DAY, SECONDS_PER_DAY_I64,
    SECONDS_PER_WEEK, SECONDS_PER_WEEK_I64, TT_MINUS_TAI_S,
};
use crate::astro::math::fast_math::two_sum;
use crate::validate::ValidCivil;

/// Julian Date of the Unix epoch (`1970-01-01T00:00:00`).
pub const UNIX_EPOCH_JD: f64 = 2_440_587.5;

/// Modified Julian Date of the Unix epoch (`1970-01-01T00:00:00`).
pub const UNIX_EPOCH_MJD: i32 = 40_587;

/// Integer Julian Day Number of the Unix epoch calendar day (`1970-01-01`).
pub const UNIX_EPOCH_JDN: i64 = 2_440_588;

/// Continuous seconds from the Unix epoch (`1970-01-01T00:00:00`) to J2000
/// (`2000-01-01T12:00:00`).
pub const J2000_UNIX_SECONDS: i64 = 946_728_000;

/// Julian Date of the BeiDou week-0 epoch (`2006-01-01T00:00:00 BDT`).
pub const BDT_EPOCH_JD: f64 = 2_453_736.5;

/// Modified Julian Date of the BeiDou week-0 epoch (`2006-01-01T00:00:00 BDT`).
pub const BDT_EPOCH_MJD: i32 = 53_736;

/// Integer Julian Day Number of the BeiDou week-0 calendar day (`2006-01-01`).
pub const BDT_EPOCH_JDN: i64 = 2_453_737;

/// Continuous seconds from J2000 (`2000-01-01T12:00:00`) to the BeiDou week-0
/// epoch (`2006-01-01T00:00:00`).
pub const J2000_TO_BDT_EPOCH_WHOLE_S: i64 =
    (BDT_EPOCH_JDN - J2000_JULIAN_DAY_NUMBER) * SECONDS_PER_DAY_I64 - J2000_NOON_OFFSET_S;

const NANOS_PER_SECOND: i128 = 1_000_000_000;
const NANOS_PER_MICROSECOND: i128 = 1_000;
const MICROSECONDS_PER_SECOND: i128 = 1_000_000;
const NANOS_PER_DAY: i128 = SECONDS_PER_DAY_I64 as i128 * NANOS_PER_SECOND;
const NANOS_PER_HALF_DAY: i128 = NANOS_PER_DAY / 2;
const MICROSECONDS_PER_DAY: i128 = SECONDS_PER_DAY_I64 as i128 * MICROSECONDS_PER_SECOND;
const SECONDS_PER_WEEK_I128: i128 = SECONDS_PER_WEEK_I64 as i128;
const NANOS_PER_WEEK: i128 = SECONDS_PER_WEEK_I128 * NANOS_PER_SECOND;

const J2000_UNIX_MICROSECONDS: i128 = J2000_UNIX_SECONDS as i128 * MICROSECONDS_PER_SECOND;
const J2000_UNIX_NANOS: i128 = J2000_UNIX_SECONDS as i128 * NANOS_PER_SECOND;
const GPS_EPOCH_TO_J2000_S: i128 = GPS_EPOCH_TO_J2000_WHOLE_S as i128;
const J2000_TO_BDT_EPOCH_S: i128 = J2000_TO_BDT_EPOCH_WHOLE_S as i128;

/// Exact integer nanoseconds for `TT - TAI = 32.184 s`.
const TT_MINUS_TAI_NANOS: i128 = 32_184_000_000;
const GPST_MINUS_TAI_NANOS: i128 = -(GPST_MINUS_TAI_S as i128) * NANOS_PER_SECOND;
const BDT_MINUS_TAI_NANOS: i128 = -(BDT_MINUS_TAI_S as i128) * NANOS_PER_SECOND;
const GLONASST_MINUS_UTC_S: i128 = 10_800;
const GLONASST_MINUS_UTC_NANOS: i128 = GLONASST_MINUS_UTC_S * NANOS_PER_SECOND;

/// Maximum whole-day magnitude that keeps `jd_whole` exact on both the `*.0`
/// integer-day and `*.5` half-day grids (`2^50` days).
const MAX_EXACT_DAYS: i64 = 1_i64 << 50;

const TENTH_NS_PER_SECOND: i64 = 10_000_000_000;
const TENTH_NS_PER_DAY: i64 = SECONDS_PER_DAY_I64 * TENTH_NS_PER_SECOND;
const TENTH_NS_PER_HALF_DAY: i64 = TENTH_NS_PER_DAY / 2;

/// True when `jdn as f64 - 0.5` lies within `[-MAX_EXACT_DAYS, MAX_EXACT_DAYS]`.
#[inline]
const fn is_valid_half_day_jdn(jdn: i64) -> bool {
    jdn > -MAX_EXACT_DAYS && jdn <= MAX_EXACT_DAYS
}

/// Earliest UTC date in the embedded leap-second / rubber-second table.
const EARLIEST_UTC_TABLE_LABEL: &str = "1960-01-01T00:00:00 UTC";

/// Unix seconds of `1960-01-01T00:00:00 UTC` (`MJD 36934`).
const UTC_TABLE_START_UNIX_SECONDS: i128 =
    (EMBEDDED_UTC_START_MJD as i128 - UNIX_EPOCH_MJD as i128) * SECONDS_PER_DAY_I64 as i128;
const UTC_TABLE_START_UNIX_NANOS: i128 = UTC_TABLE_START_UNIX_SECONDS * NANOS_PER_SECOND;

/// JDN of `0000-01-01` and `9999-12-31` in the proleptic Gregorian calendar.
const MIN_CIVIL_JDN: i64 = 1_721_060;
const MAX_CIVIL_JDN: i64 = 5_373_484;

/// Maximum UTC Unix nanosecond inside proleptic Gregorian years `0..=9999`
/// (`9999-12-31T23:59:59.999_999_999 UTC`).
const MAX_UTC_CIVIL_UNIX_NANOS: i128 =
    (MAX_CIVIL_JDN - UNIX_EPOCH_JDN + 1) as i128 * NANOS_PER_DAY - 1;

/// `86_400 = 2^7 * 675`: whole-second scaling constants for `two_sum`.
const SEC_DAY_SCALE: f64 = 128.0;
const SEC_DAY_SCALE_I128: i128 = 128;
const SEC_PER_SCALED_DAY: i128 = 675;

/// `86_400_000_000 = 2^13 * 10_546_875`: whole-microsecond scaling constants.
const US_DAY_SCALE: f64 = 8_192.0;
const US_DAY_SCALE_I128: i128 = 8_192;
const US_PER_SCALED_DAY: i128 = 10_546_875;

/// `86_400_000_000_000 = 2^16 * 1_318_359_375`: whole-nanosecond scaling constants.
const NS_DAY_SCALE: f64 = 65_536.0;
const NS_DAY_SCALE_I128: i128 = 65_536;
const NS_PER_SCALED_DAY: i128 = 1_318_359_375;

/// Power-of-two day magnitudes just above `i128::MAX / units_per_day`:
/// below each bound, `sum * day_scale` stays well under `2^127`, so integral
/// products cast to `i128` without loss and `checked_mul` enforces the exact
/// `i128` range limit.
const JD_SUM_LIMIT_SECONDS_I128: f64 = (1_u128 << 111) as f64;
const JD_SUM_LIMIT_MICROS_I128: f64 = (1_u128 << 91) as f64;
const JD_SUM_LIMIT_NANOS_I128: f64 = (1_u128 << 81) as f64;

/// Error returned by the unified public time conversion functions.
///
/// Every variant carries the offending `field` name (also returned by
/// [`Self::field`]) so callers can diagnose and report invalid inputs without
/// parsing error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TimeConversionError {
    /// A floating-point input field was `NaN` or infinite.
    #[error("time conversion field `{field}` is not finite")]
    NotFinite {
        /// Stable name of the offending field.
        field: &'static str,
    },
    /// A numeric or calendar field fell outside its valid domain or
    /// representable range.
    #[error("time conversion field `{field}` is out of range: {reason}")]
    OutOfRange {
        /// Stable name of the offending field.
        field: &'static str,
        /// Stable explanation of the domain limit.
        reason: &'static str,
    },
    /// A leap-second label (`:60`) was supplied for a scale or date that has
    /// none, a skipped pre-1972 UTC label was supplied, or an instant falling
    /// inside an inserted leap second was converted to a representation that
    /// cannot encode `:60` distinctly.
    #[error("invalid leap second for field `{field}` in scale {scale:?}: {reason}")]
    InvalidLeapSecond {
        /// Stable name of the offending field.
        field: &'static str,
        /// Time scale of the conversion.
        scale: TimeScale,
        /// Stable explanation of why the leap second was rejected.
        reason: &'static str,
    },
    /// A conversion requiring the leap-second table received an instant before
    /// the earliest epoch covered by the table (`1960-01-01T00:00:00 UTC`).
    #[error("time conversion field `{field}` precedes the leap-second table ({earliest})")]
    BeforeLeapSecondTable {
        /// Stable name of the offending field.
        field: &'static str,
        /// Earliest instant covered by the table.
        earliest: &'static str,
    },
    /// The supplied [`TimeScale`] is not valid for the requested conversion
    /// (for example, requesting GNSS week and seconds of week for UTC or TAI).
    #[error("unsupported time scale {scale:?} for field `{field}`: {reason}")]
    UnsupportedScale {
        /// Stable name of the offending field.
        field: &'static str,
        /// Rejected time scale.
        scale: TimeScale,
        /// Stable explanation of why `scale` is unsupported here.
        reason: &'static str,
    },
    /// An exact whole-unit extractor received an instant carrying a nonzero
    /// fractional remainder below the requested unit.
    #[error("time conversion field `{field}` is not an exact whole unit: {reason}")]
    NotWholeUnit {
        /// Stable name of the offending field.
        field: &'static str,
        /// Stable explanation of the fractional remainder.
        reason: &'static str,
    },
}

impl TimeConversionError {
    /// Returns the stable name of the offending input field.
    #[must_use]
    pub const fn field(&self) -> &'static str {
        match *self {
            Self::NotFinite { field }
            | Self::OutOfRange { field, .. }
            | Self::InvalidLeapSecond { field, .. }
            | Self::BeforeLeapSecondTable { field, .. }
            | Self::UnsupportedScale { field, .. }
            | Self::NotWholeUnit { field, .. } => field,
        }
    }
}

/// Scale-tagged proleptic Gregorian calendar fields with a fractional second.
///
/// The calendar covers proleptic Gregorian years `0..=9999`. Continuous scales
/// (`TAI`, `TT`, `TCG`, `TDB`, `TCB`, `GPST`, `GST`, `BDT`, `QZSST`) accept
/// `second` in `[0.0, 60.0)`. `UTC` and `GLONASST` accept `:60` only on days
/// and minutes where the engine's leap-second table defines an inserted second
/// (`23:59:60` UTC or `02:59:60` GLONASST) and reject skipped pre-1972 labels.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{CalendarDateTime, TimeScale};
///
/// let cal = CalendarDateTime::new(TimeScale::Gpst, 2020, 6, 24, 12, 34, 56.125).unwrap();
/// let instant = cal.to_instant().unwrap();
/// let back = CalendarDateTime::from_instant(instant).unwrap();
/// assert_eq!(back, cal);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CalendarDateTime {
    /// Time scale in which these calendar fields are read.
    pub scale: TimeScale,
    /// Proleptic Gregorian year (`0..=9999`).
    pub year: i32,
    /// Month (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=days_in_month(year, month)`).
    pub day: u8,
    /// Hour of day (`0..=23`).
    pub hour: u8,
    /// Minute of hour (`0..=59`).
    pub minute: u8,
    /// Second of minute, including fractional part.
    pub second: f64,
}

impl CalendarDateTime {
    /// Validate and construct a scale-tagged [`CalendarDateTime`].
    pub fn new(
        scale: TimeScale,
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: f64,
    ) -> Result<Self, TimeConversionError> {
        if !second.is_finite() {
            return Err(TimeConversionError::NotFinite { field: "second" });
        }
        if !(0..=9999).contains(&year) {
            return Err(TimeConversionError::OutOfRange {
                field: "year",
                reason: "must lie in 0..=9999",
            });
        }
        if !(1..=12).contains(&month) {
            return Err(TimeConversionError::OutOfRange {
                field: "month",
                reason: "must lie in 1..=12",
            });
        }
        let max_day = days_in_month(i64::from(year), i64::from(month)) as u8;
        if day < 1 || day > max_day {
            return Err(TimeConversionError::OutOfRange {
                field: "day",
                reason: "invalid day for calendar year and month",
            });
        }
        if hour > 23 {
            return Err(TimeConversionError::OutOfRange {
                field: "hour",
                reason: "must lie in 0..=23",
            });
        }
        if minute > 59 {
            return Err(TimeConversionError::OutOfRange {
                field: "minute",
                reason: "must lie in 0..=59",
            });
        }
        if second < 0.0 {
            return Err(TimeConversionError::OutOfRange {
                field: "second",
                reason: "must be non-negative",
            });
        }

        validate_calendar_second(scale, year, month, day, hour, minute, second)?;

        Ok(Self {
            scale,
            year,
            month,
            day,
            hour,
            minute,
            second: if second == 0.0 { 0.0 } else { second },
        })
    }

    /// Convert these calendar fields into a scale-tagged [`Instant`].
    ///
    /// Uses the engine's civil-midnight split representation (exact nearest
    /// binary64 day fraction from the shortest decimal reading of `second`,
    /// preserving `:60` UTC and GLONASST leap labels distinctly).
    pub fn to_instant(self) -> Result<Instant, TimeConversionError> {
        let valid = Self::new(
            self.scale,
            self.year,
            self.month,
            self.day,
            self.hour,
            self.minute,
            self.second,
        )?;
        let civil = ValidCivil {
            year: i64::from(valid.year),
            month: u32::from(valid.month),
            day: u32::from(valid.day),
            hour: u32::from(valid.hour),
            minute: u32::from(valid.minute),
            second: valid.second,
        };
        let mut split = split_civil_label(civil, valid.scale).map_err(map_time_model_error)?;
        if valid.scale == TimeScale::Utc && valid.hour == 23 && valid.minute == 59 {
            let minute_end = scale_minute_end_s(
                valid.scale,
                valid.year,
                valid.month,
                valid.day,
                valid.hour,
                valid.minute,
            );
            if minute_end < 60.0 && fraction_reaches_minute_end(split.fraction, 86_340, minute_end)
            {
                split = JulianDateSplit {
                    jd_whole: split.jd_whole + 1.0,
                    fraction: 0.0,
                };
            }
        } else if valid.scale == TimeScale::Glonasst && valid.hour == 2 && valid.minute == 59 {
            let minute_end = scale_minute_end_s(
                valid.scale,
                valid.year,
                valid.month,
                valid.day,
                valid.hour,
                valid.minute,
            );
            if minute_end < 60.0 && fraction_reaches_minute_end(split.fraction, 10_740, minute_end)
            {
                split = JulianDateSplit {
                    jd_whole: split.jd_whole,
                    fraction: 0.125,
                };
            }
        }
        if valid.scale != TimeScale::Utc && split.fraction >= 1.0 {
            split = JulianDateSplit {
                jd_whole: split.jd_whole + 1.0,
                fraction: 0.0,
            };
        }
        Ok(Instant::from_julian_date(valid.scale, split))
    }

    /// Extract scale-tagged calendar fields from an [`Instant`].
    ///
    /// Handles both [`InstantRepr::JulianDate`] (including `:60` UTC and
    /// GLONASST leap labels in both stored forms and arbitrary valid anchors) and
    /// [`InstantRepr::Nanos`].
    pub fn from_instant(instant: Instant) -> Result<Self, TimeConversionError> {
        instant_to_calendar(instant)
    }

    /// Resolve [`TimeScales`] from these calendar fields using the embedded
    /// leap-second and UT1 tables.
    pub fn to_time_scales(self) -> Result<TimeScales, CoverageError> {
        TimeScales::from_scale(
            self.scale,
            self.year,
            i32::from(self.month),
            i32::from(self.day),
            i32::from(self.hour),
            i32::from(self.minute),
            self.second,
        )
    }

    /// Resolve [`TimeScales`] using caller-supplied leap-second and UT1 tables
    /// under [`ValidityMode::Strict`].
    pub fn to_time_scales_with_tables(
        self,
        tables: TimeTables<'_>,
    ) -> Result<TimeScales, CoverageError> {
        TimeScales::from_scale_with_tables(
            self.scale,
            self.year,
            i32::from(self.month),
            i32::from(self.day),
            i32::from(self.hour),
            i32::from(self.minute),
            self.second,
            tables,
        )
    }

    /// Resolve [`TimeScales`] using caller-supplied tables and an explicit
    /// [`ValidityMode`].
    pub fn to_time_scales_validated_with_tables(
        self,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Validated<TimeScales>, CoverageError> {
        TimeScales::from_scale_validated_with_tables(
            self.scale,
            self.year,
            i32::from(self.month),
            i32::from(self.day),
            i32::from(self.hour),
            i32::from(self.minute),
            self.second,
            mode,
            tables,
        )
    }
}

fn validate_calendar_second(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: f64,
) -> Result<(), TimeConversionError> {
    match scale {
        TimeScale::Utc => {
            if second >= 61.0 {
                return Err(TimeConversionError::OutOfRange {
                    field: "second",
                    reason: "must be below 61.0",
                });
            }
            let minute_end = utc_minute_end_s(
                year,
                i32::from(month),
                i32::from(day),
                i32::from(hour),
                i32::from(minute),
            );
            if second >= minute_end {
                let reason = if minute_end < 60.0 {
                    "UTC label was skipped by a pre-1972 negative step"
                } else if second >= 60.0 {
                    "no positive UTC leap second at this minute"
                } else {
                    "exceeds UTC minute length"
                };
                return Err(TimeConversionError::InvalidLeapSecond {
                    field: "second",
                    scale,
                    reason,
                });
            }
            Ok(())
        }
        TimeScale::Glonasst => {
            if second >= 61.0 {
                return Err(TimeConversionError::OutOfRange {
                    field: "second",
                    reason: "must be below 61.0",
                });
            }
            let (utc_y, utc_m, utc_d, utc_h) = if hour < 3 {
                let prev_jdn = julian_day_number(year, i32::from(month), i32::from(day)) - 1;
                let (py, pm, pd) = civil_from_julian_day_number(prev_jdn);
                (py as i32, pm as i32, pd as i32, i32::from(hour) + 21)
            } else {
                (year, i32::from(month), i32::from(day), i32::from(hour) - 3)
            };
            let minute_end = utc_minute_end_s(utc_y, utc_m, utc_d, utc_h, i32::from(minute));
            if second >= minute_end {
                let reason = if minute_end < 60.0 {
                    "GLONASST label was skipped by a pre-1972 negative step"
                } else {
                    "no positive GLONASST leap second at this minute"
                };
                return Err(TimeConversionError::InvalidLeapSecond {
                    field: "second",
                    scale,
                    reason,
                });
            }
            Ok(())
        }
        _ => {
            if second >= 61.0 {
                return Err(TimeConversionError::OutOfRange {
                    field: "second",
                    reason: "must lie in [0.0, 60.0)",
                });
            }
            if second >= 60.0 {
                return Err(TimeConversionError::InvalidLeapSecond {
                    field: "second",
                    scale,
                    reason: "continuous time scale has no leap seconds",
                });
            }
            Ok(())
        }
    }
}

fn map_time_model_error(err: TimeModelError) -> TimeConversionError {
    let TimeModelError::InvalidInput { field, reason } = err;
    if reason.contains("finite") {
        TimeConversionError::NotFinite { field }
    } else {
        TimeConversionError::OutOfRange { field, reason }
    }
}

// ---------------------------------------------------------------------------
// 1. Same-scale integer Unix timestamps <-> Instant
// ---------------------------------------------------------------------------

/// Construct an [`Instant`] in `scale` from integer Unix seconds since
/// `1970-01-01T00:00:00` in `scale` (uniform 86,400-second days; no leap-second
/// shift).
///
/// Every `i64` Unix second is exact in [`InstantRepr::Nanos`].
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     instant_from_unix_seconds, instant_to_unix_seconds, TimeScale, J2000_UNIX_SECONDS,
/// };
///
/// let inst = instant_from_unix_seconds(TimeScale::Tai, J2000_UNIX_SECONDS).unwrap();
/// assert_eq!(instant_to_unix_seconds(inst).unwrap(), J2000_UNIX_SECONDS);
/// ```
pub fn instant_from_unix_seconds(
    scale: TimeScale,
    unix_seconds: i64,
) -> Result<Instant, TimeConversionError> {
    let j2000_s = i128::from(unix_seconds) - i128::from(J2000_UNIX_SECONDS);
    let nanos = j2000_s
        .checked_mul(NANOS_PER_SECOND)
        .ok_or(TimeConversionError::OutOfRange {
            field: "unix_seconds",
            reason: "overflows J2000 i128 nanoseconds",
        })?;
    Ok(Instant::from_nanos(scale, nanos))
}

/// Construct an [`Instant`] in `scale` from integer Unix microseconds since
/// `1970-01-01T00:00:00` in `scale` (uniform 86,400-second days; no leap-second
/// shift).
///
/// Every `i64` Unix microsecond is exact in [`InstantRepr::Nanos`].
pub fn instant_from_unix_microseconds(
    scale: TimeScale,
    unix_microseconds: i64,
) -> Result<Instant, TimeConversionError> {
    let j2000_us = i128::from(unix_microseconds) - J2000_UNIX_MICROSECONDS;
    let nanos =
        j2000_us
            .checked_mul(NANOS_PER_MICROSECOND)
            .ok_or(TimeConversionError::OutOfRange {
                field: "unix_microseconds",
                reason: "overflows J2000 i128 nanoseconds",
            })?;
    Ok(Instant::from_nanos(scale, nanos))
}

/// Construct an [`Instant`] in `scale` from integer Unix nanoseconds since
/// `1970-01-01T00:00:00` in `scale` (uniform 86,400-second days; no leap-second
/// shift).
///
/// Returns [`TimeConversionError::OutOfRange`] if subtracting the J2000 origin
/// (`946_728_000_000_000_000 ns`) underflows `i128`.
pub fn instant_from_unix_nanoseconds(
    scale: TimeScale,
    unix_nanoseconds: i128,
) -> Result<Instant, TimeConversionError> {
    let nanos =
        unix_nanoseconds
            .checked_sub(J2000_UNIX_NANOS)
            .ok_or(TimeConversionError::OutOfRange {
                field: "unix_nanoseconds",
                reason: "underflows J2000 i128 nanoseconds",
            })?;
    Ok(Instant::from_nanos(scale, nanos))
}

/// Extract exact integer Unix seconds since `1970-01-01T00:00:00` in
/// `instant.scale`.
///
/// No time-scale shift is applied. Refuses `:60` leap-second labels
/// ([`TimeConversionError::InvalidLeapSecond`]), non-finite splits
/// ([`TimeConversionError::NotFinite`]), fractional instants
/// ([`TimeConversionError::NotWholeUnit`]), and values outside `i64`
/// ([`TimeConversionError::OutOfRange`]).
pub fn instant_to_unix_seconds(instant: Instant) -> Result<i64, TimeConversionError> {
    let j2000_s = instant_to_whole_j2000_seconds_i128(instant)?;
    let unix_s = j2000_s.checked_add(i128::from(J2000_UNIX_SECONDS)).ok_or(
        TimeConversionError::OutOfRange {
            field: "instant",
            reason: "exceeds i64 Unix seconds range",
        },
    )?;
    i64::try_from(unix_s).map_err(|_| TimeConversionError::OutOfRange {
        field: "instant",
        reason: "exceeds i64 Unix seconds range",
    })
}

/// Extract exact integer Unix microseconds since `1970-01-01T00:00:00` in
/// `instant.scale`.
///
/// No time-scale shift is applied. Refuses `:60` leap-second labels, non-finite
/// splits, sub-microsecond remainders, and values outside `i64`.
pub fn instant_to_unix_microseconds(instant: Instant) -> Result<i64, TimeConversionError> {
    let j2000_us = instant_to_whole_j2000_microseconds_i128(instant)?;
    let unix_us =
        j2000_us
            .checked_add(J2000_UNIX_MICROSECONDS)
            .ok_or(TimeConversionError::OutOfRange {
                field: "instant",
                reason: "exceeds i64 Unix microseconds range",
            })?;
    i64::try_from(unix_us).map_err(|_| TimeConversionError::OutOfRange {
        field: "instant",
        reason: "exceeds i64 Unix microseconds range",
    })
}

/// Extract exact integer Unix nanoseconds since `1970-01-01T00:00:00` in
/// `instant.scale`.
///
/// No time-scale shift is applied. Refuses `:60` leap-second labels, non-finite
/// splits, sub-nanosecond remainders, and values outside `i128`.
pub fn instant_to_unix_nanoseconds(instant: Instant) -> Result<i128, TimeConversionError> {
    let j2000_ns = instant_to_whole_j2000_nanoseconds_i128(instant)?;
    j2000_ns
        .checked_add(J2000_UNIX_NANOS)
        .ok_or(TimeConversionError::OutOfRange {
            field: "instant",
            reason: "exceeds i128 Unix nanoseconds range",
        })
}

// ---------------------------------------------------------------------------
// 2. Cross-scale UTC integer Unix timestamps <-> Instant in any TimeScale
// ---------------------------------------------------------------------------

/// Convert UTC Unix integer seconds (`1970-01-01T00:00:00 UTC`) into an
/// [`Instant`] in `target_scale`, applying the embedded leap-second table where
/// `target_scale` requires one.
///
/// - For [`TimeScale::Utc`], no leap-second table is needed.
/// - For [`TimeScale::Glonasst`], adds the fixed +3 hour (`10_800 s`) advance.
/// - For atomic scales ([`TimeScale::Tai`], [`TimeScale::Tt`],
///   [`TimeScale::Gpst`], [`TimeScale::Gst`], [`TimeScale::Bdt`],
///   [`TimeScale::Qzsst`]):
///   - Before `1960-01-01T00:00:00 UTC`, returns
///     [`TimeConversionError::BeforeLeapSecondTable`].
///   - From `1972-01-01T00:00:00 UTC` onward, `TAI - UTC` is an exact integer
///     and the result is exact integer [`InstantRepr::Nanos`] (including
///     `TT - TAI = 32.184 s = 32_184_000_000 ns`).
///   - In the `1960–1971` rubber-second era, evaluates the exact rational
///     piecewise-linear `TAI - UTC` offset into a normalized civil-midnight
///     [`JulianDateSplit`].
/// - For coordinate scales ([`TimeScale::Tdb`], [`TimeScale::Tcg`],
///   [`TimeScale::Tcb`]), resolves through [`TimeScales::from_utc`] (requiring
///   years `1960..=9999`) and normalizes the split Julian date.
pub fn utc_unix_seconds_to_instant(
    target_scale: TimeScale,
    utc_unix_seconds: i64,
) -> Result<Instant, TimeConversionError> {
    let unix_ns = i128::from(utc_unix_seconds) * NANOS_PER_SECOND;
    utc_unix_nanos_to_instant_with_field(target_scale, unix_ns, "utc_unix_seconds")
}

/// Convert UTC Unix integer microseconds (`1970-01-01T00:00:00 UTC`) into an
/// [`Instant`] in `target_scale`, applying the embedded leap-second table where
/// `target_scale` requires one.
///
/// See [`utc_unix_seconds_to_instant`] for scale, pre-1972, and error rules.
pub fn utc_unix_microseconds_to_instant(
    target_scale: TimeScale,
    utc_unix_microseconds: i64,
) -> Result<Instant, TimeConversionError> {
    let unix_ns = i128::from(utc_unix_microseconds) * NANOS_PER_MICROSECOND;
    utc_unix_nanos_to_instant_with_field(target_scale, unix_ns, "utc_unix_microseconds")
}

/// Convert UTC Unix integer nanoseconds (`1970-01-01T00:00:00 UTC`) into an
/// [`Instant`] in `target_scale`, applying the embedded leap-second table where
/// `target_scale` requires one.
///
/// See [`utc_unix_seconds_to_instant`] for scale, pre-1972, and error rules.
pub fn utc_unix_nanoseconds_to_instant(
    target_scale: TimeScale,
    utc_unix_nanoseconds: i128,
) -> Result<Instant, TimeConversionError> {
    utc_unix_nanos_to_instant_with_field(target_scale, utc_unix_nanoseconds, "utc_unix_nanoseconds")
}

fn utc_unix_nanos_to_instant_with_field(
    target_scale: TimeScale,
    utc_unix_ns: i128,
    field: &'static str,
) -> Result<Instant, TimeConversionError> {
    match target_scale {
        TimeScale::Utc => {
            let j2000_ns = utc_unix_ns.checked_sub(J2000_UNIX_NANOS).ok_or(
                TimeConversionError::OutOfRange {
                    field,
                    reason: "underflows J2000 i128 nanoseconds",
                },
            )?;
            Ok(Instant::from_nanos(TimeScale::Utc, j2000_ns))
        }
        TimeScale::Glonasst => {
            let net_shift = J2000_UNIX_NANOS - GLONASST_MINUS_UTC_NANOS;
            let j2000_ns =
                utc_unix_ns
                    .checked_sub(net_shift)
                    .ok_or(TimeConversionError::OutOfRange {
                        field,
                        reason: "underflows J2000 i128 nanoseconds",
                    })?;
            Ok(Instant::from_nanos(TimeScale::Glonasst, j2000_ns))
        }
        TimeScale::Tai
        | TimeScale::Tt
        | TimeScale::Gpst
        | TimeScale::Gst
        | TimeScale::Bdt
        | TimeScale::Qzsst => {
            if utc_unix_ns < UTC_TABLE_START_UNIX_NANOS {
                return Err(TimeConversionError::BeforeLeapSecondTable {
                    field,
                    earliest: EARLIEST_UTC_TABLE_LABEL,
                });
            }
            let leaps = embedded_leap_seconds();
            let post_1972_unix_ns =
                (i128::from(leaps[0].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
            if utc_unix_ns >= post_1972_unix_ns {
                let utc_mjd = utc_unix_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD);
                let tai_minus_utc_s = post_1972_tai_minus_utc_i128(utc_mjd);
                let scale_minus_tai_ns = fixed_scale_minus_tai_nanos(target_scale);
                let offset_ns = tai_minus_utc_s * NANOS_PER_SECOND + scale_minus_tai_ns;
                let net_shift = J2000_UNIX_NANOS - offset_ns;
                let j2000_ns =
                    utc_unix_ns
                        .checked_sub(net_shift)
                        .ok_or(TimeConversionError::OutOfRange {
                            field,
                            reason: "overflows J2000 i128 nanoseconds",
                        })?;
                return Ok(Instant::from_nanos(target_scale, j2000_ns));
            }

            // 1960–1971 rubber-second era: exact rational TAI-UTC and offset.
            if pre_1972_skipped_window(utc_unix_ns).is_some() {
                return Err(TimeConversionError::InvalidLeapSecond {
                    field,
                    scale: TimeScale::Utc,
                    reason: "UTC label was skipped by a pre-1972 negative step",
                });
            }
            let utc_mjd =
                (utc_unix_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD)) as i32;
            let rem_ns = utc_unix_ns.rem_euclid(NANOS_PER_DAY);
            let fd = BigRational::new(rem_ns.into(), NANOS_PER_DAY.into());
            let tai_minus_utc_s = rubber_second_tai_minus_utc_rational(utc_mjd, &fd).ok_or(
                TimeConversionError::BeforeLeapSecondTable {
                    field,
                    earliest: EARLIEST_UTC_TABLE_LABEL,
                },
            )?;
            let scale_minus_tai_s = BigRational::new(
                fixed_scale_minus_tai_nanos(target_scale).into(),
                NANOS_PER_SECOND.into(),
            );
            let total_offset_days = (tai_minus_utc_s + scale_minus_tai_s)
                / BigRational::from_integer(SECONDS_PER_DAY_I64.into());
            let target_mjd_days =
                BigRational::from_integer(i64::from(utc_mjd).into()) + fd + total_offset_days;
            let split = julian_split_from_mjd_rational(&target_mjd_days, field)?;
            Ok(Instant::from_julian_date(target_scale, split))
        }
        TimeScale::Tdb | TimeScale::Tcg | TimeScale::Tcb => {
            if utc_unix_ns < UTC_TABLE_START_UNIX_NANOS {
                return Err(TimeConversionError::BeforeLeapSecondTable {
                    field,
                    earliest: EARLIEST_UTC_TABLE_LABEL,
                });
            }
            let split = utc_unix_nanos_to_coord_split(target_scale, utc_unix_ns, field)?;
            Ok(Instant::from_julian_date(target_scale, split))
        }
    }
}

/// Convert an [`Instant`] in any [`TimeScale`] to exact UTC Unix integer
/// seconds (`1970-01-01T00:00:00 UTC`).
///
/// Applies the leap-second table when `instant.scale` is atomic or coordinate.
/// Refuses instants before `1960-01-01T00:00:00 UTC`
/// ([`TimeConversionError::BeforeLeapSecondTable`]), instants inside an
/// inserted UTC `:60` leap second ([`TimeConversionError::InvalidLeapSecond`]),
/// and instants that are not an exact whole UTC second
/// ([`TimeConversionError::NotWholeUnit`]).
pub fn instant_to_utc_unix_seconds(instant: Instant) -> Result<i64, TimeConversionError> {
    let utc_ns = instant_to_utc_unix_nanos_for_unit(instant, NANOS_PER_SECOND)?;
    let utc_s = utc_ns / NANOS_PER_SECOND;
    i64::try_from(utc_s).map_err(|_| TimeConversionError::OutOfRange {
        field: "instant",
        reason: "exceeds i64 UTC Unix seconds range",
    })
}

/// Convert an [`Instant`] in any [`TimeScale`] to exact UTC Unix integer
/// microseconds (`1970-01-01T00:00:00 UTC`).
///
/// See [`instant_to_utc_unix_seconds`] for scale, leap-second, and exact-unit
/// rules.
pub fn instant_to_utc_unix_microseconds(instant: Instant) -> Result<i64, TimeConversionError> {
    let utc_ns = instant_to_utc_unix_nanos_for_unit(instant, NANOS_PER_MICROSECOND)?;
    let utc_us = utc_ns / NANOS_PER_MICROSECOND;
    i64::try_from(utc_us).map_err(|_| TimeConversionError::OutOfRange {
        field: "instant",
        reason: "exceeds i64 UTC Unix microseconds range",
    })
}

/// Convert an [`Instant`] in any [`TimeScale`] to exact UTC Unix integer
/// nanoseconds (`1970-01-01T00:00:00 UTC`).
///
/// See [`instant_to_utc_unix_seconds`] for scale, leap-second, and exact-unit
/// rules.
pub fn instant_to_utc_unix_nanoseconds(instant: Instant) -> Result<i128, TimeConversionError> {
    instant_to_utc_unix_nanos_for_unit(instant, 1)
}

fn instant_to_utc_unix_nanos_for_unit(
    instant: Instant,
    unit_ns: i128,
) -> Result<i128, TimeConversionError> {
    match instant.scale {
        TimeScale::Utc => {
            let unix_ns = match unit_ns {
                NANOS_PER_SECOND => i128::from(instant_to_unix_seconds(instant)?) * unit_ns,
                NANOS_PER_MICROSECOND => {
                    i128::from(instant_to_unix_microseconds(instant)?) * unit_ns
                }
                _ => instant_to_unix_nanoseconds(instant)?,
            };
            Ok(unix_ns)
        }
        TimeScale::Glonasst => {
            let glonass_ns = match unit_ns {
                NANOS_PER_SECOND => {
                    let net_shift_s = i128::from(J2000_UNIX_SECONDS) - GLONASST_MINUS_UTC_S;
                    instant_to_whole_j2000_seconds_i128(instant)?
                        .checked_add(net_shift_s)
                        .and_then(|v| v.checked_mul(NANOS_PER_SECOND))
                        .ok_or(TimeConversionError::OutOfRange {
                            field: "instant",
                            reason: "exceeds UTC Unix range",
                        })?
                }
                NANOS_PER_MICROSECOND => {
                    let net_shift_us =
                        J2000_UNIX_MICROSECONDS - GLONASST_MINUS_UTC_S * MICROSECONDS_PER_SECOND;
                    instant_to_whole_j2000_microseconds_i128(instant)?
                        .checked_add(net_shift_us)
                        .and_then(|v| v.checked_mul(NANOS_PER_MICROSECOND))
                        .ok_or(TimeConversionError::OutOfRange {
                            field: "instant",
                            reason: "exceeds UTC Unix range",
                        })?
                }
                _ => {
                    let net_shift_ns = J2000_UNIX_NANOS - GLONASST_MINUS_UTC_NANOS;
                    instant_to_whole_j2000_nanoseconds_i128(instant)?
                        .checked_add(net_shift_ns)
                        .ok_or(TimeConversionError::OutOfRange {
                            field: "instant",
                            reason: "exceeds UTC Unix range",
                        })?
                }
            };
            Ok(glonass_ns)
        }
        TimeScale::Tai
        | TimeScale::Tt
        | TimeScale::Gpst
        | TimeScale::Gst
        | TimeScale::Bdt
        | TimeScale::Qzsst => atomic_instant_to_utc_unix_nanos(instant, unit_ns),
        TimeScale::Tdb | TimeScale::Tcg | TimeScale::Tcb => {
            coordinate_instant_to_utc_unix_nanos(instant, unit_ns)
        }
    }
}

fn atomic_instant_to_utc_unix_nanos(
    instant: Instant,
    unit_ns: i128,
) -> Result<i128, TimeConversionError> {
    let scale_minus_tai_ns = fixed_scale_minus_tai_nanos(instant.scale);
    let leaps = embedded_leap_seconds();
    let post_1972_midnight_j2000_ns =
        (i128::from(leaps[0].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY - J2000_UNIX_NANOS;
    let post_1972_scale_j2000_ns = post_1972_midnight_j2000_ns
        + (leaps[0].tai_utc as i128) * NANOS_PER_SECOND
        + scale_minus_tai_ns;

    // Exact integer path when instant is Nanos in the post-1972 integer
    // leap-second era; compare in scale J2000 nanoseconds and apply one
    // combined net shift so values up to i128::MAX never overflow transiently.
    if let InstantRepr::Nanos(j2000_ns) = instant.repr {
        if j2000_ns >= post_1972_scale_j2000_ns {
            let utc_ns = post_1972_scale_j2000_ns_to_utc_unix_ns(
                j2000_ns,
                scale_minus_tai_ns,
                instant.scale,
            )?;
            if utc_ns.rem_euclid(unit_ns) != 0 {
                return Err(TimeConversionError::NotWholeUnit {
                    field: "instant",
                    reason: "instant has a fractional remainder below the requested UTC unit",
                });
            }
            return Ok(utc_ns);
        }
        // Pre-1972 Nanos instant: invert in exact rational arithmetic without
        // intermediate i128 overflow or underflow.
        let tai_unix_ns_bi =
            BigInt::from(j2000_ns) + BigInt::from(J2000_UNIX_NANOS - scale_minus_tai_ns);
        let tai_mjd_days = BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into())
            + BigRational::new(tai_unix_ns_bi, NANOS_PER_DAY.into());
        return pre_1972_tai_mjd_to_utc_unix_nanos(&tai_mjd_days, instant, unit_ns);
    }

    let InstantRepr::JulianDate(split) = instant.repr else {
        unreachable!()
    };
    validate_split_finite(split)?;

    // Fast exact post-1972 path if the split names a whole nanosecond/microsecond/second.
    let j2000_ns_opt = match unit_ns {
        NANOS_PER_SECOND if scale_minus_tai_ns % NANOS_PER_SECOND == 0 => {
            instant_to_whole_j2000_seconds_i128(instant)
                .ok()
                .and_then(|s| s.checked_mul(NANOS_PER_SECOND))
        }
        NANOS_PER_MICROSECOND if scale_minus_tai_ns % NANOS_PER_MICROSECOND == 0 => {
            instant_to_whole_j2000_microseconds_i128(instant)
                .ok()
                .and_then(|u| u.checked_mul(NANOS_PER_MICROSECOND))
        }
        _ => instant_to_whole_j2000_nanoseconds_i128(instant).ok(),
    };
    if let Some(j2000_ns) = j2000_ns_opt {
        if j2000_ns >= post_1972_scale_j2000_ns {
            let utc_ns = post_1972_scale_j2000_ns_to_utc_unix_ns(
                j2000_ns,
                scale_minus_tai_ns,
                instant.scale,
            )?;
            if utc_ns.rem_euclid(unit_ns) != 0 {
                return Err(TimeConversionError::NotWholeUnit {
                    field: "instant",
                    reason: "instant has a fractional remainder below the requested UTC unit",
                });
            }
            return Ok(utc_ns);
        }
    }

    // Exact rational TAI MJD days for pre-1972 rubber-second era or general split.
    let instant_jd_rat = split_jd_rational(split);
    let mjd_epoch = BigRational::new(MJD_EPOCH_TWICE_JD.into(), 2.into());
    let tai_mjd_days = &instant_jd_rat
        - &mjd_epoch
        - BigRational::new(scale_minus_tai_ns.into(), NANOS_PER_DAY.into());

    let post_1972_tai_mjd = BigRational::from_integer(i64::from(leaps[0].mjd).into())
        + BigRational::new((leaps[0].tai_utc as i64).into(), SECONDS_PER_DAY_I64.into());
    if tai_mjd_days >= post_1972_tai_mjd {
        let tai_unix_days =
            &tai_mjd_days - BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into());
        let tai_unix_ns_rat = tai_unix_days * BigRational::from_integer(NANOS_PER_DAY.into());
        let half = BigRational::new(1.into(), 2.into());
        let nearest_tai_ns = (&tai_unix_ns_rat + half)
            .floor()
            .to_integer()
            .to_i128()
            .ok_or(TimeConversionError::OutOfRange {
                field: "instant",
                reason: "exceeds i128 TAI Unix nanoseconds range",
            })?;
        match post_1972_tai_unix_ns_to_utc_unix_ns(nearest_tai_ns, instant.scale) {
            Ok(cand_utc_ns) => {
                if cand_utc_ns.rem_euclid(unit_ns) == 0
                    && matches_atomic_candidate(instant, &instant_jd_rat, cand_utc_ns)
                {
                    return Ok(cand_utc_ns);
                }
            }
            Err(TimeConversionError::InvalidLeapSecond { .. }) => {
                // If floor is inside the leap second, report InvalidLeapSecond;
                // if floor sits just before the leap second (within 0.5 ns),
                // check whether this is TimeScales::tt_instant() of `:60.0`.
                let floor_tai_ns = tai_unix_ns_rat.floor().to_integer().to_i128().ok_or(
                    TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "exceeds i128 TAI Unix nanoseconds range",
                    },
                )?;
                let floor_utc_ns =
                    post_1972_tai_unix_ns_to_utc_unix_ns(floor_tai_ns, instant.scale)?;
                if instant.scale == TimeScale::Tt
                    && matches_tt_leap_start(instant, &instant_jd_rat, floor_utc_ns)
                {
                    return Err(TimeConversionError::InvalidLeapSecond {
                        field: "instant",
                        scale: instant.scale,
                        reason: "instant falls inside an inserted UTC leap second",
                    });
                }
                return Err(TimeConversionError::NotWholeUnit {
                    field: "instant",
                    reason: "instant does not name an exact whole UTC unit",
                });
            }
            Err(err) => return Err(err),
        }
        let floor_tai_ns = tai_unix_ns_rat.floor().to_integer().to_i128().ok_or(
            TimeConversionError::OutOfRange {
                field: "instant",
                reason: "exceeds i128 TAI Unix nanoseconds range",
            },
        )?;
        let _ = post_1972_tai_unix_ns_to_utc_unix_ns(floor_tai_ns, instant.scale)?;
        return Err(TimeConversionError::NotWholeUnit {
            field: "instant",
            reason: "instant does not name an exact whole UTC unit",
        });
    }

    pre_1972_tai_mjd_to_utc_unix_nanos(&tai_mjd_days, instant, unit_ns)
}

fn pre_1972_tai_mjd_to_utc_unix_nanos(
    tai_mjd_days: &BigRational,
    instant: Instant,
    unit_ns: i128,
) -> Result<i128, TimeConversionError> {
    let instant_jd_rat = exact_instant_jd_rational(instant)?;
    let utc_mjd_days = match invert_rubber_second_tai_mjd(tai_mjd_days) {
        RubberSecondTaiInverse::BeforeTable => {
            if UTC_TABLE_START_UNIX_NANOS.rem_euclid(unit_ns) == 0
                && matches_atomic_candidate(instant, &instant_jd_rat, UTC_TABLE_START_UNIX_NANOS)
            {
                return Ok(UTC_TABLE_START_UNIX_NANOS);
            }
            return Err(TimeConversionError::BeforeLeapSecondTable {
                field: "instant",
                earliest: EARLIEST_UTC_TABLE_LABEL,
            });
        }
        RubberSecondTaiInverse::InPositiveStep { next_utc_mjd } => {
            let next_utc_ns =
                (i128::from(next_utc_mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
            for cand_ns in [next_utc_ns, next_utc_ns - unit_ns] {
                if cand_ns >= UTC_TABLE_START_UNIX_NANOS
                    && cand_ns.rem_euclid(unit_ns) == 0
                    && matches_atomic_candidate(instant, &instant_jd_rat, cand_ns)
                {
                    return Ok(cand_ns);
                }
            }
            return Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                scale: instant.scale,
                reason: "instant falls inside a pre-1972 UTC positive step",
            });
        }
        RubberSecondTaiInverse::UtcMjdDays(u) => u,
        RubberSecondTaiInverse::Post1972 => {
            return Err(TimeConversionError::NotWholeUnit {
                field: "instant",
                reason: "instant does not name an exact whole UTC unit",
            });
        }
    };
    let utc_unix_units_rat = (utc_mjd_days
        - BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into()))
        * BigRational::new(NANOS_PER_DAY.into(), unit_ns.into());
    let half = BigRational::new(1.into(), 2.into());
    let candidate = (utc_unix_units_rat + half)
        .floor()
        .to_integer()
        .to_i128()
        .ok_or(TimeConversionError::OutOfRange {
            field: "instant",
            reason: "exceeds UTC Unix range",
        })?;
    let utc_ns = candidate
        .checked_mul(unit_ns)
        .ok_or(TimeConversionError::OutOfRange {
            field: "instant",
            reason: "exceeds i128 UTC Unix nanoseconds range",
        })?;
    if utc_ns >= UTC_TABLE_START_UNIX_NANOS {
        if let Some((_, skip_end)) = pre_1972_skipped_window(utc_ns) {
            if skip_end.rem_euclid(unit_ns) == 0
                && matches_atomic_candidate(instant, &instant_jd_rat, skip_end)
            {
                return Ok(skip_end);
            }
        } else if matches_atomic_candidate(instant, &instant_jd_rat, utc_ns) {
            return Ok(utc_ns);
        }
    }
    if instant.scale == TimeScale::Tt
        && matches!(instant.repr, InstantRepr::JulianDate(_))
        && matches_tt_leap_start(instant, &instant_jd_rat, utc_ns.saturating_sub(1))
    {
        return Err(TimeConversionError::InvalidLeapSecond {
            field: "instant",
            scale: instant.scale,
            reason: "instant falls inside a pre-1972 UTC positive step",
        });
    }
    Err(TimeConversionError::NotWholeUnit {
        field: "instant",
        reason: "instant does not name an exact whole UTC unit",
    })
}

/// Where a coordinate-scale instant falls among the whole UTC units.
enum CoordinateUtc {
    /// The instant is the image of this whole unit, in Unix nanoseconds.
    Exact(i128),
    /// Strictly between the images of two neighbouring units.
    Between(i128, i128),
    /// After the image of `9999-12-31T23:59:59.999_999_999 UTC` and before
    /// that of the following midnight.
    AfterLastNanosecond,
    /// Inside the inserted second that ends this Julian day number.
    InLeapSecond(i64),
}

fn coordinate_instant_to_utc_unix_nanos(
    instant: Instant,
    unit_ns: i128,
) -> Result<i128, TimeConversionError> {
    match locate_coordinate_instant(instant, unit_ns)? {
        CoordinateUtc::Exact(utc_ns) => Ok(utc_ns),
        CoordinateUtc::Between(..) | CoordinateUtc::AfterLastNanosecond => {
            Err(TimeConversionError::NotWholeUnit {
                field: "instant",
                reason: "instant does not name an exact whole UTC unit",
            })
        }
        CoordinateUtc::InLeapSecond(jdn) => {
            let post_1972 = jdn - MJD_EPOCH_JDN >= i64::from(embedded_leap_seconds()[0].mjd);
            Err(TimeConversionError::InvalidLeapSecond {
                field: "instant",
                scale: instant.scale,
                reason: if post_1972 {
                    "instant falls inside an inserted UTC leap second"
                } else {
                    "instant falls inside a pre-1972 UTC positive step"
                },
            })
        }
    }
}

fn locate_coordinate_instant(
    instant: Instant,
    unit_ns: i128,
) -> Result<CoordinateUtc, TimeConversionError> {
    let target_rat = exact_instant_jd_rational(instant)?;

    // Exact lower boundary check against 1960-01-01T00:00:00 UTC.
    let start_split =
        utc_unix_nanos_to_coord_split(instant.scale, UTC_TABLE_START_UNIX_NANOS, "instant")?;
    let start_rat = split_jd_rational(start_split);
    if instant_matches_jd_rational(instant, &target_rat, &start_rat) {
        return Ok(CoordinateUtc::Exact(UTC_TABLE_START_UNIX_NANOS));
    }
    if target_rat < start_rat {
        return Err(TimeConversionError::BeforeLeapSecondTable {
            field: "instant",
            earliest: EARLIEST_UTC_TABLE_LABEL,
        });
    }

    // Exact upper boundary check against 9999-12-31T23:59:59.999_999_999 UTC
    // and the opening of year 10000 (`10000-01-01T00:00:00 UTC`).
    let end_split =
        utc_unix_nanos_to_coord_split(instant.scale, MAX_UTC_CIVIL_UNIX_NANOS, "instant")?;
    let end_rat = split_jd_rational(end_split);
    if instant_matches_jd_rational(instant, &target_rat, &end_rat) {
        if unit_ns == 1 {
            return Ok(CoordinateUtc::Exact(MAX_UTC_CIVIL_UNIX_NANOS));
        }
        return Ok(CoordinateUtc::Between(
            MAX_UTC_CIVIL_UNIX_NANOS.div_euclid(unit_ns) * unit_ns,
            MAX_UTC_CIVIL_UNIX_NANOS + 1,
        ));
    }
    if target_rat > end_rat {
        let last_tai_utc = embedded_leap_seconds().last().map_or(0.0, |e| e.tai_utc);
        let tt_10k_single = 0.5 + (last_tai_utc + TT_MINUS_TAI_S) / SECONDS_PER_DAY;
        let tt_10k_two_step = (0.5 * SECONDS_PER_DAY + last_tai_utc) / SECONDS_PER_DAY
            + TT_MINUS_TAI_S / SECONDS_PER_DAY;
        let start_10k_rat = split_jd_rational(coordinate_split_for_tt_split(
            instant.scale,
            MAX_CIVIL_JDN as f64,
            tt_10k_single,
            "instant",
        )?);
        let start_10k_two_step_rat = split_jd_rational(coordinate_split_for_tt_split(
            instant.scale,
            MAX_CIVIL_JDN as f64,
            tt_10k_two_step,
            "instant",
        )?);
        let end_plus_1ns_rat = &end_rat + BigRational::new(1.into(), NANOS_PER_DAY.into());
        if target_rat >= start_10k_rat
            || target_rat >= start_10k_two_step_rat
            || target_rat >= end_plus_1ns_rat
            || instant_matches_jd_rational(instant, &target_rat, &start_10k_rat)
            || instant_matches_jd_rational(instant, &target_rat, &start_10k_two_step_rat)
            || instant_matches_jd_rational(instant, &target_rat, &end_plus_1ns_rat)
        {
            return Err(TimeConversionError::OutOfRange {
                field: "instant",
                reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
            });
        }
        return Ok(CoordinateUtc::AfterLastNanosecond);
    }

    let min_unit = UTC_TABLE_START_UNIX_NANOS.div_euclid(unit_ns);
    let max_unit = MAX_UTC_CIVIL_UNIX_NANOS.div_euclid(unit_ns);
    let max_unit_ns = max_unit * unit_ns;
    let max_unit_rat = if max_unit_ns == MAX_UTC_CIVIL_UNIX_NANOS {
        end_rat
    } else {
        split_jd_rational(utc_unix_nanos_to_coord_split(
            instant.scale,
            max_unit_ns,
            "instant",
        )?)
    };
    if instant_matches_jd_rational(instant, &target_rat, &max_unit_rat) {
        return Ok(CoordinateUtc::Exact(max_unit_ns));
    }
    if target_rat > max_unit_rat {
        return Ok(CoordinateUtc::Between(
            max_unit_ns,
            MAX_UTC_CIVIL_UNIX_NANOS + 1,
        ));
    }

    // Seed the monotonic search with a rough UTC estimate that never fails
    // early at leap-second or positive-step boundaries.
    let approx_utc_ns = approx_coordinate_utc_unix_nanos(instant.scale, &target_rat);
    let base_unit = approx_utc_ns.div_euclid(unit_ns).clamp(min_unit, max_unit);
    let initial_span = (5_000_000 / unit_ns).max(2);

    // Bracket target_rat strictly inside (f(lo), f(hi)) with valid non-skipped units.
    let mut step = initial_span;
    let mut lo = snap_unit_down_valid((base_unit - step).max(min_unit), unit_ns);
    while lo > min_unit {
        let lo_ns = lo * unit_ns;
        let cand_rat = split_jd_rational(utc_unix_nanos_to_coord_split(
            instant.scale,
            lo_ns,
            "instant",
        )?);
        if instant_matches_jd_rational(instant, &target_rat, &cand_rat) {
            return Ok(CoordinateUtc::Exact(lo_ns));
        }
        if cand_rat < target_rat {
            break;
        }
        step = step.saturating_mul(2);
        lo = snap_unit_down_valid((lo - step).max(min_unit), unit_ns);
    }

    step = initial_span;
    let mut hi = snap_unit_up_valid((base_unit + step).min(max_unit), unit_ns);
    while hi < max_unit {
        let hi_ns = hi * unit_ns;
        let cand_rat = split_jd_rational(utc_unix_nanos_to_coord_split(
            instant.scale,
            hi_ns,
            "instant",
        )?);
        if instant_matches_jd_rational(instant, &target_rat, &cand_rat) {
            return Ok(CoordinateUtc::Exact(hi_ns));
        }
        if cand_rat > target_rat {
            break;
        }
        step = step.saturating_mul(2);
        hi = snap_unit_up_valid((hi + step).min(max_unit), unit_ns);
    }

    // Binary search maintaining f(lo) < target_rat < f(hi) with valid lo < hi.
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let mid_ns = mid * unit_ns;
        if let Some((skip_start, skip_end)) = pre_1972_skipped_window(mid_ns) {
            let before_skip = (skip_start - 1).div_euclid(unit_ns);
            let after_skip = skip_end / unit_ns;
            if before_skip > lo {
                let ns = before_skip * unit_ns;
                let cand_rat =
                    split_jd_rational(utc_unix_nanos_to_coord_split(instant.scale, ns, "instant")?);
                if instant_matches_jd_rational(instant, &target_rat, &cand_rat) {
                    return Ok(CoordinateUtc::Exact(ns));
                }
                if cand_rat < target_rat {
                    lo = before_skip;
                } else {
                    hi = before_skip;
                    continue;
                }
            }
            if after_skip < hi {
                let ns = after_skip * unit_ns;
                let cand_rat =
                    split_jd_rational(utc_unix_nanos_to_coord_split(instant.scale, ns, "instant")?);
                if instant_matches_jd_rational(instant, &target_rat, &cand_rat) {
                    return Ok(CoordinateUtc::Exact(ns));
                }
                if cand_rat < target_rat {
                    lo = after_skip;
                } else {
                    hi = after_skip;
                }
            } else {
                break;
            }
            continue;
        }
        let cand_rat = split_jd_rational(utc_unix_nanos_to_coord_split(
            instant.scale,
            mid_ns,
            "instant",
        )?);
        if instant_matches_jd_rational(instant, &target_rat, &cand_rat) {
            return Ok(CoordinateUtc::Exact(mid_ns));
        }
        if cand_rat < target_rat {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // No exact unit matched: check whether (lo, hi) straddles an inserted UTC
    // leap second or pre-1972 positive step and target_rat falls inside it.
    let lo_day = (lo * unit_ns).div_euclid(NANOS_PER_DAY);
    let hi_day = (hi * unit_ns).div_euclid(NANOS_PER_DAY);
    if lo_day < hi_day {
        let prev_jdn = lo_day as i64 + UNIX_EPOCH_JDN;
        let (py, pm, pd) = civil_from_julian_day_number(prev_jdn);
        if utc_minute_end_s(py as i32, pm as i32, pd as i32, 23, 59) > 60.0 {
            let leap_start_split = coordinate_split_for_utc_civil(
                instant.scale,
                (py as i32, pm as i32, pd as i32, 23, 59, 60.0),
                "instant",
            )?;
            let leap_start_rat = split_jd_rational(leap_start_split);
            if target_rat >= leap_start_rat
                || instant_matches_jd_rational(instant, &target_rat, &leap_start_rat)
            {
                return Ok(CoordinateUtc::InLeapSecond(prev_jdn));
            }
        }
    }

    Ok(CoordinateUtc::Between(lo * unit_ns, hi * unit_ns))
}

fn pre_1972_skipped_window(utc_ns: i128) -> Option<(i128, i128)> {
    const SKIP_1961_START: i128 =
        (37_511 - UNIX_EPOCH_MJD as i128) * NANOS_PER_DAY + 86_399_950_000_000;
    const SKIP_1961_END: i128 = (37_512 - UNIX_EPOCH_MJD as i128) * NANOS_PER_DAY;
    const SKIP_1968_START: i128 =
        (39_886 - UNIX_EPOCH_MJD as i128) * NANOS_PER_DAY + 86_399_900_000_000;
    const SKIP_1968_END: i128 = (39_887 - UNIX_EPOCH_MJD as i128) * NANOS_PER_DAY;
    if (SKIP_1961_START..SKIP_1961_END).contains(&utc_ns) {
        Some((SKIP_1961_START, SKIP_1961_END))
    } else if (SKIP_1968_START..SKIP_1968_END).contains(&utc_ns) {
        Some((SKIP_1968_START, SKIP_1968_END))
    } else {
        None
    }
}

fn snap_unit_down_valid(unit: i128, unit_ns: i128) -> i128 {
    if let Some((skip_start, _)) = pre_1972_skipped_window(unit * unit_ns) {
        (skip_start - 1).div_euclid(unit_ns)
    } else {
        unit
    }
}

fn snap_unit_up_valid(unit: i128, unit_ns: i128) -> i128 {
    if let Some((_, skip_end)) = pre_1972_skipped_window(unit * unit_ns) {
        skip_end / unit_ns
    } else {
        unit
    }
}

fn split_jd_rational(split: JulianDateSplit) -> BigRational {
    f64_to_rational(split.jd_whole) + f64_to_rational(split.fraction)
}

fn exact_instant_jd_rational(instant: Instant) -> Result<BigRational, TimeConversionError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => Ok(BigRational::from_integer(J2000_JULIAN_DAY_NUMBER.into())
            + BigRational::new(nanos.into(), NANOS_PER_DAY.into())),
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            Ok(split_jd_rational(split))
        }
    }
}

fn split_same_bits(a: JulianDateSplit, b: JulianDateSplit) -> bool {
    (a.jd_whole + 0.0).to_bits() == (b.jd_whole + 0.0).to_bits()
        && (a.fraction + 0.0).to_bits() == (b.fraction + 0.0).to_bits()
}

fn rational_jd_to_canonical_split(
    jd_rat: &BigRational,
    half_anchor: bool,
) -> Option<JulianDateSplit> {
    if half_anchor {
        let half = BigRational::new(1.into(), 2.into());
        let shifted = jd_rat + half;
        let floored = shifted.floor();
        let mut jdn = floored.to_integer().to_i64()?;
        let rem = shifted - floored;
        let mut frac = rational_to_f64_nearest(&rem);
        if frac >= 1.0 {
            jdn = jdn.checked_add(1)?;
            frac = 0.0;
        } else if frac == 0.0 {
            frac = 0.0;
        }
        if !is_valid_half_day_jdn(jdn) {
            return None;
        }
        Some(JulianDateSplit {
            jd_whole: jdn as f64 - 0.5,
            fraction: frac,
        })
    } else {
        let floored = jd_rat.floor();
        let mut whole = floored.to_integer().to_i64()?;
        let rem = jd_rat - floored;
        let mut frac = rational_to_f64_nearest(&rem);
        if frac >= 1.0 {
            whole = whole.checked_add(1)?;
            frac = 0.0;
        } else if frac == 0.0 {
            frac = 0.0;
        }
        if whole.unsigned_abs() > MAX_EXACT_DAYS as u64 {
            return None;
        }
        Some(JulianDateSplit {
            jd_whole: whole as f64 + 0.0,
            fraction: frac,
        })
    }
}

fn instant_matches_jd_rational(
    instant: Instant,
    instant_rat: &BigRational,
    cand_rat: &BigRational,
) -> bool {
    if instant_rat == cand_rat {
        return true;
    }
    if let InstantRepr::JulianDate(split) = instant.repr {
        let is_half = split.jd_whole.fract().abs() == 0.5;
        let is_int = split.jd_whole.fract() == 0.0;
        if (is_half || is_int)
            && split.jd_whole.abs() <= MAX_EXACT_DAYS as f64
            && (0.0..1.0).contains(&split.fraction)
        {
            if let Some(expected) = rational_jd_to_canonical_split(cand_rat, is_half) {
                return split_same_bits(split, expected);
            }
        }
    }
    false
}

fn exact_atomic_jd_rational(scale: TimeScale, utc_ns: i128) -> Option<BigRational> {
    if utc_ns < UTC_TABLE_START_UNIX_NANOS || pre_1972_skipped_window(utc_ns).is_some() {
        return None;
    }
    let scale_minus_tai_ns = fixed_scale_minus_tai_nanos(scale);
    let leaps = embedded_leap_seconds();
    let post_1972_unix_ns = (i128::from(leaps[0].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
    let mjd_epoch = BigRational::new(MJD_EPOCH_TWICE_JD.into(), 2.into());
    if utc_ns >= post_1972_unix_ns {
        let utc_mjd = utc_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD);
        let tai_minus_utc_s = post_1972_tai_minus_utc_i128(utc_mjd);
        let scale_unix_ns = BigInt::from(utc_ns)
            + BigInt::from(tai_minus_utc_s * NANOS_PER_SECOND + scale_minus_tai_ns);
        let scale_mjd = BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into())
            + BigRational::new(scale_unix_ns, NANOS_PER_DAY.into());
        return Some(scale_mjd + mjd_epoch);
    }
    let utc_mjd = (utc_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD)) as i32;
    let rem_ns = utc_ns.rem_euclid(NANOS_PER_DAY);
    let fd = BigRational::new(rem_ns.into(), NANOS_PER_DAY.into());
    let tai_minus_utc_s = rubber_second_tai_minus_utc_rational(utc_mjd, &fd)?;
    let scale_minus_tai_s = BigRational::new(scale_minus_tai_ns.into(), NANOS_PER_SECOND.into());
    let total_offset_days = (tai_minus_utc_s + scale_minus_tai_s)
        / BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    let target_mjd_days =
        BigRational::from_integer(i64::from(utc_mjd).into()) + fd + total_offset_days;
    Some(target_mjd_days + mjd_epoch)
}

fn matches_atomic_candidate(instant: Instant, instant_jd_rat: &BigRational, utc_ns: i128) -> bool {
    let Some(cand_jd_rat) = exact_atomic_jd_rational(instant.scale, utc_ns) else {
        return false;
    };
    if instant_matches_jd_rational(instant, instant_jd_rat, &cand_jd_rat) {
        return true;
    }
    if instant.scale == TimeScale::Tt
        && matches!(instant.repr, InstantRepr::JulianDate(_))
        && (UTC_TABLE_START_UNIX_NANOS..=MAX_UTC_CIVIL_UNIX_NANOS).contains(&utc_ns)
    {
        if let Ok((y, m, d, h, min, sec)) = utc_civil_from_unix_nanos(utc_ns, "instant") {
            if let Ok(ts) = TimeScales::from_utc(y, m, d, h, min, sec) {
                if let Ok(ts_split) = ts.tt_julian_date_split() {
                    let ts_rat = split_jd_rational(ts_split);
                    if instant_matches_jd_rational(instant, instant_jd_rat, &ts_rat) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn matches_tt_leap_start(
    instant: Instant,
    instant_jd_rat: &BigRational,
    near_prev_utc_ns: i128,
) -> bool {
    let prev_jdn = near_prev_utc_ns.div_euclid(NANOS_PER_DAY) as i64 + UNIX_EPOCH_JDN;
    if !(MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&prev_jdn) {
        return false;
    }
    let (py, pm, pd) = civil_from_julian_day_number(prev_jdn);
    if utc_minute_end_s(py as i32, pm as i32, pd as i32, 23, 59) <= 60.0 {
        return false;
    }
    if let Ok(ts) = TimeScales::from_utc(py as i32, pm as i32, pd as i32, 23, 59, 60.0) {
        if let Ok(ts_split) = ts.tt_julian_date_split() {
            let ts_rat = split_jd_rational(ts_split);
            return instant_matches_jd_rational(instant, instant_jd_rat, &ts_rat);
        }
    }
    false
}

fn coordinate_split_for_tt_split(
    scale: TimeScale,
    jd_whole: f64,
    tt_fraction: f64,
    field: &'static str,
) -> Result<JulianDateSplit, TimeConversionError> {
    let ts = TimeScales::from_tt_split(jd_whole, tt_fraction)
        .map_err(|err| map_coverage_error_for_utc_unix(err, field))?;
    let raw_frac = match scale {
        TimeScale::Tdb => ts.tdb_fraction,
        TimeScale::Tcg => ts.tcg_fraction(),
        TimeScale::Tcb => ts.tcb_fraction(),
        _ => unreachable!(),
    };
    normalize_julian_date_split(ts.jd_whole, raw_frac)
}

fn coordinate_split_for_utc_civil(
    scale: TimeScale,
    civil: (i32, i32, i32, i32, i32, f64),
    field: &'static str,
) -> Result<JulianDateSplit, TimeConversionError> {
    let (year, month, day, hour, minute, second) = civil;
    let ts = TimeScales::from_utc(year, month, day, hour, minute, second)
        .map_err(|err| map_coverage_error_for_utc_unix(err, field))?;
    let raw_frac = match scale {
        TimeScale::Tt => ts.tt_fraction,
        TimeScale::Tdb => ts.tdb_fraction,
        TimeScale::Tcg => ts.tcg_fraction(),
        TimeScale::Tcb => ts.tcb_fraction(),
        _ => unreachable!(),
    };
    normalize_julian_date_split(ts.jd_whole, raw_frac)
}

fn utc_unix_nanos_to_coord_split(
    scale: TimeScale,
    utc_unix_ns: i128,
    field: &'static str,
) -> Result<JulianDateSplit, TimeConversionError> {
    let civil = utc_civil_from_unix_nanos(utc_unix_ns, field)?;
    coordinate_split_for_utc_civil(scale, civil, field)
}

fn approx_coordinate_utc_unix_nanos(scale: TimeScale, target_rat: &BigRational) -> i128 {
    let jd_coord = rational_to_f64_nearest(target_rat);
    let jd_tt = match scale {
        TimeScale::Tcg => tcg_to_tt_jd(jd_coord),
        TimeScale::Tdb => {
            let tdb_j2000 = (jd_coord - J2000_JD) * SECONDS_PER_DAY;
            let tt_j2000 = tt_from_tdb_j2000_seconds(tdb_j2000);
            J2000_JD + tt_j2000 / SECONDS_PER_DAY
        }
        TimeScale::Tcb => {
            let jd_tdb = tcb_to_tdb_jd(jd_coord);
            let tdb_j2000 = (jd_tdb - J2000_JD) * SECONDS_PER_DAY;
            let tt_j2000 = tt_from_tdb_j2000_seconds(tdb_j2000);
            J2000_JD + tt_j2000 / SECONDS_PER_DAY
        }
        _ => unreachable!(),
    };
    let tai_mjd = f64_to_rational(jd_tt)
        - BigRational::new(MJD_EPOCH_TWICE_JD.into(), 2.into())
        - BigRational::new(TT_MINUS_TAI_NANOS.into(), NANOS_PER_DAY.into());
    let leaps = embedded_leap_seconds();
    let post_1972_tai_mjd = BigRational::from_integer(i64::from(leaps[0].mjd).into())
        + BigRational::new((leaps[0].tai_utc as i64).into(), SECONDS_PER_DAY_I64.into());
    let raw = if tai_mjd >= post_1972_tai_mjd {
        let tai_unix_ns = ((&tai_mjd
            - BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into()))
            * BigRational::from_integer(NANOS_PER_DAY.into()))
        .floor()
        .to_integer()
        .to_i128()
        .unwrap_or(MAX_UTC_CIVIL_UNIX_NANOS);
        let mut est = (i128::from(leaps[0].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
        for i in (0..leaps.len()).rev() {
            let midnight_unix_ns =
                (i128::from(leaps[i].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
            let step_tai_utc_ns = (leaps[i].tai_utc as i128) * NANOS_PER_SECOND;
            if tai_unix_ns >= midnight_unix_ns + step_tai_utc_ns {
                est = tai_unix_ns - step_tai_utc_ns;
                break;
            }
            if i > 0 {
                let prev_tai_utc_ns = (leaps[i - 1].tai_utc as i128) * NANOS_PER_SECOND;
                if tai_unix_ns >= midnight_unix_ns + prev_tai_utc_ns {
                    est = midnight_unix_ns;
                    break;
                }
            }
        }
        est
    } else {
        match invert_rubber_second_tai_mjd(&tai_mjd) {
            RubberSecondTaiInverse::BeforeTable => UTC_TABLE_START_UNIX_NANOS,
            RubberSecondTaiInverse::InPositiveStep { next_utc_mjd } => {
                (i128::from(next_utc_mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY
            }
            RubberSecondTaiInverse::UtcMjdDays(u) => {
                ((u - BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into()))
                    * BigRational::from_integer(NANOS_PER_DAY.into()))
                .floor()
                .to_integer()
                .to_i128()
                .unwrap_or(UTC_TABLE_START_UNIX_NANOS)
            }
            RubberSecondTaiInverse::Post1972 => {
                (i128::from(leaps[0].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY
            }
        }
    };
    raw.clamp(UTC_TABLE_START_UNIX_NANOS, MAX_UTC_CIVIL_UNIX_NANOS)
}

fn post_1972_scale_j2000_ns_to_utc_unix_ns(
    j2000_ns: i128,
    scale_minus_tai_ns: i128,
    scale: TimeScale,
) -> Result<i128, TimeConversionError> {
    let leaps = embedded_leap_seconds();
    for i in (0..leaps.len()).rev() {
        let midnight_j2000_ns = (i128::from(leaps[i].mjd) - i128::from(UNIX_EPOCH_MJD))
            * NANOS_PER_DAY
            - J2000_UNIX_NANOS;
        let step_tai_utc_ns = (leaps[i].tai_utc as i128) * NANOS_PER_SECOND;
        let effective_scale_j2000_ns = midnight_j2000_ns + step_tai_utc_ns + scale_minus_tai_ns;
        if j2000_ns >= effective_scale_j2000_ns {
            let net_shift = J2000_UNIX_NANOS - step_tai_utc_ns - scale_minus_tai_ns;
            return j2000_ns
                .checked_add(net_shift)
                .ok_or(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "exceeds i128 UTC Unix nanoseconds range",
                });
        }
        if i > 0 {
            let prev_tai_utc_ns = (leaps[i - 1].tai_utc as i128) * NANOS_PER_SECOND;
            let leap_start_scale_j2000_ns =
                midnight_j2000_ns + prev_tai_utc_ns + scale_minus_tai_ns;
            if j2000_ns >= leap_start_scale_j2000_ns {
                return Err(TimeConversionError::InvalidLeapSecond {
                    field: "instant",
                    scale,
                    reason: "instant falls inside an inserted UTC leap second",
                });
            }
        }
    }
    Err(TimeConversionError::BeforeLeapSecondTable {
        field: "instant",
        earliest: EARLIEST_UTC_TABLE_LABEL,
    })
}

fn fixed_scale_minus_tai_nanos(scale: TimeScale) -> i128 {
    match scale {
        TimeScale::Tai => 0,
        TimeScale::Tt => TT_MINUS_TAI_NANOS,
        TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => GPST_MINUS_TAI_NANOS,
        TimeScale::Bdt => BDT_MINUS_TAI_NANOS,
        _ => 0,
    }
}

fn post_1972_tai_minus_utc_i128(utc_mjd: i128) -> i128 {
    let leaps = embedded_leap_seconds();
    let idx = leaps
        .partition_point(|e| i128::from(e.mjd) <= utc_mjd)
        .saturating_sub(1);
    leaps[idx].tai_utc as i128
}

fn post_1972_tai_unix_ns_to_utc_unix_ns(
    tai_unix_ns: i128,
    scale: TimeScale,
) -> Result<i128, TimeConversionError> {
    let leaps = embedded_leap_seconds();
    // Walk entries from latest to earliest; entry i takes effect at UTC midnight
    // mjd[i], corresponding to TAI = midnight_unix_ns[i] + tai_utc[i].
    for i in (0..leaps.len()).rev() {
        let midnight_unix_ns =
            (i128::from(leaps[i].mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
        let step_tai_utc_ns = (leaps[i].tai_utc as i128) * NANOS_PER_SECOND;
        let effective_tai_ns = midnight_unix_ns + step_tai_utc_ns;
        if tai_unix_ns >= effective_tai_ns {
            return Ok(tai_unix_ns - step_tai_utc_ns);
        }
        if i > 0 {
            let prev_tai_utc_ns = (leaps[i - 1].tai_utc as i128) * NANOS_PER_SECOND;
            let leap_start_tai_ns = midnight_unix_ns + prev_tai_utc_ns;
            if tai_unix_ns >= leap_start_tai_ns {
                return Err(TimeConversionError::InvalidLeapSecond {
                    field: "instant",
                    scale,
                    reason: "instant falls inside an inserted UTC leap second",
                });
            }
        }
    }
    Err(TimeConversionError::BeforeLeapSecondTable {
        field: "instant",
        earliest: EARLIEST_UTC_TABLE_LABEL,
    })
}

fn utc_civil_from_unix_nanos(
    utc_unix_ns: i128,
    field: &'static str,
) -> Result<(i32, i32, i32, i32, i32, f64), TimeConversionError> {
    let total_secs = utc_unix_ns.div_euclid(NANOS_PER_SECOND);
    let sub_ns = utc_unix_ns.rem_euclid(NANOS_PER_SECOND);
    let days = total_secs.div_euclid(i128::from(SECONDS_PER_DAY_I64));
    let sec_of_day = total_secs.rem_euclid(i128::from(SECONDS_PER_DAY_I64)) as i64;
    let jdn = i64::try_from(days)
        .ok()
        .and_then(|d| d.checked_add(UNIX_EPOCH_JDN))
        .ok_or(TimeConversionError::OutOfRange {
            field,
            reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
        })?;
    if !(MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&jdn) {
        return Err(TimeConversionError::OutOfRange {
            field,
            reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
        });
    }
    let (year, month, day) = civil_from_julian_day_number(jdn);
    let hour = (sec_of_day / 3_600) as i32;
    let minute = ((sec_of_day % 3_600) / 60) as i32;
    let whole_sec = sec_of_day % 60;
    let second = if sub_ns == 0 {
        whole_sec as f64
    } else if sub_ns % NANOS_PER_MICROSECOND == 0 {
        whole_sec as f64 + (sub_ns / NANOS_PER_MICROSECOND) as f64 / 1_000_000.0
    } else {
        (i128::from(whole_sec) * NANOS_PER_SECOND + sub_ns) as f64 / 1_000_000_000.0
    };
    Ok((year as i32, month as i32, day as i32, hour, minute, second))
}

fn map_coverage_error_for_utc_unix(err: CoverageError, field: &'static str) -> TimeConversionError {
    match err {
        CoverageError::InvalidInput {
            kind: TimeScaleInputErrorKind::NonFinite,
            ..
        } => TimeConversionError::NotFinite { field },
        CoverageError::InvalidInput {
            kind: TimeScaleInputErrorKind::InvalidCivilTime,
            ..
        } => TimeConversionError::InvalidLeapSecond {
            field,
            scale: TimeScale::Utc,
            reason: "UTC label was skipped by a pre-1972 negative step",
        },
        CoverageError::InvalidInput { .. } => TimeConversionError::OutOfRange {
            field,
            reason: "UTC instant outside TimeScales domain",
        },
        CoverageError::OutsideCoverage(_) => TimeConversionError::OutOfRange {
            field,
            reason: "instant outside table coverage",
        },
    }
}

// ---------------------------------------------------------------------------
// 2b. Rounded Unix and J2000 counts
// ---------------------------------------------------------------------------

/// Which whole unit the `instant_to_rounded_*` functions return.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TimeRounding {
    /// The nearest whole unit. A value halfway between two units goes to the
    /// later one, before and after the epoch alike.
    Nearest,
    /// The last whole unit at or before the instant, before and after the
    /// epoch alike.
    Floor,
}

impl TimeRounding {
    /// The label of this value: `nearest` or `floor`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Floor => "floor",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "nearest" => Some(Self::Nearest),
            "floor" => Some(Self::Floor),
            _ => None,
        }
    }
}

/// What the `instant_to_rounded_*` functions do with a `:60` label, which a
/// Unix or J2000 count cannot hold apart from the second after it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LeapSecondHandling {
    /// Refuse it with [`TimeConversionError::InvalidLeapSecond`], in either
    /// stored form.
    #[default]
    Refuse,
    /// Count it as the same fraction of the second that follows, as Unix time
    /// does: `23:59:60.25` UTC becomes the count of `00:00:00.25` of the next
    /// day. The count is then that of two different instants.
    FollowingSecond,
}

impl LeapSecondHandling {
    /// The label of this value: `refuse` or `following_second`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::FollowingSecond => "following_second",
        }
    }

    /// The value with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "refuse" => Some(Self::Refuse),
            "following_second" => Some(Self::FollowingSecond),
            _ => None,
        }
    }
}

/// Unix seconds since `1970-01-01T00:00:00` in `instant.scale`, rounded.
///
/// See [`instant_to_rounded_unix_microseconds`] for the rounding, the reading
/// of a split and the treatment of `:60` labels.
pub fn instant_to_rounded_unix_seconds(
    instant: Instant,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i64, TimeConversionError> {
    let units = rounded_unix_units(instant, NANOS_PER_SECOND, rounding, leap_second)?;
    count_to_i64(units, "exceeds i64 Unix seconds range")
}

/// Unix microseconds since `1970-01-01T00:00:00` in `instant.scale`, rounded.
///
/// No time-scale shift is applied. The count is rounded once, from the value
/// the instant stands for: a nanosecond count is that count, a split that
/// [`instant_to_unix_nanoseconds`] accepts is that nanosecond, a `*.5` or `*.0`
/// split that encodes a 0.1 ns tick is that tick, and any other split is the
/// exact sum of its parts. Where [`instant_to_unix_microseconds`] returns a
/// count, both roundings return the same one.
///
/// `leap_second` says what a stored UTC or GLONASST `:60` label gives. It also
/// applies where [`TimeRounding::Nearest`] takes a time just before an inserted
/// second up to its start: `23:59:59.9999996` on 2016-12-31 is nearest to
/// `23:59:60.000000`. A time that rounds into the labels skipped at the end of
/// 1961-07-31 and 1968-01-31 gives the midnight that follows them.
///
/// Refuses non-finite splits ([`TimeConversionError::NotFinite`]) and counts
/// outside `i64` ([`TimeConversionError::OutOfRange`]).
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     instant_from_calendar, instant_to_rounded_unix_microseconds, LeapSecondHandling,
///     TimeRounding, TimeScale,
/// };
///
/// let refuse = LeapSecondHandling::Refuse;
/// let time = instant_from_calendar(TimeScale::Utc, 1970, 1, 1, 0, 0, 12.345_678_9).unwrap();
/// let nearest = instant_to_rounded_unix_microseconds(time, TimeRounding::Nearest, refuse);
/// assert_eq!(nearest, Ok(12_345_679));
/// let floor = instant_to_rounded_unix_microseconds(time, TimeRounding::Floor, refuse);
/// assert_eq!(floor, Ok(12_345_678));
///
/// let label = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.25).unwrap();
/// assert!(instant_to_rounded_unix_microseconds(label, TimeRounding::Nearest, refuse).is_err());
/// let following = instant_to_rounded_unix_microseconds(
///     label,
///     TimeRounding::Nearest,
///     LeapSecondHandling::FollowingSecond,
/// );
/// // 2017-01-01T00:00:00.25 UTC
/// assert_eq!(following, Ok(1_483_228_800_250_000));
/// ```
pub fn instant_to_rounded_unix_microseconds(
    instant: Instant,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i64, TimeConversionError> {
    let units = rounded_unix_units(instant, NANOS_PER_MICROSECOND, rounding, leap_second)?;
    count_to_i64(units, "exceeds i64 Unix microseconds range")
}

/// Whole seconds since J2000 (`2000-01-01T12:00:00`) in `instant.scale`,
/// rounded.
///
/// See [`instant_to_rounded_unix_microseconds`] for the rounding, the reading
/// of a split and the treatment of `:60` labels. Where
/// [`instant_to_whole_j2000_seconds`] returns a count, both roundings return
/// the same one.
pub fn instant_to_rounded_whole_j2000_seconds(
    instant: Instant,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i64, TimeConversionError> {
    let units = rounded_unix_units(instant, NANOS_PER_SECOND, rounding, leap_second)?;
    count_to_i64(
        units - i128::from(J2000_UNIX_SECONDS),
        "whole J2000 seconds exceed i64 range",
    )
}

/// UTC Unix seconds (`1970-01-01T00:00:00 UTC`) of an [`Instant`] in any
/// [`TimeScale`], rounded.
///
/// See [`instant_to_rounded_utc_unix_microseconds`].
pub fn instant_to_rounded_utc_unix_seconds(
    instant: Instant,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i64, TimeConversionError> {
    let units = rounded_utc_unix_units(instant, NANOS_PER_SECOND, rounding, leap_second)?;
    count_to_i64(units, "exceeds i64 UTC Unix seconds range")
}

/// UTC Unix microseconds (`1970-01-01T00:00:00 UTC`) of an [`Instant`] in any
/// [`TimeScale`], rounded.
///
/// Applies the leap-second table when `instant.scale` is atomic or coordinate,
/// and rounds the UTC time of day once, as
/// [`instant_to_rounded_unix_microseconds`] does. `leap_second` also says what
/// an instant of a continuous scale inside an inserted UTC second gives. Where
/// [`instant_to_utc_unix_microseconds`] returns a count, both roundings return
/// the same one. The UTC time of a TDB, TCG or TCB instant between two whole
/// nanoseconds is interpolated between the [`TimeScales`] values of the two. A
/// TT, TDB, TCG or TCB split that [`TimeScales`] stores for a whole UTC
/// nanosecond, `:60` labels included, stands for that nanosecond, although it
/// can lie a few picoseconds beside it.
///
/// Refuses an atomic or coordinate instant before `1960-01-01T00:00:00 UTC`
/// ([`TimeConversionError::BeforeLeapSecondTable`]) and a coordinate instant
/// outside years `1960..=9999` ([`TimeConversionError::OutOfRange`]).
pub fn instant_to_rounded_utc_unix_microseconds(
    instant: Instant,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i64, TimeConversionError> {
    let units = rounded_utc_unix_units(instant, NANOS_PER_MICROSECOND, rounding, leap_second)?;
    count_to_i64(units, "exceeds i64 UTC Unix microseconds range")
}

fn count_to_i64(units: i128, reason: &'static str) -> Result<i64, TimeConversionError> {
    i64::try_from(units).map_err(|_| TimeConversionError::OutOfRange {
        field: "instant",
        reason,
    })
}

/// A UTC time of day as an exact count.
enum UtcReading {
    /// Unix nanoseconds of a label below second 60.
    Ordinary(BigRational),
    /// `past_ns` into the inserted second before `midnight_ns`.
    Inserted {
        midnight_ns: i128,
        past_ns: BigRational,
    },
}

fn rounded_unix_units(
    instant: Instant,
    unit_ns: i128,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i128, TimeConversionError> {
    if let Some(ahead_ns) = civil_scale_ahead_of_utc_ns(instant.scale) {
        let reading = civil_utc_reading(instant, ahead_ns)?;
        let units = round_utc_reading(reading, unit_ns, rounding, leap_second, instant.scale)?;
        return units.checked_add(ahead_ns / unit_ns).ok_or(COUNT_OVERFLOW);
    }
    let unix_ns = exact_j2000_nanos(instant)? + BigInt::from(J2000_UNIX_NANOS);
    round_units(&unix_ns, unit_ns, rounding)
}

fn rounded_utc_unix_units(
    instant: Instant,
    unit_ns: i128,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
) -> Result<i128, TimeConversionError> {
    let coordinate = matches!(
        instant.scale,
        TimeScale::Tdb | TimeScale::Tcg | TimeScale::Tcb
    );
    let reading = if let Some(ahead_ns) = civil_scale_ahead_of_utc_ns(instant.scale) {
        civil_utc_reading(instant, ahead_ns)?
    } else if coordinate {
        coordinate_utc_reading(instant)?
    } else {
        atomic_utc_reading(instant)?
    };
    let reading = if coordinate || instant.scale == TimeScale::Tt {
        time_scales_reading(instant, reading)
    } else {
        reading
    };
    let units = round_utc_reading(reading, unit_ns, rounding, leap_second, instant.scale)?;
    if coordinate && units > MAX_UTC_CIVIL_UNIX_NANOS / unit_ns {
        return Err(TimeConversionError::OutOfRange {
            field: "instant",
            reason: "UTC date falls outside proleptic Gregorian years 0..=9999",
        });
    }
    Ok(units)
}

const COUNT_OVERFLOW: TimeConversionError = TimeConversionError::OutOfRange {
    field: "instant",
    reason: "exceeds the i128 count range",
};

/// Nanoseconds a scale that carries UTC's `:60` labels runs ahead of UTC.
fn civil_scale_ahead_of_utc_ns(scale: TimeScale) -> Option<i128> {
    match scale {
        TimeScale::Utc => Some(0),
        TimeScale::Glonasst => Some(GLONASST_MINUS_UTC_NANOS),
        _ => None,
    }
}

fn round_units(
    exact_ns: &BigRational,
    unit_ns: i128,
    rounding: TimeRounding,
) -> Result<i128, TimeConversionError> {
    let mut units = exact_ns / BigRational::from_integer(unit_ns.into());
    if rounding == TimeRounding::Nearest {
        units += half_rational();
    }
    units.floor().to_integer().to_i128().ok_or(COUNT_OVERFLOW)
}

fn half_rational() -> BigRational {
    BigRational::new(1.into(), 2.into())
}

fn round_utc_reading(
    reading: UtcReading,
    unit_ns: i128,
    rounding: TimeRounding,
    leap_second: LeapSecondHandling,
    scale: TimeScale,
) -> Result<i128, TimeConversionError> {
    let refusal = |reason| TimeConversionError::InvalidLeapSecond {
        field: "instant",
        scale,
        reason,
    };
    let exact_ns = match reading {
        UtcReading::Inserted {
            midnight_ns,
            past_ns,
        } => {
            return match leap_second {
                LeapSecondHandling::Refuse => {
                    Err(refusal("instant falls inside an inserted UTC second"))
                }
                LeapSecondHandling::FollowingSecond => {
                    round_units(&(past_ns + BigInt::from(midnight_ns)), unit_ns, rounding)
                }
            };
        }
        UtcReading::Ordinary(exact_ns) => exact_ns,
    };
    let units = round_units(&exact_ns, unit_ns, rounding)?;
    let rounded_ns = units.checked_mul(unit_ns).ok_or(COUNT_OVERFLOW)?;
    if BigRational::from_integer(rounded_ns.into()) <= exact_ns {
        return Ok(units);
    }
    // Rounded up. The label reached may be the start of an inserted second,
    // whose count is that of the midnight after it, or one that was skipped.
    if rounded_ns.rem_euclid(NANOS_PER_DAY) == 0
        && leap_second == LeapSecondHandling::Refuse
        && day_before_has_inserted_second(rounded_ns)
    {
        return Err(refusal(
            "instant rounds to the start of an inserted UTC second",
        ));
    }
    if let Some((start_ns, end_ns)) = pre_1972_skipped_window(rounded_ns) {
        if exact_ns < BigRational::from_integer(start_ns.into()) {
            return Ok(end_ns / unit_ns);
        }
    }
    Ok(units)
}

fn day_before_has_inserted_second(midnight_unix_ns: i128) -> bool {
    let days = midnight_unix_ns.div_euclid(NANOS_PER_DAY) + i128::from(UNIX_EPOCH_MJD);
    // The table is constant after its last step, so a day far beyond it needs
    // no exact day number.
    utc_day_last_minute_end_s_at_jd((days - 1) as f64 + MJD_JD_OFFSET) > 60.0
}

/// Nanoseconds since J2000 an instant that is not a `:60` label stands for.
fn exact_j2000_nanos(instant: Instant) -> Result<BigRational, TimeConversionError> {
    match instant_to_whole_j2000_nanoseconds_i128(instant) {
        Ok(nanos) => return Ok(BigRational::from_integer(nanos.into())),
        Err(TimeConversionError::NotWholeUnit { .. }) => {}
        Err(err) => return Err(err),
    }
    if let InstantRepr::JulianDate(split) = instant.repr {
        if let Some((jdn, units_of_day)) = canonical_split_civil_tick(split) {
            let days = i128::from(jdn) - i128::from(J2000_JULIAN_DAY_NUMBER);
            let ticks = days * i128::from(TENTH_NS_PER_DAY) + i128::from(units_of_day)
                - i128::from(TENTH_NS_PER_HALF_DAY);
            return Ok(BigRational::new(ticks.into(), 10.into()));
        }
    }
    let days = exact_instant_jd_rational(instant)?
        - BigRational::from_integer(J2000_JULIAN_DAY_NUMBER.into());
    Ok(days * BigRational::from_integer(NANOS_PER_DAY.into()))
}

/// The shortest decimal that reads back to a finite `value`, exactly.
fn shortest_decimal_rational(value: f64) -> BigRational {
    let text = format!("{value}");
    let (whole, decimals) = text.split_once('.').unwrap_or((&text, ""));
    let digits = format!("{whole}{decimals}")
        .parse::<BigInt>()
        .unwrap_or_default();
    BigRational::new(digits, BigInt::from(10).pow(decimals.len() as u32))
}

fn civil_utc_reading(instant: Instant, ahead_ns: i128) -> Result<UtcReading, TimeConversionError> {
    if let InstantRepr::JulianDate(split) = instant.repr {
        validate_split_finite(split)?;
        if let Some(LeapSecond {
            year,
            month,
            day,
            second,
            ..
        }) = leap_label(instant.scale, split, "instant")?
        {
            let days = julian_day_number(year, month, day) + 1 - UNIX_EPOCH_JDN;
            let past_s = shortest_decimal_rational(second) - BigRational::from_integer(60.into());
            return Ok(UtcReading::Inserted {
                midnight_ns: i128::from(days) * NANOS_PER_DAY,
                past_ns: past_s * BigRational::from_integer(NANOS_PER_SECOND.into()),
            });
        }
    }
    let to_unix_ns = BigInt::from(J2000_UNIX_NANOS - ahead_ns);
    Ok(UtcReading::Ordinary(
        exact_j2000_nanos(instant)? + to_unix_ns,
    ))
}

fn atomic_utc_reading(instant: Instant) -> Result<UtcReading, TimeConversionError> {
    match atomic_instant_to_utc_unix_nanos(instant, 1) {
        Ok(utc_ns) => {
            return Ok(UtcReading::Ordinary(BigRational::from_integer(
                utc_ns.into(),
            )))
        }
        Err(
            TimeConversionError::NotWholeUnit { .. }
            | TimeConversionError::InvalidLeapSecond { .. },
        ) => {}
        Err(err) => return Err(err),
    }
    let per_day = BigRational::from_integer(NANOS_PER_DAY.into());
    let tai_unix_ns = exact_j2000_nanos(instant)?
        + BigInt::from(J2000_UNIX_NANOS - fixed_scale_minus_tai_nanos(instant.scale));
    let leaps = embedded_leap_seconds();
    let midnight_of = |mjd: i32| (i128::from(mjd) - i128::from(UNIX_EPOCH_MJD)) * NANOS_PER_DAY;
    for (i, entry) in leaps.iter().enumerate().rev() {
        let midnight_ns = midnight_of(entry.mjd);
        let offset_ns = entry.tai_utc as i128 * NANOS_PER_SECOND;
        if tai_unix_ns >= BigRational::from_integer((midnight_ns + offset_ns).into()) {
            return Ok(UtcReading::Ordinary(tai_unix_ns - BigInt::from(offset_ns)));
        }
        if i > 0 {
            let start_ns = midnight_ns + leaps[i - 1].tai_utc as i128 * NANOS_PER_SECOND;
            let past_ns = &tai_unix_ns - BigInt::from(start_ns);
            if !past_ns.is_negative() {
                return Ok(UtcReading::Inserted {
                    midnight_ns,
                    past_ns,
                });
            }
        }
    }
    let tai_mjd =
        &tai_unix_ns / &per_day + BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into());
    match invert_rubber_second_tai_mjd(&tai_mjd) {
        RubberSecondTaiInverse::BeforeTable => Err(TimeConversionError::BeforeLeapSecondTable {
            field: "instant",
            earliest: EARLIEST_UTC_TABLE_LABEL,
        }),
        RubberSecondTaiInverse::UtcMjdDays(utc_mjd) => Ok(UtcReading::Ordinary(
            (utc_mjd - BigRational::from_integer(i64::from(UNIX_EPOCH_MJD).into())) * per_day,
        )),
        // The offset of the day's end holds through its inserted time, as in
        // `TimeScales::from_utc`.
        RubberSecondTaiInverse::InPositiveStep { next_utc_mjd } => {
            let day_end = BigRational::from_integer(1.into());
            let offset_s = rubber_second_tai_minus_utc_rational(next_utc_mjd - 1, &day_end).ok_or(
                TimeConversionError::BeforeLeapSecondTable {
                    field: "instant",
                    earliest: EARLIEST_UTC_TABLE_LABEL,
                },
            )?;
            let midnight_ns = midnight_of(next_utc_mjd);
            let offset_ns = offset_s * BigRational::from_integer(NANOS_PER_SECOND.into());
            let past_ns = tai_unix_ns - BigInt::from(midnight_ns) - offset_ns;
            Ok(UtcReading::Inserted {
                midnight_ns,
                past_ns,
            })
        }
        RubberSecondTaiInverse::Post1972 => Ok(UtcReading::Ordinary(BigRational::from_integer(
            midnight_of(leaps[0].mjd).into(),
        ))),
    }
}

fn coordinate_utc_reading(instant: Instant) -> Result<UtcReading, TimeConversionError> {
    let target = exact_instant_jd_rational(instant)?;
    let image_of_ns = |utc_ns| -> Result<BigRational, TimeConversionError> {
        let split = utc_unix_nanos_to_coord_split(instant.scale, utc_ns, "instant")?;
        Ok(split_jd_rational(split))
    };
    match locate_coordinate_instant(instant, 1)? {
        CoordinateUtc::Exact(utc_ns) => Ok(UtcReading::Ordinary(BigRational::from_integer(
            utc_ns.into(),
        ))),
        CoordinateUtc::Between(lo_ns, hi_ns) => {
            let (lo, hi) = (image_of_ns(lo_ns)?, image_of_ns(hi_ns)?);
            let past_ns = (target - &lo) / (hi - lo);
            Ok(UtcReading::Ordinary(past_ns + BigInt::from(lo_ns)))
        }
        CoordinateUtc::AfterLastNanosecond => Ok(UtcReading::Ordinary(
            half_rational() + BigInt::from(MAX_UTC_CIVIL_UNIX_NANOS),
        )),
        CoordinateUtc::InLeapSecond(jdn) => {
            let (year, month, day) = civil_from_julian_day_number(jdn);
            let image_of_second = |second| -> Result<BigRational, TimeConversionError> {
                let civil = (year as i32, month as i32, day as i32, 23, 59, second);
                let split = coordinate_split_for_utc_civil(instant.scale, civil, "instant")?;
                Ok(split_jd_rational(split))
            };
            let (before, start) = (image_of_second(59.0)?, image_of_second(60.0)?);
            // Before 1972 TAI - UTC drifts up to second 60 and then holds.
            let offset_s = |day_fraction: i64| {
                let mjd = i32::try_from(jdn - MJD_EPOCH_JDN).ok()?;
                let day_fraction = BigRational::from_integer(day_fraction.into());
                rubber_second_tai_minus_utc_rational(mjd, &day_fraction)
            };
            let per_day = BigRational::from_integer(SECONDS_PER_DAY_I64.into());
            let mut second_days = &start - before;
            if let Some((opening, closing)) = offset_s(0).zip(offset_s(1)) {
                second_days -= (closing - opening) / (&per_day * &per_day);
            }
            let past_s = (target - start) / second_days;
            Ok(UtcReading::Inserted {
                midnight_ns: i128::from(jdn + 1 - UNIX_EPOCH_JDN) * NANOS_PER_DAY,
                past_ns: past_s.max(BigRational::from_integer(0.into()))
                    * BigRational::from_integer(NANOS_PER_SECOND.into()),
            })
        }
    }
}

/// The whole nanosecond next to `reading` when the instant is the split that
/// [`TimeScales`] stores for that UTC time, which can lie a few picoseconds
/// beside it; `reading` otherwise.
fn time_scales_reading(instant: Instant, reading: UtcReading) -> UtcReading {
    let whole_day = BigRational::from_integer(NANOS_PER_DAY.into());
    let (day_start_ns, of_day_ns) = match &reading {
        UtcReading::Ordinary(exact_ns) => {
            let day_start = (exact_ns / &whole_day).floor() * &whole_day;
            let of_day_ns = exact_ns - &day_start;
            (day_start.to_integer().to_i128(), of_day_ns)
        }
        UtcReading::Inserted {
            midnight_ns,
            past_ns,
        } => (Some(midnight_ns - NANOS_PER_DAY), past_ns + &whole_day),
    };
    let nearest_ns = (of_day_ns + half_rational()).floor().to_integer().to_i128();
    let Some((day_start_ns, nearest_ns)) = day_start_ns.zip(nearest_ns) else {
        return reading;
    };
    let midnight_ns = day_start_ns + NANOS_PER_DAY;
    if nearest_ns >= NANOS_PER_DAY {
        let past_ns = nearest_ns - NANOS_PER_DAY;
        let second = (60 * NANOS_PER_SECOND + past_ns) as f64 / NANOS_PER_SECOND as f64;
        let label = utc_civil_from_unix_nanos(day_start_ns, "instant")
            .map(|(year, month, day, ..)| (year, month, day, 23, 59, second));
        if label.is_ok_and(|label| is_time_scales_split(instant, label)) {
            return UtcReading::Inserted {
                midnight_ns,
                past_ns: BigRational::from_integer(past_ns.into()),
            };
        }
    }
    let unix_ns = match &reading {
        // The end of an inserted second is the midnight after it.
        UtcReading::Inserted { .. } => midnight_ns,
        UtcReading::Ordinary(_) => day_start_ns + nearest_ns,
    };
    let Ok(civil) = utc_civil_from_unix_nanos(unix_ns, "instant") else {
        return reading;
    };
    // A second given as one decimal can differ in its last bit from one formed
    // of a whole second and its microseconds.
    let (year, month, day, hour, minute, _) = civil;
    let second = unix_ns.rem_euclid(60 * NANOS_PER_SECOND) as f64 / NANOS_PER_SECOND as f64;
    let decimal = (year, month, day, hour, minute, second);
    if is_time_scales_split(instant, civil) || is_time_scales_split(instant, decimal) {
        return UtcReading::Ordinary(BigRational::from_integer(unix_ns.into()));
    }
    reading
}

/// Whether `instant` is the split [`TimeScales`] gives in its scale for a UTC
/// label.
fn is_time_scales_split(instant: Instant, utc: (i32, i32, i32, i32, i32, f64)) -> bool {
    let Some(exact) = instant.julian_date().map(split_jd_rational) else {
        return false;
    };
    coordinate_split_for_utc_civil(instant.scale, utc, "instant")
        .is_ok_and(|split| instant_matches_jd_rational(instant, &exact, &split_jd_rational(split)))
}

// ---------------------------------------------------------------------------
// 3. Calendar fields with fractional second <-> Instant
// ---------------------------------------------------------------------------

/// Construct an [`Instant`] in `scale` from calendar fields with a fractional
/// second.
///
/// Validates the proleptic Gregorian date (`0..=9999`) and per-scale minute
/// length (`:60` accepted only on UTC and GLONASST positive leap-second
/// boundaries, rejected on continuous scales with
/// [`TimeConversionError::InvalidLeapSecond`]).
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{instant_from_calendar, instant_to_calendar, TimeScale};
///
/// let inst = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.5).unwrap();
/// let cal = instant_to_calendar(inst).unwrap();
/// assert_eq!((cal.year, cal.month, cal.day, cal.hour, cal.minute), (2016, 12, 31, 23, 59));
/// assert_eq!(cal.second, 60.5);
/// ```
pub fn instant_from_calendar(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
    hour: u8,
    minute: u8,
    second: f64,
) -> Result<Instant, TimeConversionError> {
    CalendarDateTime::new(scale, year, month, day, hour, minute, second)?.to_instant()
}

/// Extract scale-tagged calendar fields ([`CalendarDateTime`]) from an
/// [`Instant`].
///
/// Handles both [`InstantRepr::JulianDate`] (including `:60` UTC and GLONASST
/// leap labels, also those of SP3 and RINEX clock epochs, and any valid
/// anchor) and [`InstantRepr::Nanos`]. Refuses
/// non-finite splits, instants inside a skipped pre-1972 UTC or GLONASST
/// interval ([`TimeConversionError::InvalidLeapSecond`]), and dates outside
/// proleptic Gregorian years `0..=9999`.
pub fn instant_to_calendar(instant: Instant) -> Result<CalendarDateTime, TimeConversionError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => {
            let whole = nanos.div_euclid(NANOS_PER_SECOND);
            let sub_ns = nanos.rem_euclid(NANOS_PER_SECOND);
            let whole_i64 = i64::try_from(whole).map_err(|_| TimeConversionError::OutOfRange {
                field: "instant",
                reason: "calendar year falls outside 0..=9999",
            })?;
            let (year, month, day, hour, minute, sec_whole) = civil_from_j2000_seconds(whole_i64);
            if !(0..=9999).contains(&year) {
                return Err(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "calendar year falls outside 0..=9999",
                });
            }
            let year_i32 = year as i32;
            let month_u8 = month as u8;
            let day_u8 = day as u8;
            let hour_u8 = hour as u8;
            let minute_u8 = minute as u8;
            let (skipped_start_s, skipped_end_s) =
                skipped_day_window_s(instant.scale, year_i32, month_u8, day_u8);
            if let Some((start_s, end_s)) = skipped_start_s.as_ref().zip(skipped_end_s.as_ref()) {
                let sec_of_day_ns = (i128::from(hour_u8) * 3_600
                    + i128::from(minute_u8) * 60
                    + i128::from(sec_whole))
                    * NANOS_PER_SECOND
                    + sub_ns;
                let sec_of_day_rat =
                    BigRational::new(sec_of_day_ns.into(), NANOS_PER_SECOND.into());
                if &sec_of_day_rat >= start_s && &sec_of_day_rat < end_s {
                    return Err(skipped_pre_1972_calendar_error(instant.scale));
                }
            }
            let minute_nanos = i128::from(sec_whole) * NANOS_PER_SECOND + sub_ns;
            let second = minute_nanos as f64 / 1_000_000_000.0;
            Ok(CalendarDateTime {
                scale: instant.scale,
                year: year_i32,
                month: month_u8,
                day: day_u8,
                hour: hour_u8,
                minute: minute_u8,
                second,
            })
        }
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            if let Some(LeapSecond {
                year: utc_y,
                month: utc_m,
                day: utc_d,
                second: leap_sec,
                ..
            }) = leap_label(instant.scale, split, "instant")?
            {
                if instant.scale == TimeScale::Glonasst {
                    let next_jdn = julian_day_number(utc_y, utc_m, utc_d) + 1;
                    if !(MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&next_jdn) {
                        return Err(TimeConversionError::OutOfRange {
                            field: "instant",
                            reason: "calendar year falls outside 0..=9999",
                        });
                    }
                    let (gy, gm, gd) = civil_from_julian_day_number(next_jdn);
                    return Ok(CalendarDateTime {
                        scale: TimeScale::Glonasst,
                        year: gy as i32,
                        month: gm as u8,
                        day: gd as u8,
                        hour: 2,
                        minute: 59,
                        second: leap_sec,
                    });
                }
                if !(0..=9999).contains(&utc_y) {
                    return Err(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "calendar year falls outside 0..=9999",
                    });
                }
                return Ok(CalendarDateTime {
                    scale: TimeScale::Utc,
                    year: utc_y,
                    month: utc_m as u8,
                    day: utc_d as u8,
                    hour: 23,
                    minute: 59,
                    second: leap_sec,
                });
            }

            // Fast exact 0.1-ns tick recognition for canonical `*.5` civil-midnight
            // and `*.0` Julian-noon splits (preserving whole seconds and exact
            // decimal ticks without picosecond rollback across minute/hour edges).
            if let Some((jdn, units)) = canonical_split_civil_tick(split) {
                if !(MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&jdn) {
                    return Err(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "calendar year falls outside 0..=9999",
                    });
                }
                let (year, month, day) = civil_from_julian_day_number(jdn);
                let total_sec = units / TENTH_NS_PER_SECOND;
                let sub_units = units % TENTH_NS_PER_SECOND;
                let hour = (total_sec / 3_600) as u8;
                let minute = ((total_sec % 3_600) / 60) as u8;
                let sec_whole = total_sec % 60;
                let second = if sub_units == 0 {
                    sec_whole as f64
                } else {
                    nearest_ratio(
                        i128::from(sec_whole) * i128::from(TENTH_NS_PER_SECOND)
                            + i128::from(sub_units),
                        TENTH_NS_PER_SECOND as u128,
                    )
                };
                let year_i32 = year as i32;
                let month_u8 = month as u8;
                let day_u8 = day as u8;
                let minute_end =
                    scale_minute_end_s(instant.scale, year_i32, month_u8, day_u8, hour, minute);
                if second < minute_end {
                    return Ok(CalendarDateTime {
                        scale: instant.scale,
                        year: year_i32,
                        month: month_u8,
                        day: day_u8,
                        hour,
                        minute,
                        second,
                    });
                }
            }

            // General exact rational decomposition for any finite anchor or
            // arbitrary binary64 fraction.
            let half = BigRational::new(1.into(), 2.into());
            let shifted = f64_to_rational(split.jd_whole) + f64_to_rational(split.fraction) + half;
            let mut jdn =
                shifted
                    .floor()
                    .to_integer()
                    .to_i64()
                    .ok_or(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "calendar year falls outside 0..=9999",
                    })?;
            let rem_days = shifted - BigRational::from_integer(jdn.into());
            let sec_of_day_rat = rem_days * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
            let raw_civil = if (MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&jdn) {
                let (ry, rm, rd) = civil_from_julian_day_number(jdn);
                let (ry, rm, rd) = (ry as i32, rm as u8, rd as u8);
                reject_skipped_pre_1972_interval(instant.scale, ry, rm, rd, &sec_of_day_rat)?;
                Some((ry, rm, rd))
            } else {
                None
            };
            let whole_sec_of_day = sec_of_day_rat
                .floor()
                .to_integer()
                .to_i64()
                .unwrap_or(0)
                .clamp(0, SECONDS_PER_DAY_I64 - 1);
            let mut hour = (whole_sec_of_day / 3_600) as u8;
            let mut minute = ((whole_sec_of_day % 3_600) / 60) as u8;
            let base_sec = i64::from(hour) * 3_600 + i64::from(minute) * 60;
            let sec_in_min_rat = sec_of_day_rat - BigRational::from_integer(base_sec.into());
            let mut second = rational_to_f64_nearest(&sec_in_min_rat);
            let minute_end = raw_civil.map_or(60.0, |(ry, rm, rd)| {
                scale_minute_end_s(instant.scale, ry, rm, rd, hour, minute)
            });
            if second >= minute_end {
                second = 0.0;
                minute += 1;
                if minute >= 60 {
                    minute = 0;
                    hour += 1;
                    if hour >= 24 {
                        hour = 0;
                        jdn += 1;
                    }
                }
            } else if second == 0.0 {
                second = 0.0;
            }
            if !(MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(&jdn) {
                return Err(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "calendar year falls outside 0..=9999",
                });
            }
            let (year, month, day) = civil_from_julian_day_number(jdn);
            Ok(CalendarDateTime {
                scale: instant.scale,
                year: year as i32,
                month: month as u8,
                day: day as u8,
                hour,
                minute,
                second,
            })
        }
    }
}

fn skipped_pre_1972_calendar_error(scale: TimeScale) -> TimeConversionError {
    let reason = match scale {
        TimeScale::Glonasst => "instant falls in a skipped pre-1972 GLONASST interval",
        _ => "instant falls in a skipped pre-1972 UTC interval",
    };
    TimeConversionError::InvalidLeapSecond {
        field: "instant",
        scale,
        reason,
    }
}

fn reject_skipped_pre_1972_interval(
    scale: TimeScale,
    year: i32,
    month: u8,
    day: u8,
    exact_sec_of_day: &BigRational,
) -> Result<(), TimeConversionError> {
    let (skipped_start_s, skipped_end_s) = skipped_day_window_s(scale, year, month, day);
    if let Some((start_s, end_s)) = skipped_start_s.as_ref().zip(skipped_end_s.as_ref()) {
        if exact_sec_of_day >= start_s && exact_sec_of_day < end_s {
            return Err(skipped_pre_1972_calendar_error(scale));
        }
    }
    Ok(())
}

/// Construct an [`Instant`] in `scale` from a year and a one-based fractional
/// day of the year, as a TLE epoch gives them in UTC: day `1.0` is January 1,
/// `00:00:00`.
///
/// `day_of_year` is read as the shortest decimal that reads back to it, so a
/// printed `264.51782528` is that decimal, and the day fraction is the nearest
/// `f64` to its exact fraction. Days count 86,400 seconds, so no `:60` label
/// can be given. A day outside the year carries into the neighbouring one, as
/// day `366.5` of 2023 into January 1 of 2024.
///
/// Refuses a non-finite day ([`TimeConversionError::NotFinite`]) and years
/// outside `0..=9999` ([`TimeConversionError::OutOfRange`]).
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     instant_from_day_of_year, instant_to_day_of_year, instant_to_unix_microseconds, TimeScale,
/// };
///
/// let epoch = instant_from_day_of_year(TimeScale::Utc, 2008, 264.517_825_28).unwrap();
/// // 2008-09-20T12:25:40.104192 UTC
/// assert_eq!(instant_to_unix_microseconds(epoch), Ok(1_221_913_540_104_192));
/// assert_eq!(instant_to_day_of_year(epoch), Ok((2008, 264.517_825_28)));
/// ```
pub fn instant_from_day_of_year(
    scale: TimeScale,
    year: i32,
    day_of_year: f64,
) -> Result<Instant, TimeConversionError> {
    if !day_of_year.is_finite() {
        return Err(TimeConversionError::NotFinite {
            field: "day_of_year",
        });
    }
    if !(0..=9999).contains(&year) {
        return Err(TimeConversionError::OutOfRange {
            field: "year",
            reason: "must lie in 0..=9999",
        });
    }
    let mjd_before_january_1 = julian_day_number(year, 1, 1) - MJD_EPOCH_JDN - 1;
    let mjd = shortest_decimal_rational(day_of_year)
        + BigRational::from_integer(mjd_before_january_1.into());
    let split = julian_split_from_mjd_rational(&mjd, "day_of_year")?;
    Ok(Instant::from_julian_date(scale, split))
}

/// Year and one-based fractional day of the year of an [`Instant`] in its own
/// scale, the inverse of [`instant_from_day_of_year`].
///
/// The day is formed exactly from the value the instant stands for, as
/// [`instant_to_rounded_unix_microseconds`] reads it, and rounded to `f64`
/// once. Just before midnight on December 31 the result can be the first
/// midnight of the next year, still counted in the old one.
///
/// Refuses `:60` labels ([`TimeConversionError::InvalidLeapSecond`]),
/// non-finite splits ([`TimeConversionError::NotFinite`]) and years outside
/// `0..=9999` ([`TimeConversionError::OutOfRange`]).
pub fn instant_to_day_of_year(instant: Instant) -> Result<(i32, f64), TimeConversionError> {
    let per_day = BigRational::from_integer(NANOS_PER_DAY.into());
    let days = exact_j2000_nanos(instant)? / per_day + half_rational();
    let jdn = days
        .floor()
        .to_integer()
        .to_i64()
        .and_then(|day| day.checked_add(J2000_JULIAN_DAY_NUMBER))
        .filter(|jdn| (MIN_CIVIL_JDN..=MAX_CIVIL_JDN).contains(jdn))
        .ok_or(TimeConversionError::OutOfRange {
            field: "instant",
            reason: "calendar year falls outside 0..=9999",
        })?;
    let (year, _, _) = civil_from_julian_day_number(jdn);
    let day_before = julian_day_number(year as i32, 1, 1) - 1 - J2000_JULIAN_DAY_NUMBER;
    let day_of_year = days - BigRational::from_integer(day_before.into());
    Ok((year as i32, rational_to_f64_nearest(&day_of_year)))
}

// ---------------------------------------------------------------------------
// 4. Two-part Julian Dates & Modified Julian Dates (normalized in each scale)
// ---------------------------------------------------------------------------

/// Normalize a two-part Julian date `(jd_whole, fraction)` in exact rational
/// arithmetic so that `fraction` lies in `[0.0, 1.0)`.
///
/// Whole days are carried without recombining `jd_whole + fraction` into a
/// single `f64`:
/// - A `*.5` civil-midnight anchor keeps its `*.5` anchor.
/// - A `*.0` Julian-noon anchor (or an arbitrary fractional `jd_whole`) is
///   normalized onto an integer `*.0` anchor.
/// - Inputs already on a `*.0` or `*.5` anchor with `fraction` in `[0.0, 1.0)`
///   are returned with identical bits (normalizing `-0.0` to `0.0`).
///
/// The function has no time scale and cannot recognize a stored `:60` label of
/// UTC or GLONASST. Such a pair must not be passed to it: the result would be
/// the second after the label, or the second before it for a label of an SP3
/// or RINEX clock epoch. [`instant_from_julian_date_split`] keeps one.
///
/// Returns [`TimeConversionError::NotFinite`] if either part is non-finite and
/// [`TimeConversionError::OutOfRange`] if the carried day exceeds the exact
/// half-day representable range (`±2^50` days).
pub fn normalize_julian_date_split(
    jd_whole: f64,
    fraction: f64,
) -> Result<JulianDateSplit, TimeConversionError> {
    if !jd_whole.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "jd_whole" });
    }
    if !fraction.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "fraction" });
    }
    let is_half = jd_whole.fract().abs() == 0.5;
    let is_int = jd_whole.fract() == 0.0;
    if (is_int || is_half)
        && jd_whole.abs() <= MAX_EXACT_DAYS as f64
        && (0.0..1.0).contains(&fraction)
    {
        return Ok(JulianDateSplit {
            jd_whole: jd_whole + 0.0,
            fraction: fraction + 0.0,
        });
    }

    let range_field =
        if fraction.abs() > MAX_EXACT_DAYS as f64 && jd_whole.abs() <= MAX_EXACT_DAYS as f64 {
            "fraction"
        } else {
            "jd_whole"
        };

    if is_half && jd_whole.abs() <= MAX_EXACT_DAYS as f64 {
        let half = BigRational::new(1.into(), 2.into());
        let shifted = f64_to_rational(jd_whole) + f64_to_rational(fraction) + half;
        let floored = shifted.floor();
        let mut jdn = floored
            .to_integer()
            .to_i64()
            .ok_or(TimeConversionError::OutOfRange {
                field: range_field,
                reason: "carried Julian day exceeds representable split range",
            })?;
        let rem = shifted - floored;
        let mut frac = rational_to_f64_nearest(&rem);
        if frac >= 1.0 {
            jdn = jdn.checked_add(1).ok_or(TimeConversionError::OutOfRange {
                field: range_field,
                reason: "carried Julian day exceeds representable split range",
            })?;
            frac = 0.0;
        } else if frac == 0.0 {
            frac = 0.0;
        }
        if !is_valid_half_day_jdn(jdn) {
            return Err(TimeConversionError::OutOfRange {
                field: range_field,
                reason: "carried Julian day exceeds representable split range",
            });
        }
        return Ok(JulianDateSplit {
            jd_whole: jdn as f64 - 0.5,
            fraction: frac,
        });
    }

    let total = f64_to_rational(jd_whole) + f64_to_rational(fraction);
    let floored = total.floor();
    let mut whole = floored
        .to_integer()
        .to_i64()
        .ok_or(TimeConversionError::OutOfRange {
            field: range_field,
            reason: "carried Julian day exceeds representable split range",
        })?;
    let rem = total - floored;
    let mut frac = rational_to_f64_nearest(&rem);
    if frac >= 1.0 {
        whole = whole
            .checked_add(1)
            .ok_or(TimeConversionError::OutOfRange {
                field: range_field,
                reason: "carried Julian day exceeds representable split range",
            })?;
        frac = 0.0;
    } else if frac == 0.0 {
        frac = 0.0;
    }
    if whole.unsigned_abs() > MAX_EXACT_DAYS as u64 {
        return Err(TimeConversionError::OutOfRange {
            field: range_field,
            reason: "carried Julian day exceeds representable split range",
        });
    }
    Ok(JulianDateSplit {
        jd_whole: whole as f64 + 0.0,
        fraction: frac,
    })
}

/// Construct a scale-tagged [`Instant`] from a two-part Julian date,
/// normalizing the day fraction into `[0.0, 1.0)` via
/// [`normalize_julian_date_split`].
///
/// A UTC or GLONASST pair that the engine stores a `:60` label as is kept bit
/// for bit, not normalized, so a label read with [`Instant::julian_date`] and
/// passed back here stays the same label. There are two such forms:
///
/// - `23:59:60` UTC as the day's own midnight with fraction `1.0`, and every
///   other label on the `f64` next above the boundary that ends the second,
///   as [`instant_from_calendar`] and [`Instant::parse_iso8601`] build it.
/// - The boundary that ends the second with a negative fraction of at most one
///   second, `(second - 61) / 86400`, as SP3 and RINEX clock epochs hold it.
///
/// Every function of this module that has the scale reads both forms as the
/// label. A split does not say where it came from, so on a day that ends with
/// an inserted second a pair of the second form is always the label here, also
/// when a caller meant `23:59:59.25` UTC by `(2457754.5, -0.75 / 86400)`. Pass
/// such an uncarried date through [`normalize_julian_date_split`] first.
///
/// The first form can coincide with a date too. A UTC date given as one `f64`
/// with fraction `0.0`, about 20 to 60 microseconds after the midnight that
/// follows an inserted second, is the `f64` next above that midnight:
/// `(2457754.5000000005, 0.0)` is the label `23:59:60.00004` of 2016-12-31, not
/// `00:00:00.00004` of 2017-01-01. [`normalize_julian_date_split`] first gives
/// the date here as well.
///
/// On the days before 1972 whose inserted step is shorter than a second, a pair
/// whose second lies after the step is refused with
/// [`TimeConversionError::InvalidLeapSecond`].
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::{
///     instant_from_calendar, instant_from_julian_date_split, TimeScale,
/// };
///
/// let label = instant_from_calendar(TimeScale::Utc, 2016, 12, 31, 23, 59, 60.5).unwrap();
/// let pair = label.julian_date().unwrap();
/// let back = instant_from_julian_date_split(TimeScale::Utc, pair.jd_whole, pair.fraction);
/// assert_eq!(back.unwrap(), label);
/// ```
pub fn instant_from_julian_date_split(
    scale: TimeScale,
    jd_whole: f64,
    fraction: f64,
) -> Result<Instant, TimeConversionError> {
    let stored = JulianDateSplit { jd_whole, fraction };
    if validate_split_finite(stored).is_ok() && leap_label(scale, stored, "fraction")?.is_some() {
        return Ok(Instant::from_julian_date(scale, stored));
    }
    let split = normalize_julian_date_split(jd_whole, fraction)?;
    Ok(Instant::from_julian_date(scale, split))
}

/// UTC date and second of the `:60` label a split stores, in either form.
fn leap_label(
    scale: TimeScale,
    split: JulianDateSplit,
    field: &'static str,
) -> Result<Option<LeapSecond>, TimeConversionError> {
    match stored_leap_label(scale, split) {
        None => Ok(None),
        Some(StoredLeapLabel::Label(label)) => Ok(Some(label)),
        Some(StoredLeapLabel::PastMinuteEnd) => Err(TimeConversionError::InvalidLeapSecond {
            field,
            scale,
            reason: "split names a :60 label after the end of its minute",
        }),
    }
}

fn refuse_leap_label(
    scale: TimeScale,
    split: JulianDateSplit,
    reason: &'static str,
) -> Result<(), TimeConversionError> {
    match leap_label(scale, split, "instant")? {
        None => Ok(()),
        Some(_) => Err(TimeConversionError::InvalidLeapSecond {
            field: "instant",
            scale,
            reason,
        }),
    }
}

/// Extract a normalized [`JulianDateSplit`] (`fraction` in `[0.0, 1.0)`) from
/// an [`Instant`] in its own scale.
///
/// - For [`InstantRepr::JulianDate`], rejects non-finite parts and `:60`
///   leap-second labels, then normalizes via [`normalize_julian_date_split`].
///   [`Instant::julian_date`] gives the stored pair of a label.
/// - For [`InstantRepr::Nanos`], converts exact J2000 nanoseconds onto the
///   `*.5` civil-midnight boundary with single-step nearest-`f64` fraction.
pub fn instant_to_julian_date_split(
    instant: Instant,
) -> Result<JulianDateSplit, TimeConversionError> {
    match instant.repr {
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            refuse_leap_label(
                instant.scale,
                split,
                "leap-second label has no normalized continuous Julian date fraction",
            )?;
            normalize_julian_date_split(split.jd_whole, split.fraction)
        }
        InstantRepr::Nanos(nanos) => {
            let mut days = nanos.div_euclid(NANOS_PER_DAY);
            let mut within_day = nanos.rem_euclid(NANOS_PER_DAY) + NANOS_PER_HALF_DAY;
            if within_day >= NANOS_PER_DAY {
                days += 1;
                within_day -= NANOS_PER_DAY;
            }
            let mut fraction = nearest_ratio(within_day, NANOS_PER_DAY as u128);
            if fraction >= 1.0 {
                days += 1;
                fraction = 0.0;
            }
            let jdn = i128::from(J2000_JULIAN_DAY_NUMBER) + days;
            let jdn_i64 = i64::try_from(jdn)
                .ok()
                .filter(|&v| is_valid_half_day_jdn(v))
                .ok_or(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "nanosecond instant exceeds split-Julian-date day range",
                })?;
            Ok(JulianDateSplit {
                jd_whole: jdn_i64 as f64 - 0.5,
                fraction,
            })
        }
    }
}

/// Normalize a scale-tagged two-part Modified Julian Date (`MJD = JD -
/// 2_400_000.5`) so that `mjd_whole` is an exact integer and `fraction` lies in
/// `[0.0, 1.0)`.
pub fn normalize_mjd_split(
    scale: TimeScale,
    mjd_whole: f64,
    fraction: f64,
) -> Result<ModifiedJulianDateSplit, TimeConversionError> {
    if !mjd_whole.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "mjd_whole" });
    }
    if !fraction.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "fraction" });
    }
    if mjd_whole.fract() == 0.0
        && mjd_whole.abs() <= MAX_EXACT_DAYS as f64
        && (0.0..1.0).contains(&fraction)
    {
        return ModifiedJulianDateSplit::new(scale, mjd_whole + 0.0, fraction + 0.0)
            .map_err(map_time_model_error);
    }

    let range_field =
        if fraction.abs() > MAX_EXACT_DAYS as f64 && mjd_whole.abs() <= MAX_EXACT_DAYS as f64 {
            "fraction"
        } else {
            "mjd_whole"
        };

    let exact = f64_to_rational(mjd_whole) + f64_to_rational(fraction);
    let floored = exact.floor();
    let mut whole = floored
        .to_integer()
        .to_i64()
        .ok_or(TimeConversionError::OutOfRange {
            field: range_field,
            reason: "carried MJD exceeds representable split range",
        })?;
    let rem = exact - floored;
    let mut frac = rational_to_f64_nearest(&rem);
    if frac >= 1.0 {
        whole = whole
            .checked_add(1)
            .ok_or(TimeConversionError::OutOfRange {
                field: range_field,
                reason: "carried MJD exceeds representable split range",
            })?;
        frac = 0.0;
    } else if frac == 0.0 {
        frac = 0.0;
    }
    if whole.unsigned_abs() > MAX_EXACT_DAYS as u64 {
        return Err(TimeConversionError::OutOfRange {
            field: range_field,
            reason: "carried MJD exceeds representable split range",
        });
    }
    ModifiedJulianDateSplit::new(scale, whole as f64 + 0.0, frac).map_err(map_time_model_error)
}

/// Construct a scale-tagged [`Instant`] from a two-part Modified Julian Date
/// (`MJD = JD - 2_400_000.5`), carrying whole days so the civil-midnight
/// `fraction` lies in `[0.0, 1.0)`.
///
/// Forms `mjd_whole + fraction` exactly and takes the nearest `f64` day
/// fraction once. The range check applies to the resulting Julian date
/// (`jd_whole + 0.5` in `(-2^50, 2^50]`), not to the MJD. For
/// already-normalized inputs, produces the exact same bits as
/// [`Instant::from_mjd_split`]. A negative `fraction` is carried, so an MJD is
/// never stored in a form that means a `:60` label.
pub fn instant_from_mjd_split(
    scale: TimeScale,
    mjd_whole: f64,
    fraction: f64,
) -> Result<Instant, TimeConversionError> {
    let split = julian_split_from_mjd_parts(mjd_whole, fraction)?;
    Ok(Instant::from_julian_date(scale, split))
}

/// Extract a normalized scale-tagged [`ModifiedJulianDateSplit`] (`fraction` in
/// `[0.0, 1.0)`) from an [`Instant`].
///
/// A split Julian date gives `jd_whole + fraction - 2_400_000.5` formed
/// exactly with the nearest `f64` day fraction taken once, the same bits as
/// [`ModifiedJulianDateSplit::from_instant`] wherever that succeeds; the range
/// check applies to the resulting MJD after any carry. A `:60` label is refused
/// with [`TimeConversionError::InvalidLeapSecond`] in both stored forms;
/// [`ModifiedJulianDateSplit::from_instant`] refuses only the first. A
/// nanosecond instant delegates to it.
pub fn instant_to_mjd_split(
    instant: Instant,
) -> Result<ModifiedJulianDateSplit, TimeConversionError> {
    match instant.repr {
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            refuse_leap_label(
                instant.scale,
                split,
                "leap-second label has no continuous Modified Julian Date",
            )?;
            let exact_mjd =
                split_jd_rational(split) - BigRational::new(MJD_EPOCH_TWICE_JD.into(), 2.into());
            mjd_split_from_exact_mjd(
                instant.scale,
                &exact_mjd,
                "instant",
                "out of split-Julian-date range",
            )
        }
        InstantRepr::Nanos(_) => {
            ModifiedJulianDateSplit::from_instant(instant).map_err(map_time_model_error)
        }
    }
}

/// Convert a two-part Julian date in `scale` into a normalized
/// [`ModifiedJulianDateSplit`] (`MJD = JD - 2_400_000.5`, `fraction` in
/// `[0.0, 1.0)`).
///
/// Forms `jd_whole + fraction - 2_400_000.5` exactly and takes the nearest
/// `f64` day fraction (ties to even) once, so the result has the
/// same bits as [`instant_to_mjd_split`] on
/// `Instant::from_julian_date(scale, JulianDateSplit { jd_whole, fraction })`.
/// A stored `:60` label is refused there and here with
/// [`TimeConversionError::InvalidLeapSecond`]. The range check applies to the
/// resulting MJD (`|mjd_whole| <= 2^50`), not to the Julian date.
pub fn mjd_split_from_julian_date_split(
    scale: TimeScale,
    jd_whole: f64,
    fraction: f64,
) -> Result<ModifiedJulianDateSplit, TimeConversionError> {
    if !jd_whole.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "jd_whole" });
    }
    if !fraction.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "fraction" });
    }
    if stored_leap_label(scale, JulianDateSplit { jd_whole, fraction }).is_some() {
        return Err(TimeConversionError::InvalidLeapSecond {
            field: "fraction",
            scale,
            reason: "leap-second label has no continuous Modified Julian Date",
        });
    }
    let exact_mjd = f64_to_rational(jd_whole) + f64_to_rational(fraction)
        - BigRational::new(MJD_EPOCH_TWICE_JD.into(), 2.into());
    mjd_split_from_exact_mjd(
        scale,
        &exact_mjd,
        range_field_for("jd_whole", jd_whole, fraction),
        "MJD exceeds representable split range",
    )
}

/// Convert a [`ModifiedJulianDateSplit`] into a normalized civil-midnight
/// [`JulianDateSplit`] (`JD = MJD + 2_400_000.5`, `fraction` in `[0.0, 1.0)`).
///
/// Forms `mjd_whole + fraction` exactly and takes the nearest `f64` day
/// fraction once. The range check applies to the resulting Julian date
/// (`jd_whole + 0.5` in `(-2^50, 2^50]`), not to the MJD.
pub fn julian_date_split_from_mjd_split(
    mjd: ModifiedJulianDateSplit,
) -> Result<JulianDateSplit, TimeConversionError> {
    julian_split_from_mjd_parts(mjd.mjd_whole, mjd.fraction)
}

/// Name the input field an out-of-range error reports: `fraction` when it
/// alone carries the excess, otherwise the whole-day field.
fn range_field_for(whole_field: &'static str, whole: f64, fraction: f64) -> &'static str {
    if fraction.abs() > MAX_EXACT_DAYS as f64 && whole.abs() <= MAX_EXACT_DAYS as f64 {
        "fraction"
    } else {
        whole_field
    }
}

/// Floor an exact day count and take the nearest `f64` (ties to even) to the
/// remainder once, carrying a remainder whose nearest `f64` is `1.0` into the
/// next day. `None` when the floored day does not fit `i64`.
fn floor_days_nearest_fraction(days: &BigRational) -> Option<(i64, f64)> {
    let floored = days.floor();
    let mut whole = floored.to_integer().to_i64()?;
    let rem = days - floored;
    let mut fraction = rational_to_f64_nearest(&rem);
    if fraction >= 1.0 {
        whole = whole.checked_add(1)?;
        fraction = 0.0;
    } else if fraction == 0.0 {
        fraction = 0.0;
    }
    Some((whole, fraction))
}

fn mjd_split_from_exact_mjd(
    scale: TimeScale,
    exact_mjd: &BigRational,
    field: &'static str,
    reason: &'static str,
) -> Result<ModifiedJulianDateSplit, TimeConversionError> {
    let out_of_range = TimeConversionError::OutOfRange { field, reason };
    let (whole, fraction) = floor_days_nearest_fraction(exact_mjd).ok_or(out_of_range)?;
    if whole.unsigned_abs() > MAX_EXACT_DAYS as u64 {
        return Err(out_of_range);
    }
    ModifiedJulianDateSplit::new(scale, whole as f64 + 0.0, fraction).map_err(map_time_model_error)
}

fn julian_split_from_mjd_parts(
    mjd_whole: f64,
    fraction: f64,
) -> Result<JulianDateSplit, TimeConversionError> {
    if !mjd_whole.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "mjd_whole" });
    }
    if !fraction.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "fraction" });
    }
    let exact_mjd = f64_to_rational(mjd_whole) + f64_to_rational(fraction);
    julian_split_from_mjd_rational(
        &exact_mjd,
        range_field_for("mjd_whole", mjd_whole, fraction),
    )
}

fn julian_split_from_mjd_rational(
    mjd_days: &BigRational,
    field: &'static str,
) -> Result<JulianDateSplit, TimeConversionError> {
    let out_of_range = TimeConversionError::OutOfRange {
        field,
        reason: "out of split-Julian-date range",
    };
    let (whole_mjd, fraction) = floor_days_nearest_fraction(mjd_days).ok_or(out_of_range)?;
    let jdn = whole_mjd
        .checked_add(MJD_EPOCH_JDN)
        .filter(|&v| is_valid_half_day_jdn(v))
        .ok_or(out_of_range)?;
    Ok(JulianDateSplit {
        jd_whole: jdn as f64 - 0.5,
        fraction,
    })
}

// ---------------------------------------------------------------------------
// 5. GPS, Galileo, BeiDou, and QZSS week and seconds of week <-> Instant
// ---------------------------------------------------------------------------

/// Convert a [`GnssWeekTow`] into a scale-tagged [`Instant`] at full
/// civil-midnight split-Julian-date precision.
///
/// Supported scales come from
/// [`crate::astro::time::gnss::week_epoch_julian_day_number`]:
/// - [`TimeScale::Gpst`], [`TimeScale::Gst`], and [`TimeScale::Qzsst`] count
///   continuous weeks from `1980-01-06T00:00:00` (RINEX 3/4 continuous week;
///   Galileo broadcast week `0` at `1999-08-22` is continuous week `1024`).
/// - [`TimeScale::Bdt`] counts continuous weeks from `2006-01-01T00:00:00 BDT`.
///
/// Negative or `>= 604_800` `tow_s` values borrow or carry whole weeks in exact
/// rational arithmetic. Refuses non-GNSS scales
/// ([`TimeConversionError::UnsupportedScale`]), non-finite `tow_s`
/// ([`TimeConversionError::NotFinite`]), and times before week `0` or above
/// `u32::MAX` weeks ([`TimeConversionError::OutOfRange`]).
pub fn instant_from_gnss_week_tow(week_tow: GnssWeekTow) -> Result<Instant, TimeConversionError> {
    let epoch_jdn = week_epoch_julian_day_number(week_tow.system).ok_or(
        TimeConversionError::UnsupportedScale {
            field: "system",
            scale: week_tow.system,
            reason: "scale has no continuous GNSS week numbering",
        },
    )?;
    if !week_tow.tow_s.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "tow_s" });
    }

    // Exact elapsed days since the week-0 epoch with the nearest `f64` day
    // fraction taken once; the week-range checks apply to the carried day.
    let total_s =
        BigRational::from_integer(BigInt::from(week_tow.week) * BigInt::from(SECONDS_PER_WEEK_I64))
            + f64_to_rational(week_tow.tow_s);
    let total_days = total_s / BigRational::from_integer(SECONDS_PER_DAY_I64.into());
    let floored = total_days.floor();
    let rem = &total_days - &floored;
    let mut whole_days_big = floored.to_integer();
    let mut fraction = rational_to_f64_nearest(&rem);
    if fraction >= 1.0 {
        whole_days_big += BigInt::from(1);
        fraction = 0.0;
    } else if fraction == 0.0 {
        fraction = 0.0;
    }
    if whole_days_big.is_negative() {
        return Err(TimeConversionError::OutOfRange {
            field: "tow_s",
            reason: "precedes constellation week 0",
        });
    }
    if &whole_days_big / BigInt::from(7) > BigInt::from(u32::MAX) {
        return Err(TimeConversionError::OutOfRange {
            field: "tow_s",
            reason: "normalized week exceeds u32::MAX",
        });
    }
    let whole_days = whole_days_big
        .to_i64()
        .ok_or(TimeConversionError::OutOfRange {
            field: "tow_s",
            reason: "exceeds split-Julian-date day range",
        })?;

    let jd_whole = (epoch_jdn + whole_days) as f64 - 0.5;
    Ok(Instant::from_julian_date(
        week_tow.system,
        JulianDateSplit { jd_whole, fraction },
    ))
}

/// Extract a normalized [`GnssWeekTow`] (`tow_s` in `[0.0, 604_800.0)`) from an
/// [`Instant`] whose scale is [`TimeScale::Gpst`], [`TimeScale::Gst`],
/// [`TimeScale::Bdt`], or [`TimeScale::Qzsst`].
///
/// Refuses other scales ([`TimeConversionError::UnsupportedScale`]), non-finite
/// splits ([`TimeConversionError::NotFinite`]), and instants before week `0` or
/// above `u32::MAX` weeks ([`TimeConversionError::OutOfRange`]).
pub fn instant_to_gnss_week_tow(instant: Instant) -> Result<GnssWeekTow, TimeConversionError> {
    let epoch_jdn = week_epoch_julian_day_number(instant.scale).ok_or(
        TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: instant.scale,
            reason: "scale has no continuous GNSS week numbering",
        },
    )?;

    match instant.repr {
        InstantRepr::Nanos(nanos) => {
            let j2000_minus_epoch_s = match instant.scale {
                TimeScale::Bdt => -J2000_TO_BDT_EPOCH_S,
                _ => GPS_EPOCH_TO_J2000_S,
            };
            let elapsed_ns = nanos
                .checked_add(j2000_minus_epoch_s * NANOS_PER_SECOND)
                .ok_or(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "out of GNSS week/TOW range",
                })?;
            if elapsed_ns < 0 {
                return Err(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "precedes constellation week 0",
                });
            }
            let mut week = elapsed_ns / NANOS_PER_WEEK;
            let rem_ns = elapsed_ns % NANOS_PER_WEEK;
            let mut tow_s = nearest_ratio(rem_ns, NANOS_PER_SECOND as u128);
            if tow_s >= SECONDS_PER_WEEK {
                week += 1;
                tow_s = 0.0;
            }
            let week_u32 = u32::try_from(week).map_err(|_| TimeConversionError::OutOfRange {
                field: "instant",
                reason: "week exceeds u32::MAX",
            })?;
            Ok(GnssWeekTow {
                system: instant.scale,
                week: week_u32,
                tow_s,
            })
        }
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            // Recognize exact 0.1-ns ticks on canonical `*.5` civil-midnight
            // and `*.0` Julian-noon splits so whole seconds and decimal/dyadic
            // subseconds recover exact `tow_s`.
            if let Some((jdn, units_of_day)) = canonical_split_civil_tick(split) {
                let days = i128::from(jdn) - i128::from(epoch_jdn);
                if days < 0 {
                    return Err(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "precedes constellation week 0",
                    });
                }
                let mut week = days / 7;
                let day_of_week = days % 7;
                let total_units =
                    day_of_week * i128::from(TENTH_NS_PER_DAY) + i128::from(units_of_day);
                let mut tow_s = nearest_ratio(total_units, TENTH_NS_PER_SECOND as u128);
                if tow_s >= SECONDS_PER_WEEK {
                    week += 1;
                    tow_s = 0.0;
                } else if tow_s == 0.0 {
                    tow_s = 0.0;
                }
                let week_u32 =
                    u32::try_from(week).map_err(|_| TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: "week exceeds u32::MAX",
                    })?;
                return Ok(GnssWeekTow {
                    system: instant.scale,
                    week: week_u32,
                    tow_s,
                });
            }

            // Exact elapsed days since the week-0 epoch with the nearest `f64`
            // seconds of week taken once; the week-range checks apply to the
            // carried week, so an instant a fraction of a picosecond before
            // week 0 whose nearest reading is `(0, 0.0)` is not refused.
            let epoch_twice_jd = epoch_jdn * 2 - 1;
            let epoch_rat = BigRational::new(epoch_twice_jd.into(), 2.into());
            let total_days =
                f64_to_rational(split.jd_whole) + f64_to_rational(split.fraction) - epoch_rat;
            let floored = total_days.floor();
            let days = floored
                .to_integer()
                .to_i64()
                .ok_or(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "out of GNSS week/TOW range",
                })?;
            let mut week = days.div_euclid(7);
            let day_of_week = days.rem_euclid(7);
            let rem_days = total_days - floored;
            let tow_rat = BigRational::from_integer((day_of_week * SECONDS_PER_DAY_I64).into())
                + rem_days * BigRational::from_integer(SECONDS_PER_DAY_I64.into());
            let mut tow_s = rational_to_f64_nearest(&tow_rat);
            if tow_s >= SECONDS_PER_WEEK {
                week += 1;
                tow_s = 0.0;
            } else if tow_s == 0.0 {
                tow_s = 0.0;
            }
            if week < 0 {
                return Err(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "precedes constellation week 0",
                });
            }
            let week_u32 = u32::try_from(week).map_err(|_| TimeConversionError::OutOfRange {
                field: "instant",
                reason: "week exceeds u32::MAX",
            })?;
            Ok(GnssWeekTow {
                system: instant.scale,
                week: week_u32,
                tow_s,
            })
        }
    }
}

/// Construct a [`TimeScale::Gpst`] [`Instant`] from GPS week number and seconds
/// of week (`1980-01-06T00:00:00 GPST`).
pub fn instant_from_gps_week_tow(week: u32, tow_s: f64) -> Result<Instant, TimeConversionError> {
    instant_from_gnss_week_tow(GnssWeekTow {
        system: TimeScale::Gpst,
        week,
        tow_s,
    })
}

/// Extract `(week, tow_s)` from a [`TimeScale::Gpst`] [`Instant`].
///
/// Refuses non-GPST instants with [`TimeConversionError::UnsupportedScale`].
pub fn instant_to_gps_week_tow(instant: Instant) -> Result<(u32, f64), TimeConversionError> {
    if instant.scale != TimeScale::Gpst {
        return Err(TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: instant.scale,
            reason: "expected TimeScale::Gpst",
        });
    }
    let wt = instant_to_gnss_week_tow(instant)?;
    Ok((wt.week, wt.tow_s))
}

/// Construct a [`TimeScale::Gst`] [`Instant`] from continuous Galileo week
/// number and seconds of week (RINEX 3/4 continuous week from
/// `1980-01-06T00:00:00`; Galileo broadcast week `0` at `1999-08-22` is
/// continuous week `1024`).
pub fn instant_from_galileo_week_tow(
    week: u32,
    tow_s: f64,
) -> Result<Instant, TimeConversionError> {
    instant_from_gnss_week_tow(GnssWeekTow {
        system: TimeScale::Gst,
        week,
        tow_s,
    })
}

/// Extract continuous `(week, tow_s)` from a [`TimeScale::Gst`] [`Instant`].
///
/// Refuses non-GST instants with [`TimeConversionError::UnsupportedScale`].
pub fn instant_to_galileo_week_tow(instant: Instant) -> Result<(u32, f64), TimeConversionError> {
    if instant.scale != TimeScale::Gst {
        return Err(TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: instant.scale,
            reason: "expected TimeScale::Gst",
        });
    }
    let wt = instant_to_gnss_week_tow(instant)?;
    Ok((wt.week, wt.tow_s))
}

/// Construct a [`TimeScale::Bdt`] [`Instant`] from BeiDou week number and
/// seconds of week (`2006-01-01T00:00:00 BDT`).
pub fn instant_from_beidou_week_tow(week: u32, tow_s: f64) -> Result<Instant, TimeConversionError> {
    instant_from_gnss_week_tow(GnssWeekTow {
        system: TimeScale::Bdt,
        week,
        tow_s,
    })
}

/// Extract `(week, tow_s)` from a [`TimeScale::Bdt`] [`Instant`].
///
/// Refuses non-BDT instants with [`TimeConversionError::UnsupportedScale`].
pub fn instant_to_beidou_week_tow(instant: Instant) -> Result<(u32, f64), TimeConversionError> {
    if instant.scale != TimeScale::Bdt {
        return Err(TimeConversionError::UnsupportedScale {
            field: "scale",
            scale: instant.scale,
            reason: "expected TimeScale::Bdt",
        });
    }
    let wt = instant_to_gnss_week_tow(instant)?;
    Ok((wt.week, wt.tow_s))
}

// ---------------------------------------------------------------------------
// 6. Binary64 J2000 seconds (lossless split) & exact whole J2000 seconds
// ---------------------------------------------------------------------------

/// Split the exact binary64 value of `j2000_s` (seconds since J2000,
/// `2000-01-01T12:00:00`) into a civil-midnight [`JulianDateSplit`] without
/// intermediate loss.
///
/// `jd_whole` is the `*.5` civil midnight opening the day, and `fraction` is
/// the nearest binary64 in `[0.0, 1.0)` (ties to even) to the exact day
/// fraction after that midnight. No leap second is applied. Every whole second
/// and dyadic fraction on the attosecond grid gets the exact same split bits as
/// [`crate::astro::time::ExactEpoch::split_julian_date`].
///
/// Returns [`TimeConversionError::NotFinite`] for non-finite `j2000_s` and
/// [`TimeConversionError::OutOfRange`] when the resulting day exceeds the exact
/// half-day range (`±2^50` days).
pub fn split_julian_date_from_binary_j2000_seconds(
    j2000_s: f64,
) -> Result<JulianDateSplit, TimeConversionError> {
    if !j2000_s.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "j2000_s" });
    }
    // Exact binary decomposition: j2000_s = significand * 2^exponent.
    let bits = j2000_s.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let mut significand = i128::from(bits & ((1_u64 << 52) - 1));
    let exponent = if biased == 0 {
        -1074
    } else {
        significand |= 1_i128 << 52;
        biased - 1075
    };
    if bits >> 63 == 1 {
        significand = -significand;
    }

    // Any exponent below -110 gives |j2000_s| < 2^-58 s, within 2^-74 day of
    // J2000 noon, so the nearest binary64 day fraction is exactly 0.5.
    if exponent < -110 {
        return Ok(JulianDateSplit {
            jd_whole: J2000_MIDNIGHT_JD,
            fraction: 0.5,
        });
    }
    // Above exponent 14, |j2000_s| >= 2^67 s > 2^50 * 86_400 s.
    if exponent > 14 {
        return Err(TimeConversionError::OutOfRange {
            field: "j2000_s",
            reason: "exceeds split-Julian-date day range",
        });
    }

    let scale = (-exponent).max(0) as u32;
    let unit = 1_i128 << scale;
    let value = significand << exponent.max(0);
    let per_day = i128::from(SECONDS_PER_DAY_I64) * unit;
    let from_midnight = value + i128::from(J2000_NOON_OFFSET_S) * unit;
    let mut day = from_midnight.div_euclid(per_day);
    let within = from_midnight.rem_euclid(per_day);

    let mut fraction = nearest_ratio(within, per_day as u128);
    if fraction >= 1.0 {
        day += 1;
        fraction = 0.0;
    }
    let jdn = i128::from(J2000_JULIAN_DAY_NUMBER) + day;
    let jdn_i64 = i64::try_from(jdn)
        .ok()
        .filter(|&v| is_valid_half_day_jdn(v))
        .ok_or(TimeConversionError::OutOfRange {
            field: "j2000_s",
            reason: "exceeds split-Julian-date day range",
        })?;
    let jd_whole = jdn_i64 as f64 - 0.5;
    Ok(JulianDateSplit { jd_whole, fraction })
}

/// Construct a scale-tagged [`Instant`] from binary64 seconds since J2000 in
/// `scale`, split losslessly at civil midnight via
/// [`split_julian_date_from_binary_j2000_seconds`].
pub fn instant_from_j2000_seconds(
    scale: TimeScale,
    j2000_s: f64,
) -> Result<Instant, TimeConversionError> {
    let split = split_julian_date_from_binary_j2000_seconds(j2000_s)?;
    Ok(Instant::from_julian_date(scale, split))
}

/// Extract continuous binary64 seconds since J2000 (`2000-01-01T12:00:00`) in
/// `instant.scale`, computed in exact arithmetic and converted once to the
/// nearest `f64` (ties to even).
///
/// A split stands for the whole second it encodes on a whole-second
/// `jd_whole`, else for the 0.1 ns tick a `*.5` or `*.0` split with `fraction`
/// in `[0.0, 1.0)` encodes (the reading [`instant_to_calendar`] and
/// [`instant_to_gnss_week_tow`] give it), else for the exact value of its two
/// parts.
///
/// Supports both [`InstantRepr::JulianDate`] and [`InstantRepr::Nanos`].
/// Refuses non-finite splits ([`TimeConversionError::NotFinite`]) and stored
/// `:60` leap-second labels ([`TimeConversionError::InvalidLeapSecond`]).
pub fn instant_to_j2000_seconds(instant: Instant) -> Result<f64, TimeConversionError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => Ok(nearest_ratio(nanos, NANOS_PER_SECOND as u128)),
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            refuse_leap_label(
                instant.scale,
                split,
                "leap-second label has no continuous J2000 second",
            )?;
            // Recognize exact whole-second splits on any boundary (including
            // *.0 noon splits) before general tick / binary-split reduction.
            if let Ok(whole_s) = split_to_whole_j2000_seconds_i128(split) {
                return Ok(whole_s as f64);
            }
            // A canonical `*.5` or `*.0` split stands for the 0.1 ns tick it
            // encodes, the same reading `instant_to_calendar` and
            // `instant_to_gnss_week_tow` give it.
            if let Some((jdn, units_of_day)) = canonical_split_civil_tick(split) {
                let days = i128::from(jdn) - i128::from(J2000_JULIAN_DAY_NUMBER);
                let ticks = (days * i128::from(SECONDS_PER_DAY_I64)
                    - i128::from(J2000_NOON_OFFSET_S))
                    * i128::from(TENTH_NS_PER_SECOND)
                    + i128::from(units_of_day);
                return Ok(nearest_ratio(ticks, TENTH_NS_PER_SECOND as u128));
            }
            let exact = exact_j2000_seconds_of_split(split.jd_whole, split.fraction)
                .or_else(|| exact_seconds_of_split_parts(split.jd_whole, split.fraction))
                .ok_or(TimeConversionError::NotFinite { field: "instant" })?;
            let seconds = exact.to_f64();
            if !seconds.is_finite() {
                return Err(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: "J2000 seconds overflow f64",
                });
            }
            Ok(seconds)
        }
    }
}

/// Construct a scale-tagged [`Instant`] from exact whole seconds since J2000
/// (`2000-01-01T12:00:00`) in `scale`, using the engine's canonical noon-anchor
/// split [`split_julian_date_from_j2000_seconds`].
///
/// Every `i64` second is representable without error.
#[must_use]
pub fn instant_from_whole_j2000_seconds(scale: TimeScale, j2000_seconds: i64) -> Instant {
    let (jd_whole, fraction) = split_julian_date_from_j2000_seconds(j2000_seconds);
    Instant::from_julian_date(scale, JulianDateSplit { jd_whole, fraction })
}

/// Extract exact whole seconds since J2000 (`2000-01-01T12:00:00`) in
/// `instant.scale`, with zero tolerance.
///
/// Supports [`InstantRepr::Nanos`] and [`InstantRepr::JulianDate`] (both `*.0`
/// noon splits from [`instant_from_whole_j2000_seconds`] and `*.5`
/// civil-midnight splits from [`instant_from_calendar`] or
/// [`instant_from_j2000_seconds`], as well as any split whose exact real sum is
/// a whole second). Refuses `:60` leap-second labels
/// ([`TimeConversionError::InvalidLeapSecond`]), non-finite splits
/// ([`TimeConversionError::NotFinite`]), fractional seconds
/// ([`TimeConversionError::NotWholeUnit`]), and whole seconds outside `i64`
/// ([`TimeConversionError::OutOfRange`]).
pub fn instant_to_whole_j2000_seconds(instant: Instant) -> Result<i64, TimeConversionError> {
    let seconds = instant_to_whole_j2000_seconds_i128(instant)?;
    i64::try_from(seconds).map_err(|_| TimeConversionError::OutOfRange {
        field: "instant",
        reason: "whole J2000 seconds exceed i64 range",
    })
}

// ---------------------------------------------------------------------------
// Inherent convenience methods on core time types
// ---------------------------------------------------------------------------

impl JulianDateSplit {
    /// Normalize `(jd_whole, fraction)` so `fraction` lies in `[0.0, 1.0)` via
    /// [`normalize_julian_date_split`].
    pub fn normalized(jd_whole: f64, fraction: f64) -> Result<Self, TimeConversionError> {
        normalize_julian_date_split(jd_whole, fraction)
    }

    /// Split exact binary64 seconds since J2000 onto civil midnight via
    /// [`split_julian_date_from_binary_j2000_seconds`].
    pub fn from_binary_j2000_seconds(j2000_s: f64) -> Result<Self, TimeConversionError> {
        split_julian_date_from_binary_j2000_seconds(j2000_s)
    }
}

impl ModifiedJulianDateSplit {
    /// Normalize `self` so `mjd_whole` is an exact integer and `fraction` lies
    /// in `[0.0, 1.0)` via [`normalize_mjd_split`].
    pub fn normalized(self) -> Result<Self, TimeConversionError> {
        normalize_mjd_split(self.scale, self.mjd_whole, self.fraction)
    }

    /// Convert a two-part Julian date in `scale` into a normalized
    /// [`ModifiedJulianDateSplit`] via [`mjd_split_from_julian_date_split`].
    pub fn from_julian_date_split(
        scale: TimeScale,
        jd_whole: f64,
        fraction: f64,
    ) -> Result<Self, TimeConversionError> {
        mjd_split_from_julian_date_split(scale, jd_whole, fraction)
    }

    /// Convert `self` into a normalized civil-midnight [`JulianDateSplit`] via
    /// [`julian_date_split_from_mjd_split`].
    pub fn to_julian_date_split(self) -> Result<JulianDateSplit, TimeConversionError> {
        julian_date_split_from_mjd_split(self)
    }
}

impl GnssWeekTow {
    /// Convert this week/TOW value into a scale-tagged [`Instant`] via
    /// [`instant_from_gnss_week_tow`].
    pub fn to_instant(self) -> Result<Instant, TimeConversionError> {
        instant_from_gnss_week_tow(self)
    }

    /// Extract a normalized [`GnssWeekTow`] from an [`Instant`] via
    /// [`instant_to_gnss_week_tow`].
    pub fn from_instant(instant: Instant) -> Result<Self, TimeConversionError> {
        instant_to_gnss_week_tow(instant)
    }
}

impl Instant {
    /// Construct an [`Instant`] in `scale` from same-scale Unix integer seconds
    /// via [`instant_from_unix_seconds`].
    pub fn from_unix_seconds(
        scale: TimeScale,
        unix_seconds: i64,
    ) -> Result<Self, TimeConversionError> {
        instant_from_unix_seconds(scale, unix_seconds)
    }

    /// Construct an [`Instant`] in `scale` from same-scale Unix integer
    /// microseconds via [`instant_from_unix_microseconds`].
    pub fn from_unix_microseconds(
        scale: TimeScale,
        unix_microseconds: i64,
    ) -> Result<Self, TimeConversionError> {
        instant_from_unix_microseconds(scale, unix_microseconds)
    }

    /// Construct an [`Instant`] in `scale` from same-scale Unix integer
    /// nanoseconds via [`instant_from_unix_nanoseconds`].
    pub fn from_unix_nanoseconds(
        scale: TimeScale,
        unix_nanoseconds: i128,
    ) -> Result<Self, TimeConversionError> {
        instant_from_unix_nanoseconds(scale, unix_nanoseconds)
    }

    /// Extract exact same-scale Unix integer seconds via
    /// [`instant_to_unix_seconds`].
    pub fn unix_seconds(&self) -> Result<i64, TimeConversionError> {
        instant_to_unix_seconds(*self)
    }

    /// Extract exact same-scale Unix integer microseconds via
    /// [`instant_to_unix_microseconds`].
    pub fn unix_microseconds(&self) -> Result<i64, TimeConversionError> {
        instant_to_unix_microseconds(*self)
    }

    /// Extract exact same-scale Unix integer nanoseconds via
    /// [`instant_to_unix_nanoseconds`].
    pub fn unix_nanoseconds(&self) -> Result<i128, TimeConversionError> {
        instant_to_unix_nanoseconds(*self)
    }

    /// Convert UTC Unix integer seconds to an [`Instant`] in `target_scale` via
    /// [`utc_unix_seconds_to_instant`].
    pub fn from_utc_unix_seconds(
        target_scale: TimeScale,
        utc_unix_seconds: i64,
    ) -> Result<Self, TimeConversionError> {
        utc_unix_seconds_to_instant(target_scale, utc_unix_seconds)
    }

    /// Convert UTC Unix integer microseconds to an [`Instant`] in
    /// `target_scale` via [`utc_unix_microseconds_to_instant`].
    pub fn from_utc_unix_microseconds(
        target_scale: TimeScale,
        utc_unix_microseconds: i64,
    ) -> Result<Self, TimeConversionError> {
        utc_unix_microseconds_to_instant(target_scale, utc_unix_microseconds)
    }

    /// Convert UTC Unix integer nanoseconds to an [`Instant`] in `target_scale`
    /// via [`utc_unix_nanoseconds_to_instant`].
    pub fn from_utc_unix_nanoseconds(
        target_scale: TimeScale,
        utc_unix_nanoseconds: i128,
    ) -> Result<Self, TimeConversionError> {
        utc_unix_nanoseconds_to_instant(target_scale, utc_unix_nanoseconds)
    }

    /// Convert `self` to exact UTC Unix integer seconds via
    /// [`instant_to_utc_unix_seconds`].
    pub fn to_utc_unix_seconds(&self) -> Result<i64, TimeConversionError> {
        instant_to_utc_unix_seconds(*self)
    }

    /// Convert `self` to exact UTC Unix integer microseconds via
    /// [`instant_to_utc_unix_microseconds`].
    pub fn to_utc_unix_microseconds(&self) -> Result<i64, TimeConversionError> {
        instant_to_utc_unix_microseconds(*self)
    }

    /// Convert `self` to exact UTC Unix integer nanoseconds via
    /// [`instant_to_utc_unix_nanoseconds`].
    pub fn to_utc_unix_nanoseconds(&self) -> Result<i128, TimeConversionError> {
        instant_to_utc_unix_nanoseconds(*self)
    }

    /// Rounded Unix seconds in this instant's scale.
    /// See [`instant_to_rounded_unix_seconds`].
    pub fn rounded_unix_seconds(
        &self,
        rounding: TimeRounding,
        leap_second: LeapSecondHandling,
    ) -> Result<i64, TimeConversionError> {
        instant_to_rounded_unix_seconds(*self, rounding, leap_second)
    }

    /// Rounded Unix microseconds in this instant's scale.
    /// See [`instant_to_rounded_unix_microseconds`].
    pub fn rounded_unix_microseconds(
        &self,
        rounding: TimeRounding,
        leap_second: LeapSecondHandling,
    ) -> Result<i64, TimeConversionError> {
        instant_to_rounded_unix_microseconds(*self, rounding, leap_second)
    }

    /// Rounded UTC Unix seconds.
    /// See [`instant_to_rounded_utc_unix_seconds`].
    pub fn to_rounded_utc_unix_seconds(
        &self,
        rounding: TimeRounding,
        leap_second: LeapSecondHandling,
    ) -> Result<i64, TimeConversionError> {
        instant_to_rounded_utc_unix_seconds(*self, rounding, leap_second)
    }

    /// Rounded UTC Unix microseconds.
    /// See [`instant_to_rounded_utc_unix_microseconds`].
    pub fn to_rounded_utc_unix_microseconds(
        &self,
        rounding: TimeRounding,
        leap_second: LeapSecondHandling,
    ) -> Result<i64, TimeConversionError> {
        instant_to_rounded_utc_unix_microseconds(*self, rounding, leap_second)
    }

    /// Rounded whole seconds since J2000 in this instant's scale.
    /// See [`instant_to_rounded_whole_j2000_seconds`].
    pub fn to_rounded_whole_j2000_seconds(
        &self,
        rounding: TimeRounding,
        leap_second: LeapSecondHandling,
    ) -> Result<i64, TimeConversionError> {
        instant_to_rounded_whole_j2000_seconds(*self, rounding, leap_second)
    }

    /// Construct from a year and a one-based fractional day of the year.
    /// See [`instant_from_day_of_year`].
    pub fn from_day_of_year(
        scale: TimeScale,
        year: i32,
        day_of_year: f64,
    ) -> Result<Self, TimeConversionError> {
        instant_from_day_of_year(scale, year, day_of_year)
    }

    /// Year and one-based fractional day of the year.
    /// See [`instant_to_day_of_year`].
    pub fn to_day_of_year(&self) -> Result<(i32, f64), TimeConversionError> {
        instant_to_day_of_year(*self)
    }

    /// Construct an [`Instant`] in `scale` from calendar fields with fractional
    /// second via [`instant_from_calendar`].
    pub fn from_calendar(
        scale: TimeScale,
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        second: f64,
    ) -> Result<Self, TimeConversionError> {
        instant_from_calendar(scale, year, month, day, hour, minute, second)
    }

    /// Extract scale-tagged calendar fields via [`instant_to_calendar`].
    pub fn to_calendar(&self) -> Result<CalendarDateTime, TimeConversionError> {
        instant_to_calendar(*self)
    }

    /// Construct an [`Instant`] from a two-part Julian date with carried whole
    /// days via [`instant_from_julian_date_split`].
    pub fn from_normalized_julian_date(
        scale: TimeScale,
        jd_whole: f64,
        fraction: f64,
    ) -> Result<Self, TimeConversionError> {
        instant_from_julian_date_split(scale, jd_whole, fraction)
    }

    /// Extract a normalized [`JulianDateSplit`] (`fraction` in `[0.0, 1.0)`)
    /// via [`instant_to_julian_date_split`].
    pub fn to_julian_date_split(&self) -> Result<JulianDateSplit, TimeConversionError> {
        instant_to_julian_date_split(*self)
    }

    /// Construct an [`Instant`] from a two-part Modified Julian Date with
    /// carried whole days via [`instant_from_mjd_split`].
    pub fn from_normalized_mjd_split(
        scale: TimeScale,
        mjd_whole: f64,
        fraction: f64,
    ) -> Result<Self, TimeConversionError> {
        instant_from_mjd_split(scale, mjd_whole, fraction)
    }

    /// Construct an [`Instant`] from a [`GnssWeekTow`] via
    /// [`instant_from_gnss_week_tow`].
    pub fn from_gnss_week_tow(week_tow: GnssWeekTow) -> Result<Self, TimeConversionError> {
        instant_from_gnss_week_tow(week_tow)
    }

    /// Extract a normalized [`GnssWeekTow`] via [`instant_to_gnss_week_tow`].
    pub fn to_gnss_week_tow(&self) -> Result<GnssWeekTow, TimeConversionError> {
        instant_to_gnss_week_tow(*self)
    }

    /// Construct an [`Instant`] in `scale` from binary64 J2000 seconds via
    /// [`instant_from_j2000_seconds`].
    pub fn from_j2000_seconds(scale: TimeScale, j2000_s: f64) -> Result<Self, TimeConversionError> {
        instant_from_j2000_seconds(scale, j2000_s)
    }

    /// Extract continuous binary64 J2000 seconds via
    /// [`instant_to_j2000_seconds`].
    pub fn to_j2000_seconds(&self) -> Result<f64, TimeConversionError> {
        instant_to_j2000_seconds(*self)
    }

    /// Construct an [`Instant`] in `scale` from exact whole J2000 seconds via
    /// [`instant_from_whole_j2000_seconds`].
    #[must_use]
    pub fn from_whole_j2000_seconds(scale: TimeScale, j2000_seconds: i64) -> Self {
        instant_from_whole_j2000_seconds(scale, j2000_seconds)
    }

    /// Extract exact whole J2000 seconds via
    /// [`instant_to_whole_j2000_seconds`].
    pub fn to_whole_j2000_seconds(&self) -> Result<i64, TimeConversionError> {
        instant_to_whole_j2000_seconds(*self)
    }
}

impl TimeScales {
    /// Resolve [`TimeScales`] from UTC Unix integer seconds using the embedded
    /// leap-second and UT1 tables.
    ///
    /// Refuses, as [`TimeScales::from_utc`] does, every time before
    /// `1960-01-01T00:00:00 UTC` and the labels skipped at the end of
    /// 1961-07-31 (from `23:59:59.95`) and 1968-01-31 (from `23:59:59.9`), as
    /// well as years above 9999.
    /// [`crate::astro::passes::UtcInstant::try_time_scales`] returns values
    /// for the first two.
    pub fn from_utc_unix_seconds(utc_unix_seconds: i64) -> Result<Self, CoverageError> {
        let (y, m, d, h, min, s) = utc_civil_for_time_scales(
            i128::from(utc_unix_seconds) * NANOS_PER_SECOND,
            "utc_unix_seconds",
        )?;
        Self::from_utc(y, m, d, h, min, s)
    }

    /// Resolve [`TimeScales`] from UTC Unix integer microseconds using the
    /// embedded leap-second and UT1 tables.
    ///
    /// Refuses the same times as [`Self::from_utc_unix_seconds`].
    pub fn from_utc_unix_microseconds(utc_unix_microseconds: i64) -> Result<Self, CoverageError> {
        let (y, m, d, h, min, s) = utc_civil_for_time_scales(
            i128::from(utc_unix_microseconds) * NANOS_PER_MICROSECOND,
            "utc_unix_microseconds",
        )?;
        Self::from_utc(y, m, d, h, min, s)
    }

    /// Resolve [`TimeScales`] from UTC Unix integer nanoseconds using the
    /// embedded leap-second and UT1 tables.
    ///
    /// Refuses the same times as [`Self::from_utc_unix_seconds`].
    pub fn from_utc_unix_nanoseconds(utc_unix_nanoseconds: i128) -> Result<Self, CoverageError> {
        let (y, m, d, h, min, s) =
            utc_civil_for_time_scales(utc_unix_nanoseconds, "utc_unix_nanoseconds")?;
        Self::from_utc(y, m, d, h, min, s)
    }

    /// Resolve [`TimeScales`] from UTC Unix integer seconds with caller-supplied
    /// tables and an explicit [`ValidityMode`].
    ///
    /// Refuses what [`TimeScales::from_utc_validated_with_tables`] refuses for
    /// the same UTC label, the skipped labels of 1961 and 1968 included.
    pub fn from_utc_unix_seconds_validated_with_tables(
        utc_unix_seconds: i64,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Validated<Self>, CoverageError> {
        let (y, m, d, h, min, s) = utc_civil_for_time_scales(
            i128::from(utc_unix_seconds) * NANOS_PER_SECOND,
            "utc_unix_seconds",
        )?;
        Self::from_utc_validated_with_tables(y, m, d, h, min, s, mode, tables)
    }

    /// Resolve [`TimeScales`] from UTC Unix integer microseconds with
    /// caller-supplied tables and an explicit [`ValidityMode`].
    ///
    /// Refuses the same times as
    /// [`Self::from_utc_unix_seconds_validated_with_tables`].
    pub fn from_utc_unix_microseconds_validated_with_tables(
        utc_unix_microseconds: i64,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Validated<Self>, CoverageError> {
        let (y, m, d, h, min, s) = utc_civil_for_time_scales(
            i128::from(utc_unix_microseconds) * NANOS_PER_MICROSECOND,
            "utc_unix_microseconds",
        )?;
        Self::from_utc_validated_with_tables(y, m, d, h, min, s, mode, tables)
    }

    /// Resolve [`TimeScales`] from UTC Unix integer nanoseconds with
    /// caller-supplied tables and an explicit [`ValidityMode`].
    ///
    /// Refuses the same times as
    /// [`Self::from_utc_unix_seconds_validated_with_tables`].
    pub fn from_utc_unix_nanoseconds_validated_with_tables(
        utc_unix_nanoseconds: i128,
        mode: ValidityMode,
        tables: TimeTables<'_>,
    ) -> Result<Validated<Self>, CoverageError> {
        let (y, m, d, h, min, s) =
            utc_civil_for_time_scales(utc_unix_nanoseconds, "utc_unix_nanoseconds")?;
        Self::from_utc_validated_with_tables(y, m, d, h, min, s, mode, tables)
    }

    /// Normalized two-part TT Julian date (`fraction` carried into `[0.0, 1.0)`).
    pub fn tt_julian_date_split(&self) -> Result<JulianDateSplit, TimeConversionError> {
        normalize_julian_date_split(self.jd_whole, self.tt_fraction)
    }

    /// Normalized two-part UT1 Julian date (`fraction` carried into `[0.0, 1.0)`).
    pub fn ut1_julian_date_split(&self) -> Result<JulianDateSplit, TimeConversionError> {
        normalize_julian_date_split(self.jd_whole, self.ut1_fraction)
    }

    /// Normalized two-part TDB Julian date (`fraction` carried into `[0.0, 1.0)`).
    pub fn tdb_julian_date_split(&self) -> Result<JulianDateSplit, TimeConversionError> {
        normalize_julian_date_split(self.jd_whole, self.tdb_fraction)
    }

    /// Normalized two-part TCG Julian date (`fraction` carried into `[0.0, 1.0)`).
    pub fn tcg_julian_date_split(&self) -> Result<JulianDateSplit, TimeConversionError> {
        normalize_julian_date_split(self.jd_whole, self.tcg_fraction())
    }

    /// Normalized two-part TCB Julian date (`fraction` carried into `[0.0, 1.0)`).
    pub fn tcb_julian_date_split(&self) -> Result<JulianDateSplit, TimeConversionError> {
        normalize_julian_date_split(self.jd_whole, self.tcb_fraction())
    }

    /// Normalized [`TimeScale::Tt`] [`Instant`].
    pub fn tt_instant(&self) -> Result<Instant, TimeConversionError> {
        Ok(Instant::from_julian_date(
            TimeScale::Tt,
            self.tt_julian_date_split()?,
        ))
    }

    /// Normalized [`TimeScale::Tdb`] [`Instant`].
    pub fn tdb_instant(&self) -> Result<Instant, TimeConversionError> {
        Ok(Instant::from_julian_date(
            TimeScale::Tdb,
            self.tdb_julian_date_split()?,
        ))
    }

    /// Normalized [`TimeScale::Tcg`] [`Instant`].
    pub fn tcg_instant(&self) -> Result<Instant, TimeConversionError> {
        Ok(Instant::from_julian_date(
            TimeScale::Tcg,
            self.tcg_julian_date_split()?,
        ))
    }

    /// Normalized [`TimeScale::Tcb`] [`Instant`].
    pub fn tcb_instant(&self) -> Result<Instant, TimeConversionError> {
        Ok(Instant::from_julian_date(
            TimeScale::Tcb,
            self.tcb_julian_date_split()?,
        ))
    }
}

fn utc_civil_for_time_scales(
    utc_unix_ns: i128,
    field: &'static str,
) -> Result<(i32, i32, i32, i32, i32, f64), CoverageError> {
    utc_civil_from_unix_nanos(utc_unix_ns, field).map_err(|_| CoverageError::InvalidInput {
        field,
        kind: TimeScaleInputErrorKind::OutOfRange,
    })
}

// ---------------------------------------------------------------------------
// Internal exact whole-unit extraction helpers
// ---------------------------------------------------------------------------

fn validate_split_finite(split: JulianDateSplit) -> Result<(), TimeConversionError> {
    if !split.jd_whole.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "jd_whole" });
    }
    if !split.fraction.is_finite() {
        return Err(TimeConversionError::NotFinite { field: "fraction" });
    }
    Ok(())
}

fn exact_tenth_nanosecond_of_day(fraction: f64) -> Option<i64> {
    if !(0.0..1.0).contains(&fraction) {
        return None;
    }
    let frac = fraction + 0.0;
    let estimate = (frac * TENTH_NS_PER_DAY as f64).round() as i64;
    for delta in [0_i64, -1, 1] {
        let candidate = estimate + delta;
        if (0..TENTH_NS_PER_DAY).contains(&candidate)
            && nearest_ratio(i128::from(candidate), TENTH_NS_PER_DAY as u128).to_bits()
                == frac.to_bits()
        {
            return Some(candidate);
        }
    }
    None
}

fn canonical_split_civil_tick(split: JulianDateSplit) -> Option<(i64, i64)> {
    if !(0.0..1.0).contains(&split.fraction) || split.jd_whole.abs() > MAX_EXACT_DAYS as f64 {
        return None;
    }
    let units = exact_tenth_nanosecond_of_day(split.fraction)?;
    if split.jd_whole.fract().abs() == 0.5 {
        let jdn = (split.jd_whole + 0.5) as i64;
        Some((jdn, units))
    } else if split.jd_whole.fract() == 0.0 {
        let noon_jdn = split.jd_whole as i64;
        if units < TENTH_NS_PER_HALF_DAY {
            Some((noon_jdn, units + TENTH_NS_PER_HALF_DAY))
        } else {
            Some((noon_jdn.checked_add(1)?, units - TENTH_NS_PER_HALF_DAY))
        }
    } else {
        None
    }
}

fn instant_to_whole_j2000_seconds_i128(instant: Instant) -> Result<i128, TimeConversionError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => {
            if nanos.rem_euclid(NANOS_PER_SECOND) != 0 {
                return Err(TimeConversionError::NotWholeUnit {
                    field: "instant",
                    reason: "nanosecond count is not a whole number of seconds",
                });
            }
            Ok(nanos.div_euclid(NANOS_PER_SECOND))
        }
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            refuse_leap_label(
                instant.scale,
                split,
                "leap-second label has no continuous whole second",
            )?;
            split_to_whole_j2000_seconds_i128(split)
        }
    }
}

enum WholeUnitFromSplit {
    Exact(i128),
    NotWhole,
    OutOfRange,
}

struct SplitWholeUnitSpec {
    day_scale: f64,
    day_scale_i128: i128,
    units_per_scaled_day: i128,
    units_per_day: u128,
    max_days: f64,
    out_of_range_reason: &'static str,
    not_whole_reason: &'static str,
}

const SPLIT_SECONDS_SPEC: SplitWholeUnitSpec = SplitWholeUnitSpec {
    day_scale: SEC_DAY_SCALE,
    day_scale_i128: SEC_DAY_SCALE_I128,
    units_per_scaled_day: SEC_PER_SCALED_DAY,
    units_per_day: SECONDS_PER_DAY_I64 as u128,
    max_days: JD_SUM_LIMIT_SECONDS_I128,
    out_of_range_reason: "split Julian date exceeds whole-second range",
    not_whole_reason: "split Julian date does not name an exact whole second",
};

const SPLIT_MICROS_SPEC: SplitWholeUnitSpec = SplitWholeUnitSpec {
    day_scale: US_DAY_SCALE,
    day_scale_i128: US_DAY_SCALE_I128,
    units_per_scaled_day: US_PER_SCALED_DAY,
    units_per_day: MICROSECONDS_PER_DAY as u128,
    max_days: JD_SUM_LIMIT_MICROS_I128,
    out_of_range_reason: "split Julian date exceeds whole-microsecond range",
    not_whole_reason: "split Julian date does not name an exact whole microsecond",
};

const SPLIT_NANOS_SPEC: SplitWholeUnitSpec = SplitWholeUnitSpec {
    day_scale: NS_DAY_SCALE,
    day_scale_i128: NS_DAY_SCALE_I128,
    units_per_scaled_day: NS_PER_SCALED_DAY,
    units_per_day: NANOS_PER_DAY as u128,
    max_days: JD_SUM_LIMIT_NANOS_I128,
    out_of_range_reason: "split Julian date exceeds whole-nanosecond range",
    not_whole_reason: "split Julian date does not name an exact whole nanosecond",
};

fn split_to_whole_j2000_seconds_i128(split: JulianDateSplit) -> Result<i128, TimeConversionError> {
    split_to_whole_j2000_unit_i128(split, &SPLIT_SECONDS_SPEC)
}

fn instant_to_whole_j2000_microseconds_i128(instant: Instant) -> Result<i128, TimeConversionError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => {
            if nanos.rem_euclid(NANOS_PER_MICROSECOND) != 0 {
                return Err(TimeConversionError::NotWholeUnit {
                    field: "instant",
                    reason: "nanosecond count is not a whole number of microseconds",
                });
            }
            Ok(nanos.div_euclid(NANOS_PER_MICROSECOND))
        }
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            refuse_leap_label(
                instant.scale,
                split,
                "leap-second label has no continuous whole microsecond",
            )?;
            split_to_whole_j2000_unit_i128(split, &SPLIT_MICROS_SPEC)
        }
    }
}

fn instant_to_whole_j2000_nanoseconds_i128(instant: Instant) -> Result<i128, TimeConversionError> {
    match instant.repr {
        InstantRepr::Nanos(nanos) => Ok(nanos),
        InstantRepr::JulianDate(split) => {
            validate_split_finite(split)?;
            refuse_leap_label(
                instant.scale,
                split,
                "leap-second label has no continuous whole nanosecond",
            )?;
            split_to_whole_j2000_unit_i128(split, &SPLIT_NANOS_SPEC)
        }
    }
}

fn split_to_whole_j2000_unit_i128(
    split: JulianDateSplit,
    spec: &SplitWholeUnitSpec,
) -> Result<i128, TimeConversionError> {
    match summed_split_whole_unit(split.jd_whole, split.fraction, spec) {
        WholeUnitFromSplit::Exact(units) => return Ok(units),
        WholeUnitFromSplit::OutOfRange => {
            return Err(TimeConversionError::OutOfRange {
                field: "instant",
                reason: spec.out_of_range_reason,
            });
        }
        WholeUnitFromSplit::NotWhole => {}
    }
    if let Some(residual) = encoded_unit_of_day(split.fraction, spec.units_per_day) {
        match summed_split_whole_unit(split.jd_whole, 0.0, spec) {
            WholeUnitFromSplit::Exact(boundary) => {
                return boundary
                    .checked_add(residual)
                    .ok_or(TimeConversionError::OutOfRange {
                        field: "instant",
                        reason: spec.out_of_range_reason,
                    });
            }
            WholeUnitFromSplit::OutOfRange => {
                return Err(TimeConversionError::OutOfRange {
                    field: "instant",
                    reason: spec.out_of_range_reason,
                });
            }
            WholeUnitFromSplit::NotWhole => {}
        }
    }
    Err(TimeConversionError::NotWholeUnit {
        field: "instant",
        reason: spec.not_whole_reason,
    })
}

fn summed_split_whole_unit(
    jd_whole: f64,
    fraction: f64,
    spec: &SplitWholeUnitSpec,
) -> WholeUnitFromSplit {
    let (sum, residue) = two_sum(jd_whole, fraction);
    if !sum.is_finite() || !residue.is_finite() || sum.abs() >= spec.max_days {
        return WholeUnitFromSplit::OutOfRange;
    }
    let scaled_sum = sum * spec.day_scale;
    let scaled_residue = residue * spec.day_scale;
    if scaled_sum.fract() != 0.0 || scaled_residue.fract() != 0.0 {
        return WholeUnitFromSplit::NotWhole;
    }
    let j2000_scaled = i128::from(J2000_JULIAN_DAY_NUMBER) * spec.day_scale_i128;
    let scaled_days = scaled_sum as i128 + scaled_residue as i128 - j2000_scaled;
    match scaled_days.checked_mul(spec.units_per_scaled_day) {
        Some(units) => WholeUnitFromSplit::Exact(units),
        None => WholeUnitFromSplit::OutOfRange,
    }
}

fn encoded_unit_of_day(fraction: f64, units_per_day: u128) -> Option<i128> {
    if !fraction.is_finite() || fraction.abs() > 1.0 {
        return None;
    }
    let units = (fraction * units_per_day as f64).round() as i128;
    if units.unsigned_abs() > units_per_day {
        return None;
    }
    (nearest_ratio(units, units_per_day).to_bits() == fraction.to_bits()).then_some(units)
}

#[cfg(test)]
#[path = "convert_tests.rs"]
mod tests;
