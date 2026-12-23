//! SP3 serialization - the inverse of the parser ([`super::Sp3::parse`]).
//!
//! Pure and deterministic: a product that serializes at all always produces
//! byte-identical text. No I/O. A read -> (merge) -> write pipeline round-trips
//! exactly: re-parsing the output yields the same epochs, satellites, positions,
//! velocities, clocks, and clock rates the product holds, value for value.
//! Header fields are derived from the product, never hardcoded: the data-used
//! and file-type descriptors, the per-satellite accuracy codes, and the first
//! `%f` line's position/velocity and clock/rate bases are written back from the
//! parsed header. The remaining `%f`/`%i` descriptor columns carry the format's
//! standard zero values, which is all the parser models of them.
//!
//! # What the writer refuses
//!
//! [`Sp3::to_sp3_string`] reports an [`Sp3WriteError`] rather than emitting text
//! that says something other than what the product holds. Every value is checked
//! against the fixed columns that carry it: text fields must be printable ASCII
//! no wider than their columns and must survive the reader's trim unchanged, the
//! header satellite list must agree with the records stored against it, each
//! header satellite must have a `01`..`99` token that reads back as itself, and
//! the per-epoch arrays must be parallel to the epoch list.
//!
//! Every numeric field is checked by writing it: the column is formatted, read
//! back the way [`Sp3::parse`] reads it, and the result - after the unit factor
//! the reader applies - must be the value the product holds, bit for bit,
//! including the sign of a zero. The intermediate division that forms a column
//! is not required to be exact on its own: a kilometre value one unit in the
//! last place off its parsed original prints the same six decimals and
//! multiplies back to the same metres, and that is what the check asks. A value
//! that fails is never rounded, truncated, shifted into a neighbouring column,
//! replaced by a default, or dropped from the output.
//!
//! The record columns are `F14.6`: millimetres for a position, picoseconds for
//! a clock. A product holding a finer value - the mean of several analysis
//! centers, an interpolated state written into a product - cannot be stated in
//! them, and the strict writer reports
//! [`Sp3WriteError::RecordValueNotRepresentable`], naming the satellite, the
//! epoch, and the value. Callers that explicitly want SP3-resolution output
//! can use [`Sp3::to_sp3_string_with_rounding`], which rounds a copy and reports
//! the maximum change for each record field. The
//! parser applies the same rule to every record value it reads, so a record
//! value read from a file always writes back. That scope is the record value,
//! not the whole product: a parsed product can still be refused on a header
//! field the parser read more loosely - the `%f` bases below are the named
//! case - or on structure no record states, such as a velocity read under a
//! `P` header.
//!
//! Accuracy exponents are retained with the bases that define them. Strict
//! writers preserve their decoded standard deviations or refuse when the
//! output header cannot state them. Callers that explicitly accept a
//! conservative increase can use
//! [`Sp3::to_sp3_string_with_accuracy_rounding`]; its report gives the maximum
//! standard-deviation increase in SI units for each field.
//!
//! The format spells some absences with a value: an all-zero position is a
//! missing orbit, an all-zero velocity is a missing velocity, and a clock column
//! at or beyond `999999.999999` is "no estimate". A stored value that would land
//! on one of those is reported as [`Sp3WriteError::RecordReadsAsAbsent`] rather
//! than emitted, so a present value is never written as an absence.
//!
//! # Epochs
//!
//! An epoch record states a calendar day and a clock time whose finest digit is
//! the 10-nanosecond tick the `F11.8` seconds field resolves, and it is checked
//! the same way a numeric column is: the candidate record is formatted, read
//! back through the civil validation and the civil-to-Julian conversion
//! [`Sp3::parse`] itself runs on an epoch line, and the instant that yields must
//! be the instant the product holds. There is no tolerance on an epoch, physical
//! or numerical. The comparison is of the instant `JulianDateSplit` defines -
//! `jd_whole + fraction`, exactly - so a split that carries the same moment
//! across the day boundary differently still compares equal, while a fraction
//! one unit in the last place away does not.
//!
//! This is stricter than a bound on how far the stored epoch sits from the
//! record could be. An epoch built by arithmetic rather than read from a file -
//! a day added to a product through its day *fraction*, say - can land a few
//! units in the last place from the instant any record states, and the record
//! that would be written then means a different time than the product holds,
//! by however little. Such an epoch is reported as
//! [`Sp3WriteError::EpochNotRestatable`], naming the epoch and how far the
//! record would move it, rather than written. Adding the day on the *boundary*
//! instead (`jd_whole + 1.0`) is exact and writes.
//!
//! Everything [`Sp3::parse`] produces restates exactly: the writer recovers the
//! same calendar fields the parser was handed, so the conversion back is the
//! same call on the same arguments. That includes a UTC-like `23:59:60` leap
//! label, which `split_julian_date` folds into the following day - the writer
//! offers the label and the ordinary next-day statement as candidates and keeps
//! whichever restates the stored split, so a leap epoch is written back as the
//! leap line it was read from. A `:60` label in the form the calendar functions
//! of [`crate::astro::time`] build is written as that label too.
//!
//! An epoch held as [`crate::astro::time::model::InstantRepr::Nanos`] is read
//! as nanoseconds from the J2000 origin (2000-01-01 12:00:00) in the instant's
//! own scale, the convention
//! [`crate::astro::time::civil::julian_date_from_instant`] documents and the
//! IONEX and RINEX clock writers read, and which the SP3 interpolation axis
//! reads too. `Sp3::parse` never builds one, but [`Sp3::epochs`] is public and
//! can be assigned one. Its record is the count's own calendar decomposition
//! in integer arithmetic, never reduced through `f64`, so it is written when
//! the count is a whole number of the 10-nanosecond ticks the seconds field
//! resolves, and reported as [`Sp3WriteError::EpochNotRestatable`] otherwise.
//! Days are whole 86,400-second days, so a count never states a `23:59:60`
//! label.
//!
//! Header numeric fields are held to the same standard, so a base or cadence
//! value re-reads as exactly the number the product holds. The parser is looser
//! than that on the `%f` bases on purpose - it keeps any finite value its source
//! field expressed - so a product can carry a base this writer declines to emit;
//! that refusal is [`Sp3WriteError::PrecisionNotRepresentable`], not a parse
//! failure.
//!
//! # What a successful write does and does not claim
//!
//! Success states that the product's modeled content is expressed exactly; it is
//! not a certificate of full SP3 conformance. `EP`/`EV` correlation records and
//! records for satellites outside the header list are not part of the parsed
//! product, so they are absent from the output. A source file carrying them does
//! not reproduce byte for byte through a read/write cycle.
//!
//! A satellite absent at an epoch is written as the SP3 missing-orbit sentinel
//! (`0.0 0.0 0.0`, bad clock), never a fabricated position - so a quarantined
//! `(sat, epoch)` cell from [`super::merge`] re-reads as missing, not zero. For
//! velocity products the matching `V` record is still emitted, using the SP3
//! missing-velocity vector and bad clock-rate sentinel when needed.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::astro::frames::iers2010::date::Offset;
use crate::astro::time::civil::civil_from_julian_day_number as civil_from_jdn;
use crate::astro::time::civil::{utc_leap_label, J2000_JULIAN_DAY_NUMBER, J2000_NOON_OFFSET_S};
use crate::astro::time::model::{Instant, InstantRepr, JulianDateSplit, TimeScale};
use crate::astro::time::scales::{julian_day_number, GLONASST_MINUS_UTC_S};
use crate::constants::{KM_TO_M, SECONDS_PER_DAY, US_TO_S};
use crate::frame::ItrfVelocityMS;
use crate::id::GnssSatelliteId;
use crate::validate;

use super::grid::{EpochLabel, TICKS_PER_SECOND};
use super::{
    decode_accuracy, intern_accuracy_base, Sp3, Sp3AccuracyBase, Sp3AccuracyValue, Sp3ClockRecord,
    Sp3DataType, Sp3Flags, Sp3RecordAccuracyCodes, Sp3State, Sp3TimeSystem, Sp3Version,
    StoredAccuracyCodeGroup, BAD_CLOCK_US, CLOCK_RATE_TO_S_PER_S, DM_S_TO_M_S,
    EPOCH_SECONDS_DECIMALS, EPOCH_SECONDS_WIDTH, LINE2_INTERVAL_DECIMALS, LINE2_INTERVAL_WIDTH,
    LINE2_MJD_FRACTION_DECIMALS, LINE2_SECONDS_OF_WEEK_DECIMALS, LINE2_SECONDS_OF_WEEK_WIDTH,
    LINE_PF_CLOCK_RATE_BASE_DECIMALS, LINE_PF_CLOCK_RATE_BASE_WIDTH, LINE_PF_POS_VEL_BASE_DECIMALS,
    LINE_PF_POS_VEL_BASE_WIDTH, MISSING_POSITION_KM, MISSING_VELOCITY_DM_S, RECORD_VALUE_DECIMALS,
    RECORD_VALUE_WIDTH,
};

/// Maximum SP3 satellite-id slots per `+` / `++` header line.
const SATS_PER_LINE: usize = 17;
/// SP3-c fixes five `+`/`++` lines (85 slots); SP3-d may use more.
const MIN_PLUS_LINES: usize = 5;
/// SP3-d retains at least four header comment records for backward
/// compatibility, even when fewer carry semantic text.
const MIN_COMMENT_LINES: usize = 4;
const SP3_TIME_TICKS_PER_SECOND: i64 = 100_000_000;
const SP3_TIME_TICKS_PER_MINUTE: i64 = 60 * SP3_TIME_TICKS_PER_SECOND;
const SP3_TIME_TICKS_PER_HOUR: i64 = 60 * SP3_TIME_TICKS_PER_MINUTE;
const SP3_TIME_TICKS_PER_DAY: i64 = 24 * SP3_TIME_TICKS_PER_HOUR;

/// Columns each emitted field occupies, in the canonical SP3 header layout.
///
/// These are the spans this writer fills, and what a value has to fit for the
/// emitted line to keep every later field in its own columns. A column the
/// format reserves as a blank separator is *not* part of the span beside it:
/// the writer emits the blank and fits the value in the columns the layout
/// names for it. This parser also reads a field back from the separator
/// onwards, so it would accept a value that took one; a reader indexing the
/// specified columns would not, and would return a truncated label.
///
/// SP3-d layout, header line 1: epoch count `I7` in columns 33-39, data used
/// `A5` in 41-45, coordinate system `A5` in 47-51, orbit type `A3` in 53-55,
/// agency `A4` in 57-60, with columns 40, 46, 52, and 56 reserved blank.
const LINE1_EPOCH_COUNT_COLUMNS: usize = 7;
const LINE1_DATA_USED_COLUMNS: usize = 5;
const LINE1_COORDINATE_SYSTEM_COLUMNS: usize = 5;
const LINE1_ORBIT_TYPE_COLUMNS: usize = 3;
const LINE1_AGENCY_COLUMNS: usize = 4;
const LINE2_GNSS_WEEK_COLUMNS: usize = 4;
const LINE2_MJD_COLUMNS: usize = 5;
/// Line 2 fractional day: `F15.13` in columns 46-60, the last field on the line.
const LINE2_MJD_FRACTION_WIDTH: usize = 15;
/// `+` line 1 satellite count (`I3`) and every 3-column satellite-id slot.
const SATELLITE_COUNT_COLUMNS: usize = 3;
const SATELLITE_TOKEN_COLUMNS: usize = 3;
/// `++` per-satellite accuracy exponent (`I3`).
const ACCURACY_CODE_COLUMNS: usize = 3;
/// First `%c` line file-type descriptor (`A2`, columns 4-5).
const PC_FILE_TYPE_COLUMNS: usize = 2;
/// Comment text (`A77`, columns 4-80).
const COMMENT_COLUMNS: usize = 77;
/// Calendar year field (`I4`) shared by header line 1 and every epoch record.
const CALENDAR_YEAR_COLUMNS: usize = 4;

/// Largest Julian Day Number magnitude the calendar inverse is evaluated at.
///
/// Around three billion years either side of the epoch, some six hundred times
/// the four-digit year field's reach and well inside what
/// [`civil_from_julian_day_number`] multiplies an `i64` by.
///
/// [`civil_from_julian_day_number`]: crate::astro::time::civil::civil_from_julian_day_number
const JDN_CONVERSION_LIMIT: f64 = (1_i64 << 40) as f64;

/// Why a product cannot be written as canonical SP3 text.
///
/// Every variant names the field that could not be expressed and the value that
/// could not be expressed in it - for a record field, the satellite and epoch
/// holding it as well - so a caller can repair the product rather than guess.
/// See the module docs for what the writer checks and why.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Sp3WriteError {
    /// A text field carries a byte canonical SP3 text cannot hold: a line break,
    /// another control byte, or a non-ASCII byte.
    TextNotColumnSafe {
        /// The header field the text belongs to.
        field: &'static str,
        /// The text as the product holds it.
        value: String,
    },
    /// A text field carries leading or trailing whitespace. The reader trims the
    /// column it is written into, so the value would come back changed.
    TextNotColumnStable {
        /// The header field the text belongs to.
        field: &'static str,
        /// The text as the product holds it.
        value: String,
    },
    /// An optional descriptor holds a blank string. Its columns spell absence
    /// with a blank, so `Some("")` would come back as `None`.
    BlankDescriptor {
        /// The header field the descriptor belongs to.
        field: &'static str,
        /// The text as the product holds it.
        value: String,
    },
    /// A comment record holds no text. The reader keeps `/*` records carrying
    /// text and treats the rest as the format's structural padding, so an empty
    /// comment would not come back at all.
    EmptyComment {
        /// Index of the comment in [`Sp3::comments`].
        index: usize,
        /// The text as the product holds it.
        value: String,
    },
    /// A text field is wider than the columns reserved for it; writing it would
    /// push every later field on the line out of its own columns.
    TextTooWide {
        /// The header field the text belongs to.
        field: &'static str,
        /// Columns the field occupies.
        columns: usize,
        /// The text as the product holds it.
        value: String,
    },
    /// An integer field holds a value wider than its columns express.
    IntegerTooWide {
        /// The header field the count belongs to.
        field: &'static str,
        /// Columns the field occupies.
        columns: usize,
        /// The value as the product holds it.
        value: u64,
    },
    /// A numeric field is not finite. SP3 fixed-column text has no form for an
    /// infinity or a NaN, and the parser keeps such a header value only so exact
    /// validation can report it as a typed integrity failure.
    NonFinite {
        /// The field the value belongs to.
        field: &'static str,
    },
    /// A finite value's `F{columns}.{decimals}` form is wider than its columns.
    NumberTooWide {
        /// The field the value belongs to.
        field: &'static str,
        /// Columns the field occupies.
        columns: usize,
        /// Decimal places the field carries.
        decimals: usize,
        /// The value as the product holds it.
        value: f64,
    },
    /// A finite value carries more precision than its `F{columns}.{decimals}`
    /// field expresses, so writing it would silently change the number.
    PrecisionNotRepresentable {
        /// The field the value belongs to.
        field: &'static str,
        /// Columns the field occupies.
        columns: usize,
        /// Decimal places the field carries.
        decimals: usize,
        /// The value as the product holds it.
        value: f64,
    },
    /// A retained record-accuracy code cannot be represented under the output `%f` bases.
    ///
    /// A merge of products with different bases can hold such codes.
    /// [`Sp3::to_sp3_string_with_accuracy_rounding`] converts them where both
    /// bases are known and positive, and reports by how much.
    AccuracyNotRepresentable {
        /// Satellite whose accuracy field cannot be stated without changing it.
        sat: GnssSatelliteId,
        /// Epoch index of the record.
        epoch_index: usize,
        /// Accuracy component name.
        component: &'static str,
        /// Original signed exponent code, or `None` for absent source basis.
        exponent: Option<i16>,
    },
    /// A retained accuracy group has no matching output record to carry it.
    AccuracyRecordMismatch {
        /// Satellite named by the detached accuracy entry.
        sat: GnssSatelliteId,
        /// Epoch index of the detached entry.
        epoch_index: usize,
    },
    /// A retained accuracy group refers to no interned `%f` source basis.
    AccuracyBasisMissing {
        /// Satellite whose record holds the invalid basis reference.
        sat: GnssSatelliteId,
        /// Epoch index of the record.
        epoch_index: usize,
    },
    /// A calendar year falls outside the four digits the header line-1 and epoch
    /// records reserve for it.
    YearNotRepresentable {
        /// Index of the epoch whose calendar year is out of range.
        epoch_index: usize,
        /// The year the epoch converts to.
        year: i64,
    },
    /// An epoch record cannot restate the instant the product holds: read back
    /// the way [`Sp3::parse`] reads an epoch line, the record states a
    /// different instant.
    EpochNotRestatable {
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
        /// Seconds-of-minute the record would state for it.
        field_seconds: f64,
        /// How far the stored epoch sits from the instant that record states,
        /// `stored - stated`. `NaN` when no candidate statement could be read
        /// back at all, which leaves no instant to measure against.
        residual_s: f64,
    },
    /// An epoch is tagged with a different time scale than the header states.
    /// The epoch records carry no scale of their own - the header's `%c`
    /// descriptor names it for the whole product - so the epoch would come back
    /// tagged with the header's.
    EpochTimeScaleMismatch {
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
        /// Scale the epoch is tagged with.
        epoch_scale: TimeScale,
        /// Scale the header states.
        header_scale: TimeScale,
    },
    /// The header's SP3 time system and core time scale disagree. One `%c`
    /// descriptor carries both, so the pair would come back reconciled.
    HeaderTimeScaleMismatch {
        /// SP3 time system the header states.
        time_system: Sp3TimeSystem,
        /// Core time scale the header states.
        time_scale: TimeScale,
    },
    /// The header's epoch count differs from the number of epochs the product
    /// holds. Header line 1 states one number, and it is the body's.
    EpochCountMismatch {
        /// Count the header states.
        declared: u64,
        /// Epochs the product holds.
        epochs: usize,
    },
    /// The per-satellite accuracy codes are not index-aligned with the header
    /// satellite list, so at least one satellite has no code of its own.
    AccuracyCodeCountMismatch {
        /// Satellites declared in the header.
        satellites: usize,
        /// Accuracy codes held against them.
        codes: usize,
    },
    /// The header satellite list names one satellite twice. The `+` lines
    /// declare each satellite once, so one of the two would be lost.
    DuplicateSatellite {
        /// The satellite declared more than once.
        sat: GnssSatelliteId,
    },
    /// A header satellite has no three-column token that reads back as the same
    /// satellite. SP3 numbers satellites `01` through `99` under every system
    /// letter; [`GnssSatelliteId::new`] enforces that range, but the fields are
    /// public, so a `prn` of `0` or of `100` and up can reach the writer. `G00`
    /// would read back as an unrepresentable token and be skipped, and `G100`
    /// does not fit the column.
    SatelliteNotRepresentable {
        /// The satellite as the product holds it.
        sat: GnssSatelliteId,
    },
    /// A stored per-epoch array is not parallel to the epoch list.
    EpochArrayLengthMismatch {
        /// The product array that does not line up.
        field: &'static str,
        /// Epochs the product holds.
        epochs: usize,
        /// Entries the array holds.
        entries: usize,
    },
    /// A satellite holds a record at an epoch but is absent from the header
    /// satellite list, so no record line would be written for it.
    UndeclaredSatelliteRecord {
        /// The satellite holding the record.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
    },
    /// A satellite holds both a state and a clock-only record at one epoch. One
    /// `P` record states one or the other, so writing the state would drop the
    /// clock record.
    ConflictingRecords {
        /// The satellite holding both.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
    },
    /// A position product holds velocity or clock-rate state. A `#dP` header
    /// declares no `V` records, so the stored value would be dropped; a product
    /// carrying velocities states so in its header.
    VelocityStateInPositionProduct {
        /// The record field holding the value.
        field: &'static str,
        /// The satellite holding it.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
    },
    /// A record field is not finite. SP3 record columns have no form for an
    /// infinity or a NaN, and the parser accepts neither.
    RecordValueNonFinite {
        /// The record field the value belongs to.
        field: &'static str,
        /// The satellite holding it.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
    },
    /// A record field's `F{columns}.{decimals}` form is wider than its columns,
    /// so writing it would push the rest of the record out of its own columns.
    RecordValueTooWide {
        /// The record field the value belongs to.
        field: &'static str,
        /// The satellite holding it.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
        /// Columns the field occupies.
        columns: usize,
        /// Decimal places the field carries.
        decimals: usize,
        /// The number the column would carry, in the format's own units.
        column_value: f64,
    },
    /// A record field's column cannot restate the value the product holds: read
    /// back the way the parser reads it, the column is a different value.
    RecordValueNotRepresentable {
        /// The record field the value belongs to.
        field: &'static str,
        /// The satellite holding it.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
        /// Columns the field occupies.
        columns: usize,
        /// Decimal places the field carries.
        decimals: usize,
        /// The value as the product holds it, in the product's own units
        /// (meters, seconds, meters per second, seconds per second).
        stored: f64,
        /// The number the column would carry, in the format's own units.
        column_value: f64,
    },
    /// A record field holds a value the format spells an absence with: an
    /// all-zero position or velocity, or a clock column at or beyond the
    /// bad-clock sentinel. Writing it would make a value the product holds come
    /// back missing.
    RecordReadsAsAbsent {
        /// The record field the value belongs to.
        field: &'static str,
        /// The satellite holding it.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
        /// The number the column would carry, in the format's own units.
        column_value: f64,
    },
    /// A record holds a native-unit value with no value in the product's own
    /// units beside it, or the other way round. One column states one or the
    /// other, so the missing half would come back filled in.
    RecordFieldsDisagree {
        /// The record field the values belong to.
        field: &'static str,
        /// The satellite holding them.
        sat: GnssSatelliteId,
        /// Index of the epoch in [`Sp3::epochs`].
        epoch_index: usize,
        /// The value in the product's own units, when it holds one.
        stored: Option<f64>,
        /// The retained native-unit value, when it holds one.
        native: Option<f64>,
    },
}

impl core::fmt::Display for Sp3WriteError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TextNotColumnSafe { field, value } => write!(
                f,
                "SP3 {field} {value:?} carries a byte fixed-column SP3 text cannot hold"
            ),
            Self::TextNotColumnStable { field, value } => write!(
                f,
                "SP3 {field} {value:?} carries whitespace its column loses when read back"
            ),
            Self::BlankDescriptor { field, value } => write!(
                f,
                "SP3 {field} {value:?} is blank, which its column reads back as an absent field"
            ),
            Self::EmptyComment { index, value } => write!(
                f,
                "SP3 comment {index} {value:?} carries no text, which its record reads back as padding"
            ),
            Self::TextTooWide {
                field,
                columns,
                value,
            } => write!(
                f,
                "SP3 {field} {value:?} is wider than its {columns} columns"
            ),
            Self::IntegerTooWide {
                field,
                columns,
                value,
            } => write!(f, "SP3 {field} {value} exceeds its {columns} columns"),
            Self::NonFinite { field } => write!(f, "SP3 {field} is not finite"),
            Self::NumberTooWide {
                field,
                columns,
                decimals,
                value,
            } => write!(
                f,
                "SP3 {field} {value} is wider than its F{columns}.{decimals} field"
            ),
            Self::PrecisionNotRepresentable {
                field,
                columns,
                decimals,
                value,
            } => write!(
                f,
                "SP3 {field} {value} is finer than its F{columns}.{decimals} field states"
            ),
            Self::AccuracyNotRepresentable {
                sat,
                epoch_index,
                component,
                exponent,
            } => write!(
                f,
                "SP3 {component} accuracy for {sat} at epoch {epoch_index} with exponent {exponent:?} cannot be represented by the output bases"
            ),
            Self::AccuracyRecordMismatch { sat, epoch_index } => write!(
                f,
                "SP3 accuracy record for {sat} at epoch {epoch_index} has no matching output record"
            ),
            Self::AccuracyBasisMissing { sat, epoch_index } => write!(
                f,
                "SP3 accuracy record for {sat} at epoch {epoch_index} refers to a missing source base"
            ),
            Self::YearNotRepresentable { epoch_index, year } => write!(
                f,
                "SP3 epoch {epoch_index} falls in year {year}, outside the 4-digit year field"
            ),
            Self::EpochNotRestatable {
                epoch_index,
                field_seconds,
                residual_s,
            } => write!(
                f,
                "SP3 epoch {epoch_index} sits {residual_s} s from the instant its record would state at {field_seconds} s"
            ),
            Self::EpochTimeScaleMismatch {
                epoch_index,
                epoch_scale,
                header_scale,
            } => write!(
                f,
                "SP3 epoch {epoch_index} is in {epoch_scale:?} but the header states {header_scale:?}"
            ),
            Self::HeaderTimeScaleMismatch {
                time_system,
                time_scale,
            } => write!(
                f,
                "SP3 header time system {} does not carry time scale {time_scale:?}",
                time_system.label()
            ),
            Self::EpochCountMismatch { declared, epochs } => write!(
                f,
                "SP3 header declares {declared} epochs but the product holds {epochs}"
            ),
            Self::AccuracyCodeCountMismatch { satellites, codes } => write!(
                f,
                "SP3 header declares {satellites} satellites but holds {codes} accuracy codes"
            ),
            Self::DuplicateSatellite { sat } => {
                write!(f, "SP3 header satellite list names {sat} more than once")
            }
            Self::SatelliteNotRepresentable { sat } => write!(
                f,
                "SP3 header satellite {:?} {} has no 01..99 token that reads back as itself",
                sat.system, sat.prn
            ),
            Self::EpochArrayLengthMismatch {
                field,
                epochs,
                entries,
            } => write!(f, "SP3 {field} holds {entries} entries for {epochs} epochs"),
            Self::UndeclaredSatelliteRecord { sat, epoch_index } => write!(
                f,
                "SP3 epoch {epoch_index} holds a record for undeclared satellite {sat}"
            ),
            Self::ConflictingRecords { sat, epoch_index } => write!(
                f,
                "SP3 epoch {epoch_index} holds both a state and a clock record for {sat}"
            ),
            Self::VelocityStateInPositionProduct {
                field,
                sat,
                epoch_index,
            } => write!(
                f,
                "SP3 position product holds a {field} for {sat} at epoch {epoch_index}"
            ),
            Self::RecordValueNonFinite {
                field,
                sat,
                epoch_index,
            } => write!(
                f,
                "SP3 {field} for {sat} at epoch {epoch_index} is not finite"
            ),
            Self::RecordValueTooWide {
                field,
                sat,
                epoch_index,
                columns,
                decimals,
                column_value,
            } => write!(
                f,
                "SP3 {field} for {sat} at epoch {epoch_index} is {column_value}, wider than its F{columns}.{decimals} field"
            ),
            Self::RecordValueNotRepresentable {
                field,
                sat,
                epoch_index,
                columns,
                decimals,
                stored,
                column_value,
            } => write!(
                f,
                "SP3 {field} {stored} for {sat} at epoch {epoch_index} is finer than the {column_value} its F{columns}.{decimals} field states"
            ),
            Self::RecordReadsAsAbsent {
                field,
                sat,
                epoch_index,
                column_value,
            } => write!(
                f,
                "SP3 {field} for {sat} at epoch {epoch_index} is {column_value}, which the format reads back as an absent value"
            ),
            Self::RecordFieldsDisagree {
                field,
                sat,
                epoch_index,
                stored,
                native,
            } => write!(
                f,
                "SP3 {field} for {sat} at epoch {epoch_index} holds {stored:?} beside native {native:?}"
            ),
        }
    }
}

impl std::error::Error for Sp3WriteError {}

/// Maximum absolute quantization change per SP3 record field, in the SI units
/// used by the corresponding product values.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sp3RoundingReport {
    /// Maximum position X change, meters.
    pub position_x_m: f64,
    /// Maximum position Y change, meters.
    pub position_y_m: f64,
    /// Maximum position Z change, meters.
    pub position_z_m: f64,
    /// Maximum velocity X change, meters per second.
    pub velocity_x_m_s: f64,
    /// Maximum velocity Y change, meters per second.
    pub velocity_y_m_s: f64,
    /// Maximum velocity Z change, meters per second.
    pub velocity_z_m_s: f64,
    /// Maximum clock offset change, seconds.
    pub clock_s: f64,
    /// Maximum clock-rate change, seconds per second.
    pub clock_rate_s_s: f64,
}

/// The explicitly selected rule for converting retained SP3 standard deviations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Sp3AccuracyRoundingPolicy {
    /// Choose the smallest finite SP3 value whose decoded standard deviation is
    /// at least the source value. Values above the finite SP3 range are refused.
    Conservative,
}

/// Maximum increase in decoded standard deviation for each SP3 accuracy field.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sp3AccuracyRoundingReport {
    /// Position X standard-deviation change, metres.
    pub position_sigma_x_m: f64,
    /// Position Y standard-deviation change, metres.
    pub position_sigma_y_m: f64,
    /// Position Z standard-deviation change, metres.
    pub position_sigma_z_m: f64,
    /// Velocity X standard-deviation change, metres per second.
    pub velocity_sigma_x_m_s: f64,
    /// Velocity Y standard-deviation change, metres per second.
    pub velocity_sigma_y_m_s: f64,
    /// Velocity Z standard-deviation change, metres per second.
    pub velocity_sigma_z_m_s: f64,
    /// Clock standard-deviation change, metres.
    pub clock_sigma_m: f64,
    /// Clock-rate standard-deviation change, metres per second.
    pub clock_rate_sigma_m_s: f64,
}

/// Record-value and accuracy-standard-deviation changes made by the opt-in writer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Sp3DetailedRoundingReport {
    /// Changes to numeric record values.
    pub record_values: Sp3RoundingReport,
    /// Changes to decoded standard deviations.
    pub accuracy_sigmas: Sp3AccuracyRoundingReport,
}

fn exact_record_value(column: f64, stored: f64, scale: f64) -> bool {
    column_read_back(column).is_some_and(|read| scaled_bits(read, scale) == stored.to_bits())
}

fn quantize_record_value(
    stored: f64,
    scale: f64,
    field: &'static str,
    site: RecordSite,
    maximum_change: &mut f64,
) -> Result<(f64, f64), Sp3WriteError> {
    let column = stored / scale;
    if !column.is_finite() {
        return Err(Sp3WriteError::RecordValueNonFinite {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
        });
    }
    let Some(read) = column_read_back(column) else {
        return Err(Sp3WriteError::RecordValueTooWide {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
            columns: RECORD_VALUE_WIDTH,
            decimals: RECORD_VALUE_DECIMALS,
            column_value: column,
        });
    };
    let rounded = read * scale;
    if !rounded.is_finite() {
        return Err(Sp3WriteError::RecordValueNonFinite {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
        });
    }
    let change = (rounded - stored).abs();
    if change.is_finite() {
        *maximum_change = maximum_change.max(change);
    }
    Ok((rounded, read))
}

impl Sp3 {
    /// Serialize this product to standard SP3 text (the format named by its
    /// header version, `c` or `d`).
    ///
    /// Pure and deterministic. Returns [`Sp3WriteError`] when the product holds
    /// state the canonical fixed-column text cannot express: a field wider than
    /// its columns, a non-finite number, a record value finer than the `F14.6`
    /// column that carries it, a value that would land on one of the format's
    /// absence sentinels, an epoch off the grid its record states, or a
    /// satellite list that disagrees with the stored records. Nothing is
    /// rounded away, shifted, defaulted, or omitted to make a write succeed - a
    /// product whose values SP3 cannot state is reported, not approximated.
    ///
    /// On success every value re-reads as the one the product holds, bit for
    /// bit. See this module's docs for the checks, the round-trip and
    /// missing-satellite guarantees, and what a successful write does not
    /// claim.
    pub fn to_sp3_string(&self) -> Result<String, Sp3WriteError> {
        self.check_structure()?;
        let mut out =
            String::with_capacity(self.epochs.len() * (self.header.satellites.len() + 4) * 61);
        self.write_header(&mut out)?;
        self.write_records(&mut out)?;
        out.push_str("EOF\n");
        Ok(out)
    }

    /// Serialize after explicitly quantizing modeled record values to the
    /// six decimal places carried by SP3 record columns.
    ///
    /// Quantization rounds to nearest at the column's decimal precision, with
    /// ties to even, using Rust's fixed precision formatter, then parses that
    /// decimal text back before applying the parser's unit conversion. It
    /// preserves the sign of zero where the formatted decimal does. Headers and epochs are never quantized. The source product
    /// is not modified; ordinary structural, width, finite-value, and sentinel
    /// checks still apply to the quantized copy.
    pub fn to_sp3_string_with_rounding(
        &self,
    ) -> Result<(String, Sp3RoundingReport), Sp3WriteError> {
        self.check_structure()?;
        let mut rounded = self.clone();
        let report = rounded.round_record_values()?;
        let text = rounded.to_sp3_string()?;
        Ok((text, report))
    }

    /// Serialize after explicitly rounding record values and conservatively
    /// converting retained standard-deviation codes to the output `%f` bases.
    ///
    /// The returned accuracy deltas are maximum absolute changes to decoded
    /// standard deviations in SI units. Unknown values and SP3 too-large
    /// sentinels are retained unchanged. The source product is never modified.
    pub fn to_sp3_string_with_accuracy_rounding(
        &self,
        policy: Sp3AccuracyRoundingPolicy,
    ) -> Result<(String, Sp3DetailedRoundingReport), Sp3WriteError> {
        self.check_structure()?;
        let mut rounded = self.clone();
        let record_values = rounded.round_record_values_without_validation()?;
        let accuracy_sigmas = rounded.round_accuracy_sigmas(policy)?;
        let text = rounded.to_sp3_string()?;
        Ok((
            text,
            Sp3DetailedRoundingReport {
                record_values,
                accuracy_sigmas,
            },
        ))
    }

    /// Whether the positions and clocks a combination reads from `epochs` for
    /// the satellites `reads` selects already survive the exact record column
    /// conversion and parser unit scaling unchanged. Nothing else the product
    /// holds enters the answer.
    pub(crate) fn positions_and_clocks_on_grid(
        &self,
        mut epochs: impl Iterator<Item = usize>,
        reads: impl Fn(&GnssSatelliteId) -> bool,
    ) -> bool {
        epochs.all(|epoch_index| {
            let states = self.states.get(epoch_index).into_iter().flatten();
            let clocks = self.clock_records.get(epoch_index).into_iter().flatten();
            states.filter(|(sat, _)| reads(sat)).all(|(_, state)| {
                state
                    .position
                    .as_array()
                    .into_iter()
                    .all(|v| exact_record_value(v / KM_TO_M, v, KM_TO_M))
                    && state
                        .clock_s
                        .is_none_or(|v| exact_record_value(v / US_TO_S, v, US_TO_S))
            }) && clocks
                .filter(|(sat, _)| reads(sat))
                .all(|(_, r)| exact_record_value(r.clock_us, r.clock_s, US_TO_S))
        })
    }

    /// Whether every clock already survives the exact record column conversion
    /// and parser unit scaling unchanged.
    pub(crate) fn clocks_on_grid(&self) -> bool {
        self.states.iter().flat_map(BTreeMap::values).all(|state| {
            state
                .clock_s
                .is_none_or(|v| exact_record_value(v / US_TO_S, v, US_TO_S))
        }) && self
            .clock_records
            .iter()
            .flat_map(BTreeMap::values)
            .all(|r| exact_record_value(r.clock_us, r.clock_s, US_TO_S))
    }

    /// Whether the product has a structure the writer accepts and every present
    /// record value already survives the exact record column conversion and
    /// parser unit scaling unchanged.
    pub(crate) fn record_values_on_grid(&self) -> bool {
        self.check_structure().is_ok() && self.values_on_grid()
    }

    /// Whether every present record value already survives the exact record
    /// column conversion and parser unit scaling unchanged. Only the values
    /// are read: a header or a record list the writer refuses for another
    /// reason does not enter the answer.
    pub(crate) fn values_on_grid(&self) -> bool {
        self.states.iter().enumerate().all(|(epoch_index, states)| {
            states.values().all(|state| {
                let p = state.position;
                [
                    (p.x_m / KM_TO_M, p.x_m, KM_TO_M),
                    (p.y_m / KM_TO_M, p.y_m, KM_TO_M),
                    (p.z_m / KM_TO_M, p.z_m, KM_TO_M),
                ]
                .into_iter()
                .all(|(column, stored, scale)| exact_record_value(column, stored, scale))
                    && state
                        .clock_s
                        .is_none_or(|v| exact_record_value(v / US_TO_S, v, US_TO_S))
                    && state.velocity.is_none_or(|v| {
                        exact_record_value(v.vx_m_s / DM_S_TO_M_S, v.vx_m_s, DM_S_TO_M_S)
                            && exact_record_value(v.vy_m_s / DM_S_TO_M_S, v.vy_m_s, DM_S_TO_M_S)
                            && exact_record_value(v.vz_m_s / DM_S_TO_M_S, v.vz_m_s, DM_S_TO_M_S)
                    })
                    && state.clock_rate_s_s.is_none_or(|v| {
                        exact_record_value(v / CLOCK_RATE_TO_S_PER_S, v, CLOCK_RATE_TO_S_PER_S)
                    })
                    && self.interp_raw.get(epoch_index).is_some()
            })
        }) && self
            .clock_records
            .iter()
            .enumerate()
            .all(|(epoch_index, records)| {
                records.values().all(|r| {
                    exact_record_value(r.clock_us, r.clock_s, US_TO_S)
                        && r.velocity.is_none_or(|v| {
                            exact_record_value(v.vx_m_s / DM_S_TO_M_S, v.vx_m_s, DM_S_TO_M_S)
                                && exact_record_value(v.vy_m_s / DM_S_TO_M_S, v.vy_m_s, DM_S_TO_M_S)
                                && exact_record_value(v.vz_m_s / DM_S_TO_M_S, v.vz_m_s, DM_S_TO_M_S)
                        })
                        && r.clock_rate_s_s.is_none_or(|v| {
                            r.clock_rate_raw.is_some_and(|raw| {
                                exact_record_value(raw, v, CLOCK_RATE_TO_S_PER_S)
                            })
                        })
                        && epoch_index < self.interp_raw.len()
                })
            })
    }

    /// Quantize all modeled record values in place and return maximum absolute
    /// changes in each SI field. Callers handling derived products should work
    /// on a clone; the public writer does so automatically.
    pub(crate) fn round_record_values(&mut self) -> Result<Sp3RoundingReport, Sp3WriteError> {
        self.check_structure()?;
        let report = self.round_record_values_without_validation()?;
        self.to_sp3_string()?;
        Ok(report)
    }

    /// Pick a shared header basis only when every retained exponent can be
    /// exactly restated under it. A failed search deliberately leaves the
    /// original header value so the strict writer can report the conflict.
    pub(crate) fn reconcile_accuracy_header_bases(&mut self) {
        if let Some(base) = self.select_common_accuracy_base(false) {
            self.header.pos_vel_base = base;
        }
        if let Some(base) = self.select_common_accuracy_base(true) {
            self.header.clock_rate_base = base;
        }
    }

    fn select_common_accuracy_base(&self, clock: bool) -> Option<Option<f64>> {
        let current = if clock {
            self.header.clock_rate_base
        } else {
            self.header.pos_vel_base
        };
        let mut candidates = vec![current];
        for basis in &self.accuracy_bases {
            let base = if clock {
                basis.clock_rate
            } else {
                basis.position_velocity
            };
            if !candidates.iter().any(|item| bases_equal(*item, base)) {
                candidates.push(base);
            }
        }
        candidates.into_iter().find(|candidate| {
            let header_ok = candidate.is_none_or(|value| {
                let (field, columns, decimals) = if clock {
                    (
                        "clock/rate base",
                        LINE_PF_CLOCK_RATE_BASE_WIDTH,
                        LINE_PF_CLOCK_RATE_BASE_DECIMALS,
                    )
                } else {
                    (
                        "pos/vel base",
                        LINE_PF_POS_VEL_BASE_WIDTH,
                        LINE_PF_POS_VEL_BASE_DECIMALS,
                    )
                };
                check_exact(value, field, columns, decimals).is_ok()
            });
            header_ok
                && self.record_accuracy_codes.iter().all(|epoch| {
                    epoch.values().all(|codes| {
                        [codes.p, codes.v]
                            .into_iter()
                            .enumerate()
                            .filter_map(|(index, group)| group.map(|group| (index == 1, group)))
                            .all(|(velocity, group)| {
                                let source = self.accuracy_bases[group.basis_index];
                                let source_base = if clock {
                                    source.clock_rate
                                } else {
                                    source.position_velocity
                                };
                                let minimum = if clock { -99 } else { -9 };
                                let maximum = if clock { 998 } else { 98 };
                                let sentinel = if clock { 999 } else { 99 };
                                let range = if clock { 3..4 } else { 0..3 };
                                let same_base = bases_equal(source_base, *candidate);
                                group.exponents[range].iter().all(|code| match code {
                                    None => true,
                                    Some(code) if *code == sentinel => true,
                                    Some(code) if same_base => (minimum..=maximum).contains(code),
                                    Some(code) => match (source_base, *candidate) {
                                        (Some(source), Some(target))
                                            if source.is_finite()
                                                && source > 0.0
                                                && target.is_finite()
                                                && target > 0.0 =>
                                        {
                                            exact_reencoded_exponent(
                                                source,
                                                *code,
                                                target,
                                                minimum,
                                                maximum,
                                                accuracy_scale(velocity, clock),
                                            )
                                            .is_some()
                                        }
                                        _ => false,
                                    },
                                })
                            })
                    })
                })
        })
    }

    fn round_record_values_without_validation(
        &mut self,
    ) -> Result<Sp3RoundingReport, Sp3WriteError> {
        self.round_record_values_with(quantize_record_value)
    }

    /// Settle the record values of a product derived from inputs on the record
    /// columns, whose arithmetic can leave the last bit of a value beside its
    /// column.
    ///
    /// `inputs_writable` says that the inputs have a structure the writer accepts
    /// and all their values on the columns. The values are then restated on the
    /// columns if the writer accepts the result. Otherwise a product the strict
    /// writer accepts as it is keeps its values. One it refuses, with a value
    /// beside its column, has every value its column can state restated, provided
    /// that `values_read_on_grid`, asked only then, finds the values the
    /// derivation read on the columns: the refusal that remains names its cause,
    /// or there is none.
    pub(crate) fn settle_derived_record_values(
        mut self,
        inputs_writable: bool,
        values_read_on_grid: impl FnOnce() -> bool,
    ) -> Self {
        if inputs_writable {
            let mut rounded = self.clone();
            if rounded.round_record_values().is_ok() {
                return rounded;
            }
        }
        if (inputs_writable || values_read_on_grid())
            && !self.values_on_grid()
            && self.to_sp3_string().is_err()
        {
            self.round_representable_record_values();
        }
        self
    }

    /// Quantize every modeled record value its column can state, and leave a
    /// value it cannot state (too wide, or not finite) as it is.
    ///
    /// For a derived product that may hold something the writer refuses. The
    /// refusal then names that, and not the last-bit noise of the arithmetic in
    /// some other record.
    fn round_representable_record_values(&mut self) {
        let kept = self.round_record_values_with(|stored, scale, field, site, change| {
            Ok(quantize_record_value(stored, scale, field, site, change)
                .unwrap_or((stored, stored / scale)))
        });
        debug_assert!(kept.is_ok(), "a value that is kept is no error");
    }

    fn round_record_values_with(
        &mut self,
        quantize: impl Fn(
            f64,
            f64,
            &'static str,
            RecordSite,
            &mut f64,
        ) -> Result<(f64, f64), Sp3WriteError>,
    ) -> Result<Sp3RoundingReport, Sp3WriteError> {
        let mut report = Sp3RoundingReport::default();
        for epoch_index in 0..self.states.len() {
            for (sat, state) in &mut self.states[epoch_index] {
                let site = RecordSite {
                    sat: *sat,
                    epoch_index,
                };
                let p = &mut state.position;
                let (x, raw_x) =
                    quantize(p.x_m, KM_TO_M, "position x", site, &mut report.position_x_m)?;
                let (y, raw_y) =
                    quantize(p.y_m, KM_TO_M, "position y", site, &mut report.position_y_m)?;
                let (z, raw_z) =
                    quantize(p.z_m, KM_TO_M, "position z", site, &mut report.position_z_m)?;
                p.x_m = x;
                p.y_m = y;
                p.z_m = z;
                let raw_clock = state
                    .clock_s
                    .map(|v| quantize(v, US_TO_S, "clock", site, &mut report.clock_s))
                    .transpose()?;
                state.clock_s = raw_clock.map(|(v, _)| v);
                if let Some(v) = &mut state.velocity {
                    v.vx_m_s = quantize(
                        v.vx_m_s,
                        DM_S_TO_M_S,
                        "velocity x",
                        site,
                        &mut report.velocity_x_m_s,
                    )?
                    .0;
                    v.vy_m_s = quantize(
                        v.vy_m_s,
                        DM_S_TO_M_S,
                        "velocity y",
                        site,
                        &mut report.velocity_y_m_s,
                    )?
                    .0;
                    v.vz_m_s = quantize(
                        v.vz_m_s,
                        DM_S_TO_M_S,
                        "velocity z",
                        site,
                        &mut report.velocity_z_m_s,
                    )?
                    .0;
                }
                state.clock_rate_s_s = state
                    .clock_rate_s_s
                    .map(|v| {
                        quantize(
                            v,
                            CLOCK_RATE_TO_S_PER_S,
                            "clock rate",
                            site,
                            &mut report.clock_rate_s_s,
                        )
                        .map(|pair| pair.0)
                    })
                    .transpose()?;
                if let Some(raw) = self.interp_raw[epoch_index].get_mut(sat) {
                    raw.km = [raw_x, raw_y, raw_z];
                    raw.clock_us = raw_clock.map(|(_, raw_value)| raw_value);
                }
            }
            for (sat, record) in &mut self.clock_records[epoch_index] {
                let site = RecordSite {
                    sat: *sat,
                    epoch_index,
                };
                let (new_clock, raw_clock) =
                    quantize(record.clock_s, US_TO_S, "clock", site, &mut report.clock_s)?;
                record.clock_us = raw_clock;
                record.clock_s = new_clock;
                if let Some(v) = &mut record.velocity {
                    v.vx_m_s = quantize(
                        v.vx_m_s,
                        DM_S_TO_M_S,
                        "velocity x",
                        site,
                        &mut report.velocity_x_m_s,
                    )?
                    .0;
                    v.vy_m_s = quantize(
                        v.vy_m_s,
                        DM_S_TO_M_S,
                        "velocity y",
                        site,
                        &mut report.velocity_y_m_s,
                    )?
                    .0;
                    v.vz_m_s = quantize(
                        v.vz_m_s,
                        DM_S_TO_M_S,
                        "velocity z",
                        site,
                        &mut report.velocity_z_m_s,
                    )?
                    .0;
                }
                let rounded_rate = record
                    .clock_rate_s_s
                    .map(|v| {
                        quantize(
                            v,
                            CLOCK_RATE_TO_S_PER_S,
                            "clock rate",
                            site,
                            &mut report.clock_rate_s_s,
                        )
                    })
                    .transpose()?;
                if let Some((value, raw)) = rounded_rate {
                    record.clock_rate_raw = Some(raw);
                    record.clock_rate_s_s = Some(value);
                } else {
                    record.clock_rate_raw = None;
                }
            }
        }
        self.dense_index = super::DenseIndexCache::new();
        Ok(report)
    }

    fn round_accuracy_sigmas(
        &mut self,
        policy: Sp3AccuracyRoundingPolicy,
    ) -> Result<Sp3AccuracyRoundingReport, Sp3WriteError> {
        let mut report = Sp3AccuracyRoundingReport::default();
        match policy {
            Sp3AccuracyRoundingPolicy::Conservative => {}
        }
        for (epoch_index, entries) in self.record_accuracy_codes.iter_mut().enumerate() {
            for (sat, codes) in entries {
                for (group, velocity) in [(&mut codes.p, false), (&mut codes.v, true)] {
                    let Some(mut stored) = *group else { continue };
                    let source = self.accuracy_bases[stored.basis_index];
                    let target = Sp3AccuracyBase {
                        position_velocity: self.header.pos_vel_base,
                        clock_rate: self.header.clock_rate_base,
                    };
                    let mut rebase = false;
                    for axis in 0..4 {
                        let (
                            source_base,
                            target_base,
                            minimum,
                            maximum,
                            sentinel,
                            scale,
                            component,
                            delta,
                        ) = accuracy_field(velocity, axis, source, target, &mut report);
                        let Some(exponent) = stored.exponents[axis] else {
                            continue;
                        };
                        if exponent == sentinel {
                            continue;
                        }
                        let same_base = bases_equal(source_base, target_base);
                        let source_sigma =
                            decode_accuracy(Some(exponent), sentinel, source_base, scale);
                        let Sp3AccuracyValue::Known(source_sigma) = source_sigma else {
                            if !same_base {
                                return Err(Sp3WriteError::AccuracyNotRepresentable {
                                    sat: *sat,
                                    epoch_index,
                                    component,
                                    exponent: Some(exponent),
                                });
                            }
                            continue;
                        };
                        if same_base && (minimum..=maximum).contains(&exponent) {
                            continue;
                        }
                        let base = target_base.filter(|b| b.is_finite() && *b > 0.0).ok_or(
                            Sp3WriteError::AccuracyNotRepresentable {
                                sat: *sat,
                                epoch_index,
                                component,
                                exponent: Some(exponent),
                            },
                        )?;
                        let output_exp = (minimum..=maximum)
                            .filter_map(|candidate| {
                                match decode_accuracy(Some(candidate), sentinel, Some(base), scale)
                                {
                                    Sp3AccuracyValue::Known(value) if value >= source_sigma => {
                                        Some((value, candidate))
                                    }
                                    _ => None,
                                }
                            })
                            .min_by(|(a, _), (b, _)| a.total_cmp(b))
                            .map(|(_, exponent)| exponent)
                            .ok_or(Sp3WriteError::AccuracyNotRepresentable {
                                sat: *sat,
                                epoch_index,
                                component,
                                exponent: Some(exponent),
                            })?;
                        let output_sigma =
                            match decode_accuracy(Some(output_exp), sentinel, Some(base), scale) {
                                Sp3AccuracyValue::Known(value) => value,
                                _ => {
                                    return Err(Sp3WriteError::AccuracyNotRepresentable {
                                        sat: *sat,
                                        epoch_index,
                                        component,
                                        exponent: Some(exponent),
                                    })
                                }
                            };
                        let change = (output_sigma - source_sigma).abs();
                        *delta = delta.max(change);
                        stored.exponents[axis] = Some(output_exp);
                        rebase = true;
                    }
                    if rebase {
                        stored.basis_index = intern_accuracy_base(&mut self.accuracy_bases, target);
                    }
                    *group = Some(stored);
                }
            }
        }
        Ok(report)
    }

    /// Check the product's shape before any value is formatted: the header
    /// against itself, the satellite list against the codes and records held
    /// for it, and the per-epoch arrays against the epoch list. These are the
    /// conditions under which the record loop would otherwise invent an
    /// accuracy code, drop a stored record, or write a header field that says
    /// something the product does not.
    fn check_structure(&self) -> Result<(), Sp3WriteError> {
        let h = &self.header;
        // One `%c` descriptor carries both the SP3 label and the core scale the
        // parser derives from it, so a pair that disagrees cannot be written:
        // the product would come back with the pair the label implies.
        if h.time_scale != h.time_system.time_scale() {
            return Err(Sp3WriteError::HeaderTimeScaleMismatch {
                time_system: h.time_system,
                time_scale: h.time_scale,
            });
        }
        // Header line 1 states one epoch count, and the parser reads it back as
        // the number of epoch records. Writing the body count under a header
        // field that says otherwise would drop the stated one.
        if h.num_epochs != self.epochs.len() as u64 {
            return Err(Sp3WriteError::EpochCountMismatch {
                declared: h.num_epochs,
                epochs: self.epochs.len(),
            });
        }
        if h.satellite_accuracy_codes.len() != h.satellites.len() {
            return Err(Sp3WriteError::AccuracyCodeCountMismatch {
                satellites: h.satellites.len(),
                codes: h.satellite_accuracy_codes.len(),
            });
        }
        let mut declared = BTreeSet::new();
        for sat in &h.satellites {
            if !declared.insert(*sat) {
                return Err(Sp3WriteError::DuplicateSatellite { sat: *sat });
            }
            // The token is checked by reading it back the way the `+` line
            // parser does. A satellite whose fields bypassed the constructor
            // (`prn` 0, or 100 and up) either spills out of its three columns
            // or reads back as an unrepresentable token and is skipped, and
            // either way the declaration would not come back.
            let token = sat.to_string();
            if token.len() != SATELLITE_TOKEN_COLUMNS
                || super::parse_sv_token(&token, Some(h.version)) != Some(*sat)
            {
                return Err(Sp3WriteError::SatelliteNotRepresentable { sat: *sat });
            }
        }

        let epochs = self.epochs.len();
        for (field, entries) in [
            ("satellite states", self.states.len()),
            ("clock records", self.clock_records.len()),
            ("record accuracy", self.record_accuracy_codes.len()),
            ("interpolation nodes", self.interp_raw.len()),
            ("epoch seconds", self.epoch_j2000_s.len()),
        ] {
            if entries != epochs {
                return Err(Sp3WriteError::EpochArrayLengthMismatch {
                    field,
                    epochs,
                    entries,
                });
            }
        }

        let positions_only = matches!(self.header.data_type, Sp3DataType::Position);
        for (epoch_index, (states, clocks)) in
            self.states.iter().zip(&self.clock_records).enumerate()
        {
            for (sat, accuracy) in &self.record_accuracy_codes[epoch_index] {
                if !states.contains_key(sat) && !clocks.contains_key(sat) {
                    return Err(Sp3WriteError::AccuracyRecordMismatch {
                        sat: *sat,
                        epoch_index,
                    });
                }
                if accuracy
                    .p
                    .is_some_and(|group| group.basis_index >= self.accuracy_bases.len())
                    || accuracy
                        .v
                        .is_some_and(|group| group.basis_index >= self.accuracy_bases.len())
                {
                    return Err(Sp3WriteError::AccuracyBasisMissing {
                        sat: *sat,
                        epoch_index,
                    });
                }
                if positions_only && accuracy.v.is_some() {
                    return Err(Sp3WriteError::AccuracyRecordMismatch {
                        sat: *sat,
                        epoch_index,
                    });
                }
            }
            // A record held against a satellite the header never declares would
            // simply not be written: the record loop walks the header list.
            // Report it rather than dropping it.
            for sat in states.keys().chain(clocks.keys()) {
                if !declared.contains(sat) {
                    return Err(Sp3WriteError::UndeclaredSatelliteRecord {
                        sat: *sat,
                        epoch_index,
                    });
                }
            }
            // One `P` record per satellite per epoch states either an orbit or
            // the missing-orbit sentinel with a clock. Holding both, the record
            // loop writes the state and the clock record is never emitted.
            for sat in states.keys() {
                if clocks.contains_key(sat) {
                    return Err(Sp3WriteError::ConflictingRecords {
                        sat: *sat,
                        epoch_index,
                    });
                }
            }
            // A `P` product writes no `V` records at all, so any velocity or
            // clock rate it holds would be dropped without a column to name it.
            if positions_only {
                for (sat, state) in states {
                    check_position_product_state(
                        *sat,
                        epoch_index,
                        state.velocity,
                        [state.clock_rate_s_s, None],
                    )?;
                }
                for (sat, record) in clocks {
                    check_position_product_state(
                        *sat,
                        epoch_index,
                        record.velocity,
                        [record.clock_rate_s_s, record.clock_rate_raw],
                    )?;
                }
            }
        }
        Ok(())
    }

    fn write_header(&self, out: &mut String) -> Result<(), Sp3WriteError> {
        let h = &self.header;
        let version = match h.version {
            Sp3Version::A => 'a',
            Sp3Version::B => 'b',
            Sp3Version::C => 'c',
            Sp3Version::D => 'd',
        };
        let dtype = match h.data_type {
            Sp3DataType::Position => 'P',
            Sp3DataType::Velocity => 'V',
        };

        // Line 1: version/type, first-epoch calendar (cosmetic - the parser reads
        // epochs from the `*` lines), epoch count, data descriptor, coordinate
        // system, orbit type, agency. Columns match the parser's field offsets.
        // The start epoch is the product's own first epoch. SP3 sets no minimum
        // epoch count, and RTKLIB `readsp3` reads a file that carries only a
        // header; a product with no epoch states its own declared line-1 start
        // (see `epochless_start`).
        let dt = match self.epochs.first() {
            Some(first) => self.format_calendar(first, 0)?,
            None => label_calendar(epochless_start(self)?, 0, h.time_system)?,
        };
        let data = optional_text(h.data_used.as_deref(), "data used", LINE1_DATA_USED_COLUMNS)?;
        check_text(
            &h.coordinate_system,
            "coordinate system",
            LINE1_COORDINATE_SYSTEM_COLUMNS,
        )?;
        check_text(&h.orbit_type, "orbit type", LINE1_ORBIT_TYPE_COLUMNS)?;
        check_text(&h.agency, "agency", LINE1_AGENCY_COLUMNS)?;
        let epoch_count = self.epochs.len() as u64;
        check_integer(epoch_count, "epoch count", LINE1_EPOCH_COUNT_COLUMNS)?;
        // Columns 40, 46, 52, and 56 are the format's reserved blanks and are
        // written as blanks; each label sits in the columns the layout gives it.
        let _ = writeln!(
            out,
            "#{version}{dtype}{dt} {n:>7} {data:<5} {coord:>5} {orbit:>3} {agency:>4}",
            n = epoch_count,
            coord = h.coordinate_system,
            orbit = h.orbit_type,
            agency = h.agency,
        );

        // Line 2 (`##`): GPS week, seconds-of-week, epoch interval, MJD, MJD frac.
        check_integer(u64::from(h.gnss_week), "GNSS week", LINE2_GNSS_WEEK_COLUMNS)?;
        check_exact(
            h.seconds_of_week,
            "seconds-of-week",
            LINE2_SECONDS_OF_WEEK_WIDTH,
            LINE2_SECONDS_OF_WEEK_DECIMALS,
        )?;
        check_exact(
            h.epoch_interval_s,
            "epoch interval",
            LINE2_INTERVAL_WIDTH,
            LINE2_INTERVAL_DECIMALS,
        )?;
        check_integer(u64::from(h.mjd), "MJD", LINE2_MJD_COLUMNS)?;
        check_exact(
            h.mjd_fraction,
            "MJD fraction",
            LINE2_MJD_FRACTION_WIDTH,
            LINE2_MJD_FRACTION_DECIMALS,
        )?;
        let _ = writeln!(
            out,
            "## {wk:>4} {sow:15.8} {interval:14.8} {mjd:>5} {frac:15.13}",
            wk = h.gnss_week,
            sow = h.seconds_of_week,
            interval = h.epoch_interval_s,
            mjd = h.mjd,
            frac = h.mjd_fraction,
        );

        // `+` satellite-id lines and `++` accuracy-exponent lines. The satellite
        // list and the codes are index-aligned by `check_structure`, so every
        // declared satellite writes its own code and none is invented.
        let sats = &h.satellites;
        check_integer(
            sats.len() as u64,
            "satellite count",
            SATELLITE_COUNT_COLUMNS,
        )?;
        let n_lines = MIN_PLUS_LINES.max(sats.len().div_ceil(SATS_PER_LINE));
        for line in 0..n_lines {
            // `+` line: first carries the count in columns 3-5; all start ids at 9.
            if line == 0 {
                let _ = write!(out, "+  {:>3}   ", sats.len());
            } else {
                out.push_str("+        ");
            }
            for slot in 0..SATS_PER_LINE {
                match sats.get(line * SATS_PER_LINE + slot) {
                    Some(sat) => {
                        let _ = write!(out, "{sat}");
                    }
                    None => out.push_str("  0"),
                }
            }
            out.push('\n');
        }
        for line in 0..n_lines {
            out.push_str("++       ");
            for slot in 0..SATS_PER_LINE {
                let idx = line * SATS_PER_LINE + slot;
                // A slot past the satellite list is the format's zero padding,
                // not a satellite whose code went missing: `check_structure`
                // has already required one code per declared satellite.
                let code = h.satellite_accuracy_codes.get(idx).copied().unwrap_or(0);
                check_integer(
                    u64::from(code),
                    "satellite accuracy code",
                    ACCURACY_CODE_COLUMNS,
                )?;
                let _ = write!(out, "{code:>3}");
            }
            out.push('\n');
        }

        // `%c` descriptors: the first carries the file type in columns 4-5 and
        // the time system in columns 10-12, both of which the parser reads back.
        // Its remaining columns, and the whole second `%c` line, are the
        // format's filler. The first `%f` line carries the position/velocity and
        // clock/rate bases the parser reads; its two trailing floats and the
        // second `%f` line are the standard zeros. `%i` is standard throughout.
        let tsys = h.time_system.label();
        let ft = optional_text(h.file_type.as_deref(), "file type", PC_FILE_TYPE_COLUMNS)?;
        let _ = writeln!(
            out,
            "%c {ft:<2} cc {tsys} ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc"
        );
        out.push_str("%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc\n");
        let pv_base = optional_base(
            h.pos_vel_base,
            "pos/vel base",
            LINE_PF_POS_VEL_BASE_WIDTH,
            LINE_PF_POS_VEL_BASE_DECIMALS,
        )?;
        let clk_base = optional_base(
            h.clock_rate_base,
            "clock/rate base",
            LINE_PF_CLOCK_RATE_BASE_WIDTH,
            LINE_PF_CLOCK_RATE_BASE_DECIMALS,
        )?;
        let _ = writeln!(
            out,
            "%f {pv_base} {clk_base}  0.00000000000  0.000000000000000"
        );
        out.push_str("%f  0.0000000  0.000000000  0.00000000000  0.000000000000000\n");
        out.push_str("%i    0    0    0    0      0      0      0      0         0\n");
        out.push_str("%i    0    0    0    0      0      0      0      0         0\n");

        // Provenance comments (e.g. merge derivation) are preserved when present.
        for (index, comment) in self.comments.iter().enumerate() {
            check_comment(comment, index)?;
            let _ = writeln!(out, "/* {comment}");
        }
        for _ in self.comments.len()..MIN_COMMENT_LINES {
            out.push_str("/*\n");
        }
        Ok(())
    }

    fn write_records(&self, out: &mut String) -> Result<(), Sp3WriteError> {
        let with_velocity = matches!(self.header.data_type, Sp3DataType::Velocity);
        for (idx, epoch) in self.epochs.iter().enumerate() {
            let dt = self.format_calendar(epoch, idx)?;
            let _ = writeln!(out, "*  {dt}");

            let states = &self.states[idx];
            let clock_records = &self.clock_records[idx];
            // Every header satellite gets a record at every epoch; an absent one
            // is the missing-orbit sentinel (so a quarantined cell is "missing",
            // never a fabricated zero position). Velocity products also get the
            // paired V record, using the missing-velocity sentinel as needed.
            for sat in &self.header.satellites {
                let site = RecordSite {
                    sat: *sat,
                    epoch_index: idx,
                };
                let accuracy = self.record_accuracy_codes[idx]
                    .get(sat)
                    .copied()
                    .unwrap_or_default();
                if let Some(state) = states.get(sat) {
                    write_state_record(out, site, state, with_velocity, accuracy, self)?;
                } else if let Some(clock_rec) = clock_records.get(sat) {
                    write_clock_record(out, site, clock_rec, with_velocity, accuracy, self)?;
                } else {
                    let _ = writeln!(
                        out,
                        "P{sat}{:14.6}{:14.6}{:14.6}{:14.6}",
                        MISSING_POSITION_KM, MISSING_POSITION_KM, MISSING_POSITION_KM, BAD_CLOCK_US
                    );
                    if with_velocity {
                        write_velocity_record(out, site, None, None, None, None, self)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The SP3 epoch-line / line-1 calendar fields, `YYYY MM DD HH MM
    /// SS.SSSSSSSS`.
    ///
    /// The record carries no time scale of its own, so the epoch must be in the
    /// scale the header states. `epoch_index` names the epoch in any error,
    /// including for header line 1, whose calendar fields are the first
    /// epoch's. An integer-nanosecond epoch is stated by
    /// [`nanos_calendar`]; what follows describes a split Julian date.
    ///
    /// The statement is then checked by reading it: the candidate calendar
    /// fields are formatted, read back through the same civil conversion
    /// [`Sp3::parse`] runs on an epoch line, and the instant that yields must be
    /// the instant the product holds - exactly, as a value. Nothing here is a
    /// tolerance. A number of the last-place noise a physical bound would have
    /// to absorb is not roundoff at all but a different stored epoch: a
    /// fraction of `f64::from_bits(0.5f64.to_bits() + 1)` is 9.6 picoseconds
    /// past noon and states the same `12  0  0.00000000` a fraction of exactly
    /// `0.5` does, while an ordinary parsed epoch eleven seconds after J2000
    /// leaves the very same last-place residual behind in the tick count and
    /// must be written. Only the readback separates them.
    ///
    /// Equality is of the instant, not of the two `f64`s that carry it:
    /// `JulianDateSplit` defines the instant as `jd_whole + fraction`, and two
    /// splits that divide the same instant differently across the day boundary
    /// are the same epoch. See [`exact_instant`].
    fn format_calendar(
        &self,
        epoch: &Instant,
        epoch_index: usize,
    ) -> Result<String, Sp3WriteError> {
        if epoch.scale != self.header.time_scale {
            return Err(Sp3WriteError::EpochTimeScaleMismatch {
                epoch_index,
                epoch_scale: epoch.scale,
                header_scale: self.header.time_scale,
            });
        }
        let split = match epoch.repr {
            InstantRepr::JulianDate(split) => split,
            InstantRepr::Nanos(nanos) => {
                return nanos_calendar(nanos, epoch_index, self.header.time_system);
            }
        };
        // `Sp3::epochs` is public and `JulianDateSplit`'s fields are public, so
        // a split this constructor never validated can arrive here. A
        // non-finite part has no calendar fields at all, and the tick and day
        // roundings below would turn it into a plausible-looking date.
        if !split.jd_whole.is_finite() || !split.fraction.is_finite() {
            return Err(Sp3WriteError::NonFinite {
                field: "epoch Julian date",
            });
        }
        let (primary, alternative) = epoch_candidates(split, self.header.time_system);
        if !(0..10i64.pow(CALENDAR_YEAR_COLUMNS as u32)).contains(&primary.year) {
            return Err(Sp3WriteError::YearNotRepresentable {
                epoch_index,
                year: primary.year,
            });
        }
        // The seconds field is formed from a whole tick count within a minute,
        // so it lands in its columns; the check states that rather than
        // assuming it.
        check_finite_width(
            primary.seconds,
            "epoch seconds",
            EPOCH_SECONDS_WIDTH,
            EPOCH_SECONDS_DECIMALS,
        )?;

        // What the refusal reports: the first statement that could be read back
        // at all, and how far the epoch it names sits from the stored one.
        let mut field_seconds = primary.seconds;
        let mut residual_s = f64::NAN;
        let mut measured = false;
        for fields in core::iter::once(primary).chain(alternative) {
            if !(0..10i64.pow(CALENDAR_YEAR_COLUMNS as u32)).contains(&fields.year) {
                continue;
            }
            let text = fields.record_text();
            let Some(restated) = restated_split(&text, self.header.time_system) else {
                // A statement this parser would not accept back - a `23:59:60`
                // label on a day that carries no leap second - is not a
                // statement of this epoch, whatever its arithmetic says.
                continue;
            };
            if stating_civil(fields, split, self.header.time_system).is_some() {
                return Ok(text);
            }
            // The split a 2.x reader built from the same line (the clock
            // fields summed in `f64`, then divided by the day) states this
            // text too: an instant read before 3.0.0 stays writable.
            if restated_split_2x(&text, self.header.time_system)
                .is_some_and(|restated_2x| exact_instant(restated_2x) == exact_instant(split))
            {
                return Ok(text);
            }
            if !measured {
                field_seconds = fields.seconds;
                residual_s = elapsed_seconds(split, restated);
                measured = true;
            }
        }
        Err(Sp3WriteError::EpochNotRestatable {
            epoch_index,
            field_seconds,
            residual_s,
        })
    }
}

/// The satellite and epoch a record value belongs to, carried into any refusal
/// so a caller can find the cell rather than search for it.
#[derive(Debug, Clone, Copy)]
struct RecordSite {
    sat: GnssSatelliteId,
    epoch_index: usize,
}

fn write_accuracy_fields(
    out: &mut String,
    site: RecordSite,
    group: Option<StoredAccuracyCodeGroup>,
    velocity: bool,
    product: &Sp3,
) -> Result<bool, Sp3WriteError> {
    let Some(group) = group else {
        return Ok(false);
    };
    if group.exponents.iter().all(Option::is_none) {
        return Ok(false);
    }
    let source = product.accuracy_bases[group.basis_index];
    let target = Sp3AccuracyBase {
        position_velocity: product.header.pos_vel_base,
        clock_rate: product.header.clock_rate_base,
    };
    let axis_names = if velocity {
        ["velocity x", "velocity y", "velocity z"]
    } else {
        ["position x", "position y", "position z"]
    };
    let mut axes = [String::new(), String::new(), String::new()];
    for index in 0..3 {
        axes[index] = format_accuracy_exponent(
            group.exponents[index],
            99,
            -9,
            98,
            source.position_velocity,
            target.position_velocity,
            accuracy_scale(velocity, false),
            2,
            axis_names[index],
            site,
        )?;
    }
    let clock = format_accuracy_exponent(
        group.exponents[3],
        999,
        -99,
        998,
        source.clock_rate,
        target.clock_rate,
        accuracy_scale(velocity, true),
        3,
        if velocity { "clock rate" } else { "clock" },
        site,
    )?;
    out.push(' ');
    out.push_str(&axes[0]);
    out.push(' ');
    out.push_str(&axes[1]);
    out.push(' ');
    out.push_str(&axes[2]);
    out.push(' ');
    out.push_str(&clock);
    out.push(' ');
    Ok(true)
}

fn bases_equal(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
        _ => false,
    }
}

fn accuracy_scale(velocity: bool, clock: bool) -> f64 {
    match (velocity, clock) {
        (false, false) => 1e-3,
        (true, false) => 1e-7,
        (false, true) => crate::constants::C_M_S * 1e-12,
        (true, true) => crate::constants::C_M_S * 1e-16,
    }
}

fn accuracy_field(
    velocity: bool,
    axis: usize,
    source: Sp3AccuracyBase,
    target: Sp3AccuracyBase,
    report: &mut Sp3AccuracyRoundingReport,
) -> (
    Option<f64>,
    Option<f64>,
    i16,
    i16,
    i16,
    f64,
    &'static str,
    &mut f64,
) {
    match (velocity, axis) {
        (false, 0) => (
            source.position_velocity,
            target.position_velocity,
            -9,
            98,
            99,
            1e-3,
            "position x",
            &mut report.position_sigma_x_m,
        ),
        (false, 1) => (
            source.position_velocity,
            target.position_velocity,
            -9,
            98,
            99,
            1e-3,
            "position y",
            &mut report.position_sigma_y_m,
        ),
        (false, 2) => (
            source.position_velocity,
            target.position_velocity,
            -9,
            98,
            99,
            1e-3,
            "position z",
            &mut report.position_sigma_z_m,
        ),
        (false, _) => (
            source.clock_rate,
            target.clock_rate,
            -99,
            998,
            999,
            crate::constants::C_M_S * 1e-12,
            "clock",
            &mut report.clock_sigma_m,
        ),
        (true, 0) => (
            source.position_velocity,
            target.position_velocity,
            -9,
            98,
            99,
            1e-7,
            "velocity x",
            &mut report.velocity_sigma_x_m_s,
        ),
        (true, 1) => (
            source.position_velocity,
            target.position_velocity,
            -9,
            98,
            99,
            1e-7,
            "velocity y",
            &mut report.velocity_sigma_y_m_s,
        ),
        (true, 2) => (
            source.position_velocity,
            target.position_velocity,
            -9,
            98,
            99,
            1e-7,
            "velocity z",
            &mut report.velocity_sigma_z_m_s,
        ),
        (true, _) => (
            source.clock_rate,
            target.clock_rate,
            -99,
            998,
            999,
            crate::constants::C_M_S * 1e-16,
            "clock rate",
            &mut report.clock_rate_sigma_m_s,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn format_accuracy_exponent(
    exponent: Option<i16>,
    too_large_code: i16,
    minimum: i16,
    maximum: i16,
    source_base: Option<f64>,
    target_base: Option<f64>,
    scale: f64,
    width: usize,
    component: &'static str,
    site: RecordSite,
) -> Result<String, Sp3WriteError> {
    let Some(exponent) = exponent else {
        return Ok(" ".repeat(width));
    };
    if exponent == too_large_code {
        return Ok(format!("{exponent:>width$}"));
    }
    let same_base = match (source_base, target_base) {
        (None, None) => true,
        (Some(source), Some(target)) => source.to_bits() == target.to_bits(),
        _ => false,
    };
    let output_exponent = if same_base {
        exponent
    } else {
        let output_base = target_base.filter(|base| base.is_finite() && *base > 0.0);
        let source_base = source_base.filter(|base| base.is_finite() && *base > 0.0);
        match (source_base, output_base) {
            (Some(source), Some(target)) => exact_reencoded_exponent(
                source, exponent, target, minimum, maximum, scale,
            )
            .ok_or(Sp3WriteError::AccuracyNotRepresentable {
                sat: site.sat,
                epoch_index: site.epoch_index,
                component,
                exponent: Some(exponent),
            })?,
            _ => {
                return Err(Sp3WriteError::AccuracyNotRepresentable {
                    sat: site.sat,
                    epoch_index: site.epoch_index,
                    component,
                    exponent: Some(exponent),
                });
            }
        }
    };
    if output_exponent < minimum || output_exponent > maximum {
        return Err(Sp3WriteError::AccuracyNotRepresentable {
            sat: site.sat,
            epoch_index: site.epoch_index,
            component,
            exponent: Some(exponent),
        });
    }
    Ok(format!("{output_exponent:>width$}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExactPositiveRational {
    numerator: u64,
    denominator: u64,
    binary_exponent: i32,
}

impl ExactPositiveRational {
    fn from_f64(value: f64, reciprocal: bool) -> Option<Self> {
        if !value.is_finite() || value <= 0.0 {
            return None;
        }
        let bits = value.to_bits();
        let encoded_exponent = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (significand, mut binary_exponent) = if encoded_exponent == 0 {
            (fraction, -1074)
        } else {
            ((1_u64 << 52) | fraction, encoded_exponent - 1023 - 52)
        };
        if significand == 0 {
            return None;
        }
        let trailing_zeros = significand.trailing_zeros();
        let odd_significand = significand >> trailing_zeros;
        binary_exponent += trailing_zeros as i32;
        Some(if reciprocal {
            Self {
                numerator: 1,
                denominator: odd_significand,
                binary_exponent: -binary_exponent,
            }
        } else {
            Self {
                numerator: odd_significand,
                denominator: 1,
                binary_exponent,
            }
        })
    }

    fn exact_root(self, degree: u32) -> Option<Self> {
        let numerator = exact_integer_root(self.numerator, degree)?;
        let denominator = exact_integer_root(self.denominator, degree)?;
        if self.binary_exponent % degree as i32 != 0 {
            return None;
        }
        Some(Self {
            numerator,
            denominator,
            binary_exponent: self.binary_exponent / degree as i32,
        })
    }

    fn exactly_equals(self, other: Self) -> bool {
        self.binary_exponent == other.binary_exponent
            && u128::from(self.numerator) * u128::from(other.denominator)
                == u128::from(other.numerator) * u128::from(self.denominator)
    }
}

fn exact_integer_root(value: u64, degree: u32) -> Option<u64> {
    if degree == 0 {
        return None;
    }
    if value == 1 || degree == 1 {
        return Some(value);
    }
    let bit_length = 64 - value.leading_zeros();
    if degree > bit_length {
        return None;
    }
    let upper_shift = bit_length.div_ceil(degree);
    let mut low = 1_u64;
    let mut high = 1_u64 << upper_shift;
    while low <= high {
        let candidate = low + (high - low) / 2;
        match compare_integer_power(candidate, degree, value) {
            core::cmp::Ordering::Equal => return Some(candidate),
            core::cmp::Ordering::Less => low = candidate + 1,
            core::cmp::Ordering::Greater => high = candidate - 1,
        }
    }
    None
}

fn compare_integer_power(base: u64, exponent: u32, limit: u64) -> core::cmp::Ordering {
    let limit = u128::from(limit);
    let base = u128::from(base);
    let mut value = 1_u128;
    for _ in 0..exponent {
        if base != 0 && value > limit / base {
            return core::cmp::Ordering::Greater;
        }
        value *= base;
    }
    value.cmp(&limit)
}

fn exact_reencoded_exponent(
    source_base: f64,
    source_exponent: i16,
    target_base: f64,
    minimum: i16,
    maximum: i16,
    scale: f64,
) -> Option<i16> {
    if source_base == 1.0 || source_exponent == 0 {
        return (minimum..=maximum).contains(&0).then_some(0);
    }
    if target_base == 1.0 {
        return exact_power_is_one(source_base, source_exponent).then_some(0);
    }
    let source = ExactPositiveRational::from_f64(source_base, source_exponent < 0)?;
    (minimum..=maximum).find(|&target_exponent| {
        exact_accuracy_powers_equal(source, source_exponent, target_base, target_exponent)
            && decode_accuracy(Some(source_exponent), i16::MAX, Some(source_base), scale)
                == decode_accuracy(Some(target_exponent), i16::MAX, Some(target_base), scale)
    })
}

fn exact_power_is_one(base: f64, exponent: i16) -> bool {
    exponent == 0 || base == 1.0
}

fn exact_accuracy_powers_equal(
    source: ExactPositiveRational,
    source_exponent: i16,
    target_base: f64,
    target_exponent: i16,
) -> bool {
    if target_exponent == 0 {
        return exact_power_is_one_from_rational(source, source_exponent);
    }
    let Some(target) = ExactPositiveRational::from_f64(target_base, target_exponent < 0) else {
        return false;
    };
    let left_degree = u32::from(source_exponent.unsigned_abs());
    let right_degree = u32::from(target_exponent.unsigned_abs());
    let divisor = greatest_common_divisor(left_degree, right_degree);
    let left_root_degree = right_degree / divisor;
    let right_root_degree = left_degree / divisor;
    let Some(left_root) = source.exact_root(left_root_degree) else {
        return false;
    };
    let Some(right_root) = target.exact_root(right_root_degree) else {
        return false;
    };
    left_root.exactly_equals(right_root)
}

fn exact_power_is_one_from_rational(base: ExactPositiveRational, exponent: i16) -> bool {
    exponent == 0 || (base.numerator == base.denominator && base.binary_exponent == 0)
}

fn greatest_common_divisor(mut left: u32, mut right: u32) -> u32 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

/// A `P` record for a satellite the product holds a state for, plus the paired
/// `V` record for a velocity product.
fn write_state_record(
    out: &mut String,
    site: RecordSite,
    state: &Sp3State,
    with_velocity: bool,
    accuracy: Sp3RecordAccuracyCodes,
    product: &Sp3,
) -> Result<(), Sp3WriteError> {
    let p = state.position;
    let x_km = p.x_m / KM_TO_M;
    let y_km = p.y_m / KM_TO_M;
    let z_km = p.z_m / KM_TO_M;
    let read_x = check_record_value(x_km, p.x_m, KM_TO_M, "position x", site)?;
    let read_y = check_record_value(y_km, p.y_m, KM_TO_M, "position y", site)?;
    let read_z = check_record_value(z_km, p.z_m, KM_TO_M, "position z", site)?;
    // An all-zero position is how SP3 says "no orbit here". A state whose
    // columns would land on it is a position the reader gives back as missing.
    if read_x == MISSING_POSITION_KM
        && read_y == MISSING_POSITION_KM
        && read_z == MISSING_POSITION_KM
    {
        return Err(Sp3WriteError::RecordReadsAsAbsent {
            field: "position",
            sat: site.sat,
            epoch_index: site.epoch_index,
            column_value: MISSING_POSITION_KM,
        });
    }
    let clk = clock_column(None, state.clock_s, US_TO_S, "clock", site)?;
    let sat = site.sat;
    let _ = write!(out, "P{sat}{x_km:14.6}{y_km:14.6}{z_km:14.6}{clk:14.6}");
    let accuracy_written = write_accuracy_fields(out, site, accuracy.p, false, product)?;
    write_record_flags(out, state.flags, accuracy_written);
    out.push('\n');
    if with_velocity {
        write_velocity_record(
            out,
            site,
            state.velocity,
            None,
            state.clock_rate_s_s,
            accuracy.v,
            product,
        )?;
    }
    Ok(())
}

/// A `P` record for a satellite the product holds only a clock for: the
/// missing-orbit sentinel with the record's own clock beside it.
fn write_clock_record(
    out: &mut String,
    site: RecordSite,
    record: &Sp3ClockRecord,
    with_velocity: bool,
    accuracy: Sp3RecordAccuracyCodes,
    product: &Sp3,
) -> Result<(), Sp3WriteError> {
    let clk = clock_column(
        Some(record.clock_us),
        Some(record.clock_s),
        US_TO_S,
        "clock",
        site,
    )?;
    let sat = site.sat;
    let _ = write!(
        out,
        "P{sat}{:14.6}{:14.6}{:14.6}{clk:14.6}",
        MISSING_POSITION_KM, MISSING_POSITION_KM, MISSING_POSITION_KM,
    );
    let accuracy_written = write_accuracy_fields(out, site, accuracy.p, false, product)?;
    write_record_flags(out, record.flags, accuracy_written);
    out.push('\n');
    if with_velocity {
        write_velocity_record(
            out,
            site,
            record.velocity,
            record.clock_rate_raw,
            record.clock_rate_s_s,
            accuracy.v,
            product,
        )?;
    }
    Ok(())
}

/// The `V` record paired with a `P` record, carrying the velocity and clock
/// rate when the product holds them and the format's sentinels when it does not.
fn write_velocity_record(
    out: &mut String,
    site: RecordSite,
    velocity: Option<ItrfVelocityMS>,
    clock_rate_raw: Option<f64>,
    clock_rate_s_s: Option<f64>,
    accuracy: Option<StoredAccuracyCodeGroup>,
    product: &Sp3,
) -> Result<(), Sp3WriteError> {
    let (vx, vy, vz) = match velocity {
        Some(v) => {
            let vx = v.vx_m_s / DM_S_TO_M_S;
            let vy = v.vy_m_s / DM_S_TO_M_S;
            let vz = v.vz_m_s / DM_S_TO_M_S;
            let read_x = check_record_value(vx, v.vx_m_s, DM_S_TO_M_S, "velocity x", site)?;
            let read_y = check_record_value(vy, v.vy_m_s, DM_S_TO_M_S, "velocity y", site)?;
            let read_z = check_record_value(vz, v.vz_m_s, DM_S_TO_M_S, "velocity z", site)?;
            // The all-zero velocity vector is the format's "no velocity here".
            if read_x == MISSING_VELOCITY_DM_S
                && read_y == MISSING_VELOCITY_DM_S
                && read_z == MISSING_VELOCITY_DM_S
            {
                return Err(Sp3WriteError::RecordReadsAsAbsent {
                    field: "velocity",
                    sat: site.sat,
                    epoch_index: site.epoch_index,
                    column_value: MISSING_VELOCITY_DM_S,
                });
            }
            (vx, vy, vz)
        }
        None => (
            MISSING_VELOCITY_DM_S,
            MISSING_VELOCITY_DM_S,
            MISSING_VELOCITY_DM_S,
        ),
    };
    let rate = clock_column(
        clock_rate_raw,
        clock_rate_s_s,
        CLOCK_RATE_TO_S_PER_S,
        "clock rate",
        site,
    )?;
    let sat = site.sat;
    let _ = write!(out, "V{sat}{vx:14.6}{vy:14.6}{vz:14.6}{rate:14.6}");
    let accuracy_written = write_accuracy_fields(out, site, accuracy, true, product)?;
    write_record_flags(out, Sp3Flags::default(), accuracy_written);
    out.push('\n');
    Ok(())
}

/// The column a clock or clock-rate field is written in.
///
/// `stored` is the value in the product's own units (seconds, or seconds per
/// second) and `scale` is the factor the reader applies to the column to get
/// back to them. `native` is the column's own number as the product retained
/// it: a clock-only record keeps the microseconds it was read from, exactly as
/// the ASCII stated them.
///
/// The retained native value is what the column carries whenever it is both
/// restatable and consistent - it restates itself through the column, and the
/// reader's multiplication takes it back to `stored`. That is what makes a
/// product read from a file write back unchanged. When the two disagree, the
/// value in the product's own units is the one every consumer reads and the one
/// the column states; a native value derived from it rather than read can sit
/// one unit in the last place away, and that difference is not a second
/// estimate to preserve. A retained native value with no stored value beside it
/// is a different matter: no column states both a number and an absence, and
/// the mismatch is reported.
///
/// An absent value is written as the bad-clock sentinel, which is how SP3 says
/// "no estimate"; a present one that would land on it is refused instead.
fn clock_column(
    native: Option<f64>,
    stored: Option<f64>,
    scale: f64,
    field: &'static str,
    site: RecordSite,
) -> Result<f64, Sp3WriteError> {
    let Some(stored) = stored else {
        if let Some(native) = native {
            return Err(Sp3WriteError::RecordFieldsDisagree {
                field,
                sat: site.sat,
                epoch_index: site.epoch_index,
                stored: None,
                native: Some(native),
            });
        }
        return Ok(BAD_CLOCK_US);
    };
    let column = match native {
        Some(native)
            if restates_itself(native) && scaled_bits(native, scale) == stored.to_bits() =>
        {
            native
        }
        _ => stored / scale,
    };
    let read = check_record_value(column, stored, scale, field, site)?;
    if read.abs() >= BAD_CLOCK_US {
        return Err(Sp3WriteError::RecordReadsAsAbsent {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
            column_value: column,
        });
    }
    Ok(column)
}

/// Whether a record column can restate `value` itself, before any unit factor.
fn restates_itself(value: f64) -> bool {
    column_read_back(value).is_some_and(|read| read.to_bits() == value.to_bits())
}

/// The bits of `column * scale`, the product the reader forms from a column.
fn scaled_bits(column: f64, scale: f64) -> u64 {
    (column * scale).to_bits()
}

/// The value the parser reads back from a record column holding `value`, or
/// `None` when the column cannot hold it at all.
///
/// The parser trims the fixed column and parses what is left, so the text below
/// is the column's content without its padding.
fn column_read_back(value: f64) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    let decimals = RECORD_VALUE_DECIMALS;
    let text = format!("{value:.decimals$}");
    if text.len() > RECORD_VALUE_WIDTH {
        return None;
    }
    text.parse::<f64>().ok()
}

#[cfg(all(test, sidereon_repo_tests))]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod rounding_tests {
    use super::*;
    use crate::frame::ItrfVelocityMS;

    const FIXTURE: &str = include_str!("../../tests/fixtures/sp3/trimmed_go_static.sp3");

    #[test]
    fn rounds_real_sub_column_values_and_reports_literal_si_changes_without_mutation() {
        let mut product = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        let sat = product.header.satellites[0];
        let state = product.states[0].get_mut(&sat).expect("first state");
        state.position.x_m = 26_560_000.000_4;
        state.position.y_m = -20_000_000.000_3;
        state.position.z_m = 5_000_000.000_6;
        state.clock_s = Some(1.234_567_89e-6);
        let before = product.clone();

        assert!(matches!(
            product.to_sp3_string(),
            Err(Sp3WriteError::RecordValueNotRepresentable { .. })
        ));
        let (text, report) = product
            .to_sp3_string_with_rounding()
            .expect("explicit rounding write");

        assert_eq!(product, before);
        assert!(text.contains("26560.000000"));
        assert!((report.position_x_m - 0.0004).abs() < 1e-8);
        assert!((report.position_y_m - 0.0003).abs() < 1e-8);
        assert!((report.position_z_m - 0.0004).abs() < 1e-8);
        assert!((report.clock_s - 1.1e-13).abs() < 1e-14);
    }

    /// A derived product keeps what the strict writer accepts, and is restated on
    /// the columns only where the writer refuses it.
    #[test]
    fn settling_restates_only_what_the_strict_writer_refuses() {
        let mut product = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        let sat = product.header.satellites[0];
        let node = product.interp_raw[0].get_mut(&sat).expect("first node");
        let column = node.km[0];
        node.km[0] = column.next_up();
        let text = product
            .to_sp3_string()
            .expect("the records are on the columns");
        let settle = |product: &Sp3, inputs_writable, read_on_grid| {
            product
                .clone()
                .settle_derived_record_values(inputs_writable, || read_on_grid)
        };
        let node_x = |product: &Sp3| product.interp_raw[0][&sat].km[0];

        // Accepted as it is: the last bit of the node stays.
        let kept = settle(&product, false, true);
        assert_eq!(node_x(&kept).to_bits(), column.next_up().to_bits());
        assert_eq!(kept.to_sp3_string().as_ref(), Ok(&text));
        // Inputs the writer accepts: always restated.
        let restated = settle(&product, true, true);
        assert_eq!(node_x(&restated).to_bits(), column.to_bits());

        // A record beside its column is refused, and restated.
        let state = product.states[0].get_mut(&sat).expect("first state");
        state.position.x_m = state.position.x_m.next_up();
        assert!(product.to_sp3_string().is_err());
        let restated = settle(&product, false, true);
        assert_eq!(node_x(&restated).to_bits(), column.to_bits());
        assert_eq!(restated.to_sp3_string().as_ref(), Ok(&text));
        // Not when the values read were finer than the columns.
        assert_eq!(settle(&product, false, false), product);
    }

    #[test]
    fn refuses_quantization_that_would_turn_a_present_orbit_into_missing() {
        let mut product = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        let sat = product.header.satellites[0];
        let state = product.states[0].get_mut(&sat).expect("first state");
        state.position.x_m = 0.0001;
        state.position.y_m = 0.0;
        state.position.z_m = 0.0;

        assert!(matches!(
            product.to_sp3_string_with_rounding(),
            Err(Sp3WriteError::RecordReadsAsAbsent {
                field: "position",
                ..
            })
        ));
    }

    fn velocity_product() -> Sp3 {
        let mut product = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        product.header.data_type = Sp3DataType::Velocity;
        product
    }

    #[test]
    fn reports_all_eight_si_maxima_across_records_and_is_idempotent() {
        let mut product = velocity_product();
        let first = product.header.satellites[0];
        let second = product.header.satellites[1];
        let state = product.states[0].get_mut(&first).expect("first state");
        state.position.x_m = 26_560_000.000_4;
        state.position.y_m = -20_000_000.000_3;
        state.position.z_m = 5_000_000.000_6;
        state.clock_s = Some(1.234_567_89e-6);
        state.velocity = Some(ItrfVelocityMS {
            vx_m_s: 2_500.000_040_04,
            vy_m_s: -1_500.000_060_06,
            vz_m_s: 500.000_060_06,
        });
        state.clock_rate_s_s = Some(1.234_567_890_1e-10);
        let other = product.states[1]
            .get_mut(&second)
            .expect("second epoch state");
        other.position.x_m = 11_111_000.000_1;
        other.velocity = Some(ItrfVelocityMS {
            vx_m_s: 1_000.000_010_01,
            vy_m_s: -900.000_010_01,
            vz_m_s: 800.000_010_01,
        });
        other.clock_rate_s_s = Some(4.000_000_1e-10);
        let before = product.clone();

        assert!(matches!(
            product.to_sp3_string(),
            Err(Sp3WriteError::RecordValueNotRepresentable { .. })
        ));
        let (text, report) = product
            .to_sp3_string_with_rounding()
            .expect("explicit rounding write");
        assert_eq!(product, before);
        assert!(text.contains("26560.000000"));
        assert!((report.position_x_m - 0.0004).abs() < 1e-8);
        assert!((report.position_y_m - 0.0003).abs() < 1e-8);
        assert!((report.position_z_m - 0.0004).abs() < 1e-8);
        assert!((report.velocity_x_m_s - 0.000_000_04).abs() < 1e-10);
        assert!((report.velocity_y_m_s - 0.000_000_04).abs() < 1e-10);
        assert!((report.velocity_z_m_s - 0.000_000_04).abs() < 1e-10);
        assert!((report.clock_s - 1.1e-13).abs() < 1e-14);
        assert!((report.clock_rate_s_s - 1.1e-17).abs() < 1e-18);

        let mut quantized = product.clone();
        quantized.round_record_values().expect("first quantization");
        assert_eq!(
            quantized
                .round_record_values()
                .expect("idempotent quantization"),
            Sp3RoundingReport::default()
        );
        let reread = Sp3::parse(text.as_bytes()).expect("rounded text parses");
        let epochs = quantized.epochs_j2000_seconds();
        let query = (epochs[0] + epochs[1]) / 2.0;
        assert_eq!(
            quantized
                .position_at_j2000_seconds(first, query)
                .expect("quantized interpolation"),
            reread
                .position_at_j2000_seconds(first, query)
                .expect("roundtrip interpolation")
        );
    }

    #[test]
    fn refuses_clock_and_velocity_sentinels_created_by_rounding() {
        let mut clock = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        let sat = clock.header.satellites[0];
        clock.states[0].get_mut(&sat).expect("first state").clock_s =
            Some(999_999.999_998_9 * US_TO_S);
        assert!(matches!(
            clock.to_sp3_string_with_rounding(),
            Err(Sp3WriteError::RecordReadsAsAbsent { field: "clock", .. })
        ));

        let mut velocity = velocity_product();
        let sat = velocity.header.satellites[0];
        let state = velocity.states[0].get_mut(&sat).expect("first state");
        state.velocity = Some(ItrfVelocityMS {
            vx_m_s: 0.000_000_01,
            vy_m_s: 0.0,
            vz_m_s: 0.0,
        });
        assert!(matches!(
            velocity.to_sp3_string_with_rounding(),
            Err(Sp3WriteError::RecordReadsAsAbsent {
                field: "velocity",
                ..
            })
        ));
    }

    #[test]
    fn refuses_non_finite_and_overwide_record_values() {
        let mut non_finite = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        let sat = non_finite.header.satellites[0];
        non_finite.states[0]
            .get_mut(&sat)
            .expect("first state")
            .position
            .x_m = f64::NAN;
        assert!(matches!(
            non_finite.to_sp3_string_with_rounding(),
            Err(Sp3WriteError::RecordValueNonFinite {
                field: "position x",
                ..
            })
        ));

        let mut overwide = Sp3::parse(FIXTURE.as_bytes()).expect("fixture parses");
        let sat = overwide.header.satellites[0];
        overwide.states[0]
            .get_mut(&sat)
            .expect("first state")
            .position
            .x_m = 1.0e99;
        assert!(matches!(
            overwide.to_sp3_string_with_rounding(),
            Err(Sp3WriteError::RecordValueTooWide {
                field: "position x",
                ..
            })
        ));
    }
}

/// A `%f` base column: the value in its canonical `Fw.d` form, or the blank
/// field the parser reads back as "no base declared".
fn optional_base(
    base: Option<f64>,
    field: &'static str,
    columns: usize,
    decimals: usize,
) -> Result<String, Sp3WriteError> {
    match base {
        Some(base) => {
            check_exact(base, field, columns, decimals)?;
            Ok(format!("{base:columns$.decimals$}"))
        }
        None => Ok(" ".repeat(columns)),
    }
}

fn write_record_flags(out: &mut String, flags: Sp3Flags, accuracy_written: bool) {
    let last_col = if flags.orbit_predicted {
        Some(79)
    } else if flags.maneuver {
        Some(78)
    } else if flags.clock_predicted {
        Some(75)
    } else if flags.clock_event {
        Some(74)
    } else {
        None
    };
    let Some(last_col) = last_col else {
        return;
    };

    let first_flag_column = if accuracy_written { 74 } else { 60 };
    for col in first_flag_column..=last_col {
        out.push(match col {
            74 if flags.clock_event => 'E',
            75 if flags.clock_predicted => 'P',
            78 if flags.maneuver => 'M',
            79 if flags.orbit_predicted => 'P',
            _ => ' ',
        });
    }
}

/// A fixed-column text field must be printable ASCII, fit its columns, and
/// survive the reader.
///
/// Anything else changes what the line says: a line break or a control byte
/// turns one record into two or into something no reader can column-index, a
/// non-ASCII byte makes the byte offsets stop matching the columns, and an
/// over-wide value pushes every later field off its own columns. The reader
/// trims the column it takes a label from, so a label padded with its own
/// whitespace comes back a different string and is reported rather than
/// quietly shortened.
fn check_text(value: &str, field: &'static str, columns: usize) -> Result<(), Sp3WriteError> {
    if !value.is_ascii() || value.bytes().any(|byte| byte < b' ' || byte == 0x7f) {
        return Err(Sp3WriteError::TextNotColumnSafe {
            field,
            value: value.to_string(),
        });
    }
    if value.len() > columns {
        return Err(Sp3WriteError::TextTooWide {
            field,
            columns,
            value: value.to_string(),
        });
    }
    if value.trim() != value {
        return Err(Sp3WriteError::TextNotColumnStable {
            field,
            value: value.to_string(),
        });
    }
    Ok(())
}

/// An optional descriptor's text, or the blank columns that state its absence.
///
/// The reader spells "this field is absent" with blank columns, so a descriptor
/// holding a blank string has no form of its own: writing it would come back as
/// `None` and the distinction the product draws would be gone.
fn optional_text<'a>(
    value: Option<&'a str>,
    field: &'static str,
    columns: usize,
) -> Result<&'a str, Sp3WriteError> {
    let Some(value) = value else {
        return Ok("");
    };
    check_text(value, field, columns)?;
    if value.is_empty() {
        return Err(Sp3WriteError::BlankDescriptor {
            field,
            value: value.to_string(),
        });
    }
    Ok(value)
}

/// A comment record's text.
///
/// The reader keeps the text from column 4 on with its trailing blanks removed,
/// and keeps only records that carry text - the rest are the format's
/// structural padding. So a comment that is empty, or that ends in whitespace,
/// does not come back as itself.
fn check_comment(value: &str, index: usize) -> Result<(), Sp3WriteError> {
    if !value.is_ascii() || value.bytes().any(|byte| byte < b' ' || byte == 0x7f) {
        return Err(Sp3WriteError::TextNotColumnSafe {
            field: "comment",
            value: value.to_string(),
        });
    }
    if value.len() > COMMENT_COLUMNS {
        return Err(Sp3WriteError::TextTooWide {
            field: "comment",
            columns: COMMENT_COLUMNS,
            value: value.to_string(),
        });
    }
    if value.is_empty() {
        return Err(Sp3WriteError::EmptyComment {
            index,
            value: value.to_string(),
        });
    }
    if value.trim_end() != value {
        return Err(Sp3WriteError::TextNotColumnStable {
            field: "comment",
            value: value.to_string(),
        });
    }
    Ok(())
}

/// A position product may hold no velocity and no clock rate.
///
/// `#dP` declares position records only, so the writer emits no `V` record to
/// carry them and the stored values would be dropped without a column to name
/// them. Reported per field, so the caller learns which one the product holds.
fn check_position_product_state(
    sat: GnssSatelliteId,
    epoch_index: usize,
    velocity: Option<ItrfVelocityMS>,
    rates: [Option<f64>; 2],
) -> Result<(), Sp3WriteError> {
    if velocity.is_some() {
        return Err(Sp3WriteError::VelocityStateInPositionProduct {
            field: "velocity",
            sat,
            epoch_index,
        });
    }
    if rates.iter().any(Option::is_some) {
        return Err(Sp3WriteError::VelocityStateInPositionProduct {
            field: "clock rate",
            sat,
            epoch_index,
        });
    }
    Ok(())
}

/// A fixed-column integer field must fit its columns.
fn check_integer(value: u64, field: &'static str, columns: usize) -> Result<(), Sp3WriteError> {
    let limit = 10u64.saturating_pow(columns as u32);
    if value >= limit {
        return Err(Sp3WriteError::IntegerTooWide {
            field,
            columns,
            value,
        });
    }
    Ok(())
}

/// A fixed-column numeric field must be finite and its `Fw.d` form must fit.
///
/// This is the width half of the check; [`check_exact`] adds the requirement
/// that the form state the number itself.
fn check_finite_width(
    value: f64,
    field: &'static str,
    columns: usize,
    decimals: usize,
) -> Result<(), Sp3WriteError> {
    if !value.is_finite() {
        return Err(Sp3WriteError::NonFinite { field });
    }
    if format!("{value:.decimals$}").len() > columns {
        return Err(Sp3WriteError::NumberTooWide {
            field,
            columns,
            decimals,
            value,
        });
    }
    Ok(())
}

/// A header numeric field must additionally re-read as the number it holds.
///
/// Header values name the product's cadence, start, and accuracy bases; a
/// rounded one describes a different product. The parser keeps any finite value
/// its source field expressed, so this is where a value too precise for the
/// canonical columns is reported.
fn check_exact(
    value: f64,
    field: &'static str,
    columns: usize,
    decimals: usize,
) -> Result<(), Sp3WriteError> {
    check_finite_width(value, field, columns, decimals)?;
    if !validate::representable_in_fixed_field(value, Some(columns), decimals) {
        return Err(Sp3WriteError::PrecisionNotRepresentable {
            field,
            columns,
            decimals,
            value,
        });
    }
    Ok(())
}

/// A position, velocity, clock, or clock-rate column (`F14.6`), checked against
/// the value the product stores behind it.
///
/// `column_value` is the number this writer would print, `stored` is the value
/// the product holds, and `scale` is the factor the reader applies to the
/// column to get back to the product's units (`KM_TO_M` for a position,
/// `US_TO_S` for a clock, and so on). The check is that whole product: format
/// the column, read it back the way the parser does, apply the reader's factor,
/// and require the value the product holds, bit for bit - so a signed zero
/// keeps its sign and a value the column would round is refused.
///
/// The division that formed `column_value` is deliberately not required to be
/// exact on its own. A position read from a file is kept in meters as
/// `km * 1000`, and dividing it back can land one unit in the last place from
/// the kilometres the file stated; those kilometres are still what the column
/// prints and what the reader multiplies back to the stored meters, and
/// refusing them would refuse every product this parser reads.
///
/// Returns the value the reader takes back from the column, which is what the
/// format's sentinel checks compare against.
fn check_record_value(
    column_value: f64,
    stored: f64,
    scale: f64,
    field: &'static str,
    site: RecordSite,
) -> Result<f64, Sp3WriteError> {
    if !column_value.is_finite() {
        return Err(Sp3WriteError::RecordValueNonFinite {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
        });
    }
    let Some(read) = column_read_back(column_value) else {
        return Err(Sp3WriteError::RecordValueTooWide {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
            columns: RECORD_VALUE_WIDTH,
            decimals: RECORD_VALUE_DECIMALS,
            column_value,
        });
    };
    if scaled_bits(read, scale) != stored.to_bits() {
        return Err(Sp3WriteError::RecordValueNotRepresentable {
            field,
            sat: site.sat,
            epoch_index: site.epoch_index,
            columns: RECORD_VALUE_WIDTH,
            decimals: RECORD_VALUE_DECIMALS,
            stored,
            column_value,
        });
    }
    Ok(read)
}

/// The civil fields one candidate epoch record states.
#[derive(Debug, Clone, Copy)]
struct EpochFields {
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    /// Seconds of the minute, formed from a whole tick count.
    seconds: f64,
}

impl EpochFields {
    /// The record text itself, `YYYY MM DD HH MM SS.SSSSSSSS`.
    ///
    /// This is the only place the epoch columns are formed, so the bytes the
    /// readback check reads are the bytes the file carries.
    fn record_text(self) -> String {
        format!(
            "{year:4} {month:>2} {day:>2} {hour:>2} {minute:>2} {seconds:11.8}",
            year = self.year,
            month = self.month,
            day = self.day,
            hour = self.hour,
            minute = self.minute,
            seconds = self.seconds,
        )
    }
}

/// The calendar statements an epoch record could make about one instant, most
/// faithful first.
///
/// The split is reduced to the civil day the instant falls in and a whole count
/// of the 10-nanosecond ticks the `F11.8` seconds field resolves within that
/// day. For the `*.5` midnight boundary `super::civil_to_julian_split`
/// produces, that reduction is exactly its inverse; it is not restricted to it.
/// [`JulianDateSplit`] accepts any finite `jd_whole` with a residual inside one
/// day, so noon held as `(2451545.0, 0.0)`, a quarter day later held as
/// `(2451545.25, 0.0)`, and a midnight held as the next boundary less a whole
/// day are all ordinary epochs a record states - and for each of them the day
/// the instant falls in is not the day `jd_whole` alone rounds to. Offering the
/// wrong date for such an epoch would make the readback refuse a record that
/// states the instant perfectly, so the date comes from both parts. See
/// [`midnight_decomposition`].
///
/// Neither rounding there is trusted: what the writer emits is decided by
/// reading the candidate back, not by how close the roundings came.
///
/// Most instants have exactly one statement. A UTC-like system has two for the
/// last second of a day that ends with a leap second. The parser holds a
/// `23:59:60.xx` label on the next day's boundary with the negative fraction
/// of the time remaining to it, so a split on the boundary of the day after
/// the one its instant falls in, in that day's last second, is offered as the
/// label first and as the ordinary `23:59:59.xx` statement second. Splits
/// earlier readers built carried the label past the boundary instead: a
/// fraction of exactly `1.0` on the label's own day, or the next day's small
/// fraction; both statements are offered in that window too, ordered so the
/// one whose split that reader would rebuild unchanged is offered first - the
/// pair it built for a label is the one whose own `jd_whole` boundary opens
/// the day *before* the one the instant falls in. The ordinary decomposition
/// is always one of the two. A statement the parser would not accept back - a
/// `:60` label on a day that carries no leap second - is discarded by the
/// readback rather than by a rule here.
///
/// The form the calendar functions of [`crate::astro::time`] store a `:60`
/// label in ([`utc_leap_label`]) states that label only.
fn epoch_candidates(
    split: JulianDateSplit,
    time_system: Sp3TimeSystem,
) -> (EpochFields, Option<EpochFields>) {
    if let Some(label) = calendar_leap_fields(split, time_system) {
        return (label, None);
    }
    let (day, ticks, boundary_day) = midnight_decomposition(split);
    let ordinary = civil_fields(day, ticks);
    if !is_utc_like(time_system) {
        return (ordinary, None);
    }
    if time_system == Sp3TimeSystem::Glonass {
        let last_second = 3 * SP3_TIME_TICKS_PER_HOUR - SP3_TIME_TICKS_PER_SECOND;
        if (split.jd_whole - 0.125 + 0.5).fract() == 0.0
            && (last_second..last_second + SP3_TIME_TICKS_PER_SECOND).contains(&ticks)
            && split.fraction < 0.0
        {
            let mut label = ordinary;
            label.seconds += 1.0;
            return (label, Some(ordinary));
        }
        return (ordinary, None);
    }
    let last_second = SP3_TIME_TICKS_PER_DAY - SP3_TIME_TICKS_PER_SECOND;
    if boundary_day == day + 1 && ticks >= last_second {
        // Held on the next day's boundary, in the last second of the day: the
        // parser's form of that day's `23:59:60.xx` label.
        return (leap_fields(day, ticks - last_second), Some(ordinary));
    }
    if ticks >= SP3_TIME_TICKS_PER_SECOND {
        return (ordinary, None);
    }
    // Less than a second into a day: the window this day's `00:00:00.xx` shares
    // with the previous day's `23:59:60.xx` label.
    let label = leap_fields(day - 1, ticks);
    if boundary_day < day {
        // The split carries the instant on the previous day's boundary, a whole
        // day's worth of residual or a little more past it. That is the pair
        // the parser built for a label line, so the label is offered before the
        // next-day statement of the same instant.
        return (label, Some(ordinary));
    }
    if ticks > 0 {
        // The ordinary split of the same window. The parser reaches one from an
        // `00:00:00.xx` line and from the previous day's `23:59:60.xx` label,
        // and the two are not the same `f64` pair: the carry that folded the
        // label into this day rounded the fraction. The ordinary form is tried
        // first, so the label is only written when it is the statement that
        // restates the stored split.
        return (ordinary, Some(label));
    }
    (ordinary, None)
}

/// The `:60` statement of a split in the form of [`utc_leap_label`].
fn calendar_leap_fields(split: JulianDateSplit, time_system: Sp3TimeSystem) -> Option<EpochFields> {
    let (year, month, day, seconds) = utc_leap_label(time_system.time_scale(), split)?;
    let day = julian_day_number(year, month, day);
    let (day, hour) = if time_system == Sp3TimeSystem::Glonass {
        (day + 1, 2)
    } else {
        (day, 23)
    };
    let (year, month, day) = civil_from_jdn(day);
    Some(EpochFields {
        year,
        month,
        day,
        hour,
        minute: 59,
        seconds,
    })
}

/// The civil fields the parser reads from the record of `fields`, when that
/// record states exactly the epoch `split` holds; otherwise `None`.
fn stating_civil(
    fields: EpochFields,
    split: JulianDateSplit,
    time_system: Sp3TimeSystem,
) -> Option<validate::ValidCivil> {
    if !(0..10i64.pow(CALENDAR_YEAR_COLUMNS as u32)).contains(&fields.year) {
        return None;
    }
    let civil = restated_civil(&fields.record_text(), time_system)?;
    let states = match utc_leap_label(time_system.time_scale(), split) {
        // The parser holds the label in its other form, so the seconds are
        // compared and not the splits.
        Some((_, _, _, second)) => civil.second == second,
        None => exact_instant(super::civil_to_julian_split(civil).ok()?) == exact_instant(split),
    };
    states.then_some(civil)
}

/// Nanoseconds per tick of the `F11.8` seconds field.
const NANOS_PER_TICK: i128 = 1_000_000_000 / SP3_TIME_TICKS_PER_SECOND as i128;

/// Ticks from civil midnight of the J2000 day to the J2000 origin (noon).
const J2000_NOON_TICKS: i128 = J2000_NOON_OFFSET_S as i128 * SP3_TIME_TICKS_PER_SECOND as i128;

/// The epoch record for an instant held as integer nanoseconds from the J2000
/// origin (2000-01-01 12:00:00) in its own scale.
///
/// A count that is not a whole number of the 10-nanosecond ticks the seconds
/// field resolves has no record: the nearest record below it is reported with
/// the remainder as [`Sp3WriteError::EpochNotRestatable`], never rounded onto a
/// neighbouring tick. Otherwise the record is [`label_calendar`]'s.
fn nanos_calendar(
    nanos: i128,
    epoch_index: usize,
    time_system: Sp3TimeSystem,
) -> Result<String, Sp3WriteError> {
    let tick = nanos.div_euclid(NANOS_PER_TICK);
    let below_tick = nanos.rem_euclid(NANOS_PER_TICK);
    let text = label_calendar(EpochLabel::ordinary(tick), epoch_index, time_system)?;
    if below_tick != 0 {
        let (day, ticks) = tick_day(tick);
        return Err(Sp3WriteError::EpochNotRestatable {
            epoch_index,
            field_seconds: civil_fields(day, ticks).seconds,
            residual_s: below_tick as f64 / 1.0e9,
        });
    }
    Ok(text)
}

/// The start an epoch-less product's line 1 states.
///
/// The start is the product's own line-1 epoch
/// ([`Sp3::declared_start_j2000_s`]): the parser reads it from a file's line 1,
/// and a merge that writes no epoch sets it to its first union-grid epoch. It is
/// written only as the record that reads back, the way the parser reads line 1,
/// as exactly that value; otherwise the start is
/// [`Sp3WriteError::EpochNotRestatable`] at index 0. A product that declares no
/// start states the one its line-2 MJD and day fraction name, the fraction
/// taken to the nearest tick: thirteen decimals resolve 8.64 ns, finer than a
/// tick, so a fraction rounded from a whole number of ticks gives that tick
/// back.
fn epochless_start(sp3: &Sp3) -> Result<EpochLabel, Sp3WriteError> {
    const TICKS_PER_DAY: i128 = SP3_TIME_TICKS_PER_DAY as i128;
    // MJD 51544 is the civil day of the J2000 origin (MJD 51544.5).
    const J2000_MJD_DAY: i128 = 51_544;
    let h = &sp3.header;
    // A parsed line-1 start has an exact 10 ns tick alongside its approximate
    // J2000-seconds `f64`. Prefer the tick: converting the large seconds value
    // back to ticks can move it by multiple ticks because its ULP exceeds 10 ns.
    // This also makes a canonical epochless write stable after it is parsed.
    if let Some(tick) = sp3.declared_start_tick {
        return Ok(EpochLabel {
            tick,
            leap: sp3.declared_start_leap,
        });
    }
    let Some(seconds) = sp3.declared_start_j2000_s else {
        check_exact(
            h.mjd_fraction,
            "MJD fraction",
            LINE2_MJD_FRACTION_WIDTH,
            LINE2_MJD_FRACTION_DECIMALS,
        )?;
        let within_day = (h.mjd_fraction * TICKS_PER_DAY as f64).round() as i128;
        return Ok(EpochLabel::ordinary(
            (i128::from(h.mjd) - J2000_MJD_DAY) * TICKS_PER_DAY + within_day - J2000_NOON_TICKS,
        ));
    };
    if !seconds.is_finite() {
        return Err(Sp3WriteError::NonFinite {
            field: "declared start epoch",
        });
    }
    let whole = seconds.floor();
    let tick = whole as i128 * SP3_TIME_TICKS_PER_SECOND as i128
        + ((seconds - whole) * SP3_TIME_TICKS_PER_SECOND as f64).round() as i128;
    let (day, ticks) = tick_day(tick);
    let fields = civil_fields(day, ticks);
    if super::parse_declared_start_j2000_s(
        &format!("#cP{}", fields.record_text()),
        h.time_system.civil_second_policy(),
    ) == Some(seconds)
    {
        Ok(EpochLabel::ordinary(tick))
    } else {
        Err(Sp3WriteError::EpochNotRestatable {
            epoch_index: 0,
            field_seconds: fields.seconds,
            residual_s: f64::NAN,
        })
    }
}

/// The civil day (a Julian Day Number) and the tick within it of a whole
/// number of ticks from the J2000 origin, bounded to the range the calendar
/// inverse is evaluated at.
fn tick_day(tick: i128) -> (i64, i64) {
    let from_midnight = tick.saturating_add(J2000_NOON_TICKS);
    let day_offset = from_midnight.div_euclid(SP3_TIME_TICKS_PER_DAY as i128);
    let within_day = from_midnight.rem_euclid(SP3_TIME_TICKS_PER_DAY as i128);
    let limit = JDN_CONVERSION_LIMIT as i128;
    let day = (J2000_JULIAN_DAY_NUMBER as i128 + day_offset).clamp(-limit, limit) as i64;
    (day, within_day as i64)
}

/// The epoch record of a label, a whole number of 10-nanosecond ticks from the
/// J2000 origin (2000-01-01 12:00:00) in the product's own scale.
///
/// The count is moved to civil midnight of the J2000 day and divided into
/// whole days and a within-day remainder in `i128`, so the calendar fields are
/// the count's exact decomposition: the same arithmetic the RINEX clock writer
/// applies to such a count, carried to the tick the seconds field resolves.
/// Days are whole 86,400-second days, the convention
/// [`crate::astro::time::civil::julian_date_from_instant`] documents, so a
/// count alone never names a `23:59:60` label, whatever the time system: that
/// is the label's own statement, and its record is the last second before its
/// count with one second added to the seconds field. The record
/// is read back the way [`Sp3::parse`] reads an epoch line, and one the parser
/// would not accept is [`Sp3WriteError::EpochNotRestatable`].
fn label_calendar(
    label: EpochLabel,
    epoch_index: usize,
    time_system: Sp3TimeSystem,
) -> Result<String, Sp3WriteError> {
    let ordinary_tick = if label.leap {
        label.tick.saturating_sub(TICKS_PER_SECOND)
    } else {
        label.tick
    };
    let (day, ticks) = tick_day(ordinary_tick);
    let mut fields = civil_fields(day, ticks);
    if label.leap {
        fields.seconds += 1.0;
    }
    if !(0..10i64.pow(CALENDAR_YEAR_COLUMNS as u32)).contains(&fields.year) {
        return Err(Sp3WriteError::YearNotRepresentable {
            epoch_index,
            year: fields.year,
        });
    }
    check_finite_width(
        fields.seconds,
        "epoch seconds",
        EPOCH_SECONDS_WIDTH,
        EPOCH_SECONDS_DECIMALS,
    )?;
    let text = fields.record_text();
    if restated_split(&text, time_system).is_none() {
        return Err(Sp3WriteError::EpochNotRestatable {
            epoch_index,
            field_seconds: fields.seconds,
            residual_s: f64::NAN,
        });
    }
    Ok(text)
}

/// The label an epoch record states `epoch` with, counted in whole
/// 10-nanosecond ticks from the J2000 origin (2000-01-01 12:00:00, in the
/// product's own scale), or `None` when no record states it exactly.
///
/// This is the SP3 module's exact epoch axis: two epochs are one instant
/// exactly when their labels are equal. An integer-nanosecond count is one when
/// it is a whole number of ticks. A split Julian date is one when a record this
/// writer offers for it reads back, through the parser's own conversion, as
/// exactly the instant it holds - which every epoch [`Sp3::parse`] builds does;
/// its tick is then that record's, counted in whole 86,400-second days. A
/// `23:59:60` label of a UTC-like system counts to the tick of the ordinary
/// statement one second later and is marked as a leap label;
/// [`super::grid::EpochAxis`] keeps the two apart.
pub(super) fn epoch_label(epoch: &Instant, time_system: Sp3TimeSystem) -> Option<EpochLabel> {
    match epoch.repr {
        InstantRepr::Nanos(nanos) => (nanos.rem_euclid(NANOS_PER_TICK) == 0)
            .then_some(EpochLabel::ordinary(nanos.div_euclid(NANOS_PER_TICK))),
        InstantRepr::JulianDate(split) => {
            if !split.jd_whole.is_finite() || !split.fraction.is_finite() {
                return None;
            }
            let (primary, alternative) = epoch_candidates(split, time_system);
            let civil = core::iter::once(primary)
                .chain(alternative)
                .find_map(|fields| stating_civil(fields, split, time_system))?;
            let (day, ticks) = if civil.second >= 60.0 {
                let day =
                    julian_day_number(civil.year as i32, civil.month as i32, civil.day as i32);
                let minute = i64::from(civil.hour) * SP3_TIME_TICKS_PER_HOUR
                    + i64::from(civil.minute) * SP3_TIME_TICKS_PER_MINUTE;
                let second = (civil.second * SP3_TIME_TICKS_PER_SECOND as f64).round() as i64;
                (day, minute + second)
            } else {
                let (day, ticks, _) = midnight_decomposition(split);
                (day, ticks)
            };
            Some(EpochLabel {
                tick: (day as i128 - J2000_JULIAN_DAY_NUMBER as i128)
                    * SP3_TIME_TICKS_PER_DAY as i128
                    + ticks as i128
                    - J2000_NOON_TICKS,
                leap: civil.second >= 60.0,
            })
        }
    }
}

/// Seconds since J2000 as the parser counts the record's civil fields, or
/// `None` when no record states `epoch` exactly.
///
/// An instant reduced through its split Julian date can land a unit in the last
/// place away from the whole second its record states, and a UTC-like
/// `23:59:60.xx` label held on the next day's boundary reduces to the second
/// before the one the parser counts it at. Restating the record and reading
/// it as [`Sp3::parse`] reads an epoch line puts the instant exactly where the
/// parser put the record. The record is chosen as [`epoch_label`] chooses it:
/// the statement whose readback is exactly the instant held.
pub(crate) fn record_epoch_j2000_seconds(
    epoch: &Instant,
    time_system: Sp3TimeSystem,
) -> Option<f64> {
    let civil = record_epoch_civil(epoch, time_system)?;
    Some(crate::astro::time::civil::j2000_seconds(
        i32::try_from(civil.year).ok()?,
        civil.month as i32,
        civil.day as i32,
        civil.hour as i32,
        civil.minute as i32,
        civil.second,
    ))
    .filter(|seconds| seconds.is_finite())
}

pub(crate) fn record_epoch_tt(
    epoch: Instant,
    time_system: Sp3TimeSystem,
    approximate_tt: f64,
) -> Option<Offset> {
    if matches!(epoch.repr, InstantRepr::Nanos(_)) {
        return Offset::tt_from_instant(epoch, approximate_tt);
    }
    let civil = record_epoch_civil(&epoch, time_system)?;
    civil_epoch_tt(civil, epoch.scale, time_system, approximate_tt)
}

/// The UTC label and split TT of an SP3 record in an inserted second.
pub(crate) fn leap_record_epoch(
    epoch: Instant,
    system: Sp3TimeSystem,
) -> Option<(validate::ValidCivil, Offset)> {
    if !matches!(epoch.repr, InstantRepr::JulianDate(_)) {
        return None;
    }
    if !matches!(
        (epoch.scale, system),
        (TimeScale::Utc, Sp3TimeSystem::Utc) | (TimeScale::Glonasst, Sp3TimeSystem::Glonass)
    ) {
        return None;
    }
    let mut civil = record_epoch_civil(&epoch, system).filter(|civil| civil.second >= 60.0)?;
    let tt = civil_epoch_tt(civil, epoch.scale, system, 0.0)?;
    if system == Sp3TimeSystem::Glonass {
        // The leap at 02:59:60 GLO is 23:59:60 UTC on the preceding date.
        let day = julian_day_number(civil.year as i32, civil.month as i32, civil.day as i32);
        let (year, month, day) = civil_from_jdn(day - 1);
        civil = validate::ValidCivil {
            year,
            month: month as u32,
            day: day as u32,
            hour: 23,
            minute: 59,
            second: civil.second,
        };
    }
    Some((civil, tt))
}

fn civil_epoch_tt(
    civil: validate::ValidCivil,
    scale: TimeScale,
    time_system: Sp3TimeSystem,
    approximate_tt: f64,
) -> Option<Offset> {
    let day = julian_day_number(
        i32::try_from(civil.year).ok()?,
        civil.month as i32,
        civil.day as i32,
    );
    let ticks = (civil.second * SP3_TIME_TICKS_PER_SECOND as f64).round() as i128;
    let clock_s = i128::from(civil.hour) * 3600 + i128::from(civil.minute) * 60;
    let frac_minute_ns = ticks * NANOS_PER_TICK;
    if is_utc_like(time_system) {
        let utc_s = if scale == TimeScale::Glonasst {
            clock_s - GLONASST_MINUS_UTC_S as i128
        } else {
            clock_s
        };
        let mjd = i32::try_from(i128::from(day - 2_400_001) + utc_s.div_euclid(86_400)).ok()?;
        return Offset::tt_from_utc_day(
            mjd,
            utc_s.rem_euclid(86_400) * 1_000_000_000 + frac_minute_ns,
        );
    }
    let elapsed = (i128::from(day - J2000_JULIAN_DAY_NUMBER) * 86_400 - 43_200) * 1_000_000_000;
    Offset::tt_from_instant(
        Instant::from_nanos(scale, elapsed + clock_s * 1_000_000_000 + frac_minute_ns),
        approximate_tt,
    )
}

fn record_epoch_civil(epoch: &Instant, time_system: Sp3TimeSystem) -> Option<validate::ValidCivil> {
    let (primary, alternative) = match epoch.repr {
        InstantRepr::Nanos(nanos) => {
            if nanos.rem_euclid(NANOS_PER_TICK) != 0 {
                return None;
            }
            let (day, ticks) = tick_day(nanos.div_euclid(NANOS_PER_TICK));
            (civil_fields(day, ticks), None)
        }
        InstantRepr::JulianDate(split) => {
            if !split.jd_whole.is_finite() || !split.fraction.is_finite() {
                return None;
            }
            epoch_candidates(split, time_system)
        }
    };
    core::iter::once(primary)
        .chain(alternative)
        .find_map(|fields| {
            if let InstantRepr::JulianDate(split) = epoch.repr {
                return stating_civil(fields, split, time_system);
            }
            if !(0..10i64.pow(CALENDAR_YEAR_COLUMNS as u32)).contains(&fields.year) {
                return None;
            }
            restated_civil(&fields.record_text(), time_system)
        })
}

/// The civil day a split Julian date falls in, the whole tick count within that
/// day, and the day the split's own `jd_whole` boundary opens - as
/// `(day, ticks, boundary_day)`, with both days Julian Day Numbers and `ticks`
/// in `0..SP3_TIME_TICKS_PER_DAY`.
///
/// The instant is `jd_whole + fraction`, and that sum does not fit one `f64`:
/// the last place of a single-`f64` day number is 46 microseconds around a
/// modern Julian date, thousands of the ticks the seconds field resolves.
/// Recombining the parts first would quantize every epoch onto that grid before
/// the day and the clock were read off it, so nothing here does.
/// [`exact_instant`] divides the sum into a head and a tail that together lose
/// nothing, the half day that moves the noon origin of a Julian date to civil
/// midnight is added to the head the same way, and the day number is taken from
/// the head while both tails stay with the within-day residual. The residual
/// that results resolves the instant to well under a tick across the whole
/// writable calendar, and the record it suggests is still decided by reading it
/// back.
///
/// A `JulianDateSplit` is only required to be finite, and `Sp3::epochs` is
/// public, so either day number can be astronomically larger than any calendar
/// a four-digit year states. The Fliegel-Van Flandern inverse is integer
/// arithmetic that a saturated `i64` would overflow, so both are bounded here -
/// far outside the writable calendar, which the year check then refuses by
/// name.
fn midnight_decomposition(split: JulianDateSplit) -> (i64, i64, i64) {
    let (jd_head, jd_tail) = exact_instant(split);
    let (head, half_day_tail) = two_sum(jd_head, 0.5);
    let boundary = head.floor();
    let residual = (head - boundary) + (half_day_tail + jd_tail);
    // The residual is within one day of the boundary either way, so the tick
    // count is within one day's worth of zero and the carry moves the day by at
    // most one - in either direction, which is what `div_euclid` is for.
    let ticks = (residual * SECONDS_PER_DAY * SP3_TIME_TICKS_PER_SECOND as f64).round() as i64;
    let day = clamped_day_number(boundary) + ticks.div_euclid(SP3_TIME_TICKS_PER_DAY);

    // The day the split's own boundary opens, from `jd_whole` alone and on the
    // same terms. `floor` is corrected by the tail the half-day addition
    // dropped, so a boundary that lands exactly on a day number from below
    // still names the day below it.
    let (boundary_head, boundary_tail) = two_sum(split.jd_whole, 0.5);
    let mut own_boundary = boundary_head.floor();
    if own_boundary == boundary_head && boundary_tail < 0.0 {
        own_boundary -= 1.0;
    }

    (
        day,
        ticks.rem_euclid(SP3_TIME_TICKS_PER_DAY),
        clamped_day_number(own_boundary),
    )
}

/// A whole day number bounded to the range the calendar inverse is evaluated
/// at.
fn clamped_day_number(days: f64) -> i64 {
    days.clamp(-JDN_CONVERSION_LIMIT, JDN_CONVERSION_LIMIT) as i64
}

/// Calendar fields for a Julian Day Number and a whole tick count within it.
fn civil_fields(jdn: i64, ticks: i64) -> EpochFields {
    let (year, month, day) = civil_from_jdn(jdn);
    let hour = ticks / SP3_TIME_TICKS_PER_HOUR;
    let rem = ticks % SP3_TIME_TICKS_PER_HOUR;
    let minute = rem / SP3_TIME_TICKS_PER_MINUTE;
    let seconds = (rem % SP3_TIME_TICKS_PER_MINUTE) as f64 / SP3_TIME_TICKS_PER_SECOND as f64;
    EpochFields {
        year,
        month,
        day,
        hour,
        minute,
        seconds,
    }
}

/// The `23:59:60` leap-second statement of a day, `ticks_into_leap` ticks in.
fn leap_fields(jdn: i64, ticks_into_leap: i64) -> EpochFields {
    let (year, month, day) = civil_from_jdn(jdn);
    EpochFields {
        year,
        month,
        day,
        hour: 23,
        minute: 59,
        seconds: 60.0 + ticks_into_leap as f64 / SP3_TIME_TICKS_PER_SECOND as f64,
    }
}

/// The instant an emitted epoch record states, read the way [`Sp3::parse`]
/// reads an epoch line.
///
/// The record's six fields are taken from the text this writer produced, put
/// through the same civil validation the parser applies under the header's own
/// second policy, and converted by the parser's own
/// `super::civil_to_julian_split`. `None` when the parser would not accept the
/// line back at all.
fn restated_split(text: &str, time_system: Sp3TimeSystem) -> Option<JulianDateSplit> {
    super::civil_to_julian_split(restated_civil(text, time_system)?).ok()
}

/// The instant a 2.x reader built from an emitted epoch record
/// (`super::civil_to_julian_split_2x`), after the same civil validation.
fn restated_split_2x(text: &str, time_system: Sp3TimeSystem) -> Option<JulianDateSplit> {
    super::civil_to_julian_split_2x(restated_civil(text, time_system)?)
}

/// The civil fields of an emitted epoch record, read and validated as
/// [`Sp3::parse`] reads an epoch line; `None` when the parser would not accept
/// the line.
fn restated_civil(text: &str, time_system: Sp3TimeSystem) -> Option<validate::ValidCivil> {
    let mut fields = text.split_whitespace();
    let year = fields.next()?.parse::<i64>().ok()?;
    let month = fields.next()?.parse::<i64>().ok()?;
    let day = fields.next()?.parse::<i64>().ok()?;
    let hour = fields.next()?.parse::<i64>().ok()?;
    let minute = fields.next()?.parse::<i64>().ok()?;
    let seconds = fields.next()?.parse::<f64>().ok()?;
    if fields.next().is_some() {
        return None;
    }
    validate::civil_datetime_with_second_policy(
        year,
        month,
        day,
        hour,
        minute,
        seconds,
        time_system.civil_second_policy(),
    )
    .ok()
}

/// The exact value of a split Julian date, as the two `f64`s of an error-free
/// sum.
///
/// [`JulianDateSplit`] defines the instant as `jd_whole + fraction`, and that
/// sum does not fit one `f64`: the day number spends twenty-two bits before the
/// point and the fraction carries the rest of the day below it. [`two_sum`]
/// returns a head and a tail whose sum is the exact value, and the tail is
/// itself representable, so no information is lost and no tolerance is
/// introduced. The pair is canonical: two splits are equal here exactly when
/// they denote the same real instant, whichever side of the day boundary each
/// carries it on - so the `*.5` midnight convention this writer emits and a
/// split holding the same moment as the next day plus a negative residual
/// compare equal, while a fraction one unit in the last place from `0.5`
/// compares different from `0.5`.
///
/// A non-finite part yields `NaN`, which compares unequal to everything
/// including itself - the refusal such an epoch deserves.
fn exact_instant(split: JulianDateSplit) -> (f64, f64) {
    two_sum(split.jd_whole, split.fraction)
}

/// The error-free sum of two `f64`s, as a head and a tail.
///
/// Fast2Sum: the smaller magnitude is added to the larger, then what the
/// rounding dropped is recovered by subtracting the larger back out. `head`
/// is the rounded sum, `tail` is representable, and `head + tail` is the exact
/// real value of `a + b`, so nothing is lost by carrying the pair instead of
/// the sum. A non-finite input yields a `NaN` tail.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let head = large + small;
    let tail = small - (head - large);
    (head, tail)
}

/// Seconds from the instant `stated` names to the instant `stored` names.
///
/// Both are reduced by [`exact_instant`] first and differenced head against
/// head and tail against tail, so a difference far below the resolution of
/// either Julian date still survives into the refusal a reader has to act on.
fn elapsed_seconds(stored: JulianDateSplit, stated: JulianDateSplit) -> f64 {
    let (stored_head, stored_tail) = exact_instant(stored);
    let (stated_head, stated_tail) = exact_instant(stated);
    ((stored_head - stated_head) + (stored_tail - stated_tail)) * SECONDS_PER_DAY
}

fn is_utc_like(time_system: Sp3TimeSystem) -> bool {
    matches!(time_system, Sp3TimeSystem::Glonass | Sp3TimeSystem::Utc)
}
