//! Civil-calendar conversions for split Julian dates, continuous seconds
//! since J2000, seconds of day, and fractional days of year.
//!
//! No leap-second shifting is applied: the epoch stays in whatever time scale
//! the caller supplied it in (typically GPS time for the broadcast correction
//! models). The full UTC -> TAI/TT/TDB/UT1 leap-aware conversion is the separate
//! [`super::scales::TimeScales::from_utc`] path.
//!
//! The integer day-number step delegates to [`super::scales::julian_day_number`]
//! (the existing Fliegel-style core primitive). A day fraction
//! ([`split_julian_date`], [`day_of_year`]) is the `f64` nearest to the exact
//! value the civil fields state, with the second read as its shortest decimal,
//! rounded once. The seconds conversions ([`j2000_seconds`], [`second_of_day`])
//! add the second to the whole clock seconds in one `f64` addition, the form of
//! RTKLIB's `epoch2time` and `time2gpst`.

use super::exact::{nearest_ratio, ExactSeconds};
use super::model::{Instant, InstantRepr, JulianDateSplit, TimeModelError, TimeScale};
use super::scales::julian_day_number;
use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::astro::math::fast_math::two_sum;
use crate::constants::{J2000_JD, SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE};

/// Julian Date of the Modified Julian Date origin (`MJD = JD - 2_400_000.5`).
pub const MJD_JD_OFFSET: f64 = 2_400_000.5;

/// Integer Julian Day Number of the J2000 calendar day (2000-01-01).
pub const J2000_JULIAN_DAY_NUMBER: i64 = 2_451_545;

/// Seconds from civil midnight of the J2000 day to the J2000 epoch (noon).
pub const J2000_NOON_OFFSET_S: i64 = 43_200;

/// Integer Julian Day Number of the calendar day on which the Modified Julian
/// Date is zero (1858-11-17). The Modified Julian Date of a midnight is the
/// Julian Day Number of its day minus this number.
pub const MJD_EPOCH_JDN: i64 = 2_400_001;

/// Modified Julian Date of the midnight that starts the J2000 calendar day
/// (2000-01-01). The Modified Julian Date of J2000 itself is half a day more.
pub const J2000_MJD: i64 = J2000_JULIAN_DAY_NUMBER - MJD_EPOCH_JDN;

/// Julian Date of that midnight.
pub const J2000_MIDNIGHT_JD: f64 = 2_451_544.5;

/// Split Julian date `(jd_whole, fraction)` for a civil instant.
///
/// `jd_whole` is the `*.5` civil-midnight boundary of the day (the integer
/// `julian_day_number` minus `0.5`) and `fraction` is the within-day part, the
/// convention the SP3 reader and the RTK epoch axis use. The instant is
/// `jd_whole + fraction` in the caller's own time scale; no leap second is
/// applied.
///
/// `fraction` is the `f64` nearest to `(hour * 3600 + minute * 60 + second) /
/// 86400`, ties to even, with `second` read as the shortest decimal that reads
/// back to it (`0.1` is one tenth of a second), so the instant is within half a
/// unit in the last place of the fraction (under 5 picoseconds) of the label.
/// A non-finite second gives a non-finite fraction.
///
/// Clock fields are not checked. A total below zero, as minute -1 at hour 0
/// gives, stays a negative fraction of the given day. Within one second before a
/// UTC midnight that follows an inserted second, such a pair has the bits of the
/// `:60` label of an SP3 or RINEX clock epoch.
#[must_use]
pub fn split_julian_date(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> (f64, f64) {
    let jd_whole = julian_day_number(year, month, day) as f64 - 0.5;
    let clock_seconds = i64::from(hour) * 3_600 + i64::from(minute) * 60;
    (jd_whole, days_from_seconds(clock_seconds, second))
}

/// Preserve a validated leap label at UTC midnight or 03:00 GLONASST.
pub(crate) fn split_civil_label(
    civil: crate::validate::ValidCivil,
    scale: TimeScale,
) -> Result<JulianDateSplit, TimeModelError> {
    let (day, fraction) = split_julian_date(
        civil.year as i32,
        civil.month as i32,
        civil.day as i32,
        civil.hour as i32,
        civil.minute as i32,
        civil.second,
    );
    let boundary = match (scale, civil.hour, civil.minute) {
        (TimeScale::Utc, 23, 59) => 1.0,
        (TimeScale::Glonasst, 2, 59) => 0.125,
        _ => return JulianDateSplit::new(day, fraction),
    };
    if civil.second >= 60.0 {
        if scale == TimeScale::Utc && civil.second == 60.0 {
            return JulianDateSplit::new(day, 1.0);
        }
        let boundary = day + boundary;
        let anchor = boundary.next_up();
        let residual = leap_residual(boundary, anchor, civil.second);
        if residual == 0.0 {
            // A single `f64` Julian date about 40 us after the boundary is this
            // pair too. The one second that would share it is stored on the
            // boundary instead.
            return JulianDateSplit::new(boundary, days_from_seconds(-61, civil.second));
        }
        return JulianDateSplit::new(anchor, residual);
    }
    split_before_boundary(day, fraction, boundary, civil.second)
}

/// A split for a second below 60 of the minute that ends at `boundary` days
/// after `day`: `(day, fraction)`, or, where the nearest day fraction is that
/// of the boundary, a pair that stays before it.
pub(crate) fn split_before_boundary(
    day: f64,
    fraction: f64,
    boundary: f64,
    second: f64,
) -> Result<JulianDateSplit, TimeModelError> {
    if fraction == boundary && (0.0..60.0).contains(&second) {
        let boundary = day + boundary;
        let anchor = boundary.next_down();
        return JulianDateSplit::new(anchor, (boundary - anchor) + days_from_seconds(-60, second));
    }
    JulianDateSplit::new(day, fraction)
}

fn leap_residual(boundary: f64, anchor: f64, second: f64) -> f64 {
    (second - 60.0) / SECONDS_PER_DAY + (boundary - anchor)
}

/// UTC date and second of a `:60` label stored past the boundary it precedes:
/// [`split_civil_label`]'s form. [`stored_leap_label`] reads both forms.
fn label_past_boundary(scale: TimeScale, split: JulianDateSplit) -> Option<(i32, i32, i32, f64)> {
    let boundary_offset = match scale {
        TimeScale::Glonasst => 0.125,
        TimeScale::Utc => 0.0,
        _ => return None,
    };
    let (midnight, second) = if scale == TimeScale::Utc && split.fraction == 1.0 {
        (split.jd_whole + 1.0, 60.0)
    } else {
        let boundary = split.jd_whole.next_down();
        let midnight = boundary - boundary_offset;
        // A zero fraction is a Julian date in one `f64`, not a label.
        if midnight.fract() != 0.5 || split.fraction == 0.0 {
            return None;
        }
        let elapsed = ((split.jd_whole - boundary) + split.fraction) * SECONDS_PER_DAY;
        let second = 60.0 + elapsed;
        if !(60.0..61.0).contains(&second)
            || leap_residual(boundary, split.jd_whole, second) != split.fraction
            || (scale == TimeScale::Utc && second == 60.0)
        {
            return None;
        }
        (midnight, second)
    };
    if midnight.fract() != 0.5 {
        return None;
    }
    let end = super::scales::utc_day_last_minute_end_s_at_jd(midnight - 1.0);
    if second >= end {
        return None;
    }
    let (year, month, day) = civil_from_julian_day_number((midnight - 0.5) as i64);
    let year = i32::try_from(year).ok()?;
    Some((year, month as i32, day as i32, second))
}

/// The UTC date and the end, in seconds, of the 23:59 minute with an inserted
/// second, for a split on the boundary after that minute with a negative
/// fraction of at most one second. SP3 and RINEX clock epochs store a `:60`
/// label in this form, with the fraction `(second - 61) / 86400`. The boundary
/// is midnight for UTC and 03:00 for GLONASST; `None` for any other split, day
/// or scale.
pub(crate) fn leap_minute_before_boundary(
    scale: TimeScale,
    split: JulianDateSplit,
) -> Option<((i32, i32, i32), f64)> {
    let boundary_offset_s = match scale {
        TimeScale::Utc => 0.0,
        TimeScale::Glonasst => super::scales::GLONASST_MINUS_UTC_S,
        _ => return None,
    };
    if !(-1.0 / SECONDS_PER_DAY..0.0).contains(&split.fraction) {
        return None;
    }
    let midnight = split.jd_whole - boundary_offset_s / SECONDS_PER_DAY;
    if (midnight + 0.5).fract() != 0.0 {
        return None;
    }
    let end_s = super::scales::utc_day_last_minute_end_s_at_jd(midnight - 1.0);
    if end_s <= 60.0 {
        return None;
    }
    let (year, month, day) = civil_from_julian_day_number((midnight - 0.5) as i64);
    Some(((i32::try_from(year).ok()?, month as i32, day as i32), end_s))
}

/// Whether the fraction of [`leap_minute_before_boundary`]'s form names a
/// second at or after the minute's end `end_s`, as on the days before 1972
/// whose inserted step is shorter than a second.
pub(crate) fn fraction_past_leap_minute_end(fraction: f64, end_s: f64) -> bool {
    fraction >= days_from_seconds(-61, end_s)
}

/// A UTC or GLONASST `:60` label.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LeapSecond {
    /// [`TimeScale::Utc`] or [`TimeScale::Glonasst`].
    scale: TimeScale,
    /// UTC year of the 23:59 minute that holds the label, for both scales.
    pub(crate) year: i32,
    /// UTC month.
    pub(crate) month: i32,
    /// UTC day.
    pub(crate) day: i32,
    /// Second of that minute, at least 60.
    pub(crate) second: f64,
}

impl LeapSecond {
    /// The label `second` of the 23:59 minute of the UTC day with the Julian Day
    /// Number `day`, on the clock of `scale`.
    pub(crate) fn on_utc_day(scale: TimeScale, day: i64, second: f64) -> Option<Self> {
        let (year, month, day) = civil_from_julian_day_number(day);
        Some(Self {
            scale,
            year: i32::try_from(year).ok()?,
            month: month as i32,
            day: day as i32,
            second,
        })
    }

    /// Julian Day Number of the UTC date.
    pub(crate) fn utc_day_number(&self) -> i64 {
        julian_day_number(self.year, self.month, self.day)
    }

    /// Whole seconds since J2000, in days of 86,400 s of the label's own scale,
    /// of the boundary after the label: UTC midnight, 03:00 in GLONASST.
    pub(crate) fn boundary_j2000_s(&self) -> i64 {
        (self.utc_day_number() + 1 - J2000_JULIAN_DAY_NUMBER) * SECONDS_PER_DAY_I64
            - J2000_NOON_OFFSET_S
            + self.scale_minus_utc_s()
    }

    /// Seconds from 23:59:60 UTC to the label, in `[0, 1)`.
    pub(crate) fn past_60_s(&self) -> f64 {
        ExactSeconds::from_shortest_decimal(self.second).map_or(self.second - 60.0, |second| {
            second.sub(&ExactSeconds::from_integer(60)).to_f64()
        })
    }

    /// Seconds since J2000 on the civil clock, which counts days of 86,400 s and
    /// gives a label the count of the same fraction after the boundary.
    pub(crate) fn civil_j2000_s(&self) -> f64 {
        self.boundary_j2000_s() as f64 + self.past_60_s()
    }

    /// The label on the civil clock: the midnight of its own-scale date and the
    /// days since then, at or just above 1 in UTC.
    fn civil_split(&self) -> JulianDateSplit {
        let midnight = self.utc_day_number() as f64 - 0.5;
        let (jd_whole, minute) = if self.scale == TimeScale::Glonasst {
            (midnight + 1.0, 10_740)
        } else {
            (midnight, 86_340)
        };
        JulianDateSplit {
            jd_whole,
            fraction: days_from_seconds(minute, self.second),
        }
    }

    /// The label as an SP3 or RINEX clock epoch stores it: the boundary after it
    /// and the negative fraction `(second - 61) / 86400`.
    pub(crate) fn record_split(&self) -> JulianDateSplit {
        JulianDateSplit {
            jd_whole: self.utc_day_number() as f64
                + 0.5
                + self.scale_minus_utc_s() as f64 / SECONDS_PER_DAY,
            fraction: days_from_seconds(-61, self.second),
        }
    }

    fn scale_minus_utc_s(&self) -> i64 {
        if self.scale == TimeScale::Glonasst {
            super::scales::GLONASST_MINUS_UTC_S as i64
        } else {
            0
        }
    }
}

/// A `:60` label as a split stores it.
pub(crate) enum StoredLeapLabel {
    /// The label.
    Label(LeapSecond),
    /// The label's form with a second at or after the end of its minute.
    PastMinuteEnd,
}

/// The `:60` label a UTC or GLONASST split holds, in either form the engine
/// stores one in: past the boundary the second precedes ([`split_civil_label`]),
/// or on that boundary ([`leap_minute_before_boundary`]).
pub(crate) fn stored_leap_label(
    scale: TimeScale,
    split: JulianDateSplit,
) -> Option<StoredLeapLabel> {
    let label = |(year, month, day, second)| {
        Some(StoredLeapLabel::Label(LeapSecond {
            scale,
            year,
            month,
            day,
            second,
        }))
    };
    if let Some(past) = label_past_boundary(scale, split) {
        return label(past);
    }
    let ((year, month, day), end_s) = leap_minute_before_boundary(scale, split)?;
    if fraction_past_leap_minute_end(split.fraction, end_s) {
        return Some(StoredLeapLabel::PastMinuteEnd);
    }
    // The fraction resolves the second about 40 times finer than an `f64`
    // second, so at most one second has this pair. It is the nearest one, or
    // one beside it when the decimal it was read from lies next to a tie.
    let nearest = ExactSeconds::from_f64(split.fraction)?
        .mul_integer(SECONDS_PER_DAY_I64)
        .add(&ExactSeconds::from_integer(61))
        .to_f64();
    let second = [nearest, nearest.next_down(), nearest.next_up()]
        .into_iter()
        .find(|second| days_from_seconds(-61, *second) == split.fraction)
        .unwrap_or(nearest)
        .clamp(60.0, end_s.next_down());
    label((year, month, day, second))
}

/// The pair of a `:60` label in the form of SP3 and RINEX clock epochs
/// ([`LeapSecond::record_split`]); any other pair as it is.
pub(crate) fn record_form(scale: TimeScale, split: JulianDateSplit) -> JulianDateSplit {
    if split.fraction < 0.0 {
        // The record form itself, or an ordinary epoch beside its boundary.
        if leap_minute_before_boundary(scale, split).is_some() {
            return split;
        }
    }
    match stored_leap_label(scale, split) {
        Some(StoredLeapLabel::Label(label)) => label.record_split(),
        Some(StoredLeapLabel::PastMinuteEnd) | None => split,
    }
}

/// What the representation of an [`Instant`] states. The pair of a split is a
/// day and a fraction to add only in [`StatedEpoch::Split`]; the pair of a
/// `:60` label is not that of its time in either stored form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum StatedEpoch {
    /// Nanoseconds since J2000 in the instant's own scale.
    Nanos(i128),
    /// A split Julian date that holds no `:60` label.
    Split(JulianDateSplit),
    /// A UTC or GLONASST `:60` label.
    LeapSecond(LeapSecond),
}

impl Instant {
    /// Read the representation. Engine code takes the pair of an instant from
    /// here, so that it meets a `:60` label as one; `tests/stored_pair_guard.rs`
    /// lists the functions that read the stored pair itself.
    ///
    /// A pair of a day before 1972 that would name a second after the end of its
    /// last minute is no label and comes back as a split.
    pub(crate) fn stated(&self) -> StatedEpoch {
        match self.repr {
            InstantRepr::Nanos(nanos) => StatedEpoch::Nanos(nanos),
            InstantRepr::JulianDate(split) => match stored_leap_label(self.scale, split) {
                Some(StoredLeapLabel::Label(label)) => StatedEpoch::LeapSecond(label),
                Some(StoredLeapLabel::PastMinuteEnd) | None => StatedEpoch::Split(split),
            },
        }
    }

    /// The `:60` label the instant holds.
    pub(crate) fn leap_second(&self) -> Option<LeapSecond> {
        match self.stated() {
            StatedEpoch::LeapSecond(label) => Some(label),
            StatedEpoch::Nanos(_) | StatedEpoch::Split(_) => None,
        }
    }
}

/// Julian Day Number of 1972-01-01, where TAI - UTC becomes a whole number of
/// seconds.
const FIRST_WHOLE_SECOND_DAY: i128 = 2_441_318;

/// GPS - UTC on the UTC day of `whole_s`, seconds since J2000 in days of 86,400 s
/// of a scale with leap seconds; for a `:60` label, whose count is that of the
/// second after it, on the day before. `None` for every other scale and before
/// 1972.
pub(crate) fn gps_minus_utc_at(scale: TimeScale, whole_s: i64, label: bool) -> Option<i64> {
    let scale_minus_utc_s = match scale {
        TimeScale::Utc => 0,
        TimeScale::Glonasst => super::scales::GLONASST_MINUS_UTC_S as i128,
        _ => return None,
    };
    let day = (i128::from(whole_s) + i128::from(J2000_NOON_OFFSET_S) - scale_minus_utc_s)
        .div_euclid(i128::from(SECONDS_PER_DAY_I64))
        - i128::from(label)
        + i128::from(J2000_JULIAN_DAY_NUMBER);
    (day >= FIRST_WHOLE_SECOND_DAY)
        .then(|| super::scales::gps_utc_offset_s(day as f64 - 0.5) as i64)
}

/// `start` advanced by `delta_s` seconds, whole days carried into the first part.
pub(crate) fn advance_split(start: JulianDateSplit, delta_s: f64) -> JulianDateSplit {
    let total_fraction = start.fraction + delta_s / SECONDS_PER_DAY;
    let whole_days = total_fraction.trunc();
    JulianDateSplit {
        jd_whole: start.jd_whole + whole_days,
        fraction: total_fraction - whole_days,
    }
}

/// `start` advanced by `delta_s` elapsed seconds in `scale`. A leap second in
/// between counts as one second, and an instant inside it comes back as its
/// `:60` label in the form of SP3 epochs. Without one in between this is
/// [`advance_split`].
pub(crate) fn advance_split_elapsed(
    scale: TimeScale,
    start: JulianDateSplit,
    delta_s: f64,
) -> JulianDateSplit {
    let start = record_form(scale, start);
    let plain = advance_split(start, delta_s);
    let count = |split: JulianDateSplit| {
        let exact = exact_seconds_of_split_parts(split.jd_whole, split.fraction)?;
        let whole = exact.to_f64().floor() as i64;
        let below = exact
            .sub(&ExactSeconds::from_integer(i128::from(whole)))
            .sign()
            .is_lt();
        Some((exact, whole - i64::from(below)))
    };
    let leaps = |split| gps_minus_utc_at(scale, count(split)?.1, false);
    let ordinary = |split: JulianDateSplit| match stored_leap_label(scale, split) {
        Some(_) => carried_to_day_before(split),
        None => split,
    };
    // The pair of a label adds up to one second less than its place on the
    // count that the day after the leap second goes by.
    let label_start = Instant::from_julian_date(scale, start).leap_second();
    let base = match label_start {
        Some(label) => gps_minus_utc_at(scale, label.boundary_j2000_s(), false),
        None => leaps(start),
    };
    let (Some(base), Some(end)) = (base, leaps(plain)) else {
        return plain;
    };
    if base == end {
        return ordinary(plain);
    }
    for passed in 0.min(end - base)..=0.max(end - base) {
        let split = advance_split(start, delta_s - passed as f64);
        let Some((exact, whole)) = count(split) else {
            return plain;
        };
        let here = gps_minus_utc_at(scale, whole, false);
        if here == Some(base + passed) {
            return ordinary(split);
        }
        // The first count at or after a boundary is the boundary itself.
        let boundary = whole + 1 + i64::from(gps_minus_utc_at(scale, whole + 1, false) == here);
        if here == Some(base + passed - 1)
            && gps_minus_utc_at(scale, boundary, false) == Some(base + passed)
        {
            let before = ExactSeconds::from_integer(i128::from(boundary))
                .sub(&exact)
                .to_f64();
            // Rounding of the day fraction can leave 23:59:60 itself just
            // below the second.
            if before <= 1.0 + 1.0e-6 {
                let days = boundary as f64 / SECONDS_PER_DAY;
                return JulianDateSplit {
                    jd_whole: J2000_JD + days,
                    fraction: -(before.min(1.0) / SECONDS_PER_DAY),
                };
            }
        }
    }
    plain
}

/// An instant projected onto the continuous civil clock for seasonal and
/// diurnal models: a `:60` label becomes the same fraction after the boundary.
pub(crate) fn civil_clock_instant(epoch: Instant) -> Instant {
    epoch.leap_second().map_or(epoch, |label| {
        let split = label.civil_split();
        let carry = split.fraction.floor();
        Instant::from_julian_date(
            epoch.scale,
            JulianDateSplit {
                jd_whole: split.jd_whole + carry,
                fraction: split.fraction - carry,
            },
        )
    })
}

/// A split with a negative fraction moved to the day before it. For a time that
/// is known not to be a `:60` label, whose pair would otherwise be one.
pub(crate) fn carried_to_day_before(split: JulianDateSplit) -> JulianDateSplit {
    let jd_whole = split.jd_whole - 1.0;
    let fraction = 1.0 + split.fraction;
    if fraction < 1.0 {
        JulianDateSplit { jd_whole, fraction }
    } else {
        let anchor = split.jd_whole.next_down();
        JulianDateSplit {
            jd_whole: anchor,
            fraction: (split.jd_whole - anchor) + split.fraction,
        }
    }
}

/// `(whole_seconds + second) / 86400`: the `f64` nearest to the exact value,
/// ties to even, with `second` read as the shortest decimal that reads back to
/// it. A non-finite second propagates as it would through the plain
/// arithmetic.
pub(crate) fn days_from_seconds(whole_seconds: i64, second: f64) -> f64 {
    // A whole second below 2^52 leaves an integer sum that an `f64` holds
    // exactly, and one IEEE division of exact operands is correctly rounded.
    if second.fract() == 0.0 && second.abs() < 4_503_599_627_370_496.0 {
        let total = whole_seconds as i128 + second as i128;
        if total.unsigned_abs() < 1 << 53 {
            return total as f64 / SECONDS_PER_DAY;
        }
    }
    match ExactSeconds::from_shortest_decimal(second) {
        Some(second) => ExactSeconds::from_integer(i128::from(whole_seconds))
            .add(&second)
            .div_to_f64(SECONDS_PER_DAY_I64 as u64),
        None => (whole_seconds as f64 + second) / SECONDS_PER_DAY,
    }
}

impl Instant {
    /// A UTC [`Instant`] from civil-calendar fields.
    ///
    /// Converts the civil fields into a split Julian date using
    /// [`split_julian_date`] and tags the result with [`TimeScale::Utc`].
    /// The date must exist in the proleptic Gregorian calendar.
    /// An ordinary second too close to midnight for the fraction of its day
    /// is measured from the preceding representable Julian date.
    ///
    /// No leap second is applied: the instant carries the civil fields as given,
    /// the same no-leap contract as [`split_julian_date`]. An out-of-day clock
    /// field whose residual leaves the one-day fraction window is rejected by
    /// [`JulianDateSplit::new`]. One less than a second below zero gives the
    /// second before midnight, never a `:60` label.
    pub fn from_utc_civil(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self, TimeModelError> {
        if !(1..=days_in_month(i64::from(year), i64::from(month))).contains(&i64::from(day)) {
            return Err(TimeModelError::InvalidInput {
                field: "civil date",
                reason: "invalid Gregorian month or day",
            });
        }
        let (jd_whole, fraction) = split_julian_date(year, month, day, hour, minute, second);
        let split = if hour == 23 && minute == 59 {
            split_before_boundary(jd_whole, fraction, 1.0, second)?
        } else {
            JulianDateSplit::new(jd_whole, fraction)?
        };
        let split = match stored_leap_label(TimeScale::Utc, split) {
            // 24:00:00, whose pair is that of 23:59:60 UTC.
            Some(_) if split.fraction == 1.0 => JulianDateSplit::new(jd_whole + 1.0, 0.0)?,
            // A clock field below zero, less than a second before the midnight.
            Some(_) => carried_to_day_before(split),
            None => split,
        };
        Ok(Self::from_julian_date(TimeScale::Utc, split))
    }
}

/// Continuous seconds since the J2000 epoch (JD 2451545.0) for a civil instant.
///
/// This is the value the SPP solve consumes as
/// [`crate::positioning::SolveInputs::t_rx_j2000_s`]. The whole-second part is
/// formed in integer arithmetic (so a whole-second epoch is exact) and the
/// sub-second remainder is added back. The epoch stays in the caller's time
/// scale without applying leap seconds.
#[must_use]
pub fn j2000_seconds(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64 {
    // A non-finite second has no integer whole part; propagate NaN rather than
    // letting the saturating float-to-int cast below fabricate a finite result.
    if !second.is_finite() {
        return f64::NAN;
    }
    let whole_second = second.trunc();
    let fraction = second - whole_second;
    // J2000 (JD 2451545.0) sits at this day's noon plus an integer day count, so
    // the day's noon is `(jdn - 2451545)` whole days from J2000; civil midnight
    // is 43200 s earlier. All integer, then the within-day clock fields are added.
    // Saturating arithmetic: for any real civil epoch these never saturate (so the
    // whole-second result stays exact), and an absurd out-of-range second can no
    // longer overflow-panic.
    let noon_seconds_from_j2000 = (julian_day_number(year, month, day) - J2000_JD as i64)
        .saturating_mul(SECONDS_PER_DAY as i64);
    let day_seconds = (i64::from(hour) * 3600)
        .saturating_add(i64::from(minute) * 60)
        .saturating_add(whole_second as i64);
    (noon_seconds_from_j2000
        .saturating_sub(J2000_NOON_OFFSET_S)
        .saturating_add(day_seconds)) as f64
        + fraction
}

/// Second-of-day in `[0, 86400)` formed from the clock fields.
///
/// This is the value the SPP solve consumes as
/// [`crate::positioning::SolveInputs::t_rx_second_of_day_s`] (the Galileo
/// NeQuick-G diurnal argument). The last ordinary second uses the largest
/// representable value below 86400 if its sum would reach midnight.
#[must_use]
pub fn second_of_day(hour: i32, minute: i32, second: f64) -> f64 {
    let value = hour as f64 * SECONDS_PER_HOUR + minute as f64 * SECONDS_PER_MINUTE + second;
    if value == SECONDS_PER_DAY && hour == 23 && minute == 59 && (0.0..60.0).contains(&second) {
        f64::from_bits(SECONDS_PER_DAY.to_bits() - 1)
    } else {
        value
    }
}

/// Fractional day-of-year for a civil instant; January 1 00:00 is `1.0`.
///
/// This is the value the SPP solve consumes as
/// [`crate::positioning::SolveInputs::day_of_year`] (the Niell troposphere
/// seasonal argument). The integer day-of-year is the day-number difference from
/// January 1 of the same year (exact integer arithmetic, leap-year independent);
/// the result is the `f64` nearest to that day plus the exact within-day
/// fraction, ties to even, with `second` read as its shortest decimal.
#[must_use]
pub fn day_of_year(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64 {
    let integer_day_of_year =
        julian_day_number(year, month, day) - julian_day_number(year, 1, 1) + 1;
    let whole_seconds = integer_day_of_year * SECONDS_PER_DAY_I64
        + i64::from(hour) * 3_600
        + i64::from(minute) * 60;
    days_from_seconds(whole_seconds, second)
}

/// Integer day-of-year (January 1 is `1`) for a civil date.
///
/// The integer companion of [`day_of_year`]: it is the same day-number
/// difference from January 1 (exact integer arithmetic, leap-year independent),
/// without the within-day fraction. Replaces the cumulative-month-table copies
/// in the IONEX and troposphere readers (verified bit-identical to that table).
#[must_use]
pub fn day_of_year_int(year: i32, month: i32, day: i32) -> i64 {
    julian_day_number(year, month, day) - julian_day_number(year, 1, 1) + 1
}

/// Days in the 400 years after which the Gregorian calendar repeats.
pub(crate) const DAYS_PER_GREGORIAN_CYCLE: i64 = 146_097;

/// Civil `(year, month, day)` from an integer Julian Day Number.
///
/// The Fliegel-Van Flandern inverse, the single home for the calendar-from-JDN
/// step the SP3, IONEX, RINEX clock/nav, TCA, troposphere, and reduced-orbit
/// writers each carried a private copy of. The two algebraic forms found in the
/// tree (the `+68569` and `+32044` variants) are bit-identical across the
/// non-negative JDN range; this is the `+68569` form.
///
/// Every day number is accepted and names its date in the proleptic Gregorian
/// calendar with a year 0.
#[must_use]
pub fn civil_from_julian_day_number(jdn: i64) -> (i64, i64, i64) {
    // The calendar repeats after 400 years, so the divisions below see day
    // numbers of one cycle only and keep to nonnegative values.
    let cycles = jdn.div_euclid(DAYS_PER_GREGORIAN_CYCLE);
    let l = jdn.rem_euclid(DAYS_PER_GREGORIAN_CYCLE) + 68_569;
    let n = 4 * l / 146_097;
    let l = l - (146_097 * n + 3) / 4;
    let i = 4_000 * (l + 1) / 1_461_001;
    let l = l - 1_461 * i / 4 + 31;
    let j = 80 * l / 2_447;
    let day = l - 2_447 * j / 80;
    let l = j / 11;
    let month = j + 2 - 12 * l;
    let year = 100 * (n - 49) + i + l + 400 * cycles;
    (year, month, day)
}

/// Civil `(year, month, day, hour, minute, second)` from continuous integer
/// seconds since the J2000 epoch.
///
/// Exact inverse of [`j2000_seconds`] for a whole-second epoch: the J2000 noon
/// origin is shifted to civil midnight, the calendar date follows from
/// [`civil_from_julian_day_number`], and the within-day clock fields are read
/// from the floored second-of-day. No leap second is applied (the epoch stays in
/// the caller's own time scale, the same no-leap contract as the forward
/// conversions). Every `i64` is accepted: the noon offset is added to the
/// second within the day, so no sum overflows.
#[must_use]
pub fn civil_from_j2000_seconds(seconds: i64) -> (i64, i64, i64, i64, i64, i64) {
    let shifted_second = seconds.rem_euclid(SECONDS_PER_DAY_I64) + J2000_NOON_OFFSET_S;
    let day_index =
        seconds.div_euclid(SECONDS_PER_DAY_I64) + shifted_second.div_euclid(SECONDS_PER_DAY_I64);
    let second_of_day = shifted_second.rem_euclid(SECONDS_PER_DAY_I64);
    let (year, month, day) = civil_from_julian_day_number(day_index + J2000_JULIAN_DAY_NUMBER);
    let hour = second_of_day / 3_600;
    let minute = (second_of_day % 3_600) / 60;
    let second = second_of_day % 60;
    (year, month, day, hour, minute, second)
}

/// Largest magnitude of seconds past J2000 that
/// [`civil_fields_from_j2000_seconds`] converts: about 12 700 years either
/// side of J2000, beyond the years 0 through 9999 any time scale accepts.
const CIVIL_FIELDS_MAX_J2000_SECONDS: f64 = 4.0e11;

/// Civil fields `(year, month, day, hour, minute, second)` of `seconds` past
/// J2000, the whole seconds through [`civil_from_j2000_seconds`] and the
/// fraction added to the second, or `None` for a value that is not finite or
/// lies more than about 12 700 years from J2000, where no year fits the
/// calendar of any time scale.
pub(crate) fn civil_fields_from_j2000_seconds(
    seconds: f64,
) -> Option<(i32, i32, i32, i32, i32, f64)> {
    let whole = seconds.floor();
    if !whole.is_finite() || whole.abs() > CIVIL_FIELDS_MAX_J2000_SECONDS {
        return None;
    }
    let fraction = seconds - whole;
    let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(whole as i64);
    Some((
        i32::try_from(year).ok()?,
        month as i32,
        day as i32,
        hour as i32,
        minute as i32,
        second as f64 + fraction,
    ))
}

/// Nanoseconds in one second.
const NANOS_PER_SECOND: i128 = 1_000_000_000;

/// Civil fields `(year, month, day, hour, minute, second)` of `nanos`
/// nanoseconds past J2000, the count an
/// [`InstantRepr::Nanos`](crate::astro::time::model::InstantRepr::Nanos)
/// instant holds, or `None` beyond the range of
/// [`civil_fields_from_j2000_seconds`].
///
/// The signed count is split by Euclidean division into whole seconds, which
/// name the calendar day and clock through [`civil_from_j2000_seconds`], and
/// the nanoseconds after them. The second field is the count of nanoseconds
/// within the minute divided once by `1e9`: the `f64` nearest to the decimal
/// second the count states.
pub(crate) fn civil_fields_from_j2000_nanos(nanos: i128) -> Option<(i32, i32, i32, i32, i32, f64)> {
    let whole = nanos.div_euclid(NANOS_PER_SECOND);
    let subsecond = nanos.rem_euclid(NANOS_PER_SECOND);
    if whole.unsigned_abs() > CIVIL_FIELDS_MAX_J2000_SECONDS as u128 {
        return None;
    }
    let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(whole as i64);
    // Below 6e10, so the count is exact in binary64 and divided once.
    let minute_nanos = i128::from(second) * NANOS_PER_SECOND + subsecond;
    Some((
        i32::try_from(year).ok()?,
        month as i32,
        day as i32,
        hour as i32,
        minute as i32,
        minute_nanos as f64 / NANOS_PER_SECOND as f64,
    ))
}

/// Modified Julian Date from a Julian Date (`MJD = JD - 2_400_000.5`).
#[must_use]
pub fn mjd_from_jd(jd: f64) -> f64 {
    jd - MJD_JD_OFFSET
}

/// Continuous seconds since J2000 from a split Julian date `(jd_whole,
/// fraction)`.
///
/// The pure arithmetic core behind [`crate::observables::j2000_seconds_from_split`]
/// (which keeps the public-facing finiteness validation). Whole-day and
/// fractional parts are each scaled to seconds and summed, matching the split
/// the SP3 reader and RTK epoch axis carry.
#[must_use]
pub fn j2000_seconds_from_split(jd_whole: f64, fraction: f64) -> f64 {
    (jd_whole - J2000_JD) * SECONDS_PER_DAY + fraction * SECONDS_PER_DAY
}

/// Femtoseconds in one second.
const FEMTOSECONDS_PER_SECOND: u128 = 1_000_000_000_000_000;

/// `2^-bits`, exact for `bits <= 1022`.
fn two_to_minus(bits: u32) -> f64 {
    f64::from_bits(u64::from(1023 - bits) << 52)
}

/// The `f64` nearest to `femtoseconds / 10^15` seconds, ties to even.
///
/// The quotient is formed in integer arithmetic and rounded once, so a count of
/// whole femtoseconds maps to the correctly rounded double of the seconds it
/// states. Adding a whole-second count, a microsecond fraction and a
/// femtosecond fraction in `f64` rounds at each step and can land one unit in
/// the last place away from it.
pub(crate) fn seconds_from_femtoseconds(femtoseconds: i128) -> f64 {
    nearest_ratio(femtoseconds, FEMTOSECONDS_PER_SECOND)
}

/// Fraction bits of the fixed-point sum in [`seconds_from_split_exact`].
const SPLIT_FIXED_BITS: u32 = 80;

/// `value * 86400 * 2^80` rounded toward negative infinity, and whether no
/// bit was dropped; `None` when the product does not fit the fixed-point range
/// (`|value| >= 2^27`).
fn day_seconds_fixed(value: f64) -> Option<(i128, bool)> {
    if !value.is_finite() {
        return None;
    }
    if value == 0.0 {
        return Some((0, true));
    }
    let bits = value.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let stored = bits & ((1_u64 << 52) - 1);
    let (mantissa, exponent) = if biased == 0 {
        (stored, -1074)
    } else {
        (stored | (1_u64 << 52), biased - 1075)
    };
    // Below 2^70; shifted left by at most 54 it stays below 2^124.
    let scaled = u128::from(mantissa) * SECONDS_PER_DAY_I64 as u128;
    let shift = exponent + SPLIT_FIXED_BITS as i32;
    let (magnitude, exact) = if shift >= 0 {
        if shift > 54 {
            return None;
        }
        (scaled << shift, true)
    } else {
        let right = shift.unsigned_abs();
        if right >= 128 {
            (0, false)
        } else {
            (scaled >> right, scaled & ((1_u128 << right) - 1) == 0)
        }
    };
    let magnitude = i128::try_from(magnitude).ok()?;
    Some(if value < 0.0 {
        (-magnitude - i128::from(!exact), exact)
    } else {
        (magnitude, exact)
    })
}

/// The seconds a split Julian date holds from an origin, `jd_whole * 86400 +
/// fraction * 86400 - origin_day_seconds`, as the `f64` nearest to that exact
/// value, ties to even.
///
/// `origin_day_seconds` is the origin's Julian date times 86400, a whole
/// number below `2^46` in magnitude. Both parts of the split are exact binary
/// fractions; they are scaled to seconds and summed in 80-bit fixed point,
/// and the sum is rounded once. A `jd_whole` on the origin itself leaves
/// `fraction * 86400`, a product of two doubles rounded once. `None` when the
/// fixed point cannot hold the split: `|jd_whole|` of `2^27` or more, a
/// `jd_whole` that scaled to seconds has bits below `2^-80` s (only a nonzero
/// `jd_whole` below `2^-35` can), or a `jd_whole` off the origin whose sum
/// lies within `2^-25` s of the origin and carries fraction bits below
/// `2^-80` s. A `jd_whole` on the half-day grid is never the last: its
/// distance from an origin on that grid is zero or at least 43200 s, which
/// only a fraction of at least one half, held exactly, can cancel.
pub(crate) fn seconds_from_split_exact(
    jd_whole: f64,
    fraction: f64,
    origin_day_seconds: i64,
) -> Option<f64> {
    let (whole, whole_exact) = day_seconds_fixed(jd_whole)?;
    if !whole_exact {
        return None;
    }
    let (part, part_exact) = day_seconds_fixed(fraction)?;
    if origin_day_seconds.unsigned_abs() >= 1 << 46 {
        return None;
    }
    let origin = i128::from(origin_day_seconds) << SPLIT_FIXED_BITS;
    if whole == origin {
        return Some(fraction * SECONDS_PER_DAY);
    }
    // `total` is the exact sum scaled by 2^80 and floored: the sum is
    // `total + d` for some `d` in [0, 1), with `d > 0` only when the fraction
    // dropped bits.
    let total = whole.checked_sub(origin)?.checked_add(part)?;
    let (magnitude, sticky) = if part_exact {
        (total.unsigned_abs(), false)
    } else if total >= 0 {
        (total.unsigned_abs(), true)
    } else {
        // |total + d| = (-total - 1) + (1 - d), with 1 - d in (0, 1).
        ((total + 1).unsigned_abs(), true)
    };
    if magnitude == 0 && !sticky {
        return Some(0.0);
    }
    // A dropped remainder can be folded into the lowest bit only when that
    // bit lies below the rounding bit of the 53-bit result.
    if sticky && magnitude < 1 << 55 {
        return None;
    }
    let seconds = (magnitude | u128::from(sticky)) as f64 * two_to_minus(SPLIT_FIXED_BITS);
    Some(if total < 0 { -seconds } else { seconds })
}

/// Elapsed seconds between two split Julian dates `later - earlier`.
///
/// The whole-day and fractional differences are summed first and scaled once
/// (`(dwhole + dfrac) * 86400`), which rounds more than once. No interval in
/// the crate is formed this way: the difference of two labels is exact only
/// through [`super::exact::ExactEpoch::seconds_since`], since each fraction
/// here is already rounded. (The J2000-seconds conversion
/// [`j2000_seconds_from_split`] scales each part separately; that ordering is
/// kept distinct because the two are not bit-identical in the last place.)
#[must_use]
pub fn seconds_between_splits(
    later_whole: f64,
    later_fraction: f64,
    earlier_whole: f64,
    earlier_fraction: f64,
) -> f64 {
    ((later_whole - earlier_whole) + (later_fraction - earlier_fraction)) * SECONDS_PER_DAY
}

/// The exact seconds since J2000 an instant held as a split Julian date
/// stands for.
///
/// A split that is [`split_julian_date`]'s reading of a civil label with at
/// most ten fractional second digits (a `*.5` civil-midnight boundary and a
/// fraction within the day) stands for that label: the nearest label on the
/// 1e-10 s grid is the only candidate, since the reading lies within 5e-12 s
/// of its label and two labels 1e-10 s apart read differently, and it is
/// accepted when its reading reproduces the split bit for bit. Any other split
/// stands for the exact time its two parts hold. `None` for a non-finite
/// part.
pub(crate) fn exact_j2000_seconds_of_split(jd_whole: f64, fraction: f64) -> Option<ExactSeconds> {
    const UNITS_PER_SECOND: i64 = 10_000_000_000;
    const UNITS_PER_DAY: i64 = SECONDS_PER_DAY_I64 * UNITS_PER_SECOND;
    let midnight = jd_whole + 0.5;
    if midnight.fract() == 0.0 && midnight.abs() < 1.0e9 && (0.0..1.0).contains(&fraction) {
        // Within 0.1 unit of the exact product, far inside the half unit a
        // label's reading can be from its tick.
        let units = (fraction * UNITS_PER_DAY as f64).round() as i64;
        if (0..UNITS_PER_DAY).contains(&units)
            && nearest_ratio(i128::from(units), UNITS_PER_DAY as u128).to_bits()
                == fraction.to_bits()
        {
            let days = midnight as i64 - J2000_JULIAN_DAY_NUMBER;
            let from_j2000 = i128::from(days * SECONDS_PER_DAY_I64 - J2000_NOON_OFFSET_S)
                * i128::from(UNITS_PER_SECOND)
                + i128::from(units);
            return Some(ExactSeconds::from_decimal(from_j2000, 10));
        }
    }
    exact_seconds_of_split_parts(jd_whole, fraction)
}

/// The exact seconds since J2000 the two parts of a split Julian date hold,
/// `(jd_whole - 2451545) * 86400 + fraction * 86400`; `None` for a non-finite
/// part.
pub(crate) fn exact_seconds_of_split_parts(jd_whole: f64, fraction: f64) -> Option<ExactSeconds> {
    // J2000 is JD 2451545.0.
    let days = ExactSeconds::from_f64(jd_whole)?.sub(&ExactSeconds::from_integer(i128::from(
        J2000_JULIAN_DAY_NUMBER,
    )));
    Some(
        days.mul_integer(SECONDS_PER_DAY_I64)
            .add(&ExactSeconds::from_f64(fraction)?.mul_integer(SECONDS_PER_DAY_I64)),
    )
}

/// Split Julian date `(jd_whole, fraction)` from continuous integer seconds
/// since the J2000 epoch.
///
/// The inverse of the J2000-seconds direction expressed in the split form the
/// SP3 reader and RTK epoch axis carry: the day count places the integer JD
/// boundary and the residual within-day seconds become the fraction. `jd_whole`
/// is a `*.0` boundary here (J2000 noon is JD 2451545.0), matching the IONEX
/// reader's epoch reconstruction. No leap second is applied.
#[must_use]
pub fn split_julian_date_from_j2000_seconds(seconds: i64) -> (f64, f64) {
    let days = seconds.div_euclid(SECONDS_PER_DAY_I64);
    let rem_s = seconds.rem_euclid(SECONDS_PER_DAY_I64);
    (J2000_JD + days as f64, rem_s as f64 / SECONDS_PER_DAY)
}

/// Civil `(year, month, day, hour, minute, second)` from a split Julian date.
///
/// The time is `jd_whole + fraction`, whatever the split: `(2461208.5, 0.75)`,
/// `(2461208.25, 1.0)`, `(2461209.0, 0.25)` and `(2461209.5, -0.25)` all give
/// 2026-06-17 18:00:00. On the `*.5` civil-midnight boundary with a fraction in
/// `[0, 1)`, the [`split_julian_date`] convention, the clock fields are read from
/// `fraction * 86400`. Any other pair is first carried onto that boundary: the
/// exact sum of the two parts is taken and the fraction of its day rounded once.
/// The fractional second is carried in `second`, which is below 60. No leap
/// second is applied.
///
/// A non-finite part or sum gives a non-finite second; the other fields then
/// mean nothing. A day number beyond `i64` is taken as the nearest `i64`.
#[must_use]
pub fn civil_from_split_julian_date(
    jd_whole: f64,
    fraction: f64,
) -> (i64, i64, i64, i64, i64, f64) {
    let (jdn, fraction) = civil_day_and_fraction(jd_whole, fraction);
    let (year, month, day) = civil_from_julian_day_number(jdn);
    let seconds_of_day = fraction * SECONDS_PER_DAY;
    let hour = (seconds_of_day / SECONDS_PER_HOUR).floor() as i64;
    let minute =
        ((seconds_of_day - hour as f64 * SECONDS_PER_HOUR) / SECONDS_PER_MINUTE).floor() as i64;
    let second =
        seconds_of_day - hour as f64 * SECONDS_PER_HOUR - minute as f64 * SECONDS_PER_MINUTE;
    (year, month, day, hour, minute, second)
}

/// The Julian Day Number of the civil day that holds `jd_whole + fraction` and
/// the fraction of that day, in `[0, 1)`. A `*.5` boundary with a fraction in
/// that range is taken as it is; otherwise the fraction is the `f64` nearest to
/// the exact one, and a fraction that rounds to 1 is the next midnight.
fn civil_day_and_fraction(jd_whole: f64, fraction: f64) -> (i64, f64) {
    let day = jd_whole + 0.5;
    if jd_whole.fract().abs() == 0.5 && (0.0..1.0).contains(&fraction) {
        return (day as i64, fraction);
    }
    // Days since the midnight that starts Julian Day Number zero.
    let exact = ExactSeconds::from_f64(jd_whole)
        .zip(ExactSeconds::from_f64(fraction))
        .zip(ExactSeconds::from_f64(0.5))
        .map(|((whole, fraction), half)| whole.add(&fraction).add(&half));
    let Some((day, fraction)) = exact.as_ref().and_then(super::whole_and_fraction) else {
        // Not finite, or a day number beyond `i64`, which saturates.
        let sum = day + fraction;
        return (sum as i64, if sum.is_finite() { 0.0 } else { f64::NAN });
    };
    if fraction >= 1.0 {
        (day.saturating_add(1), 0.0)
    } else {
        (day, fraction)
    }
}

/// Advance a split Julian date `(jd_whole, fraction)` by `seconds`, renormalizing
/// the carry back onto the whole-day boundary.
///
/// The seconds are scaled to a day fraction, added to the residual, and the
/// integer-day carry floored back into `jd_whole`. This is the policy the SGP4
/// TCA frame-derivative step uses; the arithmetic order is preserved so the
/// stepped epoch is bit-identical to the open-coded form.
#[must_use]
pub fn split_julian_date_add_seconds(jd_whole: f64, fraction: f64, seconds: f64) -> (f64, f64) {
    let mut whole = jd_whole;
    let mut fraction = fraction + seconds / SECONDS_PER_DAY;
    let carry = fraction.floor();
    whole += carry;
    fraction -= carry;
    (whole, fraction)
}

/// Single-`f64` Julian date carried by an [`Instant`], in the instant's own
/// scale.
///
/// A split-Julian-date instant recombines its two parts. A UTC or GLONASST
/// `:60` label, in either stored form, is placed on the civil clock of
/// 86,400-second days, where `23:59:60.25` is `00:00:00.25` of the next day. An
/// integer-nanosecond instant counts from the J2000 Julian-date origin (the
/// IONEX/SP3/RINEX-clock nanosecond convention). This is the single home for the
/// instant-to-Julian-date reduction the troposphere and IONEX seasonal terms
/// each open-coded.
#[must_use]
pub fn julian_date_from_instant(epoch: Instant) -> f64 {
    match epoch.stated() {
        StatedEpoch::Split(split) => split.jd_whole + split.fraction,
        StatedEpoch::LeapSecond(label) => {
            let split = label.civil_split();
            split.jd_whole + split.fraction
        }
        StatedEpoch::Nanos(nanos) => (nanos as f64) / 1.0e9 / SECONDS_PER_DAY + J2000_JD,
    }
}

/// Fractional day-of-year carried by an [`Instant`]; January 1 00:00 is `1.0`.
///
/// The noon Julian-date origin is shifted to midnight, split into an integer day
/// and the within-day fraction, and the integer day-of-year recovered from the
/// calendar date. This is the single home for the seasonal day-of-year argument
/// the Niell troposphere and IONEX diurnal terms each open-coded. `:60` labels
/// are read as [`julian_date_from_instant`] reads them.
#[must_use]
pub fn fractional_day_of_year_from_instant(epoch: Instant) -> f64 {
    let jd = julian_date_from_instant(epoch);
    let jd_midnight = jd + 0.5;
    let day_floor = jd_midnight.floor();
    let day_fraction = jd_midnight - day_floor;

    // Every calendar cycle has the same days of the year; one with positive years
    // is read.
    let day_in_cycle = day_floor.rem_euclid(DAYS_PER_GREGORIAN_CYCLE as f64) as i64;
    let (year, month, day) =
        civil_from_julian_day_number(day_in_cycle + 13 * DAYS_PER_GREGORIAN_CYCLE);
    let doy_integer = day_of_year_int(year as i32, month as i32, day as i32);
    doy_integer as f64 + day_fraction
}

/// Second-of-day in `[0, 86400)` carried by an [`Instant`], in its own scale.
///
/// A split-Julian-date instant shifts the noon day origin to midnight and keeps
/// the within-day part. An integer-nanosecond instant, counted from the J2000
/// noon origin, is moved to midnight the same way and reduced by the day
/// (exact). `:60` labels are read as [`julian_date_from_instant`] reads them.
/// The compact Galileo broadcast ionosphere model uses this helper for its
/// diurnal argument.
#[must_use]
pub fn second_of_day_from_instant(epoch: Instant) -> f64 {
    match epoch.stated() {
        StatedEpoch::LeapSecond(label) => second_of_day_from_split(label.civil_split()),
        StatedEpoch::Split(split) => second_of_day_from_split(split),
        StatedEpoch::Nanos(nanos) => {
            let ns_per_day: i128 = SECONDS_PER_DAY_I64 as i128 * 1_000_000_000;
            let noon_ns: i128 = J2000_NOON_OFFSET_S as i128 * 1_000_000_000;
            (nanos.rem_euclid(ns_per_day) + noon_ns).rem_euclid(ns_per_day) as f64 / 1.0e9
        }
    }
}

fn second_of_day_from_split(jd: JulianDateSplit) -> f64 {
    let (partial_day, split_error) = two_sum(jd.jd_whole.fract(), jd.fraction);
    let (from_midnight, shift_error) = two_sum(partial_day, 0.5);
    let error = split_error + shift_error;
    let mut fraction = from_midnight.fract();
    if fraction < 0.0 || (fraction == 0.0 && error < 0.0) {
        fraction += 1.0;
    }
    let seconds = (fraction + error) * SECONDS_PER_DAY;
    if seconds >= SECONDS_PER_DAY {
        SECONDS_PER_DAY.next_down()
    } else {
        seconds
    }
}

/// Gregorian leap-year test (proleptic, `%4`/`%100`/`%400` rule).
#[must_use]
pub const fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Days in a civil month; `0` for an out-of-range month index.
#[must_use]
pub const fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_leap_splits_keep_public_day_fractions() {
        for (scale, year, month, day, hour, minute, second) in [
            (TimeScale::Utc, 2016, 12, 31, 23, 59, 60.0),
            (TimeScale::Utc, 2016, 12, 31, 23, 59, 60.5),
            (TimeScale::Glonasst, 2017, 1, 1, 2, 59, 60.5),
        ] {
            let epoch = crate::bias::civil_datetime_instant(
                crate::ppp_corrections::CivilDateTime {
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                },
                scale,
            )
            .unwrap();
            let (day, fraction) = split_julian_date(
                year,
                month.into(),
                day.into(),
                hour.into(),
                minute.into(),
                second,
            );
            let split = epoch.julian_date().unwrap();
            let rebuilt = JulianDateSplit::new(split.jd_whole, split.fraction).unwrap();
            if scale == TimeScale::Utc && second == 60.0 {
                assert_eq!(split.jd_whole.to_bits(), day.to_bits());
                assert_eq!(split.fraction.to_bits(), 1.0_f64.to_bits());
            }
            assert_eq!(
                (split.jd_whole + split.fraction).to_bits(),
                (day + fraction).to_bits()
            );
            assert_eq!(
                Instant::from_julian_date(scale, rebuilt)
                    .leap_second()
                    .map(|label| (label.year, label.month, label.day, label.second)),
                Some((2016, 12, 31, second))
            );
        }

        let midnight = Instant::from_utc_civil(2017, 1, 1, 0, 0, 0.0).unwrap();
        let overflow = Instant::from_utc_civil(2016, 12, 31, 23, 59, 60.0).unwrap();
        assert_eq!(
            overflow.julian_date().unwrap().to_jd().to_bits(),
            midnight.julian_date().unwrap().to_jd().to_bits()
        );
        assert_eq!(overflow.leap_second(), None);
    }

    #[test]
    fn leap_label_keeps_the_civil_julian_date_and_second_of_day() {
        for second in [60.0, 60.5] {
            let epoch = crate::bias::civil_datetime_instant(
                crate::ppp_corrections::CivilDateTime {
                    year: 2016,
                    month: 12,
                    day: 31,
                    hour: 23,
                    minute: 59,
                    second,
                },
                TimeScale::Utc,
            )
            .unwrap();
            let (jd_whole, fraction) = split_julian_date(2016, 12, 31, 23, 59, second);
            let control =
                Instant::from_julian_date(TimeScale::Utc, JulianDateSplit { jd_whole, fraction });
            assert_eq!(
                julian_date_from_instant(epoch).to_bits(),
                julian_date_from_instant(control).to_bits()
            );
            assert_eq!(
                epoch.julian_date().unwrap().to_jd().to_bits(),
                control.julian_date().unwrap().to_jd().to_bits()
            );
            assert_eq!(
                second_of_day_from_instant(epoch).to_bits(),
                second_of_day_from_instant(control).to_bits()
            );
        }
    }

    #[test]
    fn utc_instant_checks_gregorian_month_and_day() {
        for (year, month, day) in [
            (2025, 2, 29),
            (1900, 2, 29),
            (2100, 2, 29),
            (2025, 0, 1),
            (2025, 13, 1),
            (2025, 1, 0),
            (2025, 1, 32),
            (2025, 4, 31),
        ] {
            assert!(matches!(
                Instant::from_utc_civil(year, month, day, 0, 0, 0.0),
                Err(TimeModelError::InvalidInput {
                    field: "civil date",
                    ..
                })
            ));
        }
        // ERFA 2.0.1 eraCal2jd and eraDtf2d (UTC) on the civil-day boundary.
        for (year, month, day, jd_bits) in [
            (1900, 3, 1, 0x4142_6cf3_c000_0000),
            (2000, 2, 29, 0x4142_b449_c000_0000),
            (2100, 3, 1, 0x4142_fba0_4000_0000),
        ] {
            for (hour, fraction_bits) in [(0, 0), (12, 0x3fe0_0000_0000_0000)] {
                let split = Instant::from_utc_civil(year, month, day, hour, 0, 0.0)
                    .unwrap()
                    .julian_date()
                    .unwrap();
                assert_eq!(split.jd_whole.to_bits(), jd_bits);
                assert_eq!(split.fraction.to_bits(), fraction_bits);
            }
        }
        assert!(Instant::from_utc_civil(-400, 2, 29, 0, 0, 0.0).is_ok());
    }

    #[test]
    fn split_jd_j2000_noon_is_exact() {
        // 2000-01-01 12:00:00 -> JD 2451545.0 -> whole 2451544.5, fraction 0.5.
        let (whole, frac) = split_julian_date(2000, 1, 1, 12, 0, 0.0);
        assert_eq!(whole, 2_451_544.5);
        assert_eq!(frac, 0.5);
        assert_eq!(whole + frac, J2000_JD);
    }

    #[test]
    fn j2000_seconds_epoch_is_zero() {
        assert_eq!(j2000_seconds(2000, 1, 1, 12, 0, 0.0), 0.0);
        // Whole-second epochs land on integers.
        assert_eq!(j2000_seconds(2000, 1, 2, 12, 0, 0.0), SECONDS_PER_DAY);
        // Sub-second remainder is carried.
        assert_eq!(j2000_seconds(2000, 1, 1, 12, 0, 0.25), 0.25);
    }

    #[test]
    fn second_of_day_is_clock_arithmetic() {
        assert_eq!(second_of_day(0, 0, 0.0), 0.0);
        assert_eq!(second_of_day(1, 2, 3.5), 3723.5);
    }

    #[test]
    fn day_of_year_jan1_midnight_is_one() {
        assert_eq!(day_of_year(2021, 1, 1, 0, 0, 0.0), 1.0);
        // Noon on Jan 1 is 1.5 day-of-year.
        assert_eq!(day_of_year(2021, 1, 1, 12, 0, 0.0), 1.5);
        // March 1 in a leap year is day 61.
        assert_eq!(day_of_year(2020, 3, 1, 0, 0, 0.0), 61.0);
        // March 1 in a common year is day 60.
        assert_eq!(day_of_year(2021, 3, 1, 0, 0, 0.0), 60.0);
    }

    #[test]
    fn day_of_year_int_matches_fractional_and_cumulative_table() {
        // Cumulative-month-day reference (the table the IONEX/tropo copies used).
        fn cum_table(year: i64, month: i64, day: i64) -> i64 {
            const CUM: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
            let leap = is_leap_year(year);
            let mut doy = CUM[(month - 1) as usize] + day;
            if leap && month > 2 {
                doy += 1;
            }
            doy
        }
        let cases: [(i64, i64, i64); 7] = [
            (2000, 1, 1),
            (2000, 3, 1),
            (2001, 3, 1),
            (2020, 12, 31),
            (1999, 6, 15),
            (2100, 3, 1),
            (2400, 2, 29),
        ];
        for (y, m, d) in cases {
            assert_eq!(
                day_of_year_int(y as i32, m as i32, d as i32),
                cum_table(y, m, d)
            );
            assert_eq!(
                day_of_year_int(y as i32, m as i32, d as i32) as f64,
                day_of_year(y as i32, m as i32, d as i32, 0, 0, 0.0)
            );
        }
    }

    #[test]
    fn every_day_number_names_its_date() {
        // Day by day backwards through years before -4900 and across year 0.
        for start in [-2_000_000_i64, -68_600, 1_721_000] {
            let (mut year, mut month, mut day) = civil_from_julian_day_number(start);
            for jdn in start + 1..start + 1_000 {
                let next = civil_from_julian_day_number(jdn);
                let expected = if day < days_in_month(year, month) {
                    (year, month, day + 1)
                } else if month < 12 {
                    (year, month + 1, 1)
                } else {
                    (year + 1, 1, 1)
                };
                assert_eq!(next, expected, "day {jdn}");
                (year, month, day) = next;
            }
        }
        assert_eq!(civil_from_julian_day_number(-68_570), (-4900, 2, 28));
        for jdn in [i64::MIN, i64::MAX] {
            let cycles = jdn.div_euclid(DAYS_PER_GREGORIAN_CYCLE);
            let (year, month, day) =
                civil_from_julian_day_number(jdn.rem_euclid(DAYS_PER_GREGORIAN_CYCLE));
            assert_eq!(
                civil_from_julian_day_number(jdn),
                (year + 400 * cycles, month, day)
            );
        }
        for days in [-1.0e300, -1.0e25, 1.0e25, 1.0e300] {
            let epoch =
                Instant::from_julian_date(TimeScale::Utc, JulianDateSplit::new(days, 0.0).unwrap());
            let day_of_year = fractional_day_of_year_from_instant(epoch);
            assert!((1.0..367.0).contains(&day_of_year), "{days:e}");
        }
    }

    #[test]
    fn civil_from_jdn_inverts_julian_day_number() {
        let cases: [(i32, i64, i64); 7] = [
            (2000, 1, 1),
            (1980, 1, 6),
            (2006, 1, 1),
            (1970, 1, 1),
            (2024, 2, 29),
            (1, 1, 1),
            (2099, 12, 31),
        ];
        for (y, m, d) in cases {
            let jdn = julian_day_number(y, m as i32, d as i32);
            assert_eq!(civil_from_julian_day_number(jdn), (i64::from(y), m, d));
        }
        // The +32044 algebraic variant (rinex_clock) agrees bit-for-bit.
        for jdn in (2_400_000..2_500_000).step_by(37) {
            let a = jdn + 32_044;
            let b = (4 * a + 3) / 146_097;
            let c = a - (146_097 * b) / 4;
            let dd = (4 * c + 3) / 1461;
            let e = c - (1461 * dd) / 4;
            let mm = (5 * e + 2) / 153;
            let day = e - (153 * mm + 2) / 5 + 1;
            let month = mm + 3 - 12 * (mm / 10);
            let year = 100 * b + dd - 4800 + mm / 10;
            assert_eq!(civil_from_julian_day_number(jdn), (year, month, day));
        }
    }

    #[test]
    fn civil_fields_from_j2000_nanos_splits_signed_counts_exactly() {
        const DAY: i128 = 86_400_000_000_000;
        assert_eq!(
            civil_fields_from_j2000_nanos(0),
            Some((2000, 1, 1, 12, 0, 0.0))
        );
        assert_eq!(
            civil_fields_from_j2000_nanos(-DAY / 2 - 1),
            Some((1999, 12, 31, 23, 59, 59.999_999_999))
        );
        assert_eq!(
            civil_fields_from_j2000_nanos(-DAY / 2),
            Some((2000, 1, 1, 0, 0, 0.0))
        );
        assert_eq!(
            civil_fields_from_j2000_nanos(-DAY / 2 + 1),
            Some((2000, 1, 1, 0, 0, 1e-9))
        );
        assert_eq!(
            civil_fields_from_j2000_nanos(-1),
            Some((2000, 1, 1, 11, 59, 59.999_999_999))
        );
        // The bound of the seconds conversion applies to whole seconds.
        let max = 400_000_000_000_i128 * 1_000_000_000;
        assert!(civil_fields_from_j2000_nanos(max + 999_999_999).is_some());
        assert!(civil_fields_from_j2000_nanos(-max).is_some());
        for nanos in [max + 1_000_000_000, -max - 1, i128::MAX, i128::MIN] {
            assert_eq!(civil_fields_from_j2000_nanos(nanos), None, "{nanos}");
        }
    }

    #[test]
    fn civil_from_j2000_seconds_covers_every_i64() {
        // The noon offset added to i64::MAX seconds does not overflow; the
        // date is 292 billion years on.
        let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(i64::MAX);
        assert!(year > 292_000_000_000, "{year}");
        assert!((1..=12).contains(&month) && (1..=31).contains(&day));
        assert!(hour < 24 && minute < 60 && second < 60);
        let (year, ..) = civil_from_j2000_seconds(i64::MIN);
        assert!(year < -292_000_000_000, "{year}");
        // Each field agrees with the offset taken first where that fits.
        for seconds in [i64::MAX - 43_200, i64::MIN, -1, 0, 43_199, 43_200] {
            let shifted = civil_from_j2000_seconds(seconds);
            let reference = if let Some(from_midnight) = seconds.checked_add(J2000_NOON_OFFSET_S) {
                let day_index = from_midnight.div_euclid(SECONDS_PER_DAY_I64);
                let second_of_day = from_midnight.rem_euclid(SECONDS_PER_DAY_I64);
                let (year, month, day) =
                    civil_from_julian_day_number(day_index + J2000_JULIAN_DAY_NUMBER);
                (
                    year,
                    month,
                    day,
                    second_of_day / 3_600,
                    (second_of_day % 3_600) / 60,
                    second_of_day % 60,
                )
            } else {
                continue;
            };
            assert_eq!(shifted, reference, "{seconds}");
        }
    }

    #[test]
    fn civil_from_j2000_seconds_inverts_j2000_seconds() {
        // J2000 epoch itself, a day later, and a pre-J2000 negative count.
        assert_eq!(civil_from_j2000_seconds(0), (2000, 1, 1, 12, 0, 0));
        assert_eq!(civil_from_j2000_seconds(86_400), (2000, 1, 2, 12, 0, 0));
        // 2020-06-25 00:00:00 UTC is 646_315_200 J2000 seconds (IONEX parser pin).
        assert_eq!(
            civil_from_j2000_seconds(646_315_200),
            (2020, 6, 25, 0, 0, 0)
        );
        // Round-trip whole-second civil instants through the forward conversion.
        let cases: [(i32, i64, i64, i64, i64, i64); 4] = [
            (2000, 1, 1, 12, 0, 0),
            (1999, 12, 31, 23, 59, 59),
            (2024, 2, 29, 6, 30, 15),
            (2030, 7, 4, 0, 0, 1),
        ];
        for (y, m, d, h, mi, s) in cases {
            let secs = j2000_seconds(y, m as i32, d as i32, h as i32, mi as i32, s as f64) as i64;
            assert_eq!(
                civil_from_j2000_seconds(secs),
                (i64::from(y), m, d, h, mi, s)
            );
        }
    }

    #[test]
    fn mjd_and_leap_and_month_helpers() {
        assert_eq!(mjd_from_jd(J2000_JD), 51_544.5);
        assert!(is_leap_year(2000) && is_leap_year(2024) && !is_leap_year(2100));
        assert!(!is_leap_year(2023));
        assert_eq!(days_in_month(2024, 2), 29);
        assert_eq!(days_in_month(2023, 2), 28);
        assert_eq!(days_in_month(2024, 4), 30);
        assert_eq!(days_in_month(2024, 13), 0);
    }

    #[test]
    fn split_from_j2000_seconds_inverts_field_form() {
        // J2000 epoch (noon) and a day later land on *.0 boundaries.
        assert_eq!(split_julian_date_from_j2000_seconds(0), (J2000_JD, 0.0));
        assert_eq!(
            split_julian_date_from_j2000_seconds(86_400),
            (J2000_JD + 1.0, 0.0)
        );
        // 2020-06-25 00:00:00 (646_315_200 s) sits half a day before its noon JD.
        let (whole, frac) = split_julian_date_from_j2000_seconds(646_315_200);
        assert_eq!(j2000_seconds_from_split(whole, frac), 646_315_200.0);
    }

    #[test]
    fn civil_from_split_round_trips_split_julian_date() {
        let cases: [(i32, i32, i32, i32, i32, f64); 4] = [
            (2000, 1, 1, 12, 0, 0.0),
            (2020, 6, 25, 0, 0, 0.0),
            (2024, 2, 29, 6, 30, 15.0),
            (1999, 12, 31, 23, 59, 59.0),
        ];
        for (y, mo, d, h, mi, s) in cases {
            let (whole, frac) = split_julian_date(y, mo, d, h, mi, s);
            let civil = civil_from_split_julian_date(whole, frac);
            assert_eq!(
                civil,
                (
                    i64::from(y),
                    i64::from(mo),
                    i64::from(d),
                    i64::from(h),
                    i64::from(mi),
                    s
                )
            );
        }
    }

    #[test]
    fn split_add_seconds_carries_across_midnight() {
        // Add 6 hours within a day: no carry.
        let (w, f) = split_julian_date_add_seconds(2_451_544.5, 0.25, 6.0 * SECONDS_PER_HOUR);
        assert_eq!((w, f), (2_451_544.5, 0.5));
        // Add 18 hours from 12:00: carry one whole day.
        let (w, f) = split_julian_date_add_seconds(2_451_544.5, 0.5, 18.0 * SECONDS_PER_HOUR);
        assert_eq!(w, 2_451_545.5);
        assert!((f - 0.25).abs() < 1e-12);
    }

    #[test]
    fn instant_julian_date_and_doy_and_sod() {
        use super::super::model::{JulianDateSplit, TimeScale};
        // 2020-06-25 06:00:00, stored as a split Julian date.
        let (whole, frac) = split_julian_date(2020, 6, 25, 6, 0, 0.0);
        let epoch = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(whole, frac).expect("valid split"),
        );
        assert_eq!(julian_date_from_instant(epoch), whole + frac);
        // 2020 is a leap year; June 25 is day 177, plus 6h = 0.25 day fraction.
        assert!((fractional_day_of_year_from_instant(epoch) - (177.0 + 0.25)).abs() < 1e-9);
        assert!((second_of_day_from_instant(epoch) - 6.0 * SECONDS_PER_HOUR).abs() < 1e-6);
    }

    #[test]
    fn split_second_of_day_preserves_both_sides_of_midnight() {
        let seconds = |whole, fraction| {
            let split = JulianDateSplit::new(whole, fraction).unwrap();
            second_of_day_from_instant(Instant::from_julian_date(TimeScale::Gpst, split))
        };
        let before_midnight = 1.0 - 1e-12;
        assert_eq!(
            seconds(2_451_544.5, before_midnight),
            before_midnight * SECONDS_PER_DAY
        );
        assert_eq!(seconds(2_451_545.5, 1e-12), 1e-12 * SECONDS_PER_DAY);
        assert_eq!(seconds(2_451_545.5, 0.0).to_bits(), 0);
        assert_eq!(
            seconds(2_451_545.5, -f64::EPSILON / 16.0),
            SECONDS_PER_DAY.next_down()
        );
        assert_eq!(
            seconds(2_451_545.0, 0.5_f64.next_down()),
            SECONDS_PER_DAY.next_down()
        );
    }

    #[test]
    fn nanosecond_second_of_day_counts_from_the_j2000_noon_origin() {
        use super::super::model::TimeScale;
        let at =
            |nanos: i128| second_of_day_from_instant(Instant::from_nanos(TimeScale::Gpst, nanos));
        // The origin itself is noon.
        assert_eq!(at(0), 43_200.0);
        // Twelve hours later is the next civil midnight.
        assert_eq!(at(43_200 * 1_000_000_000), 0.0);
        // One second before the origin is 11:59:59.
        assert_eq!(at(-1_000_000_000), 43_199.0);
        // The split Julian date of the same instant agrees.
        let (whole, frac) = split_julian_date(2000, 1, 1, 18, 0, 0.0);
        let split = Instant::from_julian_date(
            TimeScale::Gpst,
            super::super::model::JulianDateSplit::new(whole, frac).expect("valid split"),
        );
        assert!((second_of_day_from_instant(split) - at(21_600 * 1_000_000_000)).abs() < 1e-6);
    }

    #[test]
    fn nanosecond_second_of_day_accepts_i128_endpoints() {
        use super::super::model::TimeScale;

        for (nanos, expected_nanos) in [
            (i128::MAX, 6_115_884_105_727_u64),
            (i128::MIN, 80_284_115_894_272_u64),
        ] {
            assert_eq!(
                second_of_day_from_instant(Instant::from_nanos(TimeScale::Gpst, nanos)),
                expected_nanos as f64 / 1.0e9,
            );
        }
    }

    #[test]
    fn from_utc_civil_matches_open_coded_path_and_accessors() {
        use super::super::model::{JulianDateSplit, TimeScale};
        let cases: [(i32, i32, i32, i32, i32, f64); 4] = [
            (2000, 1, 1, 12, 0, 0.0),
            (2020, 6, 25, 6, 0, 0.0),
            (2024, 2, 29, 6, 30, 15.0),
            (1999, 12, 31, 23, 59, 59.0),
        ];
        for (y, mo, d, h, mi, s) in cases {
            let instant = Instant::from_utc_civil(y, mo, d, h, mi, s).expect("valid civil instant");
            // Identical to the open-coded split + from_julian_date path.
            let (whole, frac) = split_julian_date(y, mo, d, h, mi, s);
            let expected = Instant::from_julian_date(
                TimeScale::Utc,
                JulianDateSplit::new(whole, frac).expect("valid split"),
            );
            assert_eq!(instant, expected);
            assert_eq!(instant.scale, TimeScale::Utc);
            // Round-trips through the existing instant accessors.
            assert_eq!(
                instant.julian_date(),
                Some(JulianDateSplit {
                    jd_whole: whole,
                    fraction: frac
                })
            );
            assert_eq!(julian_date_from_instant(instant), whole + frac);
            let civil = civil_from_split_julian_date(whole, frac);
            assert_eq!(
                civil,
                (
                    i64::from(y),
                    i64::from(mo),
                    i64::from(d),
                    i64::from(h),
                    i64::from(mi),
                    s
                )
            );
        }
    }

    #[test]
    fn from_utc_civil_rejects_out_of_day_clock_field() {
        // hour 25 pushes the day fraction past the one-day residual window.
        assert!(Instant::from_utc_civil(2020, 6, 25, 25, 0, 0.0).is_err());
    }

    #[test]
    fn j2000_seconds_from_split_matches_field_form() {
        // A split built from a civil instant scales back to the same seconds the
        // civil-fields conversion produces.
        let (whole, frac) = split_julian_date(2020, 6, 25, 0, 0, 0.0);
        assert_eq!(
            j2000_seconds_from_split(whole, frac),
            j2000_seconds(2020, 6, 25, 0, 0, 0.0)
        );
    }

    /// The day fraction of every label in the exact-rational reference rounded
    /// to binary64, from [`split_julian_date`],
    /// [`super::super::exact::ExactEpoch::split_julian_date`] and, less the
    /// day, [`day_of_year`]. The reference also records the pre-3.0.0
    /// arithmetic: it moves only labels with a fractional second.
    #[cfg(sidereon_repo_tests)]
    #[test]
    fn day_fractions_are_the_exact_rational_rounded_once() {
        use super::super::exact::ExactEpoch;
        let doc: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/time/day_fraction_exact.json"
        ))
        .unwrap();
        let cases = doc["cases"].as_array().unwrap();
        assert!(cases.len() > 4_000);
        let mut moved = 0;
        for case in cases {
            let hour = case[0].as_i64().unwrap() as i32;
            let minute = case[1].as_i64().unwrap() as i32;
            let text = case[2].as_str().unwrap();
            let second: f64 = text.parse().unwrap();
            let expected = u64::from_str_radix(case[3].as_str().unwrap(), 16).unwrap();
            let expected_2x = u64::from_str_radix(case[4].as_str().unwrap(), 16).unwrap();
            let (jd_whole, fraction) = split_julian_date(2026, 9, 23, hour, minute, second);
            assert_eq!(jd_whole, 2_461_306.5);
            assert_eq!(fraction.to_bits(), expected, "{hour:02}:{minute:02}:{text}");
            let exact = ExactEpoch::from_civil(2026, 9, 23, hour, minute, second).unwrap();
            assert_eq!(exact.split_julian_date(), (jd_whole, fraction), "{text}");
            // The pre-3.0.0 arithmetic, reproduced here.
            let old =
                (hour as f64 * SECONDS_PER_HOUR + minute as f64 * SECONDS_PER_MINUTE + second)
                    / SECONDS_PER_DAY;
            assert_eq!(old.to_bits(), expected_2x, "{text}");
            if expected != expected_2x {
                moved += 1;
                assert!(second.fract() != 0.0, "{text}");
            }
        }
        assert!(moved > 1_000, "{moved}");
    }

    #[test]
    fn day_of_year_rounds_the_whole_day_count_once() {
        // Jan 1 plus one second: 1 + 1/86400, one rounding. Adding the
        // rounded fraction to the day number rounds twice.
        let expected: f64 = 86_401.0 / SECONDS_PER_DAY;
        assert_eq!(day_of_year(2021, 1, 1, 0, 0, 1.0), expected);
        // Day 266 at 06:30:15.25 is exactly (266 * 86400 + 23415.25) / 86400,
        // and that numerator is a double.
        let expected = (266.0 * SECONDS_PER_DAY + 23_415.25) / SECONDS_PER_DAY;
        assert_eq!(day_of_year(2026, 9, 23, 6, 30, 15.25), expected);
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for _ in 0..5_000 {
            let seconds = (xorshift(&mut state) % 86_400) as i32;
            let (hour, minute, second) = (seconds / 3_600, seconds % 3_600 / 60, seconds % 60);
            let day = (xorshift(&mut state) % 28) as i32 + 1;
            let whole = (day_of_year_int(2026, 2, day) * 86_400 + i64::from(seconds)) as f64;
            assert_eq!(
                day_of_year(2026, 2, day, hour, minute, f64::from(second)),
                whole / SECONDS_PER_DAY
            );
        }
    }

    #[test]
    fn split_julian_date_propagates_non_finite_seconds() {
        assert!(split_julian_date(2026, 9, 23, 0, 0, f64::NAN).1.is_nan());
        assert_eq!(
            split_julian_date(2026, 9, 23, 0, 0, f64::INFINITY).1,
            f64::INFINITY
        );
        assert!(day_of_year(2026, 9, 23, 0, 0, f64::NAN).is_nan());
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn seconds_from_femtoseconds_is_the_correctly_rounded_quotient() {
        // Each count is compared with its decimal text read by the correctly
        // rounded `str::parse`, from one femtosecond to the ends of `i128`,
        // including exact ties between two doubles.
        let decimal = |femtoseconds: i128| -> f64 {
            let magnitude = femtoseconds.unsigned_abs();
            let sign = if femtoseconds < 0 { "-" } else { "" };
            format!(
                "{sign}{}.{:015}",
                magnitude / FEMTOSECONDS_PER_SECOND,
                magnitude % FEMTOSECONDS_PER_SECOND
            )
            .parse()
            .unwrap()
        };
        let per_second = FEMTOSECONDS_PER_SECOND as i128;
        let mut counts = vec![
            0,
            1,
            -1,
            999_999_999_999_999,
            per_second,
            1_462_665_659_999_999_600_000_000,
            ((1 << 53) + 1) * per_second,
            ((1 << 53) + 3) * per_second,
            -((1 << 53) + 1) * per_second,
            i128::MAX,
            i128::MIN + 1,
            i128::MIN,
        ];
        let mut state = 0x6a09_e667_f3bc_c909_u64;
        for _ in 0..50_000 {
            let bits = xorshift(&mut state) % 127 + 1;
            let wide = (u128::from(xorshift(&mut state)) << 64) | u128::from(xorshift(&mut state));
            let count = (wide >> (128 - bits)) as i128;
            counts.push(if xorshift(&mut state).is_multiple_of(2) {
                count
            } else {
                -count
            });
        }
        for count in counts {
            assert_eq!(
                seconds_from_femtoseconds(count).to_bits(),
                decimal(count).to_bits(),
                "{count}"
            );
        }
    }

    #[test]
    fn seconds_from_split_exact_rounds_the_split_once() {
        // The GPS epoch, JD 2444244.5, times 86400.
        const GPS_EPOCH: i64 = 211_182_724_800;
        assert_eq!(
            seconds_from_split_exact(2_444_244.5, 0.0, GPS_EPOCH),
            Some(0.0)
        );
        // On the origin's day only the fraction remains; the J2000-seconds
        // arithmetic cancels it against the day count.
        assert_eq!(
            seconds_from_split_exact(2_444_244.5, 1.0e-20, GPS_EPOCH),
            Some(1.0e-20 * SECONDS_PER_DAY)
        );
        assert_eq!(seconds_from_split_exact(f64::NAN, 0.0, GPS_EPOCH), None);
        assert_eq!(
            seconds_from_split_exact(134_217_728.5, 0.0, GPS_EPOCH),
            None
        );
        assert_eq!(seconds_from_split_exact(1.0e-30, 0.0, GPS_EPOCH), None);
        // A double of seconds split at its civil midnight, the day count as a
        // half-day Julian date and the seconds of the day as a fraction, reads
        // back as that double; the two parts sum to it within the fraction's
        // rounding, far inside half a unit in its last place.
        let mut state = 0xbb67_ae85_84ca_a73b_u64;
        for _ in 0..50_000 {
            let unit = (xorshift(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
            let seconds = if xorshift(&mut state).is_multiple_of(2) {
                2.0e6 + unit * 2.4e11
            } else {
                -2.0e6 - unit * 6.0e10
            };
            let days = (seconds / SECONDS_PER_DAY).floor();
            let fraction = (seconds - days * SECONDS_PER_DAY) / SECONDS_PER_DAY;
            assert_eq!(
                seconds_from_split_exact(2_444_244.5 + days, fraction, GPS_EPOCH).map(f64::to_bits),
                Some(seconds.to_bits()),
                "{seconds:e}"
            );
        }
    }
}
