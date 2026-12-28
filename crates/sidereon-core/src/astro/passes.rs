//! TLE pass prediction over a ground station.
//!
//! Pass predictions use SGP4 and topocentric elevation. The default search
//! samples in terrestrial time at a cadence set by the orbital period.

use crate::astro::constants::units::MICROSECONDS_PER_SECOND_I64;
use crate::astro::constants::{
    earth::{GM_EARTH_KM3_S2, OMEGA_E_DOT_RAD_S},
    time::{MICROSECONDS_PER_DAY_I64, SECONDS_PER_DAY, SECONDS_PER_DAY_I64, TT_MINUS_TAI_S},
};
use crate::astro::events::root::{
    bisect_crossing_by_iterations, bisect_crossing_until, sign_change_bracketed,
};
use crate::astro::events::{
    check_window_order, CrossingDirection, CrossingEvent, EventFinder, EventFinderError,
    ExtremumEvent, ExtremumKind, ScalarEventPredicate,
};
use crate::astro::frames::transforms::{
    geodetic_to_itrs, FrameTransformError, TemeEpochFrames, Ut1Gate,
};
use crate::astro::sgp4::{
    ElementSet, Error as Sgp4Error, JulianDate, OpsMode, Prediction, Satellite,
};
use crate::astro::time::civil::{
    civil_fields_from_j2000_nanos, civil_from_j2000_seconds, civil_from_julian_day_number,
    LeapSecond, StatedEpoch, J2000_JULIAN_DAY_NUMBER,
};
use crate::astro::time::convert::{J2000_UNIX_SECONDS, UNIX_EPOCH_JDN};
use crate::astro::time::exact::ExactSeconds;
use crate::astro::time::scales::{
    julian_day_number, scale_label_to_utc, tai_whole_second_on_utc_axis, TaiOnUtcAxis, TimeScales,
};
use crate::astro::time::{
    whole_and_fraction, Instant, InstantRepr, JulianDateSplit, RtklibEpoch, TimeScale, Validated,
    ValidityMode,
};
use crate::validate;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod events;

const BISECT_ITERATIONS: usize = 20;
const GOLDEN_ITERATIONS: usize = 30;
const GOLDEN_RESPHI: f64 = 0.381_966_011_250_105_1;
const ROBUST_CROSSING_FAST_SAMPLES_PER_FASTEST_REV: f64 = 360.0;
const ROBUST_CROSSING_SLOW_SAMPLES_PER_FASTEST_REV: f64 = 48.0;
const ROBUST_CROSSING_SLOW_ORBIT_SECONDS: f64 = 12.0 * 60.0 * 60.0;
const ROBUST_CROSSING_MASK_DWELL_SAMPLES: f64 = 4.0;
const EVENT_FINDER_COARSE_SAMPLE_LIMIT: i64 = 1_000_000;
/// Most sampling steps of one pass search. A century at one step a minute has
/// `5.3e7`, three years at one step a second `9.5e7`.
const MAX_PASS_SEARCH_STEPS: f64 = 1.0e8;
/// No orbit above the Earth's surface is anywhere faster. At the surface a
/// circular orbit has 17.1 rev/day, and a parabolic one 24.2 at its perigee.
const MAX_ORBITAL_RATE_REV_PER_DAY: f64 = 25.0;

/// UTC instant represented as unix microseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct UtcInstant {
    unix_microseconds: i64,
}

impl UtcInstant {
    /// Construct from unix microseconds.
    pub fn from_unix_microseconds(unix_microseconds: i64) -> Self {
        Self { unix_microseconds }
    }

    /// Construct from UTC calendar fields.
    ///
    /// This type stores a POSIX-like Unix microsecond count, so leap-second
    /// labels cannot be represented distinctly from the following midnight.
    pub fn from_utc(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: i32,
        microsecond: i32,
    ) -> Option<Self> {
        if !(0..=999_999).contains(&microsecond) {
            return None;
        }
        validate::civil_datetime_with_second_policy(
            i64::from(year),
            i64::from(month),
            i64::from(day),
            i64::from(hour),
            i64::from(minute),
            f64::from(second),
            validate::CivilSecondPolicy::Utc,
        )
        .ok()?;
        if second == 60 {
            return None;
        }

        let days = julian_day_number(year, month, day) - UNIX_EPOCH_JDN;
        let seconds_of_day = hour as i64 * 3600 + minute as i64 * 60 + second as i64;
        Some(Self {
            unix_microseconds: days * MICROSECONDS_PER_DAY_I64
                + seconds_of_day * MICROSECONDS_PER_SECOND_I64
                + microsecond as i64,
        })
    }

    /// Unix microseconds.
    pub fn unix_microseconds(self) -> i64 {
        self.unix_microseconds
    }

    pub(crate) fn add_microseconds(self, delta: i64) -> Self {
        Self {
            unix_microseconds: self.unix_microseconds.saturating_add(delta),
        }
    }

    fn diff_microseconds(self, earlier: Self) -> i64 {
        self.unix_microseconds
            .saturating_sub(earlier.unix_microseconds)
    }

    fn diff_seconds(self, earlier: Self) -> i64 {
        self.diff_microseconds(earlier) / MICROSECONDS_PER_SECOND_I64
    }

    fn components(self) -> UtcComponents {
        let seconds = div_floor(self.unix_microseconds, MICROSECONDS_PER_SECOND_I64);
        let microsecond = rem_floor(self.unix_microseconds, MICROSECONDS_PER_SECOND_I64);
        let days = div_floor(seconds, SECONDS_PER_DAY_I64);
        let second_of_day = seconds - days * SECONDS_PER_DAY_I64;
        let (year, month, day) = civil_from_days(days);

        UtcComponents {
            year,
            month,
            day,
            hour: (second_of_day / 3600) as i32,
            minute: ((second_of_day % 3600) / 60) as i32,
            second: (second_of_day % 60) as i32,
            microsecond: microsecond as i32,
        }
    }

    /// Resolve split Julian dates for UT1, TT and TDB at this UTC instant.
    ///
    /// Returns `None` outside UTC calendar years 0 through 9999. Before 1960,
    /// where UTC is undefined and [`TimeScales::from_utc`] refuses the label,
    /// TAI-UTC is the 1.4228180 s that
    /// [`crate::astro::time::scales::find_leap_seconds`] clamps to there. An
    /// instant in the last 0.05 s of 1961-07-31 or the last 0.1 s of
    /// 1968-01-31, labels UTC skipped and [`TimeScales::from_utc`] refuses,
    /// takes that day's TAI-UTC.
    pub fn try_time_scales(self) -> Option<TimeScales> {
        time_scales_from_instant(self)
    }

    pub(crate) fn time_scales_or_error(self) -> Result<TimeScales, FrameTransformError> {
        self.try_time_scales()
            .ok_or(FrameTransformError::InvalidInput {
                field: "datetime",
                reason: "invalid UTC instant",
            })
    }

    /// Resolve split Julian dates for UT1, TT and TDB at this UTC instant.
    ///
    /// # Panics
    ///
    /// Panics outside UTC calendar years 0 through 9999.
    #[deprecated(
        since = "4.1.0",
        note = "use try_time_scales; time_scales panics outside years 0 through 9999"
    )]
    pub fn time_scales(self) -> TimeScales {
        self.try_time_scales()
            .expect("UtcInstant components produce a finite UTC second")
    }

    /// The split Julian date Skyfield 1.54 propagates SGP4 at for this
    /// instant, bit for bit: `ts.from_datetime` builds the TAI seconds from
    /// the UTC midnight, TAI - UTC at that midnight and the clock fields
    /// (`Timescale._utc`, with the second `dt.second + dt.microsecond / 1e6`),
    /// and `EarthSatellite._position_and_velocity_TEME_km` calls
    /// `sgp4(t.whole, t.tai_fraction - leap / 86400)`. `t.whole` is a noon
    /// boundary, and the fraction can be negative when TAI has passed noon and
    /// UTC has not. Skyfield takes TAI - UTC as 10 s before 1972-07-01.
    pub(crate) fn sgp4_julian_date(self) -> JulianDate {
        let (whole, tai_fraction, leap) = self.event_tai();
        JulianDate(whole, tai_fraction - leap / SECONDS_PER_DAY)
    }

    pub(crate) fn event_tt(self) -> f64 {
        let (whole, tai_fraction, _) = self.event_tai();
        whole + (tai_fraction + TT_MINUS_TAI_S / SECONDS_PER_DAY)
    }

    fn event_tai(self) -> (f64, f64, f64) {
        let c = self.components();
        let second = c.second as f64 + c.microsecond as f64 / 1_000_000.0;
        event_tai_from_civil(c.year, c.month, c.day, c.hour, c.minute, second)
    }
}

fn event_tai_from_civil(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: f64,
) -> (f64, f64, f64) {
    let jdn = julian_day_number(year, month, day);
    let leap = skyfield_tai_minus_utc(jdn);
    let mut seconds = (jdn as f64 - 0.5) * SECONDS_PER_DAY + leap;
    let more = hour as f64 * 3600.0 + minute as f64 * 60.0 + second;
    let (more_whole, more_fraction) = python_divmod(more, 1.0);
    seconds += more_whole;
    let (whole, day_seconds) = python_divmod(seconds, SECONDS_PER_DAY);
    let tai_fraction = (day_seconds + more_fraction) / SECONDS_PER_DAY;
    (whole, tai_fraction, leap)
}

/// Skyfield 1.54's `EarthSatellite.find_events` sampling interval.
pub(crate) fn event_step_days(satellite: &Satellite) -> f64 {
    0.05 / mean_motion_rev_per_day(satellite).max(1.0)
}

const UNIX_J2000_US: i128 = J2000_UNIX_SECONDS as i128 * 1_000_000;

pub(crate) fn utc_instant_to_exact_instant(utc: UtcInstant) -> Instant {
    Instant::from_nanos(
        TimeScale::Utc,
        (i128::from(utc.unix_microseconds()) - UNIX_J2000_US) * 1_000,
    )
}

/// The nearest microsecond. `None` for a `:60` label: the count gives it the
/// number of a second beside it.
fn instant_to_utc_instant(instant: Instant) -> Option<UtcInstant> {
    if instant.leap_second().is_some() {
        return None;
    }
    if let (TimeScale::Utc, InstantRepr::Nanos(nanos)) = (instant.scale, instant.repr) {
        let rem = nanos.rem_euclid(1_000);
        let mut us = nanos.div_euclid(1_000);
        if rem >= 500 {
            us = us.checked_add(1)?;
        }
        let unix_us = i64::try_from(us.checked_add(UNIX_J2000_US)?).ok()?;
        return Some(UtcInstant::from_unix_microseconds(unix_us));
    }
    EventTime::from_instant(instant)?.try_utc()
}

#[derive(Clone, Copy)]
pub(crate) struct EventTime {
    pub(crate) whole: f64,
    pub(crate) fraction: f64,
}

impl EventTime {
    pub(crate) fn new(tt: f64) -> Self {
        let whole = tt.floor();
        Self {
            whole,
            fraction: tt - whole,
        }
    }

    fn from_normalized_tt(whole: f64, tt_fraction: f64) -> Self {
        if tt_fraction >= 1.0 {
            Self {
                whole: whole + 1.0,
                fraction: tt_fraction - 1.0,
            }
        } else if tt_fraction < 0.0 {
            Self {
                whole: whole - 1.0,
                fraction: tt_fraction + 1.0,
            }
        } else {
            Self {
                whole,
                fraction: tt_fraction,
            }
        }
    }

    pub(crate) fn to_tt_instant(self) -> Instant {
        Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit {
                jd_whole: self.whole,
                fraction: self.fraction,
            },
        )
    }

    fn from_leap_second(label: LeapSecond) -> Self {
        let (whole, tai_fraction, _) =
            event_tai_from_civil(label.year, label.month, label.day, 23, 59, label.second);
        Self::from_normalized_tt(whole, tai_fraction + TT_MINUS_TAI_S / SECONDS_PER_DAY)
    }

    pub(crate) fn from_instant(instant: Instant) -> Option<Self> {
        const NANOS_PER_DAY: i128 = SECONDS_PER_DAY_I64 as i128 * 1_000_000_000;
        const J2000_JDN_I128: i128 = J2000_JULIAN_DAY_NUMBER as i128;
        const TT_MINUS_TAI_NS: i128 = 32_184_000_000;
        const TT_MINUS_GPST_NS: i128 = 51_184_000_000;
        const TT_MINUS_BDT_NS: i128 = 65_184_000_000;
        const GLONASST_MINUS_UTC_NS: i128 = 3 * 3_600 * 1_000_000_000;

        let tt_from_nanos = |tt_nanos: i128| -> Option<Self> {
            let days = tt_nanos.div_euclid(NANOS_PER_DAY);
            let rem = tt_nanos.rem_euclid(NANOS_PER_DAY);
            let whole = (J2000_JDN_I128.checked_add(days)?) as f64;
            let fraction = rem as f64 / NANOS_PER_DAY as f64;
            (whole.is_finite() && fraction.is_finite()).then_some(Self { whole, fraction })
        };

        let check_split = |split: JulianDateSplit| -> Option<JulianDateSplit> {
            (split.jd_whole.is_finite()
                && split.fraction.is_finite()
                && (-1.0..=1.0).contains(&split.fraction)
                && (split.jd_whole * SECONDS_PER_DAY).is_finite())
            .then_some(split)
        };

        let reconcile_tt = |jd_whole: f64, fraction: f64| -> Self {
            if jd_whole.fract() == 0.0 && (0.0..1.0).contains(&fraction) {
                Self {
                    whole: jd_whole,
                    fraction,
                }
            } else {
                let (whole, rem) = python_divmod(jd_whole, 1.0);
                let (carry, frac) = python_divmod(rem + fraction, 1.0);
                Self {
                    whole: whole + carry,
                    fraction: frac,
                }
            }
        };

        match (instant.scale, instant.stated()) {
            (_, StatedEpoch::LeapSecond(label)) => Some(Self::from_leap_second(label)),
            (TimeScale::Tt, StatedEpoch::Split(split)) => {
                let split = check_split(split)?;
                Some(reconcile_tt(split.jd_whole, split.fraction))
            }
            (TimeScale::Tt, StatedEpoch::Nanos(nanos)) => tt_from_nanos(nanos),
            (TimeScale::Utc, StatedEpoch::Split(split)) => {
                let split = check_split(split)?;
                let ev = Self::from_utc_jd(JulianDate(split.jd_whole, split.fraction));
                (ev.whole.is_finite() && ev.fraction.is_finite()).then_some(ev)
            }
            (TimeScale::Utc, StatedEpoch::Nanos(nanos)) => {
                let (year, month, day, hour, minute, second) =
                    civil_fields_from_j2000_nanos(nanos)?;
                let (whole, tai_fraction, _) =
                    event_tai_from_civil(year, month, day, hour, minute, second);
                Some(Self::from_normalized_tt(
                    whole,
                    tai_fraction + TT_MINUS_TAI_S / SECONDS_PER_DAY,
                ))
            }
            (TimeScale::Glonasst, StatedEpoch::Split(split)) => {
                let split = check_split(split)?;
                let ev = Self::from_utc_jd(JulianDate(split.jd_whole, split.fraction - 0.125));
                (ev.whole.is_finite() && ev.fraction.is_finite()).then_some(ev)
            }
            (TimeScale::Glonasst, StatedEpoch::Nanos(nanos)) => {
                let utc_nanos = nanos.checked_sub(GLONASST_MINUS_UTC_NS)?;
                let (year, month, day, hour, minute, second) =
                    civil_fields_from_j2000_nanos(utc_nanos)?;
                let (whole, tai_fraction, _) =
                    event_tai_from_civil(year, month, day, hour, minute, second);
                Some(Self::from_normalized_tt(
                    whole,
                    tai_fraction + TT_MINUS_TAI_S / SECONDS_PER_DAY,
                ))
            }
            (
                scale @ (TimeScale::Tai
                | TimeScale::Gpst
                | TimeScale::Gst
                | TimeScale::Qzsst
                | TimeScale::Bdt),
                StatedEpoch::Nanos(nanos),
            ) => {
                let offset_ns = match scale {
                    TimeScale::Tai => TT_MINUS_TAI_NS,
                    TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => TT_MINUS_GPST_NS,
                    TimeScale::Bdt => TT_MINUS_BDT_NS,
                    _ => unreachable!(),
                };
                tt_from_nanos(nanos.checked_add(offset_ns)?)
            }
            (
                scale @ (TimeScale::Tai
                | TimeScale::Gpst
                | TimeScale::Gst
                | TimeScale::Qzsst
                | TimeScale::Bdt),
                StatedEpoch::Split(split),
            ) => {
                let split = check_split(split)?;
                let offset_s = match scale {
                    TimeScale::Tai => TT_MINUS_TAI_S,
                    TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => 19.0 + TT_MINUS_TAI_S,
                    TimeScale::Bdt => 33.0 + TT_MINUS_TAI_S,
                    _ => unreachable!(),
                };
                let base = reconcile_tt(split.jd_whole, split.fraction);
                Some(Self::from_normalized_tt(
                    base.whole,
                    base.fraction + offset_s / SECONDS_PER_DAY,
                ))
            }
            (scale @ (TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb), repr) => {
                let (year, month, day, hour, minute, second) = match repr {
                    StatedEpoch::LeapSecond(_) => return None,
                    StatedEpoch::Nanos(nanos) => civil_fields_from_j2000_nanos(nanos)?,
                    StatedEpoch::Split(split) => {
                        let _ = check_split(split)?;
                        split_jd_to_civil_fields(instant)?
                    }
                };
                let ts =
                    TimeScales::from_scale(scale, year, month, day, hour, minute, second).ok()?;
                Some(Self {
                    whole: ts.jd_whole,
                    fraction: ts.tt_fraction,
                })
            }
        }
    }

    pub(crate) fn utc_rtklib_epoch(self) -> Option<RtklibEpoch> {
        // Only canonical integer-day Skyfield TT splits reach this helper.
        if !(self.whole.is_finite()
            && self.fraction.is_finite()
            && (-1.07e14..=1.07e14).contains(&self.whole))
        {
            return None;
        }
        let (tai_second_of_day, mut fraction) =
            python_divmod(self.tai_fraction() * SECONDS_PER_DAY, 1.0);
        if !(tai_second_of_day.is_finite() && fraction.is_finite()) {
            return None;
        }
        let tai_j2000_s = (self.whole as i128 - i128::from(J2000_JULIAN_DAY_NUMBER))
            * i128::from(SECONDS_PER_DAY_I64)
            + tai_second_of_day as i128;
        let TaiOnUtcAxis::Utc(mut utc_j2000_s) = tai_whole_second_on_utc_axis(tai_j2000_s) else {
            return None;
        };
        if fraction >= 1.0 {
            fraction = 0.0;
            utc_j2000_s = utc_j2000_s.checked_add(1)?;
        }
        let whole_j2000_s = i64::try_from(utc_j2000_s).ok()?;
        RtklibEpoch::new(whole_j2000_s, fraction)
    }

    /// Skyfield's `Timescale._utc_jd`. Keep the fractional second separate
    /// while looking up TAI - UTC and splitting the TAI day.
    pub(crate) fn from_utc_jd(jd: JulianDate) -> Self {
        let (integral, remainder) = python_divmod(jd.1 * SECONDS_PER_DAY, 1.0);
        let seconds = jd.0 * SECONDS_PER_DAY + integral;
        let (day, clock) = python_divmod(seconds + SECONDS_PER_DAY / 2.0, SECONDS_PER_DAY);
        let mut leap = skyfield_tai_minus_utc(day as i64);
        // The UTC table interpolates over the last second before a leap.
        if clock > SECONDS_PER_DAY - 1.0 {
            let next = skyfield_tai_minus_utc((day + 1.0) as i64);
            leap += (next - leap) * (clock - (SECONDS_PER_DAY - 1.0));
        }
        let (whole, day_seconds) = python_divmod(seconds + leap, SECONDS_PER_DAY);
        Self {
            whole,
            fraction: (day_seconds + remainder) / SECONDS_PER_DAY
                + TT_MINUS_TAI_S / SECONDS_PER_DAY,
        }
    }

    pub(crate) fn days_since(self, other: Self) -> f64 {
        self.whole - other.whole + (self.fraction - other.fraction)
    }

    fn tai_fraction(self) -> f64 {
        self.fraction - TT_MINUS_TAI_S / SECONDS_PER_DAY
    }

    fn tai_seconds(self) -> (i64, f64) {
        let (tai_second, fraction) = python_divmod(self.tai_fraction() * SECONDS_PER_DAY, 1.0);
        // A split JD can extend beyond i64 seconds. The leap table holds
        // its endpoint values there.
        let tai_second = (self.whole - UNIX_EPOCH_JDN as f64) * SECONDS_PER_DAY
            + SECONDS_PER_DAY / 2.0
            + tai_second;
        (tai_second as i64, fraction)
    }

    fn leap_offset(tai_second: i64) -> f64 {
        let jdn = UNIX_EPOCH_JDN + tai_second.div_euclid(SECONDS_PER_DAY_I64);
        let leap_today = skyfield_tai_minus_utc(jdn);
        let second_of_day = tai_second.rem_euclid(SECONDS_PER_DAY_I64);
        if second_of_day >= leap_today as i64 {
            return leap_today;
        }
        let leap_yesterday = skyfield_tai_minus_utc(jdn - 1);
        if leap_yesterday < leap_today && second_of_day == leap_today as i64 - 1 {
            return leap_today - 0.5;
        }
        leap_yesterday
    }

    pub(crate) fn try_utc(self) -> Option<UtcInstant> {
        if !(self.whole.is_finite() && self.fraction.is_finite()) {
            return None;
        }
        let (tai_second_of_day, fraction) =
            python_divmod(self.tai_fraction() * SECONDS_PER_DAY, 1.0);
        let tai_second_f = (self.whole - UNIX_EPOCH_JDN as f64) * SECONDS_PER_DAY
            + SECONDS_PER_DAY / 2.0
            + tai_second_of_day;
        // UtcInstant stores i64 Unix microseconds (|utc_s| <= ~9.223e12 s).
        // Reject before f64-to-i64 conversion so out-of-range epochs never
        // saturate or overflow.
        if !(-9_223_372_037_000.0..=9_223_372_037_000.0).contains(&tai_second_f) {
            return None;
        }
        let tai_second = tai_second_f as i64;
        let (carry, fraction) = python_divmod(fraction + 0.5e-6, 1.0);
        let tai_second = tai_second.checked_add(carry as i64)?;
        let offset = Self::leap_offset(tai_second);
        let leap_second = i64::from(offset.fract() != 0.0);
        let utc = tai_second
            .checked_sub(offset as i64)?
            .checked_sub(leap_second)?;
        let clock_second = utc.rem_euclid(60) + leap_second;
        let microseconds = ((clock_second as f64 + fraction) * MICROSECONDS_PER_SECOND_I64 as f64)
            as i64
            - clock_second * MICROSECONDS_PER_SECOND_I64;
        let unix_us = i128::from(utc)
            .checked_mul(i128::from(MICROSECONDS_PER_SECOND_I64))?
            .checked_add(i128::from(microseconds))?;
        let unix_us = i64::try_from(unix_us).ok()?;
        Some(UtcInstant::from_unix_microseconds(unix_us))
    }

    pub(crate) fn utc(self) -> UtcInstant {
        let (tai_second, fraction) = self.tai_seconds();
        let (carry, fraction) = python_divmod(fraction + 0.5e-6, 1.0);
        let tai_second = tai_second + carry as i64;
        let offset = Self::leap_offset(tai_second);
        let leap_second = i64::from(offset.fract() != 0.0);
        let utc = tai_second - offset as i64 - leap_second;
        let clock_second = utc.rem_euclid(60) + leap_second;
        let microseconds = ((clock_second as f64 + fraction) * MICROSECONDS_PER_SECOND_I64 as f64)
            as i64
            - clock_second * MICROSECONDS_PER_SECOND_I64;
        UtcInstant::from_unix_microseconds(utc * MICROSECONDS_PER_SECOND_I64 + microseconds)
    }

    pub(crate) fn sgp4_julian_date(self) -> JulianDate {
        let leap = Self::leap_offset(self.tai_seconds().0);
        JulianDate(self.whole, self.tai_fraction() - leap / SECONDS_PER_DAY)
    }
}

/// Python's float `divmod(x, y)` (CPython `float_divmod`) for finite `x` and
/// positive `y`: the remainder from C `fmod` moved into `[0, y)`, and the
/// quotient `(x - fmod) / y` adjusted to match and rounded to a whole number.
fn python_divmod(x: f64, y: f64) -> (f64, f64) {
    let mut remainder = x % y;
    let mut quotient = (x - remainder) / y;
    if remainder < 0.0 {
        remainder += y;
        quotient -= 1.0;
    } else if remainder == 0.0 {
        remainder = 0.0;
    }
    let floor = quotient.floor();
    let quotient = if quotient - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    };
    (quotient, remainder)
}

/// TAI - UTC at the UTC midnight of Julian day number `jdn` as Skyfield's
/// built-in table gives it: the IERS integer table from 1972-07-01, and 10 s
/// before (Skyfield clamps its table rather than apply the pre-1972 rates).
fn skyfield_tai_minus_utc(jdn: i64) -> f64 {
    const FIRST_LEAP_JDN: i64 = 2_441_500; // 1972-07-01
    if jdn < FIRST_LEAP_JDN {
        return 10.0;
    }
    crate::astro::time::scales::find_leap_seconds(jdn as f64 - 0.5)
}

#[derive(Debug, Clone, Copy)]
struct UtcComponents {
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    minute: i32,
    second: i32,
    microsecond: i32,
}

/// Ground-station geodetic coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundStation {
    /// Geodetic latitude in degrees, passed to the WGS84 geodetic and
    /// topocentric transforms. Pass and look-angle entry points require a
    /// finite value in `[-90, 90]`.
    pub latitude_deg: f64,
    /// Geodetic longitude in degrees, passed to the WGS84 geodetic and
    /// topocentric transforms. Pass and look-angle entry points require a
    /// finite value in `[-180, 180]`.
    pub longitude_deg: f64,
    /// Station height above the reference ellipsoid in meters. The geometry
    /// code requires it to be finite and converts it to kilometers before
    /// constructing the geodetic station.
    pub altitude_m: f64,
}

/// Pass-prediction options.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PassPredictionOptions {
    /// Elevation threshold in degrees applied after each horizon-bounded pass's
    /// maximum elevation is found. The value must be finite and in `[-90, 90]`.
    pub min_elevation_deg: f64,
    /// Coarse-scan interval in seconds. Zero, the default, samples at an
    /// interval derived from the orbital period, at most 4320 s, and refines
    /// events to 0.5 s. A positive value is the interval between samples in
    /// a fixed-step elevation scan; if the interval does not land on
    /// `end_time`, the scan adds an explicit sample at that endpoint.
    /// Negative values are rejected.
    pub step_seconds: i64,
}

impl Default for PassPredictionOptions {
    fn default() -> Self {
        Self {
            min_elevation_deg: 0.0,
            step_seconds: 0,
        }
    }
}

/// Predicted visible pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictedPass {
    /// UTC instant used as the pass rise: the refined rising horizon crossing,
    /// or `start_time` when the first sample is already above the horizon.
    pub rise: UtcInstant,
    /// UTC instant of the refined falling horizon crossing that closes the
    /// emitted pass within the requested window.
    pub set: UtcInstant,
    /// Peak elevation in degrees.
    pub max_elevation_deg: f64,
    /// UTC instant selected for the highest elevation between rise and set.
    pub max_elevation_time: UtcInstant,
}

/// Error while planning a TLE-backed pass arc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PassError {
    #[error("invalid pass input {field}: {reason}")]
    /// A pass or visibility entry point rejected an input before producing its
    /// result; [`Self::InvalidInput::field`] and [`Self::InvalidInput::reason`]
    /// identify the rejected value and validation outcome.
    InvalidInput {
        /// Stable label for the rejected value, such as `step_seconds` or
        /// `ground_station.latitude_deg`.
        field: &'static str,
        /// Short validation diagnostic, such as `not finite`, `not positive`,
        /// or `out of range`.
        reason: &'static str,
    },
    #[error("pass search reads UT1 outside the table: {0}")]
    /// The search evaluates an instant outside the UT1 table under
    /// [`ValidityMode::Strict`].
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

/// The field [`PassError::InvalidInput`] names for elements SGP4 refuses with an
/// error code.
const ELEMENTS_FIELD: &str = "elements";

impl PassError {
    /// The SGP4 error code (1 to 6, see [`Sgp4Error::Sgp4`]) with which SGP4 refused
    /// the elements, such as 6 for a satellite that has decayed. `None` for every
    /// other error, an element outside the range of the model included:
    /// [`Self::InvalidInput::field`] names that element.
    pub fn sgp4_code(&self) -> Option<i32> {
        let Self::InvalidInput {
            field: ELEMENTS_FIELD,
            reason,
        } = self
        else {
            return None;
        };
        (1..)
            .zip(SGP4_CODE_REASONS)
            .find_map(|(code, text)| (text == *reason).then_some(code))
    }
}

/// Topocentric look angle from a ground station to a TLE satellite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookAngle {
    /// Topocentric azimuth in `[0, 360)`, degrees.
    ///
    /// At (and arbitrarily near) the station zenith the azimuth is geometrically
    /// undefined; it is defined here to be exactly `0.0` once the horizontal
    /// line-of-sight projection falls below
    /// [`crate::constants::AZIMUTH_ZENITH_EPS`], rather than returning rounding
    /// noise or erroring.
    pub azimuth_deg: f64,
    /// Topocentric elevation in degrees produced by the GCRS-to-topocentric
    /// transform and checked for finiteness before it is returned.
    pub elevation_deg: f64,
    /// Topocentric line-of-sight distance in kilometers produced by the
    /// GCRS-to-topocentric transform and checked for finiteness before return.
    pub range_km: f64,
}

/// One member of a TLE-backed constellation.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstellationMember {
    /// Identifier copied into [`VisibleSatellite::catalog_number`] when this
    /// member is emitted by [`visible_from_constellation`].
    pub catalog_number: String,
    /// Element set passed to SGP4 initialization with [`OpsMode::Improved`],
    /// as Skyfield's `EarthSatellite` initializes it; a member whose
    /// initialization fails is an error of the visibility search.
    pub elements: ElementSet,
}

/// One satellite visible from a ground station at an instant.
#[derive(Debug, Clone, PartialEq)]
pub struct VisibleSatellite {
    /// Identifier copied from the constellation member or the parallel `ids`
    /// entry that supplied this result.
    pub catalog_number: String,
    /// Topocentric azimuth in degrees copied from the successful look-angle
    /// calculation.
    pub azimuth_deg: f64,
    /// Topocentric elevation in degrees copied from the successful look-angle
    /// calculation; only values at or above the requested threshold are kept.
    pub elevation_deg: f64,
    /// Topocentric line-of-sight distance in kilometers copied from the
    /// successful look-angle calculation.
    pub range_km: f64,
    /// Propagated satellite position in the TEME frame, in kilometers, copied
    /// from [`Prediction::position`].
    pub position_km: [f64; 3],
}

/// Error while computing a TLE look angle.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LookAngleError {
    #[error("invalid look-angle input {field}: {reason}")]
    /// A look-angle or ground-track entry point rejected a station, datetime,
    /// or computed look value; the fields carry its stable diagnostic.
    InvalidInput {
        /// Stable label for the rejected input or computed output, such as
        /// `datetime` or `ground_station.latitude_deg`.
        field: &'static str,
        /// Short validation diagnostic, such as `not finite` or
        /// `invalid UTC instant`.
        reason: &'static str,
    },
    #[error("SGP4 initialization failed: {0}")]
    /// SGP4 could not initialize the element set supplied to [`look_angle`].
    Init(crate::astro::sgp4::Error),
    #[error("SGP4 propagation failed: {0}")]
    /// SGP4 could not propagate the requested epoch; arc operations stop at
    /// the first propagation failure.
    Propagate(crate::astro::sgp4::Error),
    #[error("look-angle frame transform failed: {0}")]
    /// A frame conversion failed while deriving a look angle or ground-track
    /// point from the propagated state.
    FrameTransform(#[from] FrameTransformError),
}

/// Propagate a pre-parsed SGP4 element set and compute its topocentric look angle.
///
/// Refuses an instant outside the UT1 table; see [`look_angle_with_validity`].
pub fn look_angle(
    elements: &ElementSet,
    ground_station: GroundStation,
    datetime: UtcInstant,
) -> Result<LookAngle, LookAngleError> {
    look_angle_with_validity(elements, ground_station, datetime, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`look_angle`] under an explicit UT1 [`ValidityMode`].
///
/// [`ValidityMode::Strict`] refuses an instant outside the UT1 table with
/// [`FrameTransformError::Ut1OutsideCoverage`];
/// [`ValidityMode::Permissive`] evaluates it with the long-term UT1 and
/// reports the departure in [`Validated::degraded`].
pub fn look_angle_with_validity(
    elements: &ElementSet,
    ground_station: GroundStation,
    datetime: UtcInstant,
    mode: ValidityMode,
) -> Result<Validated<LookAngle>, LookAngleError> {
    validate_ground_station(ground_station).map_err(map_look_angle_input)?;
    let gate = Ut1Gate::new(mode);
    let ts = time_scales_for_look_angle(datetime, &gate)?;
    let satellite = Satellite::from_elements_with_opsmode(elements, OpsMode::Improved)
        .map_err(LookAngleError::Init)?;
    let pred = satellite
        .propagate_jd_checked_decay(datetime.sgp4_julian_date())
        .map_err(LookAngleError::Propagate)?;
    let look = look_angle_from_teme_prediction(&pred, &ts, ground_station)?;
    Ok(gate.finish(look)?)
}

/// Propagate a pre-parsed SGP4 element set and compute its topocentric look
/// angle at a full-precision [`Instant`].
///
/// Unlike [`look_angle`], which takes a microsecond [`UtcInstant`], this entry
/// point accepts a split-Julian-date or nanosecond [`Instant`] (such as an
/// event time returned by [`find_exact_passes`]) without truncating to whole
/// microseconds. Refuses an instant outside the UT1 table; see
/// [`look_angle_at_instant_with_validity`].
pub fn look_angle_at_instant(
    elements: &ElementSet,
    ground_station: GroundStation,
    instant: Instant,
) -> Result<LookAngle, LookAngleError> {
    look_angle_at_instant_with_validity(elements, ground_station, instant, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`look_angle_at_instant`] under an explicit UT1 [`ValidityMode`].
///
/// [`ValidityMode::Strict`] refuses an instant outside the UT1 table with
/// [`FrameTransformError::Ut1OutsideCoverage`];
/// [`ValidityMode::Permissive`] evaluates it with the long-term UT1 and
/// reports the departure in [`Validated::degraded`].
pub fn look_angle_at_instant_with_validity(
    elements: &ElementSet,
    ground_station: GroundStation,
    instant: Instant,
    mode: ValidityMode,
) -> Result<Validated<LookAngle>, LookAngleError> {
    validate_ground_station(ground_station).map_err(map_look_angle_input)?;
    let gate = Ut1Gate::new(mode);
    let (jd, frames) = look_epoch_for_instant(instant, &gate)?;
    let satellite = Satellite::from_elements_with_opsmode(elements, OpsMode::Improved)
        .map_err(LookAngleError::Init)?;
    let pred = satellite
        .propagate_jd_checked_decay(jd)
        .map_err(LookAngleError::Propagate)?;
    let look = look_with_frames(&pred, &frames, ground_station)?;
    Ok(gate.finish(look)?)
}

/// Propagate one already-initialized SGP4 satellite to TEME position/velocity at
/// each UTC instant.
///
/// The satellite (its `satrec`) is built once by the caller, so this steps the
/// pure propagation kernel over the epoch grid without re-running `sgp4init` per
/// epoch. Each [`Prediction`] is TEME position (km) and velocity (km/s), bit-for-bit
/// identical to calling [`Satellite::propagate_jd`] at
/// [`JulianDate::from_unix_microseconds`] of the same instant, Skyfield's split
/// for it. The first propagation error aborts the arc.
pub fn propagate_teme_arc(
    satellite: &Satellite,
    datetimes: &[UtcInstant],
) -> Result<Vec<Prediction>, Sgp4Error> {
    datetimes
        .iter()
        .map(|&datetime| satellite.propagate_jd(datetime.sgp4_julian_date()))
        .collect()
}

/// Topocentric look angle from a ground station to one already-initialized SGP4
/// satellite at each UTC instant.
///
/// The satellite is built once by the caller; this steps it over the epoch grid
/// and runs the same TEME-to-topocentric path as [`look_angle`], so each
/// [`LookAngle`] is bit-for-bit identical to a per-epoch [`look_angle`] call. The
/// first propagation error aborts the arc.
pub fn look_angle_arc(
    satellite: &Satellite,
    ground_station: GroundStation,
    datetimes: &[UtcInstant],
) -> Result<Vec<LookAngle>, LookAngleError> {
    look_angle_arc_with_validity(satellite, ground_station, datetimes, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`look_angle_arc`] under an explicit UT1 [`ValidityMode`]: Strict refuses
/// the arc if any instant lies outside the UT1 table; Permissive evaluates
/// every instant and reports the first departure in [`Validated::degraded`].
pub fn look_angle_arc_with_validity(
    satellite: &Satellite,
    ground_station: GroundStation,
    datetimes: &[UtcInstant],
    mode: ValidityMode,
) -> Result<Validated<Vec<LookAngle>>, LookAngleError> {
    validate_ground_station(ground_station).map_err(map_look_angle_input)?;
    let gate = Ut1Gate::new(mode);
    let looks = datetimes
        .iter()
        .map(|&datetime| {
            let ts = time_scales_for_look_angle(datetime, &gate)?;
            let pred = satellite
                .propagate_jd_checked_decay(datetime.sgp4_julian_date())
                .map_err(LookAngleError::Propagate)?;
            look_angle_from_teme_prediction(&pred, &ts, ground_station)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(gate.finish(looks)?)
}

/// Topocentric look angle from a ground station to one already-initialized SGP4
/// satellite at each full-precision [`Instant`].
///
/// Use this with event times from [`find_exact_passes_for_satellite`] (or any
/// split-Julian-date [`Instant`]) to evaluate topocentric azimuth, elevation
/// and range without truncating event times to whole microseconds. Each
/// [`LookAngle`] matches a per-epoch [`look_angle_at_instant`] call bit for
/// bit. The first propagation or validation failure aborts the arc.
pub fn look_angle_arc_at_instants(
    satellite: &Satellite,
    ground_station: GroundStation,
    instants: &[Instant],
) -> Result<Vec<LookAngle>, LookAngleError> {
    look_angle_arc_at_instants_with_validity(
        satellite,
        ground_station,
        instants,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`look_angle_arc_at_instants`] under an explicit UT1 [`ValidityMode`].
pub fn look_angle_arc_at_instants_with_validity(
    satellite: &Satellite,
    ground_station: GroundStation,
    instants: &[Instant],
    mode: ValidityMode,
) -> Result<Validated<Vec<LookAngle>>, LookAngleError> {
    validate_ground_station(ground_station).map_err(map_look_angle_input)?;
    let gate = Ut1Gate::new(mode);
    let looks = instants
        .iter()
        .map(|&instant| {
            let (jd, frames) = look_epoch_for_instant(instant, &gate)?;
            let pred = satellite
                .propagate_jd_checked_decay(jd)
                .map_err(LookAngleError::Propagate)?;
            look_with_frames(&pred, &frames, ground_station)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(gate.finish(looks)?)
}

/// Propagate many already-initialized SGP4 satellites over a shared epoch grid,
/// serially.
///
/// Element `i` of the result is the TEME arc for `satellites[i]` over
/// `datetimes`, exactly as [`propagate_teme_arc`] would produce it on its own
/// (the first propagation error in a satellite's arc becomes that element's
/// `Err`). This is the single-threaded reference the parallel
/// [`propagate_teme_batch_parallel`] is proven bit-identical against.
/// When `parallel` is disabled, the parallel entry point is equivalent to this
/// serial iterator.
pub fn propagate_teme_batch_serial(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
) -> Vec<Result<Vec<Prediction>, Sgp4Error>> {
    satellites
        .iter()
        .map(|satellite| propagate_teme_arc(satellite, datetimes))
        .collect()
}

/// Propagate many already-initialized SGP4 satellites over a shared epoch grid,
/// fanning the independent per-satellite arcs across a rayon thread pool.
///
/// Each satellite's arc is computed by the same serial [`propagate_teme_arc`]
/// kernel and the indexed parallel collect preserves input order, so element `i`
/// is byte-for-byte identical to element `i` of
/// [`propagate_teme_batch_serial`]: no reduction, no cross-satellite state, and
/// no reordering inside a single SGP4 propagation. The work is embarrassingly
/// parallel (satellites are independent), so throughput scales with cores while
/// every value stays bit-exact.
pub fn propagate_teme_batch_parallel(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
) -> Vec<Result<Vec<Prediction>, Sgp4Error>> {
    #[cfg(feature = "parallel")]
    let satellites = satellites.par_iter();
    #[cfg(not(feature = "parallel"))]
    let satellites = satellites.iter();
    satellites
        .map(|satellite| propagate_teme_arc(satellite, datetimes))
        .collect()
}

/// Topocentric look angles for many already-initialized SGP4 satellites over a
/// shared epoch grid, serially.
///
/// Element `i` is the look-angle arc for `satellites[i]` from `ground_station`,
/// exactly as [`look_angle_arc`] would produce it. The serial reference for
/// [`look_angle_batch_parallel`].
/// When `parallel` is disabled, the parallel entry point is equivalent to this
/// serial iterator.
pub fn look_angle_batch_serial(
    satellites: &[Satellite],
    ground_station: GroundStation,
    datetimes: &[UtcInstant],
) -> Vec<Result<Vec<LookAngle>, LookAngleError>> {
    look_angle_batch_serial_with_validity(
        satellites,
        ground_station,
        datetimes,
        ValidityMode::Strict,
    )
    .into_iter()
    .map(|result| result.map(|value| value.value))
    .collect()
}

/// [`look_angle_batch_serial`] under an explicit UT1 [`ValidityMode`]; each
/// element is [`look_angle_arc_with_validity`] for one satellite.
pub fn look_angle_batch_serial_with_validity(
    satellites: &[Satellite],
    ground_station: GroundStation,
    datetimes: &[UtcInstant],
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<LookAngle>>, LookAngleError>> {
    if let Err(error) = validate_ground_station(ground_station).map_err(map_look_angle_input) {
        return vec![Err(error); satellites.len()];
    }
    frame_grid(satellites, datetimes, mode, false, |frames, prediction| {
        look_with_frames(prediction, frames, ground_station)
    })
}

/// Topocentric look angles for many already-initialized SGP4 satellites over a
/// shared epoch grid, fanned across a rayon thread pool.
///
/// Satellites share the frame matrices for each chunk of epochs. Result order
/// and values match [`look_angle_batch_serial`].
pub fn look_angle_batch_parallel(
    satellites: &[Satellite],
    ground_station: GroundStation,
    datetimes: &[UtcInstant],
) -> Vec<Result<Vec<LookAngle>, LookAngleError>> {
    look_angle_batch_parallel_with_validity(
        satellites,
        ground_station,
        datetimes,
        ValidityMode::Strict,
    )
    .into_iter()
    .map(|result| result.map(|value| value.value))
    .collect()
}

/// [`look_angle_batch_parallel`] under an explicit UT1 [`ValidityMode`]; each
/// element is [`look_angle_arc_with_validity`] for one satellite.
pub fn look_angle_batch_parallel_with_validity(
    satellites: &[Satellite],
    ground_station: GroundStation,
    datetimes: &[UtcInstant],
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<LookAngle>>, LookAngleError>> {
    if let Err(error) = validate_ground_station(ground_station).map_err(map_look_angle_input) {
        return vec![Err(error); satellites.len()];
    }
    frame_grid(satellites, datetimes, mode, true, |frames, prediction| {
        look_with_frames(prediction, frames, ground_station)
    })
}

/// Topocentric look angles for many already-initialized SGP4 satellites over a
/// shared grid of full-precision [`Instant`]s, serially.
///
/// Element `i` is the look-angle arc for `satellites[i]` from `ground_station`,
/// matching [`look_angle_arc_at_instants`] bit for bit. When `parallel` is
/// disabled, [`look_angle_batch_at_instants_parallel`] executes this same
/// serial path.
pub fn look_angle_batch_at_instants_serial(
    satellites: &[Satellite],
    ground_station: GroundStation,
    instants: &[Instant],
) -> Vec<Result<Vec<LookAngle>, LookAngleError>> {
    look_angle_batch_at_instants_serial_with_validity(
        satellites,
        ground_station,
        instants,
        ValidityMode::Strict,
    )
    .into_iter()
    .map(|result| result.map(|value| value.value))
    .collect()
}

/// [`look_angle_batch_at_instants_serial`] under an explicit UT1
/// [`ValidityMode`]; each element matches
/// [`look_angle_arc_at_instants_with_validity`].
pub fn look_angle_batch_at_instants_serial_with_validity(
    satellites: &[Satellite],
    ground_station: GroundStation,
    instants: &[Instant],
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<LookAngle>>, LookAngleError>> {
    if let Err(error) = validate_ground_station(ground_station).map_err(map_look_angle_input) {
        return vec![Err(error); satellites.len()];
    }
    frame_grid_at_instants(satellites, instants, mode, false, |frames, prediction| {
        look_with_frames(prediction, frames, ground_station)
    })
}

/// Topocentric look angles for many already-initialized SGP4 satellites over a
/// shared grid of full-precision [`Instant`]s, in parallel.
///
/// Satellites share the frame matrices for each chunk of epochs. Result order
/// and values match [`look_angle_batch_at_instants_serial`] bit for bit.
pub fn look_angle_batch_at_instants_parallel(
    satellites: &[Satellite],
    ground_station: GroundStation,
    instants: &[Instant],
) -> Vec<Result<Vec<LookAngle>, LookAngleError>> {
    look_angle_batch_at_instants_parallel_with_validity(
        satellites,
        ground_station,
        instants,
        ValidityMode::Strict,
    )
    .into_iter()
    .map(|result| result.map(|value| value.value))
    .collect()
}

/// [`look_angle_batch_at_instants_parallel`] under an explicit UT1
/// [`ValidityMode`]; each element matches
/// [`look_angle_arc_at_instants_with_validity`].
pub fn look_angle_batch_at_instants_parallel_with_validity(
    satellites: &[Satellite],
    ground_station: GroundStation,
    instants: &[Instant],
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<LookAngle>>, LookAngleError>> {
    if let Err(error) = validate_ground_station(ground_station).map_err(map_look_angle_input) {
        return vec![Err(error); satellites.len()];
    }
    frame_grid_at_instants(satellites, instants, mode, true, |frames, prediction| {
        look_with_frames(prediction, frames, ground_station)
    })
}

/// Sub-satellite (ground-track) geodetic points for one already-initialized
/// satellite over a time grid.
///
/// Propagates each instant to TEME and rotates through GCRS and ITRS
/// before evaluating the WGS84 latitude, longitude and ellipsoidal height.
pub fn ground_track(
    satellite: &Satellite,
    datetimes: &[UtcInstant],
) -> Result<Vec<crate::frame::Wgs84Geodetic>, LookAngleError> {
    ground_track_with_validity(satellite, datetimes, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`ground_track`] under an explicit UT1 [`ValidityMode`]: Strict refuses the
/// track if any instant lies outside the UT1 table; Permissive evaluates every
/// instant and reports the first departure in [`Validated::degraded`].
pub fn ground_track_with_validity(
    satellite: &Satellite,
    datetimes: &[UtcInstant],
    mode: ValidityMode,
) -> Result<Validated<Vec<crate::frame::Wgs84Geodetic>>, LookAngleError> {
    let gate = Ut1Gate::new(mode);
    let track = datetimes
        .iter()
        .map(|&datetime| {
            let ts = time_scales_for_look_angle(datetime, &gate)?;
            let pred = satellite
                .propagate_jd_checked_decay(datetime.sgp4_julian_date())
                .map_err(LookAngleError::Propagate)?;
            track_with_frames(&TemeEpochFrames::new(&ts)?, &pred)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(gate.finish(track)?)
}

/// Ground tracks for satellites over a shared epoch grid, serially.
///
/// Each element equals [`ground_track`] for that satellite, including errors.
pub fn ground_track_batch_serial(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
) -> Vec<Result<Vec<crate::frame::Wgs84Geodetic>, LookAngleError>> {
    ground_track_batch_serial_with_validity(satellites, datetimes, ValidityMode::Strict)
        .into_iter()
        .map(|result| result.map(|validated| validated.value))
        .collect()
}

/// [`ground_track_batch_serial`] with an explicit UT1 validity policy.
pub fn ground_track_batch_serial_with_validity(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<crate::frame::Wgs84Geodetic>>, LookAngleError>> {
    frame_grid(satellites, datetimes, mode, false, track_with_frames)
}

/// Ground tracks for satellites over a shared epoch grid, in parallel.
///
/// Each element equals [`ground_track`] for that satellite, including errors.
pub fn ground_track_batch_parallel(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
) -> Vec<Result<Vec<crate::frame::Wgs84Geodetic>, LookAngleError>> {
    ground_track_batch_parallel_with_validity(satellites, datetimes, ValidityMode::Strict)
        .into_iter()
        .map(|result| result.map(|validated| validated.value))
        .collect()
}

/// [`ground_track_batch_parallel`] with an explicit UT1 validity policy.
pub fn ground_track_batch_parallel_with_validity(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<crate::frame::Wgs84Geodetic>>, LookAngleError>> {
    frame_grid(satellites, datetimes, mode, true, track_with_frames)
}

const FRAME_CHUNK_SIZE: usize = 256;

pub(crate) fn look_epoch(
    datetime: UtcInstant,
    gate: &Ut1Gate,
) -> Result<TemeEpochFrames, LookAngleError> {
    Ok(TemeEpochFrames::new(&time_scales_for_look_angle(
        datetime, gate,
    )?)?)
}

fn split_jd_to_civil_fields(instant: Instant) -> Option<(i32, i32, i32, i32, i32, f64)> {
    let rtk = RtklibEpoch::from_instant(instant)?;
    let (mut whole_s, mut frac_s) = rtk.parts();
    if frac_s >= 1.0 {
        whole_s = whole_s.checked_add(1)?;
        frac_s = 0.0;
    }
    let (y, mo, d, h, m, s) = civil_from_j2000_seconds(whole_s);
    let second = s as f64 + frac_s;
    if second >= 60.0 {
        let next_s = whole_s.checked_add(1)?;
        let (y, mo, d, h, m, _) = civil_from_j2000_seconds(next_s);
        Some((
            i32::try_from(y).ok()?,
            mo as i32,
            d as i32,
            h as i32,
            m as i32,
            0.0,
        ))
    } else {
        Some((
            i32::try_from(y).ok()?,
            mo as i32,
            d as i32,
            h as i32,
            m as i32,
            second,
        ))
    }
}

fn look_epoch_for_instant(
    instant: Instant,
    gate: &Ut1Gate,
) -> Result<(JulianDate, TemeEpochFrames), LookAngleError> {
    if instant.scale == TimeScale::Utc {
        let invalid = || LookAngleError::InvalidInput {
            field: "instant",
            reason: "invalid instant",
        };
        let (year, month, day, hour, minute, second) = match instant.stated() {
            StatedEpoch::LeapSecond(label) => {
                let ts =
                    TimeScales::from_utc(label.year, label.month, label.day, 23, 59, label.second)
                        .map_err(|_| invalid())?;
                let ts = gate.admit(ts)?;
                let event = EventTime::from_leap_second(label);
                return Ok((event.sgp4_julian_date(), TemeEpochFrames::new(&ts)?));
            }
            StatedEpoch::Nanos(nanos) => {
                if nanos % 1_000 == 0 {
                    let unix_us = (nanos / 1_000)
                        .checked_add(UNIX_J2000_US)
                        .and_then(|v| i64::try_from(v).ok())
                        .ok_or_else(invalid)?;
                    let c = UtcInstant::from_unix_microseconds(unix_us).components();
                    (
                        c.year,
                        c.month,
                        c.day,
                        c.hour,
                        c.minute,
                        c.second as f64 + c.microsecond as f64 / 1_000_000.0,
                    )
                } else {
                    civil_fields_from_j2000_nanos(nanos).ok_or_else(invalid)?
                }
            }
            StatedEpoch::Split(split) => {
                if !(split.jd_whole.is_finite() && split.fraction.is_finite()) {
                    return Err(invalid());
                }
                split_jd_to_civil_fields(instant).ok_or_else(invalid)?
            }
        };
        let ts = TimeScales::from_utc_instant_label(year, month, day, hour, minute, second)
            .map_err(|_| invalid())?;
        let ts = gate.admit(ts)?;
        let (whole, tai_fraction, leap) =
            event_tai_from_civil(year, month, day, hour, minute, second);
        return Ok((
            JulianDate(whole, tai_fraction - leap / SECONDS_PER_DAY),
            TemeEpochFrames::new(&ts)?,
        ));
    }
    let event = EventTime::from_instant(instant).ok_or(LookAngleError::InvalidInput {
        field: "instant",
        reason: "invalid instant",
    })?;
    let ts = TimeScales::from_tt_split(event.whole, event.fraction).map_err(|_| {
        LookAngleError::InvalidInput {
            field: "instant",
            reason: "invalid instant",
        }
    })?;
    let ts = gate.admit(ts)?;
    Ok((event.sgp4_julian_date(), TemeEpochFrames::new(&ts)?))
}

fn frame_grid<T: Send>(
    satellites: &[Satellite],
    datetimes: &[UtcInstant],
    mode: ValidityMode,
    parallel: bool,
    apply: impl Fn(&TemeEpochFrames, &Prediction) -> Result<T, LookAngleError> + Sync,
) -> Vec<Result<Validated<Vec<T>>, LookAngleError>> {
    frame_grid_generic(
        satellites,
        datetimes,
        mode,
        parallel,
        |&datetime, gate| Ok((datetime.sgp4_julian_date(), look_epoch(datetime, gate)?)),
        apply,
    )
}

fn frame_grid_at_instants<T: Send>(
    satellites: &[Satellite],
    instants: &[Instant],
    mode: ValidityMode,
    parallel: bool,
    apply: impl Fn(&TemeEpochFrames, &Prediction) -> Result<T, LookAngleError> + Sync,
) -> Vec<Result<Validated<Vec<T>>, LookAngleError>> {
    frame_grid_generic(
        satellites,
        instants,
        mode,
        parallel,
        |&instant, gate| look_epoch_for_instant(instant, gate),
        apply,
    )
}

fn frame_grid_generic<E: Sync, T: Send>(
    satellites: &[Satellite],
    times: &[E],
    mode: ValidityMode,
    parallel: bool,
    build_epoch: impl Fn(&E, &Ut1Gate) -> Result<(JulianDate, TemeEpochFrames), LookAngleError>,
    apply: impl Fn(&TemeEpochFrames, &Prediction) -> Result<T, LookAngleError> + Sync,
) -> Vec<Result<Validated<Vec<T>>, LookAngleError>> {
    if satellites.is_empty() {
        return Vec::new();
    }
    let gate = Ut1Gate::new(mode);
    let mut rows: Vec<_> = satellites.iter().map(|_| Ok(Vec::new())).collect();
    let mut epochs = Vec::with_capacity(FRAME_CHUNK_SIZE.min(times.len()));
    for chunk in times.chunks(FRAME_CHUNK_SIZE) {
        epochs.extend(chunk.iter().map(|t| build_epoch(t, &gate)));
        let extend = |(satellite, row): (&Satellite, &mut Result<Vec<T>, LookAngleError>)| {
            if let Ok(values) = row {
                for epoch in &epochs {
                    let value = epoch
                        .as_ref()
                        .map_err(Clone::clone)
                        .and_then(|(jd, frames)| {
                            let prediction = satellite
                                .propagate_jd_checked_decay(*jd)
                                .map_err(LookAngleError::Propagate)?;
                            apply(frames, &prediction)
                        });
                    match value {
                        Ok(value) => {
                            if values.is_empty() {
                                values.reserve_exact(times.len());
                            }
                            values.push(value);
                        }
                        Err(error) => {
                            *row = Err(error);
                            break;
                        }
                    }
                }
            }
        };
        #[cfg(feature = "parallel")]
        if parallel {
            satellites.par_iter().zip(&mut rows).for_each(extend);
        } else {
            satellites.iter().zip(&mut rows).for_each(extend);
        }
        #[cfg(not(feature = "parallel"))]
        {
            let _ = parallel;
            satellites.iter().zip(&mut rows).for_each(extend);
        }
        epochs.clear();
        if rows.iter().all(Result::is_err) {
            break;
        }
    }
    rows.into_iter()
        .map(|row| row.and_then(|values| Ok(gate.finish(values)?)))
        .collect()
}

fn track_with_frames(
    frames: &TemeEpochFrames,
    pred: &Prediction,
) -> Result<crate::frame::Wgs84Geodetic, LookAngleError> {
    let (lat, lon, height) = frames.geodetic(pred.position)?;
    crate::frame::Wgs84Geodetic::new(lat, lon, height).map_err(map_frame_value_to_look_angle)
}

pub(crate) fn look_with_frames(
    pred: &Prediction,
    frames: &TemeEpochFrames,
    ground_station: GroundStation,
) -> Result<LookAngle, LookAngleError> {
    let (azimuth_deg, elevation_deg, range_km) = frames.topocentric(
        pred.position,
        ground_station.latitude_deg,
        ground_station.longitude_deg,
        ground_station.altitude_m,
    )?;
    validate_look_angle(LookAngle {
        azimuth_deg,
        elevation_deg,
        range_km,
    })
}

pub(crate) fn look_at_epoch(
    satellite: &Satellite,
    station: GroundStation,
    datetime: UtcInstant,
    frames: &Result<TemeEpochFrames, LookAngleError>,
) -> Result<LookAngle, LookAngleError> {
    validate_ground_station(station).map_err(map_look_angle_input)?;
    let frames = frames.as_ref().map_err(Clone::clone)?;
    let prediction = satellite
        .propagate_jd_checked_decay(datetime.sgp4_julian_date())
        .map_err(LookAngleError::Propagate)?;
    look_with_frames(&prediction, frames, station)
}

fn map_frame_value_to_look_angle(error: crate::frame::FrameValueError) -> LookAngleError {
    match error {
        crate::frame::FrameValueError::InvalidInput { field, reason } => {
            LookAngleError::InvalidInput { field, reason }
        }
    }
}

/// Find constellation members above an elevation threshold at one instant.
///
/// A member whose elements SGP4 refuses, or that has no state at the instant, is
/// an error, the first one in the order of `members`: SGP4's own refusals have the
/// code in [`PassError::sgp4_code`]. [`visible_from_constellation_outcomes`] gives
/// each member its own result, so the others can be used.
pub fn visible_from_constellation(
    members: &[ConstellationMember],
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
) -> Result<Vec<VisibleSatellite>, PassError> {
    visible_from_constellation_with_validity(
        members,
        ground_station,
        datetime,
        min_elevation_deg,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`visible_from_constellation`] under an explicit UT1 [`ValidityMode`]:
/// Strict refuses an instant outside the UT1 table; Permissive evaluates it
/// and reports the departure in [`Validated::degraded`].
pub fn visible_from_constellation_with_validity(
    members: &[ConstellationMember],
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
    mode: ValidityMode,
) -> Result<Validated<Vec<VisibleSatellite>>, PassError> {
    visible_from_constellation_outcomes(members, ground_station, datetime, min_elevation_deg, mode)
        .and_then(visible_by_elevation)
}

/// The result of each member of a constellation at one instant, in the order of
/// `members`.
///
/// `Ok(Some(_))` for a member at or above `min_elevation_deg`, `Ok(None)` for one
/// below it, and the error of a member whose elements SGP4 refuses or that has no
/// state at the instant. A bad station, elevation or instant is an error of the
/// call. `mode` is that of [`visible_from_constellation_with_validity`].
#[allow(clippy::type_complexity)]
pub fn visible_from_constellation_outcomes(
    members: &[ConstellationMember],
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
    mode: ValidityMode,
) -> Result<Validated<Vec<Result<Option<VisibleSatellite>, PassError>>>, PassError> {
    let gate = Ut1Gate::new(mode);
    let view = StationView::new(ground_station, datetime, min_elevation_deg, &gate)?;
    let outcomes = members
        .iter()
        .map(|member| {
            let satellite =
                Satellite::from_elements_with_opsmode(&member.elements, OpsMode::Improved)
                    .map_err(refused_by_sgp4)?;
            view.of(&satellite, &member.catalog_number)
        })
        .collect();
    finish_pass(&gate, outcomes)
}

/// One station at one instant, for the elevation of several satellites.
struct StationView {
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
    frames: Result<TemeEpochFrames, FrameTransformError>,
}

impl StationView {
    fn new(
        ground_station: GroundStation,
        datetime: UtcInstant,
        min_elevation_deg: f64,
        gate: &Ut1Gate,
    ) -> Result<Self, PassError> {
        validate_ground_station(ground_station).map_err(map_pass_input)?;
        validate_elevation_threshold(min_elevation_deg, "min_elevation_deg")
            .map_err(map_pass_input)?;
        let ts = time_scales_for_pass(datetime, gate)?;
        Ok(Self {
            ground_station,
            datetime,
            min_elevation_deg,
            frames: TemeEpochFrames::new(&ts),
        })
    }

    /// `None` for a satellite below the elevation.
    fn of(&self, satellite: &Satellite, id: &str) -> Result<Option<VisibleSatellite>, PassError> {
        let pred = satellite
            .propagate_jd_checked_decay(self.datetime.sgp4_julian_date())
            .map_err(refused_by_sgp4)?;
        let frames = self
            .frames
            .as_ref()
            .map_err(|error| pass_frame_error(*error))?;
        let look = look_with_frames(&pred, frames, self.ground_station).map_err(pass_look_error)?;
        Ok(
            (look.elevation_deg >= self.min_elevation_deg).then(|| VisibleSatellite {
                catalog_number: id.to_owned(),
                azimuth_deg: look.azimuth_deg,
                elevation_deg: look.elevation_deg,
                range_km: look.range_km,
                position_km: pred.position,
            }),
        )
    }
}

fn pass_look_error(error: LookAngleError) -> PassError {
    match error {
        LookAngleError::InvalidInput { field, reason } => invalid_pass_input(field, reason),
        LookAngleError::Init(error) | LookAngleError::Propagate(error) => refused_by_sgp4(error),
        LookAngleError::FrameTransform(error) => pass_frame_error(error),
    }
}

/// The visible satellites by descending elevation, or the first error.
fn visible_by_elevation(
    outcomes: Validated<Vec<Result<Option<VisibleSatellite>, PassError>>>,
) -> Result<Validated<Vec<VisibleSatellite>>, PassError> {
    let mut visible = Vec::new();
    for outcome in outcomes.value {
        visible.extend(outcome?);
    }
    visible.sort_by(|a, b| {
        b.elevation_deg
            .partial_cmp(&a.elevation_deg)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(Validated {
        value: visible,
        degraded: outcomes.degraded,
    })
}

/// Find visible satellites above an elevation threshold at one instant, from
/// already-initialized [`Satellite`]s.
///
/// Unlike [`visible_from_constellation`], which rebuilds each satellite with
/// [`OpsMode::Improved`] from raw element sets, this variant operates on
/// satellites the caller built (e.g. via [`crate::astro::sgp4::parse_tle_file`]),
/// so each satellite's own opsmode is honored end-to-end: the result for a
/// deep-space / opsmode-sensitive object differs between an `Afspc`-built and an
/// `Improved`-built satellite, exactly as their propagation does.
///
/// Identity is supplied out-of-band as a parallel `ids` slice (one id per
/// satellite, same order); `ids[i]` becomes [`VisibleSatellite::catalog_number`]
/// for `satellites[i]`. This keeps [`VisibleSatellite`] faithful (the caller
/// chooses whether the id is a NORAD number, a name, or anything else) and
/// mirrors the `&[Satellite]` convention of [`look_angle_batch_serial`]. The
/// slices must have equal length.
///
/// The geometry reuses the exact single-instant TEME-to-topocentric path of
/// [`look_angle`] / [`look_angle_arc`]. A satellite without a state at the instant
/// is an error, as in [`visible_from_constellation`];
/// [`visible_from_satellites_outcomes`] gives each satellite its own result. The
/// result is filtered by `min_elevation_deg` and sorted by elevation descending.
pub fn visible_from_satellites(
    satellites: &[Satellite],
    ids: &[String],
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
) -> Result<Vec<VisibleSatellite>, PassError> {
    visible_from_satellites_with_validity(
        satellites,
        ids,
        ground_station,
        datetime,
        min_elevation_deg,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`visible_from_satellites`] under an explicit UT1 [`ValidityMode`]: Strict
/// refuses an instant outside the UT1 table; Permissive evaluates it and
/// reports the departure in [`Validated::degraded`].
pub fn visible_from_satellites_with_validity(
    satellites: &[Satellite],
    ids: &[String],
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
    mode: ValidityMode,
) -> Result<Validated<Vec<VisibleSatellite>>, PassError> {
    visible_from_satellites_outcomes(
        satellites,
        ids,
        ground_station,
        datetime,
        min_elevation_deg,
        mode,
    )
    .and_then(visible_by_elevation)
}

/// The result of each satellite at one instant, in the order of `satellites`, as
/// [`visible_from_constellation_outcomes`] gives it for element sets.
#[allow(clippy::type_complexity)]
pub fn visible_from_satellites_outcomes(
    satellites: &[Satellite],
    ids: &[String],
    ground_station: GroundStation,
    datetime: UtcInstant,
    min_elevation_deg: f64,
    mode: ValidityMode,
) -> Result<Validated<Vec<Result<Option<VisibleSatellite>, PassError>>>, PassError> {
    let gate = Ut1Gate::new(mode);
    let view = StationView::new(ground_station, datetime, min_elevation_deg, &gate)?;
    if ids.len() != satellites.len() {
        return Err(invalid_pass_input("ids", "must have one id per satellite"));
    }
    let outcomes = satellites
        .iter()
        .zip(ids)
        .map(|(satellite, id)| view.of(satellite, id))
        .collect();
    finish_pass(&gate, outcomes)
}

/// Predict visible passes for a pre-parsed SGP4 element set.
///
/// Elements SGP4 refuses, a window with no SGP4 state in it and a window that ends
/// before it starts are errors, as in [`find_passes`]. The default search
/// discards an open pass when an elevation sample cannot be propagated. More
/// than `1e8` sampling steps are refused as in [`find_passes`], with field
/// `step_seconds` when a fixed step is given.
pub fn predict_passes(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassPredictionOptions,
) -> Result<Vec<PredictedPass>, PassError> {
    predict_passes_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`predict_passes`] with an explicit SGP4 [`OpsMode`].
///
/// [`predict_passes`] initializes SGP4 with [`OpsMode::Improved`], as
/// Skyfield's `EarthSatellite` does and as the rest of the crate
/// (`parse_tle_file`, [`Satellite::from_elements`], `propagate_elements`)
/// does. Pass [`OpsMode::Afspc`] here to reproduce a prediction made in AFSPC
/// compatibility mode.
pub fn predict_passes_with_opsmode(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassPredictionOptions,
    opsmode: OpsMode,
) -> Result<Vec<PredictedPass>, PassError> {
    predict_passes_with_validity(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        opsmode,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`predict_passes_with_opsmode`] under an explicit UT1 [`ValidityMode`].
///
/// [`ValidityMode::Strict`] requires the requested window to fall inside the
/// UT1 table. [`ValidityMode::Permissive`] uses long-term UT1 outside the table
/// and reports the first departure in [`Validated::degraded`]. The default
/// search uses exterior samples one sampling step beyond the window to
/// bracket elevation maxima near its endpoints. Under strict mode an exterior
/// sample beyond the table is left out, and a crest beside it is found by
/// golden-section search inside the window.
pub fn predict_passes_with_validity(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassPredictionOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Result<Validated<Vec<PredictedPass>>, PassError> {
    validate_ground_station(ground_station).map_err(map_pass_input)?;
    let step_seconds = validate_pass_prediction_options(options)?;
    let window_scales = pass_window_time_scales(start_time, end_time)?;
    let gate = Ut1Gate::new(mode);
    admit_pass_window(window_scales, &gate)?;

    let satellite =
        Satellite::from_elements_with_opsmode(elements, opsmode).map_err(refused_by_sgp4)?;
    if end_time == start_time {
        return finish_pass(&gate, Vec::new());
    }

    if step_seconds == 0 {
        let found = events::find(
            &satellite,
            ground_station,
            start_time,
            end_time,
            0.0,
            events::MAX_STEP_SECONDS as f64,
            &gate,
        )?;
        if found.is_empty() {
            check_window_has_state(
                &satellite,
                start_time,
                end_time,
                events::MAX_STEP_SECONDS * MICROSECONDS_PER_SECOND_I64,
            )?;
        }
        let passes = found
            .into_iter()
            .filter(|pass| pass.max_elevation_deg >= options.min_elevation_deg)
            .map(|pass| PredictedPass {
                rise: pass.aos,
                set: pass.los,
                max_elevation_deg: pass.max_elevation_deg,
                max_elevation_time: pass.culmination,
            })
            .collect();
        return finish_pass(&gate, passes);
    }

    let steps = end_time.diff_seconds(start_time) as f64 / step_seconds as f64;
    check_pass_search_steps(steps, || "step_seconds")?;
    let samples = coarse_scan(
        &satellite,
        ground_station,
        start_time,
        end_time,
        step_seconds,
        &gate,
    );

    let found = extract_passes(&samples, &satellite, ground_station, &gate);
    if found.is_empty() {
        check_window_has_state(
            &satellite,
            start_time,
            end_time,
            step_seconds.saturating_mul(MICROSECONDS_PER_SECOND_I64),
        )?;
    }
    let passes = found
        .into_iter()
        .filter(|pass| pass.max_elevation_deg >= options.min_elevation_deg)
        .collect();
    finish_pass(&gate, passes)
}

/// Refuse a search that found nothing because SGP4 gives no state anywhere in the
/// window, as for a satellite that decayed before it.
///
/// The window is looked at on a grid of `step_us`, or of the step of the
/// default search if that is shorter, and at its end. The first instant with a
/// state ends the walk, so a satellite with a state at the start costs one
/// propagation.
fn check_window_has_state(
    satellite: &Satellite,
    start_time: UtcInstant,
    end_time: UtcInstant,
    step_us: i64,
) -> Result<(), PassError> {
    let state_at = |time: UtcInstant| satellite.propagate_jd_checked_decay(time.sgp4_julian_date());
    let Err(refusal) = state_at(start_time) else {
        return Ok(());
    };
    let orbit_step_us = (event_step_days(satellite) * MICROSECONDS_PER_DAY_I64 as f64) as i64;
    let step_us = step_us.min(orbit_step_us).max(1);
    let window_us = end_time.diff_microseconds(start_time);
    let mut offset_us = step_us;
    while offset_us < window_us {
        if state_at(start_time.add_microseconds(offset_us)).is_ok() {
            return Ok(());
        }
        offset_us = offset_us.saturating_add(step_us);
    }
    match state_at(end_time) {
        Ok(_) => Ok(()),
        Err(_) => Err(refused_by_sgp4(refusal)),
    }
}

fn coarse_scan(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    step_seconds: i64,
    gate: &Ut1Gate,
) -> Vec<(UtcInstant, f64)> {
    let total_seconds = end_time.diff_seconds(start_time);
    let num_steps = (total_seconds / step_seconds).max(0);

    let mut samples: Vec<(UtcInstant, f64)> = (0..=num_steps)
        .map(|i| {
            let dt = start_time.add_microseconds(i * step_seconds * MICROSECONDS_PER_SECOND_I64);
            (dt, elevation_at(satellite, dt, ground_station, gate))
        })
        .collect();

    if let Some(&(last_dt, _)) = samples.last() {
        if end_time.diff_microseconds(last_dt) > 0 {
            samples.push((
                end_time,
                elevation_at(satellite, end_time, ground_station, gate),
            ));
        }
    }

    samples
}

fn extract_passes(
    samples: &[(UtcInstant, f64)],
    satellite: &Satellite,
    ground_station: GroundStation,
    gate: &Ut1Gate,
) -> Vec<PredictedPass> {
    let mut rise_time = match samples.first() {
        Some((dt, el)) if *el >= 0.0 => Some(*dt),
        _ => None,
    };
    let mut passes = Vec::new();

    for pair in samples.windows(2) {
        let (dt_a, el_a) = pair[0];
        let (dt_b, el_b) = pair[1];

        if rise_time.is_none() && el_a < 0.0 && el_b >= 0.0 {
            rise_time = Some(bisect_crossing(satellite, ground_station, dt_a, dt_b, gate));
        } else if let Some(rise) = rise_time {
            if el_a >= 0.0 && el_b < 0.0 {
                let set = bisect_crossing(satellite, ground_station, dt_a, dt_b, gate);
                passes.push(build_pass(satellite, ground_station, rise, set, gate));
                rise_time = None;
            }
        }
    }

    passes
}

fn bisect_crossing(
    satellite: &Satellite,
    ground_station: GroundStation,
    dt_low: UtcInstant,
    dt_high: UtcInstant,
    gate: &Ut1Gate,
) -> UtcInstant {
    bisect_crossing_by_iterations(
        dt_low,
        dt_high,
        BISECT_ITERATIONS,
        |dt| elevation_at(satellite, dt, ground_station, gate),
        midpoint_instant,
    )
    .unwrap_or(dt_low)
}

fn midpoint_instant(a: UtcInstant, b: UtcInstant) -> UtcInstant {
    a.add_microseconds(b.diff_microseconds(a) / 2)
}

fn build_pass(
    satellite: &Satellite,
    ground_station: GroundStation,
    rise: UtcInstant,
    set: UtcInstant,
    gate: &Ut1Gate,
) -> PredictedPass {
    let (max_elevation_deg, max_elevation_time) =
        find_max_elevation(satellite, ground_station, rise, set, gate);

    PredictedPass {
        rise,
        set,
        max_elevation_deg,
        max_elevation_time,
    }
}

fn find_max_elevation(
    satellite: &Satellite,
    ground_station: GroundStation,
    rise: UtcInstant,
    set: UtcInstant,
    gate: &Ut1Gate,
) -> (f64, UtcInstant) {
    let total_us = set.diff_microseconds(rise);
    let mut a = 0_i64;
    let mut b = total_us;

    for _ in 0..GOLDEN_ITERATIONS {
        let span = b - a;
        let x1 = (a as f64 + GOLDEN_RESPHI * span as f64).round() as i64;
        let x2 = (b as f64 - GOLDEN_RESPHI * span as f64).round() as i64;

        let x1 = x1.clamp(a, b);
        let x2 = x2.clamp(a, b);
        let dt1 = rise.add_microseconds(x1);
        let dt2 = rise.add_microseconds(x2);
        let el1 = elevation_at(satellite, dt1, ground_station, gate);
        let el2 = elevation_at(satellite, dt2, ground_station, gate);

        if el1 > el2 {
            b = x2;
        } else {
            a = x1;
        }
    }

    let best_us = (a + b) / 2;
    let best_dt = rise.add_microseconds(best_us);
    let best_el = elevation_at(satellite, best_dt, ground_station, gate);
    (best_el, best_dt)
}

/// Elevation for the pass search, which treats an instant it cannot evaluate
/// as below the horizon. A UT1 refusal is also remembered by `gate`, so the
/// search fails in [`Ut1Gate::finish`] instead of returning a partial result.
/// Sample times stay between the validated window endpoints.
fn elevation_at(
    satellite: &Satellite,
    datetime: UtcInstant,
    ground_station: GroundStation,
    gate: &Ut1Gate,
) -> f64 {
    let pred = match satellite.propagate_jd_checked_decay(datetime.sgp4_julian_date()) {
        Ok(pred) => pred,
        Err(_) => return -90.0,
    };
    let scales = datetime
        .try_time_scales()
        .expect("pass sample lies within the validated UTC window");
    let ts = match gate.admit(scales) {
        Ok(ts) => ts,
        Err(_) => return -90.0,
    };
    let elevation = TemeEpochFrames::new(&ts).and_then(|frames| {
        frames.elevation(
            pred.position,
            ground_station.latitude_deg,
            ground_station.longitude_deg,
            ground_station.altitude_m,
        )
    });
    elevation.unwrap_or(-90.0)
}

fn look_angle_from_teme_prediction(
    pred: &Prediction,
    ts: &TimeScales,
    ground_station: GroundStation,
) -> Result<LookAngle, LookAngleError> {
    look_with_frames(pred, &TemeEpochFrames::new(ts)?, ground_station)
}

/// Civil `(year, month, day)` from a day count relative to 1970-01-01, via the
/// canonical inverse Julian Day Number (the Unix epoch is JDN
/// [`UNIX_EPOCH_JDN`]).
fn civil_from_days(days_since_unix_epoch: i64) -> (i32, i32, i32) {
    let (year, month, day) = civil_from_julian_day_number(days_since_unix_epoch + UNIX_EPOCH_JDN);
    (year as i32, month as i32, day as i32)
}

fn div_floor(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

fn rem_floor(a: i64, b: i64) -> i64 {
    a.rem_euclid(b)
}

/// Half-step (microseconds) of the central difference used to snap an extrema
/// culmination to the existing pass-finder microsecond convention.
const CULMINATION_RATE_HALF_STEP_US: i64 = 1_000_000;

/// Options for the event-finder-backed pass finder [`find_passes`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PassFinderOptions {
    /// Elevation mask (degrees). AOS/LOS are the times the satellite crosses
    /// this elevation, not merely the geometric horizon.
    pub elevation_mask_deg: f64,
    /// Requested maximum sampling step (seconds) for bracketing events. The
    /// default is 4320 s. The pass finder may sub-step below this based on
    /// orbital geometry so short or grazing passes are not skipped by a
    /// too-coarse caller step.
    pub coarse_step_seconds: f64,
    /// Time tolerance (seconds) for event refinement. Zero, the default,
    /// samples at an interval derived from the orbital period, capped by
    /// [`Self::coarse_step_seconds`], and refines events to 0.5 s. A positive
    /// value selects an adaptive crossing scan and refines each crossing and
    /// the culmination to that tolerance by bisection. Negative values are
    /// rejected.
    pub time_tolerance_seconds: f64,
}

impl Default for PassFinderOptions {
    fn default() -> Self {
        Self {
            elevation_mask_deg: 0.0,
            coarse_step_seconds: events::MAX_STEP_SECONDS as f64,
            time_tolerance_seconds: 0.0,
        }
    }
}

impl PassFinderOptions {
    /// Set [`Self::elevation_mask_deg`].
    #[must_use]
    pub const fn with_elevation_mask_deg(mut self, elevation_mask_deg: f64) -> Self {
        self.elevation_mask_deg = elevation_mask_deg;
        self
    }

    /// Set [`Self::coarse_step_seconds`].
    #[must_use]
    pub const fn with_coarse_step_seconds(mut self, coarse_step_seconds: f64) -> Self {
        self.coarse_step_seconds = coarse_step_seconds;
        self
    }

    /// Set [`Self::time_tolerance_seconds`].
    #[must_use]
    pub const fn with_time_tolerance_seconds(mut self, time_tolerance_seconds: f64) -> Self {
        self.time_tolerance_seconds = time_tolerance_seconds;
        self
    }
}

/// A satellite pass over a ground station: acquisition of signal (rise above the
/// mask), loss of signal (set below the mask), the culmination (max-elevation)
/// time, and the elevation at culmination.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SatellitePass {
    /// Acquisition of signal: the satellite rises above the elevation mask.
    pub aos: UtcInstant,
    /// Loss of signal: the satellite sets below the elevation mask.
    pub los: UtcInstant,
    /// Culmination: the time of maximum elevation within the pass.
    pub culmination: UtcInstant,
    /// Elevation at culmination, degrees.
    pub max_elevation_deg: f64,
}

/// A satellite pass over a ground station with full-precision event instants.
///
/// Interior rise, culmination, and set events (`aos`, `los`, `culmination`)
/// are split-Julian-date [`Instant`] values in [`TimeScale::Tt`], preserving
/// both the whole Julian day and day fraction of the refined pass event
/// instead of projecting onto whole microseconds as [`SatellitePass`] does.
/// Events clipped to `start_time` or `end_time` (when the satellite is already
/// above the mask at window open or falls to the mask at window close) are
/// held as exact [`TimeScale::Utc`] instants matching the window boundary.
/// Pass these instants directly to [`look_angle_arc_at_instants`], or convert
/// them to UTC [`RtklibEpoch`] values with [`pass_instant_to_utc_epoch`] for
/// troposphere and ionosphere slant-delay calculations without losing the
/// sub-nanosecond second fraction.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::passes::{
///     find_exact_passes_for_satellite, look_angle_arc_at_instants,
///     pass_instant_to_utc_epoch, GroundStation, PassFinderOptions, UtcInstant,
/// };
/// use sidereon_core::astro::sgp4::Satellite;
/// use sidereon_core::atmosphere::{tropo_slant_at_rtklib_epoch, Met};
/// use sidereon_core::constants::DEG_TO_RAD;
/// use sidereon_core::Wgs84Geodetic;
///
/// let l1 = "1 25544U 98067A   24354.52609954  .00020888  00000-0  37042-3 0  9993";
/// let l2 = "2 25544  51.6393 213.2584 0006955  37.7614  87.9783 15.49970085000007";
/// let sat = Satellite::from_tle(l1, l2).unwrap();
/// let station = GroundStation {
///     latitude_deg: 51.5074,
///     longitude_deg: -0.1278,
///     altitude_m: 11.0,
/// };
/// let start = UtcInstant::from_utc(2024, 12, 19, 10, 0, 0, 0).unwrap();
/// let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
///
/// let passes = find_exact_passes_for_satellite(
///     &sat,
///     station,
///     start,
///     end,
///     PassFinderOptions::default(),
/// )
/// .unwrap();
/// assert!(!passes.is_empty());
///
/// let pass = passes[0];
/// let instants = [pass.aos, pass.culmination, pass.los];
/// let looks = look_angle_arc_at_instants(&sat, station, &instants).unwrap();
/// let receiver = Wgs84Geodetic::new(
///     station.latitude_deg * DEG_TO_RAD,
///     station.longitude_deg * DEG_TO_RAD,
///     station.altitude_m,
/// )
/// .unwrap();
/// let met = Met::standard(station.altitude_m, 0.7).unwrap();
/// let culm_epoch = pass_instant_to_utc_epoch(pass.culmination).unwrap();
/// let slant_m = tropo_slant_at_rtklib_epoch(
///     looks[1].elevation_deg * DEG_TO_RAD,
///     receiver,
///     met,
///     culm_epoch,
/// )
/// .unwrap();
/// assert!(slant_m > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ExactSatellitePass {
    /// Acquisition of signal: the satellite rises above the elevation mask.
    pub aos: Instant,
    /// Loss of signal: the satellite sets below the elevation mask.
    pub los: Instant,
    /// Culmination: the time of maximum elevation within the pass.
    pub culmination: Instant,
    /// Elevation at culmination, degrees.
    pub max_elevation_deg: f64,
}

impl ExactSatellitePass {
    /// Project this pass's event instants onto microsecond [`UtcInstant`]
    /// values, returning a [`SatellitePass`].
    ///
    /// Returns `None` if any event instant cannot be converted, as a UTC or
    /// GLONASST `:60` label cannot: a Unix count has no microsecond for it.
    pub fn to_utc_pass(self) -> Option<SatellitePass> {
        Some(SatellitePass {
            aos: instant_to_utc_instant(self.aos)?,
            los: instant_to_utc_instant(self.los)?,
            culmination: instant_to_utc_instant(self.culmination)?,
            max_elevation_deg: self.max_elevation_deg,
        })
    }
}

/// Convert a full-precision pass event [`Instant`] into a UTC [`RtklibEpoch`]
/// (whole J2000 seconds plus binary64 fractional second in `[0, 1)`).
///
/// Preserves the binary64 second fraction without projecting onto integer
/// nanoseconds or day fractions, matching Skyfield's UTC second decomposition
/// on canonical integer-day TT splits and exact integer/rational arithmetic on
/// other scales and representations. Returns `None` for an invalid instant, an
/// instant during an inserted leap second, an instant before 1972 in a scale
/// whose UTC offset uses the integer leap-second table, or one outside the
/// signed 64-bit second range.
pub fn pass_instant_to_utc_epoch(instant: Instant) -> Option<RtklibEpoch> {
    const NANOS_PER_SECOND_I128: i128 = 1_000_000_000;
    const GLONASST_MINUS_UTC_NS: i128 = 3 * 3_600 * NANOS_PER_SECOND_I128;
    const TT_MINUS_TAI_NS: i128 = 32_184_000_000;
    const GPST_TAI_OFFSET_NS: i128 = 19 * NANOS_PER_SECOND_I128;
    const BDT_TAI_OFFSET_NS: i128 = 33 * NANOS_PER_SECOND_I128;

    match (instant.scale, instant.stated()) {
        (_, StatedEpoch::LeapSecond(_)) => None,
        (TimeScale::Utc, _) => {
            let (mut whole, mut fraction) = RtklibEpoch::from_instant(instant)?.parts();
            if fraction >= 1.0 {
                whole = whole.checked_add(1)?;
                fraction = 0.0;
            }
            RtklibEpoch::new(whole, fraction)
        }
        (TimeScale::Glonasst, StatedEpoch::Nanos(nanos)) => {
            let utc_ns = nanos.checked_sub(GLONASST_MINUS_UTC_NS)?;
            let mut whole = i64::try_from(utc_ns.div_euclid(NANOS_PER_SECOND_I128)).ok()?;
            let mut fraction = utc_ns.rem_euclid(NANOS_PER_SECOND_I128) as f64 / 1.0e9;
            if fraction >= 1.0 {
                whole = whole.checked_add(1)?;
                fraction = 0.0;
            }
            RtklibEpoch::new(whole, fraction)
        }
        (TimeScale::Glonasst, StatedEpoch::Split(split)) => {
            let own_seconds = ExactSeconds::from_f64(split.jd_whole)?
                .add(&ExactSeconds::from_f64(split.fraction)?)
                .sub(&ExactSeconds::from_integer(J2000_JULIAN_DAY_NUMBER.into()))
                .mul_integer(SECONDS_PER_DAY_I64);
            let utc_seconds = own_seconds.sub(&ExactSeconds::from_integer(3 * 3_600));
            let (mut whole, mut fraction) = whole_and_fraction(&utc_seconds)?;
            if fraction >= 1.0 {
                whole = whole.checked_add(1)?;
                fraction = 0.0;
            }
            RtklibEpoch::new(whole, fraction)
        }
        // Retain Skyfield's exact `t.utc` decomposition for canonical
        // integer-day TT splits emitted by `find_exact_passes*`.
        (TimeScale::Tt, StatedEpoch::Split(split))
            if split.jd_whole.is_finite()
                && split.fraction.is_finite()
                && split.jd_whole.fract() == 0.0
                && (0.0..1.0).contains(&split.fraction)
                && (split.jd_whole * SECONDS_PER_DAY).is_finite() =>
        {
            EventTime {
                whole: split.jd_whole,
                fraction: split.fraction,
            }
            .utc_rtklib_epoch()
        }
        (
            scale @ (TimeScale::Tai
            | TimeScale::Tt
            | TimeScale::Gpst
            | TimeScale::Gst
            | TimeScale::Qzsst
            | TimeScale::Bdt),
            StatedEpoch::Nanos(nanos),
        ) => {
            let tai_ns = match scale {
                TimeScale::Tai => nanos,
                TimeScale::Tt => nanos.checked_sub(TT_MINUS_TAI_NS)?,
                TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => {
                    nanos.checked_add(GPST_TAI_OFFSET_NS)?
                }
                TimeScale::Bdt => nanos.checked_add(BDT_TAI_OFFSET_NS)?,
                _ => unreachable!(),
            };
            let tai_whole = tai_ns.div_euclid(NANOS_PER_SECOND_I128);
            let rem_ns = tai_ns.rem_euclid(NANOS_PER_SECOND_I128);
            let TaiOnUtcAxis::Utc(mut utc_s) = tai_whole_second_on_utc_axis(tai_whole) else {
                return None;
            };
            let mut fraction = rem_ns as f64 / 1.0e9;
            if fraction >= 1.0 {
                utc_s = utc_s.checked_add(1)?;
                fraction = 0.0;
            }
            let whole = i64::try_from(utc_s).ok()?;
            RtklibEpoch::new(whole, fraction)
        }
        (
            scale @ (TimeScale::Tai
            | TimeScale::Tt
            | TimeScale::Gpst
            | TimeScale::Gst
            | TimeScale::Qzsst
            | TimeScale::Bdt),
            StatedEpoch::Split(split),
        ) => {
            let own_seconds = ExactSeconds::from_f64(split.jd_whole)?
                .add(&ExactSeconds::from_f64(split.fraction)?)
                .sub(&ExactSeconds::from_integer(J2000_JULIAN_DAY_NUMBER.into()))
                .mul_integer(SECONDS_PER_DAY_I64);
            let tai_seconds = match scale {
                TimeScale::Tai => own_seconds,
                TimeScale::Tt => own_seconds.sub(&ExactSeconds::from_decimal(32_184, 3)),
                TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => {
                    own_seconds.add(&ExactSeconds::from_integer(19))
                }
                TimeScale::Bdt => own_seconds.add(&ExactSeconds::from_integer(33)),
                _ => unreachable!(),
            };
            let (tai_whole, fraction) = whole_and_fraction(&tai_seconds)?;
            let TaiOnUtcAxis::Utc(mut utc_s) = tai_whole_second_on_utc_axis(i128::from(tai_whole))
            else {
                return None;
            };
            let final_fraction = if fraction >= 1.0 {
                utc_s = utc_s.checked_add(1)?;
                0.0
            } else {
                fraction
            };
            let whole = i64::try_from(utc_s).ok()?;
            RtklibEpoch::new(whole, final_fraction)
        }
        (scale @ (TimeScale::Tcg | TimeScale::Tdb | TimeScale::Tcb), repr) => {
            let (year, month, day, hour, minute, second) = match repr {
                StatedEpoch::LeapSecond(_) => return None,
                StatedEpoch::Nanos(nanos) => civil_fields_from_j2000_nanos(nanos)?,
                StatedEpoch::Split(split) => {
                    if !(split.jd_whole.is_finite() && split.fraction.is_finite()) {
                        return None;
                    }
                    split_jd_to_civil_fields(instant)?
                }
            };
            let (uy, umo, ud, uh, um, us) =
                scale_label_to_utc(scale, year, month, day, hour, minute, second)?;
            if uy < 1972 || us >= 60.0 {
                return None;
            }
            RtklibEpoch::from_valid_civil(uy, umo, ud, uh, um, us)
        }
    }
}

/// Find satellite passes over a ground station.
///
/// With a zero [`PassFinderOptions::time_tolerance_seconds`] (the default),
/// successive elevation samples bracket maxima, and samples at the maxima and
/// the midpoints between them bracket the mask crossings. Where these samples
/// all reach the mask between two maxima, or a maximum and a window end, the
/// minimum there is searched as well, so that a dip below the mask separates two
/// passes or ends one. For a satellite whose apogee rate is at most six
/// revolutions per day, dips and rises between two successive samples are searched
/// too, because the elevation of such slow satellites can turn twice there. Those
/// that stay within 0.5 s, the tolerance of the event times, can be missed. A
/// smaller coarse step caps the sampling interval.
///
/// A positive tolerance uses an adaptive crossing scan and refines the culmination
/// between crossings. A dip below the mask or a rise above it that lies between two
/// samples of that scan is missed; a smaller coarse step finds it. At one
/// revolution per day the samples are up to 30 minutes apart, and dips of 0.01
/// degrees have been missed.
///
/// A pass is emitted only when both its AOS and LOS fall inside the window; a
/// satellite already above the mask at the window start has its AOS clamped to
/// the start, mirroring [`predict_passes`]. The default search discards an open
/// pass when an elevation sample cannot be propagated.
///
/// Elements SGP4 refuses are [`PassError::InvalidInput`]: the field is the element
/// out of range, or `elements` where SGP4 gives an error code, which
/// [`PassError::sgp4_code`] returns. The same error answers a search that finds
/// nothing because SGP4 gives no state anywhere in the window, as for a satellite
/// that decayed before it. A window that ends before it starts is refused with the
/// field `end_time`; one with equal ends holds no pass (see
/// [`crate::astro::events`]).
///
/// Every pass search takes at most `1e8` sampling steps, a century at one step a
/// minute. One that needs more returns [`PassError::InvalidInput`] with reason
/// `too many samples` and the input that causes it as field:
/// `coarse_step_seconds` for a coarse step that short, `elevation_mask_deg` for a
/// mask so close to 90 degrees that a positive tolerance shortens the step that
/// far, `mean_motion_rev_per_day` for a mean motion beyond any orbit,
/// `eccentricity` for a perigee far inside the Earth, and `end_time` otherwise,
/// when the window is too long.
pub fn find_passes(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Result<Vec<SatellitePass>, PassError> {
    find_passes_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`find_passes`] with an explicit SGP4 [`OpsMode`].
///
/// [`find_passes`] initializes SGP4 with [`OpsMode::Improved`], as Skyfield's
/// `EarthSatellite` does and as the rest of the crate does. Pass
/// [`OpsMode::Afspc`] here to search in AFSPC compatibility mode. To reuse an
/// already-initialized satellite (any opsmode), use
/// [`find_passes_for_satellite`].
pub fn find_passes_with_opsmode(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
) -> Result<Vec<SatellitePass>, PassError> {
    find_passes_with_validity(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        opsmode,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`find_passes_with_opsmode`] under an explicit UT1 [`ValidityMode`].
///
/// [`ValidityMode::Strict`] requires the requested window to fall inside the
/// UT1 table. [`ValidityMode::Permissive`] uses long-term UT1 outside the table
/// and reports the first departure in [`Validated::degraded`]. The default
/// search uses exterior samples one sampling step beyond the window to
/// bracket elevation maxima near its endpoints. Under strict mode an exterior
/// sample beyond the table is left out, and a crest beside it is found by
/// golden-section search inside the window.
pub fn find_passes_with_validity(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Result<Validated<Vec<SatellitePass>>, PassError> {
    validate_ground_station(ground_station).map_err(map_pass_input)?;
    let validated_options = validate_pass_finder_options(options)?;
    let window_scales = pass_window_time_scales(start_time, end_time)?;
    let gate = Ut1Gate::new(mode);
    admit_pass_window(window_scales, &gate)?;
    let satellite =
        Satellite::from_elements_with_opsmode(elements, opsmode).map_err(refused_by_sgp4)?;

    let passes = find_passes_for_satellite_gated(
        &satellite,
        ground_station,
        start_time,
        end_time,
        validated_options,
        &gate,
    )?;
    finish_pass(&gate, passes)
}

/// Find satellite passes for many pre-parsed SGP4 element sets, serially.
///
/// Result element `i` belongs to `elements[i]`. Valid satellites are scanned
/// independently with the same per-satellite robust step used by
/// [`find_passes`]. An element set SGP4 refuses is the `Err` of its own element,
/// with the error of [`find_passes`], and does not stop the others.
/// When `parallel` is disabled, the parallel entry point is equivalent to this
/// serial iterator.
pub fn find_passes_batch_serial(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Vec<Result<Vec<SatellitePass>, PassError>> {
    find_passes_batch_serial_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`find_passes_batch_serial`] with an explicit SGP4 [`OpsMode`] (the bare
/// function uses [`OpsMode::Improved`], as [`find_passes`] does).
/// When `parallel` is disabled, the parallel entry point is equivalent to this
/// serial implementation.
pub fn find_passes_batch_serial_with_opsmode(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
) -> Vec<Result<Vec<SatellitePass>, PassError>> {
    strict_batch(find_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Serial,
        opsmode,
        ValidityMode::Strict,
    ))
}

/// [`find_passes_batch_serial_with_opsmode`] under an explicit UT1
/// [`ValidityMode`]; each element follows [`find_passes_with_validity`].
pub fn find_passes_batch_serial_with_validity(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<SatellitePass>>, PassError>> {
    find_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Serial,
        opsmode,
        mode,
    )
}

/// Find satellite passes for many pre-parsed SGP4 element sets in parallel.
///
/// This parallelizes independent per-satellite scans. Indexed collection
/// preserves input order, so result element `i` belongs to `elements[i]` and is
/// bit-identical to [`find_passes_batch_serial`] for the same inputs.
pub fn find_passes_batch_parallel(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Vec<Result<Vec<SatellitePass>, PassError>> {
    find_passes_batch_parallel_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`find_passes_batch_parallel`] with an explicit SGP4 [`OpsMode`] (the bare
/// function uses [`OpsMode::Improved`], as [`find_passes`] does).
pub fn find_passes_batch_parallel_with_opsmode(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
) -> Vec<Result<Vec<SatellitePass>, PassError>> {
    strict_batch(find_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Parallel,
        opsmode,
        ValidityMode::Strict,
    ))
}

/// [`find_passes_batch_parallel_with_opsmode`] under an explicit UT1
/// [`ValidityMode`]; each element follows [`find_passes_with_validity`].
pub fn find_passes_batch_parallel_with_validity(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<SatellitePass>>, PassError>> {
    find_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Parallel,
        opsmode,
        mode,
    )
}

fn strict_batch<T>(results: Vec<Result<Validated<T>, PassError>>) -> Vec<Result<T, PassError>> {
    results
        .into_iter()
        .map(|result| result.map(|validated| validated.value))
        .collect()
}

/// Find satellite passes for an already-initialized SGP4 satellite.
///
/// This is the same event-finder-backed pass finder as [`find_passes`], but the
/// caller owns SGP4 initialization. Use this when the satellite was built with
/// an explicit [`OpsMode`] or from a handle that must preserve its initialized
/// state.
pub fn find_passes_for_satellite(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Result<Vec<SatellitePass>, PassError> {
    find_passes_for_satellite_with_validity(
        satellite,
        ground_station,
        start_time,
        end_time,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`find_passes_for_satellite`] under an explicit UT1 [`ValidityMode`], with
/// the same UT1 policy as [`find_passes_with_validity`].
pub fn find_passes_for_satellite_with_validity(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    mode: ValidityMode,
) -> Result<Validated<Vec<SatellitePass>>, PassError> {
    validate_ground_station(ground_station).map_err(map_pass_input)?;
    let validated_options = validate_pass_finder_options(options)?;
    let window_scales = pass_window_time_scales(start_time, end_time)?;
    find_passes_for_satellite_validated(
        satellite,
        ground_station,
        start_time,
        end_time,
        validated_options,
        mode,
        window_scales,
    )
}

fn find_passes_for_satellite_validated(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: ValidatedPassFinderOptions,
    mode: ValidityMode,
    window_scales: [TimeScales; 2],
) -> Result<Validated<Vec<SatellitePass>>, PassError> {
    let gate = Ut1Gate::new(mode);
    admit_pass_window(window_scales, &gate)?;
    let passes = find_passes_for_satellite_gated(
        satellite,
        ground_station,
        start_time,
        end_time,
        options,
        &gate,
    )?;
    finish_pass(&gate, passes)
}

fn find_passes_for_satellite_gated(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: ValidatedPassFinderOptions,
    gate: &Ut1Gate,
) -> Result<Vec<SatellitePass>, PassError> {
    if end_time == start_time {
        return Ok(Vec::new());
    }
    let passes = match options.tol_us {
        None => events::find(
            satellite,
            ground_station,
            start_time,
            end_time,
            options.raw.elevation_mask_deg,
            options.step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64,
            gate,
        ),
        Some(tol_us) => find_passes_by_mask_crossings(
            satellite,
            ground_station,
            start_time,
            end_time,
            options,
            tol_us,
            gate,
        ),
    }?;
    if passes.is_empty() {
        check_window_has_state(satellite, start_time, end_time, options.step_us)?;
    }
    Ok(passes)
}

fn find_passes_by_mask_crossings(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: ValidatedPassFinderOptions,
    tol_us: i64,
    gate: &Ut1Gate,
) -> Result<Vec<SatellitePass>, PassError> {
    let search_step_us = robust_crossing_step_us(
        satellite,
        ground_station,
        options.raw.elevation_mask_deg,
        options.step_us,
    );
    let window_us = end_time.diff_microseconds(start_time) as f64;
    check_pass_search_steps(window_us / search_step_us as f64, || {
        let orbit_step_us = fastest_orbit_fraction_step_us(satellite).unwrap_or(options.step_us);
        excess_steps_field(
            satellite,
            window_us / options.step_us as f64,
            window_us / orbit_step_us as f64,
            perigee_angular_rate_rad_s(satellite).map_or(f64::NAN, |rate| {
                rate * SECONDS_PER_DAY / std::f64::consts::TAU
            }),
        )
    })?;
    let step_seconds = search_step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
    let time_tolerance_seconds = tol_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
    let search = PassSearch {
        satellite,
        ground_station,
        start_time,
        end_time,
        step_us: search_step_us,
        tol_us,
        mask: options.raw.elevation_mask_deg,
        gate,
    };

    let crossings = find_mask_crossings(search, step_seconds, time_tolerance_seconds)?;

    assemble_passes_from_crossings(search, crossings)
}

/// Find satellite passes over a ground station, keeping full-precision event
/// instants.
///
/// Runs the exact same pass search as [`find_passes`], returning each event as
/// a split-Julian-date [`Instant`] in [`TimeScale::Tt`] inside
/// [`ExactSatellitePass`] instead of projecting onto whole microseconds.
pub fn find_exact_passes(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Result<Vec<ExactSatellitePass>, PassError> {
    find_exact_passes_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`find_exact_passes`] with an explicit SGP4 [`OpsMode`].
pub fn find_exact_passes_with_opsmode(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
) -> Result<Vec<ExactSatellitePass>, PassError> {
    find_exact_passes_with_validity(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        opsmode,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`find_exact_passes_with_opsmode`] under an explicit UT1 [`ValidityMode`].
pub fn find_exact_passes_with_validity(
    elements: &ElementSet,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Result<Validated<Vec<ExactSatellitePass>>, PassError> {
    validate_ground_station(ground_station).map_err(map_pass_input)?;
    let validated_options = validate_pass_finder_options(options)?;
    let window_scales = pass_window_time_scales(start_time, end_time)?;
    let gate = Ut1Gate::new(mode);
    admit_pass_window(window_scales, &gate)?;
    let satellite =
        Satellite::from_elements_with_opsmode(elements, opsmode).map_err(refused_by_sgp4)?;

    let passes = find_exact_passes_for_satellite_gated(
        &satellite,
        ground_station,
        start_time,
        end_time,
        validated_options,
        &gate,
    )?;
    finish_pass(&gate, passes)
}

/// Find full-precision satellite passes for many pre-parsed SGP4 element sets,
/// serially.
///
/// Result element `i` belongs to `elements[i]` and matches
/// [`find_exact_passes`]. An element set SGP4 refuses is the `Err` of its own
/// element. When
/// `parallel` is disabled, [`find_exact_passes_batch_parallel`] runs this same
/// serial path.
pub fn find_exact_passes_batch_serial(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Vec<Result<Vec<ExactSatellitePass>, PassError>> {
    find_exact_passes_batch_serial_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`find_exact_passes_batch_serial`] with an explicit SGP4 [`OpsMode`].
pub fn find_exact_passes_batch_serial_with_opsmode(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
) -> Vec<Result<Vec<ExactSatellitePass>, PassError>> {
    strict_batch(find_exact_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Serial,
        opsmode,
        ValidityMode::Strict,
    ))
}

/// [`find_exact_passes_batch_serial_with_opsmode`] under an explicit UT1
/// [`ValidityMode`]; each element follows [`find_exact_passes_with_validity`].
pub fn find_exact_passes_batch_serial_with_validity(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<ExactSatellitePass>>, PassError>> {
    find_exact_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Serial,
        opsmode,
        mode,
    )
}

/// Find full-precision satellite passes for many pre-parsed SGP4 element sets,
/// in parallel.
///
/// Indexed collection preserves input order, so element `i` belongs to
/// `elements[i]` and matches [`find_exact_passes_batch_serial`] bit for bit.
pub fn find_exact_passes_batch_parallel(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Vec<Result<Vec<ExactSatellitePass>, PassError>> {
    find_exact_passes_batch_parallel_with_opsmode(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        OpsMode::Improved,
    )
}

/// [`find_exact_passes_batch_parallel`] with an explicit SGP4 [`OpsMode`].
pub fn find_exact_passes_batch_parallel_with_opsmode(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
) -> Vec<Result<Vec<ExactSatellitePass>, PassError>> {
    strict_batch(find_exact_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Parallel,
        opsmode,
        ValidityMode::Strict,
    ))
}

/// [`find_exact_passes_batch_parallel_with_opsmode`] under an explicit UT1
/// [`ValidityMode`]; each element follows [`find_exact_passes_with_validity`].
pub fn find_exact_passes_batch_parallel_with_validity(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    opsmode: OpsMode,
    mode: ValidityMode,
) -> Vec<Result<Validated<Vec<ExactSatellitePass>>, PassError>> {
    find_exact_passes_batch(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        PassBatchMode::Parallel,
        opsmode,
        mode,
    )
}

/// Find full-precision satellite passes for an already-initialized SGP4
/// satellite.
///
/// Runs the exact same pass search as [`find_passes_for_satellite`], returning
/// each event as a split-Julian-date [`Instant`] in [`TimeScale::Tt`] inside
/// [`ExactSatellitePass`].
pub fn find_exact_passes_for_satellite(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
) -> Result<Vec<ExactSatellitePass>, PassError> {
    find_exact_passes_for_satellite_with_validity(
        satellite,
        ground_station,
        start_time,
        end_time,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`find_exact_passes_for_satellite`] under an explicit UT1 [`ValidityMode`],
/// with the same UT1 policy as [`find_exact_passes_with_validity`].
pub fn find_exact_passes_for_satellite_with_validity(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    mode: ValidityMode,
) -> Result<Validated<Vec<ExactSatellitePass>>, PassError> {
    validate_ground_station(ground_station).map_err(map_pass_input)?;
    let validated_options = validate_pass_finder_options(options)?;
    let window_scales = pass_window_time_scales(start_time, end_time)?;
    find_exact_passes_for_satellite_validated(
        satellite,
        ground_station,
        start_time,
        end_time,
        validated_options,
        mode,
        window_scales,
    )
}

fn find_exact_passes_for_satellite_validated(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: ValidatedPassFinderOptions,
    mode: ValidityMode,
    window_scales: [TimeScales; 2],
) -> Result<Validated<Vec<ExactSatellitePass>>, PassError> {
    let gate = Ut1Gate::new(mode);
    admit_pass_window(window_scales, &gate)?;
    let passes = find_exact_passes_for_satellite_gated(
        satellite,
        ground_station,
        start_time,
        end_time,
        options,
        &gate,
    )?;
    finish_pass(&gate, passes)
}

fn find_exact_passes_for_satellite_gated(
    satellite: &Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: ValidatedPassFinderOptions,
    gate: &Ut1Gate,
) -> Result<Vec<ExactSatellitePass>, PassError> {
    if end_time == start_time {
        return Ok(Vec::new());
    }
    if options.tol_us.is_none() {
        let passes = events::find_exact(
            satellite,
            ground_station,
            start_time,
            end_time,
            options.raw.elevation_mask_deg,
            options.step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64,
            gate,
        )?;
        if passes.is_empty() {
            check_window_has_state(satellite, start_time, end_time, options.step_us)?;
        }
        return Ok(passes
            .into_iter()
            .map(events::ExactEventPass::into_exact_satellite_pass)
            .collect());
    }
    let passes = find_passes_for_satellite_gated(
        satellite,
        ground_station,
        start_time,
        end_time,
        options,
        gate,
    )?;
    Ok(passes
        .into_iter()
        .map(|pass| ExactSatellitePass {
            aos: utc_instant_to_exact_instant(pass.aos),
            los: utc_instant_to_exact_instant(pass.los),
            culmination: utc_instant_to_exact_instant(pass.culmination),
            max_elevation_deg: pass.max_elevation_deg,
        })
        .collect())
}

fn find_mask_crossings(
    search: PassSearch<'_>,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<CrossingEvent>, PassError> {
    let total_us = search.end_time.diff_microseconds(search.start_time);
    find_segmented_crossings(
        search,
        total_us,
        search.step_us,
        step_seconds,
        time_tolerance_seconds,
    )
    .map_err(map_event_finder_input)
}

fn find_segmented_crossings<P>(
    predicate: P,
    total_us: i64,
    step_us: i64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<CrossingEvent>, EventFinderError>
where
    P: ScalarEventPredicate + Copy,
{
    if total_us <= 0 {
        return Ok(Vec::new());
    }

    let segment_steps = event_finder_segment_steps(total_us, step_us, step_seconds);
    if total_us <= max_event_finder_segment_us(step_us, segment_steps) {
        return find_crossings_in_offsets(
            predicate,
            0,
            total_us,
            step_seconds,
            time_tolerance_seconds,
        );
    }

    let stride_us = event_finder_segment_stride_us(step_us, segment_steps);
    let mut crossings = Vec::new();
    let mut segment_start_us = 0;

    while segment_start_us < total_us {
        let owned_end_us = segment_start_us.saturating_add(stride_us).min(total_us);
        // Scan one step past the owned range so exact samples at artificial
        // segment boundaries keep the same left/right context as an unsegmented
        // EventFinder scan.
        let finder_end_us = if owned_end_us < total_us {
            owned_end_us.saturating_add(step_us).min(total_us)
        } else {
            owned_end_us
        };
        let segment_crossings = find_crossings_in_offsets(
            predicate,
            segment_start_us,
            finder_end_us,
            step_seconds,
            time_tolerance_seconds,
        )?;

        for crossing in segment_crossings {
            if crossing_is_in_owned_segment(crossing, segment_start_us, owned_end_us)
                && crossing_preserves_truncated_plateau(
                    predicate,
                    crossing,
                    finder_end_us,
                    total_us,
                    step_us,
                )
            {
                crossings.push(crossing);
            }
        }

        if owned_end_us >= total_us {
            break;
        }
        segment_start_us = owned_end_us;
    }

    Ok(crossings)
}

fn find_crossings_in_offsets<P>(
    predicate: P,
    start_offset_us: i64,
    end_offset_us: i64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<CrossingEvent>, EventFinderError>
where
    P: ScalarEventPredicate,
{
    EventFinder::new(
        offset_seconds(start_offset_us),
        offset_seconds(end_offset_us),
        step_seconds,
        time_tolerance_seconds,
    )
    .and_then(|finder| finder.find_crossings(predicate, 0.0))
}

fn find_segmented_extrema<P>(
    predicate: P,
    total_us: i64,
    step_us: i64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<ExtremumEvent>, EventFinderError>
where
    P: ScalarEventPredicate + Copy,
{
    if total_us <= 0 {
        return Ok(Vec::new());
    }

    let segment_steps = event_finder_segment_steps(total_us, step_us, step_seconds);
    if total_us <= max_event_finder_segment_us(step_us, segment_steps) {
        return find_extrema_in_offsets(
            predicate,
            0,
            total_us,
            step_seconds,
            time_tolerance_seconds,
        );
    }

    let stride_us = event_finder_segment_stride_us(step_us, segment_steps);
    let mut extrema = Vec::new();
    let mut segment_start_us = 0;

    while segment_start_us < total_us {
        let owned_end_us = segment_start_us.saturating_add(stride_us).min(total_us);
        let finder_end_us = if owned_end_us < total_us {
            owned_end_us.saturating_add(step_us).min(total_us)
        } else {
            owned_end_us
        };
        let segment_extrema = find_extrema_in_offsets(
            predicate,
            segment_start_us,
            finder_end_us,
            step_seconds,
            time_tolerance_seconds,
        )?;

        for extremum in segment_extrema {
            if extremum_is_in_owned_segment(extremum, segment_start_us, owned_end_us) {
                extrema.push(extremum);
            }
        }

        if owned_end_us >= total_us {
            break;
        }
        segment_start_us = owned_end_us;
    }

    Ok(extrema)
}

fn find_extrema_in_offsets<P>(
    predicate: P,
    start_offset_us: i64,
    end_offset_us: i64,
    step_seconds: f64,
    time_tolerance_seconds: f64,
) -> Result<Vec<ExtremumEvent>, EventFinderError>
where
    P: ScalarEventPredicate,
{
    EventFinder::new(
        offset_seconds(start_offset_us),
        offset_seconds(end_offset_us),
        step_seconds,
        time_tolerance_seconds,
    )
    .and_then(|finder| finder.find_extrema(predicate))
}

/// Steps in one piece of a scan of `total_us`: the most one [`EventFinder`]
/// takes, or one fewer when rounding the ends of a piece to seconds puts its
/// quotient by the step above that.
fn event_finder_segment_steps(total_us: i64, step_us: i64, step_seconds: f64) -> i64 {
    let limit = EVENT_FINDER_COARSE_SAMPLE_LIMIT;
    let fits = |start_us: i64, end_us: i64| {
        let duration_seconds = offset_seconds(end_us) - offset_seconds(start_us);
        (duration_seconds / step_seconds).ceil() <= limit as f64
    };
    let segment_us = max_event_finder_segment_us(step_us, limit);
    let stride_us = event_finder_segment_stride_us(step_us, limit);
    let mut start_us = 0_i64;
    loop {
        let end_us = start_us.saturating_add(segment_us).min(total_us);
        if !fits(start_us, end_us) {
            return limit - 1;
        }
        if end_us >= total_us {
            return limit;
        }
        start_us = start_us.saturating_add(stride_us);
    }
}

fn max_event_finder_segment_us(step_us: i64, segment_steps: i64) -> i64 {
    step_us.saturating_mul(segment_steps)
}

fn event_finder_segment_stride_us(step_us: i64, segment_steps: i64) -> i64 {
    step_us.saturating_mul(segment_steps - 1).max(1)
}

fn crossing_is_in_owned_segment(
    crossing: CrossingEvent,
    segment_start_us: i64,
    owned_end_us: i64,
) -> bool {
    let crossing_us = (crossing.time_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor() as i64;
    let after_start = segment_start_us == 0 || crossing_us > segment_start_us;
    after_start && crossing_us <= owned_end_us
}

fn crossing_preserves_truncated_plateau<P>(
    predicate: P,
    crossing: CrossingEvent,
    finder_end_us: i64,
    total_us: i64,
    step_us: i64,
) -> bool
where
    P: ScalarEventPredicate + Copy,
{
    if crossing.value - crossing.threshold != 0.0 || finder_end_us >= total_us {
        return true;
    }

    let crossing_us = (crossing.time_seconds * MICROSECONDS_PER_SECOND_I64 as f64).round() as i64;
    if crossing_us > finder_end_us
        || !coarse_zero_run_reaches_offset(
            predicate,
            crossing_us,
            finder_end_us,
            step_us,
            crossing.threshold,
        )
    {
        return true;
    }

    match first_nonzero_coarse_value_after(
        predicate,
        finder_end_us,
        total_us,
        step_us,
        crossing.threshold,
    ) {
        Some(right) => plateau_direction_reaches_opposite_side(crossing.direction, right),
        None => true,
    }
}

fn coarse_zero_run_reaches_offset<P>(
    predicate: P,
    start_us: i64,
    end_us: i64,
    step_us: i64,
    threshold: f64,
) -> bool
where
    P: ScalarEventPredicate + Copy,
{
    let mut offset_us = start_us;
    loop {
        if predicate.value_at(offset_seconds(offset_us)) - threshold != 0.0 {
            return false;
        }
        if offset_us >= end_us {
            return true;
        }
        let Some(next_offset_us) = next_coarse_sample_offset_us(offset_us, end_us, step_us) else {
            return true;
        };
        offset_us = next_offset_us;
    }
}

fn first_nonzero_coarse_value_after<P>(
    predicate: P,
    start_us: i64,
    end_us: i64,
    step_us: i64,
    threshold: f64,
) -> Option<f64>
where
    P: ScalarEventPredicate + Copy,
{
    let mut offset_us = start_us;
    while let Some(next_offset_us) = next_coarse_sample_offset_us(offset_us, end_us, step_us) {
        let value = predicate.value_at(offset_seconds(next_offset_us)) - threshold;
        if value != 0.0 {
            return Some(value);
        }
        offset_us = next_offset_us;
    }
    None
}

fn next_coarse_sample_offset_us(offset_us: i64, end_us: i64, step_us: i64) -> Option<i64> {
    if offset_us >= end_us {
        return None;
    }
    let next_offset_us = offset_us.saturating_add(step_us).min(end_us);
    (next_offset_us > offset_us).then_some(next_offset_us)
}

fn plateau_direction_reaches_opposite_side(direction: CrossingDirection, right_value: f64) -> bool {
    match direction {
        CrossingDirection::Rising => right_value > 0.0,
        CrossingDirection::Falling => right_value < 0.0,
    }
}

fn extremum_is_in_owned_segment(
    extremum: ExtremumEvent,
    segment_start_us: i64,
    owned_end_us: i64,
) -> bool {
    let extremum_us = (extremum.time_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor() as i64;
    let after_start = segment_start_us == 0 || extremum_us > segment_start_us;
    after_start && extremum_us <= owned_end_us
}

fn offset_seconds(offset_us: i64) -> f64 {
    offset_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64
}

#[derive(Debug, Clone, Copy)]
enum PassBatchMode {
    Serial,
    Parallel,
}

#[derive(Debug, Clone, Copy)]
struct ValidatedPassFinderOptions {
    raw: PassFinderOptions,
    step_us: i64,
    /// `None` selects the orbital-period search.
    tol_us: Option<i64>,
}

#[allow(clippy::too_many_arguments)]
fn find_passes_batch(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    mode: PassBatchMode,
    opsmode: OpsMode,
    validity: ValidityMode,
) -> Vec<Result<Validated<Vec<SatellitePass>>, PassError>> {
    find_passes_batch_with(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        mode,
        opsmode,
        validity,
        find_passes_for_satellite_validated,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_exact_passes_batch(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    mode: PassBatchMode,
    opsmode: OpsMode,
    validity: ValidityMode,
) -> Vec<Result<Validated<Vec<ExactSatellitePass>>, PassError>> {
    find_passes_batch_with(
        elements,
        ground_station,
        start_time,
        end_time,
        options,
        mode,
        opsmode,
        validity,
        find_exact_passes_for_satellite_validated,
    )
}

type SinglePassFinder<T> = fn(
    &Satellite,
    GroundStation,
    UtcInstant,
    UtcInstant,
    ValidatedPassFinderOptions,
    ValidityMode,
    [TimeScales; 2],
) -> Result<Validated<Vec<T>>, PassError>;

#[allow(clippy::too_many_arguments)]
fn find_passes_batch_with<T: Clone + Send>(
    elements: &[ElementSet],
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    options: PassFinderOptions,
    mode: PassBatchMode,
    opsmode: OpsMode,
    validity: ValidityMode,
    find_one: SinglePassFinder<T>,
) -> Vec<Result<Validated<Vec<T>>, PassError>> {
    if elements.is_empty() {
        return Vec::new();
    }
    if let Err(error) = validate_ground_station(ground_station).map_err(map_pass_input) {
        return vec![Err(error); elements.len()];
    }
    let validated_options = match validate_pass_finder_options(options) {
        Ok(validated) => validated,
        Err(error) => return vec![Err(error); elements.len()],
    };
    let window_scales = match pass_window_time_scales(start_time, end_time) {
        Ok(scales) => scales,
        Err(error) => return vec![Err(error); elements.len()],
    };
    // Strict refuses a window outside the UT1 table for every element.
    let window_gate = Ut1Gate::new(validity);
    if let Err(error) =
        admit_pass_window(window_scales, &window_gate).and_then(|()| finish_pass(&window_gate, ()))
    {
        return vec![Err(error); elements.len()];
    }

    let mut results = Vec::with_capacity(elements.len());
    let mut valid_indices = Vec::new();
    let mut satellites = Vec::new();
    for (index, element_set) in elements.iter().enumerate() {
        match Satellite::from_elements_with_opsmode(element_set, opsmode) {
            Ok(satellite) => {
                valid_indices.push(index);
                satellites.push(satellite);
                // Replaced by the result of the search below.
                results.push(finish_pass(&window_gate, Vec::new()));
            }
            Err(error) => results.push(Err(refused_by_sgp4(error))),
        }
    }
    if satellites.is_empty() {
        return results;
    }

    let valid_results = match mode {
        PassBatchMode::Serial => satellites
            .iter()
            .map(|satellite| {
                find_one(
                    satellite,
                    ground_station,
                    start_time,
                    end_time,
                    validated_options,
                    validity,
                    window_scales,
                )
            })
            .collect::<Vec<_>>(),
        PassBatchMode::Parallel => {
            #[cfg(feature = "parallel")]
            let satellites = satellites.par_iter();
            #[cfg(not(feature = "parallel"))]
            let satellites = satellites.iter();
            satellites
                .map(|satellite| {
                    find_one(
                        satellite,
                        ground_station,
                        start_time,
                        end_time,
                        validated_options,
                        validity,
                        window_scales,
                    )
                })
                .collect::<Vec<_>>()
        }
    };
    for (index, result) in valid_indices.into_iter().zip(valid_results) {
        results[index] = result;
    }

    results
}

fn assemble_passes_from_crossings(
    search: PassSearch<'_>,
    crossings: Vec<CrossingEvent>,
) -> Result<Vec<SatellitePass>, PassError> {
    let mut aos = if search.window_start_is_inside_pass(&crossings) {
        Some(search.start_time)
    } else {
        None
    };
    let mut passes = Vec::new();

    for crossing in crossings {
        let crossing_time = search.refine_event_mask_crossing_to_utc(crossing.time_seconds);
        match crossing.direction {
            CrossingDirection::Rising => {
                if aos.is_none() {
                    aos = Some(crossing_time);
                }
            }
            CrossingDirection::Falling => {
                if let Some(rise) = aos.take() {
                    let set = crossing_time;
                    let (culmination, max_elevation_deg) = find_culmination(
                        search.satellite,
                        search.ground_station,
                        rise,
                        set,
                        search.step_us,
                        search.tol_us,
                        (search.start_time, search.end_time),
                        search.gate,
                    )?;
                    passes.push(SatellitePass {
                        aos: rise,
                        los: set,
                        culmination,
                        max_elevation_deg,
                    });
                }
            }
        }
    }

    Ok(passes)
}

fn validate_pass_prediction_options(options: PassPredictionOptions) -> Result<i64, PassError> {
    validate_elevation_threshold(options.min_elevation_deg, "min_elevation_deg")
        .map_err(map_pass_input)?;
    validate_pass_step_seconds(options.step_seconds)
}

/// Refuse a pass search of more than [`MAX_PASS_SEARCH_STEPS`] steps, or of a
/// number of steps that is not finite. `field` names the input that causes it.
fn check_pass_search_steps(
    steps: f64,
    field: impl FnOnce() -> &'static str,
) -> Result<(), PassError> {
    if steps <= MAX_PASS_SEARCH_STEPS {
        Ok(())
    } else {
        Err(invalid_pass_input(field(), "too many samples"))
    }
}

/// The input to name when a pass search with an automatic step takes too many
/// steps. `requested_steps` and `orbit_steps` are the steps in the window at the
/// caller's coarse step and at the step the orbit asks for; when neither is too
/// many, the elevation mask set the step. `fastest_rev_per_day` is the angular
/// rate the orbit's step follows.
fn excess_steps_field(
    satellite: &Satellite,
    requested_steps: f64,
    orbit_steps: f64,
    fastest_rev_per_day: f64,
) -> &'static str {
    if requested_steps > MAX_PASS_SEARCH_STEPS {
        "coarse_step_seconds"
    } else if orbit_steps <= MAX_PASS_SEARCH_STEPS {
        "elevation_mask_deg"
    } else if fastest_rev_per_day <= MAX_ORBITAL_RATE_REV_PER_DAY {
        "end_time"
    } else if mean_motion_rev_per_day(satellite) <= MAX_ORBITAL_RATE_REV_PER_DAY {
        "eccentricity"
    } else {
        "mean_motion_rev_per_day"
    }
}

fn mean_motion_rev_per_day(satellite: &Satellite) -> f64 {
    1440.0 * (satellite.mean_motion_rad_per_min() / core::f64::consts::TAU)
}

/// Zero selects the orbital-period search; a positive value a fixed step.
fn validate_pass_step_seconds(step_seconds: i64) -> Result<i64, PassError> {
    if step_seconds != 0 {
        validate::positive_step(step_seconds as f64, "step_seconds").map_err(map_pass_input)?;
    }
    Ok(step_seconds)
}

fn validate_pass_finder_options(
    options: PassFinderOptions,
) -> Result<ValidatedPassFinderOptions, PassError> {
    validate_elevation_threshold(options.elevation_mask_deg, "elevation_mask_deg")
        .map_err(map_pass_input)?;
    let step_us = positive_seconds_to_microseconds(
        options.coarse_step_seconds,
        "coarse_step_seconds",
        false,
    )?;
    // Zero, of either sign, selects the orbital-period search.
    let tol_us = if options.time_tolerance_seconds == 0.0 {
        None
    } else {
        Some(positive_seconds_to_microseconds(
            options.time_tolerance_seconds,
            "time_tolerance_seconds",
            true,
        )?)
    };
    Ok(ValidatedPassFinderOptions {
        raw: options,
        step_us,
        tol_us,
    })
}

fn robust_crossing_step_us(
    satellite: &Satellite,
    ground_station: GroundStation,
    elevation_mask_deg: f64,
    requested_step_us: i64,
) -> i64 {
    let orbit_step_us = fastest_orbit_fraction_step_us(satellite).unwrap_or(requested_step_us);
    let geometry_step_us = mask_geometry_step_us(satellite, ground_station, elevation_mask_deg)
        .unwrap_or(requested_step_us);
    requested_step_us
        .min(orbit_step_us)
        .min(geometry_step_us)
        .max(1)
}

fn fastest_orbit_fraction_step_us(satellite: &Satellite) -> Option<i64> {
    let perigee_rate_rad_s = perigee_angular_rate_rad_s(satellite)?;
    let fastest_rev_seconds = std::f64::consts::TAU / perigee_rate_rad_s;
    let samples_per_fastest_rev = if fastest_rev_seconds >= ROBUST_CROSSING_SLOW_ORBIT_SECONDS {
        ROBUST_CROSSING_SLOW_SAMPLES_PER_FASTEST_REV
    } else {
        ROBUST_CROSSING_FAST_SAMPLES_PER_FASTEST_REV
    };
    let step_seconds = fastest_rev_seconds / samples_per_fastest_rev;
    if !(step_seconds.is_finite() && step_seconds > 0.0) {
        return None;
    }

    Some((step_seconds * MICROSECONDS_PER_SECOND_I64 as f64).round() as i64)
}

fn perigee_angular_rate_rad_s(satellite: &Satellite) -> Option<f64> {
    let mean_motion_rad_s = satellite.mean_motion_rad_per_min() / 60.0;
    let eccentricity = satellite.eccentricity();
    if !(mean_motion_rad_s.is_finite()
        && mean_motion_rad_s > 0.0
        && eccentricity.is_finite()
        && (0.0..1.0).contains(&eccentricity))
    {
        return None;
    }

    let one_minus_e = 1.0 - eccentricity;
    let perigee_rate_rad_s =
        mean_motion_rad_s * (1.0 + eccentricity).sqrt() / libm::pow(one_minus_e, 1.5);
    if !(perigee_rate_rad_s.is_finite() && perigee_rate_rad_s > 0.0) {
        return None;
    }

    Some(perigee_rate_rad_s)
}

fn mask_geometry_step_us(
    satellite: &Satellite,
    ground_station: GroundStation,
    elevation_mask_deg: f64,
) -> Option<i64> {
    let station_radius_km = station_geocentric_radius_km(ground_station)?;
    let perigee_radius_km = orbit_perigee_radius_km(satellite)?;
    if perigee_radius_km <= station_radius_km {
        return None;
    }

    let mask_rad = elevation_mask_deg.to_radians();
    if !(mask_rad.is_finite() && mask_rad < std::f64::consts::FRAC_PI_2) {
        return None;
    }
    let access_half_angle_rad =
        elevation_mask_central_angle_rad(station_radius_km, perigee_radius_km, mask_rad)?;
    let perigee_rate_rad_s = perigee_angular_rate_rad_s(satellite)?;
    let station_lat_rad = ground_station.latitude_deg.to_radians();
    if !station_lat_rad.is_finite() {
        return None;
    }
    let station_spin_rad_s = OMEGA_E_DOT_RAD_S * libm::cos(station_lat_rad).abs();
    let relative_rate_rad_s = perigee_rate_rad_s + station_spin_rad_s;
    if !(relative_rate_rad_s.is_finite() && relative_rate_rad_s > 0.0) {
        return None;
    }

    let dwell_seconds = 2.0 * access_half_angle_rad / relative_rate_rad_s;
    let step_seconds = dwell_seconds / ROBUST_CROSSING_MASK_DWELL_SAMPLES;
    if !(step_seconds.is_finite() && step_seconds > 0.0) {
        return None;
    }

    Some(((step_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor() as i64).max(1))
}

fn orbit_perigee_radius_km(satellite: &Satellite) -> Option<f64> {
    let mean_motion_rad_s = satellite.mean_motion_rad_per_min() / 60.0;
    let eccentricity = satellite.eccentricity();
    if !(mean_motion_rad_s.is_finite()
        && mean_motion_rad_s > 0.0
        && eccentricity.is_finite()
        && (0.0..1.0).contains(&eccentricity))
    {
        return None;
    }

    let semi_major_axis_km = libm::cbrt(GM_EARTH_KM3_S2 / (mean_motion_rad_s * mean_motion_rad_s));
    let perigee_radius_km = semi_major_axis_km * (1.0 - eccentricity);
    if !(perigee_radius_km.is_finite() && perigee_radius_km > 0.0) {
        return None;
    }

    Some(perigee_radius_km)
}

fn station_geocentric_radius_km(ground_station: GroundStation) -> Option<f64> {
    if !(ground_station.latitude_deg.is_finite()
        && ground_station.longitude_deg.is_finite()
        && ground_station.altitude_m.is_finite())
    {
        return None;
    }

    let (x, y, z) = geodetic_to_itrs(
        ground_station.latitude_deg,
        ground_station.longitude_deg,
        ground_station.altitude_m / 1000.0,
    )
    .ok()?;
    let radius_km = (x * x + y * y + z * z).sqrt();
    if !(radius_km.is_finite() && radius_km > 0.0) {
        return None;
    }

    Some(radius_km)
}

fn elevation_mask_central_angle_rad(
    station_radius_km: f64,
    satellite_radius_km: f64,
    elevation_mask_rad: f64,
) -> Option<f64> {
    let radius_ratio = station_radius_km / satellite_radius_km;
    if !(radius_ratio.is_finite() && (0.0..1.0).contains(&radius_ratio)) {
        return None;
    }

    let sin_mask = libm::sin(elevation_mask_rad);
    let cos_mask = libm::cos(elevation_mask_rad);
    let cos_mask_squared = cos_mask * cos_mask;
    let horizon_term = 1.0 - radius_ratio * radius_ratio * cos_mask_squared;
    if horizon_term < 0.0 {
        return None;
    }

    let cos_central_angle = radius_ratio * cos_mask_squared + sin_mask * horizon_term.sqrt();
    let central_angle = libm::acos(cos_central_angle.clamp(-1.0, 1.0));
    if !(central_angle.is_finite() && central_angle > 0.0) {
        return None;
    }

    Some(central_angle)
}

fn positive_seconds_to_microseconds(
    seconds: f64,
    field: &'static str,
    round_submicrosecond_to_one: bool,
) -> Result<i64, PassError> {
    let seconds = validate::positive_step(seconds, field).map_err(map_pass_input)?;
    let max_seconds = (i64::MAX / MICROSECONDS_PER_SECOND_I64) as f64;
    if seconds > max_seconds {
        return Err(invalid_pass_input(field, "out of range"));
    }

    let microseconds = (seconds * MICROSECONDS_PER_SECOND_I64 as f64).round();
    if round_submicrosecond_to_one && microseconds < 1.0 {
        return Ok(1);
    }
    validate::positive_step(microseconds, field).map_err(map_pass_input)?;
    Ok(microseconds as i64)
}

fn validate_ground_station(ground_station: GroundStation) -> Result<(), validate::FieldError> {
    validate::finite_in_range(
        ground_station.latitude_deg,
        -90.0,
        90.0,
        "ground_station.latitude_deg",
    )?;
    validate::finite_in_range(
        ground_station.longitude_deg,
        -180.0,
        180.0,
        "ground_station.longitude_deg",
    )?;
    validate::finite(ground_station.altitude_m, "ground_station.altitude_m")?;
    Ok(())
}

fn validate_elevation_threshold(
    elevation_deg: f64,
    field: &'static str,
) -> Result<(), validate::FieldError> {
    validate::finite_in_range(elevation_deg, -90.0, 90.0, field)?;
    Ok(())
}

fn time_scales_for_look_angle(
    datetime: UtcInstant,
    gate: &Ut1Gate,
) -> Result<TimeScales, LookAngleError> {
    let ts = time_scales_from_instant(datetime).ok_or(LookAngleError::InvalidInput {
        field: "datetime",
        reason: "invalid UTC instant",
    })?;
    Ok(gate.admit(ts)?)
}

fn time_scales_for_pass(datetime: UtcInstant, gate: &Ut1Gate) -> Result<TimeScales, PassError> {
    let ts = time_scales_from_instant(datetime).ok_or(PassError::InvalidInput {
        field: "datetime",
        reason: "invalid UTC instant",
    })?;
    gate.admit(ts).map_err(pass_frame_error)
}

fn time_scales_from_instant(datetime: UtcInstant) -> Option<TimeScales> {
    let c = datetime.components();
    TimeScales::from_utc_instant_label(
        c.year,
        c.month,
        c.day,
        c.hour,
        c.minute,
        c.second as f64 + c.microsecond as f64 / 1_000_000.0,
    )
    .ok()
}

fn validate_look_angle(look: LookAngle) -> Result<LookAngle, LookAngleError> {
    validate::finite(look.azimuth_deg, "azimuth_deg").map_err(map_look_angle_input)?;
    validate::finite(look.elevation_deg, "elevation_deg").map_err(map_look_angle_input)?;
    validate::finite(look.range_km, "range_km").map_err(map_look_angle_input)?;
    Ok(look)
}

fn map_look_angle_input(error: validate::FieldError) -> LookAngleError {
    LookAngleError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

/// What [`PassError::InvalidInput`] says about an SGP4 error code, by code from 1.
const SGP4_CODE_REASONS: [&str; 6] = [
    "SGP4 error 1: mean elements out of range",
    "SGP4 error 2: mean motion not positive",
    "SGP4 error 3: perturbed elements out of range",
    "SGP4 error 4: negative semi-latus rectum",
    "SGP4 error 5: epoch elements are sub-orbital",
    "SGP4 error 6: satellite has decayed",
];

/// The pass error for elements SGP4 refuses: the input it names, or `elements`
/// with its error code.
fn refused_by_sgp4(error: Sgp4Error) -> PassError {
    let (field, reason) = match error {
        Sgp4Error::InvalidInput { field, kind } => (field, kind.label()),
        Sgp4Error::Sgp4 { code } => (
            ELEMENTS_FIELD,
            usize::try_from(code)
                .ok()
                .and_then(|code| SGP4_CODE_REASONS.get(code.checked_sub(1)?))
                .copied()
                .unwrap_or("unknown SGP4 error"),
        ),
        Sgp4Error::NonFiniteOutput { .. } => (ELEMENTS_FIELD, "SGP4 state not finite"),
        Sgp4Error::InvalidTle(_) => (ELEMENTS_FIELD, "invalid TLE"),
        Sgp4Error::ResonanceStepBudget { .. } => (ELEMENTS_FIELD, "too many SGP4 resonance steps"),
    };
    invalid_pass_input(field, reason)
}

fn map_pass_input(error: validate::FieldError) -> PassError {
    invalid_pass_input(error.field(), error.reason())
}

fn invalid_pass_input(field: &'static str, reason: &'static str) -> PassError {
    PassError::InvalidInput { field, reason }
}

/// The time scales of the window ends, refusing an end before the start.
fn pass_window_time_scales(
    start: UtcInstant,
    end: UtcInstant,
) -> Result<[TimeScales; 2], PassError> {
    let scales = [
        start.time_scales_or_error().map_err(pass_frame_error)?,
        end.time_scales_or_error().map_err(pass_frame_error)?,
    ];
    check_window_order(start, end).map_err(map_event_finder_input)?;
    Ok(scales)
}

fn admit_pass_window(window_scales: [TimeScales; 2], gate: &Ut1Gate) -> Result<(), PassError> {
    for scales in window_scales {
        gate.admit(scales).map_err(pass_frame_error)?;
    }
    Ok(())
}

/// A search result under the call's UT1 policy.
fn finish_pass<T>(gate: &Ut1Gate, value: T) -> Result<Validated<T>, PassError> {
    gate.finish(value).map_err(pass_frame_error)
}

fn pass_frame_error(error: FrameTransformError) -> PassError {
    match error {
        FrameTransformError::Ut1OutsideCoverage { reason } => PassError::Ut1OutsideCoverage(reason),
        FrameTransformError::InvalidInput { field, reason } => invalid_pass_input(field, reason),
    }
}

fn map_event_finder_input(error: EventFinderError) -> PassError {
    match error {
        EventFinderError::InvalidInput { field, reason } => {
            PassError::InvalidInput { field, reason }
        }
        EventFinderError::Ut1OutsideCoverage(reason) => PassError::Ut1OutsideCoverage(reason),
    }
}

fn instant_in_window(start: UtcInstant, end: UtcInstant, offset_seconds: f64) -> UtcInstant {
    let offset_us = (offset_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor() as i64;
    start.add_microseconds(offset_us.clamp(0, end.diff_microseconds(start)))
}

#[derive(Debug, Clone, Copy)]
struct PassSearch<'a> {
    satellite: &'a Satellite,
    ground_station: GroundStation,
    start_time: UtcInstant,
    end_time: UtcInstant,
    step_us: i64,
    tol_us: i64,
    mask: f64,
    gate: &'a Ut1Gate,
}

impl ScalarEventPredicate for PassSearch<'_> {
    fn value_at(&self, offset_seconds: f64) -> f64 {
        self.masked_elevation_at(instant_in_window(
            self.start_time,
            self.end_time,
            offset_seconds,
        ))
    }
}

impl PassSearch<'_> {
    fn window_start_is_inside_pass(&self, crossings: &[CrossingEvent]) -> bool {
        match self.masked_elevation_at(self.start_time).partial_cmp(&0.0) {
            Some(core::cmp::Ordering::Greater) => true,
            Some(core::cmp::Ordering::Equal) => crossings.first().is_some_and(|crossing| {
                if crossing.time_seconds == 0.0 {
                    crossing.direction == CrossingDirection::Rising
                } else {
                    crossing.direction == CrossingDirection::Falling
                }
            }),
            _ => false,
        }
    }

    fn masked_elevation_at(&self, datetime: UtcInstant) -> f64 {
        elevation_at(self.satellite, datetime, self.ground_station, self.gate) - self.mask
    }

    fn refine_event_mask_crossing_to_utc(&self, crossing_time_seconds: f64) -> UtcInstant {
        let total_us = self.end_time.diff_microseconds(self.start_time);
        let crossing_us = ((crossing_time_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor()
            as i64)
            .clamp(0, total_us);
        let mut low_offset = (crossing_us / self.step_us) * self.step_us;
        if low_offset >= total_us && total_us > 0 {
            low_offset = ((total_us - 1) / self.step_us) * self.step_us;
        }
        let mut high_offset = low_offset.saturating_add(self.step_us).min(total_us);
        if high_offset == low_offset && low_offset > 0 {
            low_offset = low_offset.saturating_sub(self.step_us);
            high_offset = low_offset.saturating_add(self.step_us).min(total_us);
        }

        if let Some(refined) = self.refine_mask_crossing_in_offsets(low_offset, high_offset) {
            return refined;
        }

        let previous_low = low_offset.saturating_sub(self.step_us).max(0);
        if previous_low < low_offset {
            if let Some(refined) = self.refine_mask_crossing_in_offsets(previous_low, low_offset) {
                return refined;
            }
        }

        instant_in_window(self.start_time, self.end_time, crossing_time_seconds)
    }

    fn refine_mask_crossing_in_offsets(
        &self,
        low_offset_us: i64,
        high_offset_us: i64,
    ) -> Option<UtcInstant> {
        if low_offset_us == high_offset_us {
            return None;
        }

        let low = self.start_time.add_microseconds(low_offset_us);
        let high = self.start_time.add_microseconds(high_offset_us);
        let value_low = self.masked_elevation_at(low);
        let value_high = self.masked_elevation_at(high);
        if !sign_change_bracketed(value_low, value_high).unwrap_or(false) {
            return None;
        }

        bisect_crossing_until(
            low,
            high,
            |dt| self.masked_elevation_at(dt),
            midpoint_instant,
            |lo, hi| hi.diff_microseconds(lo) <= self.tol_us,
        )
        .ok()
    }
}

/// Elevation rate (deg/s) at `dt` with half-step `h_us`, never probing outside
/// `window` (the search window).
///
/// A central difference where both probes lie in the window; a one-sided
/// difference of step `h_us` at an edge where one probe would leave it; the
/// secant across the window if both would. The search then never evaluates an
/// instant the caller did not ask about, so a window inside the UT1 table is
/// never refused for a probe just past its end.
fn elevation_rate<F>(
    elevation_at_time: &F,
    dt: UtcInstant,
    h_us: i64,
    window: (UtcInstant, UtcInstant),
) -> f64
where
    F: Fn(UtcInstant) -> f64 + ?Sized,
{
    let (start, end) = window;
    let plus_t = dt.add_microseconds(h_us);
    let minus_t = dt.add_microseconds(-h_us);
    let seconds = |us: i64| us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
    match (minus_t < start, plus_t > end) {
        (false, false) => {
            let plus = elevation_at_time(plus_t);
            let minus = elevation_at_time(minus_t);
            (plus - minus) / (2.0 * seconds(h_us))
        }
        (true, false) => (elevation_at_time(plus_t) - elevation_at_time(dt)) / seconds(h_us),
        (false, true) => (elevation_at_time(dt) - elevation_at_time(minus_t)) / seconds(h_us),
        (true, true) => {
            let span_us = end.diff_microseconds(start);
            if span_us <= 0 {
                return 0.0;
            }
            (elevation_at_time(end) - elevation_at_time(start)) / seconds(span_us)
        }
    }
}

/// Find the maximum elevation between AOS and LOS through the shared extrema
/// finder, and in the first and last sampling step through the elevation rate. For
/// a partial pass with no interior peak, return the higher endpoint.
#[allow(clippy::too_many_arguments)]
fn find_culmination(
    satellite: &Satellite,
    ground_station: GroundStation,
    aos: UtcInstant,
    los: UtcInstant,
    step_us: i64,
    tol_us: i64,
    window: (UtcInstant, UtcInstant),
    gate: &Ut1Gate,
) -> Result<(UtcInstant, f64), PassError> {
    find_culmination_with(aos, los, step_us, tol_us, window, |dt| {
        elevation_at(satellite, dt, ground_station, gate)
    })
}

/// The culmination between `aos` and `los`, evaluating elevation only inside
/// `window` (the search window, which contains `[aos, los]`).
fn find_culmination_with<F>(
    aos: UtcInstant,
    los: UtcInstant,
    step_us: i64,
    tol_us: i64,
    window: (UtcInstant, UtcInstant),
    elevation_at_time: F,
) -> Result<(UtcInstant, f64), PassError>
where
    F: Fn(UtcInstant) -> f64,
{
    let span_us = los.diff_microseconds(aos);
    let aos_elevation = elevation_at_time(aos);
    if span_us <= 0 {
        return Ok((aos, aos_elevation));
    }

    let los_elevation = elevation_at_time(los);
    let mut best = if aos_elevation >= los_elevation {
        (aos, aos_elevation)
    } else {
        (los, los_elevation)
    };
    let mut selected_maximum_bracket = None;
    let extremum_step_us = step_us.min((span_us / 4).max(1)).max(1);
    let extremum_step_seconds = extremum_step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
    let time_tolerance_seconds = tol_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;

    let extrema = find_segmented_extrema(
        |offset_seconds| elevation_at_time(instant_in_window(aos, los, offset_seconds)),
        span_us,
        extremum_step_us,
        extremum_step_seconds,
        time_tolerance_seconds,
    )
    .map_err(map_event_finder_input)?;

    for extremum in extrema {
        if extremum.kind != ExtremumKind::Maximum {
            continue;
        }
        let candidate_time = instant_in_window(aos, los, extremum.time_seconds);
        let candidate_elevation = elevation_at_time(candidate_time);
        if candidate_elevation > best.1 {
            best = (candidate_time, candidate_elevation);
            selected_maximum_bracket =
                extremum_sample_bracket(aos, span_us, extremum_step_us, extremum.time_seconds);
        }
    }

    if let Some((low, high)) = selected_maximum_bracket {
        let refine =
            |from, to| refine_culmination_rate_zero(&elevation_at_time, from, to, tol_us, window);
        let refined = refine(aos, los)
            .filter(|&(time, _)| low <= time && time <= high)
            .or_else(|| refine(low, high));
        if let Some(refined) = refined {
            best = refined;
        }
    }

    // A crest in the first or last sampling step need not leave a sampled maximum.
    // One within the tolerance of the culmination already found is the same.
    let last_step_us = (span_us - 1) / extremum_step_us * extremum_step_us;
    for (low, high) in [
        (aos, aos.add_microseconds(extremum_step_us)),
        (aos.add_microseconds(last_step_us), los),
    ] {
        if let Some(crest) =
            refine_culmination_rate_zero(&elevation_at_time, low, high, tol_us, window)
        {
            if crest.1 > best.1 && crest.0.diff_microseconds(best.0).abs() > tol_us {
                best = crest;
            }
        }
    }

    Ok(best)
}

fn extremum_sample_bracket(
    aos: UtcInstant,
    span_us: i64,
    step_us: i64,
    time_seconds: f64,
) -> Option<(UtcInstant, UtcInstant)> {
    if !(span_us > 0 && step_us > 0 && time_seconds.is_finite()) {
        return None;
    }

    let step_seconds = step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
    let center_index = (time_seconds / step_seconds).round() as i64;
    let center_offset_us = center_index.saturating_mul(step_us).clamp(0, span_us);
    if center_offset_us == 0 || center_offset_us == span_us {
        return None;
    }

    let low_offset_us = center_offset_us.saturating_sub(step_us);
    let high_offset_us = center_offset_us.saturating_add(step_us).min(span_us);
    if low_offset_us >= high_offset_us {
        return None;
    }

    Some((
        aos.add_microseconds(low_offset_us),
        aos.add_microseconds(high_offset_us),
    ))
}

fn refine_culmination_rate_zero<F>(
    elevation_at_time: &F,
    low: UtcInstant,
    high: UtcInstant,
    tol_us: i64,
    window: (UtcInstant, UtcInstant),
) -> Option<(UtcInstant, f64)>
where
    F: Fn(UtcInstant) -> f64 + ?Sized,
{
    let span = high.diff_microseconds(low);
    if span <= 0 {
        return None;
    }

    let h_us = CULMINATION_RATE_HALF_STEP_US.min((span / 4).max(1));
    let rate_low = elevation_rate(elevation_at_time, low, h_us, window);
    let rate_high = elevation_rate(elevation_at_time, high, h_us, window);
    if !(rate_low.is_finite() && rate_high.is_finite() && rate_low > 0.0 && rate_high < 0.0) {
        return None;
    }

    let culmination = bisect_crossing_until(
        low,
        high,
        |dt| elevation_rate(elevation_at_time, dt, h_us, window),
        midpoint_instant,
        |lo, hi| hi.diff_microseconds(lo) <= tol_us,
    )
    .ok()?;
    Some((culmination, elevation_at_time(culmination)))
}

#[cfg(test)]
mod tests {
    use crate::astro::events::{
        CrossingDirection, CrossingEvent, EventFinder, EventFinderError, ExtremumKind,
    };
    use crate::astro::frames::transforms::{
        gcrs_to_itrs_compute, itrs_to_geodetic_compute, teme_to_gcrs_compute, TemeStateKm,
    };

    use super::*;

    /// [`elevation_at`] under the default Strict UT1 policy.
    fn strict_elevation_at(
        satellite: &Satellite,
        datetime: UtcInstant,
        ground_station: GroundStation,
    ) -> f64 {
        elevation_at(
            satellite,
            datetime,
            ground_station,
            &Ut1Gate::new(ValidityMode::Strict),
        )
    }

    /// A probe window that never binds, for synthetic elevation functions
    /// defined at every instant.
    fn unbounded_window() -> (UtcInstant, UtcInstant) {
        (
            UtcInstant::from_unix_microseconds(i64::MIN / 2),
            UtcInstant::from_unix_microseconds(i64::MAX / 2),
        )
    }

    /// A Strict gate for a test's [`PassSearch`], leaked so the search can be
    /// copied freely; every test instant is inside the UT1 table.
    fn strict_gate() -> &'static Ut1Gate {
        Box::leak(Box::new(Ut1Gate::new(ValidityMode::Strict)))
    }

    fn iss_2024_12_19_elements() -> ElementSet {
        ElementSet {
            epoch: crate::astro::sgp4::sgp4_julian_date_from_day_of_year(2024, 354.52609954),
            bstar: 0.000_370_420_000_000_000_05,
            mean_motion_dot: Some(0.00020888),
            mean_motion_double_dot: Some(0.0),
            eccentricity: 0.0006955,
            argument_of_perigee_deg: 37.7614,
            inclination_deg: 51.6393,
            mean_anomaly_deg: 87.9783,
            mean_motion_rev_per_day: 15.49970085,
            right_ascension_deg: 213.2584,
            catalog_number: None,
            omm_epoch_days: None,
        }
    }

    fn iss_2024_01_01_elements() -> ElementSet {
        ElementSet {
            epoch: crate::astro::sgp4::sgp4_julian_date_from_day_of_year(2024, 1.5),
            bstar: 0.000_102_70,
            mean_motion_dot: Some(0.000_167_17),
            mean_motion_double_dot: Some(0.0),
            eccentricity: 0.000_264_4,
            argument_of_perigee_deg: 250.3037,
            inclination_deg: 51.6400,
            mean_anomaly_deg: 109.7782,
            mean_motion_rev_per_day: 15.49560812,
            right_ascension_deg: 208.8657,
            catalog_number: Some(25_544),
            omm_epoch_days: None,
        }
    }

    pub(super) fn iss_fixture_elements() -> ElementSet {
        ElementSet {
            epoch: crate::astro::sgp4::sgp4_julian_date_from_day_of_year(2026, 95.55331950),
            bstar: 0.000_164_20,
            mean_motion_dot: Some(0.000_085_43),
            mean_motion_double_dot: Some(0.0),
            eccentricity: 0.000_635_1,
            argument_of_perigee_deg: 274.8255,
            inclination_deg: 51.6328,
            mean_anomaly_deg: 85.2008,
            mean_motion_rev_per_day: 15.4878698,
            right_ascension_deg: 299.5432,
            catalog_number: Some(25_544),
            omm_epoch_days: None,
        }
    }

    fn css_fixture_elements() -> ElementSet {
        ElementSet {
            epoch: crate::astro::sgp4::sgp4_julian_date_from_day_of_year(2026, 95.32454765),
            bstar: 0.000_372_23,
            mean_motion_dot: Some(0.000_331_73),
            mean_motion_double_dot: Some(0.0),
            eccentricity: 0.000_355_7,
            argument_of_perigee_deg: 129.2727,
            inclination_deg: 41.4682,
            mean_anomaly_deg: 230.8429,
            mean_motion_rev_per_day: 15.6194274,
            right_ascension_deg: 45.9319,
            catalog_number: Some(48_274),
            omm_epoch_days: None,
        }
    }

    fn fregat_fixture_elements() -> ElementSet {
        ElementSet {
            epoch: crate::astro::sgp4::sgp4_julian_date_from_day_of_year(2026, 95.51225242),
            bstar: 0.012_423,
            mean_motion_dot: Some(0.000_085_41),
            mean_motion_double_dot: Some(0.0),
            eccentricity: 0.095_504_7,
            argument_of_perigee_deg: 120.8974,
            inclination_deg: 51.6426,
            mean_anomaly_deg: 248.9327,
            mean_motion_rev_per_day: 12.40936816,
            right_ascension_deg: 220.2066,
            catalog_number: Some(49_271),
            omm_epoch_days: None,
        }
    }

    fn geo_like_fixture_elements() -> ElementSet {
        ElementSet {
            epoch: crate::astro::sgp4::sgp4_julian_date_from_day_of_year(2026, 95.0),
            bstar: 0.0,
            mean_motion_dot: Some(0.0),
            mean_motion_double_dot: Some(0.0),
            eccentricity: 0.000_1,
            argument_of_perigee_deg: 0.0,
            inclination_deg: 0.1,
            mean_anomaly_deg: 0.0,
            mean_motion_rev_per_day: 1.002_7,
            right_ascension_deg: 0.0,
            catalog_number: Some(99_001),
            omm_epoch_days: None,
        }
    }

    fn station_under_satellite(satellite: &Satellite, datetime: UtcInstant) -> GroundStation {
        let pred = satellite
            .propagate_jd(datetime.sgp4_julian_date())
            .expect("satellite propagates at subpoint instant");
        let ts = datetime.try_time_scales().unwrap();
        let (gcrs_position, _) = teme_to_gcrs_compute(
            &TemeStateKm {
                position_km: pred.position,
                velocity_km_s: pred.velocity,
            },
            &ts,
            false,
        )
        .expect("valid TEME to GCRS transform");
        let (x, y, z) = gcrs_to_itrs_compute(
            gcrs_position.0,
            gcrs_position.1,
            gcrs_position.2,
            &ts,
            false,
        )
        .expect("valid GCRS to ITRS transform");
        let (latitude_deg, longitude_deg, _) =
            itrs_to_geodetic_compute(x, y, z).expect("valid ITRS geodetic coordinates");

        GroundStation {
            latitude_deg,
            longitude_deg,
            altitude_m: 0.0,
        }
    }

    fn instant_at_offset_seconds(start: UtcInstant, offset_seconds: f64) -> UtcInstant {
        start.add_microseconds((offset_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor() as i64)
    }

    fn multi_stationary_elevation(dt: UtcInstant) -> f64 {
        let t = dt.unix_microseconds() as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
        if t <= 1.5 {
            hermite(t, 0.0, 0.0, 8.0, 1.5, 10.0, 0.0)
        } else if t <= 6.0 {
            hermite(t, 1.5, 10.0, 0.0, 6.0, -4.0, 0.0)
        } else if t <= 8.5 {
            hermite(t, 6.0, -4.0, 0.0, 8.5, 30.0, 0.0)
        } else {
            hermite(t, 8.5, 30.0, 0.0, 10.0, 0.0, -20.0)
        }
    }

    fn hermite(t: f64, t0: f64, y0: f64, m0: f64, t1: f64, y1: f64, m1: f64) -> f64 {
        let span = t1 - t0;
        let u = (t - t0) / span;
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        h00 * y0 + h10 * span * m0 + h01 * y1 + h11 * span * m1
    }

    fn synthetic_pass_wave(time_seconds: f64) -> f64 {
        libm::sin(time_seconds * std::f64::consts::TAU / 5_400.0)
    }

    fn crossing_offset_us(crossing: CrossingEvent) -> i64 {
        (crossing.time_seconds * MICROSECONDS_PER_SECOND_I64 as f64).floor() as i64
    }

    #[test]
    fn utc_instant_round_trips_calendar_fields() {
        let instant = UtcInstant::from_utc(2024, 12, 19, 7, 3, 11, 825_435).unwrap();
        assert_eq!(instant.unix_microseconds(), 1_734_591_791_825_435);
        let c = instant.components();
        assert_eq!(
            (
                c.year,
                c.month,
                c.day,
                c.hour,
                c.minute,
                c.second,
                c.microsecond
            ),
            (2024, 12, 19, 7, 3, 11, 825_435)
        );
    }

    #[test]
    fn utc_instant_rejects_invalid_civil_dates_and_non_leap_seconds() {
        assert!(UtcInstant::from_utc(2024, 2, 31, 0, 0, 0, 0).is_none());
        assert!(UtcInstant::from_utc(2023, 2, 29, 0, 0, 0, 0).is_none());
        assert!(UtcInstant::from_utc(2024, 12, 31, 23, 59, 60, 0).is_none());
    }

    #[test]
    fn utc_instant_rejects_leap_second_labels_to_avoid_midnight_collision() {
        assert!(UtcInstant::from_utc(2024, 2, 29, 0, 0, 0, 0).is_some());
        assert!(UtcInstant::from_utc(2023, 2, 28, 23, 59, 59, 999_999).is_some());

        assert!(UtcInstant::from_utc(2016, 12, 31, 23, 59, 60, 0).is_none());
        assert_eq!(
            UtcInstant::from_utc(2017, 1, 1, 0, 0, 0, 0)
                .expect("following midnight is a normal instant")
                .unix_microseconds(),
            1_483_228_800_000_000
        );
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn iss_london_pass_matches_skyfield() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/skyfield_events.json"))
                .unwrap();
        let expected = reference["special_pass_windows"]["iss_december"]["events"]
            .as_array()
            .unwrap();

        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };

        let passes = predict_passes(
            &iss_2024_12_19_elements(),
            station,
            start,
            end,
            PassPredictionOptions::default(),
        )
        .expect("valid pass-prediction step");

        let (triples, remainder) = expected.as_chunks::<3>();
        assert!(remainder.is_empty());
        assert_eq!(passes.len(), triples.len());
        for (pass, [rise, peak, set]) in passes.iter().zip(triples) {
            assert_eq!(rise[1], 0);
            assert_eq!(peak[1], 1);
            assert_eq!(set[1], 2);
            assert_eq!(pass.rise.unix_microseconds(), rise[0].as_i64().unwrap());
            assert_eq!(pass.set.unix_microseconds(), set[0].as_i64().unwrap());
            assert_eq!(
                pass.max_elevation_time.unix_microseconds(),
                peak[0].as_i64().unwrap()
            );
            assert_eq!(
                pass.max_elevation_deg.to_bits(),
                u64::from_str_radix(peak[2].as_str().unwrap(), 16).unwrap()
            );
        }

        let high = predict_passes(
            &iss_2024_12_19_elements(),
            station,
            start,
            end,
            PassPredictionOptions {
                min_elevation_deg: 30.0,
                step_seconds: 60,
            },
        )
        .expect("valid pass-prediction step");
        assert!(high.is_empty());
    }

    #[test]
    fn default_searches_find_no_pass_in_a_window_inside_one() {
        // The ISS culminates at 10:47:41 UTC, between a rise at 10:43:11
        // and a set at 10:52:13. Windows from zero length to a second, including
        // ones shorter than the binary64 spacing of a TT Julian date (about
        // 40 us), hold neither a rise nor a set.
        let culmination = UtcInstant::from_utc(2024, 12, 19, 10, 47, 41, 0).unwrap();
        for length_us in [0, 1, 20, 40, 100, 1_000_000] {
            let end = culmination.add_microseconds(length_us);
            let found = find_passes(
                &iss_2024_12_19_elements(),
                london(),
                culmination,
                end,
                PassFinderOptions::default(),
            )
            .unwrap();
            assert!(found.is_empty(), "{length_us} us: {found:?}");
            let predicted = predict_passes(
                &iss_2024_12_19_elements(),
                london(),
                culmination,
                end,
                PassPredictionOptions::default(),
            )
            .unwrap();
            assert!(predicted.is_empty(), "{length_us} us: {predicted:?}");
        }
    }

    /// Every pass search of `elements`, by its error.
    fn pass_search_errors(
        elements: &ElementSet,
        start: UtcInstant,
        end: UtcInstant,
    ) -> Vec<(&'static str, Option<PassError>)> {
        let find = PassFinderOptions::default();
        let stepped = PassFinderOptions {
            coarse_step_seconds: 60.0,
            time_tolerance_seconds: 1.0e-3,
            ..find
        };
        let predict = PassPredictionOptions::default();
        let sampled = PassPredictionOptions {
            step_seconds: 60,
            ..predict
        };
        let members = [iss_2024_12_19_elements(), elements.clone()];
        let mut batches = [
            find_passes_batch_serial(&members, london(), start, end, find),
            find_passes_batch_parallel(&members, london(), start, end, find),
        ];
        // The other member of a batch keeps its result.
        for batch in &batches {
            assert_eq!(batch[0].is_ok(), start <= end, "{:?}", batch[0]);
        }
        let [serial, parallel] = &mut batches;
        vec![
            (
                "find",
                find_passes(elements, london(), start, end, find).err(),
            ),
            (
                "find stepped",
                find_passes(elements, london(), start, end, stepped).err(),
            ),
            (
                "predict",
                predict_passes(elements, london(), start, end, predict).err(),
            ),
            (
                "predict sampled",
                predict_passes(elements, london(), start, end, sampled).err(),
            ),
            (
                "exact",
                find_exact_passes(elements, london(), start, end, find).err(),
            ),
            ("serial", serial.remove(1).err()),
            ("parallel", parallel.remove(1).err()),
        ]
    }

    #[test]
    fn elements_sgp4_refuses_are_an_error_with_its_cause() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = start.add_microseconds(12 * 3_600_000_000);
        let elements = iss_2024_12_19_elements();
        let with = |change: fn(&mut ElementSet)| {
            let mut elements = elements.clone();
            change(&mut elements);
            elements
        };
        for (elements, field, code) in [
            (with(|e| e.eccentricity = 1.5), "element.eccentricity", None),
            // The whole orbit lies inside the Earth.
            (
                with(|e| e.mean_motion_rev_per_day = 17.9),
                "elements",
                Some(6),
            ),
        ] {
            let cause = Satellite::from_elements(&elements)
                .and_then(|satellite| {
                    satellite.propagate_jd_checked_decay(start.sgp4_julian_date())
                })
                .unwrap_err();
            for window_end in [start, end] {
                for (name, error) in pass_search_errors(&elements, start, window_end) {
                    // SGP4 takes these elements and refuses every time in the window;
                    // a window of one instant holds no pass whatever its state.
                    if window_end == start && Satellite::from_elements(&elements).is_ok() {
                        assert_eq!(error, None, "{name}");
                        continue;
                    }
                    let error = error.unwrap_or_else(|| panic!("{name}: no error, {cause:?}"));
                    assert!(
                        matches!(error, PassError::InvalidInput { field: named, .. } if named == field),
                        "{name}: {error}"
                    );
                    assert_eq!(error.sgp4_code(), code, "{name}: {cause:?}");
                }
            }
        }
        assert_eq!(
            PassError::InvalidInput {
                field: "end_time",
                reason: "before start_time"
            }
            .sgp4_code(),
            None
        );
    }

    #[test]
    fn a_satellite_decayed_before_the_window_is_an_error() {
        // A drag term this large brings the satellite down within days.
        let mut elements = iss_2024_12_19_elements();
        elements.bstar = 0.1;
        let satellite = Satellite::from_elements(&elements).unwrap();
        let epoch = UtcInstant::from_utc(2024, 12, 19, 13, 0, 0, 0).unwrap();
        satellite
            .propagate_jd_checked_decay(epoch.sgp4_julian_date())
            .expect("in orbit at the epoch");
        let day_us = 86_400_000_000;
        let start = epoch.add_microseconds(30 * day_us);
        for (name, error) in pass_search_errors(&elements, start, start.add_microseconds(day_us)) {
            let error = error.unwrap_or_else(|| panic!("{name}: no error"));
            assert!(error.sgp4_code().is_some(), "{name}: {error}");
        }
        // A window that opens in orbit gives the passes before the decay.
        for (name, error) in pass_search_errors(&elements, epoch, start) {
            assert_eq!(error, None, "{name}");
        }
    }

    #[test]
    fn every_pass_search_refuses_a_reversed_window() {
        let start = UtcInstant::from_utc(2024, 12, 19, 10, 47, 41, 0).unwrap();
        for (length_us, refused) in [(-1_000_000, true), (-1, true), (0, false)] {
            let end = start.add_microseconds(length_us);
            for (name, error) in pass_search_errors(&iss_2024_12_19_elements(), start, end) {
                let expected = refused.then_some(PassError::InvalidInput {
                    field: "end_time",
                    reason: "before start_time",
                });
                assert_eq!(error, expected, "{name}, {length_us} us");
            }
        }
    }

    #[test]
    fn default_searches_reject_non_finite_inputs() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let elements = iss_2024_12_19_elements();
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (field, station) in [
                (
                    "ground_station.latitude_deg",
                    GroundStation {
                        latitude_deg: value,
                        ..london()
                    },
                ),
                (
                    "ground_station.longitude_deg",
                    GroundStation {
                        longitude_deg: value,
                        ..london()
                    },
                ),
                (
                    "ground_station.altitude_m",
                    GroundStation {
                        altitude_m: value,
                        ..london()
                    },
                ),
            ] {
                assert_invalid_pass_field_with_reason(
                    find_passes(&elements, station, start, end, PassFinderOptions::default())
                        .unwrap_err(),
                    field,
                    "not finite",
                );
                assert_invalid_pass_field_with_reason(
                    predict_passes(
                        &elements,
                        station,
                        start,
                        end,
                        PassPredictionOptions::default(),
                    )
                    .unwrap_err(),
                    field,
                    "not finite",
                );
            }
            for (field, options) in [
                (
                    "elevation_mask_deg",
                    PassFinderOptions {
                        elevation_mask_deg: value,
                        ..PassFinderOptions::default()
                    },
                ),
                (
                    "coarse_step_seconds",
                    PassFinderOptions {
                        coarse_step_seconds: value,
                        ..PassFinderOptions::default()
                    },
                ),
                (
                    "time_tolerance_seconds",
                    PassFinderOptions {
                        time_tolerance_seconds: value,
                        ..PassFinderOptions::default()
                    },
                ),
            ] {
                assert_invalid_pass_field_with_reason(
                    find_passes(&elements, london(), start, end, options).unwrap_err(),
                    field,
                    "not finite",
                );
            }
            assert_invalid_pass_field_with_reason(
                predict_passes(
                    &elements,
                    london(),
                    start,
                    end,
                    PassPredictionOptions {
                        min_elevation_deg: value,
                        ..PassPredictionOptions::default()
                    },
                )
                .unwrap_err(),
                "min_elevation_deg",
                "not finite",
            );
        }
    }

    #[test]
    fn predict_passes_includes_set_in_final_partial_interval() {
        let start = UtcInstant::from_utc(2024, 12, 19, 10, 42, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 10, 52, 30, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };

        let passes = predict_passes(
            &iss_2024_12_19_elements(),
            station,
            start,
            end,
            PassPredictionOptions {
                min_elevation_deg: 0.0,
                step_seconds: 60,
            },
        )
        .expect("valid pass-prediction step");

        assert_eq!(passes.len(), 1);
        assert!(passes[0].rise.unix_microseconds() >= start.unix_microseconds());
        assert!(passes[0].set.unix_microseconds() <= end.unix_microseconds());
    }

    #[test]
    fn pass_search_outside_the_ut1_table_is_refused_not_empty() {
        // The search scores an instant it cannot evaluate as below the horizon,
        // so a window past the UT1 table used to return no passes silently.
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let start = UtcInstant::from_utc(2100, 1, 1, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2100, 1, 1, 12, 0, 0, 0).unwrap();
        let refused =
            PassError::Ut1OutsideCoverage(crate::astro::time::DegradeReason::AfterCoverage);
        let found = find_passes(
            &iss_2024_12_19_elements(),
            station,
            start,
            end,
            PassFinderOptions::default(),
        );
        assert!(matches!(found, Err(error) if error == refused), "{found:?}");
        let predicted = predict_passes(
            &iss_2024_12_19_elements(),
            station,
            start,
            end,
            PassPredictionOptions::default(),
        );
        assert!(
            matches!(predicted, Err(error) if error == refused),
            "{predicted:?}"
        );
        let satellite =
            Satellite::from_elements_with_opsmode(&iss_2024_12_19_elements(), OpsMode::Improved)
                .unwrap();
        let visible =
            visible_from_satellites(&[satellite], &["ISS".to_string()], station, start, 0.0);
        assert!(
            matches!(visible, Err(error) if error == refused),
            "{visible:?}"
        );
    }

    /// The 2024-12-19 ISS elements without drag, so SGP4 still propagates them
    /// years after the UT1 table ends.
    fn drag_free_iss_elements() -> ElementSet {
        ElementSet {
            bstar: 0.0,
            mean_motion_dot: Some(0.0),
            ..iss_2024_12_19_elements()
        }
    }

    fn london() -> GroundStation {
        GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        }
    }

    #[test]
    fn permissive_pass_search_after_the_ut1_table_reports_the_departure() {
        // 2027-09-01 is past the embedded UT1 table (it ends in 2027-07).
        let elements = drag_free_iss_elements();
        let start = UtcInstant::from_utc(2027, 9, 1, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2027, 9, 2, 0, 0, 0, 0).unwrap();
        let after = Some(crate::astro::time::DegradeReason::AfterCoverage);

        let found = find_passes_with_validity(
            &elements,
            london(),
            start,
            end,
            PassFinderOptions::default(),
            OpsMode::Improved,
            ValidityMode::Permissive,
        )
        .expect("permissive search");
        assert_eq!(found.degraded, after);
        assert!(!found.value.is_empty(), "a day over London has ISS passes");

        let predicted = predict_passes_with_validity(
            &elements,
            london(),
            start,
            end,
            PassPredictionOptions::default(),
            OpsMode::Improved,
            ValidityMode::Permissive,
        )
        .expect("permissive prediction");
        assert_eq!(predicted.degraded, after);
        assert!(!predicted.value.is_empty());

        let look = look_angle_with_validity(&elements, london(), start, ValidityMode::Permissive)
            .expect("permissive look angle");
        assert_eq!(look.degraded, after);
        assert!(look.value.elevation_deg.is_finite());

        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let visible = visible_from_satellites_with_validity(
            std::slice::from_ref(&satellite),
            &["ISS".to_string()],
            london(),
            start,
            -90.0,
            ValidityMode::Permissive,
        )
        .expect("permissive visibility");
        assert_eq!(visible.degraded, after);
        assert_eq!(visible.value.len(), 1);

        let track = ground_track_with_validity(&satellite, &[start, end], ValidityMode::Permissive)
            .expect("permissive ground track");
        assert_eq!(track.degraded, after);
        assert_eq!(track.value.len(), 2);

        let batch = find_passes_batch_serial_with_validity(
            std::slice::from_ref(&elements),
            london(),
            start,
            end,
            PassFinderOptions::default(),
            OpsMode::Improved,
            ValidityMode::Permissive,
        );
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].as_ref().expect("batch element").degraded, after);

        // The default policy refuses the same calls.
        assert!(find_passes(
            &elements,
            london(),
            start,
            end,
            PassFinderOptions::default()
        )
        .is_err());
        assert!(matches!(
            look_angle(&elements, london(), start),
            Err(LookAngleError::FrameTransform(
                FrameTransformError::Ut1OutsideCoverage { .. }
            ))
        ));
    }

    #[test]
    fn a_window_straddling_the_ut1_table_end_is_refused_not_truncated() {
        // The embedded table ends on 2027-07-03; the window runs from inside it
        // to past it. Strict must refuse it rather than return the passes found
        // before the edge.
        let elements = drag_free_iss_elements();
        let start = UtcInstant::from_utc(2027, 7, 1, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2027, 7, 6, 0, 0, 0, 0).unwrap();
        let refused =
            PassError::Ut1OutsideCoverage(crate::astro::time::DegradeReason::AfterCoverage);
        let strict = find_passes(
            &elements,
            london(),
            start,
            end,
            PassFinderOptions::default(),
        );
        assert!(
            matches!(strict, Err(error) if error == refused),
            "{strict:?}"
        );
        let batch = find_passes_batch_parallel(
            std::slice::from_ref(&elements),
            london(),
            start,
            end,
            PassFinderOptions::default(),
        );
        assert!(matches!(batch[0], Err(error) if error == refused));

        let permissive = find_passes_with_validity(
            &elements,
            london(),
            start,
            end,
            PassFinderOptions::default(),
            OpsMode::Improved,
            ValidityMode::Permissive,
        )
        .expect("permissive straddling window");
        assert_eq!(
            permissive.degraded,
            Some(crate::astro::time::DegradeReason::AfterCoverage)
        );
    }

    #[test]
    fn default_pass_search_reports_exterior_ut1_samples_only_in_permissive_mode() {
        use crate::astro::time::{scales::ut1_coverage, DegradeReason};

        const UNIX_EPOCH_MJD: i32 = 40587;
        let midnight = |mjd| {
            UtcInstant::from_unix_microseconds(
                i64::from(mjd - UNIX_EPOCH_MJD) * SECONDS_PER_DAY_I64 * MICROSECONDS_PER_SECOND_I64,
            )
        };
        let coverage = ut1_coverage();
        let first = midnight(coverage.first_mjd);
        let last = midnight(coverage.last_mjd);
        let day = SECONDS_PER_DAY_I64 * MICROSECONDS_PER_SECOND_I64;
        let opsmode = OpsMode::Improved;
        let elements = drag_free_iss_elements();
        for (start, end, reason) in [
            (
                first,
                first.add_microseconds(day),
                DegradeReason::BeforeCoverage,
            ),
            (
                last.add_microseconds(-day),
                last,
                DegradeReason::AfterCoverage,
            ),
        ] {
            assert_eq!(start.try_time_scales().unwrap().ut1_degraded, None);
            assert_eq!(end.try_time_scales().unwrap().ut1_degraded, None);
            for (mode, departure) in [
                (ValidityMode::Strict, None),
                (ValidityMode::Permissive, Some(reason)),
            ] {
                let found = find_passes_with_validity(
                    &elements,
                    london(),
                    start,
                    end,
                    PassFinderOptions::default(),
                    opsmode,
                    mode,
                )
                .unwrap();
                let predicted = predict_passes_with_validity(
                    &elements,
                    london(),
                    start,
                    end,
                    PassPredictionOptions::default(),
                    opsmode,
                    mode,
                )
                .unwrap();
                assert_eq!(found.degraded, departure);
                assert_eq!(predicted.degraded, departure);
            }
        }
    }

    #[test]
    fn elevation_rate_probes_stay_inside_the_window() {
        let start = UtcInstant::from_unix_microseconds(0);
        let end = start.add_microseconds(10 * MICROSECONDS_PER_SECOND_I64);
        let probes = std::cell::RefCell::new(Vec::new());
        let linear = |t: UtcInstant| {
            probes.borrow_mut().push(t);
            t.diff_microseconds(start) as f64 / MICROSECONDS_PER_SECOND_I64 as f64
        };
        let h_us = MICROSECONDS_PER_SECOND_I64;
        for dt in [start, start.add_microseconds(500_000), end] {
            let rate = elevation_rate(&linear, dt, h_us, (start, end));
            // A linear function has the same rate by every difference.
            assert!((rate - 1.0).abs() < 1.0e-12, "{rate}");
        }
        assert!(probes.borrow().iter().all(|&t| start <= t && t <= end));
    }

    #[test]
    fn a_strict_evaluation_past_the_table_fails_the_search_it_belongs_to() {
        // The search scores an unevaluable instant as -90 deg; the gate still
        // remembers a UT1 refusal there, so the search cannot finish with a
        // partial result.
        let satellite =
            Satellite::from_elements_with_opsmode(&drag_free_iss_elements(), OpsMode::Improved)
                .unwrap();
        let gate = Ut1Gate::new(ValidityMode::Strict);
        let inside = UtcInstant::from_utc(2027, 6, 1, 0, 0, 0, 0).unwrap();
        let past = UtcInstant::from_utc(2027, 9, 1, 0, 0, 0, 0).unwrap();
        assert!(elevation_at(&satellite, inside, london(), &gate).is_finite());
        assert!(gate.finish(()).is_ok());
        assert_eq!(elevation_at(&satellite, past, london(), &gate), -90.0);
        assert_eq!(
            finish_pass(&gate, ()),
            Err(PassError::Ut1OutsideCoverage(
                crate::astro::time::DegradeReason::AfterCoverage
            ))
        );
    }

    #[test]
    fn find_passes_opsmode_is_threaded_and_consistent_across_paths() {
        // The element-based pass APIs initialize SGP4 with OpsMode::Improved,
        // as Skyfield's EarthSatellite and the rest of the crate do. The
        // _with_opsmode variants thread an explicit choice through.
        let elements = iss_2024_12_19_elements();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let opts = PassFinderOptions::default();

        // The bare function and the explicit-Improved variant are identical.
        let bare = find_passes(&elements, station, start, end, opts).unwrap();
        let explicit =
            find_passes_with_opsmode(&elements, station, start, end, opts, OpsMode::Improved)
                .unwrap();
        assert_eq!(bare, explicit);
        assert!(!bare.is_empty(), "expected at least one pass in the window");

        // The Improved variant matches the caller-owns-init path built with the
        // crate-default (Improved) opsmode - the consistency #5 is about.
        let improved_sat = Satellite::from_elements(&elements).expect("Improved-built satellite");
        let via_sat = find_passes_for_satellite(&improved_sat, station, start, end, opts).unwrap();
        let improved =
            find_passes_with_opsmode(&elements, station, start, end, opts, OpsMode::Improved)
                .unwrap();
        assert_eq!(improved.len(), via_sat.len());
        for (a, b) in improved.iter().zip(&via_sat) {
            assert_eq!(a.aos.unix_microseconds(), b.aos.unix_microseconds());
            assert_eq!(a.los.unix_microseconds(), b.los.unix_microseconds());
            assert_eq!(
                a.culmination.unix_microseconds(),
                b.culmination.unix_microseconds()
            );
        }
    }

    #[test]
    fn coarse_scan_does_not_duplicate_exact_end_sample() {
        let start = UtcInstant::from_utc(2024, 12, 19, 10, 42, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 10, 52, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let satellite =
            Satellite::from_elements_with_opsmode(&iss_2024_12_19_elements(), OpsMode::Improved)
                .unwrap();

        let samples = coarse_scan(
            &satellite,
            station,
            start,
            end,
            60,
            &Ut1Gate::new(ValidityMode::Strict),
        );

        assert_eq!(samples.len(), 11);
        assert_eq!(samples.last().expect("end sample").0, end);
        assert_eq!(samples.iter().filter(|(dt, _)| *dt == end).count(), 1);
    }

    #[test]
    fn look_angle_rejects_out_of_range_datetime_without_panicking() {
        let station = GroundStation {
            latitude_deg: 51.5,
            longitude_deg: -0.1,
            altitude_m: 11.0,
        };

        for unix_microseconds in [i64::MIN, i64::MAX] {
            assert_eq!(
                look_angle(
                    &iss_2024_01_01_elements(),
                    station,
                    UtcInstant::from_unix_microseconds(unix_microseconds),
                ),
                Err(LookAngleError::InvalidInput {
                    field: "datetime",
                    reason: "invalid UTC instant"
                })
            );
        }
    }

    #[test]
    fn look_angle_apis_reject_invalid_station() {
        let datetime = UtcInstant::from_utc(2024, 1, 1, 12, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: f64::NAN,
            longitude_deg: -0.1,
            altitude_m: 11.0,
        };
        let elements = iss_2024_01_01_elements();

        assert_invalid_look_angle_field(
            look_angle(&elements, station, datetime).unwrap_err(),
            "ground_station.latitude_deg",
            "not finite",
        );

        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        assert_invalid_look_angle_field(
            look_angle_arc(&satellite, station, &[datetime]).unwrap_err(),
            "ground_station.latitude_deg",
            "not finite",
        );
    }

    #[test]
    fn constellation_visibility_sorts_by_elevation_and_applies_mask() {
        let datetime = UtcInstant::from_utc(2026, 4, 5, 13, 16, 46, 804_800).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let members = vec![
            ConstellationMember {
                catalog_number: "25544".to_string(),
                elements: iss_fixture_elements(),
            },
            ConstellationMember {
                catalog_number: "48274".to_string(),
                elements: css_fixture_elements(),
            },
            ConstellationMember {
                catalog_number: "49271".to_string(),
                elements: fregat_fixture_elements(),
            },
        ];

        let visible =
            visible_from_constellation(&members, station, datetime, -90.0).expect("valid station");

        assert_eq!(
            visible
                .iter()
                .map(|sat| sat.catalog_number.as_str())
                .collect::<Vec<_>>(),
            ["49271", "25544", "48274"]
        );

        assert!(
            visible_from_constellation(&members, station, datetime, -20.0)
                .expect("valid station")
                .is_empty()
        );
    }

    #[test]
    fn visible_from_satellites_threads_opsmode() {
        let datetime = UtcInstant::from_utc(2026, 4, 5, 13, 16, 46, 804_800).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        // A deep-space (near-GEO) object: the only path on which Afspc vs Improved
        // opsmode actually changes the propagated TEME state.
        let elements = geo_like_fixture_elements();
        let afspc = Satellite::from_elements_with_opsmode(&elements, OpsMode::Afspc).unwrap();
        let improved = Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let ids = vec!["99001".to_string()];

        let vis_afspc =
            visible_from_satellites(std::slice::from_ref(&afspc), &ids, station, datetime, -90.0)
                .unwrap();
        let vis_improved = visible_from_satellites(
            std::slice::from_ref(&improved),
            &ids,
            station,
            datetime,
            -90.0,
        )
        .unwrap();

        assert_eq!(vis_afspc.len(), 1);
        assert_eq!(vis_improved.len(), 1);
        // Opsmode is honored end-to-end: the look angles differ between modes.
        assert_ne!(vis_afspc[0], vis_improved[0]);
        assert!(
            (vis_afspc[0].azimuth_deg - vis_improved[0].azimuth_deg).abs()
                + (vis_afspc[0].elevation_deg - vis_improved[0].elevation_deg).abs()
                > 1.0e-9,
            "afspc {:?} vs improved {:?}",
            vis_afspc[0],
            vis_improved[0]
        );

        // The Improved satellite path reproduces the element-based path, which
        // initializes with Improved, bit-for-bit.
        let members = vec![ConstellationMember {
            catalog_number: "99001".to_string(),
            elements: elements.clone(),
        }];
        let element_based = visible_from_constellation(&members, station, datetime, -90.0).unwrap();
        assert_eq!(vis_improved, element_based);
    }

    #[test]
    fn visible_from_satellites_filters_and_sorts() {
        let datetime = UtcInstant::from_utc(2026, 4, 5, 13, 16, 46, 804_800).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let sats = vec![
            Satellite::from_elements_with_opsmode(&iss_fixture_elements(), OpsMode::Improved)
                .unwrap(),
            Satellite::from_elements_with_opsmode(&css_fixture_elements(), OpsMode::Improved)
                .unwrap(),
            Satellite::from_elements_with_opsmode(&fregat_fixture_elements(), OpsMode::Improved)
                .unwrap(),
        ];
        let ids = vec![
            "25544".to_string(),
            "48274".to_string(),
            "49271".to_string(),
        ];

        let visible = visible_from_satellites(&sats, &ids, station, datetime, -90.0).unwrap();
        // Sorted by elevation descending (same order the element-based path gives
        // for these cross-validated fixtures).
        assert_eq!(
            visible
                .iter()
                .map(|s| s.catalog_number.as_str())
                .collect::<Vec<_>>(),
            ["49271", "25544", "48274"]
        );
        for pair in visible.windows(2) {
            assert!(pair[0].elevation_deg >= pair[1].elevation_deg);
        }

        // All three sit well below the horizon here, so a -20 deg mask drops them.
        assert!(
            visible_from_satellites(&sats, &ids, station, datetime, -20.0)
                .unwrap()
                .is_empty()
        );

        // A mismatched id/satellite count is rejected.
        assert!(matches!(
            visible_from_satellites(&sats, &ids[..2], station, datetime, -90.0),
            Err(PassError::InvalidInput { field: "ids", .. })
        ));
    }

    #[test]
    fn ground_track_subpoint_is_consistent() {
        let elements = iss_2024_01_01_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let epochs: Vec<UtcInstant> = (0..8)
            .map(|i| UtcInstant::from_utc(2024, 1, 1, 12, i, 0, 0).unwrap())
            .collect();

        let track = ground_track(&satellite, &epochs).unwrap();
        assert_eq!(track.len(), epochs.len());

        let inclination_rad = elements.inclination_deg.to_radians();
        for point in &track {
            // Sub-point latitude is bounded by the orbital inclination (a small
            // margin covers nodal/oblateness wobble).
            assert!(
                point.lat_rad.abs() <= inclination_rad + 1.0e-3,
                "lat {} exceeds inclination {}",
                point.lat_rad,
                inclination_rad
            );
            // ISS-class altitude.
            let alt_km = point.height_m / 1000.0;
            assert!(
                (300.0..=600.0).contains(&alt_km),
                "alt {alt_km} km implausible"
            );
        }

        // Longitude advances monotonically (single direction) over the short arc,
        // accounting for the +-pi wrap.
        let mut deltas = Vec::new();
        for pair in track.windows(2) {
            let mut dlon = pair[1].lon_rad - pair[0].lon_rad;
            if dlon > std::f64::consts::PI {
                dlon -= std::f64::consts::TAU;
            } else if dlon < -std::f64::consts::PI {
                dlon += std::f64::consts::TAU;
            }
            deltas.push(dlon);
        }
        assert!(
            deltas.iter().all(|&d| d > 0.0) || deltas.iter().all(|&d| d < 0.0),
            "longitude not monotonic: {deltas:?}"
        );
    }

    #[test]
    fn look_angle_arc_reproduces_the_single_shot_look_angle_bits() {
        let datetime = UtcInstant::from_utc(2024, 1, 1, 12, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5,
            longitude_deg: -0.1,
            altitude_m: 11.0,
        };
        let satellite =
            Satellite::from_elements_with_opsmode(&iss_2024_01_01_elements(), OpsMode::Improved)
                .unwrap();

        let arc = look_angle_arc(&satellite, station, &[datetime]).unwrap();
        let single = look_angle(&iss_2024_01_01_elements(), station, datetime).unwrap();

        assert_eq!(arc.len(), 1);
        assert_eq!(arc[0].azimuth_deg.to_bits(), single.azimuth_deg.to_bits());
        assert_eq!(
            arc[0].elevation_deg.to_bits(),
            single.elevation_deg.to_bits()
        );
        assert_eq!(arc[0].range_km.to_bits(), single.range_km.to_bits());
    }

    #[test]
    fn arc_walkers_match_per_epoch_calls_bit_for_bit() {
        // Building the satellite once and stepping it over the grid must equal
        // the per-epoch single-shot calls exactly (no satrec drift).
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_01_01_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let epochs: Vec<UtcInstant> = (0..6)
            .map(|i| UtcInstant::from_utc(2024, 1, 1, 12, 10 * i, 0, 0).unwrap())
            .collect();

        let pos_arc = propagate_teme_arc(&satellite, &epochs).unwrap();
        let look_arc = look_angle_arc(&satellite, station, &epochs).unwrap();

        for (i, &datetime) in epochs.iter().enumerate() {
            let single_pred = satellite.propagate_jd(datetime.sgp4_julian_date()).unwrap();
            let single_look = look_angle(&elements, station, datetime).unwrap();
            for axis in 0..3 {
                assert_eq!(
                    pos_arc[i].position[axis].to_bits(),
                    single_pred.position[axis].to_bits()
                );
                assert_eq!(
                    pos_arc[i].velocity[axis].to_bits(),
                    single_pred.velocity[axis].to_bits()
                );
            }
            assert_eq!(
                look_arc[i].azimuth_deg.to_bits(),
                single_look.azimuth_deg.to_bits()
            );
            assert_eq!(
                look_arc[i].elevation_deg.to_bits(),
                single_look.elevation_deg.to_bits()
            );
            assert_eq!(
                look_arc[i].range_km.to_bits(),
                single_look.range_km.to_bits()
            );
        }
    }

    #[test]
    fn parallel_batch_is_bit_identical_to_serial_multi_sat() {
        // A real multi-satellite fixture (LEO + Tiangong + a high-eccentricity
        // Fregat upper stage, plus the two ISS epochs) propagated over a full
        // day of epochs. The rayon-parallel batch must equal the single-threaded
        // batch to_bits, element by element, for both the TEME states and the
        // topocentric look angles.
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let element_sets = [
            iss_fixture_elements(),
            css_fixture_elements(),
            fregat_fixture_elements(),
            iss_2024_01_01_elements(),
            iss_2024_12_19_elements(),
        ];
        let satellites: Vec<Satellite> = element_sets
            .iter()
            .map(|e| Satellite::from_elements_with_opsmode(e, OpsMode::Improved).unwrap())
            .collect();
        // 145 epochs spaced 10 minutes apart (a full day) so the parallel pool
        // has many independent arcs to interleave.
        let base = UtcInstant::from_utc(2026, 4, 5, 0, 0, 0, 0).unwrap();
        let epochs: Vec<UtcInstant> = (0..145)
            .map(|i| base.add_microseconds(i * 600 * MICROSECONDS_PER_SECOND_I64))
            .collect();

        let pos_serial = propagate_teme_batch_serial(&satellites, &epochs);
        let pos_parallel = propagate_teme_batch_parallel(&satellites, &epochs);
        let look_serial = look_angle_batch_serial(&satellites, station, &epochs);
        let look_parallel = look_angle_batch_parallel(&satellites, station, &epochs);

        assert_eq!(pos_serial.len(), satellites.len());
        assert_eq!(pos_parallel.len(), satellites.len());
        assert_eq!(look_serial.len(), satellites.len());
        assert_eq!(look_parallel.len(), satellites.len());

        for sat_idx in 0..satellites.len() {
            let serial_arc = pos_serial[sat_idx].as_ref().expect("serial arc ok");
            let parallel_arc = pos_parallel[sat_idx].as_ref().expect("parallel arc ok");
            // Tie the batch back to the per-satellite arc walker (which is itself
            // pinned to the single-shot SGP4 goldens) so this is anchored to the
            // existing 0-ULP reference, not just serial==parallel.
            let reference_arc = propagate_teme_arc(&satellites[sat_idx], &epochs).unwrap();
            assert_eq!(serial_arc.len(), epochs.len());
            assert_eq!(parallel_arc.len(), epochs.len());
            for epoch_idx in 0..epochs.len() {
                for axis in 0..3 {
                    let s = serial_arc[epoch_idx].position[axis].to_bits();
                    let p = parallel_arc[epoch_idx].position[axis].to_bits();
                    let r = reference_arc[epoch_idx].position[axis].to_bits();
                    assert_eq!(
                        s, p,
                        "position bits sat {sat_idx} epoch {epoch_idx} axis {axis}"
                    );
                    assert_eq!(
                        s, r,
                        "position vs arc reference sat {sat_idx} epoch {epoch_idx}"
                    );
                    let sv = serial_arc[epoch_idx].velocity[axis].to_bits();
                    let pv = parallel_arc[epoch_idx].velocity[axis].to_bits();
                    let rv = reference_arc[epoch_idx].velocity[axis].to_bits();
                    assert_eq!(
                        sv, pv,
                        "velocity bits sat {sat_idx} epoch {epoch_idx} axis {axis}"
                    );
                    assert_eq!(
                        sv, rv,
                        "velocity vs arc reference sat {sat_idx} epoch {epoch_idx}"
                    );
                }
            }

            let look_s = look_serial[sat_idx].as_ref().expect("serial look ok");
            let look_p = look_parallel[sat_idx].as_ref().expect("parallel look ok");
            assert_eq!(look_s.len(), epochs.len());
            assert_eq!(look_p.len(), epochs.len());
            for epoch_idx in 0..epochs.len() {
                assert_eq!(
                    look_s[epoch_idx].azimuth_deg.to_bits(),
                    look_p[epoch_idx].azimuth_deg.to_bits(),
                    "azimuth bits sat {sat_idx} epoch {epoch_idx}"
                );
                assert_eq!(
                    look_s[epoch_idx].elevation_deg.to_bits(),
                    look_p[epoch_idx].elevation_deg.to_bits(),
                    "elevation bits sat {sat_idx} epoch {epoch_idx}"
                );
                assert_eq!(
                    look_s[epoch_idx].range_km.to_bits(),
                    look_p[epoch_idx].range_km.to_bits(),
                    "range bits sat {sat_idx} epoch {epoch_idx}"
                );
            }
        }
    }

    #[test]
    fn find_passes_batch_parallel_matches_serial_multi_sat() {
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let element_sets = [
            iss_fixture_elements(),
            css_fixture_elements(),
            fregat_fixture_elements(),
            iss_2024_12_19_elements(),
        ];
        let start = UtcInstant::from_utc(2026, 4, 5, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2026, 4, 6, 0, 0, 0, 0).unwrap();
        let options = PassFinderOptions {
            elevation_mask_deg: 0.0,
            coarse_step_seconds: 600.0,
            time_tolerance_seconds: 1.0e-3,
        };

        let serial = find_passes_batch_serial(&element_sets, station, start, end, options);
        let parallel = find_passes_batch_parallel(&element_sets, station, start, end, options);

        assert_eq!(parallel, serial);
        assert_eq!(serial.len(), element_sets.len());
        assert!(serial
            .iter()
            .all(|result| result.as_ref().is_ok_and(|passes| {
                passes
                    .iter()
                    .all(|pass| pass.aos <= pass.culmination && pass.culmination <= pass.los)
            })));
        assert!(serial
            .iter()
            .any(|result| result.as_ref().is_ok_and(|passes| !passes.is_empty())));

        for (index, (batch_result, elements)) in serial.iter().zip(&element_sets).enumerate() {
            let single = find_passes(elements, station, start, end, options)
                .expect("single pass finder succeeds");
            let batch = batch_result
                .as_ref()
                .expect("serial batch element succeeds");
            assert_eq!(
                batch, &single,
                "serial batch element {index} differs from the public per-item function"
            );
        }
    }

    /// Two GLONASS satellites that dip below the mask near a window end, seen
    /// from the equator.
    #[test]
    fn default_search_finds_passes_that_end_before_the_window() {
        let station = GroundStation {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_m: 0.0,
        };
        let start = UtcInstant::from_utc(2026, 12, 23, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2026, 12, 23, 6, 0, 0, 0).unwrap();
        for (line1, line2, rise_s, set_s) in [
            (
                "1 37867U 11064A   26356.28522569 -.00000020  00000+0  00000+0 0  9995",
                "2 37867  65.3846  66.5322 0025384 235.2461 232.4172  2.13103686117778",
                1_935.8,
                14_312.0,
            ),
            (
                "1 39155U 13019A   26357.02145418 -.00000017  00000+0  00000+0 0  9992",
                "2 39155  65.5335  67.2781 0025780 231.1007 128.7217  2.13102935106303",
                0.0,
                11_701.0,
            ),
        ] {
            let satellite = Satellite::from_tle(line1, line2).unwrap();
            let options = PassFinderOptions::default().with_elevation_mask_deg(10.0);
            let find = |options| {
                find_passes_for_satellite(&satellite, station, start, end, options).unwrap()
            };
            let passes = find(options);
            let fine = find(
                options
                    .with_coarse_step_seconds(120.0)
                    .with_time_tolerance_seconds(1.0e-3),
            );
            assert_eq!((passes.len(), fine.len()), (1, 1));
            for pass in [passes[0], fine[0]] {
                let seconds = |time: UtcInstant| time.diff_microseconds(start) as f64 / 1.0e6;
                assert!((seconds(pass.aos) - rise_s).abs() < 1.0, "{pass:?}");
                assert!((seconds(pass.los) - set_s).abs() < 1.0, "{pass:?}");
            }
            let exact =
                find_exact_passes_for_satellite(&satellite, station, start, end, options).unwrap();
            assert_eq!(exact.len(), 1);
            assert_eq!(exact[0].to_utc_pass(), Some(passes[0]));
        }
    }

    /// Slow satellites, with a minimum and a crest of their elevation less
    /// than one sampling interval apart on both sides of the mask.
    #[test]
    fn default_search_finds_dips_and_rises_between_two_samples() {
        let line1 = "1 90001U 26001A   26357.00000000  .00000000  00000+0  00000+0 0  9990";
        // Line 2, station, mask, window start and length in microseconds.
        let cases = [
            (
                "2 90001  29.7476 224.9552 7198141 351.0733  66.0978  2.45002568    18",
                (16.278839730298316, 49.59967158635567, 964.44),
                0.0,
                (1_798_466_016_588_484, 110_285_623_820),
            ),
            (
                "2 90001  28.4166  89.1709 7167343 345.9759  94.6935  2.20716936    19",
                (17.063787019374985, 9.111726800844991, 0.0),
                2.087,
                (1_797_993_769_417_410, 172_800_000_000),
            ),
            (
                "2 90001 115.0831 102.6948 5978268  53.9475 351.0486  0.64190476    14",
                (65.59718791682485, 68.55028272493746, 2023.09),
                10.0,
                (1_798_883_444_781_730, 239_447_976_000),
            ),
            // At 4.01, 4.06, 4.18 and 4.39 revolutions per day at apogee.
            (
                "2 90001  82.0065 275.2728 0118567 327.4398 285.7406  4.10509517    15",
                (16.295906768629777, 136.61919343361268, 0.0),
                1.466,
                (1_798_012_136_298_539, 172_800_000_000),
            ),
            (
                "2 90001  79.8481 347.0721 0195731 102.9468 143.4356  4.22128234    14",
                (15.251196282688603, -130.6569250433608, 0.0),
                1.707,
                (1_798_044_893_235_178, 172_800_000_000),
            ),
            (
                "2 90001  81.0155 239.5569 0082558 270.0000  57.8476  4.24954596    14",
                (-15.079219612349505, -77.56888849730159, 0.0),
                0.443,
                (1_798_011_162_882_055, 172_800_000_000),
            ),
            (
                "2 90001  87.0513 159.7245 0192322 228.4052  52.9147  4.56512546    18",
                (17.063096848520985, -149.305438629337, 0.0),
                -4.635,
                (1_798_059_707_228_122, 172_800_000_000),
            ),
        ];
        for (line2, (latitude_deg, longitude_deg, altitude_m), mask, (start, length)) in cases {
            let satellite = Satellite::from_tle(line1, line2).unwrap();
            let station = GroundStation {
                latitude_deg,
                longitude_deg,
                altitude_m,
            };
            let start = UtcInstant::from_unix_microseconds(start);
            let end = start.add_microseconds(length);
            let options = PassFinderOptions::default().with_elevation_mask_deg(mask);
            let find = |options| {
                find_passes_for_satellite(&satellite, station, start, end, options).unwrap()
            };
            let passes = find(options);
            let fine = find(
                options
                    .with_coarse_step_seconds(60.0)
                    .with_time_tolerance_seconds(1.0e-3),
            );
            assert_eq!(passes.len(), fine.len(), "{line2}");
            for (pass, fine) in passes.iter().zip(&fine) {
                for (a, b) in [(pass.aos, fine.aos), (pass.los, fine.los)] {
                    assert!(
                        a.diff_microseconds(b).abs() < 1_000_000,
                        "{pass:?} {fine:?}"
                    );
                }
                assert!((pass.max_elevation_deg - fine.max_elevation_deg).abs() < 1.0e-3);
            }
        }
    }

    #[test]
    fn every_piece_of_a_long_scan_fits_one_event_finder() {
        let limit = EVENT_FINDER_COARSE_SAMPLE_LIMIT;
        let mut shortened = 0;
        for step_us in (1..=2_000).chain((100_000..=5_000_000).step_by(33_333)) {
            let step_seconds = offset_seconds(step_us);
            for total_steps in [limit, 2_100_000, 7_345_678] {
                let total_us = step_us * total_steps;
                let steps = event_finder_segment_steps(total_us, step_us, step_seconds);
                assert!(steps == limit || steps == limit - 1);
                shortened += i32::from(steps < limit);
                let mut start_us = 0;
                loop {
                    let end_us =
                        total_us.min(start_us + max_event_finder_segment_us(step_us, steps));
                    let seconds = offset_seconds(end_us) - offset_seconds(start_us);
                    assert!(
                        (seconds / step_seconds).ceil() <= limit as f64,
                        "{step_us} us"
                    );
                    if end_us == total_us {
                        break;
                    }
                    start_us += event_finder_segment_stride_us(step_us, steps);
                }
            }
        }
        // Whole seconds do not round, so their pieces keep the full length.
        for step_seconds in 1..=2_000 {
            let step_us = step_seconds * MICROSECONDS_PER_SECOND_I64;
            assert_eq!(
                event_finder_segment_steps(3 * limit * step_us, step_us, step_seconds as f64),
                limit
            );
        }
        assert!(shortened > 0);
    }

    #[test]
    fn segmented_crossings_long_window_match_under_cap_event_finder() {
        let total_us = 181 * SECONDS_PER_DAY_I64 * MICROSECONDS_PER_SECOND_I64;
        let step_us = 15 * MICROSECONDS_PER_SECOND_I64;
        let step_seconds = step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
        let time_tolerance_seconds = 1.0e-3;
        let total_seconds = offset_seconds(total_us);
        assert!(
            (total_seconds / step_seconds).ceil() > EVENT_FINDER_COARSE_SAMPLE_LIMIT as f64,
            "181-day LEO-rate scan should exceed one EventFinder coarse budget"
        );
        assert_eq!(
            EventFinder::new(0.0, total_seconds, step_seconds, time_tolerance_seconds)
                .expect("valid long event window")
                .find_crossings(synthetic_pass_wave, 0.0)
                .unwrap_err(),
            EventFinderError::InvalidInput {
                field: "step_seconds",
                reason: "too many samples",
            }
        );

        let segmented = find_segmented_crossings(
            synthetic_pass_wave,
            total_us,
            step_us,
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("segmented long-window crossings succeed");
        assert!(!segmented.is_empty());

        let boundary_us = event_finder_segment_stride_us(step_us, EVENT_FINDER_COARSE_SAMPLE_LIMIT);
        assert!(0 < boundary_us && boundary_us < total_us);
        let reference_start_us = boundary_us - 12 * 60 * 60 * MICROSECONDS_PER_SECOND_I64;
        let reference_end_us = boundary_us + 12 * 60 * 60 * MICROSECONDS_PER_SECOND_I64;
        let reference = EventFinder::new(
            offset_seconds(reference_start_us),
            offset_seconds(reference_end_us),
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("valid under-cap reference window")
        .find_crossings(synthetic_pass_wave, 0.0)
        .expect("under-cap reference crossings succeed");
        let segmented_boundary: Vec<_> = segmented
            .iter()
            .copied()
            .filter(|crossing| {
                let crossing_us = crossing_offset_us(*crossing);
                reference_start_us <= crossing_us && crossing_us <= reference_end_us
            })
            .collect();

        assert!(!reference.is_empty());
        assert_eq!(segmented_boundary.len(), reference.len());
        for (actual, expected) in segmented_boundary.iter().zip(&reference) {
            assert_eq!(actual.direction, expected.direction);
            assert!(
                (actual.time_seconds - expected.time_seconds).abs() <= time_tolerance_seconds,
                "segmented event time diverged from under-cap EventFinder reference"
            );
        }
    }

    #[test]
    fn segmented_crossings_boundary_plateaus_match_under_cap_event_finder() {
        let step_us = 10;
        let step_seconds = offset_seconds(step_us);
        let time_tolerance_seconds = 1.0e-12;
        let total_us =
            max_event_finder_segment_us(step_us, EVENT_FINDER_COARSE_SAMPLE_LIMIT) + 1_000;
        let boundary_us = event_finder_segment_stride_us(step_us, EVENT_FINDER_COARSE_SAMPLE_LIMIT);
        let reference_start_us = boundary_us - 2 * step_us;
        let reference_end_us = boundary_us + 4 * step_us;
        let plateau = |right_value: f64| {
            move |time_seconds: f64| {
                let offset_us = (time_seconds * MICROSECONDS_PER_SECOND_I64 as f64).round() as i64;
                if boundary_us <= offset_us && offset_us <= boundary_us + 2 * step_us {
                    0.0
                } else if offset_us < boundary_us {
                    -1.0
                } else {
                    right_value
                }
            }
        };

        let same_side = plateau(-1.0);
        let same_reference = EventFinder::new(
            offset_seconds(reference_start_us),
            offset_seconds(reference_end_us),
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("valid same-side reference window")
        .find_crossings(same_side, 0.0)
        .expect("same-side reference scan succeeds");
        let same_segmented = find_segmented_crossings(
            same_side,
            total_us,
            step_us,
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("same-side segmented scan succeeds");
        let same_segmented_boundary: Vec<_> = same_segmented
            .iter()
            .copied()
            .filter(|crossing| {
                let crossing_us = crossing_offset_us(*crossing);
                reference_start_us <= crossing_us && crossing_us <= reference_end_us
            })
            .collect();

        assert!(same_reference.is_empty());
        assert_eq!(same_segmented_boundary, same_reference);

        let opposite_side = plateau(1.0);
        let opposite_reference = EventFinder::new(
            offset_seconds(reference_start_us),
            offset_seconds(reference_end_us),
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("valid opposite-side reference window")
        .find_crossings(opposite_side, 0.0)
        .expect("opposite-side reference scan succeeds");
        let opposite_segmented = find_segmented_crossings(
            opposite_side,
            total_us,
            step_us,
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("opposite-side segmented scan succeeds");
        let opposite_segmented_boundary: Vec<_> = opposite_segmented
            .iter()
            .copied()
            .filter(|crossing| {
                let crossing_us = crossing_offset_us(*crossing);
                reference_start_us <= crossing_us && crossing_us <= reference_end_us
            })
            .collect();

        assert_eq!(opposite_reference.len(), 1);
        assert_eq!(opposite_segmented_boundary.len(), opposite_reference.len());
        for (actual, expected) in opposite_segmented_boundary.iter().zip(&opposite_reference) {
            assert_eq!(actual.direction, expected.direction);
            assert!(
                (crossing_offset_us(*actual) - crossing_offset_us(*expected)).abs() <= 1,
                "segmented plateau crossing time diverged from under-cap reference"
            );
        }
    }

    #[test]
    fn segmented_culmination_long_window_stays_under_event_sample_cap() {
        let start = UtcInstant::from_unix_microseconds(0);
        let step_us = 10;
        let total_us =
            max_event_finder_segment_us(step_us, EVENT_FINDER_COARSE_SAMPLE_LIMIT) + 1_000;
        let peak_offset_us =
            event_finder_segment_stride_us(step_us, EVENT_FINDER_COARSE_SAMPLE_LIMIT) + 500;
        let end = start.add_microseconds(total_us);
        let peak_time = start.add_microseconds(peak_offset_us);
        let step_seconds = offset_seconds(step_us);
        let time_tolerance_seconds = 1.0e-6;
        #[allow(clippy::disallowed_methods)] // literal exponent
        let elevation = |dt: UtcInstant| {
            let centered_us = (dt.diff_microseconds(start) - peak_offset_us) as f64;
            42.0 - (centered_us / 10_000.0).powi(2)
        };

        assert!(
            peak_offset_us > max_event_finder_segment_us(step_us, EVENT_FINDER_COARSE_SAMPLE_LIMIT)
        );
        assert_eq!(
            EventFinder::new(
                0.0,
                offset_seconds(total_us),
                step_seconds,
                time_tolerance_seconds
            )
            .expect("valid long event window")
            .find_extrema(|offset_seconds| elevation(instant_at_offset_seconds(
                start,
                offset_seconds
            )))
            .unwrap_err(),
            EventFinderError::InvalidInput {
                field: "step_seconds",
                reason: "too many samples",
            }
        );

        let (culmination, max_elevation) =
            find_culmination_with(start, end, step_us, 1, unbounded_window(), elevation)
                .expect("segmented long-window culmination succeeds");

        assert!(
            (culmination.unix_microseconds() - peak_time.unix_microseconds()).abs() <= 1,
            "culmination should stay on the synthetic peak"
        );
        assert!(
            (max_elevation - elevation(peak_time)).abs() <= 1.0e-12,
            "max elevation should come from the synthetic peak"
        );
    }

    #[test]
    fn segmented_extrema_short_window_matches_direct_event_finder() {
        let start = UtcInstant::from_unix_microseconds(0);
        let total_us = 10 * MICROSECONDS_PER_SECOND_I64;
        let step_us = 500_000;
        let step_seconds = offset_seconds(step_us);
        let time_tolerance_seconds = 1.0e-4;
        let elevation = |offset_seconds| {
            multi_stationary_elevation(instant_at_offset_seconds(start, offset_seconds))
        };

        let direct = EventFinder::new(
            0.0,
            offset_seconds(total_us),
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("valid short event window")
        .find_extrema(elevation)
        .expect("direct short-window extrema succeeds");
        let segmented = find_segmented_extrema(
            elevation,
            total_us,
            step_us,
            step_seconds,
            time_tolerance_seconds,
        )
        .expect("segmented short-window extrema succeeds");

        assert_eq!(segmented, direct);
    }

    #[test]
    fn find_passes_matches_predict_passes_and_resists_coarse_drop() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 20, 0, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();

        // Existing reference path at a fine step.
        let reference = predict_passes(
            &elements,
            station,
            start,
            end,
            PassPredictionOptions {
                min_elevation_deg: 0.0,
                step_seconds: 10,
            },
        )
        .expect("valid pass-prediction step");
        // Dense finder at mask 0 must reproduce it.
        let mine = find_passes(
            &elements,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: 0.0,
                coarse_step_seconds: 10.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("valid pass-finder step");
        // The same reference path at a coarse step drops passes.
        let coarse = predict_passes(
            &elements,
            station,
            start,
            end,
            PassPredictionOptions {
                min_elevation_deg: 0.0,
                step_seconds: 900,
            },
        )
        .expect("valid pass-prediction step");

        assert!(reference.len() >= 2);
        assert_eq!(mine.len(), reference.len());
        assert!(coarse.len() < reference.len());

        for (m, r) in mine.iter().zip(reference.iter()) {
            assert!(
                (m.aos.unix_microseconds() - r.rise.unix_microseconds()).abs() < 1_000,
                "AOS within 1 ms of reference rise"
            );
            assert!(
                (m.los.unix_microseconds() - r.set.unix_microseconds()).abs() < 1_000,
                "LOS within 1 ms of reference set"
            );
            assert!(
                (m.culmination.unix_microseconds() - r.max_elevation_time.unix_microseconds())
                    .abs()
                    < 1_000,
                "culmination within 1 ms of reference peak time"
            );
            assert!(
                (m.max_elevation_deg - r.max_elevation_deg).abs() < 1.0e-7,
                "max elevation within 1e-7 deg of reference"
            );
        }
    }

    #[test]
    fn find_passes_extrema_culmination_matches_predict_passes_peak() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();
        let reference = predict_passes(
            &elements,
            station,
            start,
            end,
            PassPredictionOptions {
                min_elevation_deg: 0.0,
                step_seconds: 10,
            },
        )
        .expect("valid pass-prediction step");
        let found = find_passes(
            &elements,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: 0.0,
                coarse_step_seconds: 10.0,
                time_tolerance_seconds: 1.0e-4,
            },
        )
        .expect("valid pass-finder step");

        assert_eq!(reference.len(), 1);
        assert_eq!(found.len(), reference.len());
        let expected = reference[0];
        let actual = found[0];
        assert!(
            (actual.culmination.unix_microseconds()
                - expected.max_elevation_time.unix_microseconds())
            .abs()
                < 1_000,
            "culmination within 1 ms of legacy peak time"
        );
        assert!(
            (actual.max_elevation_deg - expected.max_elevation_deg).abs() < 1.0e-7,
            "max elevation within 1e-7 deg of legacy peak"
        );

        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let span_seconds =
            actual.los.diff_microseconds(actual.aos) as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
        let extrema = EventFinder::new(0.0, span_seconds, 10.0, 1.0e-4)
            .expect("valid event-finder window")
            .find_extrema(|offset_seconds| {
                strict_elevation_at(
                    &satellite,
                    instant_at_offset_seconds(actual.aos, offset_seconds),
                    station,
                )
            })
            .expect("finite elevation predicate");
        let peak = extrema
            .iter()
            .filter(|event| event.kind == ExtremumKind::Maximum)
            .max_by(|a, b| {
                a.value
                    .partial_cmp(&b.value)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("pass has an interior maximum");
        let peak_time = instant_at_offset_seconds(actual.aos, peak.time_seconds);

        assert!(
            (actual.culmination.unix_microseconds() - peak_time.unix_microseconds()).abs() <= 1_000,
            "pass culmination follows the shared extrema finder"
        );
        assert!(
            (actual.max_elevation_deg - strict_elevation_at(&satellite, peak_time, station)).abs()
                < 1.0e-7,
            "pass max elevation follows the shared extrema finder"
        );
    }

    #[test]
    fn robust_crossing_step_honors_requested_step_for_geo_like_orbit() {
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let satellite =
            Satellite::from_elements_with_opsmode(&geo_like_fixture_elements(), OpsMode::Improved)
                .expect("GEO-like fixture initializes");
        let requested_step_us = 900 * MICROSECONDS_PER_SECOND_I64;
        let orbit_step_us = fastest_orbit_fraction_step_us(&satellite)
            .expect("GEO-like orbit has a finite safe step");

        assert!(orbit_step_us >= requested_step_us);
        assert_eq!(
            robust_crossing_step_us(&satellite, station, 0.0, requested_step_us),
            requested_step_us
        );
    }

    #[test]
    fn robust_crossing_step_substeps_fast_orbit_by_orbit_bound() {
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let satellite =
            Satellite::from_elements_with_opsmode(&iss_2024_12_19_elements(), OpsMode::Improved)
                .expect("ISS fixture initializes");
        let requested_step_us = 900 * MICROSECONDS_PER_SECOND_I64;
        let orbit_step_us =
            fastest_orbit_fraction_step_us(&satellite).expect("ISS orbit has a finite safe step");

        assert!(orbit_step_us < requested_step_us);
        assert_eq!(
            robust_crossing_step_us(&satellite, station, 0.0, requested_step_us),
            orbit_step_us
        );
    }

    #[test]
    fn find_passes_geometry_step_finds_high_mask_pass_period_step_skips() {
        let elements = iss_2024_12_19_elements();
        let satellite = Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved)
            .expect("ISS fixture initializes");
        let peak_seed = UtcInstant::from_utc(2024, 12, 19, 12, 37, 35, 0).unwrap();
        let station = station_under_satellite(&satellite, peak_seed);
        let orbit_step_us =
            fastest_orbit_fraction_step_us(&satellite).expect("ISS orbit has finite step");
        let requested_step_us = 900 * MICROSECONDS_PER_SECOND_I64;

        let reference = find_passes_for_satellite(
            &satellite,
            station,
            peak_seed.add_microseconds(-30 * 60 * MICROSECONDS_PER_SECOND_I64),
            peak_seed.add_microseconds(30 * 60 * MICROSECONDS_PER_SECOND_I64),
            PassFinderOptions {
                elevation_mask_deg: 0.0,
                coarse_step_seconds: 1.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("fine overhead reference succeeds");
        let reference_pass = reference
            .iter()
            .max_by(|a, b| {
                a.max_elevation_deg
                    .partial_cmp(&b.max_elevation_deg)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("overhead station has a visible ISS pass");
        let mask = 85.0;
        assert!(
            reference_pass.max_elevation_deg > mask,
            "subpoint pass should clear the high mask"
        );

        let half_phase_us = orbit_step_us / 2;
        let side_us = 20 * orbit_step_us + half_phase_us;
        let start = reference_pass.culmination.add_microseconds(-side_us);
        let end = reference_pass.culmination.add_microseconds(side_us);
        let span_seconds = end.diff_microseconds(start) as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
        let orbit_step_seconds = orbit_step_us as f64 / MICROSECONDS_PER_SECOND_I64 as f64;

        let period_only_crossings = EventFinder::new(0.0, span_seconds, orbit_step_seconds, 1.0e-3)
            .expect("valid period-only window")
            .find_crossings(
                PassSearch {
                    satellite: &satellite,
                    ground_station: station,
                    start_time: start,
                    end_time: end,
                    step_us: orbit_step_us,
                    tol_us: 1_000,
                    mask,
                    gate: strict_gate(),
                },
                0.0,
            )
            .expect("finite period-only masked elevation predicate");
        assert!(
            period_only_crossings.is_empty(),
            "period-only robust step should skip this narrow high-mask pass"
        );

        let geometry_step_us =
            robust_crossing_step_us(&satellite, station, mask, requested_step_us);
        assert!(
            geometry_step_us < orbit_step_us,
            "high-mask geometry step should refine below the orbital step"
        );

        let fine = find_passes_for_satellite(
            &satellite,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: mask,
                coarse_step_seconds: 0.5,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("fine high-mask pass search succeeds");
        let robust = find_passes_for_satellite(
            &satellite,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: mask,
                coarse_step_seconds: 900.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("geometry-aware high-mask pass search succeeds");

        assert_eq!(fine.len(), 1);
        assert_eq!(robust.len(), fine.len());
        assert_pass_close(&robust[0], &fine[0], 1_000, 1.0e-3);
        assert!(robust[0].max_elevation_deg > mask);
    }

    #[test]
    fn culmination_refines_selected_maximum_not_first_rate_zero() {
        let start = UtcInstant::from_unix_microseconds(0);
        let end = start.add_microseconds(10 * MICROSECONDS_PER_SECOND_I64);

        let whole_window = refine_culmination_rate_zero(
            &multi_stationary_elevation,
            start,
            end,
            100,
            unbounded_window(),
        )
        .expect("whole-window rate signs bracket some stationary point");
        let (culmination, max_elevation) = find_culmination_with(
            start,
            end,
            500_000,
            100,
            unbounded_window(),
            multi_stationary_elevation,
        )
        .expect("synthetic pass culmination should resolve");

        let whole_window_offset =
            whole_window.0.diff_microseconds(start) as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
        let selected_offset =
            culmination.diff_microseconds(start) as f64 / MICROSECONDS_PER_SECOND_I64 as f64;

        assert!(
            whole_window_offset < 3.0,
            "whole-window rate bisection locked onto offset {whole_window_offset}"
        );
        assert!(
            (selected_offset - 8.5).abs() < 0.05,
            "selected maximum should refine near 8.5 s, got {selected_offset}"
        );
        assert!(
            max_elevation > whole_window.1 + 15.0,
            "selected culmination should beat the earlier stationary point"
        );
        assert!(
            max_elevation > 25.0,
            "selected maximum elevation should stay on the high synthetic peak"
        );
    }

    /// Passes of 1000 s sampled every 100 s, with a crest that no sample shows as
    /// maximum: 30 s from either end, alone or beside a lower maximum in the middle.
    #[test]
    fn a_crest_in_the_first_or_last_step_is_the_culmination() {
        let start = UtcInstant::from_unix_microseconds(0);
        let end = start.add_microseconds(1_000 * MICROSECONDS_PER_SECOND_I64);
        let window = (start, end);
        let find = |elevation: &dyn Fn(f64) -> f64| {
            let (time, height) =
                find_culmination_with(start, end, 100_000_000, 1_000, window, |dt| {
                    elevation(dt.diff_microseconds(start) as f64 / 1.0e6)
                })
                .unwrap();
            assert_eq!(
                height,
                elevation(time.diff_microseconds(start) as f64 / 1.0e6)
            );
            time.diff_microseconds(start) as f64 / 1.0e6
        };
        let alone = |t: f64| 40.0 - (t - 30.0) * (t - 30.0) * 1.0e-4;
        let beside = |t: f64| {
            let middle = 30.0 - (t - 500.0) * (t - 500.0) * 1.0e-3;
            middle.max(alone(t))
        };
        for elevation in [&alone as &dyn Fn(f64) -> f64, &beside] {
            let at_start = find(elevation);
            assert!(at_start > 0.0 && at_start < 100.0, "{at_start}");
            let at_end = find(&|t| elevation(1_000.0 - t));
            assert!((at_start + at_end - 1_000.0).abs() < 0.01, "{at_end}");
        }
        assert!((find(&alone) - 30.0).abs() < 0.01);
        // Falling from the start on, or rising to the end: the end itself.
        assert_eq!(find(&|t| 40.0 - t * 0.01), 0.0);
        assert_eq!(find(&|t| 20.0 + t * 0.01), 1_000.0);
    }

    #[test]
    fn a_window_that_opens_beside_a_crest_has_it_as_culmination() {
        let satellite = Satellite::from_elements(&iss_2024_12_19_elements()).unwrap();
        let station = GroundStation {
            latitude_deg: 40.0,
            longitude_deg: -74.0,
            altitude_m: 0.0,
        };
        let day = UtcInstant::from_utc(2024, 12, 19, 13, 0, 0, 0).unwrap();
        let options = PassFinderOptions::default().with_time_tolerance_seconds(1.0e-3);
        let find = |start, end| {
            find_passes_for_satellite(&satellite, station, start, end, options).unwrap()
        };
        let passes = find(day, day.add_microseconds(86_400_000_000));
        assert!(!passes.is_empty());
        for pass in passes {
            for before_us in [1_500_000, 3_000_000, 7_000_000] {
                let start = pass.culmination.add_microseconds(-before_us);
                let cut = find(start, pass.los.add_microseconds(60_000_000))[0];
                assert_eq!(cut.aos, start);
                assert!(
                    cut.culmination.diff_microseconds(pass.culmination).abs() <= 50_000,
                    "{before_us} {cut:?} {pass:?}"
                );
                assert!((cut.max_elevation_deg - pass.max_elevation_deg).abs() < 1.0e-4);
            }
        }
    }

    #[test]
    fn event_finder_elevation_crossings_match_predict_passes() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 20, 0, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();

        let reference = predict_passes(
            &elements,
            station,
            start,
            end,
            PassPredictionOptions {
                min_elevation_deg: 0.0,
                step_seconds: 10,
            },
        )
        .expect("valid pass-prediction step");
        assert!(reference.len() >= 2);

        let span_seconds = end.diff_microseconds(start) as f64 / MICROSECONDS_PER_SECOND_I64 as f64;
        let crossings = EventFinder::new(0.0, span_seconds, 10.0, 1.0e-4)
            .expect("valid event-finder window")
            .find_crossings(
                |offset_seconds| {
                    strict_elevation_at(
                        &satellite,
                        instant_at_offset_seconds(start, offset_seconds),
                        station,
                    )
                },
                0.0,
            )
            .expect("finite elevation predicate");
        let found = find_passes(
            &elements,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: 0.0,
                coarse_step_seconds: 10.0,
                time_tolerance_seconds: 1.0e-4,
            },
        )
        .expect("valid pass-finder step");

        assert_eq!(crossings.len(), reference.len() * 2);
        assert_eq!(found.len(), reference.len());

        for (pass_index, pass) in reference.iter().enumerate() {
            let rise = crossings[pass_index * 2];
            let set = crossings[pass_index * 2 + 1];
            assert_eq!(rise.direction, CrossingDirection::Rising);
            assert_eq!(set.direction, CrossingDirection::Falling);

            let rise_time = instant_at_offset_seconds(start, rise.time_seconds);
            let set_time = instant_at_offset_seconds(start, set.time_seconds);
            assert!(
                (rise_time.unix_microseconds() - pass.rise.unix_microseconds()).abs() < 1_000,
                "event finder rise within 1 ms of predict_passes"
            );
            assert!(
                (set_time.unix_microseconds() - pass.set.unix_microseconds()).abs() < 1_000,
                "event finder set within 1 ms of predict_passes"
            );
            assert!(
                (found[pass_index].aos.unix_microseconds() - rise_time.unix_microseconds()).abs()
                    <= 100,
                "pass finder AOS follows event-finder rise within snap tolerance"
            );
            assert!(
                (found[pass_index].los.unix_microseconds() - set_time.unix_microseconds()).abs()
                    <= 100,
                "pass finder LOS follows event-finder set within snap tolerance"
            );
        }
    }

    #[test]
    fn event_finder_pass_peak_equal_to_mask_emits_no_crossing() {
        let day_start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let day_end = UtcInstant::from_utc(2024, 12, 20, 0, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let reference = find_passes(
            &elements,
            station,
            day_start,
            day_end,
            PassFinderOptions {
                elevation_mask_deg: 0.0,
                coarse_step_seconds: 10.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("valid pass-finder step");
        assert!(!reference.is_empty());

        let peak_time = reference[0].culmination;
        let mask = strict_elevation_at(&satellite, peak_time, station);
        let step_us = 10 * MICROSECONDS_PER_SECOND_I64;
        let start = peak_time.add_microseconds(-step_us);
        let end = peak_time.add_microseconds(step_us);
        let search = PassSearch {
            satellite: &satellite,
            ground_station: station,
            start_time: start,
            end_time: end,
            step_us,
            tol_us: 1_000,
            mask,
            gate: strict_gate(),
        };
        assert!(search.masked_elevation_at(start) < 0.0);
        assert_eq!(
            search.masked_elevation_at(peak_time).to_bits(),
            0.0_f64.to_bits()
        );
        assert!(search.masked_elevation_at(end) < 0.0);

        let crossings = EventFinder::new(0.0, 20.0, 10.0, 1.0e-3)
            .expect("valid event-finder window")
            .find_crossings(search, 0.0)
            .expect("finite masked elevation predicate");
        assert!(
            crossings.is_empty(),
            "peak tangent at the mask must not emit AOS/LOS crossings"
        );

        let found = find_passes(
            &elements,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: mask,
                coarse_step_seconds: 10.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("valid pass-finder step");
        assert!(found.is_empty());
    }

    #[test]
    fn assemble_passes_seeds_exact_aos_but_not_exact_los_window_start() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 20, 0, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let options = PassFinderOptions {
            elevation_mask_deg: 0.0,
            coarse_step_seconds: 10.0,
            time_tolerance_seconds: 1.0e-3,
        };

        let reference =
            find_passes(&elements, station, start, end, options).expect("valid pass-finder step");
        assert!(reference.len() >= 2);
        let search_step_us =
            robust_crossing_step_us(&satellite, station, 0.0, 10 * MICROSECONDS_PER_SECOND_I64);

        let aos_at_window_start = reference[0].aos;
        let aos_mask = strict_elevation_at(&satellite, aos_at_window_start, station);
        assert!(
            strict_elevation_at(
                &satellite,
                aos_at_window_start.add_microseconds(-MICROSECONDS_PER_SECOND_I64),
                station,
            ) < aos_mask
        );
        assert!(
            strict_elevation_at(
                &satellite,
                aos_at_window_start.add_microseconds(MICROSECONDS_PER_SECOND_I64),
                station,
            ) > aos_mask
        );

        let aos_search = PassSearch {
            satellite: &satellite,
            ground_station: station,
            start_time: aos_at_window_start,
            end_time: end,
            step_us: search_step_us,
            tol_us: 1_000,
            mask: aos_mask,
            gate: strict_gate(),
        };
        let first_los_offset_seconds = reference[0].los.diff_microseconds(aos_at_window_start)
            as f64
            / MICROSECONDS_PER_SECOND_I64 as f64;
        let aos_found = assemble_passes_from_crossings(
            aos_search,
            vec![CrossingEvent {
                time_seconds: first_los_offset_seconds,
                value: 0.0,
                threshold: 0.0,
                direction: CrossingDirection::Falling,
            }],
        )
        .expect("exact AOS assembly succeeds");

        assert_eq!(aos_found.len(), 1);
        assert_eq!(aos_found[0].aos, aos_at_window_start);
        assert!(aos_found[0].los > aos_at_window_start);

        let los_at_window_start = reference[0].los;
        let los_mask = strict_elevation_at(&satellite, los_at_window_start, station);
        assert!(
            strict_elevation_at(
                &satellite,
                los_at_window_start.add_microseconds(-MICROSECONDS_PER_SECOND_I64),
                station,
            ) > los_mask
        );
        assert!(
            strict_elevation_at(
                &satellite,
                los_at_window_start.add_microseconds(MICROSECONDS_PER_SECOND_I64),
                station,
            ) < los_mask
        );

        let los_search = PassSearch {
            satellite: &satellite,
            ground_station: station,
            start_time: los_at_window_start,
            end_time: end,
            step_us: search_step_us,
            tol_us: 1_000,
            mask: los_mask,
            gate: strict_gate(),
        };
        let next_aos_offset_seconds = reference[1].aos.diff_microseconds(los_at_window_start)
            as f64
            / MICROSECONDS_PER_SECOND_I64 as f64;
        let next_los_offset_seconds = reference[1].los.diff_microseconds(los_at_window_start)
            as f64
            / MICROSECONDS_PER_SECOND_I64 as f64;
        let los_found = assemble_passes_from_crossings(
            los_search,
            vec![
                CrossingEvent {
                    time_seconds: next_aos_offset_seconds,
                    value: 0.0,
                    threshold: 0.0,
                    direction: CrossingDirection::Rising,
                },
                CrossingEvent {
                    time_seconds: next_los_offset_seconds,
                    value: 0.0,
                    threshold: 0.0,
                    direction: CrossingDirection::Falling,
                },
            ],
        )
        .expect("exact LOS assembly succeeds");

        assert_eq!(los_found.len(), 1);
        assert!(los_found[0].aos > los_at_window_start);
        assert!(los_found[0].aos < los_found[0].los);
    }

    #[test]
    fn find_passes_does_not_seed_at_exact_los_window_start() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 20, 0, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let options = PassFinderOptions {
            elevation_mask_deg: 0.0,
            coarse_step_seconds: 10.0,
            time_tolerance_seconds: 1.0e-3,
        };

        let reference =
            find_passes(&elements, station, start, end, options).expect("valid pass-finder step");
        assert!(reference.len() >= 2);
        let los_at_window_start = reference[0].los;
        let mask = strict_elevation_at(&satellite, los_at_window_start, station);
        assert!(
            strict_elevation_at(
                &satellite,
                los_at_window_start.add_microseconds(-MICROSECONDS_PER_SECOND_I64),
                station,
            ) > mask
        );
        assert!(
            strict_elevation_at(
                &satellite,
                los_at_window_start.add_microseconds(MICROSECONDS_PER_SECOND_I64),
                station,
            ) < mask
        );

        let found = find_passes(
            &elements,
            station,
            los_at_window_start,
            end,
            PassFinderOptions {
                elevation_mask_deg: mask,
                ..options
            },
        )
        .expect("valid pass-finder step");

        assert!(
            !found.is_empty(),
            "later pass after a real rising crossing should still be found"
        );
        assert!(
            found.iter().all(|pass| pass.aos > los_at_window_start),
            "window-start LOS must not be seeded as a phantom AOS"
        );
        assert!(found.iter().all(|pass| pass.aos < pass.los));
    }

    #[test]
    fn find_passes_substeps_coarse_scan_for_short_masked_pass() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let mask = 12.0;
        let span_seconds = end.diff_microseconds(start) as f64 / MICROSECONDS_PER_SECOND_I64 as f64;

        let naive_crossings = EventFinder::new(0.0, span_seconds, 900.0, 1.0e-3)
            .expect("valid event-finder window")
            .find_crossings(
                |offset_seconds| {
                    strict_elevation_at(
                        &satellite,
                        instant_at_offset_seconds(start, offset_seconds),
                        station,
                    ) - mask
                },
                0.0,
            )
            .expect("finite masked elevation predicate");
        assert!(
            naive_crossings.is_empty(),
            "900-second naive scan should skip this short masked pass"
        );

        let reference = find_passes(
            &elements,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: mask,
                coarse_step_seconds: 10.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("valid pass-finder step");
        let robust = find_passes(
            &elements,
            station,
            start,
            end,
            PassFinderOptions {
                elevation_mask_deg: mask,
                coarse_step_seconds: 900.0,
                time_tolerance_seconds: 1.0e-3,
            },
        )
        .expect("valid pass-finder step");

        assert_eq!(reference.len(), 1);
        assert_eq!(robust.len(), reference.len());
        assert_pass_close(&robust[0], &reference[0], 1_000, 1.0e-7);
        assert!(robust[0].max_elevation_deg > mask);
    }

    #[test]
    fn find_passes_applies_elevation_mask() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 20, 0, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();

        let opts = |mask: f64| PassFinderOptions {
            elevation_mask_deg: mask,
            coarse_step_seconds: 10.0,
            time_tolerance_seconds: 1.0e-3,
        };

        let all =
            find_passes(&elements, station, start, end, opts(0.0)).expect("valid pass-finder step");
        let high = find_passes(&elements, station, start, end, opts(40.0))
            .expect("valid pass-finder step");

        // A higher mask admits no more passes than a lower one, and every pass
        // it keeps culminates above the mask.
        assert!(high.len() <= all.len());
        for pass in &high {
            assert!(pass.max_elevation_deg >= 40.0);
            // AOS precedes culmination precedes LOS.
            assert!(pass.aos.unix_microseconds() <= pass.culmination.unix_microseconds());
            assert!(pass.culmination.unix_microseconds() <= pass.los.unix_microseconds());
        }
    }

    #[test]
    fn pass_and_visibility_apis_reject_invalid_station_and_thresholds() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 1, 0, 0, 0).unwrap();
        let datetime = UtcInstant::from_utc(2024, 1, 1, 12, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let invalid_station = GroundStation {
            latitude_deg: 91.0,
            ..station
        };
        let elements = iss_2024_12_19_elements();

        assert_invalid_pass_field_with_reason(
            predict_passes(
                &elements,
                invalid_station,
                start,
                end,
                PassPredictionOptions::default(),
            )
            .unwrap_err(),
            "ground_station.latitude_deg",
            "out of range",
        );
        assert_invalid_pass_field_with_reason(
            predict_passes(
                &elements,
                station,
                start,
                end,
                PassPredictionOptions {
                    min_elevation_deg: f64::INFINITY,
                    step_seconds: 60,
                },
            )
            .unwrap_err(),
            "min_elevation_deg",
            "not finite",
        );
        assert_invalid_pass_field_with_reason(
            find_passes(
                &elements,
                station,
                start,
                end,
                PassFinderOptions {
                    elevation_mask_deg: 91.0,
                    coarse_step_seconds: 10.0,
                    time_tolerance_seconds: 1.0e-3,
                },
            )
            .unwrap_err(),
            "elevation_mask_deg",
            "out of range",
        );
        assert_invalid_pass_field_with_reason(
            visible_from_constellation(&[], station, datetime, f64::NAN).unwrap_err(),
            "min_elevation_deg",
            "not finite",
        );
    }

    #[test]
    fn pass_planners_reject_zero_coarse_steps_and_negative_controls() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 1, 0, 0, 0).unwrap();
        let station = london();
        let elements = iss_2024_12_19_elements();

        assert_invalid_pass_field(
            predict_passes(
                &elements,
                station,
                start,
                end,
                PassPredictionOptions {
                    min_elevation_deg: 0.0,
                    step_seconds: -1,
                },
            )
            .unwrap_err(),
            "step_seconds",
        );
        for coarse_step_seconds in [0.0, -0.0, -1.0] {
            for time_tolerance_seconds in [0.0, 1.0e-3] {
                assert_invalid_pass_field(
                    find_passes(
                        &elements,
                        station,
                        start,
                        end,
                        PassFinderOptions {
                            elevation_mask_deg: 0.0,
                            coarse_step_seconds,
                            time_tolerance_seconds,
                        },
                    )
                    .unwrap_err(),
                    "coarse_step_seconds",
                );
            }
        }
        assert_invalid_pass_field(
            find_passes(
                &elements,
                station,
                start,
                end,
                PassFinderOptions {
                    elevation_mask_deg: 0.0,
                    coarse_step_seconds: 10.0,
                    time_tolerance_seconds: -1.0e-3,
                },
            )
            .unwrap_err(),
            "time_tolerance_seconds",
        );
    }

    #[test]
    fn zero_controls_select_the_default_search() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let elements = iss_2024_12_19_elements();
        assert_eq!(PassPredictionOptions::default().step_seconds, 0);
        assert_eq!(
            PassFinderOptions::default()
                .time_tolerance_seconds
                .to_bits(),
            0.0_f64.to_bits()
        );
        let default = find_passes(
            &elements,
            london(),
            start,
            end,
            PassFinderOptions::default(),
        )
        .unwrap();
        assert_eq!(default.len(), 1);
        let negative_zero = find_passes(
            &elements,
            london(),
            start,
            end,
            PassFinderOptions {
                time_tolerance_seconds: -0.0,
                ..PassFinderOptions::default()
            },
        )
        .unwrap();
        assert_eq!(negative_zero, default);
    }

    /// Positive steps and tolerances keep their 4.3.0 searches, including
    /// the values that bound or refine the default search.
    #[test]
    fn explicit_steps_and_tolerances_keep_the_configured_searches() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 12, 0, 0, 0).unwrap();
        let elements = iss_2024_12_19_elements();
        let default = predict_passes(
            &elements,
            london(),
            start,
            end,
            PassPredictionOptions::default(),
        )
        .unwrap();
        assert_eq!(default.len(), 1);

        // A fixed 4320 s scan: samples 72 minutes apart, an explicit sample
        // at the window end, and bisection of each bracketed crossing.
        let gate = Ut1Gate::new(ValidityMode::Permissive);
        let satellite =
            Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();
        let samples = coarse_scan(&satellite, london(), start, end, 4_320, &gate);
        assert_eq!(samples.len(), 11);
        let fixed: Vec<_> = extract_passes(&samples, &satellite, london(), &gate);
        let explicit = predict_passes(
            &elements,
            london(),
            start,
            end,
            PassPredictionOptions {
                step_seconds: 4_320,
                ..PassPredictionOptions::default()
            },
        )
        .unwrap();
        assert_eq!(explicit, fixed);
        assert_ne!(explicit, default);

        // 0.5 s and 0.5000004 s both refine to 500000 us in the adaptive
        // crossing scan, so an explicit half-second tolerance gives the
        // adaptive search's result rather than the default search's.
        let finder = |time_tolerance_seconds| {
            find_passes(
                &elements,
                london(),
                start,
                end,
                PassFinderOptions {
                    time_tolerance_seconds,
                    ..PassFinderOptions::default()
                },
            )
            .unwrap()
        };
        let half_second = finder(0.5);
        assert_eq!(half_second, finder(0.500_000_4));
        assert_eq!(half_second.len(), 1);
        assert_ne!(half_second, finder(0.0));
    }

    fn assert_pass_close(
        actual: &SatellitePass,
        expected: &SatellitePass,
        time_tolerance_us: i64,
        elevation_tolerance_deg: f64,
    ) {
        assert!(
            (actual.aos.unix_microseconds() - expected.aos.unix_microseconds()).abs()
                <= time_tolerance_us,
            "AOS differs by more than {time_tolerance_us} us"
        );
        assert!(
            (actual.los.unix_microseconds() - expected.los.unix_microseconds()).abs()
                <= time_tolerance_us,
            "LOS differs by more than {time_tolerance_us} us"
        );
        assert!(
            (actual.culmination.unix_microseconds() - expected.culmination.unix_microseconds())
                .abs()
                <= time_tolerance_us,
            "culmination differs by more than {time_tolerance_us} us"
        );
        assert!(
            (actual.max_elevation_deg - expected.max_elevation_deg).abs()
                <= elevation_tolerance_deg,
            "max elevation differs by more than {elevation_tolerance_deg} deg"
        );
    }

    #[test]
    fn pass_finder_rejects_overflowing_coarse_step() {
        let start = UtcInstant::from_utc(2024, 12, 19, 0, 0, 0, 0).unwrap();
        let end = UtcInstant::from_utc(2024, 12, 19, 1, 0, 0, 0).unwrap();
        let station = GroundStation {
            latitude_deg: 51.5074,
            longitude_deg: -0.1278,
            altitude_m: 11.0,
        };
        let elements = iss_2024_12_19_elements();

        assert_invalid_pass_field_with_reason(
            find_passes(
                &elements,
                station,
                start,
                end,
                PassFinderOptions {
                    elevation_mask_deg: 0.0,
                    coarse_step_seconds: 1.0e20,
                    time_tolerance_seconds: 1.0e-3,
                },
            )
            .unwrap_err(),
            "coarse_step_seconds",
            "out of range",
        );
    }

    fn assert_invalid_pass_field(error: PassError, expected: &'static str) {
        assert_invalid_pass_field_with_reason(error, expected, "not positive");
    }

    fn assert_invalid_look_angle_field(
        error: LookAngleError,
        expected: &'static str,
        expected_reason: &'static str,
    ) {
        match error {
            LookAngleError::InvalidInput { field, reason } => {
                assert_eq!(field, expected);
                assert_eq!(reason, expected_reason);
            }
            other => panic!("expected invalid look-angle input for {expected}, got {other:?}"),
        }
    }

    fn assert_invalid_pass_field_with_reason(
        error: PassError,
        expected: &'static str,
        expected_reason: &'static str,
    ) {
        let PassError::InvalidInput { field, reason } = error else {
            panic!("expected an invalid-input pass error, got {error:?}");
        };
        assert_eq!(field, expected);
        assert_eq!(reason, expected_reason);
    }
    #[test]
    fn sgp4_times_are_skyfields_split_bit_for_bit() {
        // `tests/fixtures/skyfield_sgp4/skyfield_sgp4_times.json`, from
        // `gen_skyfield_sgp4_times.py`: for each Unix-microsecond instant,
        // the `(t.whole, t.tai_fraction - leap / 86400)` Skyfield 1.54 passes
        // to SGP4.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/skyfield_sgp4/skyfield_sgp4_times.json"
        ))
        .expect("fixture JSON");
        let bits = |value: &serde_json::Value| {
            u64::from_str_radix(value.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
        };
        let rows = fixture["instants"].as_array().unwrap();
        assert_eq!(rows.len(), 3_306);
        let mut negative_fractions = 0;
        for row in rows {
            let micros = row[0].as_i64().unwrap();
            let split = UtcInstant::from_unix_microseconds(micros).sgp4_julian_date();
            assert_eq!(
                (split.0.to_bits(), split.1.to_bits()),
                (bits(&row[1]), bits(&row[2])),
                "{micros}"
            );
            if split.1 < 0.0 {
                negative_fractions += 1;
            }
        }
        assert_eq!(negative_fractions, 74);
    }

    #[test]
    fn overhead_satellite_keeps_zero_azimuth_and_stays_in_visibility_lists() {
        let frames = TemeEpochFrames::identity();
        let equatorial_station = GroundStation {
            latitude_deg: 0.0,
            longitude_deg: 0.0,
            altitude_m: 0.0,
        };
        let zenith_pred = Prediction {
            position: [10_000.0, 0.0, 0.0],
            velocity: [0.0, 7.5, 0.0],
        };
        let zenith_look = look_with_frames(&zenith_pred, &frames, equatorial_station)
            .expect("exact overhead look angle succeeds");
        assert_eq!(zenith_look.azimuth_deg.to_bits(), 0.0_f64.to_bits());
        assert_eq!(zenith_look.elevation_deg.to_bits(), 90.0_f64.to_bits());
        assert!(zenith_look.range_km > 3_600.0);

        let nadir_pred = Prediction {
            position: [1_000.0, 0.0, 0.0],
            velocity: [0.0, 7.5, 0.0],
        };
        let nadir_look = look_with_frames(&nadir_pred, &frames, equatorial_station)
            .expect("exact nadir look angle succeeds");
        assert_eq!(nadir_look.azimuth_deg.to_bits(), 0.0_f64.to_bits());
        assert_eq!(nadir_look.elevation_deg.to_bits(), (-90.0_f64).to_bits());

        let elements = iss_2024_12_19_elements();
        let satellite = Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved)
            .expect("ISS fixture initializes");
        let datetime = UtcInstant::from_utc(2024, 12, 19, 12, 37, 35, 0).unwrap();
        let overhead_station = station_under_satellite(&satellite, datetime);

        let single = look_angle(&elements, overhead_station, datetime)
            .expect("overhead look_angle succeeds");
        assert_eq!(single.azimuth_deg.to_bits(), 0.0_f64.to_bits());
        assert!(
            (single.elevation_deg - 90.0).abs() < 1.0e-4,
            "el {}",
            single.elevation_deg
        );

        let members = vec![ConstellationMember {
            catalog_number: "25544".to_string(),
            elements: elements.clone(),
        }];
        let visible_constellation =
            visible_from_constellation(&members, overhead_station, datetime, 89.0)
                .expect("overhead visible_from_constellation succeeds");
        assert_eq!(visible_constellation.len(), 1);
        assert_eq!(visible_constellation[0].catalog_number, "25544");
        assert_eq!(
            visible_constellation[0].azimuth_deg.to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            visible_constellation[0].elevation_deg.to_bits(),
            single.elevation_deg.to_bits()
        );

        let satellites = vec![satellite];
        let ids = vec!["25544".to_string()];
        let visible_sats =
            visible_from_satellites(&satellites, &ids, overhead_station, datetime, 89.0)
                .expect("overhead visible_from_satellites succeeds");
        assert_eq!(visible_sats.len(), 1);
        assert_eq!(visible_sats[0].catalog_number, "25544");
        assert_eq!(visible_sats[0].azimuth_deg.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            visible_sats[0].elevation_deg.to_bits(),
            single.elevation_deg.to_bits()
        );
    }
}

#[cfg(test)]
#[path = "passes_frame_tests.rs"]
mod frame_tests;
