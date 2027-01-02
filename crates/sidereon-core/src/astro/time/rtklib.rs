use core::cmp::Ordering;

use super::civil::{
    civil_from_julian_day_number, StatedEpoch, DAYS_PER_GREGORIAN_CYCLE, J2000_JULIAN_DAY_NUMBER,
    J2000_MIDNIGHT_JD, J2000_NOON_OFFSET_S,
};
use super::exact::ExactSeconds;
use super::gps_coord::{GPS_EPOCH_JDN, GPS_EPOCH_TO_J2000_WHOLE_S as GPS_ORIGIN_TO_J2000_S};
use super::model::{Instant, TimeScale};
use super::scales::{
    julian_day_number, tdb_minus_tt_seconds, TDB_TCB_OFFSET_TDB0_S, TDB_TCB_RATE_L_B,
    TT_TCG_RATE_L_G,
};
use crate::astro::constants::time::{
    SECONDS_PER_DAY, SECONDS_PER_DAY_I64, SECONDS_PER_WEEK_I64 as SECONDS_PER_WEEK, TT_MINUS_TAI_S,
};

/// Julian date of the GPS time origin, 2444244.5, in tenths of a day.
const GPS_ORIGIN_JULIAN_DATE_TENTHS: i128 = 10 * GPS_EPOCH_JDN as i128 - 5;

/// Seconds in one Gregorian 400-year cycle of 146,097 days.
const GREGORIAN_CYCLE_S: i128 = DAYS_PER_GREGORIAN_CYCLE as i128 * SECONDS_PER_DAY_I64 as i128;

fn nearest_day_shift(delta: f64) -> i64 {
    (delta.round() as i64 + J2000_NOON_OFFSET_S).rem_euclid(SECONDS_PER_DAY_I64)
        - J2000_NOON_OFFSET_S
}

/// A continuous epoch with separate integer and fractional seconds for RTKLIB
/// time arithmetic. Whole seconds are measured from J2000 in the time system
/// of the source product.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtklibEpoch {
    whole_j2000_s: i64,
    fraction_s: f64,
}

/// Convert a TCG, TDB or TCB reading to terrestrial time.
pub(crate) fn coordinate_epoch_to_tt(raw: RtklibEpoch, scale: TimeScale) -> Option<RtklibEpoch> {
    let reference = RtklibEpoch::from_valid_civil(1977, 1, 1, 0, 0, TT_MINUS_TAI_S)?;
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

impl RtklibEpoch {
    /// The epoch an [`Instant`] holds, in the instant's own time scale, as RTKLIB
    /// holds one in `gtime_t`: the whole second at or before it, and the `f64`
    /// nearest to the rest of the second, ties to even. A split Julian date is
    /// converted exactly before that one rounding. `None` for a non-finite split or
    /// one too far from J2000 to count in whole seconds.
    ///
    /// The count has days of 86,400 s in UTC and GLONASST too, so a `:60` label
    /// has the count of the same fraction of the second after it, as RTKLIB
    /// `epoch2time` counts one. A caller that works on elapsed time asks
    /// [`Instant::leap_second`] which of the two it is.
    pub(crate) fn from_instant(epoch: Instant) -> Option<Self> {
        match epoch.stated() {
            StatedEpoch::LeapSecond(label) => Some(Self::from_raw_parts(
                label.boundary_j2000_s(),
                label.past_60_s(),
            )),
            StatedEpoch::Nanos(nanos) => {
                let whole = i64::try_from(nanos.div_euclid(1_000_000_000)).ok()?;
                let fraction = nanos.rem_euclid(1_000_000_000) as f64 / 1.0e9;
                Some(Self::from_raw_parts(whole, fraction))
            }
            StatedEpoch::Split(split) => {
                if let Some(fast) = Self::from_julian_date_fast(split.jd_whole, split.fraction) {
                    return Some(fast);
                }
                let seconds = ExactSeconds::from_f64(split.jd_whole)?
                    .add(&ExactSeconds::from_f64(split.fraction)?)
                    .sub(&ExactSeconds::from_integer(J2000_JULIAN_DAY_NUMBER.into()))
                    .mul_integer(SECONDS_PER_DAY_I64);
                let (whole, fraction) = whole_and_fraction(&seconds)?;
                Some(Self::from_raw_parts(whole, fraction))
            }
        }
    }

    /// GPS seconds of week, as RTKLIB `time2gpst` forms them: the whole seconds
    /// since the start of the week (the week counted by truncating division from
    /// the GPS origin) plus the fraction, in one `f64` addition.
    pub(crate) fn gps_time_of_week(self) -> f64 {
        let seconds = i128::from(self.whole_j2000_s) + i128::from(GPS_ORIGIN_TO_J2000_S);
        let week = seconds / i128::from(SECONDS_PER_WEEK);
        (seconds - week * i128::from(SECONDS_PER_WEEK)) as f64 + self.fraction_s
    }

    /// The epoch nearest `self` whose second of day is `second_of_day`, for a
    /// second of day counted in a time scale less than half a day from this
    /// epoch's. Where `second_of_day` is the `f64` nearest the second of day of
    /// `self` moved by a whole number of seconds, the result is `self` moved by
    /// those seconds, keeping its fraction. Otherwise it is the whole seconds of
    /// `second_of_day` on the day nearest `self`, with the rest of `second_of_day`
    /// as its fraction. `None` for a second of day outside `[0, 86400)` or a result
    /// outside the whole-second range.
    pub(crate) fn at_second_of_day(self, second_of_day: f64) -> Option<Self> {
        if !(0.0..SECONDS_PER_DAY).contains(&second_of_day) {
            return None;
        }
        let own_whole = self.whole_second_of_day();
        let shift = nearest_day_shift((second_of_day - own_whole as f64) - self.fraction_s);
        if (own_whole + shift).rem_euclid(SECONDS_PER_DAY_I64) as f64 + self.fraction_s
            == second_of_day
        {
            return self.checked_shift_seconds(shift);
        }
        let whole_of_day = second_of_day.floor();
        let shift = nearest_day_shift(whole_of_day - own_whole as f64);
        let whole = self.whole_j2000_s.checked_add(shift)?;
        Some(Self::from_raw_parts(whole, second_of_day - whole_of_day))
    }

    /// Reconcile a GPS second of day with a receive epoch. Preserve the
    /// receive fraction if a whole-second shift agrees to the precision of
    /// the binary J2000 seconds and the second of day. For an exact TT label,
    /// keep the split result of RTKLIB `timeadd` when it gives the supplied GPS
    /// second of day.
    pub(crate) fn at_second_of_day_preserving_fraction(
        self,
        second_of_day: f64,
        civil_label: Option<&super::ExactEpochQuery>,
    ) -> Option<Self> {
        if !(0.0..SECONDS_PER_DAY).contains(&second_of_day) {
            return None;
        }
        let delta = (second_of_day - self.whole_second_of_day() as f64) - self.fraction_s;
        let shift = nearest_day_shift(delta);
        let shifted = self.checked_shift_seconds(shift)?;
        if let Some(gps) = civil_label
            .and_then(|label| self.gps_from_tt_label(label, shift))
            .filter(|gps| gps.second_of_day().min(SECONDS_PER_DAY.next_down()) == second_of_day)
        {
            return Some(gps);
        }
        let magnitude = (self.whole_j2000_s as f64).abs().max(SECONDS_PER_DAY);
        let resolution_s = magnitude.next_up() - magnitude;
        if (delta - delta.round()).abs() <= resolution_s {
            Some(shifted)
        } else {
            self.at_second_of_day(second_of_day)
        }
    }

    fn gps_from_tt_label(self, label: &super::ExactEpochQuery, shift: i64) -> Option<Self> {
        let offset =
            super::timescale_offset_s(super::TimeScale::Tt, super::TimeScale::Gpst).ok()?;
        if shift != offset.round() as i64 {
            return None;
        }
        // RTKLIB splits the binary seconds field of the civil minute before timeadd.
        let minute = self
            .whole_j2000_s
            .checked_sub(self.whole_j2000_s.rem_euclid(60))?;
        let second = label.seconds_since(super::ExactEpoch::new(minute, 0)?);
        let whole = second.floor();
        Self::new(minute.checked_add(whole as i64)?, second - whole)?.checked_add_seconds(offset)
    }

    fn whole_second_of_day(self) -> i64 {
        (i128::from(self.whole_j2000_s) + i128::from(J2000_NOON_OFFSET_S))
            .rem_euclid(i128::from(SECONDS_PER_DAY_I64)) as i64
    }

    pub(crate) fn checked_shift_seconds(self, shift: i64) -> Option<Self> {
        Some(Self::from_raw_parts(
            self.whole_j2000_s.checked_add(shift)?,
            self.fraction_s,
        ))
    }

    /// Day of year, `1.0` at January 1 00:00:00, as RTKLIB `time2doy` forms it:
    /// the whole seconds since January 1 of the epoch's proleptic Gregorian
    /// calendar year plus the fraction, divided by 86400, plus one.
    ///
    /// A Gregorian 400-year cycle is a whole number of days, 146,097, and moves
    /// no calendar date, so the epoch is first moved by whole cycles to the one
    /// between 2000-01-01 and 2400-01-01. The seconds since January 1 are the
    /// same integer there, for an epoch in any year the whole seconds reach.
    pub(crate) fn day_of_year(self) -> f64 {
        let midnight = i128::from(self.whole_j2000_s) + i128::from(J2000_NOON_OFFSET_S);
        let since_cycle = midnight.rem_euclid(GREGORIAN_CYCLE_S);
        let jdn = J2000_JULIAN_DAY_NUMBER + (since_cycle / i128::from(SECONDS_PER_DAY_I64)) as i64;
        let (year, _, _) = civil_from_julian_day_number(jdn);
        // `jdn` is a day from 2000 through 2399, so the year is exact in `i32`.
        let january_first =
            i128::from(julian_day_number(year as i32, 1, 1) - J2000_JULIAN_DAY_NUMBER)
                * i128::from(SECONDS_PER_DAY_I64);
        ((since_cycle - january_first) as f64 + self.fraction_s) / SECONDS_PER_DAY + 1.0
    }

    /// The day of the year of the epoch's proleptic Gregorian calendar date, `1` on
    /// January 1, and the whole seconds since that day's midnight. The epoch is moved
    /// by whole 400-year cycles first, as in [`Self::day_of_year`].
    pub(crate) fn whole_day_of_year_and_second(self) -> (i64, i64) {
        let midnight = i128::from(self.whole_j2000_s) + i128::from(J2000_NOON_OFFSET_S);
        let since_cycle = midnight.rem_euclid(GREGORIAN_CYCLE_S);
        let jdn = J2000_JULIAN_DAY_NUMBER + (since_cycle / i128::from(SECONDS_PER_DAY_I64)) as i64;
        let (year, _, _) = civil_from_julian_day_number(jdn);
        // `jdn` is a day from 2000 through 2399, so the year is exact in `i32`.
        let january_first =
            i128::from(julian_day_number(year as i32, 1, 1) - J2000_JULIAN_DAY_NUMBER)
                * i128::from(SECONDS_PER_DAY_I64);
        let since_january = since_cycle - january_first;
        (
            (since_january / i128::from(SECONDS_PER_DAY_I64)) as i64 + 1,
            (since_january % i128::from(SECONDS_PER_DAY_I64)) as i64,
        )
    }

    /// Month of the epoch's proleptic Gregorian calendar date, `1..=12`. The epoch
    /// is moved by whole 400-year cycles first, as in [`Self::day_of_year`].
    pub(crate) fn month(self) -> u8 {
        let midnight = i128::from(self.whole_j2000_s) + i128::from(J2000_NOON_OFFSET_S);
        let since_cycle = midnight.rem_euclid(GREGORIAN_CYCLE_S);
        let jdn = J2000_JULIAN_DAY_NUMBER + (since_cycle / i128::from(SECONDS_PER_DAY_I64)) as i64;
        let (_, month, _) = civil_from_julian_day_number(jdn);
        month as u8
    }

    /// Seconds since the start of the epoch's calendar day: the whole seconds since
    /// midnight plus the fraction, in one `f64` addition.
    pub(crate) fn second_of_day(self) -> f64 {
        self.whole_second_of_day() as f64 + self.fraction_s
    }

    /// The UTC epoch of a GPS-time epoch, as RTKLIB `gpst2utc` forms it: the epoch
    /// moved back by the GPS - UTC leap seconds in force at the resulting UTC
    /// epoch, or left as it is before the first of them (1981-07-01). A GPS epoch
    /// inside an inserted leap second, which has no UTC label below 60 seconds,
    /// lands in the first second of the next UTC day, as it does in RTKLIB:
    /// 2017-01-01 00:00:17.5 GPS, which is 2016-12-31 23:59:60.5 UTC, gives
    /// 2017-01-01 00:00:00.5. `None` where the moved epoch leaves the whole-second
    /// range.
    pub(crate) fn gps_to_utc(self) -> Option<Self> {
        let leap_seconds_on_day_of = |epoch: Self| {
            let day = (i128::from(epoch.whole_j2000_s) + i128::from(J2000_NOON_OFFSET_S))
                .div_euclid(i128::from(SECONDS_PER_DAY_I64));
            super::gps_utc_offset_s(J2000_MIDNIGHT_JD + day as f64).max(0.0)
        };
        let first_guess = self.checked_add_seconds(-leap_seconds_on_day_of(self))?;
        self.checked_add_seconds(-leap_seconds_on_day_of(first_guess))
    }

    pub(crate) fn from_binary_seconds(seconds: f64) -> Option<Self> {
        let whole = seconds.floor();
        if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&whole) {
            return None;
        }
        let fraction = seconds - whole;
        // An epoch just before J2000 can have a fraction too close to one to
        // represent exactly. Hold its residual relative to J2000 in that case.
        if whole + fraction != seconds {
            return Some(Self {
                whole_j2000_s: 0,
                fraction_s: seconds,
            });
        }
        Some(Self {
            whole_j2000_s: whole as i64,
            fraction_s: fraction,
        })
    }

    pub(crate) fn from_epoch_query(query: &super::ExactEpochQuery) -> Option<Self> {
        let rounded = Self::from_binary_seconds(query.j2000_seconds())?;
        let candidate = rounded.whole_j2000_s;
        let fraction = query.seconds_since(super::ExactEpoch::new(candidate, 0)?);
        if fraction < 0.0 {
            let whole = candidate.checked_sub(1)?;
            let fraction = query.seconds_since(super::ExactEpoch::new(whole, 0)?);
            Some(Self {
                whole_j2000_s: whole,
                fraction_s: fraction,
            })
        } else {
            Some(Self {
                whole_j2000_s: candidate,
                fraction_s: fraction,
            })
        }
    }

    pub(crate) fn utc_to_gps(self) -> Self {
        self.utc_label_to_gps(false)
    }

    /// The GPS epoch of a UTC civil label held as [`Self::from_valid_civil`] holds
    /// it: the epoch moved forward by the GPS - UTC leap seconds in force on the
    /// label's UTC day, with RTKLIB `timeadd` arithmetic, as RTKLIB `utc2gpst` moves
    /// it. A label inside an inserted leap second (`leap_second`, 60 seconds or
    /// more) is held in the first second of the next day and takes the offset in
    /// force before that midnight: 2016-12-31 23:59:60.5 UTC gives 2017-01-01
    /// 00:00:17.5 GPS. RTKLIB `epoch2time` holds that label in the same second, but
    /// `utc2gpst` then applies the next day's offset and gives 00:00:18.5.
    pub(crate) fn utc_label_to_gps(self, leap_second: bool) -> Self {
        let day = (i128::from(self.whole_j2000_s) + i128::from(J2000_NOON_OFFSET_S)
            - i128::from(leap_second))
        .div_euclid(i128::from(SECONDS_PER_DAY_I64));
        let jd = J2000_MIDNIGHT_JD + day as f64;
        let offset = super::gps_utc_offset_s(jd);
        if offset > 0.0 {
            self.checked_add_seconds(offset).unwrap_or(self)
        } else {
            self
        }
    }

    /// Construct an epoch from whole J2000 seconds and a fraction in `[0, 1)`.
    pub fn new(whole_j2000_s: i64, fraction_s: f64) -> Option<Self> {
        (0.0..1.0).contains(&fraction_s).then_some(Self {
            whole_j2000_s,
            fraction_s,
        })
    }

    /// Rebuild an epoch from the parts [`Self::parts`] returned.
    pub(crate) const fn from_raw_parts(whole_j2000_s: i64, fraction_s: f64) -> Self {
        Self {
            whole_j2000_s,
            fraction_s,
        }
    }

    /// Return the integer J2000 seconds and the separate fractional second.
    /// Arithmetic can round the fractional part to `1.0`, as in RTKLIB.
    pub const fn parts(self) -> (i64, f64) {
        (self.whole_j2000_s, self.fraction_s)
    }

    /// Add elapsed seconds to the fraction, then carry into the integer field.
    /// Returns `None` if the carry is non-finite or the whole seconds after
    /// applying the carry are outside the signed 64-bit range.
    pub fn checked_add_seconds(self, seconds: f64) -> Option<Self> {
        let fraction = self.fraction_s + seconds;
        let carry = fraction.floor();
        if !(-18_446_744_073_709_551_616.0..18_446_744_073_709_551_616.0).contains(&carry) {
            return None;
        }
        Some(Self {
            whole_j2000_s: i64::try_from(i128::from(self.whole_j2000_s) + carry as i128).ok()?,
            fraction_s: fraction - carry,
        })
    }

    pub(crate) fn into_epoch_query(self) -> Option<super::ExactEpochQuery> {
        super::ExactEpoch::new(self.whole_j2000_s, 0)?
            .query()
            .checked_add_binary_seconds(self.fraction_s)
    }

    /// Exact `u128` fast path for [`Self::from_instant`] when `jd_whole` is a
    /// moderate half-integer and `fraction` is a normal day fraction in `[-1, 1]`.
    ///
    /// Returns `None` outside the fast range so the caller falls back to
    /// `ExactSeconds`. Within the range every step is exact in integer
    /// arithmetic and rounds the residual once ties-to-even, matching
    /// `whole_and_fraction` bit for bit.
    fn from_julian_date_fast(jd_whole: f64, fraction: f64) -> Option<Self> {
        if !jd_whole.is_finite() || !fraction.is_finite() {
            return None;
        }
        if jd_whole.abs() >= 4.0e12 || fraction.abs() > 1.0 {
            return None;
        }
        let two_jd = jd_whole * 2.0;
        if two_jd.fract() != 0.0 {
            return None;
        }
        let half_days = two_jd as i64 - J2000_JULIAN_DAY_NUMBER * 2;
        let base_whole_s = half_days * J2000_NOON_OFFSET_S;
        if fraction == 0.0 {
            return Some(Self::from_raw_parts(base_whole_s, 0.0));
        }

        let bits = fraction.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        if !(963..=1023).contains(&exp_bits) {
            return None;
        }
        let frac_bits = bits & ((1u64 << 52) - 1);
        let mantissa = u128::from((1u64 << 52) | frac_bits);
        // `fraction * 86_400 = sign * (mantissa * 675) * 2^(exp_bits - 1023 - 52 + 7)`.
        let k = (1068 - exp_bits) as u32; // 45..=105
        let prod = mantissa * 675;
        let q = if k >= 64 { 0i64 } else { (prod >> k) as i64 };
        let one_shifted = 1u128 << k;
        let rem = prod & (one_shifted - 1);
        let (whole_delta, pos_rem) = if neg {
            if rem == 0 {
                (-q, 0u128)
            } else {
                (-q - 1, one_shifted - rem)
            }
        } else {
            (q, rem)
        };
        let frac_s = if pos_rem == 0 {
            0.0
        } else {
            let n_bits = 128 - pos_rem.leading_zeros();
            let unbiased_exp = (n_bits as i32 - 1) - (k as i32);
            if n_bits <= 53 {
                let sig = (pos_rem << (53 - n_bits)) as u64;
                let exp_biased = (unbiased_exp + 1023) as u64;
                f64::from_bits((exp_biased << 52) | (sig & ((1u64 << 52) - 1)))
            } else {
                let s = n_bits - 53;
                let half = 1u128 << (s - 1);
                let low = pos_rem & ((1u128 << s) - 1);
                let mut sig = (pos_rem >> s) as u64;
                if low > half || (low == half && (sig & 1) != 0) {
                    sig += 1;
                }
                let mut exp_biased = (unbiased_exp + 1023) as u64;
                if sig == (1u64 << 53) {
                    sig >>= 1;
                    exp_biased += 1;
                }
                f64::from_bits((exp_biased << 52) | (sig & ((1u64 << 52) - 1)))
            }
        };
        Some(Self::from_raw_parts(base_whole_s + whole_delta, frac_s))
    }

    /// Difference in seconds, adding and subtracting the fractions separately.
    pub fn seconds_since(self, other: Self) -> f64 {
        let whole_f = match self.whole_j2000_s.checked_sub(other.whole_j2000_s) {
            Some(diff) => diff as f64,
            None => (i128::from(self.whole_j2000_s) - i128::from(other.whole_j2000_s)) as f64,
        };
        (whole_f + self.fraction_s) - other.fraction_s
    }

    /// Construct from a civil date and time in a continuous time scale such as GPST.
    /// Seconds must be in `[0, 60)`. Invalid dates or times return `None`.
    /// The fractional second is split before computing the whole J2000 seconds.
    pub fn from_civil(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        seconds: f64,
    ) -> Option<Self> {
        use crate::validate::{civil_datetime_with_second_policy, CivilSecondPolicy};

        civil_datetime_with_second_policy(
            year.into(),
            month.into(),
            day.into(),
            hour.into(),
            minute.into(),
            seconds,
            CivilSecondPolicy::Continuous,
        )
        .ok()?;
        Self::from_valid_civil(year, month, day, hour, minute, seconds)
    }

    pub(crate) fn from_valid_civil(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        seconds: f64,
    ) -> Option<Self> {
        let midnight = super::scales::julian_day_number(year, month, day) - J2000_JULIAN_DAY_NUMBER;
        let whole = midnight * SECONDS_PER_DAY_I64 - J2000_NOON_OFFSET_S
            + i64::from(hour) * 3600
            + i64::from(minute) * 60
            + seconds.floor() as i64;
        Self::new(whole, seconds - seconds.floor())
    }
}

/// The whole seconds at or before `seconds` and the `f64` nearest the rest,
/// ties to even. `None` where the whole seconds leave `i64`.
pub(crate) fn whole_and_fraction(seconds: &ExactSeconds) -> Option<(i64, f64)> {
    let approx = seconds.to_f64();
    if !approx.is_finite()
        || !(-9_223_372_036_854_775_808.0..=9_223_372_036_854_775_808.0).contains(&approx)
    {
        return None;
    }
    if seconds
        .sub(&ExactSeconds::from_integer(i64::MIN.into()))
        .sign()
        == Ordering::Less
        || seconds
            .sub(&ExactSeconds::from_integer(i128::from(i64::MAX) + 1))
            .sign()
            != Ordering::Less
    {
        return None;
    }
    let mut whole = (approx.floor() as i128).clamp(i128::from(i64::MIN), i128::from(i64::MAX));
    loop {
        let rest = seconds.sub(&ExactSeconds::from_integer(whole));
        if rest.sign() == Ordering::Less {
            let step = rest.to_f64().floor();
            let delta = if step <= -1.0 { step as i128 } else { -1 };
            whole += delta;
        } else if rest.sub(&ExactSeconds::from_integer(1)).sign() != Ordering::Less {
            let step = rest.to_f64().floor();
            let delta = if step >= 1.0 { step as i128 } else { 1 };
            whole += delta;
        } else {
            return Some((i64::try_from(whole).ok()?, rest.to_f64()));
        }
    }
}

/// GPS seconds of week of an [`Instant`] in its own time scale, as RTKLIB
/// `time2gpst` forms them from the `gtime_t` that [`RtklibEpoch::from_instant`]
/// holds. An instant too far from J2000 for whole seconds in `i64`, which no
/// `gtime_t` holds, takes the same arithmetic on its exact whole seconds since
/// the GPS origin: their remainder by one week, truncated toward zero, plus the
/// `f64` nearest the rest of the second. `None` only for a non-finite split
/// Julian date.
pub(crate) fn gps_time_of_week_of_instant(epoch: Instant) -> Option<f64> {
    if let Some(held) = RtklibEpoch::from_instant(epoch) {
        return Some(held.gps_time_of_week());
    }
    match epoch.stated() {
        // A label is always held above.
        StatedEpoch::LeapSecond(_) => None,
        StatedEpoch::Nanos(nanos) => {
            let seconds = nanos.div_euclid(1_000_000_000) + i128::from(GPS_ORIGIN_TO_J2000_S);
            let fraction = nanos.rem_euclid(1_000_000_000) as f64 / 1.0e9;
            Some((seconds % i128::from(SECONDS_PER_WEEK)) as f64 + fraction)
        }
        StatedEpoch::Split(split) => julian_date_gps_time_of_week(split.jd_whole, split.fraction),
    }
}

/// [`gps_time_of_week_of_instant`] for a split Julian date of any finite
/// magnitude. `fmod(jd_whole, 7)` is exact and differs from `jd_whole` by whole
/// weeks, so the seconds since the GPS origin it gives differ from the epoch's
/// by whole weeks and leave the same remainder and fraction. The remainder
/// takes the sign of the epoch's own seconds since the origin.
fn julian_date_gps_time_of_week(jd_whole: f64, fraction: f64) -> Option<f64> {
    let origin = ExactSeconds::from_decimal(GPS_ORIGIN_JULIAN_DATE_TENTHS, 1);
    let fraction_days = ExactSeconds::from_f64(fraction)?;
    let before_origin = ExactSeconds::from_f64(jd_whole)?
        .add(&fraction_days)
        .sub(&origin)
        .sign()
        == Ordering::Less;
    let reduced_days = libm::fmod(jd_whole, 7.0);
    let seconds = ExactSeconds::from_f64(reduced_days)?
        .add(&fraction_days)
        .sub(&origin)
        .mul_integer(SECONDS_PER_DAY_I64);
    let (whole, rest) = whole_and_fraction(&seconds)?;
    let mut of_week = i128::from(whole).rem_euclid(i128::from(SECONDS_PER_WEEK));
    if before_origin && of_week != 0 {
        of_week -= i128::from(SECONDS_PER_WEEK);
    }
    Some(of_week as f64 + rest)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn epoch_addition_checks_the_result_after_carrying() {
        let limit = libm::scalbn(1.0, 63);
        let minimum = RtklibEpoch::new(i64::MIN, 0.0).unwrap();
        let maximum = RtklibEpoch::new(i64::MAX, 0.0).unwrap();
        for (epoch, seconds, expected) in [(minimum, limit, 0), (maximum, -limit, -1)] {
            let (whole, fraction) = epoch.checked_add_seconds(seconds).unwrap().parts();
            assert_eq!(whole, expected);
            assert_eq!(fraction.to_bits(), 0);
        }
        assert!(minimum.checked_add_seconds(-1.0).is_none());
        assert!(maximum.checked_add_seconds(1.0).is_none());
    }

    /// The week remainder of a split Julian date, formed from `fmod(jd_whole, 7)`,
    /// is RTKLIB `time2gpst` on the `gtime_t` the split holds wherever one holds
    /// it: either side of the GPS origin, of J2000 and of a week boundary, and
    /// for fractions that carry a day either way.
    #[test]
    fn julian_date_week_remainder_is_time2gpst_on_the_held_epoch() {
        use super::super::model::{JulianDateSplit, TimeScale};
        let wholes = [
            2_444_244.5,
            2_444_237.5,
            2_444_251.5,
            2_444_243.5,
            2_444_245.5,
            2_451_544.5,
            2_451_545.0,
            2_457_688.5,
            2_442_485.5,
            2_400_000.5,
            0.5,
            -0.5,
            -1_000_000.5,
            1.0e9 + 0.5,
            -1.0e9 + 0.25,
            1.0e13 + 0.5,
            -1.0e13 - 0.5,
        ];
        let fractions = [
            0.0,
            0.25,
            -0.25,
            0.5,
            -0.5,
            1.0 / 3.0,
            -1.0 / 3.0,
            1.0e-12,
            -1.0e-12,
            0.999_999_999_9,
            -0.999_999_999_9,
            1.0,
            -1.0,
            0.5 / 86_400.0,
            -0.5 / 86_400.0,
        ];
        let mut checked = 0;
        for jd_whole in wholes {
            for fraction in fractions {
                let split = JulianDateSplit::new(jd_whole, fraction).unwrap();
                let held =
                    RtklibEpoch::from_instant(Instant::from_julian_date(TimeScale::Gpst, split))
                        .unwrap();
                let reduced = julian_date_gps_time_of_week(jd_whole, fraction).unwrap();
                assert_eq!(
                    reduced.to_bits(),
                    held.gps_time_of_week().to_bits(),
                    "{jd_whole} + {fraction}: {reduced} vs {}",
                    held.gps_time_of_week()
                );
                checked += 1;
            }
        }
        assert_eq!(checked, wholes.len() * fractions.len());
    }

    /// A Gregorian 400-year cycle moves no calendar date, so an epoch whole
    /// cycles away has the same day of year: for years past `i32::MAX` and
    /// before `i32::MIN`, out to both ends of the whole seconds.
    #[test]
    fn day_of_year_is_unchanged_by_whole_gregorian_cycles() {
        const CYCLE_S: i64 = 146_097 * 86_400;
        let held = [
            RtklibEpoch::from_valid_civil(2000, 1, 1, 0, 0, 0.0).unwrap(),
            RtklibEpoch::from_valid_civil(2000, 2, 29, 12, 0, 0.0).unwrap(),
            RtklibEpoch::from_valid_civil(2020, 12, 31, 23, 59, 59.75).unwrap(),
            RtklibEpoch::from_valid_civil(2399, 12, 31, 23, 59, 59.5).unwrap(),
        ];
        assert_eq!(held[0].day_of_year().to_bits(), 1.0_f64.to_bits());
        assert_eq!(held[1].day_of_year().to_bits(), 60.5_f64.to_bits());
        assert_eq!(
            held[3].day_of_year().to_bits(),
            ((365.0 * 86_400.0 - 1.0 + 0.5) / 86_400.0 + 1.0_f64).to_bits()
        );
        // Years from 2,147,484,000 and from -2,147,484,001, then about
        // 4.0e9, -4.0e9 and +-2.9e11.
        let limit = i64::MAX / CYCLE_S - 1;
        for epoch in held {
            let (whole, fraction) = epoch.parts();
            for cycles in [
                5_368_705,
                -5_368_716,
                10_000_000,
                -10_000_000,
                limit,
                -limit,
            ] {
                let moved = RtklibEpoch::new(whole + cycles * CYCLE_S, fraction).unwrap();
                assert_eq!(
                    moved.day_of_year().to_bits(),
                    epoch.day_of_year().to_bits(),
                    "{whole} + {cycles} cycles: {} vs {}",
                    moved.day_of_year(),
                    epoch.day_of_year()
                );
            }
        }
        for extreme in [i64::MIN, i64::MAX] {
            let epoch = RtklibEpoch::new(extreme, 0.5).unwrap();
            let held = RtklibEpoch::new(extreme.rem_euclid(CYCLE_S), 0.5).unwrap();
            assert_eq!(
                epoch.day_of_year().to_bits(),
                held.day_of_year().to_bits(),
                "{extreme}"
            );
        }
    }

    /// RTKLIB `gpst2utc` walks its leap table from the newest entry and returns
    /// the first `t + leap` at or after that entry's UTC start, or `t` itself past
    /// the oldest (1981-07-01, -1 s). The expected labels below follow that walk.
    #[test]
    fn gps_to_utc_takes_the_leap_seconds_in_force_at_the_utc_epoch() {
        let gps = |y, mo, d, h, mi, s| RtklibEpoch::from_valid_civil(y, mo, d, h, mi, s).unwrap();
        for (label, epoch, expected, month, second_of_day) in [
            (
                "across UTC midnight and a month",
                gps(2020, 7, 1, 0, 0, 10.25),
                gps(2020, 6, 30, 23, 59, 52.25),
                6,
                86_392.25,
            ),
            (
                "J2000",
                gps(2000, 1, 1, 12, 0, 13.0),
                gps(2000, 1, 1, 12, 0, 0.0),
                1,
                43_200.0,
            ),
            (
                "before the 2017 leap second",
                gps(2017, 1, 1, 0, 0, 16.5),
                gps(2016, 12, 31, 23, 59, 59.5),
                12,
                86_399.5,
            ),
            // 2016-12-31 23:59:60.5 UTC, projected onto the next UTC day.
            (
                "inside the 2017 leap second",
                gps(2017, 1, 1, 0, 0, 17.5),
                gps(2017, 1, 1, 0, 0, 0.5),
                1,
                0.5,
            ),
            (
                "after the 2017 leap second",
                gps(2017, 1, 1, 0, 0, 18.5),
                gps(2017, 1, 1, 0, 0, 0.5),
                1,
                0.5,
            ),
            (
                "inside the first leap second",
                gps(1981, 7, 1, 0, 0, 0.5),
                gps(1981, 7, 1, 0, 0, 0.5),
                7,
                0.5,
            ),
            (
                "after the first leap second",
                gps(1981, 7, 1, 0, 0, 1.5),
                gps(1981, 7, 1, 0, 0, 0.5),
                7,
                0.5,
            ),
            (
                "before any leap second",
                gps(1980, 6, 1, 0, 0, 0.0),
                gps(1980, 6, 1, 0, 0, 0.0),
                6,
                0.0,
            ),
        ] {
            let utc = epoch.gps_to_utc().unwrap();
            assert_eq!(utc.parts().0, expected.parts().0, "{label}");
            assert_eq!(
                utc.parts().1.to_bits(),
                expected.parts().1.to_bits(),
                "{label}"
            );
            assert_eq!(utc.month(), month, "{label}");
            assert_eq!(
                utc.second_of_day().to_bits(),
                f64::to_bits(second_of_day),
                "{label}"
            );
        }
        // Both ends of the whole seconds: no leap second before 1981, the last
        // table entry (18 s) after it.
        for (whole, expected) in [(i64::MIN, i64::MIN), (i64::MAX, i64::MAX - 18)] {
            let utc = RtklibEpoch::new(whole, 0.25).unwrap().gps_to_utc().unwrap();
            assert_eq!(utc.parts().0, expected);
            assert_eq!(utc.parts().1.to_bits(), 0.25_f64.to_bits());
        }
    }

    /// An epoch carried to a second of day in another time scale moves by the
    /// whole seconds between the two and keeps its fraction, across midnight in
    /// either direction; a second of day with another fraction is taken whole.
    #[test]
    fn epoch_at_second_of_day_moves_by_whole_seconds() {
        // 2020-06-25 00:00:07.25 in some time scale.
        let midnight = 646_315_200;
        let epoch = RtklibEpoch::new(midnight + 7, 0.25).unwrap();
        for (second_of_day, shift) in [
            (7.25, 0),
            (25.25, 18),
            (86_389.25, -18),
            (10_789.25, 10_782),
            (75_589.25, -10_818),
        ] {
            let moved = epoch.at_second_of_day(second_of_day).unwrap();
            assert_eq!(moved.parts().0, midnight + 7 + shift, "{second_of_day}");
            assert_eq!(moved.parts().1.to_bits(), 0.25_f64.to_bits());
        }
        let taken = epoch.at_second_of_day(86_399.5).unwrap();
        assert_eq!(taken.parts().0, midnight - 1);
        assert_eq!(taken.parts().1.to_bits(), 0.5_f64.to_bits());
        let taken = epoch.at_second_of_day(30.125).unwrap();
        assert_eq!(taken.parts().0, midnight + 30);
        assert_eq!(taken.parts().1.to_bits(), 0.125_f64.to_bits());
        for outside in [-0.5, 86_400.0, f64::NAN, f64::INFINITY] {
            assert!(epoch.at_second_of_day(outside).is_none());
        }
    }

    #[test]
    fn from_instant_handles_large_cancelling_julian_date_split() {
        use super::super::model::{JulianDateSplit, TimeScale};

        let zero_jd = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit {
                jd_whole: 1.0e24,
                fraction: -1.0e24,
            },
        );
        let epoch = RtklibEpoch::from_instant(zero_jd).expect("cancelling split resolves");
        assert_eq!(epoch.parts().0, -J2000_JULIAN_DAY_NUMBER * 86_400);
        assert_eq!(epoch.parts().1.to_bits(), 0.0_f64.to_bits());

        let j2000_cancelling = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit {
                jd_whole: 1.0e14,
                fraction: -99_999_997_548_455.0,
            },
        );
        let j2000 = RtklibEpoch::from_instant(j2000_cancelling).expect("J2000 cancelling split");
        assert_eq!(j2000.parts().0, 0);
        assert_eq!(j2000.parts().1.to_bits(), 0.0_f64.to_bits());

        // Klobuchar GPS time-of-week caller resolves cancelling splits immediately.
        let tow = gps_time_of_week_of_instant(j2000_cancelling).expect("J2000 cancelling TOW");
        let tow_canonical = gps_time_of_week_of_instant(Instant::from_nanos(TimeScale::Utc, 0))
            .expect("J2000 canonical TOW");
        assert_eq!(tow.to_bits(), tow_canonical.to_bits());

        // `whole_and_fraction` bounds and tie-rounded endpoints around i64::MIN/MAX.
        let min_exact = ExactSeconds::from_integer(i128::from(i64::MIN));
        assert_eq!(whole_and_fraction(&min_exact), Some((i64::MIN, 0.0)));
        let min_plus_1024 = ExactSeconds::from_integer(i128::from(i64::MIN) + 1024);
        assert_eq!(
            whole_and_fraction(&min_plus_1024),
            Some((i64::MIN + 1024, 0.0))
        );
        let below_min = min_exact.sub(&ExactSeconds::from_f64(0.5).unwrap());
        assert_eq!(whole_and_fraction(&below_min), None);
        let max_plus_half = ExactSeconds::from_integer(i128::from(i64::MAX))
            .add(&ExactSeconds::from_f64(0.5).unwrap());
        assert_eq!(whole_and_fraction(&max_plus_half), Some((i64::MAX, 0.5)));
        let above_max = ExactSeconds::from_integer(i128::from(i64::MAX) + 1);
        assert_eq!(whole_and_fraction(&above_max), None);
    }

    #[test]
    fn from_julian_date_fast_matches_exact_seconds_bits() {
        let slow = |jd_whole: f64, fraction: f64| -> Option<RtklibEpoch> {
            let seconds = ExactSeconds::from_f64(jd_whole)?
                .add(&ExactSeconds::from_f64(fraction)?)
                .sub(&ExactSeconds::from_integer(J2000_JULIAN_DAY_NUMBER.into()))
                .mul_integer(86_400);
            let (whole, frac) = whole_and_fraction(&seconds)?;
            Some(RtklibEpoch::from_raw_parts(whole, frac))
        };

        let jds = [
            2_451_545.0,
            2_451_544.5,
            2_460_390.5,
            2_444_244.5,
            0.0,
            -0.5,
            -1_000_000.5,
            1.0e11 + 0.5,
        ];
        let mut fracs = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            0.25,
            -0.25,
            1.0 / 3.0,
            -1.0 / 3.0,
            1.0 / 86_400.0,
            -1.0 / 86_400.0,
            0.5 / 86_400.0,
            -0.5 / 86_400.0,
            (86_400.0_f64 - 1.0e-15) / 86_400.0,
            -(1.0e-15 / 86_400.0),
            (1.0_f64 / 86_400.0).next_down(),
            (2.0_f64 / 86_400.0).next_down(),
            (100.0_f64 / 86_400.0).next_down(),
            (10_000.0_f64 / 86_400.0).next_down(),
            f64::from_bits(963u64 << 52),
            f64::from_bits((1u64 << 63) | (963u64 << 52)),
            f64::from_bits((963u64 << 52) | ((1u64 << 52) - 1)),
            f64::from_bits((1022u64 << 52) | ((1u64 << 52) - 1)),
            f64::from_bits((1u64 << 63) | (1022u64 << 52) | ((1u64 << 52) - 1)),
        ];
        let mut state = 0x1234_5678_9abc_def0_u64;
        for idx in 0..512 {
            state = state
                .wrapping_mul(0xd134_2543_de82_ef95)
                .wrapping_add(0xa409_3822_299f_31d0);
            let sign = (state & 1) << 63;
            let exp = 963 + (idx as u64 % 60);
            let mant = state >> 12;
            fracs.push(f64::from_bits(sign | (exp << 52) | mant));
        }

        for &jd in &jds {
            for &frac in &fracs {
                let want = slow(jd, frac).expect("slow path should succeed");
                let exp_bits = ((frac.to_bits() >> 52) & 0x7ff) as i32;
                let expect_fast = frac == 0.0 || (963..=1023).contains(&exp_bits);
                let fast = RtklibEpoch::from_julian_date_fast(jd, frac);
                if expect_fast {
                    let fast = fast.expect("in-range split JD should take fast path");
                    assert_eq!(fast.parts().0, want.parts().0, "jd={jd} frac={frac:?}");
                    assert_eq!(
                        fast.parts().1.to_bits(),
                        want.parts().1.to_bits(),
                        "jd={jd} frac={frac:?}: got {:?}, want {:?}",
                        fast.parts().1,
                        want.parts().1
                    );
                } else {
                    assert!(
                        fast.is_none(),
                        "out-of-range frac={frac:?} should fall back"
                    );
                }
            }
        }
    }
}
