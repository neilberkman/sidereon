use crate::astro::constants::time::{J2000_JD, SECONDS_PER_DAY, SECONDS_PER_DAY_I64};
use crate::astro::time::civil::{J2000_NOON_OFFSET_S, MJD_EPOCH_JDN};
use crate::astro::time::scales::{table_includes_rubber_era, LeapSecondEntry, TimeTables};

const ATTOS: i128 = 1_000_000_000_000_000_000;
const NANOS: i128 = 1_000_000_000;
const J2000_MJD: i32 = crate::astro::time::civil::J2000_MJD as i32;

/// A split epoch offset with attosecond precision, used for TT since J2000.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub struct Offset(i128);

impl Offset {
    /// Construct an offset from floor seconds and a fractional part in
    /// attoseconds. Returns `None` when the fractional part is at least 10¹⁸.
    pub const fn from_parts(seconds: i64, attoseconds: u64) -> Option<Self> {
        if attoseconds as i128 >= ATTOS {
            return None;
        }
        Some(Self(seconds as i128 * ATTOS + attoseconds as i128))
    }

    pub(crate) const fn seconds(seconds: i64) -> Self {
        Self(seconds as i128 * ATTOS)
    }

    pub(crate) const fn millis(ms: i64) -> Self {
        Self(ms as i128 * (ATTOS / 1000))
    }

    pub(crate) fn from_nanos(nanos: i128) -> Option<Self> {
        nanos.checked_mul(ATTOS / NANOS).map(Self)
    }

    pub(crate) fn tt_from_utc_day(mjd: i32, nanos: i128) -> Option<Self> {
        let seconds = Self::from_nanos(nanos)?;
        utc(i64::from(mjd), seconds).checked_plus(Self::millis(32_184))
    }

    /// Seconds since J2000 in days of 86,400 s of the instant's own scale. A
    /// `:60` label has the count of the same fraction of the second after it.
    pub(crate) fn from_instant_label(instant: crate::astro::time::model::Instant) -> Option<Self> {
        use crate::astro::time::civil::StatedEpoch;
        match instant.stated() {
            StatedEpoch::LeapSecond(label) => Self::seconds(label.boundary_j2000_s())
                .checked_plus(Self::from_seconds(label.past_60_s())?),
            StatedEpoch::Nanos(nanos) => Self::from_nanos(nanos),
            StatedEpoch::Split(jd) => {
                Self::from_seconds((jd.jd_whole - J2000_JD) * SECONDS_PER_DAY)?
                    .checked_plus(Self::from_seconds(jd.fraction * SECONDS_PER_DAY)?)
            }
        }
    }

    /// TT since J2000 from a civil or atomic time tag, including encoded leap labels.
    pub(crate) fn tt_from_instant(
        instant: crate::astro::time::model::Instant,
        approximate_tt: f64,
    ) -> Option<Self> {
        if let Some(label) = instant.leap_second() {
            let mjd = label.utc_day_number() - MJD_EPOCH_JDN;
            let elapsed = Self::seconds(SECONDS_PER_DAY_I64)
                .checked_plus(Self::from_seconds(label.second - 60.0)?)?;
            return Self::tt_from_utc_label(mjd, elapsed);
        }
        use crate::astro::time::model::TimeScale;
        let local = Self::from_instant_label(instant)?;
        let shift = match instant.scale {
            TimeScale::Tt => return Some(local),
            TimeScale::Tai => 32_184,
            TimeScale::Gpst | TimeScale::Gst | TimeScale::Qzsst => 51_184,
            TimeScale::Bdt => 65_184,
            TimeScale::Utc | TimeScale::Glonasst => {
                let civil = if instant.scale == TimeScale::Glonasst {
                    local.checked_minus(Self::seconds(10_800))?
                } else {
                    local
                };
                let (day, midnight) = civil
                    .checked_plus(Self::seconds(J2000_NOON_OFFSET_S))?
                    .day_and_start()?;
                let mjd = i32::try_from(day.checked_add(i64::from(J2000_MJD))?).ok()?;
                let seconds = civil
                    .plus(Self::seconds(J2000_NOON_OFFSET_S))
                    .minus(midnight);
                return Self::tt_from_utc_label(i64::from(mjd), seconds);
            }
            _ => return Self::from_seconds(approximate_tt),
        };
        local.checked_plus(Self::millis(shift))
    }

    fn tt_from_utc_label(mjd: i64, seconds: Self) -> Option<Self> {
        // ERFA eraDat's 1960 segment, with drift of 15 ns per UTC second.
        const UTC_1960: UtcSegment = UtcSegment::historical(36_934, 37_300, 14_178_180, 15);
        let tai = if (i64::from(UTC_1960.start)..i64::from(PRE_1972[0].start)).contains(&mjd) {
            utc_with_segment(mjd, seconds, Some(UTC_1960))
        } else {
            utc(mjd, seconds)
        };
        tai.checked_plus(Self::millis(32_184))
    }

    pub(crate) fn from_seconds(seconds: f64) -> Option<Self> {
        if !seconds.is_finite() {
            return None;
        }
        // TimeOffset(double) rounds relative to the nearest whole second.
        let nearest = seconds.round_ties_even();
        let scaled = (seconds - nearest) * ATTOS as f64;
        let floor = scaled.floor();
        let atto = floor as i128 + i128::from(scaled - floor >= 0.5);
        (nearest as i128)
            .checked_mul(ATTOS)?
            .checked_add(atto)
            .map(Self)
    }

    /// The floor of the offset in seconds, if representable as an `i64`.
    pub fn whole_seconds(self) -> Option<i64> {
        i64::try_from(self.0.div_euclid(ATTOS)).ok()
    }

    /// The fractional attoseconds after the whole seconds, in `0..10^18`.
    pub fn subsecond_attoseconds(self) -> u64 {
        self.0.rem_euclid(ATTOS) as u64
    }

    pub(super) fn day_and_start(self) -> Option<(i64, Self)> {
        let day = self.whole_seconds()?.div_euclid(SECONDS_PER_DAY_I64);
        // The midnight of a representable instant can precede i64::MIN.
        Some((
            day,
            Self(i128::from(day) * i128::from(SECONDS_PER_DAY_I64) * ATTOS),
        ))
    }

    /// The offset rounded to binary64 seconds.
    pub fn as_seconds(self) -> f64 {
        let mut seconds = self.0.div_euclid(ATTOS);
        let mut sub = self.0.rem_euclid(ATTOS);
        if sub > ATTOS / 2 {
            seconds += 1;
            sub -= ATTOS;
        }
        seconds as f64 + sub as f64 / ATTOS as f64
    }

    pub(crate) fn plus(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }

    pub(crate) fn minus(self, other: Self) -> Self {
        Self(self.0 - other.0)
    }

    pub(crate) fn checked_plus(self, other: Self) -> Option<Self> {
        self.0.checked_add(other.0).map(Self)
    }

    pub(super) fn checked_minus(self, other: Self) -> Option<Self> {
        self.0.checked_sub(other.0).map(Self)
    }

    pub(crate) fn divided_by(self, divisor: u32) -> Self {
        self.drift(1, i128::from(divisor))
    }

    pub(crate) fn multiplied_by(self, factor: u32) -> Self {
        Self(self.0 * i128::from(factor))
    }

    fn drift(self, slope: i128, divisor: i128) -> Self {
        // Keep TimeOffset.divide's quotient and remainder order for negative
        // durations, where the final division may truncate toward zero.
        let product = self.0 * slope;
        let seconds = product.div_euclid(ATTOS);
        let attos = product.rem_euclid(ATTOS);
        let whole = seconds / divisor;
        let remainder = seconds % divisor;
        Self(
            whole * ATTOS
                + remainder * (ATTOS / divisor)
                + (attos + remainder * (ATTOS % divisor)) / divisor,
        )
    }

    fn checked_drift(self, slope: i128, divisor: i128) -> Option<Self> {
        let product = self.0.checked_mul(slope)?;
        let seconds = product.div_euclid(ATTOS);
        let attos = product.rem_euclid(ATTOS);
        let whole = seconds / divisor;
        let remainder = seconds % divisor;
        let a = whole.checked_mul(ATTOS)?;
        let b = remainder.checked_mul(ATTOS / divisor)?;
        let c = attos.checked_add(remainder.checked_mul(ATTOS % divisor)?)? / divisor;
        a.checked_add(b)?.checked_add(c).map(Self)
    }

    fn tai_noon_relative(mjd: i64) -> Self {
        let days = i128::from(mjd) - i128::from(J2000_MJD);
        Self((days * i128::from(SECONDS_PER_DAY_I64) - i128::from(J2000_NOON_OFFSET_S)) * ATTOS)
    }
}

pub(super) fn tai_midnight_with_offset(mjd: i64, offset: Offset) -> Option<Offset> {
    Offset::tai_noon_relative(mjd).checked_plus(offset)
}

#[derive(Clone, Copy)]
struct UtcSegment {
    start: i32,
    reference: i32,
    base: Offset,
    slope: i128,
}

impl UtcSegment {
    const fn historical(start: i32, reference: i32, base_100ns: i64, slope: i128) -> Self {
        Self {
            start,
            reference,
            base: Offset(base_100ns as i128 * 100_000_000_000),
            slope,
        }
    }

    fn utc_to_tai_offset(self, utc: Offset) -> Offset {
        self.base.plus(
            utc.minus(Offset::tai_noon_relative(i64::from(self.reference)))
                .drift(self.slope, NANOS),
        )
    }

    fn checked_utc_to_tai_offset(self, utc: Offset) -> Option<Offset> {
        if self.slope == 0 {
            return Some(self.base);
        }
        let delta = utc.checked_minus(Offset::tai_noon_relative(i64::from(self.reference)))?;
        let drift = delta.checked_drift(self.slope, NANOS)?;
        self.base.checked_plus(drift)
    }

    fn tai_to_utc(self, tai: Offset) -> Offset {
        let reference = Offset::tai_noon_relative(i64::from(self.reference)).plus(self.base);
        self.base
            .plus(tai.minus(reference).drift(self.slope, NANOS + self.slope))
    }

    fn checked_tai_to_utc(self, tai: Offset) -> Option<Offset> {
        if self.slope == 0 {
            return Some(self.base);
        }
        let reference =
            Offset::tai_noon_relative(i64::from(self.reference)).checked_plus(self.base)?;
        let delta = tai.checked_minus(reference)?;
        let drift = delta.checked_drift(self.slope, NANOS + self.slope)?;
        self.base.checked_plus(drift)
    }
}

const PRE_1972: [UtcSegment; 13] = [
    UtcSegment::historical(37300, 37300, 14228180, 15),
    UtcSegment::historical(37512, 37300, 13728180, 15),
    UtcSegment::historical(37665, 37665, 18458580, 13),
    UtcSegment::historical(38334, 37665, 19458580, 13),
    UtcSegment::historical(38395, 38761, 32401300, 15),
    UtcSegment::historical(38486, 38761, 33401300, 15),
    UtcSegment::historical(38639, 38761, 34401300, 15),
    UtcSegment::historical(38761, 38761, 35401300, 15),
    UtcSegment::historical(38820, 38761, 36401300, 15),
    UtcSegment::historical(38942, 38761, 37401300, 15),
    UtcSegment::historical(39004, 38761, 38401300, 15),
    UtcSegment::historical(39126, 39126, 43131700, 30),
    UtcSegment::historical(39887, 39126, 42131700, 30),
];

pub(super) fn table_includes_pre_1972(leap_seconds: &[LeapSecondEntry]) -> bool {
    table_includes_rubber_era(leap_seconds)
}

fn segments_for(leap_seconds: Option<&[LeapSecondEntry]>) -> Option<Vec<UtcSegment>> {
    let (include_pre_1972, steps) = match leap_seconds {
        None => (true, TimeTables::embedded().leap_seconds),
        Some(steps) => (table_includes_pre_1972(steps), steps),
    };
    let mut out = Vec::with_capacity(if include_pre_1972 {
        PRE_1972.len() + steps.len()
    } else {
        steps.len()
    });
    if include_pre_1972 {
        out.extend(PRE_1972);
    }
    for step in steps {
        let base = Offset::from_seconds(step.tai_utc)?;
        out.push(UtcSegment {
            start: step.mjd,
            reference: step.mjd,
            base,
            slope: 0,
        });
    }
    Some(out)
}

pub(crate) fn utc(mjd: i64, seconds_in_day: Offset) -> Offset {
    let segs = segments_for(None).expect("embedded leap seconds are representable");
    let segment = segs
        .into_iter()
        .rev()
        .find(|segment| i64::from(segment.start) <= mjd);
    utc_with_segment(mjd, seconds_in_day, segment)
}

pub(super) fn checked_utc_with_leaps(
    mjd: i64,
    seconds_in_day: Offset,
    leap_seconds: Option<&[LeapSecondEntry]>,
) -> Option<Offset> {
    if let Some(steps) = leap_seconds {
        if !table_includes_pre_1972(steps) && mjd < i64::from(steps.first()?.mjd) {
            return None;
        }
    }
    let segs = segments_for(leap_seconds)?;
    let segment = segs
        .into_iter()
        .rev()
        .find(|segment| i64::from(segment.start) <= mjd);
    let (civil, shift) = if seconds_in_day >= Offset::seconds(SECONDS_PER_DAY_I64) {
        // During a positive step, extend 23:59:59 by elapsed TAI seconds.
        let last_second = Offset::seconds(86_399);
        (last_second, seconds_in_day.checked_minus(last_second)?)
    } else {
        (seconds_in_day, Offset::seconds(0))
    };
    let epoch = Offset::tai_noon_relative(mjd).checked_plus(civil)?;
    let tai = match segment {
        Some(segment) => epoch.checked_plus(segment.checked_utc_to_tai_offset(epoch)?)?,
        None => epoch,
    };
    tai.checked_plus(shift)
}

fn utc_with_segment(mjd: i64, seconds_in_day: Offset, segment: Option<UtcSegment>) -> Offset {
    let (civil, shift) = if seconds_in_day >= Offset::seconds(SECONDS_PER_DAY_I64) {
        // During a positive step, extend 23:59:59 by elapsed TAI seconds.
        let last_second = Offset::seconds(86_399);
        (last_second, seconds_in_day.minus(last_second))
    } else {
        (seconds_in_day, Offset::seconds(0))
    };
    let epoch = Offset::tai_noon_relative(mjd).plus(civil);
    let tai = segment.map_or(epoch, |segment| {
        epoch.plus(segment.utc_to_tai_offset(epoch))
    });
    tai.plus(shift)
}

pub(super) fn checked_end_of_utc_day_with_leaps(
    mjd: i32,
    leap_seconds: Option<&[LeapSecondEntry]>,
) -> Option<f64> {
    if let Some(steps) = leap_seconds {
        if !table_includes_pre_1972(steps) && mjd < steps.first()?.mjd {
            return None;
        }
    }
    let Some(next) = mjd.checked_add(1) else {
        return Some(SECONDS_PER_DAY);
    };
    let midnight = Offset::tai_noon_relative(i64::from(next));
    let segs = segments_for(leap_seconds)?;
    let mut offsets = segs
        .into_iter()
        .rev()
        .filter(|segment| segment.start <= next);
    match offsets.next() {
        Some(current) if current.start == next => {
            let old = match offsets.next() {
                Some(previous) => previous.checked_utc_to_tai_offset(midnight)?,
                None => Offset::seconds(0),
            };
            let delta = current
                .checked_utc_to_tai_offset(midnight)?
                .checked_minus(old)?;
            let leap = if current.slope == 0 {
                delta
            } else {
                delta.checked_drift(NANOS, NANOS + current.slope)?
            };
            let end = SECONDS_PER_DAY + leap.as_seconds();
            end.is_finite().then_some(end)
        }
        _ => Some(SECONDS_PER_DAY),
    }
}

pub(crate) fn tai_minus_utc(epoch: Offset) -> Offset {
    let mut previous: Option<UtcSegment> = None;
    for current in segments_for(None).expect("embedded leap seconds are representable") {
        let midnight = Offset::tai_noon_relative(i64::from(current.start));
        let leap_start = previous.map_or(midnight, |segment| {
            midnight.plus(segment.utc_to_tai_offset(midnight))
        });
        if epoch < leap_start {
            break;
        }
        previous = Some(current);
    }
    previous.map_or(Offset::seconds(0), |segment| segment.tai_to_utc(epoch))
}

pub(super) fn checked_tai_minus_utc_with_leaps(
    epoch: Offset,
    leap_seconds: Option<&[LeapSecondEntry]>,
) -> Option<Offset> {
    let Some(steps) = leap_seconds else {
        return Some(tai_minus_utc(epoch));
    };
    let segs = segments_for(Some(steps))?;
    if !table_includes_pre_1972(steps) {
        let first = *segs.first()?;
        let first_start =
            Offset::tai_noon_relative(i64::from(first.start)).checked_plus(first.base)?;
        if epoch < first_start {
            return None;
        }
        let mut active = first;
        for &current in &segs[1..] {
            let midnight = Offset::tai_noon_relative(i64::from(current.start));
            let transition_offset = active.base.min(current.base);
            let leap_start = midnight.checked_plus(transition_offset)?;
            if epoch < leap_start {
                break;
            }
            active = current;
        }
        return Some(active.base);
    }

    let mut previous: Option<UtcSegment> = None;
    for current in segs {
        let midnight = Offset::tai_noon_relative(i64::from(current.start));
        let leap_start = match previous {
            None => midnight,
            Some(prev) if prev.slope == 0 && current.slope == 0 => {
                midnight.checked_plus(prev.base.min(current.base))?
            }
            Some(prev) => midnight.checked_plus(prev.checked_utc_to_tai_offset(midnight)?)?,
        };
        if epoch < leap_start {
            break;
        }
        previous = Some(current);
    }
    match previous {
        None => Some(Offset::seconds(0)),
        Some(segment) => segment.checked_tai_to_utc(epoch),
    }
}
