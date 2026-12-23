//! The epochs and records of a product store, in the time system of the
//! product.
//!
//! The store keeps an epoch as whole and fractional seconds on a continuous
//! axis. For UTC and GLONASST products that axis runs through inserted seconds,
//! so its numbers are not civil labels. The functions here turn them back into
//! the labels the product was read with, and return a label only when the store
//! would have written the same epoch for it, bit for bit.

use super::{MmapBacking, MmapPreciseEphemerisInterpolant, MmapProductData};
use super::{STORE_VERSION_CIVIL_AXIS, STORE_VERSION_PRODUCT};
use crate::astro::time::civil::{days_from_seconds, LeapSecond, J2000_JULIAN_DAY_NUMBER};
use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use crate::astro::time::scales::tai_minus_utc_on_day;
use crate::astro::time::{gps_utc_offset_s, RtklibEpoch};
use crate::constants::{GPST_MINUS_TAI_S, SECONDS_PER_DAY};
use crate::id::GnssSatelliteId;
use crate::sp3::rtklib::{civil_utc_shift_s, product_instant_epoch, uses_civil_leap_labels};

/// Julian date of the midnight before J2000.
const J2000_MIDNIGHT_JD: f64 = 2_451_544.5;
/// Seconds from that midnight to J2000.
const NOON_S: i64 = 43_200;
const DAY_S: i64 = 86_400;
/// Units per second of an SP3 epoch line.
const TICKS: i64 = 100_000_000;
const NANOS: i64 = 1_000_000_000;

/// Why a store gives no list of its epochs or records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreciseStoreEpochError {
    /// The store holds no epoch list in the time system of the product:
    /// Versions 1 and 2 hold one arc per satellite, Version 4 a continuous axis
    /// that repeats after an inserted second, and a Version 3 store of a UTC or
    /// GLONASST product the axis of the 4.4 releases.
    NoProductEpochs {
        /// Version of the store.
        version: u16,
    },
    /// No instant of the time system of the product is stored as this epoch.
    /// The stores this crate writes from an SP3 file have none.
    UnknownLabel {
        /// Position of the epoch in the store.
        index: usize,
    },
    /// The store holds no records of this satellite.
    UnknownSatellite(GnssSatelliteId),
}

impl core::fmt::Display for PreciseStoreEpochError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoProductEpochs { version } => {
                write!(
                    f,
                    "a version {version} store of this time scale has no product epoch list"
                )
            }
            Self::UnknownLabel { index } => {
                write!(
                    f,
                    "no label of the time scale is stored as product epoch {index}"
                )
            }
            Self::UnknownSatellite(sat) => write!(f, "the store has no records of {sat}"),
        }
    }
}

impl std::error::Error for PreciseStoreEpochError {}

/// What a product store holds for one satellite at one product epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PreciseStoreRecord {
    /// Position of the epoch in
    /// [`MmapPreciseEphemerisInterpolant::product_epochs`].
    pub epoch_index: usize,
    /// ECEF position in metres, `None` where the product has no usable one.
    pub position_ecef_m: Option<[f64; 3]>,
    /// Satellite clock offset in seconds, `None` where the product has none.
    pub clock_s: Option<f64>,
    /// Whether the product marks a clock event at the epoch.
    pub clock_event: bool,
}

impl MmapPreciseEphemerisInterpolant<'_> {
    /// The epochs of the product, ascending, as instants of
    /// [`Self::time_scale`].
    ///
    /// They are the epochs of the [`Sp3`](crate::sp3::Sp3) product the store was
    /// written from, `:60` labels of UTC and GLONASST included: a Julian date on
    /// the midnight before the epoch, or for a `:60` label the midnight after it
    /// and a negative fraction, as the SP3 reader forms them. A source epoch
    /// given in nanoseconds comes back in nanoseconds unless it is a whole
    /// number of 10 ns, for which the Julian date is returned. Any other source
    /// epoch comes back as an instant the store writes as the same number.
    ///
    /// [`instant_to_j2000_seconds`](crate::astro::time::convert::instant_to_j2000_seconds)
    /// and the functions beside it turn an epoch into seconds.
    pub fn product_epochs(&self) -> Result<Vec<Instant>, PreciseStoreEpochError> {
        let product = self.labelled_product()?;
        product
            .epochs
            .iter()
            .enumerate()
            .map(|(index, &stored)| {
                product_label(self.time_scale, stored)
                    .ok_or(PreciseStoreEpochError::UnknownLabel { index })
            })
            .collect()
    }

    /// The records the store holds for `sat`, in the order of the epochs.
    ///
    /// An epoch at which the product has neither a position nor a clock record
    /// of the satellite is left out.
    pub fn product_records(
        &self,
        sat: GnssSatelliteId,
    ) -> Result<Vec<PreciseStoreRecord>, PreciseStoreEpochError> {
        let data = self
            .labelled_product()?
            .satellites
            .get(&sat)
            .ok_or(PreciseStoreEpochError::UnknownSatellite(sat))?;
        let bytes = self.bytes.as_ref();
        let mut clocks = data.clock_records.iter().peekable();
        let mut records = Vec::with_capacity(data.clock_records.len());
        let clock_only = |clock: &crate::sp3::rtklib::ProductClockRecord| PreciseStoreRecord {
            epoch_index: clock.epoch_index as usize,
            position_ecef_m: None,
            clock_s: clock.clock_s,
            clock_event: clock.clock_event,
        };
        for (node, &epoch_index) in data.orbit_epoch_indices.iter().enumerate() {
            while let Some(clock) = clocks.next_if(|clock| clock.epoch_index < epoch_index) {
                records.push(clock_only(clock));
            }
            let clock = clocks.next_if(|clock| clock.epoch_index == epoch_index);
            records.push(PreciseStoreRecord {
                epoch_index: epoch_index as usize,
                position_ecef_m: Some([
                    data.pos_x_m.get(bytes, node),
                    data.pos_y_m.get(bytes, node),
                    data.pos_z_m.get(bytes, node),
                ]),
                clock_s: clock.and_then(|clock| clock.clock_s),
                clock_event: clock.is_some_and(|clock| clock.clock_event),
            });
        }
        records.extend(clocks.map(clock_only));
        Ok(records)
    }

    /// The product, where its epochs are on the axis of
    /// [`product_instant_epoch`].
    fn labelled_product(&self) -> Result<&MmapProductData<'_>, PreciseStoreEpochError> {
        match &self.backing {
            MmapBacking::Product(product)
                if product.version >= STORE_VERSION_CIVIL_AXIS
                    || (product.version == STORE_VERSION_PRODUCT
                        && !uses_civil_leap_labels(self.time_scale)) =>
            {
                Ok(product)
            }
            MmapBacking::Product(product) => Err(PreciseStoreEpochError::NoProductEpochs {
                version: product.version,
            }),
            MmapBacking::Samples(_) => Err(PreciseStoreEpochError::NoProductEpochs {
                version: u16::from_le_bytes([
                    self.bytes.as_ref()[super::HEADER_VERSION_OFFSET],
                    self.bytes.as_ref()[super::HEADER_VERSION_OFFSET + 1],
                ]),
            }),
        }
    }
}

/// Whether the store writes `label` as `stored`.
fn is_stored_as(label: Instant, stored: RtklibEpoch) -> bool {
    let bits = |epoch: RtklibEpoch| {
        let (whole, fraction) = epoch.parts();
        (whole, fraction.to_bits())
    };
    product_instant_epoch(label.scale, label).is_ok_and(|epoch| bits(epoch) == bits(stored))
}

fn julian(scale: TimeScale, jd_whole: f64, fraction: f64) -> Option<Instant> {
    let split = JulianDateSplit::new(jd_whole, fraction).ok()?;
    Some(Instant::from_julian_date(scale, split))
}

/// A time on a civil day of the product: the day, counted from the one of
/// J2000, the whole seconds since its midnight and the fraction of a second. The
/// day is that of UTC, on which an inserted second counts from 86,400.
#[derive(Clone, Copy)]
struct DayTime {
    day: i64,
    second: i64,
    fraction: f64,
}

/// The label that is stored as `stored`.
fn product_label(scale: TimeScale, stored: RtklibEpoch) -> Option<Instant> {
    let (whole, _) = stored.parts();
    let day = whole.checked_add(NOON_S)?.div_euclid(DAY_S);
    // The axis is at most a few minutes from the civil one, so the label is on
    // the same day or a neighbouring one.
    let days = [day, day.checked_sub(1)?, day.checked_add(1)?];
    let times: Vec<DayTime> = days
        .into_iter()
        .filter_map(|day| time_on_day(scale, day, stored))
        .collect();
    let ticks = times.iter().flat_map(|&time| tick_labels(scale, time));
    let nanos = times.iter().flat_map(|&time| nano_labels(scale, time));
    ticks
        .chain(nanos)
        .flatten()
        .find(|&label| is_stored_as(label, stored))
        .or_else(|| {
            times
                .iter()
                .find_map(|&time| split_label(scale, time, stored))
        })
}

/// `stored` as a time of UTC day `day`, where it can be on that day: from its
/// midnight to two seconds past its nominal end.
fn time_on_day(scale: TimeScale, day: i64, stored: RtklibEpoch) -> Option<DayTime> {
    let (whole, fraction) = stored.parts();
    let since_midnight = whole
        .checked_add(NOON_S)?
        .checked_sub(day.checked_mul(DAY_S)?)?;
    let time = if uses_civil_leap_labels(scale) {
        let jd = J2000_MIDNIGHT_JD + day as f64;
        let since_midnight = since_midnight - civil_utc_shift_s(scale);
        if jd >= 2_441_317.5 {
            DayTime {
                day,
                second: since_midnight - gps_utc_offset_s(jd) as i64,
                fraction,
            }
        } else {
            // Before 1972 the offset has a fraction, and from 1961 a rate of at
            // most 3e-8, for which one step from the axis suffices.
            const UTC_START_JD: f64 = 2_436_934.5;
            let offset = |second: f64| {
                let day_fraction = if jd < UTC_START_JD {
                    0.0
                } else {
                    (second / SECONDS_PER_DAY).clamp(0.0, 1.0)
                };
                tai_minus_utc_on_day(jd.max(UTC_START_JD), day_fraction) - GPST_MINUS_TAI_S
            };
            let axis = since_midnight as f64 + fraction;
            let shift = offset(axis - offset(axis));
            let shift_whole = shift.floor();
            let fraction = fraction - (shift - shift_whole);
            DayTime {
                day,
                second: since_midnight - shift_whole as i64 + fraction.floor() as i64,
                fraction: fraction - fraction.floor(),
            }
        }
    } else {
        DayTime {
            day,
            second: since_midnight,
            fraction,
        }
    };
    (-1..DAY_S + 2).contains(&time.second).then_some(time)
}

/// The whole units of `1 / per_second` nearest to `time`, and those beside them:
/// the axis before 1972 rounds the unit away.
fn units(time: DayTime, per_second: i64) -> [i64; 3] {
    let nearest = time.second * per_second + (time.fraction * per_second as f64).round() as i64;
    [nearest, nearest - 1, nearest + 1]
}

/// Midnight of the civil day of `scale` and the seconds since, for a second of
/// UTC day `day`.
fn civil_second(scale: TimeScale, day: i64, second: i64) -> (f64, i64) {
    let second = second + civil_utc_shift_s(scale);
    (
        J2000_MIDNIGHT_JD + (day + second.div_euclid(DAY_S)) as f64,
        second.rem_euclid(DAY_S),
    )
}

/// The labels on the grid of the SP3 epoch line, in the form its reader gives.
fn tick_labels(scale: TimeScale, time: DayTime) -> [Option<Instant>; 3] {
    units(time, TICKS).map(|ticks| {
        let (second, tick) = (ticks.div_euclid(TICKS), ticks.rem_euclid(TICKS));
        if second >= DAY_S {
            let past_minute = (second - DAY_S + 60) * TICKS + tick;
            let split = leap_split(scale, time.day, past_minute as f64 / TICKS as f64)?;
            return Some(Instant::from_julian_date(scale, split));
        }
        let (midnight, second) = civil_second(scale, time.day, second);
        let in_minute = (second % 60) * TICKS + tick;
        julian(
            scale,
            midnight,
            days_from_seconds(second - second % 60, in_minute as f64 / TICKS as f64),
        )
    })
}

/// The `:60` label `second` at the end of UTC day `day`, in the form the SP3
/// reader stores it in.
fn leap_split(scale: TimeScale, day: i64, second: f64) -> Option<JulianDateSplit> {
    LeapSecond::on_utc_day(scale, J2000_JULIAN_DAY_NUMBER + day, second)
        .map(|label| label.record_split())
}

/// The labels of whole nanoseconds. That form has no `:60` labels.
fn nano_labels(scale: TimeScale, time: DayTime) -> [Option<Instant>; 3] {
    units(time, NANOS).map(|nanos| {
        let since_j2000 = i128::from(time.day * DAY_S - NOON_S + civil_utc_shift_s(scale))
            * i128::from(NANOS)
            + i128::from(nanos);
        (nanos < DAY_S * NANOS).then(|| Instant::from_nanos(scale, since_j2000))
    })
}

/// A split Julian date with a fraction next to the one of `time`.
fn split_label(scale: TimeScale, time: DayTime, stored: RtklibEpoch) -> Option<Instant> {
    let (jd_whole, seconds) = if time.second >= DAY_S {
        (
            leap_split(scale, time.day, 60.0)?.jd_whole,
            (time.second - DAY_S - 1) as f64 + time.fraction,
        )
    } else {
        let (midnight, second) = civil_second(scale, time.day, time.second);
        (midnight, second as f64 + time.fraction)
    };
    let nearest = seconds / SECONDS_PER_DAY;
    let (mut below, mut above) = (nearest, nearest);
    for _ in 0..8 {
        for fraction in [below, above] {
            if let Some(label) = julian(scale, jd_whole, fraction) {
                if is_stored_as(label, stored) {
                    return Some(label);
                }
            }
        }
        (below, above) = (below.next_down(), above.next_up());
    }
    None
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests;
