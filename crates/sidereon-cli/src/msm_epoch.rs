//! RTCM MSM epoch fields placed on GPS time for the live monitor.
//!
//! An MSM header states its epoch as milliseconds of week: GPS time for GPS,
//! Galileo, QZSS, NavIC and SBAS, BeiDou time for BeiDou. GLONASS states a day
//! of week (0 Sunday, 7 unknown) and milliseconds of day in Moscow time,
//! UTC + 3 h.
//!
//! Each field is placed from a receiver time with the steps and the double
//! arithmetic of RTKLIB demo5 `decode_msm_head`, on RTKLIB's split of a time
//! into whole seconds and a fraction (`gtime_t`):
//!
//! - A time of week, the field times 0.001 (plus 14 s, GPS minus BeiDou time,
//!   for BeiDou), lies in the GPS week of the receiver time, moved by a week
//!   when it lies more than half a week from the receiver's time of week
//!   (`adjweek`).
//! - A GLONASS time of day, the field's milliseconds times 0.001, is added to
//!   the start of the receiver's Moscow-time day, moved by a day when it lies
//!   more than half a day from the receiver's time of day (`adjday_glot`). A
//!   field that states its day lies instead on that day of the week nearest
//!   the receiver time, the modulo-week rule of
//!   [`sidereon::rtcm::msm_epoch_dt_ms`]. Moscow time is taken to UTC and then
//!   to GPS time with the leap seconds in force at the observation
//!   (`utc2gpst`).
//!
//! The receiver time is the latest epoch placed, of any system, as RTKLIB
//! keeps one receiver time for a stream. The live monitor keeps this time
//! separately for each reference station. Before the first, a system starts
//! from the middle reference epoch of its own navigation records: `toe` for
//! Keplerian records, with the week RTKLIB `adjweek` gives it, and the GPS
//! time of the UTC `tb` of GLONASS records. A GLONASS field with an unknown
//! day starts instead from a GLONASS record within RTKLIB `MAXDTOE_GLO`,
//! 1800 s, of a placement of the field, and is refused when the records allow
//! no such placement, or allow it on more than one day.
//!
//! The civil label is the GPS-time calendar of the whole seconds, split from
//! J2000, 630 763 200 s after the GPS epoch, with Euclidean quotient and
//! remainder. Its second carries RTKLIB's fraction, added as RTKLIB
//! `time2epoch` adds it. RTKLIB leaves the fraction negative for a time of
//! week moved back across the start of a week; that instant is labelled in
//! the second before it, with the fraction plus one. The fraction is then a
//! multiple of 2^-34, the spacing of doubles from 262 144 to 524 288, so the
//! sum is exact.

use sidereon_core::astro::time::civil::MJD_JD_OFFSET;
use std::collections::BTreeMap;
use std::fmt;

use sidereon::ephemeris::BroadcastEphemeris;
use sidereon::rinex::observations::ObsEpochTime;
use sidereon::GnssSystem;
use sidereon_core::astro::constants::time::{
    SECONDS_PER_DAY, SECONDS_PER_DAY_I64, SECONDS_PER_WEEK, SECONDS_PER_WEEK_I64 as WEEK_S,
};
use sidereon_core::astro::time::{
    civil_from_j2000_seconds, gps_coord, gps_utc_offset_s, j2000_seconds, GnssWeekTow, TimeScale,
};
use sidereon_core::constants::{
    BDS_EPOCH_MINUS_GPS_EPOCH_S, GPST_MINUS_BDT_S, GPS_EPOCH_TO_J2000_S,
};

const WEEK_MS: i64 = WEEK_S * 1_000;
const DAY_MS: i64 = SECONDS_PER_DAY_I64 * 1_000;
/// J2000, 2000-01-01 12:00:00, in milliseconds after 1980-01-06 00:00:00 on the
/// same scale. The GPS, UTC and Moscow-time counts here all start at that label.
const GPS_EPOCH_TO_J2000_MS: i64 = GPS_EPOCH_TO_J2000_S as i64 * 1_000;
/// The BeiDou epoch, 2006-01-01 00:00:00 BeiDou time, in GPS milliseconds:
/// GPS week 1356 plus GPS minus BeiDou time, 14 s.
const BDT_EPOCH_GPS_MS: i64 =
    BDS_EPOCH_MINUS_GPS_EPOCH_S as i64 * 1_000 + GPST_MINUS_BDT_S as i64 * 1_000;
/// Moscow time minus UTC.
const GLONASS_MINUS_UTC_S: f64 = 10_800.0;
const GLONASS_MINUS_UTC_MS: i64 = 10_800_000;
const GLONASS_DAY_SHIFT: u32 = 27;
const GLONASS_MS_MASK: u32 = (1 << GLONASS_DAY_SHIFT) - 1;
const GLONASS_DAY_UNKNOWN: u32 = 7;
/// RTKLIB `MAXDTOE_GLO`: the farthest a time lies from the reference epoch of
/// a GLONASS record RTKLIB uses for it.
const GLONASS_MAX_AGE_MS: i64 = 1_800_000;
const GPS_EPOCH_MJD: i64 = gps_coord::GPS_EPOCH_MJD as i64;
/// Largest magnitude of a navigation reference time, milliseconds after the
/// GPS epoch: about 12 700 years, beyond every civil year a label can carry.
const MAX_REFERENCE_MS: i64 = 400_000_000_000_000;

/// A time as RTKLIB `gtime_t` holds it: whole seconds after the GPS epoch
/// label, 1980-01-06 00:00:00 on the same scale, and a fraction of a second.
/// RTKLIB `gpst2time` leaves the fraction in (-1, 1); RTKLIB `timeadd` leaves
/// it in [0, 1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct SplitTime {
    seconds: i64,
    fraction: f64,
}

impl SplitTime {
    /// The time `ms` milliseconds after the GPS epoch label.
    fn from_ms(ms: i64) -> Self {
        Self {
            seconds: ms.div_euclid(1_000),
            fraction: ms.rem_euclid(1_000) as f64 / 1_000.0,
        }
    }

    /// The second the instant lies in and the time since its start. Exact:
    /// a fraction in (-1, 0) is a multiple of the spacing of doubles at the
    /// time of week it was split from, so adding one to it is exact.
    fn floor_split(self) -> (i64, f64) {
        let floor = self.fraction.floor();
        (self.seconds + floor as i64, self.fraction - floor)
    }

    /// GPS milliseconds for comparing MSM fields that name the same epoch.
    /// The wire resolution is one millisecond, even when the placement
    /// arithmetic produces slightly different fractions across systems.
    fn milliseconds(self) -> i64 {
        self.seconds * 1_000 + (self.fraction * 1_000.0).round() as i64
    }
}

/// RTKLIB `gpst2time`: `tow` seconds into GPS week `week`, split at its
/// integer part truncated toward zero. A `tow` beyond ±1e9 s is taken as 0.
fn gpst2time(week: i64, tow: f64) -> SplitTime {
    let tow = if (-1e9..=1e9).contains(&tow) {
        tow
    } else {
        0.0
    };
    let whole = tow as i32;
    SplitTime {
        seconds: WEEK_S * week + i64::from(whole),
        fraction: tow - f64::from(whole),
    }
}

/// RTKLIB `time2gpst`: the GPS week, the whole seconds divided by a week and
/// truncated toward zero, and the time of week, the whole seconds left plus
/// the fraction.
fn time2gpst(time: SplitTime) -> (i64, f64) {
    let week = time.seconds / WEEK_S;
    (week, (time.seconds - week * WEEK_S) as f64 + time.fraction)
}

/// RTKLIB `timeadd`: `seconds` added to the fraction, whose floor moves to the
/// whole seconds.
fn timeadd(time: SplitTime, seconds: f64) -> SplitTime {
    let fraction = time.fraction + seconds;
    let whole = fraction.floor();
    SplitTime {
        seconds: time.seconds + whole as i64,
        fraction: fraction - whole,
    }
}

/// GPS minus UTC, s, in force through the UTC second `utc_s` after the GPS
/// epoch label, from the leap second table. RTKLIB's table applies none
/// before the GPS epoch.
fn gps_minus_utc_s(utc_s: i64) -> f64 {
    if utc_s < 0 {
        return 0.0;
    }
    let mjd = GPS_EPOCH_MJD + utc_s.div_euclid(SECONDS_PER_DAY_I64);
    gps_utc_offset_s(MJD_JD_OFFSET + mjd as f64)
}

/// RTKLIB `gpst2utc`: GPS time less the leap seconds of the latest table entry
/// whose date the result reaches. That entry is the one in force at the GPS
/// time read as UTC, or the one before it within a leap second's length of a
/// step.
fn gpst2utc(time: SplitTime) -> SplitTime {
    let leap = gps_minus_utc_s(time.floor_split().0);
    let utc = timeadd(time, -leap);
    let in_force = gps_minus_utc_s(utc.floor_split().0);
    if in_force >= leap {
        utc
    } else {
        timeadd(time, -in_force)
    }
}

/// RTKLIB `utc2gpst`: UTC plus the leap seconds in force at it.
fn utc2gpst(time: SplitTime) -> SplitTime {
    timeadd(time, gps_minus_utc_s(time.floor_split().0))
}

/// RTKLIB `adjweek`: the time of week `tow` in the GPS week of `receiver`,
/// moved by a week when it lies more than half a week from the receiver's
/// time of week.
fn adjweek(receiver: SplitTime, tow: f64) -> SplitTime {
    let (week, tow_p) = time2gpst(receiver);
    let tow = if tow < tow_p - 302_400.0 {
        tow + SECONDS_PER_WEEK
    } else if tow > tow_p + 302_400.0 {
        tow - SECONDS_PER_WEEK
    } else {
        tow
    };
    gpst2time(week, tow)
}

/// RTKLIB `adjday_glot`: the Moscow time of day `tod` after the start of the
/// Moscow day of `receiver`, moved by a day when it lies more than half a day
/// from the receiver's time of day, in GPS time. With a stated `day` of week,
/// the time lies on that day of the Moscow week nearest the receiver time,
/// moved by the days from the receiver's day as RTKLIB moves it by one.
fn adjday_glot(receiver: SplitTime, tod: f64, day: Option<u32>) -> SplitTime {
    let moscow = timeadd(gpst2utc(receiver), GLONASS_MINUS_UTC_S);
    let (week, tow) = time2gpst(moscow);
    let tod_p = tow % SECONDS_PER_DAY;
    let day_start = tow - tod_p;
    let tod = match day {
        None if tod < tod_p - 43_200.0 => tod + SECONDS_PER_DAY,
        None if tod > tod_p + 43_200.0 => tod - SECONDS_PER_DAY,
        None => tod,
        Some(day) => {
            let stated = f64::from(day) * SECONDS_PER_DAY + tod;
            let week_days = if stated < tow - 302_400.0 {
                7
            } else if stated > tow + 302_400.0 {
                -7
            } else {
                0
            };
            // `day_start` is a whole number of days.
            let days = i64::from(day) + week_days - (day_start / SECONDS_PER_DAY) as i64;
            if days == 0 {
                tod
            } else {
                tod + days as f64 * SECONDS_PER_DAY
            }
        }
    };
    let placed = gpst2time(week, day_start + tod);
    utc2gpst(timeadd(placed, -GLONASS_MINUS_UTC_S))
}

/// An MSM epoch placed on GPS time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MsmEpoch {
    time: SplitTime,
    civil: ObsEpochTime,
}

impl MsmEpoch {
    /// The epoch at `time`, or `None` when its label falls outside the civil
    /// years 0 to 9999.
    fn from_time(time: SplitTime) -> Option<Self> {
        let (whole, fraction) = time.floor_split();
        let j2000 = whole.checked_sub(GPS_EPOCH_TO_J2000_S as i64)?;
        let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(j2000);
        if !(0..=9999).contains(&year) {
            return None;
        }
        Some(Self {
            time,
            civil: ObsEpochTime {
                year: i32::try_from(year).ok()?,
                month: u8::try_from(month).ok()?,
                day: u8::try_from(day).ok()?,
                hour: u8::try_from(hour).ok()?,
                minute: u8::try_from(minute).ok()?,
                second: second as f64 + fraction,
            },
        })
    }

    /// The GPS week and time of week, as RTKLIB `time2gpst` gives them.
    #[cfg(test)]
    fn gps_week_tow(&self) -> (i64, f64) {
        time2gpst(self.time)
    }

    /// The civil label in GPS time.
    pub(crate) fn civil(&self) -> ObsEpochTime {
        self.civil
    }

    /// Seconds of GPS time from J2000, formed from the civil label as for a
    /// RINEX observation epoch.
    pub(crate) fn j2000_s(&self) -> f64 {
        let civil = self.civil;
        j2000_seconds(
            civil.year,
            i32::from(civil.month),
            i32::from(civil.day),
            i32::from(civil.hour),
            i32::from(civil.minute),
            civil.second,
        )
    }
}

/// Why an MSM epoch field was not placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EpochError {
    /// The navigation file holds no record of the system. Its epochs are not
    /// passed on, and before any epoch is placed its field has no time to
    /// start from.
    NoNavigationEpoch(GnssSystem),
    /// A GLONASS field with an unknown day, the first of the stream, that no
    /// GLONASS record places on a single day.
    GlonassDayUnsettled { field: u32 },
    /// The field states no time: milliseconds of week of a week or more, or
    /// GLONASS milliseconds of day of a day or more.
    FieldOutOfRange { system: GnssSystem, field: u32 },
    /// The placed epoch lies outside the civil years 0 to 9999.
    OutsideCivilYears(GnssSystem),
}

impl fmt::Display for EpochError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoNavigationEpoch(system) => {
                write!(f, "no {system} navigation record for {system} epochs")
            }
            Self::GlonassDayUnsettled { field } => write!(
                f,
                "GLONASS epoch field {field} states no day, and the GLONASS navigation records \
                 do not settle one"
            ),
            Self::FieldOutOfRange { system, field } => {
                write!(f, "{system} epoch field {field} states no time")
            }
            Self::OutsideCivilYears(system) => {
                write!(f, "{system} epoch outside the civil years 0 to 9999")
            }
        }
    }
}

/// Places the MSM epoch fields of a stream.
#[derive(Debug)]
pub(crate) struct RtcmEpochMapper {
    /// Per system with navigation records, the time its field starts from
    /// before any epoch is placed: GPS milliseconds after the GPS epoch.
    references: BTreeMap<GnssSystem, i64>,
    /// The reference epochs of the GLONASS records: Moscow-time and GPS
    /// milliseconds after the GPS epoch label.
    glonass_references: Vec<(i64, i64)>,
    /// Each station's RTKLIB receiver time: its latest epoch, of any system.
    receivers: BTreeMap<u16, SplitTime>,
    unplaced: usize,
    last_unplaced: Option<EpochError>,
}

impl RtcmEpochMapper {
    /// Reference times from the navigation records: per system, the middle
    /// (lower median) of its records' reference epochs.
    pub(crate) fn new(source: &BroadcastEphemeris) -> Self {
        let mut epochs = BTreeMap::<GnssSystem, Vec<i64>>::new();
        for record in source.records() {
            if let Some(gps_ms) = week_tow_gps_ms(record.toe) {
                epochs
                    .entry(record.satellite_id.system)
                    .or_default()
                    .push(gps_ms);
            }
        }
        let mut glonass_references = Vec::new();
        for record in source.glonass_records() {
            let utc_ms = j2000_s_to_ms(record.toe_utc_j2000_s);
            let gps_ms = j2000_s_to_ms(record.toe_gpst_j2000_s());
            if let (Some(utc_ms), Some(gps_ms)) = (utc_ms, gps_ms) {
                glonass_references.push((utc_ms + GLONASS_MINUS_UTC_MS, gps_ms));
                epochs.entry(GnssSystem::Glonass).or_default().push(gps_ms);
            }
        }
        let references = epochs
            .into_iter()
            .map(|(system, mut times)| {
                times.sort_unstable();
                (system, times[(times.len() - 1) / 2])
            })
            .collect();
        Self {
            references,
            glonass_references,
            receivers: BTreeMap::new(),
            unplaced: 0,
            last_unplaced: None,
        }
    }

    /// A mapper whose receiver time is `tow` seconds into GPS week `week`, as
    /// RTKLIB's is set before a stream, and which takes every system to have
    /// navigation records.
    #[cfg(test)]
    pub(crate) fn from_receiver_time(week: i64, tow: f64) -> Self {
        let references = [
            GnssSystem::Gps,
            GnssSystem::Glonass,
            GnssSystem::Galileo,
            GnssSystem::BeiDou,
            GnssSystem::Qzss,
            GnssSystem::Navic,
            GnssSystem::Sbas,
        ]
        .into_iter()
        .map(|system| (system, 0))
        .collect();
        Self {
            references,
            glonass_references: Vec::new(),
            receivers: BTreeMap::from([(0, gpst2time(week, tow))]),
            unplaced: 0,
            last_unplaced: None,
        }
    }

    /// Place one MSM epoch field of `system` for the reference comparisons.
    #[cfg(test)]
    pub(crate) fn place(&mut self, system: GnssSystem, field: u32) -> Result<MsmEpoch, EpochError> {
        self.place_station_epoch(0, system, field)
    }

    /// Advance the station clock whenever a field's time can be resolved,
    /// even if its sequence never completes.
    pub(crate) fn place_station_epoch(
        &mut self,
        station: u16,
        system: GnssSystem,
        field: u32,
    ) -> Result<MsmEpoch, EpochError> {
        let time = self.resolve_time(station, system, field)?;
        self.receivers.insert(station, time);
        if !self.references.contains_key(&system) {
            return Err(EpochError::NoNavigationEpoch(system));
        }
        MsmEpoch::from_time(time).ok_or(EpochError::OutsideCivilYears(system))
    }

    /// Place a field against the station's current clock without moving it.
    pub(crate) fn resolve_station_epoch(
        &self,
        station: u16,
        system: GnssSystem,
        field: u32,
    ) -> Result<MsmEpoch, EpochError> {
        let time = self.resolve_time(station, system, field)?;
        if !self.references.contains_key(&system) {
            return Err(EpochError::NoNavigationEpoch(system));
        }
        MsmEpoch::from_time(time).ok_or(EpochError::OutsideCivilYears(system))
    }

    fn resolve_time(
        &self,
        station: u16,
        system: GnssSystem,
        field: u32,
    ) -> Result<SplitTime, EpochError> {
        Self::resolve_field(system, field, || match self.receivers.get(&station) {
            Some(&receiver) => Ok(receiver),
            None => self.first_receiver_time(system, field),
        })
    }

    fn resolve_field(
        system: GnssSystem,
        field: u32,
        receiver: impl FnOnce() -> Result<SplitTime, EpochError>,
    ) -> Result<SplitTime, EpochError> {
        let out_of_range = EpochError::FieldOutOfRange { system, field };
        let glonass_day = field >> GLONASS_DAY_SHIFT;
        let glonass_ms = field & GLONASS_MS_MASK;
        if system == GnssSystem::Glonass {
            if i64::from(glonass_ms) >= DAY_MS {
                return Err(out_of_range);
            }
        } else if i64::from(field) >= WEEK_MS {
            return Err(out_of_range);
        }

        let receiver = receiver()?;
        Ok(match system {
            GnssSystem::Glonass => adjday_glot(
                receiver,
                f64::from(glonass_ms) * 0.001,
                (glonass_day != GLONASS_DAY_UNKNOWN).then_some(glonass_day),
            ),
            GnssSystem::BeiDou => adjweek(receiver, f64::from(field) * 0.001 + GPST_MINUS_BDT_S),
            _ => adjweek(receiver, f64::from(field) * 0.001),
        })
    }

    /// Compare fields at wire millisecond resolution, without advancing the
    /// station's receiver time. Use the first field's placement as the
    /// receiver time for the second, including when it gives an unknown
    /// GLONASS day its date. If the first has no placement, a later field
    /// can supply the time needed for the comparison.
    pub(crate) fn same_epoch(
        &self,
        station: u16,
        first: (GnssSystem, u32),
        next: (GnssSystem, u32),
    ) -> bool {
        if first == next {
            return true;
        }
        let at = |receiver, (system, field)| {
            Self::resolve_field(system, field, || Ok(receiver))
                .ok()
                .map(SplitTime::milliseconds)
        };
        if let Ok(time) = self.resolve_time(station, first.0, first.1) {
            return at(time, next) == Some(time.milliseconds());
        }
        if let Ok(time) = self.resolve_time(station, next.0, next.1) {
            return at(time, first) == Some(time.milliseconds());
        }
        // Neither field can start the receiver clock. A navigation date
        // still gives the comparison the applicable UTC leap seconds.
        self.references.values().next().is_some_and(|&reference| {
            let receiver = SplitTime::from_ms(reference);
            at(receiver, first).is_some_and(|first| at(receiver, next) == Some(first))
        })
    }

    /// The receiver time a field of `system` starts from before any epoch is
    /// placed: the system's navigation reference, or for a GLONASS field with
    /// an unknown day, the GPS time of a GLONASS record within
    /// [`GLONASS_MAX_AGE_MS`] of the field's placement nearest it, when all
    /// such records give the same placement.
    fn first_receiver_time(&self, system: GnssSystem, field: u32) -> Result<SplitTime, EpochError> {
        let reference = *self
            .references
            .get(&system)
            .ok_or(EpochError::NoNavigationEpoch(system))?;
        if system != GnssSystem::Glonass || field >> GLONASS_DAY_SHIFT != GLONASS_DAY_UNKNOWN {
            return Ok(SplitTime::from_ms(reference));
        }
        let unsettled = EpochError::GlonassDayUnsettled { field };
        let ms_of_day = i64::from(field & GLONASS_MS_MASK);
        let mut settled = None;
        for &(moscow_ms, gps_ms) in &self.glonass_references {
            let placed = nearest(moscow_ms, ms_of_day, DAY_MS);
            if (placed - moscow_ms).abs() > GLONASS_MAX_AGE_MS {
                continue;
            }
            match settled {
                None => settled = Some((placed, gps_ms)),
                Some((first, _)) if first == placed => {}
                Some(_) => return Err(unsettled),
            }
        }
        settled
            .map(|(_, gps_ms)| SplitTime::from_ms(gps_ms))
            .ok_or(unsettled)
    }

    #[cfg(test)]
    pub(crate) fn map_epoch(
        &mut self,
        system: GnssSystem,
        field: u32,
    ) -> Option<(f64, ObsEpochTime)> {
        self.map_station_epoch(0, system, field)
    }

    /// The epoch callback of RTCM MSM assembly: the receive
    /// time in seconds from J2000 and the civil label, or `None` with the
    /// refusal counted and kept.
    #[cfg(test)]
    pub(crate) fn map_station_epoch(
        &mut self,
        station: u16,
        system: GnssSystem,
        field: u32,
    ) -> Option<(f64, ObsEpochTime)> {
        let placement = self.place_station_epoch(station, system, field);
        self.solve_time(placement)
    }

    /// Supply an already placed epoch to the solver, or count why it was
    /// refused. Each group of messages with the same field is solved once.
    pub(crate) fn solve_time(
        &mut self,
        placement: Result<MsmEpoch, EpochError>,
    ) -> Option<(f64, ObsEpochTime)> {
        match placement {
            Ok(epoch) => Some((epoch.j2000_s(), epoch.civil())),
            Err(error) => {
                self.unplaced = self.unplaced.saturating_add(1);
                self.last_unplaced = Some(error);
                None
            }
        }
    }

    /// The epochs [`Self::solve_time`] did not supply to the solver.
    pub(crate) fn unplaced(&self) -> usize {
        self.unplaced
    }

    /// Why the latest epoch [`Self::solve_time`] did not supply was refused.
    pub(crate) fn last_unplaced(&self) -> Option<EpochError> {
        self.last_unplaced
    }
}

/// The time `offset` into a period of `period` milliseconds that lies within
/// half a period of `reference`.
fn nearest(reference: i64, offset: i64, period: i64) -> i64 {
    let time = reference.div_euclid(period) * period + offset;
    if time < reference - period / 2 {
        time + period
    } else if time > reference + period / 2 {
        time - period
    } else {
        time
    }
}

/// A Keplerian record's `toe` in GPS milliseconds, or `None` when it is not a
/// finite time within the reference bound.
fn week_tow_gps_ms(toe: GnssWeekTow) -> Option<i64> {
    let tow_ms = toe.tow_s * 1_000.0;
    if !tow_ms.is_finite() || tow_ms.abs() > MAX_REFERENCE_MS as f64 {
        return None;
    }
    let native_ms = i64::from(toe.week) * WEEK_MS + tow_ms.round() as i64;
    let gps_ms = match toe.system {
        TimeScale::Bdt => native_ms + BDT_EPOCH_GPS_MS,
        // Galileo, QZSS and NavIC weeks and times of week are GPS-aligned.
        _ => native_ms,
    };
    (gps_ms.abs() <= MAX_REFERENCE_MS).then_some(gps_ms)
}

/// Seconds from J2000 as milliseconds after the GPS epoch label on the same
/// scale, or `None` when not finite or beyond the reference bound.
fn j2000_s_to_ms(j2000_s: f64) -> Option<i64> {
    let ms = j2000_s * 1_000.0;
    if !ms.is_finite() || ms.abs() > MAX_REFERENCE_MS as f64 {
        return None;
    }
    Some(ms.round() as i64 + GPS_EPOCH_TO_J2000_MS)
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::Value;
    use sidereon::positioning::RinexSppOptions;
    use sidereon::rinex::observations::SignalPolicy;
    use sidereon_core::astro::time::second_of_day;
    use sidereon_core::rtcm::{decode_messages, Message, MsmMessage};

    fn fixture(path: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../sidereon-core/tests/fixtures")
            .join(path)
    }

    fn records(path: &str) -> Vec<Value> {
        std::fs::read_to_string(fixture(path))
            .expect("read RTKLIB records")
            .lines()
            .map(|line| serde_json::from_str(line).expect("RTKLIB record"))
            .collect()
    }

    fn rtklib_case(name: &str) -> Vec<Value> {
        records("rtcm/msm_epochs.rtklib.jsonl")
            .into_iter()
            .filter(|record| record["case"] == name)
            .collect()
    }

    fn bits(value: &Value) -> u64 {
        u64::from_str_radix(value.as_str().expect("hex bits"), 16).expect("hex bits")
    }

    fn bytes_from_hex(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).expect("hex byte"))
            .collect()
    }

    fn msm(frame: &[u8]) -> MsmMessage {
        match decode_messages(frame).expect("frame").as_slice() {
            [Message::Msm(message)] => message.clone(),
            other => panic!("expected one MSM message, got {other:?}"),
        }
    }

    fn record_msm(record: &Value) -> MsmMessage {
        msm(&bytes_from_hex(record["frame"].as_str().expect("frame")))
    }

    /// A placed time as whole seconds and fraction bits.
    fn split_bits(time: SplitTime) -> (i64, u64) {
        (time.seconds, time.fraction.to_bits())
    }

    /// RTKLIB's receiver time after a record's frame: its `gtime_t` whole
    /// seconds after the GPS epoch and fraction bits.
    fn rtklib_split(record: &Value) -> (i64, u64) {
        (
            record["gpst"][0].as_i64().expect("seconds"),
            bits(&record["gpst"][1]),
        )
    }

    /// RTKLIB `time2gpst` of the receiver time after a record's frame.
    fn rtklib_week_tow(record: &Value) -> (i64, u64) {
        (record["week"].as_i64().expect("week"), bits(&record["tow"]))
    }

    fn week_tow_bits(epoch: &MsmEpoch) -> (i64, u64) {
        let (week, tow) = epoch.gps_week_tow();
        (week, tow.to_bits())
    }

    fn civil(epoch: &MsmEpoch) -> (i32, u8, u8, u8, u8, u64) {
        let civil = epoch.civil();
        (
            civil.year,
            civil.month,
            civil.day,
            civil.hour,
            civil.minute,
            civil.second.to_bits(),
        )
    }

    fn gps_second_of_day(epoch: &MsmEpoch) -> f64 {
        let civil = epoch.civil();
        second_of_day(i32::from(civil.hour), i32::from(civil.minute), civil.second)
    }

    /// GPS epoch zero is 630 763 200 s before J2000, so its fields read week
    /// 0, second 0, 1980-01-06 00:00:00. A quarter second before J2000 is
    /// 2000-01-01 11:59:59.750 GPS time: Saturday of week 1042, which began
    /// 1999-12-26, at 6 days 43 199.75 s. The double product of 561 599 750
    /// and 0.001 is 561 599.75: the product's error, under 2e-11, is below
    /// half the 2^-33 spacing of doubles there. Every value here is exact in
    /// binary.
    #[test]
    fn pins_gps_epoch_zero_and_a_quarter_second_before_j2000() {
        let mut mapper = RtcmEpochMapper::from_receiver_time(0, 0.0);
        let zero = mapper.place(GnssSystem::Gps, 0).expect("epoch zero");
        assert_eq!(week_tow_bits(&zero), (0, 0.0_f64.to_bits()));
        assert_eq!(zero.j2000_s().to_bits(), (-630_763_200.0_f64).to_bits());
        assert_eq!(civil(&zero), (1980, 1, 6, 0, 0, 0.0_f64.to_bits()));
        assert_eq!(gps_second_of_day(&zero).to_bits(), 0.0_f64.to_bits());

        let mut mapper = RtcmEpochMapper::from_receiver_time(1042, 561_600.0);
        let before = mapper
            .place(GnssSystem::Gps, 561_599_750)
            .expect("before J2000");
        assert_eq!(week_tow_bits(&before), (1042, 561_599.75_f64.to_bits()));
        assert_eq!(before.j2000_s().to_bits(), (-0.25_f64).to_bits());
        assert_eq!(civil(&before), (2000, 1, 1, 11, 59, 59.75_f64.to_bits()));
        assert_eq!(
            gps_second_of_day(&before).to_bits(),
            43_199.75_f64.to_bits()
        );
    }

    /// Every case of `msm_epochs.rtklib.jsonl`: RTKLIB's receiver time set to
    /// the case's GPS week and time of week, then its frames decoded in
    /// order. The mapper starts from the same time and places each frame's
    /// field at the whole seconds and fraction RTKLIB holds, and so at the
    /// week and time of week its `time2gpst` gives, bit for bit. Where
    /// RTKLIB's fraction is not negative the civil label is its `time2epoch`
    /// fields; where it is, the label is the same instant in the second
    /// before, with the fraction plus one.
    #[test]
    fn places_epochs_where_rtklib_places_them() {
        let records = records("rtcm/msm_epochs.rtklib.jsonl");
        let mut placed = BTreeMap::<String, Vec<MsmEpoch>>::new();
        let mut mapper = None;
        let mut case = String::new();
        let mut negative = 0;
        for record in &records {
            let name = record["case"].as_str().expect("case");
            if name != case {
                case = name.to_string();
                mapper = Some(RtcmEpochMapper::from_receiver_time(
                    record["init"][0].as_i64().expect("week"),
                    f64::from_bits(bits(&record["init"][1])),
                ));
            }
            let message = record_msm(record);
            assert_eq!(
                record["type"].as_u64(),
                Some(u64::from(message.message_number))
            );
            assert_eq!(record["ret"].as_i64(), Some(1), "{name}");
            assert_eq!(
                record["staid"].as_u64(),
                Some(u64::from(message.header.reference_station_id)),
                "{name}"
            );
            let epoch = mapper
                .as_mut()
                .expect("mapper")
                .place(message.system, message.header.epoch_time)
                .expect("placed");
            assert_eq!(split_bits(epoch.time), rtklib_split(record), "{name}");
            assert_eq!(week_tow_bits(&epoch), rtklib_week_tow(record), "{name}");

            let ep = &record["ep"];
            let label = epoch.civil();
            let (seconds, fraction) = rtklib_split(record);
            let fraction = f64::from_bits(fraction);
            if fraction >= 0.0 {
                let fields = [0, 1, 2, 3, 4].map(|k| ep[k].as_i64().expect("field"));
                assert_eq!(
                    civil(&epoch),
                    (
                        fields[0] as i32,
                        fields[1] as u8,
                        fields[2] as u8,
                        fields[3] as u8,
                        fields[4] as u8,
                        bits(&ep[5]),
                    ),
                    "{name}"
                );
            } else {
                negative += 1;
                let whole = label.second.floor();
                let label_seconds = j2000_seconds(
                    label.year,
                    i32::from(label.month),
                    i32::from(label.day),
                    i32::from(label.hour),
                    i32::from(label.minute),
                    whole,
                ) as i64
                    + GPS_EPOCH_TO_J2000_S as i64;
                assert_eq!(label_seconds, seconds - 1, "{name}");
                assert_eq!(
                    ((label.second - whole) - 1.0).to_bits(),
                    fraction.to_bits(),
                    "{name}"
                );
            }
            placed.entry(case.clone()).or_default().push(epoch);
        }
        assert_eq!(placed.len(), 18);
        assert_eq!(negative, 2);

        // Week 1710 began 2012-10-14; GPS second 2 of it.
        let next = placed["gps_next_week"][0];
        assert_eq!(civil(&next), (2012, 10, 14, 0, 0, 2.0_f64.to_bits()));
        assert_eq!(gps_second_of_day(&next).to_bits(), 2.0_f64.to_bits());

        // Week 2214 began Sunday 2022-06-12, 708 264 000 s after J2000. RTKLIB
        // keeps the fraction of 1 800 123 times 0.001, so the second of day
        // is its time of week and the J2000 seconds are the whole seconds
        // plus that fraction.
        let rtklib = rtklib_case("gps_fraction");
        let fraction = placed["gps_fraction"][0];
        let tow = f64::from_bits(bits(&rtklib[0]["tow"]));
        assert_eq!(gps_second_of_day(&fraction).to_bits(), tow.to_bits());
        assert_eq!(
            fraction.j2000_s().to_bits(),
            (708_265_800.0 + f64::from_bits(bits(&rtklib[0]["gpst"][1]))).to_bits()
        );

        // BeiDou 14 s and 1356 weeks behind GPS: the same instants, also at
        // the start of a week, where RTKLIB moves both times of week.
        for case in [
            "beidou_gps_same_instant",
            "beidou_gps_same_fraction",
            "beidou_gps_fraction_week_start",
        ] {
            let [gps, beidou] = placed[case][..] else {
                panic!("{case}: two frames");
            };
            assert_eq!(gps, beidou, "{case}");
            assert_eq!(
                gps.j2000_s().to_bits(),
                beidou.j2000_s().to_bits(),
                "{case}"
            );
        }

        // Moscow midnight starting Sunday 2022-06-12 is Saturday 21:00:00 UTC,
        // 21:00:18 GPS time.
        let midnight = placed["glonass_local_midnight"][0];
        assert_eq!(civil(&midnight), (2022, 6, 11, 21, 0, 18.0_f64.to_bits()));
        assert_eq!(placed["glonass_day_6_to_0"][1], midnight);
        assert_eq!(placed["glonass_unknown_day"][1], midnight);

        // 2017-01-01 00:00:30 UTC follows the leap second: GPS - UTC is 18 s.
        let after_leap = placed["glonass_leap_second"][1];
        assert_eq!(civil(&after_leap), (2017, 1, 1, 0, 0, 48.0_f64.to_bits()));

        // A GLONASS field with no day, 13 h after the first receiver time,
        // lies at the GPS epoch placed before it.
        let [gps, glonass] = placed["glonass_unknown_day_after_gps"][..] else {
            panic!("two frames");
        };
        assert_eq!(gps, glonass);
        assert_eq!(civil(&glonass), (2020, 6, 25, 23, 30, 0.0_f64.to_bits()));
    }

    /// The 1074 and 1084 at lines 4 and 8 of the RTKLIB record of
    /// `rtklib_encoded_msm1_to_msm4.rtcm3`, decoded from GPS week 1710,
    /// 138 s (`generate.sh`, GMSD7): station 611 at week 1709, 604 784 s, R13
    /// in the 1084 with its C1C pseudorange.
    #[test]
    fn msm4_examples_place_at_week_1709() {
        let stream = std::fs::read(fixture("rtcm/families/rtklib_encoded_msm1_to_msm4.rtcm3"))
            .expect("stream");
        let records = records("rtcm/families/rtklib_encoded_msm1_to_msm4.rtcm3.rtklib.jsonl");
        let mut mapper = RtcmEpochMapper::from_receiver_time(1710, 138.0);
        let mut messages = Vec::new();
        for (line, number) in [(4, 1074), (8, 1084)] {
            let record = &records[line - 1];
            let offset = record["offset"].as_u64().expect("offset") as usize;
            let body = (usize::from(stream[offset + 1] & 3) << 8) | usize::from(stream[offset + 2]);
            let message = msm(&stream[offset..offset + body + 6]);
            assert_eq!(message.message_number, number);
            assert_eq!(record["type"].as_u64(), Some(u64::from(number)));
            assert_eq!(message.header.reference_station_id, 611);
            assert_eq!(record["staid"].as_u64(), Some(611));
            assert_eq!(record["week"].as_i64(), Some(1709));
            assert_eq!(bits(&record["tow"]), 0x4122_74e0_0000_0000);
            let epoch = mapper
                .place(message.system, message.header.epoch_time)
                .expect("placed");
            assert_eq!(week_tow_bits(&epoch), (1709, 0x4122_74e0_0000_0000));
            assert_eq!(civil(&epoch), (2012, 10, 13, 23, 59, 44.0_f64.to_bits()));
            assert_eq!(gps_second_of_day(&epoch).to_bits(), 86_384.0_f64.to_bits());
            messages.push(message);
        }

        let glonass = &messages[1];
        assert!(glonass
            .satellites
            .iter()
            .any(|satellite| satellite.id == 13));
        let r13 = records[7]["obs"]
            .as_array()
            .expect("obs")
            .iter()
            .find(|obs| obs["sat"] == "R13")
            .expect("RTKLIB R13");
        let c1c = r13["sig"]
            .as_array()
            .expect("signals")
            .iter()
            .find(|signal| signal["code"] == "1C")
            .expect("R13 1C");

        let source = BroadcastEphemeris::new(Vec::new()).expect("empty store");
        let options = RinexSppOptions::new(SignalPolicy::default_for(3.05).expect("policy"));
        let mut mapper = RtcmEpochMapper::from_receiver_time(1710, 138.0);
        let epochs = sidereon::spp_inputs_from_rtcm_msm(
            std::slice::from_ref(glonass),
            &source,
            &options,
            |system, field| mapper.map_epoch(system, field),
        )
        .expect("assembled");
        let [epoch] = &epochs[..] else {
            panic!("one GLONASS epoch");
        };
        assert_eq!(epoch.epoch.hour, 23);
        let observation = epoch
            .inputs
            .observations
            .iter()
            .find(|obs| obs.satellite_id.to_string() == "R13")
            .expect("R13 assembled");
        assert_eq!(observation.pseudorange_m.to_bits(), bits(&c1c["P"]));
        assert_eq!(
            epoch.inputs.t_rx_j2000_s.to_bits(),
            ((1709 * 604_800 + 604_784 - 630_763_200) as f64).to_bits()
        );
        assert_eq!(
            epoch.inputs.t_rx_second_of_day_s.to_bits(),
            86_384.0_f64.to_bits()
        );
    }

    /// A GPS record stating week 2213 with `toe` 0 and `toc` Sunday
    /// 2022-06-12 00:00 has its `toe` in week 2214, as RTKLIB `adjweek` places
    /// it. The first GPS epoch starts from that `toe`, as RTKLIB starts from
    /// GPS week 2214, 0 s (case `gps_fraction`), not from week 2213.
    #[test]
    fn places_the_first_epoch_near_the_adjusted_toe() {
        let lines = [
            "G01 2022 06 12 00 00 00 1.604342833161e-05 7.048583938740e-12 0.000000000000e+00",
            "     5.800000000000e+01-3.968750000000e+01 4.304822170265e-09 6.342094507864e-01",
            "    -2.177432179451e-06 1.000394229777e-02 1.937150955200e-06 5.153707128525e+03",
            "     0.000000000000e+00-1.508742570877e-07 2.572838528869e+00 1.359730958939e-07",
            "     9.806518601091e-01 3.539687500000e+02 7.941703015008e-01-8.384634967987e-09",
            "    -5.714523747137e-11 1.000000000000e+00 2.213000000000e+03 0.000000000000e+00",
            "     2.000000000000e+00 0.000000000000e+00 5.122274160385e-09 5.800000000000e+01",
            "     3.561060000000e+05 4.000000000000e+00",
        ];
        let mut text = format!(
            "{:<60}RINEX VERSION / TYPE\n{:<60}END OF HEADER\n",
            "     3.05           NAVIGATION DATA     M", ""
        );
        for line in lines {
            text.push_str(line);
            text.push('\n');
        }
        let nav = sidereon::parse_rinex_nav(&text).expect("NAV");
        let record = nav.records()[0];
        assert_eq!(record.week, 2213);
        assert_eq!((record.toe.week, record.toe.tow_s), (2214, 0.0));

        let rtklib = &rtklib_case("gps_fraction")[0];
        let mut mapper = RtcmEpochMapper::new(&nav);
        let epoch = mapper.place(GnssSystem::Gps, 1_800_123).expect("placed");
        assert_eq!(split_bits(epoch.time), rtklib_split(rtklib));
        assert_eq!(week_tow_bits(&epoch), rtklib_week_tow(rtklib));
        assert_eq!(
            mapper.place(GnssSystem::Glonass, 0),
            Err(EpochError::NoNavigationEpoch(GnssSystem::Glonass))
        );
    }

    /// A GLONASS-only navigation file places GLONASS epochs from its own
    /// records' reference epochs and places no GPS epoch. 2020-06-25
    /// 00:00:00 GPS time is 2020-06-24 23:59:42 UTC, Thursday 02:59:42 Moscow
    /// time: day 4, 10 782 000 ms.
    #[test]
    fn glonass_only_navigation_places_glonass_epochs() {
        let nav = sidereon::load_rinex_nav(fixture("nav/ESBC00DNK_R_20201770000_01D_RN.rnx"))
            .expect("NAV");
        assert!(nav.records().is_empty());
        assert!(!nav.glonass_records().is_empty());
        let mut mapper = RtcmEpochMapper::new(&nav);
        let epoch = mapper
            .place(GnssSystem::Glonass, (4 << GLONASS_DAY_SHIFT) | 10_782_000)
            .expect("placed");
        assert_eq!(week_tow_bits(&epoch), (2111, 345_600.0_f64.to_bits()));
        assert_eq!(civil(&epoch), (2020, 6, 25, 0, 0, 0.0_f64.to_bits()));
        assert_eq!(
            mapper.place(GnssSystem::Gps, 345_600_000),
            Err(EpochError::NoNavigationEpoch(GnssSystem::Gps))
        );
    }

    /// The navigation file of 2020-06-25 with its GLONASS records, which run
    /// from 2020-06-24 20:15 to 2020-06-25 23:45 UTC.
    fn esbc_mixed_navigation() -> BroadcastEphemeris {
        let mut text = std::fs::read_to_string(fixture("nav/ESBC00DNK_R_20201770000_01D_MN.rnx"))
            .expect("NAV");
        let glonass = std::fs::read_to_string(fixture("nav/ESBC00DNK_R_20201770000_01D_RN.rnx"))
            .expect("GLONASS NAV");
        let (_, body) = glonass.split_once("END OF HEADER\n").expect("header");
        text.push_str(body);
        let nav = sidereon::parse_rinex_nav(&text).expect("mixed NAV");
        assert!(!nav.records().is_empty());
        assert!(!nav.glonass_records().is_empty());
        nav
    }

    /// RTKLIB places a GLONASS field with no day near the epoch it decoded
    /// before it, here GPS 2020-06-25 23:30:00 (case
    /// `glonass_unknown_day_after_gps`). Placed from the navigation file, the
    /// GLONASS field follows that GPS epoch to the same instant, not the
    /// middle of the GLONASS records, 2020-06-25 11:15 UTC, from which
    /// Moscow 02:29:42 lies nearer on 2020-06-25, a day early.
    #[test]
    fn an_unknown_glonass_day_follows_the_latest_placed_epoch() {
        let nav = esbc_mixed_navigation();
        let rtklib = rtklib_case("glonass_unknown_day_after_gps");
        let mut mapper = RtcmEpochMapper::new(&nav);
        for record in &rtklib {
            let message = record_msm(record);
            let epoch = mapper
                .place(message.system, message.header.epoch_time)
                .expect("placed");
            assert_eq!(split_bits(epoch.time), rtklib_split(record));
            assert_eq!(week_tow_bits(&epoch), rtklib_week_tow(record));
            assert_eq!(civil(&epoch), (2020, 6, 25, 23, 30, 0.0_f64.to_bits()));
        }
    }

    /// With no epoch placed, a GLONASS field with no day is placed only where
    /// the GLONASS records settle its day. Moscow 02:29:42 is 23:29:42 UTC,
    /// within 1800 s of records on both 2020-06-24 and 2020-06-25, so it is
    /// refused. Moscow 12:00:00 is 09:00:00 UTC, which has records within
    /// 1800 s only on 2020-06-25: 09:00:18 GPS time.
    #[test]
    fn an_unknown_glonass_day_is_settled_by_the_glonass_records() {
        let nav = esbc_mixed_navigation();
        let mut mapper = RtcmEpochMapper::new(&nav);
        let unsettled = (GLONASS_DAY_UNKNOWN << GLONASS_DAY_SHIFT) | 8_982_000;
        assert_eq!(
            mapper.place(GnssSystem::Glonass, unsettled),
            Err(EpochError::GlonassDayUnsettled { field: unsettled })
        );
        let noon = (GLONASS_DAY_UNKNOWN << GLONASS_DAY_SHIFT) | 43_200_000;
        let epoch = mapper.place(GnssSystem::Glonass, noon).expect("settled");
        assert_eq!(civil(&epoch), (2020, 6, 25, 9, 0, 18.0_f64.to_bits()));
        assert_eq!(
            week_tow_bits(&epoch),
            (2111, (4.0 * 86_400.0 + 32_418.0_f64).to_bits())
        );
        // From that receiver time, Moscow 02:29:42 lies on 2020-06-25.
        let early = mapper
            .place(GnssSystem::Glonass, unsettled)
            .expect("placed");
        assert_eq!(civil(&early), (2020, 6, 24, 23, 30, 0.0_f64.to_bits()));
    }

    /// A field that states no time, a system with no navigation record and a
    /// GLONASS day no record settles are refused, counted and named. Once an
    /// epoch is placed, a system with no navigation record is still refused.
    #[test]
    fn refused_fields_are_counted_and_named() {
        let mut mapper = RtcmEpochMapper {
            references: BTreeMap::from([(GnssSystem::Glonass, 2111 * WEEK_MS)]),
            glonass_references: Vec::new(),
            receivers: BTreeMap::new(),
            unplaced: 0,
            last_unplaced: None,
        };
        assert_eq!(mapper.map_epoch(GnssSystem::Gps, 0), None);
        assert_eq!(
            mapper.last_unplaced(),
            Some(EpochError::NoNavigationEpoch(GnssSystem::Gps))
        );
        assert_eq!(
            mapper.last_unplaced().expect("refusal").to_string(),
            "no GPS navigation record for GPS epochs"
        );
        assert_eq!(mapper.map_epoch(GnssSystem::Glonass, 86_400_000), None);
        assert_eq!(
            mapper.last_unplaced(),
            Some(EpochError::FieldOutOfRange {
                system: GnssSystem::Glonass,
                field: 86_400_000
            })
        );
        let no_day = (GLONASS_DAY_UNKNOWN << GLONASS_DAY_SHIFT) | 1_000;
        assert_eq!(mapper.map_epoch(GnssSystem::Glonass, no_day), None);
        assert_eq!(
            mapper.last_unplaced().expect("refusal").to_string(),
            format!(
                "GLONASS epoch field {no_day} states no day, and the GLONASS navigation records \
                 do not settle one"
            )
        );
        assert!(mapper.map_epoch(GnssSystem::Glonass, 86_399_999).is_some());
        assert!(mapper.map_epoch(GnssSystem::Glonass, no_day).is_some());
        assert_eq!(mapper.map_epoch(GnssSystem::Gps, 0), None);
        assert_eq!(
            mapper.last_unplaced(),
            Some(EpochError::NoNavigationEpoch(GnssSystem::Gps))
        );
        assert_eq!(mapper.unplaced(), 4);

        let mut mapper = RtcmEpochMapper::from_receiver_time(0, 0.0);
        assert_eq!(
            mapper.place(GnssSystem::BeiDou, 604_800_000),
            Err(EpochError::FieldOutOfRange {
                system: GnssSystem::BeiDou,
                field: 604_800_000
            })
        );
    }
}
