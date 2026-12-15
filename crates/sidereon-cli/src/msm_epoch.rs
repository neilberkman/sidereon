//! RTCM MSM epoch fields placed on GPS time for the live monitor.
//!
//! An MSM header states its epoch as milliseconds of week: GPS time for GPS,
//! Galileo, QZSS, NavIC and SBAS, BeiDou time for BeiDou. GLONASS states a day
//! of week (0 Sunday, 7 unknown) and milliseconds of day in Moscow time,
//! UTC + 3 h. A field is placed in the week nearest a reference time, as RTKLIB
//! `adjweek` places one; a GLONASS field with an unknown day is placed in the
//! nearest day, as RTKLIB `adjday_glot` places every GLONASS field. A system's
//! first epoch is placed near the middle reference epoch of that system's own
//! navigation records: `toe` for Keplerian records, with the week RTKLIB
//! `adjweek` gives it, and the UTC `tb` of GLONASS records. Each later epoch of
//! the system follows its previous one by the elapsed time
//! [`rtcm::msm_epoch_dt_ms`] gives, taken as the nearest signed interval.
//!
//! Instants are carried as signed integer milliseconds after the GPS epoch,
//! 1980-01-06 00:00:00, which lies 630 763 200 s before J2000. GLONASS time is
//! converted to UTC and then to GPS time with the leap seconds in force at the
//! observation. The civil label is split from the milliseconds with Euclidean
//! quotient and remainder, so an instant before a whole second keeps the
//! label of that second's start.

use std::collections::BTreeMap;
use std::fmt;

use sidereon::ephemeris::BroadcastEphemeris;
use sidereon::rinex::observations::ObsEpochTime;
use sidereon::rtcm;
use sidereon::GnssSystem;
use sidereon_core::astro::time::{
    civil_from_j2000_seconds, gps_utc_offset_s, j2000_seconds, GnssWeekTow, TimeScale,
};
use sidereon_core::constants::{
    BDS_EPOCH_MINUS_GPS_EPOCH_S, GPST_MINUS_BDT_S, GPS_EPOCH_TO_J2000_S,
};

const WEEK_MS: i64 = 604_800_000;
const DAY_MS: i64 = 86_400_000;
/// J2000, 2000-01-01 12:00:00, in milliseconds after 1980-01-06 00:00:00 on the
/// same scale. The GPS, UTC and Moscow-time counts here all start at that label.
const GPS_EPOCH_TO_J2000_MS: i64 = GPS_EPOCH_TO_J2000_S as i64 * 1_000;
/// The BeiDou epoch, 2006-01-01 00:00:00 BeiDou time, in GPS milliseconds:
/// GPS week 1356 plus GPS minus BeiDou time, 14 s.
const BDT_EPOCH_GPS_MS: i64 =
    BDS_EPOCH_MINUS_GPS_EPOCH_S as i64 * 1_000 + GPST_MINUS_BDT_S as i64 * 1_000;
/// Moscow time minus UTC.
const GLONASS_MINUS_UTC_MS: i64 = 3 * 3_600_000;
const GLONASS_DAY_SHIFT: u32 = 27;
const GLONASS_MS_MASK: u32 = (1 << GLONASS_DAY_SHIFT) - 1;
const GLONASS_DAY_UNKNOWN: u32 = 7;
/// Largest magnitude of a navigation reference time, milliseconds after the
/// GPS epoch: about 12 700 years, beyond every civil year a label can carry.
const MAX_REFERENCE_MS: i64 = 400_000_000_000_000;

/// An MSM epoch placed on GPS time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MsmEpoch {
    gps_ms: i64,
    civil: ObsEpochTime,
}

impl MsmEpoch {
    /// The epoch `gps_ms` milliseconds after the GPS epoch, or `None` when its
    /// label falls outside the civil years 0 to 9999.
    fn from_gps_ms(gps_ms: i64) -> Option<Self> {
        let j2000_ms = gps_ms.checked_sub(GPS_EPOCH_TO_J2000_MS)?;
        let (year, month, day, hour, minute, second) =
            civil_from_j2000_seconds(j2000_ms.div_euclid(1_000));
        if !(0..=9999).contains(&year) {
            return None;
        }
        let second_ms = second * 1_000 + j2000_ms.rem_euclid(1_000);
        Some(Self {
            gps_ms,
            civil: ObsEpochTime {
                year: i32::try_from(year).ok()?,
                month: u8::try_from(month).ok()?,
                day: u8::try_from(day).ok()?,
                hour: u8::try_from(hour).ok()?,
                minute: u8::try_from(minute).ok()?,
                // The nearest double to the decimal label, as a RINEX epoch
                // line is read.
                second: second_ms as f64 / 1_000.0,
            },
        })
    }

    /// The GPS week.
    #[cfg(test)]
    pub(crate) fn gps_week(&self) -> i64 {
        self.gps_ms.div_euclid(WEEK_MS)
    }

    /// Seconds of the GPS week: its milliseconds times 0.001, as RTKLIB scales
    /// an MSM time of week.
    #[cfg(test)]
    pub(crate) fn gps_tow_s(&self) -> f64 {
        self.gps_ms.rem_euclid(WEEK_MS) as f64 * 0.001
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
    /// The navigation file holds no record of the system to place its first
    /// epoch near.
    NoNavigationEpoch(GnssSystem),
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
                write!(f, "no {system} navigation record to place {system} epochs")
            }
            Self::FieldOutOfRange { system, field } => {
                write!(f, "{system} epoch field {field} states no time")
            }
            Self::OutsideCivilYears(system) => {
                write!(f, "{system} epoch outside the civil years 0 to 9999")
            }
        }
    }
}

/// Places the MSM epoch fields of a stream, system by system.
#[derive(Debug)]
pub(crate) struct RtcmEpochMapper {
    /// The time each system's first epoch is placed near: GPS milliseconds,
    /// Moscow-time milliseconds for GLONASS.
    references: BTreeMap<GnssSystem, i64>,
    /// Each system's previous field and its placement on the same scale.
    previous: BTreeMap<GnssSystem, (u32, i64)>,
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
        for record in source.glonass_records() {
            if let Some(utc_ms) = j2000_s_to_ms(record.toe_utc_j2000_s) {
                epochs
                    .entry(GnssSystem::Glonass)
                    .or_default()
                    .push(utc_ms + GLONASS_MINUS_UTC_MS);
            }
        }
        let references = epochs
            .into_iter()
            .map(|(system, mut times)| {
                times.sort_unstable();
                (system, times[(times.len() - 1) / 2])
            })
            .collect();
        Self::with_references(references)
    }

    fn with_references(references: BTreeMap<GnssSystem, i64>) -> Self {
        Self {
            references,
            previous: BTreeMap::new(),
            unplaced: 0,
            last_unplaced: None,
        }
    }

    /// A mapper whose first epochs are placed near `gps_ms` GPS milliseconds
    /// for every system but GLONASS and near `utc_ms` UTC milliseconds for
    /// GLONASS.
    #[cfg(test)]
    pub(crate) fn near(gps_ms: i64, utc_ms: i64) -> Self {
        let references = [
            GnssSystem::Gps,
            GnssSystem::Galileo,
            GnssSystem::BeiDou,
            GnssSystem::Qzss,
            GnssSystem::Navic,
            GnssSystem::Sbas,
        ]
        .into_iter()
        .map(|system| (system, gps_ms))
        .chain([(GnssSystem::Glonass, utc_ms + GLONASS_MINUS_UTC_MS)])
        .collect();
        Self::with_references(references)
    }

    /// Place one MSM epoch field of `system`.
    pub(crate) fn place(&mut self, system: GnssSystem, field: u32) -> Result<MsmEpoch, EpochError> {
        let out_of_range = EpochError::FieldOutOfRange { system, field };
        if system == GnssSystem::Glonass {
            if i64::from(field & GLONASS_MS_MASK) >= DAY_MS {
                return Err(out_of_range);
            }
        } else if i64::from(field) >= WEEK_MS {
            return Err(out_of_range);
        }

        let placed = match self.previous.get(&system) {
            Some(&(previous_field, previous_ms)) => {
                previous_ms + signed_elapsed_ms(system, previous_field, field)
            }
            None => {
                let reference = *self
                    .references
                    .get(&system)
                    .ok_or(EpochError::NoNavigationEpoch(system))?;
                place_near(system, field, reference)
            }
        };
        let gps_ms = if system == GnssSystem::Glonass {
            let utc_ms = placed - GLONASS_MINUS_UTC_MS;
            utc_ms + gps_minus_utc_ms(utc_ms).ok_or(EpochError::OutsideCivilYears(system))?
        } else {
            placed
        };
        let epoch = MsmEpoch::from_gps_ms(gps_ms).ok_or(EpochError::OutsideCivilYears(system))?;
        self.previous.insert(system, (field, placed));
        Ok(epoch)
    }

    /// [`Self::place`] as the epoch callback of RTCM MSM assembly: the receive
    /// time in seconds from J2000 and the civil label, or `None` with the
    /// refusal counted and kept.
    pub(crate) fn map_epoch(
        &mut self,
        system: GnssSystem,
        field: u32,
    ) -> Option<(f64, ObsEpochTime)> {
        match self.place(system, field) {
            Ok(epoch) => Some((epoch.j2000_s(), epoch.civil())),
            Err(error) => {
                self.unplaced = self.unplaced.saturating_add(1);
                self.last_unplaced = Some(error);
                None
            }
        }
    }

    /// The epochs [`Self::map_epoch`] did not place.
    pub(crate) fn unplaced(&self) -> usize {
        self.unplaced
    }

    /// Why the latest epoch [`Self::map_epoch`] did not place was refused.
    pub(crate) fn last_unplaced(&self) -> Option<EpochError> {
        self.last_unplaced
    }
}

/// The field placed nearest `reference`, on the scale of the field: GPS
/// milliseconds, BeiDou milliseconds moved to GPS, Moscow-time milliseconds
/// for GLONASS.
fn place_near(system: GnssSystem, field: u32, reference: i64) -> i64 {
    match system {
        GnssSystem::Glonass => {
            let day = field >> GLONASS_DAY_SHIFT;
            let ms_of_day = i64::from(field & GLONASS_MS_MASK);
            if day == GLONASS_DAY_UNKNOWN {
                nearest(reference, ms_of_day, DAY_MS)
            } else {
                nearest(reference, i64::from(day) * DAY_MS + ms_of_day, WEEK_MS)
            }
        }
        GnssSystem::BeiDou => {
            nearest(reference - BDT_EPOCH_GPS_MS, i64::from(field), WEEK_MS) + BDT_EPOCH_GPS_MS
        }
        _ => nearest(reference, i64::from(field), WEEK_MS),
    }
}

/// The time `offset` into a period of `period` milliseconds that lies within
/// half a period of `reference`, as RTKLIB `adjweek` moves a time of week.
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

/// The interval from the `previous` field to `field`: the forward elapsed time
/// [`rtcm::msm_epoch_dt_ms`] gives, modulo a week, or a day where a GLONASS
/// day is unknown, taken back by that period when it exceeds half of it.
fn signed_elapsed_ms(system: GnssSystem, previous: u32, field: u32) -> i64 {
    let unknown_day = system == GnssSystem::Glonass
        && (previous >> GLONASS_DAY_SHIFT == GLONASS_DAY_UNKNOWN
            || field >> GLONASS_DAY_SHIFT == GLONASS_DAY_UNKNOWN);
    let period = if unknown_day { DAY_MS } else { WEEK_MS };
    // Below the period, which fits an i64.
    let forward = rtcm::msm_epoch_dt_ms(system, previous, field) as i64;
    if forward > period / 2 {
        forward - period
    } else {
        forward
    }
}

/// GPS minus UTC in milliseconds at `utc_ms` UTC milliseconds, from the leap
/// second table at that UTC instant, as RTKLIB `utc2gpst` takes it.
fn gps_minus_utc_ms(utc_ms: i64) -> Option<i64> {
    let utc_j2000_s = (utc_ms - GPS_EPOCH_TO_J2000_MS) as f64 / 1_000.0;
    let offset_s = gps_utc_offset_s(2_451_545.0 + utc_j2000_s / 86_400.0);
    offset_s
        .is_finite()
        .then(|| (offset_s * 1_000.0).round() as i64)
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

    /// A GPS week and time of week as milliseconds after the GPS epoch.
    fn week_tow_ms(week: &Value, tow: &Value) -> i64 {
        let tow_s = f64::from_bits(bits(tow));
        week.as_i64().expect("week") * WEEK_MS + (tow_s * 1_000.0).round() as i64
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
    /// 1999-12-26, at 6 days 43 199.75 s. Every value here is exact in binary.
    #[test]
    fn pins_gps_epoch_zero_and_a_quarter_second_before_j2000() {
        let mut mapper = RtcmEpochMapper::near(0, 0);
        let zero = mapper.place(GnssSystem::Gps, 0).expect("epoch zero");
        assert_eq!(zero.gps_week(), 0);
        assert_eq!(zero.gps_tow_s().to_bits(), 0.0_f64.to_bits());
        assert_eq!(zero.j2000_s().to_bits(), (-630_763_200.0_f64).to_bits());
        assert_eq!(civil(&zero), (1980, 1, 6, 0, 0, 0.0_f64.to_bits()));
        assert_eq!(gps_second_of_day(&zero).to_bits(), 0.0_f64.to_bits());

        let mut mapper = RtcmEpochMapper::near(GPS_EPOCH_TO_J2000_MS, 0);
        let before = mapper
            .place(GnssSystem::Gps, 561_599_750)
            .expect("before J2000");
        assert_eq!(before.gps_week(), 1042);
        assert_eq!(before.gps_tow_s().to_bits(), 561_599.75_f64.to_bits());
        assert_eq!(before.j2000_s().to_bits(), (-0.25_f64).to_bits());
        assert_eq!(civil(&before), (2000, 1, 1, 11, 59, 59.75_f64.to_bits()));
        assert_eq!(
            gps_second_of_day(&before).to_bits(),
            43_199.75_f64.to_bits()
        );
    }

    /// Every case of `msm_epochs.rtklib.jsonl`: RTKLIB's receiver time set
    /// to the case's GPS week and time of week, then its frames decoded in
    /// order. The mapper starts from the same time, GPS for every system but
    /// GLONASS and RTKLIB's UTC of it (`gpst2utc`) for GLONASS, and places each
    /// frame's field in the week and at the time of week RTKLIB's `time2gpst`
    /// gives, bit for bit.
    #[test]
    fn places_epochs_where_rtklib_places_them() {
        let records = records("rtcm/msm_epochs.rtklib.jsonl");
        let mut placed = BTreeMap::<String, Vec<MsmEpoch>>::new();
        let mut mapper = None;
        let mut case = String::new();
        for record in &records {
            let name = record["case"].as_str().expect("case");
            if name != case {
                case = name.to_string();
                mapper = Some(RtcmEpochMapper::near(
                    week_tow_ms(&record["init"][0], &record["init"][1]),
                    week_tow_ms(&record["init_utc"][0], &record["init_utc"][1]),
                ));
            }
            let message = msm(&bytes_from_hex(record["frame"].as_str().expect("frame")));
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
            assert_eq!(Some(epoch.gps_week()), record["week"].as_i64(), "{name}");
            assert_eq!(epoch.gps_tow_s().to_bits(), bits(&record["tow"]), "{name}");
            placed.entry(case.clone()).or_default().push(epoch);
        }
        assert_eq!(placed.len(), 11);

        // Week 1710 began 2012-10-14; GPS second 2 of it.
        let next = placed["gps_next_week"][0];
        assert_eq!(civil(&next), (2012, 10, 14, 0, 0, 2.0_f64.to_bits()));
        assert_eq!(gps_second_of_day(&next).to_bits(), 2.0_f64.to_bits());

        // Week 2214 began 2022-06-12, 708 264 000 s after J2000; 1800.123 s
        // into it the instant is 708 265 800.123 s after J2000. Each value is
        // the double nearest its decimal.
        let fraction = placed["gps_fraction"][0];
        assert_eq!(civil(&fraction), (2022, 6, 12, 0, 30, 0.123_f64.to_bits()));
        assert_eq!(fraction.j2000_s().to_bits(), 708_265_800.123_f64.to_bits());
        assert_eq!(
            gps_second_of_day(&fraction).to_bits(),
            1_800.123_f64.to_bits()
        );

        // BeiDou 14 s and 1356 weeks behind GPS: the same instants.
        for case in ["beidou_gps_same_instant", "beidou_gps_same_fraction"] {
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
    }

    /// The 1074 and 1084 at lines 4 and 8 of the RTKLIB record of
    /// `rtklib_encoded_msm1_to_msm4.rtcm3`, decoded from GPS week 1710,
    /// 138 s (`generate.sh`, GMSD7), 122 s UTC with GPS - UTC 16 s: station
    /// 611 at week 1709, 604 784 s, R13 in the 1084 with its C1C pseudorange.
    #[test]
    fn msm4_examples_place_at_week_1709() {
        let stream = std::fs::read(fixture("rtcm/families/rtklib_encoded_msm1_to_msm4.rtcm3"))
            .expect("stream");
        let records = records("rtcm/families/rtklib_encoded_msm1_to_msm4.rtcm3.rtklib.jsonl");
        let mut mapper = RtcmEpochMapper::near(1710 * WEEK_MS + 138_000, 1710 * WEEK_MS + 122_000);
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
            assert_eq!(epoch.gps_week(), 1709);
            assert_eq!(epoch.gps_tow_s().to_bits(), 0x4122_74e0_0000_0000);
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
        let mut mapper = RtcmEpochMapper::near(1710 * WEEK_MS + 138_000, 1710 * WEEK_MS + 122_000);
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
    /// it. The first GPS epoch is placed near that `toe`, where RTKLIB places
    /// it from GPS week 2214, 0 s (case `gps_fraction`), not in week 2213.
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

        let rtklib = records("rtcm/msm_epochs.rtklib.jsonl")
            .into_iter()
            .find(|record| record["case"] == "gps_fraction")
            .expect("gps_fraction");
        let mut mapper = RtcmEpochMapper::new(&nav);
        let epoch = mapper.place(GnssSystem::Gps, 1_800_123).expect("placed");
        assert_eq!(Some(epoch.gps_week()), rtklib["week"].as_i64());
        assert_eq!(epoch.gps_tow_s().to_bits(), bits(&rtklib["tow"]));
        assert_eq!(
            mapper.place(GnssSystem::Glonass, 0),
            Err(EpochError::NoNavigationEpoch(GnssSystem::Glonass))
        );
    }

    /// A GLONASS-only navigation file places GLONASS epochs from its own
    /// records' UTC reference epochs and places no GPS epoch. 2020-06-25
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
        assert_eq!(epoch.gps_week(), 2111);
        assert_eq!(epoch.gps_tow_s().to_bits(), 345_600.0_f64.to_bits());
        assert_eq!(civil(&epoch), (2020, 6, 25, 0, 0, 0.0_f64.to_bits()));
        assert_eq!(
            mapper.place(GnssSystem::Gps, 345_600_000),
            Err(EpochError::NoNavigationEpoch(GnssSystem::Gps))
        );
    }

    /// A field that states no time and a system with no navigation record are
    /// refused, counted and named; the system's next epoch is still placed.
    #[test]
    fn refused_fields_are_counted_and_named() {
        let mut mapper = RtcmEpochMapper::with_references(BTreeMap::from([(
            GnssSystem::Glonass,
            2111 * WEEK_MS,
        )]));
        assert_eq!(mapper.map_epoch(GnssSystem::Gps, 0), None);
        assert_eq!(
            mapper.last_unplaced(),
            Some(EpochError::NoNavigationEpoch(GnssSystem::Gps))
        );
        assert_eq!(
            mapper.last_unplaced().expect("refusal").to_string(),
            "no GPS navigation record to place GPS epochs"
        );
        assert_eq!(mapper.map_epoch(GnssSystem::Glonass, 86_400_000), None);
        assert_eq!(
            mapper.last_unplaced(),
            Some(EpochError::FieldOutOfRange {
                system: GnssSystem::Glonass,
                field: 86_400_000
            })
        );
        assert!(mapper.map_epoch(GnssSystem::Glonass, 86_399_999).is_some());
        assert_eq!(mapper.unplaced(), 2);

        let mut mapper = RtcmEpochMapper::near(0, 0);
        assert_eq!(
            mapper.place(GnssSystem::BeiDou, 604_800_000),
            Err(EpochError::FieldOutOfRange {
                system: GnssSystem::BeiDou,
                field: 604_800_000
            })
        );
    }

    /// A field a millisecond before the previous one follows it by -1 ms, the
    /// nearer of the two intervals the forward week difference allows.
    #[test]
    fn a_field_before_the_previous_one_steps_back() {
        let mut mapper = RtcmEpochMapper::near(2214 * WEEK_MS, 0);
        let first = mapper.place(GnssSystem::Gps, 1_000).expect("first");
        let back = mapper.place(GnssSystem::Gps, 999).expect("back");
        assert_eq!(back.gps_ms, first.gps_ms - 1);
        let glonass_first = mapper
            .place(GnssSystem::Glonass, (7 << GLONASS_DAY_SHIFT) | 1_000)
            .expect("first");
        let glonass_back = mapper
            .place(GnssSystem::Glonass, (7 << GLONASS_DAY_SHIFT) | 999)
            .expect("back");
        assert_eq!(glonass_back.gps_ms, glonass_first.gps_ms - 1);
    }
}
