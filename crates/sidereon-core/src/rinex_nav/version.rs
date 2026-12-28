//! What the versions of the format state differently.
//!
//! RINEX 4.02 has messages, message subtypes and a flag word that 4.00 and 4.01 do not
//! have. The message frame time counts from the start of the day in RINEX 2 for GLONASS
//! and up to 2.10 for SBAS, and from the start of the week elsewhere. The reader takes a
//! value of another version as it is stated and lists it as a departure; the writer
//! converts it where the record says how, and refuses it otherwise.

use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_WEEK};
use crate::constants::GPS_EPOCH_TO_J2000_S;
use crate::id::GnssSystem;

use super::body::{decode_block, is_v4_frame_marker, v4_subtype, NavEntry, NavItem};
use super::frames::{IonosphereFrame, IonosphereModel, QZSS_JAPAN_AREA, QZSS_WIDE_AREA};
use super::{
    is_unknown_transmission_time_s, parse_v4_marker, NavParseError, NavVersion, SbasRecord,
};

/// The version that brought the NavIC L1 and the GLONASS CDMA messages, the message
/// subtypes and the flags of CNAV and CNAV-2.
pub(super) const RINEX_4_02: NavVersion = NavVersion::new(4, 2);

// The field a departure of this module names.
const LATER_MESSAGE: &str = "message of RINEX 4.02";
const LATER_SUBTYPE: &str = "message subtype of RINEX 4.02";
const LATER_FLAGS: &str = "flag word of RINEX 4.02";
const EARLIER_REGION_CODE: &str = "region code of RINEX 4.01";
const TIME_OF_DAY: &str = "message frame time beyond the day";
const TIME_IN_DAY: &str = "message frame time of the day";

const HALF_DAY_S: f64 = SECONDS_PER_DAY / 2.0;

/// Where the ninth value of a Klobuchar frame, the region code, is among its values.
const REGION_CODE: usize = 8;

/// Whether `error` says that a block states what another version of the format has. The
/// strict readers read through it.
pub(super) fn is_of_another_version(error: &NavParseError) -> bool {
    matches!(
        error,
        NavParseError::BadField {
            field: LATER_MESSAGE
                | LATER_SUBTYPE
                | LATER_FLAGS
                | EARLIER_REGION_CODE
                | TIME_OF_DAY
                | TIME_IN_DAY,
            ..
        }
    )
}

/// What a block of a file of `version` states that another version has: `first_line` is
/// its first line and `item` what it reads as.
pub(super) fn departures(
    first_line: &str,
    item: &NavItem,
    satellite: &str,
    version: NavVersion,
) -> Vec<NavParseError> {
    let mut fields = Vec::new();
    if version.major >= 4 && version < RINEX_4_02 {
        if let Some((_, _, token)) = parse_v4_marker(first_line) {
            if message_reason(token).is_some() {
                fields.push(LATER_MESSAGE);
            } else if matches!(v4_subtype(first_line, token), "WIDE" | "JAPN") {
                fields.push(LATER_SUBTYPE);
            }
        }
    }
    match item {
        NavItem::Ephemeris(record)
            if version < RINEX_4_02 && record.cnav.is_some_and(|cnav| cnav.flags.is_some()) =>
        {
            fields.push(LATER_FLAGS);
        }
        NavItem::Glonass(record) => {
            if !is_time_of(
                FrameTime::of(GnssSystem::Glonass, version),
                record.message_frame_time_s,
            ) {
                fields.push(TIME_OF_DAY);
            }
        }
        NavItem::Sbas(record) => {
            if !is_time_of(
                FrameTime::of(GnssSystem::Sbas, version),
                record.message_frame_time_s,
            ) {
                fields.push(TIME_OF_DAY);
            } else if version.major == 2 && is_a_day_time_in_the_week(record, version) {
                fields.push(TIME_IN_DAY);
            }
        }
        NavItem::Ionosphere(frame)
            if version >= RINEX_4_02
                && !frame.is_navic_l1()
                && matches!(frame.model, IonosphereModel::Klobuchar { .. })
                && frame.values.get(REGION_CODE).copied().flatten().is_some() =>
        {
            fields.push(EARLIER_REGION_CODE);
        }
        _ => {}
    }
    fields
        .into_iter()
        .map(|field| NavParseError::BadField {
            satellite: satellite.to_string(),
            field,
        })
        .collect()
}

/// Why a block with this departure cannot be written. `first_line` is the first line of
/// the block. `None` for a departure of another kind.
pub(super) fn refusal(error: &NavParseError, first_line: &str) -> Option<&'static str> {
    let NavParseError::BadField { field, .. } = error else {
        return None;
    };
    match *field {
        LATER_MESSAGE => {
            parse_v4_marker(first_line).and_then(|(_, _, token)| message_reason(token))
        }
        LATER_SUBTYPE => Some("the frame marker states a subtype WIDE or JAPN, new in RINEX 4.02"),
        LATER_FLAGS => {
            Some("cnav.flags is stated, and the record has a place for it from RINEX 4.02 on")
        }
        EARLIER_REGION_CODE => Some(NO_REGION_CODE),
        TIME_OF_DAY => Some(NOT_IN_THE_DAY),
        _ => None,
    }
}

/// The frame a message token of RINEX 4.02 names, as the reason why an earlier version
/// cannot have it.
fn message_reason(token: &str) -> Option<&'static str> {
    Some(match token {
        "L1NV" => "a frame of the NavIC message L1NV needs RINEX 4.02",
        "L1OC" => "a frame of the GLONASS message L1OC needs RINEX 4.02",
        "L3OC" => "a frame of the GLONASS message L3OC needs RINEX 4.02",
        "LXOC" => "a frame of the GLONASS message LXOC needs RINEX 4.02",
        _ => return None,
    })
}

const NO_REGION_CODE: &str = "model.region_code or the ninth of values states an area, which a \
     blank does too in a QZSS frame up to RINEX 4.01, and RINEX 4.02 has it as the subtype of a \
     QZSS CNVX frame only, for the codes 0 and 1";
const AREA_NOT_STATED: &str = "model.region_code of a QZSS frame of RINEX 4.02 is None, which \
     states no area, and a blank is the wide area up to RINEX 4.01; set it to 0 or 1";
const NO_REGIONS: &str = "model.region_code or the ninth of values is stated, and a region code \
     other than 0 is for QZSS only";
const NOT_IN_THE_DAY: &str = "message_frame_time_s is a second of the day in the version of the \
     file, and the value is not a time within half a day of the epoch";
const DAY_NOT_KNOWN: &str = "message_frame_time_s is a second of the week in the version of the \
     file, and the value is a time of the day half a day from the epoch, which two days have";

/// `entry` as a file of `version` states it: `None` where nothing is stated differently.
/// `read_version` is the version of the file the header was read from.
///
/// # Errors
///
/// The reason why the version cannot state it, which names the field.
pub(super) fn item_for(
    entry: &NavEntry,
    version: NavVersion,
    read_version: Option<NavVersion>,
) -> Result<Option<NavItem>, &'static str> {
    match &entry.item {
        NavItem::Glonass(record) => {
            let stated = frame_time_for(
                entry,
                GnssSystem::Glonass,
                record.message_frame_time_s,
                record.toe_utc_j2000_s,
                version,
                read_version,
            )?;
            Ok(stated.map(|time| {
                let mut record = *record;
                record.message_frame_time_s = Some(time);
                NavItem::Glonass(record)
            }))
        }
        NavItem::Sbas(record) => {
            let stated = frame_time_for(
                entry,
                GnssSystem::Sbas,
                record.message_frame_time_s,
                record.t0_j2000_s(),
                version,
                read_version,
            )?;
            Ok(stated.map(|time| {
                let mut record = *record;
                record.message_frame_time_s = Some(time);
                NavItem::Sbas(record)
            }))
        }
        NavItem::Ionosphere(frame) => {
            Ok(ionosphere_for(frame, version, read_version)?.map(NavItem::Ionosphere))
        }
        _ => Ok(None),
    }
}

/// A Klobuchar frame with its region where `version` states it: as the ninth value up to
/// RINEX 4.01, and as the subtype of a QZSS `CNVX` frame from 4.02 on. A QZSS frame without
/// a code means the wide area in the first and no area in the second: one read from a
/// file of `read_version` keeps that meaning, a new one has that of `version`.
fn ionosphere_for(
    frame: &IonosphereFrame,
    version: NavVersion,
    read_version: Option<NavVersion>,
) -> Result<Option<IonosphereFrame>, &'static str> {
    let IonosphereModel::Klobuchar {
        coefficients,
        region_code,
    } = frame.model
    else {
        return Ok(None);
    };
    let ninth = frame.values.get(REGION_CODE).copied().flatten();
    if version.major < 4
        || frame.is_navic_l1()
        || frame.values.len() > REGION_CODE + 1
        || (region_code.is_some() && ninth.is_some() && region_code != ninth)
    {
        return Ok(None);
    }
    let code = ninth.or(region_code);
    let mut stated = frame.clone();
    let is_qzss = frame.satellite_id.system == GnssSystem::Qzss;
    // Files of 4.00 and 4.01 state 0 for the other systems, which says nothing.
    if !is_qzss && code.is_some_and(|code| code != QZSS_WIDE_AREA) {
        return Err(NO_REGIONS);
    }
    let blank_was_wide = read_version.map(|read| read < RINEX_4_02);
    let region_code = if version < RINEX_4_02 {
        if is_qzss && code.is_none() && blank_was_wide == Some(false) {
            return Err(AREA_NOT_STATED);
        }
        // Another code that the values do not state contradicts them.
        if ninth.is_none() && is_qzss && matches!(code, Some(QZSS_WIDE_AREA | QZSS_JAPAN_AREA)) {
            stated.values.resize(REGION_CODE, None);
            stated.values.push(code);
        }
        region_code
    } else {
        stated.values.truncate(REGION_CODE);
        let has_a_subtype = frame.has_a_region_subtype();
        let wide = (is_qzss && blank_was_wide == Some(true)).then_some(QZSS_WIDE_AREA);
        match code.or(wide) {
            None => None,
            Some(QZSS_WIDE_AREA) if !is_qzss => None,
            Some(area @ (QZSS_WIDE_AREA | QZSS_JAPAN_AREA)) if has_a_subtype => Some(area),
            Some(_) => return Err(NO_REGION_CODE),
        }
    };
    stated.model = IonosphereModel::Klobuchar {
        coefficients,
        region_code,
    };
    Ok((stated != *frame).then_some(stated))
}

/// Whether a record of RINEX 2.11 or later states a frame time that is far from its epoch
/// as a second of the week, and has the size of a second of the day.
fn is_a_day_time_in_the_week(record: &SbasRecord, version: NavVersion) -> bool {
    FrameTime::of(GnssSystem::Sbas, version) == FrameTime::Week
        && record.message_frame_time_s.is_some_and(|time| {
            is_time_of(FrameTime::Day, Some(time))
                && !is_a_time_of_the_week(time, record.t0_j2000_s())
        })
}

/// `record` of a file of `version` with its frame time as a second of the week of the
/// epoch. A number that is no second of the day is one of the week in RINEX 2.10 too:
/// files of that version have been written in both ways.
pub(super) fn with_week_time(mut record: SbasRecord, version: NavVersion) -> SbasRecord {
    let unit = FrameTime::of(GnssSystem::Sbas, version);
    let time = record
        .message_frame_time_s
        .filter(|time| unit == FrameTime::Day && is_time_of(unit, Some(*time)));
    if let Some(time) = time {
        let epoch_of_week = second_of_week(record.t0_j2000_s());
        let from_epoch = nearest(time - epoch_of_week, SECONDS_PER_DAY);
        record.message_frame_time_s = Some(epoch_of_week + from_epoch);
    }
    record
}

fn second_of_week(j2000_s: f64) -> f64 {
    (j2000_s + GPS_EPOCH_TO_J2000_S).rem_euclid(SECONDS_PER_WEEK)
}

/// Whether `time`, a second of the week, is within half a day of the epoch.
fn is_a_time_of_the_week(time: f64, epoch_j2000_s: f64) -> bool {
    nearest(time - second_of_week(epoch_j2000_s), SECONDS_PER_WEEK).abs() < HALF_DAY_S
}

/// What the message frame time of a record counts from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FrameTime {
    Day,
    Week,
}

impl FrameTime {
    fn of(system: GnssSystem, version: NavVersion) -> Self {
        if version.major == 2 && (system == GnssSystem::Glonass || version.minor <= 10) {
            Self::Day
        } else {
            Self::Week
        }
    }
}

/// Whether a stated time can be one of `unit`: a second of the day is from 0 to 86400.
fn is_time_of(unit: FrameTime, time: Option<f64>) -> bool {
    unit == FrameTime::Week || time.is_none_or(|time| (0.0..SECONDS_PER_DAY).contains(&time))
}

/// The message frame time of a record in the unit of `version`, or `None` where the
/// number stays. `epoch_j2000_s` is the reference epoch of the record, in the time scale
/// of the frame time.
///
/// A record does not say what its frame time counts from. A number of a day or more
/// counts from the start of the week. A smaller one that would then be half a day or more
/// from the epoch counts from the start of the day, unless the lines of the entry state
/// it as a second of the week.
fn frame_time_for(
    entry: &NavEntry,
    system: GnssSystem,
    time: Option<f64>,
    epoch_j2000_s: f64,
    version: NavVersion,
    read_version: Option<NavVersion>,
) -> Result<Option<f64>, &'static str> {
    // A number that no column can state is refused with the field when it is written.
    let Some(time) = time.filter(|time| time.is_finite() && epoch_j2000_s.is_finite()) else {
        return Ok(None);
    };
    let unit = FrameTime::of(system, version);
    let within_a_day = is_time_of(FrameTime::Day, Some(time));
    if within_a_day == (unit == FrameTime::Day) {
        return Ok(None);
    }
    let epoch_of_week = second_of_week(epoch_j2000_s);
    let is_a_time_of_the_week = is_a_time_of_the_week(time, epoch_j2000_s);
    if unit == FrameTime::Day {
        return if is_a_time_of_the_week && !is_unknown_transmission_time_s(time) {
            Ok(Some(time.rem_euclid(SECONDS_PER_DAY)))
        } else {
            Err(NOT_IN_THE_DAY)
        };
    }
    if is_a_time_of_the_week || states_a_week_time(entry, system, time, read_version) {
        return Ok(None);
    }
    let from_epoch = nearest(time - epoch_of_week, SECONDS_PER_DAY);
    if from_epoch.abs() >= HALF_DAY_S {
        return Err(DAY_NOT_KNOWN);
    }
    // The day the time is in, counted from the start of the week of the epoch.
    let day = ((epoch_of_week + from_epoch - time) / SECONDS_PER_DAY).round();
    let day = match system {
        // An SBAS time refers to the week of the epoch, and may lie outside it.
        GnssSystem::Sbas => day,
        _ => day.rem_euclid(SECONDS_PER_WEEK / SECONDS_PER_DAY),
    };
    Ok(Some(time + day * SECONDS_PER_DAY).filter(|stated| *stated != time))
}

/// `difference` less the whole periods that bring it next to zero.
fn nearest(difference: f64, period: f64) -> f64 {
    let half = period / 2.0;
    (difference + half).rem_euclid(period) - half
}

/// Whether the lines the entry was read from state `time` as a second of the week.
fn states_a_week_time(
    entry: &NavEntry,
    system: GnssSystem,
    time: f64,
    read_version: Option<NavVersion>,
) -> bool {
    let lines: Vec<&str> = entry
        .text
        .iter()
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect();
    let Some(first) = lines.first() else {
        return false;
    };
    let version = if is_v4_frame_marker(first) {
        RINEX_4_02
    } else if first.starts_with(|first: char| first.is_ascii_alphabetic()) {
        NavVersion::new(3, 4)
    } else {
        match read_version.filter(|version| version.major == 2) {
            Some(version) => version,
            None => return false,
        }
    };
    if FrameTime::of(system, version) != FrameTime::Week {
        return false;
    }
    let file_type = if system == GnssSystem::Sbas { 'H' } else { 'G' };
    let decoded = decode_block(&lines, version, file_type);
    // An entry read from a file of this version has the departure its lines have in it.
    // Lines that lack it are of a file whose times count from the start of the day.
    let is_of_another_file = decoded.departures.iter().any(|departure| {
        matches!(
            departure,
            NavParseError::BadField {
                field: TIME_IN_DAY,
                ..
            }
        ) && !entry.departures.contains(departure)
    });
    if is_of_another_file {
        return false;
    }
    let stated = match decoded.item {
        NavItem::Glonass(record) => record.message_frame_time_s,
        NavItem::Sbas(record) => record.message_frame_time_s,
        _ => None,
    };
    stated == Some(time)
}
