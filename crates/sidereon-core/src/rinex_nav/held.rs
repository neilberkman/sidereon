//! Whether written text states what a header or an entry holds.
//!
//! The writer reads its own lines with the reader of the file's version and compares
//! the result with the value held, field by field. A field without a place in that
//! version reads back absent, and a value its column cannot state reads back changed;
//! both are refused with a reason that names the field. Numbers may differ by the
//! rounding of their column. Epochs, weeks, issues, fit intervals and channels must read
//! back as they are.
//!
//! An absent value states nothing, so one that the reader fills in is no difference.

use crate::astro::constants::time::SECONDS_PER_WEEK;
use crate::astro::time::model::GnssWeekTow;
use crate::constants::KM_TO_M;

use super::body::NavItem;
use super::frames::{
    EarthOrientation, IonosphereFrame, IonosphereModel, NavicNequick, SystemTimeOffset,
};
use super::header::{self, HeaderIonoRow, NavHeader, TimeSystemCorrection};
use super::write::d19_12_representable;
use super::{
    BroadcastGroupDelays, BroadcastRecord, CnavParameters, GlonassRecord, IonoCorrections,
    KlobucharAlphaBeta, NavParseError, SbasRecord, StatedNavFields,
};

type Refusal = Result<(), &'static str>;

/// The rounding of a number with this many digits after the first, relative to it.
const D19_12: f64 = 1.0e-12;
const D17_10: f64 = 1.0e-10;
const D16_9: f64 = 1.0e-9;
const D12_4: f64 = 1.0e-4;

/// The rounding of a second of the week in a `D19.12` column.
const SECOND_OF_WEEK_ROUNDING_S: f64 = 1.0e-7;

macro_rules! no_place {
    ($field:literal) => {
        Err(concat!(
            $field,
            " is stated, and the record has no place for it in the version of the file"
        ))
    };
}

macro_rules! changed {
    ($field:literal) => {
        Err(concat!(
            $field,
            " does not read back as it is from a record of the version of the file"
        ))
    };
}

/// A number every record states. Without a record that reads back, whether its column
/// can state it.
macro_rules! number {
    ($field:literal, $held:expr, $read:expr) => {
        let read: Option<f64> = $read;
        let held: f64 = $held;
        if !d19_12_representable(held) || read.is_some_and(|read| !rounds_to(held, read, D19_12)) {
            return changed!($field);
        }
    };
}

/// A number a record may leave blank. The outer `Option` of `$read` is the record.
macro_rules! optional_number {
    ($field:literal, $held:expr, $read:expr) => {
        optional_number!($field, $held, $read, D19_12)
    };
    ($field:literal, $held:expr, $read:expr, $digits:expr) => {
        let read: Option<Option<f64>> = $read;
        if let Some(held) = $held {
            match read {
                _ if !d19_12_representable(held) => return changed!($field),
                Some(None) => return no_place!($field),
                Some(Some(read)) if !rounds_to(held, read, $digits) => return changed!($field),
                _ => {}
            }
        }
    };
}

/// A value that must read back as it is.
macro_rules! exact {
    ($field:literal, $held:expr, $read:expr) => {
        if $read.is_some_and(|read| read != $held) {
            return changed!($field);
        }
    };
}

/// A value that must read back as it is, if there is one.
macro_rules! optional_exact {
    ($field:literal, $held:expr, $read:expr) => {
        if let (Some(held), Some(read)) = ($held, $read) {
            match read {
                None => return no_place!($field),
                Some(read) if read != held => return changed!($field),
                _ => {}
            }
        }
    };
}

fn rounds_to(held: f64, read: f64, relative: f64) -> bool {
    held.is_finite() && (held - read).abs() <= held.abs() * relative
}

/// The seconds from `b` to `a`, whose weeks may carry.
fn seconds_between(a: GnssWeekTow, b: GnssWeekTow) -> f64 {
    (f64::from(a.week) - f64::from(b.week)) * SECONDS_PER_WEEK + (a.tow_s - b.tow_s)
}

pub(super) fn same_instant(held: GnssWeekTow, read: GnssWeekTow) -> bool {
    held.system == read.system && seconds_between(held, read) == 0.0
}

/// Text between blanks, which pad a column; `None` where there is none.
fn stated_text(text: Option<&str>) -> Option<&str> {
    text.map(str::trim).filter(|text| !text.is_empty())
}

/// Whether a record names the satellite in two digits. The marker of a frame may leave
/// the number out.
fn has_a_number(satellite: crate::id::GnssSatelliteId, may_be_absent: bool) -> Refusal {
    if satellite.prn > 99 || (satellite.prn == 0 && !may_be_absent) {
        return Err("satellite_id has no satellite number the record can state");
    }
    Ok(())
}

/// Whether `read`, the item of the entry's written lines, holds what `held` states.
pub(super) fn item_reads_back(held: &NavItem, read: &NavItem) -> Refusal {
    let (matched, error) = match read {
        NavItem::Undecoded(block) => match &block.reason {
            super::UndecodedReason::Malformed(error) => (None, Some(error)),
            _ => (None, None),
        },
        read => (Some(read), None),
    };
    macro_rules! same_kind {
        ($kind:ident) => {
            match matched {
                Some(NavItem::$kind(read)) => Some(read),
                Some(_) => return Err("satellite_id does not belong to a record of this kind"),
                None => None,
            }
        };
    }
    match held {
        NavItem::Ephemeris(held) => has_a_number(held.satellite_id, false)?,
        NavItem::Glonass(held) => has_a_number(held.satellite_id, false)?,
        NavItem::Sbas(held) => has_a_number(held.satellite_id, false)?,
        NavItem::SystemTimeOffset(held) => has_a_number(held.satellite_id, true)?,
        NavItem::EarthOrientation(held) => has_a_number(held.satellite_id, true)?,
        NavItem::Ionosphere(held) => has_a_number(held.satellite_id, true)?,
        NavItem::Undecoded(_) => {}
    }
    match held {
        NavItem::Ephemeris(held) => broadcast_record(held, same_kind!(Ephemeris))?,
        NavItem::Glonass(held) => glonass_record(held, same_kind!(Glonass))?,
        NavItem::Sbas(held) => sbas_record(held, same_kind!(Sbas))?,
        NavItem::SystemTimeOffset(held) => {
            system_time_offset(held, same_kind!(SystemTimeOffset))?;
        }
        NavItem::EarthOrientation(held) => {
            earth_orientation(held, same_kind!(EarthOrientation))?;
        }
        NavItem::Ionosphere(held) => ionosphere_frame(held, same_kind!(Ionosphere))?,
        NavItem::Undecoded(_) => return Ok(()),
    }
    match (matched, error) {
        (Some(_), _) => Ok(()),
        (None, Some(error)) => Err(unreadable(held, error)),
        (None, None) => Err("message_token names no message with these values"),
    }
}

/// The reason for a record that does not read back at all, by the reader's error.
fn unreadable(held: &NavItem, error: &NavParseError) -> &'static str {
    let NavParseError::BadField { field, .. } = error else {
        return "the record does not read back from the version of the file";
    };
    match *field {
        "prn" | "system" | "frame marker" => {
            "satellite_id has no satellite number the record can state"
        }
        "message" => "message does not belong to the satellite's system",
        "toc epoch" | "toc" => "toc has no calendar epoch the record can state",
        "toe" => "toe has no week and seconds the record can state",
        "week" => "week is not one the record can state",
        "epoch" if matches!(held, NavItem::Glonass(_)) => {
            "epoch_utc_j2000_s is not an epoch the record can state"
        }
        "epoch" => "the epoch is not one the record can state",
        "issue of data" => "issue_of_data is absent, and the record needs one",
        "data sources" => "stated.orbit5_field2 is not a data-source word",
        "health" => "sv_health is out of the range of the message",
        "top" | "wn_op" => "cnav.top is not one the record can state",
        "ura_ed" => "cnav.ura_ed_index is out of range",
        "ura_ned0" => "cnav.ura_ned0_index is out of range",
        "ura_ned1" => "cnav.ura_ned1_index is out of range",
        "ura_ned2" => "cnav.ura_ned2_index is out of range",
        "system time offset" => {
            "reference_epoch, offset_code or a value of the frame does not read back"
        }
        "earth orientation" => {
            "reference_epoch or a value of the frame does not read back: xp, yp and dut1 need \
             their first terms"
        }
        "ionospheric correction" => {
            "transmission_epoch or values does not read back: the model needs all its coefficients"
        }
        _ => "a field of the record does not read back from the version of the file",
    }
}

fn broadcast_record(held: &BroadcastRecord, read: Option<&BroadcastRecord>) -> Refusal {
    // A new field has to be compared here.
    let BroadcastRecord {
        satellite_id,
        message,
        issue_of_data,
        week,
        toe,
        toc,
        elements,
        clock,
        group_delays,
        cnav,
        sv_health,
        sv_accuracy_m,
        fit_interval_s,
        stated,
    } = *held;
    exact!("satellite_id", satellite_id, read.map(|r| r.satellite_id));
    exact!("message", message, read.map(|r| r.message));

    macro_rules! elements {
        ($($name:ident: $field:literal),* $(,)?) => {
            let crate::broadcast::KeplerianElements { $($name,)* toe_sow: _ } = elements;
            $(number!($field, $name, read.map(|r| r.elements.$name));)*
        };
    }
    elements!(
        sqrt_a: "elements.sqrt_a",
        e: "elements.e",
        m0: "elements.m0",
        delta_n: "elements.delta_n",
        omega0: "elements.omega0",
        i0: "elements.i0",
        omega: "elements.omega",
        omega_dot: "elements.omega_dot",
        idot: "elements.idot",
        cuc: "elements.cuc",
        cus: "elements.cus",
        crc: "elements.crc",
        crs: "elements.crs",
        cic: "elements.cic",
        cis: "elements.cis",
    );
    number!("clock.af0", clock.af0, read.map(|r| r.clock.af0));
    number!("clock.af1", clock.af1, read.map(|r| r.clock.af1));
    number!("clock.af2", clock.af2, read.map(|r| r.clock.af2));
    number!("sv_health", sv_health, read.map(|r| r.sv_health));

    // The week of a record without one of its own is that of `toc`.
    if read.is_some_and(|read| !same_instant(toc, read.toc)) {
        return changed!("toc");
    }
    exact!("week", week, read.map(|r| r.week));
    exact!(
        "clock.toc_sow",
        clock.toc_sow,
        read.map(|r| r.clock.toc_sow)
    );
    if read.is_some_and(|read| !same_instant(toe, read.toe)) {
        return changed!("toe");
    }
    exact!(
        "elements.toe_sow",
        elements.toe_sow,
        read.map(|r| r.elements.toe_sow)
    );
    // The message an issue names is the one the record names.
    optional_exact!(
        "issue_of_data",
        issue_of_data.map(|issue| issue.issue),
        read.map(|r| r.issue_of_data.map(|issue| issue.issue))
    );
    optional_exact!(
        "fit_interval_s",
        fit_interval_s,
        read.map(|r| r.fit_interval_s)
    );
    optional_number!(
        "sv_accuracy_m",
        sv_accuracy_m,
        read.map(|r| r.sv_accuracy_m)
    );
    broadcast_group_delays(&group_delays, read.map(|r| &r.group_delays))?;
    if let Some(cnav) = &cnav {
        match read.map(|read| &read.cnav) {
            Some(None) => return no_place!("cnav"),
            read => cnav_parameters(cnav, read.and_then(Option::as_ref))?,
        }
    }
    // The fit field is another spelling of `fit_interval_s`, which the versions differ in.
    let fit_field_is_spelling = matches!(
        satellite_id.system,
        crate::id::GnssSystem::Gps | crate::id::GnssSystem::Qzss
    ) && cnav.is_none();
    stated_fields(&stated, read.map(|r| &r.stated), fit_field_is_spelling)
}

fn stated_fields(
    held: &StatedNavFields,
    read: Option<&StatedNavFields>,
    fit_field_is_spelling: bool,
) -> Refusal {
    let StatedNavFields {
        orbit5_field2,
        orbit5_field4,
        orbit6_field4,
        transmission_time_sow,
        orbit7_field2,
        orbit7_field3,
        orbit7_field4,
    } = *held;
    optional_number!(
        "stated.orbit5_field2",
        orbit5_field2,
        read.map(|r| r.orbit5_field2)
    );
    optional_number!(
        "stated.orbit5_field4",
        orbit5_field4,
        read.map(|r| r.orbit5_field4)
    );
    optional_number!(
        "stated.orbit6_field4",
        orbit6_field4,
        read.map(|r| r.orbit6_field4)
    );
    optional_number!(
        "stated.transmission_time_sow",
        transmission_time_sow,
        read.map(|r| r.transmission_time_sow)
    );
    if fit_field_is_spelling {
        if orbit7_field2.is_some_and(|value| !value.is_finite()) {
            return changed!("stated.orbit7_field2");
        }
    } else {
        optional_number!(
            "stated.orbit7_field2",
            orbit7_field2,
            read.map(|r| r.orbit7_field2)
        );
    }
    optional_number!(
        "stated.orbit7_field3",
        orbit7_field3,
        read.map(|r| r.orbit7_field3)
    );
    optional_number!(
        "stated.orbit7_field4",
        orbit7_field4,
        read.map(|r| r.orbit7_field4)
    );
    Ok(())
}

fn broadcast_group_delays(
    held: &BroadcastGroupDelays,
    read: Option<&BroadcastGroupDelays>,
) -> Refusal {
    macro_rules! delays {
        ($($name:ident: $field:literal),* $(,)?) => {
            let BroadcastGroupDelays { $($name),* } = *held;
            $(optional_number!($field, $name, read.map(|r| r.$name));)*
        };
    }
    delays!(
        gps_tgd_s: "group_delays.gps_tgd_s",
        galileo_bgd_e5a_e1_s: "group_delays.galileo_bgd_e5a_e1_s",
        galileo_bgd_e5b_e1_s: "group_delays.galileo_bgd_e5b_e1_s",
        beidou_tgd1_s: "group_delays.beidou_tgd1_s",
        beidou_tgd2_s: "group_delays.beidou_tgd2_s",
        cnav_isc_l1ca_s: "group_delays.cnav_isc_l1ca_s",
        cnav_isc_l2c_s: "group_delays.cnav_isc_l2c_s",
        cnav_isc_l5i5_s: "group_delays.cnav_isc_l5i5_s",
        cnav_isc_l5q5_s: "group_delays.cnav_isc_l5q5_s",
        cnav_isc_l1cd_s: "group_delays.cnav_isc_l1cd_s",
        cnav_isc_l1cp_s: "group_delays.cnav_isc_l1cp_s",
    );
    Ok(())
}

fn cnav_parameters(held: &CnavParameters, read: Option<&CnavParameters>) -> Refusal {
    let CnavParameters {
        adot_m_s,
        delta_n0_dot_rad_s2,
        top,
        ura_ed_index,
        ura_ned0_index,
        ura_ned1_index,
        ura_ned2_index,
        transmission_time_sow,
        flags,
    } = *held;
    number!("cnav.adot_m_s", adot_m_s, read.map(|r| r.adot_m_s));
    number!(
        "cnav.delta_n0_dot_rad_s2",
        delta_n0_dot_rad_s2,
        read.map(|r| r.delta_n0_dot_rad_s2)
    );
    number!(
        "cnav.transmission_time_sow",
        transmission_time_sow,
        read.map(|r| r.transmission_time_sow)
    );
    // The writer carries a time that rounds to the end of a week into the next one.
    if read.is_some_and(|read| {
        top.system != read.top.system
            || seconds_between(top, read.top).abs() > SECOND_OF_WEEK_ROUNDING_S
    }) {
        return changed!("cnav.top");
    }
    exact!(
        "cnav.ura_ed_index",
        ura_ed_index,
        read.map(|r| r.ura_ed_index)
    );
    exact!(
        "cnav.ura_ned0_index",
        ura_ned0_index,
        read.map(|r| r.ura_ned0_index)
    );
    exact!(
        "cnav.ura_ned1_index",
        ura_ned1_index,
        read.map(|r| r.ura_ned1_index)
    );
    exact!(
        "cnav.ura_ned2_index",
        ura_ned2_index,
        read.map(|r| r.ura_ned2_index)
    );
    optional_exact!("cnav.flags", flags, read.map(|r| r.flags));
    Ok(())
}

/// The components of a vector in metres, which the record states in kilometres.
macro_rules! kilometres {
    ($field:literal, $held:expr, $read:expr) => {
        let read: Option<[f64; 3]> = $read;
        for (axis, held) in $held.into_iter().enumerate() {
            if !d19_12_representable(held / KM_TO_M)
                || read.is_some_and(|read| !rounds_to(held, read[axis], D19_12))
            {
                return changed!($field);
            }
        }
    };
}

fn glonass_record(held: &GlonassRecord, read: Option<&GlonassRecord>) -> Refusal {
    let GlonassRecord {
        satellite_id,
        toe_utc_j2000_s,
        epoch_utc_j2000_s,
        pos_m,
        vel_m_s,
        acc_m_s2,
        clk_bias,
        gamma_n,
        sv_health,
        freq_channel,
        // The spelling of `freq_channel`, which the writer leaves for another one that
        // does not name the same channel.
        stated_freq_channel: _,
        message_frame_time_s,
        age_days,
        status_flags,
        l1_l2_group_delay_field_s,
        urai,
        health_flags,
    } = *held;
    exact!("satellite_id", satellite_id, read.map(|r| r.satellite_id));
    exact!(
        "epoch_utc_j2000_s",
        epoch_utc_j2000_s,
        read.map(|r| r.epoch_utc_j2000_s)
    );
    exact!(
        "toe_utc_j2000_s",
        toe_utc_j2000_s,
        read.map(|r| r.toe_utc_j2000_s)
    );
    kilometres!("pos_m", pos_m, read.map(|r| r.pos_m));
    kilometres!("vel_m_s", vel_m_s, read.map(|r| r.vel_m_s));
    kilometres!("acc_m_s2", acc_m_s2, read.map(|r| r.acc_m_s2));
    number!("clk_bias", clk_bias, read.map(|r| r.clk_bias));
    number!("gamma_n", gamma_n, read.map(|r| r.gamma_n));
    number!("sv_health", sv_health, read.map(|r| r.sv_health));
    exact!("freq_channel", freq_channel, read.map(|r| r.freq_channel));
    optional_number!(
        "message_frame_time_s",
        message_frame_time_s,
        read.map(|r| r.message_frame_time_s)
    );
    optional_number!("age_days", age_days, read.map(|r| r.age_days));
    optional_number!("status_flags", status_flags, read.map(|r| r.status_flags));
    optional_number!(
        "l1_l2_group_delay_field_s",
        l1_l2_group_delay_field_s,
        read.map(|r| r.l1_l2_group_delay_field_s)
    );
    optional_number!("urai", urai, read.map(|r| r.urai));
    optional_number!("health_flags", health_flags, read.map(|r| r.health_flags));
    Ok(())
}

fn sbas_record(held: &SbasRecord, read: Option<&SbasRecord>) -> Refusal {
    let SbasRecord {
        satellite_id,
        epoch,
        af0_s,
        af1_s_s,
        message_frame_time_s,
        pos_m,
        vel_m_s,
        acc_m_s2,
        health,
        ura_m,
        iodn,
    } = *held;
    exact!("satellite_id", satellite_id, read.map(|r| r.satellite_id));
    exact!("epoch", epoch, read.map(|r| r.epoch));
    number!("af0_s", af0_s, read.map(|r| r.af0_s));
    number!("af1_s_s", af1_s_s, read.map(|r| r.af1_s_s));
    optional_number!(
        "message_frame_time_s",
        message_frame_time_s,
        read.map(|r| r.message_frame_time_s)
    );
    kilometres!("pos_m", pos_m, read.map(|r| r.pos_m));
    kilometres!("vel_m_s", vel_m_s, read.map(|r| r.vel_m_s));
    kilometres!("acc_m_s2", acc_m_s2, read.map(|r| r.acc_m_s2));
    number!("health", health, read.map(|r| r.health));
    optional_number!("ura_m", ura_m, read.map(|r| r.ura_m));
    optional_exact!("iodn", iodn, read.map(|r| r.iodn));
    Ok(())
}

fn system_time_offset(held: &SystemTimeOffset, read: Option<&SystemTimeOffset>) -> Refusal {
    let SystemTimeOffset {
        satellite_id,
        message_token,
        reference_epoch,
        offset_code,
        sbas_id,
        utc_id,
        transmission_time_sow,
        a0_s,
        a1_s_s,
        a2_s_s2,
    } = held;
    number!(
        "transmission_time_sow",
        *transmission_time_sow,
        read.map(|r| r.transmission_time_sow)
    );
    number!("a0_s", *a0_s, read.map(|r| r.a0_s));
    optional_number!("a1_s_s", *a1_s_s, read.map(|r| r.a1_s_s));
    optional_number!("a2_s_s2", *a2_s_s2, read.map(|r| r.a2_s_s2));
    exact!("satellite_id", *satellite_id, read.map(|r| r.satellite_id));
    exact!(
        "message_token",
        message_token.as_str(),
        read.map(|r| r.message_token.as_str())
    );
    exact!(
        "reference_epoch",
        *reference_epoch,
        read.map(|r| r.reference_epoch)
    );
    exact!(
        "offset_code",
        offset_code.trim(),
        read.map(|r| r.offset_code.as_str())
    );
    optional_exact!(
        "sbas_id",
        stated_text(sbas_id.as_deref()),
        read.map(|r| r.sbas_id.as_deref())
    );
    optional_exact!(
        "utc_id",
        stated_text(utc_id.as_deref()),
        read.map(|r| r.utc_id.as_deref())
    );
    Ok(())
}

fn earth_orientation(held: &EarthOrientation, read: Option<&EarthOrientation>) -> Refusal {
    let EarthOrientation {
        satellite_id,
        message_token,
        reference_epoch,
        xp,
        yp,
        transmission_time_sow,
        dut1,
    } = held;
    number!(
        "transmission_time_sow",
        *transmission_time_sow,
        read.map(|r| r.transmission_time_sow)
    );
    for term in 0..3 {
        optional_number!("xp", xp[term], read.map(|r| r.xp[term]));
        optional_number!("yp", yp[term], read.map(|r| r.yp[term]));
        optional_number!("dut1", dut1[term], read.map(|r| r.dut1[term]));
    }
    exact!("satellite_id", *satellite_id, read.map(|r| r.satellite_id));
    exact!(
        "message_token",
        message_token.as_str(),
        read.map(|r| r.message_token.as_str())
    );
    exact!(
        "reference_epoch",
        *reference_epoch,
        read.map(|r| r.reference_epoch)
    );
    Ok(())
}

pub(super) fn ionosphere_frame(held: &IonosphereFrame, read: Option<&IonosphereFrame>) -> Refusal {
    let IonosphereFrame {
        satellite_id,
        message_token,
        transmission_epoch,
        values,
        model,
    } = held;
    for (index, value) in values.iter().enumerate() {
        optional_number!(
            "values",
            *value,
            read.map(|r| r.values.get(index).copied().flatten())
        );
    }
    exact!("satellite_id", *satellite_id, read.map(|r| r.satellite_id));
    exact!(
        "message_token",
        message_token.as_str(),
        read.map(|r| r.message_token.as_str())
    );
    exact!(
        "transmission_epoch",
        *transmission_epoch,
        read.map(|r| r.transmission_epoch)
    );
    let Some(read) = read else {
        return Ok(());
    };
    let (coefficients_agree, flag_agrees) = match (model, &read.model) {
        (
            IonosphereModel::Klobuchar {
                coefficients: a,
                region_code: held_code,
            },
            IonosphereModel::Klobuchar {
                coefficients: b,
                region_code: read_code,
            },
        ) => (
            klobuchar_rounds_to(a, b, D19_12),
            held_code.is_none() || held_code == read_code,
        ),
        (
            IonosphereModel::NequickG {
                coefficients: a,
                disturbance_flags: held_flags,
            },
            IonosphereModel::NequickG {
                coefficients: b,
                disturbance_flags: read_flags,
            },
        ) => (
            all_round_to(&[a.ai0, a.ai1, a.ai2], &[b.ai0, b.ai1, b.ai2], D19_12),
            held_flags.is_none() || held_flags == read_flags,
        ),
        (IonosphereModel::Bdgim(a), IonosphereModel::Bdgim(b)) => {
            (all_round_to(a, b, D19_12), true)
        }
        _ => (false, true),
    };
    if !coefficients_agree {
        return Err(
            "model does not state the coefficients of values, which the frame is written from",
        );
    }
    if !flag_agrees {
        return Err(
            "model states a region code or disturbance flags that values and the frame marker do not",
        );
    }
    Ok(())
}

/// Whether the lines of a NavIC NeQuick-N frame, read as `read`, hold `held`.
pub(super) fn navic_nequick(held: &NavicNequick, read: Option<&NavicNequick>) -> Refusal {
    for (index, value) in held.values().into_iter().enumerate() {
        optional_number!(
            "a coefficient, flag, limit or issue_of_data",
            value,
            read.map(|r| r.values().get(index).copied().flatten())
        );
    }
    match read {
        Some(read) if read.transmission_epoch == held.transmission_epoch => Ok(()),
        _ => changed!("transmission_epoch"),
    }
}

fn all_round_to(held: &[f64], read: &[f64], relative: f64) -> bool {
    held.iter()
        .zip(read)
        .all(|(held, read)| rounds_to(*held, *read, relative))
}

fn klobuchar_rounds_to(
    held: &KlobucharAlphaBeta,
    read: &KlobucharAlphaBeta,
    relative: f64,
) -> bool {
    all_round_to(&held.alpha, &read.alpha, relative)
        && all_round_to(&held.beta, &read.beta, relative)
}

/// Whether `read`, the header of the written lines, holds what `held` states.
pub(super) fn header_reads_back(held: &NavHeader, read: &NavHeader) -> Refusal {
    let NavHeader {
        version,
        file_type,
        satellite_system,
        program,
        comments,
        iono,
        iono_rows,
        time_system_corrections,
        leap_seconds,
        other_records,
        text: _,
    } = held;
    let read = Some(read);
    exact!("header version", *version, read.map(|r| r.version));
    exact!("header file_type", *file_type, read.map(|r| r.file_type));
    optional_exact!(
        "header satellite_system",
        satellite_system.filter(|system| !system.is_whitespace()),
        read.map(|r| r.satellite_system)
    );
    if let Some(program) = program {
        let texts = |p: &crate::rinex_obs::PgmRunByDate| {
            [&p.program, &p.run_by, &p.date].map(|text| text.trim().to_string())
        };
        if read.map(|r| r.program.as_ref().map(texts)) != Some(Some(texts(program))) {
            return changed!("header program");
        }
    }
    if !read.is_some_and(|read| {
        comments
            .iter()
            .map(|comment| comment.trim_end())
            .eq(read.comments.iter().map(String::as_str))
    }) {
        return changed!("header comments");
    }
    if !iono_rows.is_empty() && header::iono_from_rows(iono_rows) != *iono {
        return Err(
            "header iono_rows and iono state different coefficients: state rows with set_iono_rows, \
             or clear iono_rows",
        );
    }
    if let Some(read) = read {
        header_ionosphere(iono, &read.iono)?;
        if !iono_rows.is_empty() {
            if iono_rows.len() != read.iono_rows.len() {
                return changed!("header iono_rows");
            }
            for (held, read) in iono_rows.iter().zip(&read.iono_rows) {
                header_ionosphere_row(held, read)?;
            }
        }
        for correction in time_system_corrections {
            finite_time_system_correction(correction)?;
        }
        if time_system_corrections.len() != read.time_system_corrections.len() {
            return Err(
                "a0_s, a1_s_s, reference_time_s or reference_week of header \
                 time_system_corrections is not a number its column can state",
            );
        }
        for (held, read) in time_system_corrections
            .iter()
            .zip(&read.time_system_corrections)
        {
            time_system_correction(held, read, version.major == 2)?;
        }
    }
    if let Some(leap) = leap_seconds {
        let Some(read) = read.and_then(|r| r.leap_seconds.as_ref()) else {
            return changed!("header leap_seconds");
        };
        if (leap.current, leap.delta_future, leap.week, leap.day)
            != (read.current, read.delta_future, read.week, read.day)
            || stated_text(leap.time_system.as_deref()) != read.time_system.as_deref()
        {
            return changed!("header leap_seconds");
        }
    }
    if read.is_some_and(|read| *other_records != read.other_records) {
        return Err(
            "header other_records holds a line that another field of the header states, or none \
             the header can hold",
        );
    }
    Ok(())
}

fn header_ionosphere(held: &IonoCorrections, read: &IonoCorrections) -> Refusal {
    let IonoCorrections {
        gps,
        beidou,
        galileo,
        galileo_disturbance_flags,
        qzss,
        navic,
        beidou_bdgim,
    } = held;
    macro_rules! klobuchar {
        ($name:ident, $field:literal) => {
            if let Some(held) = $name {
                match &read.$name {
                    None => return no_place!($field),
                    Some(read) if !klobuchar_rounds_to(held, read, D12_4) => {
                        return changed!($field);
                    }
                    _ => {}
                }
            }
        };
    }
    klobuchar!(gps, "header iono.gps");
    klobuchar!(beidou, "header iono.beidou");
    klobuchar!(qzss, "header iono.qzss");
    klobuchar!(navic, "header iono.navic");
    if let Some(held) = galileo {
        let agrees = read.galileo.is_some_and(|read| {
            all_round_to(
                &[held.ai0, held.ai1, held.ai2],
                &[read.ai0, read.ai1, read.ai2],
                D12_4,
            )
        });
        if !agrees {
            return changed!("header iono.galileo");
        }
    }
    optional_number!(
        "header iono.galileo_disturbance_flags",
        *galileo_disturbance_flags,
        Some(read.galileo_disturbance_flags),
        D12_4
    );
    if beidou_bdgim.is_some() {
        return no_place!("header iono.beidou_bdgim");
    }
    Ok(())
}

fn header_ionosphere_row(held: &HeaderIonoRow, read: &HeaderIonoRow) -> Refusal {
    let HeaderIonoRow {
        label,
        values,
        time_mark,
        satellite,
    } = held;
    if label.trim() != read.label {
        return changed!("the label of a row of header iono_rows");
    }
    for (held, read) in values.iter().zip(read.values) {
        optional_number!(
            "a coefficient of header iono_rows",
            *held,
            Some(read),
            D12_4
        );
    }
    optional_exact!(
        "the time mark of a row of header iono_rows",
        time_mark.filter(|mark| !mark.is_whitespace()),
        Some(read.time_mark)
    );
    optional_exact!(
        "the satellite of a row of header iono_rows",
        stated_text(satellite.as_deref()),
        Some(read.satellite.as_deref())
    );
    Ok(())
}

/// A correction with a number that is not finite does not read back at all, so its field
/// is named here.
fn finite_time_system_correction(held: &TimeSystemCorrection) -> Refusal {
    let finite = |value: Option<f64>| value.is_none_or(f64::is_finite);
    if !finite(Some(held.a0_s)) {
        return changed!("a0_s of header time_system_corrections");
    }
    if !finite(held.a1_s_s) {
        return changed!("a1_s_s of header time_system_corrections");
    }
    if !finite(held.reference_time_s) {
        return changed!("reference_time_s of header time_system_corrections");
    }
    if !finite(held.reference_week) {
        return changed!("reference_week of header time_system_corrections");
    }
    Ok(())
}

fn time_system_correction(
    held: &TimeSystemCorrection,
    read: &TimeSystemCorrection,
    version_2: bool,
) -> Refusal {
    let TimeSystemCorrection {
        code,
        a0_s,
        a1_s_s,
        reference_time_s,
        reference_week,
        source,
        utc_id,
    } = held;
    let (a0_digits, a1_digits) = if version_2 && code == "GPUT" {
        (D19_12, D19_12)
    } else {
        (D17_10, D16_9)
    };
    if code.trim() != read.code {
        return changed!("the code of header time_system_corrections");
    }
    if !d19_12_representable(*a0_s) || !rounds_to(*a0_s, read.a0_s, a0_digits) {
        return changed!("a0_s of header time_system_corrections");
    }
    optional_number!(
        "a1_s_s of header time_system_corrections",
        *a1_s_s,
        Some(read.a1_s_s),
        a1_digits
    );
    optional_exact!(
        "reference_time_s of header time_system_corrections",
        *reference_time_s,
        Some(read.reference_time_s)
    );
    optional_exact!(
        "reference_week of header time_system_corrections",
        *reference_week,
        Some(read.reference_week)
    );
    optional_exact!(
        "source of header time_system_corrections",
        stated_text(source.as_deref()),
        Some(read.source.as_deref())
    );
    optional_exact!(
        "utc_id of header time_system_corrections",
        stated_text(utc_id.as_deref()),
        Some(read.utc_id.as_deref())
    );
    Ok(())
}
