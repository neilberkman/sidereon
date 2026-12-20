//! Keplerian RINEX 4 records from Tables A24–A26 and A31.

use crate::astro::time::{model::GnssWeekTow, TimeScale};
use crate::broadcast::{ClockPolynomial, KeplerianElements};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::validate;

use super::{
    epoch_week_tow, is_unknown_transmission_time_s, parse_record_epoch, raw_record_field,
    satellites_match, Layout, NavEpoch, NavParseError,
};

/// A modern navigation message with its own RINEX ephemeris layout.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModernNavMessage {
    /// BeiDou B-CNAV1 on B1C.
    BeidouCnav1,
    /// BeiDou B-CNAV2 on B2a.
    BeidouCnav2,
    /// BeiDou B-CNAV3 on B2b.
    BeidouCnav3,
    /// NavIC L1 SPS.
    NavicL1,
}

impl ModernNavMessage {
    /// Recognize a RINEX 4 marker by constellation and message token.
    pub fn from_rinex(system: GnssSystem, token: &str) -> Option<Self> {
        match (system, token) {
            (GnssSystem::BeiDou, "CNV1") => Some(Self::BeidouCnav1),
            (GnssSystem::BeiDou, "CNV2") => Some(Self::BeidouCnav2),
            (GnssSystem::BeiDou, "CNV3") => Some(Self::BeidouCnav3),
            (GnssSystem::Navic, "L1NV") => Some(Self::NavicL1),
            _ => None,
        }
    }

    /// The RINEX 4 EPH message token.
    pub const fn rinex_token(self) -> &'static str {
        match self {
            Self::BeidouCnav1 => "CNV1",
            Self::BeidouCnav2 => "CNV2",
            Self::BeidouCnav3 => "CNV3",
            Self::NavicL1 => "L1NV",
        }
    }

    const fn time_scale(self) -> TimeScale {
        match self {
            Self::NavicL1 => TimeScale::Gpst,
            _ => TimeScale::Bdt,
        }
    }

    const fn body_lines(self) -> usize {
        match self {
            Self::BeidouCnav1 | Self::BeidouCnav2 => 10,
            Self::BeidouCnav3 | Self::NavicL1 => 9,
        }
    }
}

/// Satellite orbit type in a BeiDou civilian message (RINEX 4.02 Tables A24–A26).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BeidouSatelliteType {
    /// Geostationary.
    Geo = 1,
    /// Inclined geosynchronous.
    Igso = 2,
    /// Medium Earth orbit.
    Meo = 3,
}

impl BeidouSatelliteType {
    /// Decode the broadcast SatType value.
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Geo),
            2 => Some(Self::Igso),
            3 => Some(Self::Meo),
            _ => None,
        }
    }

    /// Reference semi-major axis in metres (BDS-SIS-ICD-B1C-1.0 Table 7-8
    /// and BDS-SIS-ICD-B2a-1.0 Table 7-8).
    pub const fn reference_axis_m(self) -> f64 {
        match self {
            Self::Geo | Self::Igso => 42_162_200.0,
            Self::Meo => 27_906_100.0,
        }
    }
}

/// Fields specific to the BeiDou civilian ephemeris formats.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BeidouCnavFields {
    /// Orbit type.
    pub satellite_type: Option<BeidouSatelliteType>,
    /// Prediction reference time in seconds of BDT week.
    pub top_sow: Option<f64>,
    /// SIS accuracy indices in the order OE, OCB, OC1, OC2.
    pub sisai: [Option<i8>; 4],
    /// Signal-in-space monitoring accuracy index (`-1` when unavailable in RINEX 4).
    pub sismai: Option<i8>,
    /// Integrity word (DIF/SIF/AIF), with B2a in the high three bits for CNV2.
    pub integrity: Option<u8>,
    /// B1C data-to-pilot inter-signal correction, seconds.
    pub isc_b1cd_s: Option<f64>,
    /// B2a data-to-pilot inter-signal correction, seconds.
    pub isc_b2ad_s: Option<f64>,
    /// B1C pilot group delay relative to B3I, seconds.
    pub tgd_b1cp_s: Option<f64>,
    /// B2a pilot group delay relative to B3I, seconds.
    pub tgd_b2ap_s: Option<f64>,
    /// B2b I group delay relative to B3I, seconds.
    pub tgd_b2bi_s: Option<f64>,
    /// Ephemeris issue, carried by CNV1 and CNV2.
    pub iode: Option<u8>,
    /// Clock issue, carried by CNV1 and CNV2.
    pub iodc: Option<u16>,
}

impl BeidouCnavFields {
    /// Create an empty set of BeiDou civilian message fields.
    pub const fn new() -> Self {
        Self {
            satellite_type: None,
            top_sow: None,
            sisai: [None; 4],
            sismai: None,
            integrity: None,
            isc_b1cd_s: None,
            isc_b2ad_s: None,
            tgd_b1cp_s: None,
            tgd_b2ap_s: None,
            tgd_b2bi_s: None,
            iode: None,
            iodc: None,
        }
    }
}

/// Fields specific to the NavIC L1 ephemeris format (RINEX 4.02 Table A31).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NavicL1Fields {
    /// Combined ephemeris and clock issue.
    pub iodec: Option<u8>,
    /// User range accuracy index.
    pub urai: Option<i8>,
    /// Reference signal flag (0 for L1 pilot, 1 for S).
    pub rsf: Option<u8>,
    /// L1 pilot to L5 group delay for RSF 0, seconds.
    pub tgd_l1p_l5_s: Option<f64>,
    /// S to L5 group delay for RSF 1, seconds.
    pub tgd_s_l5_s: Option<f64>,
    /// Inter-signal correction for S when RSF is 0, seconds.
    pub isc_s_l1p_s: Option<f64>,
    /// Inter-signal correction for L1 data when RSF is 0, seconds.
    pub isc_l1d_l1p_s: Option<f64>,
    /// Inter-signal correction for L1 pilot when RSF is 1, seconds.
    pub isc_l1p_s_s: Option<f64>,
    /// Inter-signal correction for L1 data when RSF is 1, seconds.
    pub isc_l1d_s_s: Option<f64>,
}

impl NavicL1Fields {
    /// Create an empty set of NavIC L1 message fields.
    pub const fn new() -> Self {
        Self {
            iodec: None,
            urai: None,
            rsf: None,
            tgd_l1p_l5_s: None,
            tgd_s_l5_s: None,
            isc_s_l1p_s: None,
            isc_l1d_l1p_s: None,
            isc_l1p_s_s: None,
            isc_l1d_s_s: None,
        }
    }
}

/// The fields carried by the record's constellation and message.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModernNavParameters {
    /// BeiDou civilian message fields.
    Beidou(BeidouCnavFields),
    /// NavIC L1 message fields.
    Navic(NavicL1Fields),
}

/// A BeiDou CNAV-1/2/3 or NavIC L1 ephemeris and clock record.
///
/// Read these records through [`super::NavFile::modern_ephemerides`], or from
/// one RINEX 4 frame through [`Self::from_rinex`].
///
/// ```
/// use sidereon_core::rinex::nav::{BeidouSatelliteType, ModernNavMessage};
/// use sidereon_core::GnssSystem;
///
/// assert_eq!(ModernNavMessage::from_rinex(GnssSystem::BeiDou, "CNV2"),
///            Some(ModernNavMessage::BeidouCnav2));
/// assert_eq!(BeidouSatelliteType::Meo.reference_axis_m(), 27_906_100.0);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ModernBroadcastRecord {
    /// Transmitting satellite.
    pub satellite_id: GnssSatelliteId,
    /// Navigation message carried by the frame.
    pub message: ModernNavMessage,
    /// Clock reference epoch as written in the first body line.
    pub clock_epoch: NavEpoch,
    /// Clock reference time in BDT for BeiDou or on the GPST axis for NavIC.
    pub toc: GnssWeekTow,
    /// Orbit reference time. The RINEX NavIC L1 layout uses the clock epoch for both.
    pub toe: GnssWeekTow,
    /// Common Keplerian elements. RINEX carries the square root of the full A0.
    pub elements: KeplerianElements,
    /// Clock polynomial, in seconds and powers of seconds.
    pub clock: ClockPolynomial,
    /// Rate of semi-major axis change in metres per second.
    pub adot_m_s: Option<f64>,
    /// Rate of mean motion difference in radians per second squared.
    pub delta_n_dot_rad_s2: Option<f64>,
    /// The native health word (0 means healthy for both systems).
    pub health: Option<u8>,
    /// Transmission time in seconds of the week of the clock epoch, as written.
    pub stated_transmission_time_sow: Option<f64>,
    /// Message-specific values.
    pub parameters: ModernNavParameters,
    spare: [Option<String>; 3],
}

impl ModernBroadcastRecord {
    /// Construct a modern ephemeris record from its required fields, leaving
    /// optional orbit-rate, health, and transmission-time fields unset.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        satellite_id: GnssSatelliteId,
        message: ModernNavMessage,
        clock_epoch: NavEpoch,
        toc: GnssWeekTow,
        toe: GnssWeekTow,
        elements: KeplerianElements,
        clock: ClockPolynomial,
        parameters: ModernNavParameters,
    ) -> Self {
        Self {
            satellite_id,
            message,
            clock_epoch,
            toc,
            toe,
            elements,
            clock,
            adot_m_s: None,
            delta_n_dot_rad_s2: None,
            health: None,
            stated_transmission_time_sow: None,
            parameters,
            spare: [None, None, None],
        }
    }

    /// Read a single RINEX 4 message starting with its EPH marker.
    pub fn from_rinex(frame: &str) -> Result<Self, NavParseError> {
        Self::from_lines(frame.lines())
    }

    /// The semi-major axis difference from the ICD reference, in metres.
    pub fn delta_a_m(&self) -> Option<f64> {
        if !self.elements.sqrt_a.is_finite() || self.elements.sqrt_a <= 0.0 {
            return None;
        }
        let reference = match self.parameters {
            ModernNavParameters::Beidou(fields) => fields.satellite_type?.reference_axis_m(),
            // ISRO-NAVIC-ICD-SPS-L1-1.0, Appendix A.
            ModernNavParameters::Navic(_) => 42_164_200.0,
        };
        Some(self.elements.sqrt_a * self.elements.sqrt_a - reference)
    }

    /// Transmission time in seconds of week, omitting the unknown sentinel.
    pub fn transmission_time_sow(&self) -> Option<f64> {
        self.stated_transmission_time_sow
            .filter(|value| !is_unknown_transmission_time_s(*value))
    }

    pub(super) fn from_lines<'a>(
        mut lines: impl Iterator<Item = &'a str>,
    ) -> Result<Self, NavParseError> {
        let marker = lines.next().unwrap_or_default();
        let mut words = marker.split_whitespace();
        if words.next() != Some(">") || words.next() != Some("EPH") {
            return Err(bad_field("", "frame marker"));
        }
        let sat = words.next().unwrap_or_default();
        let satellite_id = sat
            .parse::<GnssSatelliteId>()
            .map_err(|_| bad_field(sat, "satellite"))?;
        let message = words
            .next()
            .and_then(|token| ModernNavMessage::from_rinex(satellite_id.system, token))
            .ok_or_else(|| bad_field(sat, "message"))?;
        if words.next().is_some() {
            return Err(bad_field(sat, "frame marker"));
        }
        let body: Vec<_> = lines.collect();
        if body.len() < message.body_lines() {
            return Err(NavParseError::TruncatedRecord(sat.to_string()));
        }
        if body[message.body_lines()..]
            .iter()
            .any(|line| !line.trim().is_empty())
        {
            return Err(bad_field(sat, "extra orbit line"));
        }
        if !body[0].get(..3).is_some_and(|id| satellites_match(sat, id)) {
            return Err(bad_field(sat, "frame marker"));
        }
        decode(&body, satellite_id, message, sat)
    }

    /// Serialize the record as one RINEX 4 ephemeris frame.
    pub fn to_rinex(&self) -> Result<String, super::NavWriteError> {
        use super::write::push_d19_12;
        let invalid = |reason| super::NavWriteError::NotRepresentable { line: 0, reason };
        if ModernNavMessage::from_rinex(self.satellite_id.system, self.message.rinex_token())
            != Some(self.message)
        {
            return Err(invalid("satellite system and message differ"));
        }
        let NavEpoch {
            year,
            month,
            day,
            hour,
            minute,
            second,
        } = self.clock_epoch;
        if !(0..=9999).contains(&year)
            || !(1..=12).contains(&month)
            || !(1..=31).contains(&day)
            || hour > 23
            || minute > 59
            || !second.is_finite()
            || !(0.0..60.0).contains(&second)
            || second.fract() != 0.0
        {
            return Err(invalid(
                "the clock epoch must have whole seconds in [0, 60) and a four-digit year",
            ));
        }
        let mut clock = format!(
            "{} {year:04} {month:02} {day:02} {hour:02} {minute:02} {:02}",
            self.satellite_id, second as u8
        );
        let coefficients = [self.clock.af0, self.clock.af1, self.clock.af2];
        if !coefficients
            .into_iter()
            .all(super::write::d19_12_representable)
        {
            return Err(invalid("a clock field is outside the RINEX numeric format"));
        }
        for value in coefficients {
            push_d19_12(&mut clock, value);
        }

        let e = self.elements;
        let mut rows = vec![
            [self.adot_m_s, Some(e.crs), Some(e.delta_n), Some(e.m0)],
            [Some(e.cuc), Some(e.e), Some(e.cus), Some(e.sqrt_a)],
            [Some(e.toe_sow), Some(e.cic), Some(e.omega0), Some(e.cis)],
            [Some(e.i0), Some(e.crc), Some(e.omega), Some(e.omega_dot)],
            [Some(e.idot), self.delta_n_dot_rad_s2, None, None],
        ];
        let mut spare_slots: [Option<(usize, usize)>; 3] = [None; 3];
        match (self.message, self.parameters) {
            (ModernNavMessage::NavicL1, ModernNavParameters::Navic(f)) => {
                rows[2][0] = f.iodec.map(f64::from);
                rows[4][3] = f.rsf.map(f64::from);
                rows.push([
                    f.urai.map(f64::from),
                    self.health.map(f64::from),
                    f.tgd_l1p_l5_s,
                    f.tgd_s_l5_s,
                ]);
                rows.push([f.isc_s_l1p_s, f.isc_l1d_l1p_s, f.isc_l1p_s_s, f.isc_l1d_s_s]);
                rows.push([self.stated_transmission_time_sow, None, None, None]);
                spare_slots[0] = Some((4, 2));
            }
            (message, ModernNavParameters::Beidou(f)) if message != ModernNavMessage::NavicL1 => {
                rows[4][2] = f.satellite_type.map(|kind| f64::from(kind as u8));
                rows[4][3] = f.top_sow;
                rows.push(f.sisai.map(|index| index.map(f64::from)));
                let status = [
                    f.sismai.map(f64::from),
                    self.health.map(f64::from),
                    f.integrity.map(f64::from),
                    f.iodc.map(f64::from),
                ];
                if message == ModernNavMessage::BeidouCnav3 {
                    rows.push([status[0], status[1], status[2], f.tgd_b2bi_s]);
                    rows.push([self.stated_transmission_time_sow, None, None, None]);
                } else {
                    rows.push([f.isc_b1cd_s, f.isc_b2ad_s, f.tgd_b1cp_s, f.tgd_b2ap_s]);
                    rows.push(status);
                    rows.push([
                        self.stated_transmission_time_sow,
                        None,
                        None,
                        f.iode.map(f64::from),
                    ]);
                    spare_slots = [
                        Some((6, usize::from(message == ModernNavMessage::BeidouCnav1))),
                        Some((8, 1)),
                        Some((8, 2)),
                    ];
                }
            }
            _ => return Err(invalid("message and parameters differ")),
        }

        if !rows
            .iter()
            .flatten()
            .flatten()
            .copied()
            .all(super::write::d19_12_representable)
        {
            return Err(invalid(
                "an orbit field is outside the RINEX numeric format",
            ));
        }
        let mut row_spares: Vec<[Option<&str>; 4]> = vec![[None; 4]; rows.len()];
        for (slot, spare) in spare_slots.into_iter().zip(&self.spare) {
            if let (Some((row, column)), Some(spare)) = (slot, spare.as_deref()) {
                if spare.len() != 19 || spare.contains(['\r', '\n']) {
                    return Err(invalid("a spare field is outside the RINEX column width"));
                }
                row_spares[row][column] = Some(spare);
            }
        }
        let mut formatted = Vec::with_capacity(rows.len());
        for (row, spares) in rows.into_iter().zip(row_spares) {
            let mut line = String::with_capacity(80);
            line.push_str("    ");
            for (value, spare) in row.into_iter().zip(spares) {
                if let Some(spare) = spare {
                    line.push_str(spare);
                } else if let Some(value) = value {
                    push_d19_12(&mut line, value);
                } else {
                    line.push_str("                   ");
                }
            }
            formatted.push(line);
        }
        let token = self.message.rinex_token();
        let text = format!(
            "> EPH {} {token}\n{clock}\n{}\n",
            self.satellite_id,
            formatted.join("\n")
        );
        Self::from_rinex(&text).map_err(|_| invalid("invalid modern broadcast fields"))?;
        Ok(text)
    }
}

fn bad_field(sat: &str, field: &'static str) -> NavParseError {
    NavParseError::BadField {
        satellite: sat.to_string(),
        field,
    }
}

fn decode(
    body: &[&str],
    satellite_id: GnssSatelliteId,
    message: ModernNavMessage,
    sat: &str,
) -> Result<ModernBroadcastRecord, NavParseError> {
    let raw = |index| raw_record_field(body, Layout::V3, index);
    let optional = |index, name| {
        if raw(index).trim().is_empty() {
            Ok(None)
        } else {
            validate::strict_f64(raw(index), name)
                .ok()
                .filter(|&value| super::write::d19_12_representable(value))
                .map(Some)
                .ok_or_else(|| bad_field(sat, name))
        }
    };
    let required = |index, name| optional(index, name)?.ok_or_else(|| bad_field(sat, name));
    let integer = |index, name, min, max| -> Result<Option<i16>, NavParseError> {
        optional(index, name)?
            .map(|v| {
                if v.trunc() == v && v >= f64::from(min) && v <= f64::from(max) {
                    Ok(v as i16)
                } else {
                    Err(bad_field(sat, name))
                }
            })
            .transpose()
    };
    let unsigned = |index, name, max| -> Result<Option<u8>, NavParseError> {
        Ok(integer(index, name, 0, max)?.map(|value| value as u8))
    };
    let spare = |index| -> Result<Option<String>, NavParseError> {
        let value = raw(index);
        if value.trim().is_empty() {
            return Ok(None);
        }
        if value.len() > 19 || value.contains(['\r', '\n']) {
            return Err(bad_field(sat, "spare"));
        }
        let mut padded = String::with_capacity(19);
        padded.push_str(value);
        while padded.len() < 19 {
            padded.push(' ');
        }
        Ok(Some(padded))
    };
    let clock_epoch = parse_record_epoch(
        body[0],
        Layout::V3,
        sat,
        "toc epoch",
        validate::CivilSecondPolicy::Continuous,
    )?;
    let scale = message.time_scale();
    let (week, toc_sow) = epoch_week_tow(&clock_epoch, scale, sat, "toc epoch")?;
    let toc = GnssWeekTow::new(scale, week, toc_sow).map_err(|_| bad_field(sat, "toc"))?;
    let toe_sow = if message == ModernNavMessage::NavicL1 {
        toc_sow
    } else {
        required(11, "toe")?
    };
    if !(0.0..crate::constants::SECONDS_PER_WEEK).contains(&toe_sow) {
        return Err(bad_field(sat, "toe"));
    }
    let delta = toc_sow - toe_sow;
    let toe_week_offset = i32::from(delta > crate::constants::HALF_WEEK_S)
        - i32::from(delta < -crate::constants::HALF_WEEK_S);
    let toe_week = week
        .checked_add_signed(toe_week_offset)
        .ok_or_else(|| bad_field(sat, "toe week"))?;
    let toe = GnssWeekTow::new(scale, toe_week, toe_sow).map_err(|_| bad_field(sat, "toe"))?;
    let clock = ClockPolynomial {
        af0: required(0, "af0")?,
        af1: required(1, "af1")?,
        af2: required(2, "af2")?,
        toc_sow,
    };
    let elements = KeplerianElements {
        crs: required(4, "crs")?,
        delta_n: required(5, "delta n0")?,
        m0: required(6, "m0")?,
        cuc: required(7, "cuc")?,
        e: required(8, "eccentricity")?,
        cus: required(9, "cus")?,
        sqrt_a: required(10, "sqrt A0")?,
        toe_sow,
        cic: required(12, "cic")?,
        omega0: required(13, "omega0")?,
        cis: required(14, "cis")?,
        i0: required(15, "i0")?,
        crc: required(16, "crc")?,
        omega: required(17, "omega")?,
        omega_dot: required(18, "omega dot")?,
        idot: required(19, "idot")?,
    };

    let (parameters, health, transmission, spares) = if message == ModernNavMessage::NavicL1 {
        let fields = NavicL1Fields {
            iodec: unsigned(11, "IODEC", 15)?,
            urai: integer(23, "URAI", -16, 15)?.map(|value| value as i8),
            rsf: unsigned(22, "RSF", 1)?,
            tgd_l1p_l5_s: optional(25, "TGD L1P-L5")?,
            tgd_s_l5_s: optional(26, "TGD S-L5")?,
            isc_s_l1p_s: optional(27, "ISC S(L1P)")?,
            isc_l1d_l1p_s: optional(28, "ISC L1D(L1P)")?,
            isc_l1p_s_s: optional(29, "ISC L1P(S)")?,
            isc_l1d_s_s: optional(30, "ISC L1D(S)")?,
        };
        (
            ModernNavParameters::Navic(fields),
            unsigned(24, "health", 1)?,
            31,
            [spare(21)?, None, None],
        )
    } else {
        let satellite_type = unsigned(21, "satellite type", 3)?
            .map(|code| {
                BeidouSatelliteType::from_code(code).ok_or_else(|| bad_field(sat, "satellite type"))
            })
            .transpose()?;
        let cnv3 = message == ModernNavMessage::BeidouCnav3;
        if cnv3 && satellite_type == Some(BeidouSatelliteType::Geo) {
            return Err(bad_field(sat, "CNV3 satellite type"));
        }
        let status = if cnv3 { 27 } else { 31 };
        let sisai = |index, name| -> Result<Option<i8>, NavParseError> {
            Ok(integer(index, name, -128, 127)?.map(|value| value as i8))
        };
        let mut fields = BeidouCnavFields {
            satellite_type,
            top_sow: optional(22, "top")?,
            sisai: [
                sisai(23, "SISAI OE")?,
                sisai(24, "SISAI OCB")?,
                sisai(25, "SISAI OC1")?,
                sisai(26, "SISAI OC2")?,
            ],
            sismai: integer(status, "SISMAI", -1, 15)?.map(|value| value as i8),
            integrity: unsigned(
                status + 2,
                "integrity",
                if message == ModernNavMessage::BeidouCnav2 {
                    63
                } else {
                    7
                },
            )?,
            ..BeidouCnavFields::default()
        };
        let spares = if cnv3 {
            fields.tgd_b2bi_s = optional(30, "TGD B2bI")?;
            [None, None, None]
        } else {
            fields.tgd_b1cp_s = optional(29, "TGD B1Cp")?;
            fields.tgd_b2ap_s = optional(30, "TGD B2ap")?;
            fields.iodc = integer(34, "IODC", 0, 1023)?.map(|value| value as u16);
            fields.iode = unsigned(38, "IODE", 255)?;
            let spare_isc = if message == ModernNavMessage::BeidouCnav1 {
                fields.isc_b1cd_s = optional(27, "ISC B1Cd")?;
                28
            } else {
                fields.isc_b2ad_s = optional(28, "ISC B2ad")?;
                27
            };
            [spare(spare_isc)?, spare(36)?, spare(37)?]
        };
        (
            ModernNavParameters::Beidou(fields),
            unsigned(status + 1, "health", 3)?,
            status + 4,
            spares,
        )
    };

    Ok(ModernBroadcastRecord {
        satellite_id,
        message,
        clock_epoch,
        toc,
        toe,
        elements,
        clock,
        adot_m_s: optional(3, "ADOT")?,
        delta_n_dot_rad_s2: optional(20, "delta n0 dot")?,
        health,
        stated_transmission_time_sow: optional(transmission, "transmission time")?,
        parameters,
        spare: spares,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::rinex_nav::{encode_nav_file, parse_nav_file, NavEntry, NavFile};

    const BEIDOU: &str = include_str!("../../tests/fixtures/rinex_nav_modern/beidou.rnx");
    const NAVIC: &str = include_str!("../../tests/fixtures/rinex_nav_modern/navic.rnx");

    #[test]
    fn modern_navigation_read_and_write() {
        for (source, count) in [(BEIDOU, 6), (NAVIC, 1)] {
            let file = parse_nav_file(source).unwrap();
            let records: Vec<_> = file.modern_ephemerides().collect::<Result<_, _>>().unwrap();
            assert_eq!(records.len(), count);
            assert_eq!(encode_nav_file(&file).unwrap(), source);
            let mut written = NavFile::new(file.header);
            for record in &records {
                written
                    .entries
                    .push(NavEntry::from_modern_ephemeris(record).unwrap());
            }
            let encoded = encode_nav_file(&written).unwrap();
            let reparsed = parse_nav_file(&encoded).unwrap();
            assert_eq!(
                reparsed
                    .modern_ephemerides()
                    .collect::<Result<Vec<_>, _>>()
                    .unwrap(),
                records
            );
        }
        let file = parse_nav_file(NAVIC).unwrap();
        let record = file.modern_ephemerides().next().unwrap().unwrap();
        let ModernNavParameters::Navic(fields) = record.parameters else {
            panic!("expected a NavIC L1 ephemeris")
        };
        assert_eq!(fields.iodec, Some(7));
        assert_eq!(fields.rsf, Some(1));
        assert_eq!(fields.tgd_l1p_l5_s, None);
        assert_eq!(fields.isc_l1d_l1p_s, None);
        assert_eq!(fields.isc_l1p_s_s, Some(6.984919309616e-9));
    }

    #[test]
    fn modern_navigation_invalid_and_missing_fields() {
        let file = parse_nav_file(BEIDOU).unwrap();
        let entry = file
            .entries
            .iter()
            .find(|entry| {
                entry
                    .text
                    .first()
                    .is_some_and(|line| line == "> EPH C19 CNV1")
            })
            .unwrap();
        let mut lines = entry.text.clone();
        lines.pop();
        assert!(matches!(
            ModernBroadcastRecord::from_rinex(&lines.join("\n")),
            Err(NavParseError::TruncatedRecord(_))
        ));
        let mut lines = entry.text.clone();
        lines[6].replace_range(42..61, " 0.000000000000e+00");
        assert!(matches!(
            ModernBroadcastRecord::from_rinex(&lines.join("\n")),
            Err(NavParseError::BadField {
                field: "satellite type",
                ..
            })
        ));
        lines[6].replace_range(42..61, "                   ");
        lines[8].replace_range(4..23, "                   ");
        let record = ModernBroadcastRecord::from_rinex(&lines.join("\n")).unwrap();
        let ModernNavParameters::Beidou(fields) = record.parameters else {
            panic!("expected a BeiDou CNAV ephemeris")
        };
        assert_eq!(fields.satellite_type, None);
        assert_eq!(fields.isc_b1cd_s, None);
        assert_eq!(fields.isc_b2ad_s, None);
        assert_eq!(fields.iode, Some(0));
        assert_eq!(fields.iodc, Some(0));
    }

    #[test]
    fn modern_navigation_to_rinex_rejects_non_finite_negative_second_and_utf8_spare() {
        use crate::rinex_nav::NavWriteError;

        let file = parse_nav_file(BEIDOU).unwrap();
        let base = file.modern_ephemerides().next().unwrap().unwrap();

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut bad_clock = base.clone();
            bad_clock.clock.af0 = bad;
            assert!(matches!(
                bad_clock.to_rinex(),
                Err(NavWriteError::NotRepresentable { .. })
            ));

            let mut bad_orbit = base.clone();
            bad_orbit.elements.crs = bad;
            assert!(matches!(
                bad_orbit.to_rinex(),
                Err(NavWriteError::NotRepresentable { .. })
            ));

            let mut bad_rate = base.clone();
            bad_rate.adot_m_s = Some(bad);
            assert!(matches!(
                bad_rate.to_rinex(),
                Err(NavWriteError::NotRepresentable { .. })
            ));
        }

        for bad_second in [-1.0, -60.0, 60.0, f64::NAN, f64::INFINITY] {
            let mut bad_epoch = base.clone();
            bad_epoch.clock_epoch.second = bad_second;
            assert!(
                matches!(
                    bad_epoch.to_rinex(),
                    Err(NavWriteError::NotRepresentable { .. })
                ),
                "expected rejection for second = {bad_second}"
            );
        }

        let entry = file
            .entries
            .iter()
            .find(|entry| {
                entry
                    .text
                    .first()
                    .is_some_and(|line| line == "> EPH C19 CNV1")
            })
            .unwrap();
        let mut lines = entry.text.clone();
        lines[10] = format!(
            "     1.800000000000e+01é{:17}é{:17} 7.000000000000e+00",
            "", ""
        );
        let record = ModernBroadcastRecord::from_rinex(&lines.join("\n")).unwrap();
        let ModernNavParameters::Beidou(fields) = record.parameters else {
            panic!("expected a BeiDou CNAV ephemeris");
        };
        assert_eq!(fields.iode, Some(7));
        let encoded = record.to_rinex().unwrap();
        let reparsed = ModernBroadcastRecord::from_rinex(&encoded).unwrap();
        assert_eq!(reparsed, record);
        let ModernNavParameters::Beidou(reparsed_fields) = reparsed.parameters else {
            panic!("expected a BeiDou CNAV ephemeris");
        };
        assert_eq!(reparsed_fields.iode, Some(7));
    }
}
