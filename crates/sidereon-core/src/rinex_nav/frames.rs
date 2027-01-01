//! RINEX 4 system time offset (`> STO`), Earth orientation (`> EOP`) and ionosphere
//! (`> ION`) frames.

use crate::ephemeris_types::{
    BroadcastIonosphere, KlobucharArea, KlobucharCoeffs, NavicL1Klobuchar,
};
use crate::format::columns::raw_field;
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::ionex::GalileoNequickCoeffs;
use crate::validate;

use super::version::RINEX_4_02;
use super::{
    check_extra_lines, parse_f64, parse_record_epoch, record_fields, Decoded, IonoCorrections,
    KlobucharAlphaBeta, Layout, NavEpoch, NavParseError, NavVersion,
};

/// A RINEX 4 system time offset frame (`> STO SV MSG`).
#[derive(Debug, Clone, PartialEq)]
pub struct SystemTimeOffset {
    /// The satellite that transmitted the parameters. The number is 0 where the marker
    /// states only the system, as `> STO R   FDMA`; see [`Self::satellite`].
    pub satellite_id: GnssSatelliteId,
    /// The message token of the frame marker.
    pub message_token: String,
    /// Reference epoch of the offset polynomial, as stated.
    pub reference_epoch: NavEpoch,
    /// Time offset type (`GPUT`, `GAUT`, `GAGP`, ...), trimmed.
    pub offset_code: String,
    /// SBAS provider identifier, when stated.
    pub sbas_id: Option<String>,
    /// UTC identifier (`UTC(USNO)`, `UTCGAL`, ...), when stated.
    pub utc_id: Option<String>,
    /// Transmission time of message, seconds of week.
    pub transmission_time_sow: f64,
    /// `a0`, seconds.
    pub a0_s: f64,
    /// `a1`, seconds per second; `None` when blank.
    pub a1_s_s: Option<f64>,
    /// `a2`, seconds per second squared; `None` when blank.
    pub a2_s_s2: Option<f64>,
}

impl SystemTimeOffset {
    /// The satellite that transmitted the parameters, or `None` where the frame marker
    /// states only its system.
    pub fn satellite(&self) -> Option<GnssSatelliteId> {
        stated_satellite(self.satellite_id)
    }

    /// Transmission time of message in seconds of week, or `None` when stated as
    /// not known (`.9999E+09`).
    pub fn known_transmission_time_sow(&self) -> Option<f64> {
        Some(self.transmission_time_sow)
            .filter(|value| !super::is_unknown_transmission_time_s(*value))
    }
}

/// A RINEX 4 Earth orientation frame (`> EOP SV MSG`).
#[derive(Debug, Clone, PartialEq)]
pub struct EarthOrientation {
    /// The satellite that transmitted the parameters. The number is 0 where the marker
    /// states only the system, as `> EOP J   CNVX`; see [`Self::satellite`].
    pub satellite_id: GnssSatelliteId,
    /// The message token of the frame marker.
    pub message_token: String,
    /// Reference epoch of the parameters, as stated.
    pub reference_epoch: NavEpoch,
    /// Pole x (arcseconds), its rate (arcseconds/day) and its rate of change
    /// (arcseconds/day²); a blank rate term is `None`.
    pub xp: [Option<f64>; 3],
    /// Pole y (arcseconds), its rate (arcseconds/day) and its rate of change
    /// (arcseconds/day²); a blank rate term is `None`.
    pub yp: [Option<f64>; 3],
    /// Transmission time of message, seconds of week.
    pub transmission_time_sow: f64,
    /// UT1 - UTC (seconds), its rate (seconds/day) and its rate of change
    /// (seconds/day²); a blank rate term is `None`.
    pub dut1: [Option<f64>; 3],
}

impl EarthOrientation {
    /// The satellite that transmitted the parameters, or `None` where the frame marker
    /// states only its system.
    pub fn satellite(&self) -> Option<GnssSatelliteId> {
        stated_satellite(self.satellite_id)
    }

    /// Transmission time of message in seconds of week, or `None` when stated as
    /// not known (`.9999E+09`).
    pub fn known_transmission_time_sow(&self) -> Option<f64> {
        Some(self.transmission_time_sow)
            .filter(|value| !super::is_unknown_transmission_time_s(*value))
    }
}

/// The model of a RINEX 4 ionosphere frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IonosphereModel {
    /// Klobuchar coefficients: GPS and QZSS `LNAV` and `CNVX`, BeiDou `D1D2`, NavIC
    /// `LNAV` and `L1NV` with the subtype `KLOB`, which states the area of its set
    /// ([`IonosphereFrame::area`]). QZSS states the area of its set: as the ninth value
    /// up to RINEX 4.01, and as the subtype `WIDE` or `JAPN` in the frame marker from
    /// RINEX 4.02 on.
    Klobuchar {
        /// The alpha and beta coefficients.
        coefficients: KlobucharAlphaBeta,
        /// The region code: the ninth value, as stated, or 0 for `WIDE` and 1 for `JAPN`.
        /// `None` is the wide area too in a QZSS frame up to RINEX 4.01. From RINEX 4.02
        /// on it is a QZSS frame without a subtype, which states no area: no solve reads
        /// the set. The writer states the code as the version of the file does.
        region_code: Option<f64>,
    },
    /// Galileo NeQuick-G coefficients (`IFNV`) and disturbance flags.
    NequickG {
        /// `ai0`, `ai1`, `ai2`.
        coefficients: GalileoNequickCoeffs,
        /// The disturbance flags, as stated.
        disturbance_flags: Option<f64>,
    },
    /// BeiDou global ionospheric model coefficients `alpha1..alpha9` (`CNVX`).
    Bdgim([f64; 9]),
}

/// A RINEX 4 ionosphere frame (`> ION SV MSG`).
#[derive(Debug, Clone, PartialEq)]
pub struct IonosphereFrame {
    /// The satellite that transmitted the parameters. The number is 0 where the marker
    /// states only the system, as `> ION I   L1NV KLOB`; see [`Self::satellite`].
    pub satellite_id: GnssSatelliteId,
    /// The message token of the frame marker.
    pub message_token: String,
    /// Transmission epoch, as stated, in the system's time scale.
    pub transmission_epoch: NavEpoch,
    /// The frame's values in order, `None` for a blank field; trailing blanks are not
    /// listed.
    pub values: Vec<Option<f64>>,
    /// The model the values form.
    pub model: IonosphereModel,
}

/// The marker's satellite field for a system without a satellite number.
pub(super) const NO_SATELLITE_NUMBER: u8 = 0;

/// `satellite`, or `None` where the frame marker states only its system.
fn stated_satellite(satellite: GnssSatelliteId) -> Option<GnssSatelliteId> {
    (satellite.prn != NO_SATELLITE_NUMBER).then_some(satellite)
}

/// `satellite` as a frame marker states it: `G01`, or the letter and two blanks where
/// there is no number.
pub(super) fn marker_satellite(satellite: GnssSatelliteId) -> String {
    if satellite.prn == NO_SATELLITE_NUMBER {
        format!("{}  ", satellite.system.letter())
    } else {
        satellite.to_string()
    }
}

/// The RINEX 4 message token of NavIC on L1, and its ionosphere subtypes.
const NAVIC_L1: &str = "L1NV";
const NAVIC_KLOBUCHAR: &str = "KLOB";
const NAVIC_NEQUICK: &str = "NEQN";

/// Where the alpha coefficients and the area of an `L1NV KLOB` frame begin among its
/// values: its first line has the issue of data and two blanks.
const NAVIC_L1_ALPHA: usize = 3;
const NAVIC_L1_AREA: usize = 11;

impl IonosphereFrame {
    /// The satellite that transmitted the parameters, or `None` where the frame marker
    /// states only its system.
    pub fn satellite(&self) -> Option<GnssSatelliteId> {
        stated_satellite(self.satellite_id)
    }

    /// The area an `L1NV KLOB` frame states for its set. `None` for the other frames and
    /// where a limit is blank.
    pub fn area(&self) -> Option<KlobucharArea> {
        if !self.is_navic_l1() {
            return None;
        }
        let limit = |index: usize| self.values.get(NAVIC_L1_AREA + index).copied().flatten();
        Some(KlobucharArea::new(
            [limit(0)?, limit(1)?],
            [limit(2)?, limit(3)?],
        ))
    }

    /// The issue of data (`IODK`) of an `L1NV KLOB` frame. `None` for the other frames.
    pub fn issue_of_data(&self) -> Option<f64> {
        self.values
            .first()
            .copied()
            .flatten()
            .filter(|_| self.is_navic_l1())
    }

    pub(super) fn is_navic_l1(&self) -> bool {
        self.satellite_id.system == GnssSystem::Navic && self.message_token == NAVIC_L1
    }

    /// Whether the marker of this frame states the area of its set from RINEX 4.02 on.
    pub(super) fn has_a_region_subtype(&self) -> bool {
        self.satellite_id.system == GnssSystem::Qzss && self.message_token == "CNVX"
    }

    /// The subtype the writer puts after the message token.
    pub(super) fn subtype(&self) -> &'static str {
        match self.model {
            IonosphereModel::Klobuchar { .. } if self.is_navic_l1() => NAVIC_KLOBUCHAR,
            // The area of a QZSS set that is not among the values was the subtype.
            IonosphereModel::Klobuchar {
                region_code: Some(code),
                ..
            } if self.values.len() < 9 && self.has_a_region_subtype() => match code {
                QZSS_WIDE_AREA => "WIDE",
                QZSS_JAPAN_AREA => "JAPN",
                _ => "",
            },
            _ => "",
        }
    }

    /// The transmission epoch in GPS time, seconds since J2000 (BDT is GPS time less 14
    /// s; Galileo, QZSS and NavIC time run on GPS time).
    pub fn transmission_gpst_j2000_s(&self) -> f64 {
        let offset = if self.satellite_id.system == GnssSystem::BeiDou {
            crate::constants::GPST_MINUS_BDT_S
        } else {
            0.0
        };
        self.transmission_epoch.j2000_s() + offset
    }

    /// Put this frame's coefficients in the set of its system. A Klobuchar set of zeros
    /// counts as not transmitted, and that of an `L1NV` frame has no place here: it holds
    /// in the area it states.
    pub(crate) fn apply_to(&self, iono: &mut IonoCorrections) {
        match self.model {
            IonosphereModel::Klobuchar { coefficients, .. }
                if coefficients.is_zero() || self.is_navic_l1() => {}
            IonosphereModel::Klobuchar { coefficients, .. } => match self.satellite_id.system {
                GnssSystem::Gps => iono.gps = Some(coefficients),
                GnssSystem::Qzss => iono.qzss = Some(coefficients),
                GnssSystem::BeiDou => iono.beidou = Some(coefficients),
                GnssSystem::Navic => iono.navic = Some(coefficients),
                _ => {}
            },
            IonosphereModel::NequickG {
                coefficients,
                disturbance_flags,
            } => {
                iono.galileo = Some(coefficients);
                iono.galileo_disturbance_flags = disturbance_flags;
            }
            IonosphereModel::Bdgim(coefficients) => iono.beidou_bdgim = Some(coefficients),
        }
    }
}

/// Put `frames` in transmission order, frames transmitted at the same instant in file
/// order, the order [`ionosphere_in_effect`] reads them in.
pub(crate) fn sort_by_transmission(frames: &mut [IonosphereFrame]) {
    frames.sort_by(|a, b| {
        a.transmission_gpst_j2000_s()
            .total_cmp(&b.transmission_gpst_j2000_s())
    });
}

/// The broadcast ionosphere coefficients in effect at `t_gpst_j2000_s` (GPS time,
/// seconds past J2000): the header's sets, each replaced by the `> ION` frame of its
/// system and model transmitted latest at or before the epoch. With no epoch, every
/// frame counts, so each set is the latest transmitted. `frames` are in the order
/// [`sort_by_transmission`] puts them in. A set no header row and no frame transmitted
/// by the epoch states is `None`. A Klobuchar set of eight zeros, in a header row or a
/// frame, counts as not transmitted. Zeros of `GAL` do not: with them the Galileo
/// receiver algorithm takes the default ionisation level 63.7.
pub(crate) fn ionosphere_in_effect(
    header: IonoCorrections,
    frames: &[IonosphereFrame],
    t_gpst_j2000_s: Option<f64>,
) -> IonoCorrections {
    let mut iono = header;
    for set in [
        &mut iono.gps,
        &mut iono.beidou,
        &mut iono.qzss,
        &mut iono.navic,
    ] {
        *set = set.filter(|set| !set.is_zero());
    }
    for frame in frames
        .iter()
        .take_while(|frame| t_gpst_j2000_s.is_none_or(|t| frame.transmission_gpst_j2000_s() <= t))
    {
        frame.apply_to(&mut iono);
    }
    iono
}

/// The sets a solve reads, each with the GPS time it is in effect from: those of the
/// header from the start, then one entry for each frame of `frames` that changes them.
/// The sets are those of [`ionosphere_in_effect`], with the QZSS sets by the area their
/// frame states. A QZSS frame of a file of `version` that states none is for the wide area
/// up to RINEX 4.01 and enters no set from 4.02 on.
pub(crate) fn broadcast_ionosphere_sets(
    header: &IonoCorrections,
    frames: &[IonosphereFrame],
    version: NavVersion,
) -> Vec<(f64, BroadcastIonosphere)> {
    let klobuchar = |set: KlobucharAlphaBeta| {
        (!set.is_zero()).then_some(KlobucharCoeffs {
            alpha: set.alpha,
            beta: set.beta,
        })
    };
    let mut sets = BroadcastIonosphere {
        gps: header.gps.and_then(klobuchar),
        beidou: header.beidou.and_then(klobuchar),
        navic: header.navic.and_then(klobuchar),
        galileo: header.galileo,
        ..BroadcastIonosphere::default()
    };
    let mut in_effect = vec![(f64::NEG_INFINITY, sets)];
    for frame in frames {
        let before = sets;
        match frame.model {
            IonosphereModel::Klobuchar {
                coefficients,
                region_code,
            } => {
                if frame.is_navic_l1() {
                    let stated = klobuchar(coefficients).zip(frame.area());
                    if let Some((coefficients, area)) = stated {
                        sets.navic_l1 = Some(NavicL1Klobuchar::new(coefficients, area));
                    }
                    if sets != before {
                        in_effect.push((frame.transmission_gpst_j2000_s(), sets));
                    }
                    continue;
                }
                let set = match frame.satellite_id.system {
                    GnssSystem::Gps => &mut sets.gps,
                    GnssSystem::BeiDou => &mut sets.beidou,
                    GnssSystem::Navic => &mut sets.navic,
                    GnssSystem::Qzss => match region_code {
                        None if version < RINEX_4_02 => &mut sets.qzss_wide_area,
                        Some(QZSS_WIDE_AREA) => &mut sets.qzss_wide_area,
                        Some(QZSS_JAPAN_AREA) => &mut sets.qzss_japan_area,
                        None | Some(_) => continue,
                    },
                    _ => continue,
                };
                *set = klobuchar(coefficients).or(*set);
            }
            IonosphereModel::NequickG { coefficients, .. } => sets.galileo = Some(coefficients),
            IonosphereModel::Bdgim(_) => {}
        }
        if sets != before {
            in_effect.push((frame.transmission_gpst_j2000_s(), sets));
        }
    }
    in_effect
}

/// The region codes of a RINEX 4 QZSS ionosphere frame (RINEX 4.01, table A32), for which
/// RINEX 4.02 has the subtypes `WIDE` and `JAPN` (table A35).
pub(super) const QZSS_WIDE_AREA: f64 = 0.0;
pub(super) const QZSS_JAPAN_AREA: f64 = 1.0;

fn optional_text(line: &str, start: usize, end: usize) -> Option<String> {
    let value = raw_field(line, start, end).trim();
    (!value.is_empty()).then(|| value.to_string())
}

/// The numeric fields of a frame body, by position, with a non-blank field that does
/// not read refused.
fn frame_values(
    body: &[&str],
    sat: &str,
    field: &'static str,
) -> Result<Vec<Option<f64>>, NavParseError> {
    let values = record_fields(body, Layout::V3);
    for (index, value) in values.iter().enumerate() {
        if value.is_none()
            && !super::raw_record_field(body, Layout::V3, index)
                .trim()
                .is_empty()
        {
            return Err(NavParseError::BadField {
                satellite: sat.to_string(),
                field,
            });
        }
    }
    Ok(values)
}

/// `> STO`: the reference epoch, offset type, SBAS and UTC identifiers, then the
/// transmission time and `a0`, `a1`, `a2`.
pub(crate) fn parse_sto_frame(
    body: &[&str],
    satellite_id: GnssSatelliteId,
    sat: &str,
    message_token: &str,
) -> Result<Decoded<SystemTimeOffset>, NavParseError> {
    const FIELD: &str = "system time offset";
    if body.len() < 2 {
        return Err(NavParseError::TruncatedRecord(sat.to_string()));
    }
    let bad = || NavParseError::BadField {
        satellite: sat.to_string(),
        field: FIELD,
    };
    let mut departures = Vec::new();
    check_extra_lines(body, 2, sat, &mut departures);
    let reference_epoch = parse_record_epoch(
        body[0],
        Layout::V3,
        sat,
        FIELD,
        validate::CivilSecondPolicy::Continuous,
    )?;
    let offset_code = optional_text(body[0], 24, 42).ok_or_else(bad)?;
    let line = body[1];
    let optional = |start: usize, end: usize| -> Result<Option<f64>, NavParseError> {
        if raw_field(line, start, end).trim().is_empty() {
            return Ok(None);
        }
        parse_f64(line, start, end).map(Some).ok_or_else(bad)
    };
    Ok(Decoded {
        value: SystemTimeOffset {
            satellite_id,
            message_token: message_token.to_string(),
            reference_epoch,
            offset_code,
            sbas_id: optional_text(body[0], 43, 61),
            utc_id: optional_text(body[0], 62, 80),
            transmission_time_sow: optional(4, 23)?.ok_or_else(bad)?,
            a0_s: optional(23, 42)?.ok_or_else(bad)?,
            a1_s_s: optional(42, 61)?,
            a2_s_s2: optional(61, 80)?,
        },
        departures,
    })
}

/// `> EOP`: the reference epoch with pole x and its rates, pole y and its rates, then
/// the transmission time with UT1 - UTC and its rates.
pub(crate) fn parse_eop_frame(
    body: &[&str],
    satellite_id: GnssSatelliteId,
    sat: &str,
    message_token: &str,
) -> Result<Decoded<EarthOrientation>, NavParseError> {
    const FIELD: &str = "earth orientation";
    if body.len() < 3 {
        return Err(NavParseError::TruncatedRecord(sat.to_string()));
    }
    let bad = || NavParseError::BadField {
        satellite: sat.to_string(),
        field: FIELD,
    };
    let mut departures = Vec::new();
    check_extra_lines(body, 3, sat, &mut departures);
    let reference_epoch = parse_record_epoch(
        body[0],
        Layout::V3,
        sat,
        FIELD,
        validate::CivilSecondPolicy::Continuous,
    )?;
    let values = frame_values(&body[..3], sat, FIELD)?;
    let get = |index: usize| values.get(index).copied().flatten();
    // data[] order: line 1 fields 0-2 (x), line 2 fields 3-6 (blank, y), line 3 fields
    // 7-10 (t_tm, dUT1).
    if get(0).is_none() || get(4).is_none() || get(8).is_none() {
        return Err(bad());
    }
    Ok(Decoded {
        value: EarthOrientation {
            satellite_id,
            message_token: message_token.to_string(),
            reference_epoch,
            xp: [get(0), get(1), get(2)],
            yp: [get(4), get(5), get(6)],
            transmission_time_sow: get(7).ok_or_else(bad)?,
            dut1: [get(8), get(9), get(10)],
        },
        departures,
    })
}

/// `> ION`: the transmission epoch and the model's values. `Ok(None)` for a system
/// and message this crate has no model for, which is kept as text only.
pub(crate) fn parse_ion_frame(
    body: &[&str],
    satellite_id: GnssSatelliteId,
    sat: &str,
    message_token: &str,
    subtype: &str,
) -> Result<Option<Decoded<IonosphereFrame>>, NavParseError> {
    const FIELD: &str = "ionospheric correction";
    enum Kind {
        Klobuchar,
        NavicL1Klobuchar,
        Nequick,
        Bdgim,
    }
    let kind = match (satellite_id.system, message_token) {
        (GnssSystem::Gps | GnssSystem::Qzss, "LNAV" | "CNVX")
        | (GnssSystem::BeiDou, "D1D2")
        | (GnssSystem::Navic, "LNAV") => Kind::Klobuchar,
        (GnssSystem::Navic, NAVIC_L1) if subtype == NAVIC_KLOBUCHAR => Kind::NavicL1Klobuchar,
        (GnssSystem::Galileo, "IFNV") => Kind::Nequick,
        (GnssSystem::BeiDou, "CNVX") => Kind::Bdgim,
        _ => return Ok(None),
    };
    // Lines the model's values fill: three on the first line, four on each next one.
    let (value_count, lines) = match kind {
        Kind::Klobuchar => (9, 3),
        Kind::NavicL1Klobuchar => (NAVIC_L1_AREA + 4, 4),
        Kind::Nequick => (4, 2),
        Kind::Bdgim => (9, 3),
    };
    if body.is_empty() {
        return Err(NavParseError::TruncatedRecord(sat.to_string()));
    }
    let bad = || NavParseError::BadField {
        satellite: sat.to_string(),
        field: FIELD,
    };
    let mut departures = Vec::new();
    check_extra_lines(body, lines, sat, &mut departures);
    let transmission_epoch = parse_record_epoch(
        body[0],
        Layout::V3,
        sat,
        FIELD,
        validate::CivilSecondPolicy::Continuous,
    )?;
    let used = &body[..lines.min(body.len())];
    let mut values = frame_values(used, sat, FIELD)?;
    values.truncate(value_count);
    while values.last().is_some_and(Option::is_none) {
        values.pop();
    }
    let need = |index: usize| values.get(index).copied().flatten().ok_or_else(bad);
    let model = match kind {
        Kind::Klobuchar => IonosphereModel::Klobuchar {
            coefficients: KlobucharAlphaBeta {
                alpha: [need(0)?, need(1)?, need(2)?, need(3)?],
                beta: [need(4)?, need(5)?, need(6)?, need(7)?],
            },
            region_code: values.get(8).copied().flatten().or(match subtype {
                "WIDE" => Some(QZSS_WIDE_AREA),
                "JAPN" => Some(QZSS_JAPAN_AREA),
                _ => None,
            }),
        },
        Kind::NavicL1Klobuchar => {
            let four = |first: usize| -> Result<[f64; 4], NavParseError> {
                Ok([
                    need(first)?,
                    need(first + 1)?,
                    need(first + 2)?,
                    need(first + 3)?,
                ])
            };
            IonosphereModel::Klobuchar {
                coefficients: KlobucharAlphaBeta {
                    alpha: four(NAVIC_L1_ALPHA)?,
                    beta: four(NAVIC_L1_ALPHA + 4)?,
                },
                region_code: None,
            }
        }
        Kind::Nequick => IonosphereModel::NequickG {
            coefficients: GalileoNequickCoeffs {
                ai0: need(0)?,
                ai1: need(1)?,
                ai2: need(2)?,
            },
            disturbance_flags: values.get(3).copied().flatten(),
        },
        Kind::Bdgim => {
            let mut alpha = [0.0; 9];
            for (index, slot) in alpha.iter_mut().enumerate() {
                *slot = need(index)?;
            }
            IonosphereModel::Bdgim(alpha)
        }
    };
    Ok(Some(Decoded {
        value: IonosphereFrame {
            satellite_id,
            message_token: message_token.to_string(),
            transmission_epoch,
            values,
            model,
        },
        departures,
    }))
}

/// One region of a [`NavicNequick`] frame.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct NavicNequickRegion {
    /// `a0` (sfu), `a1` (sfu/deg) and `a2` (sfu/deg²) of the effective ionisation level
    /// `a0 + a1 μ + a2 μ²` at the modified dip latitude `μ` in degrees.
    pub coefficients: [f64; 3],
    /// The disturbance flag as stated: 0 warns of a large error of the coefficients.
    pub disturbance_flag: Option<f64>,
    /// The least and the greatest longitude of the region, degrees.
    pub longitude_deg: [f64; 2],
    /// The least and the greatest modified dip latitude of the region, degrees.
    pub modip_deg: [f64; 2],
}

impl NavicNequickRegion {
    /// A region without a disturbance flag.
    pub const fn new(coefficients: [f64; 3], longitude_deg: [f64; 2], modip_deg: [f64; 2]) -> Self {
        Self {
            coefficients,
            disturbance_flag: None,
            longitude_deg,
            modip_deg,
        }
    }
}

/// A NavIC NeQuick-N ionosphere frame (`> ION I   L1NV NEQN`, RINEX 4.02, table A39).
///
/// The delay of the model is on L5. No solve uses it: the algorithm reads the modified
/// dip latitude from a file of its own.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NavicNequick {
    /// The satellite that transmitted the parameters, where the marker states a number.
    pub satellite: Option<GnssSatelliteId>,
    /// Transmission epoch, as stated, in NavIC time.
    pub transmission_epoch: NavEpoch,
    /// The issue of data (`IODN`).
    pub issue_of_data: Option<f64>,
    /// The three regions in the order of the frame.
    pub regions: [NavicNequickRegion; 3],
}

impl NavicNequick {
    /// A frame that states no satellite number and no issue of data.
    pub const fn new(transmission_epoch: NavEpoch, regions: [NavicNequickRegion; 3]) -> Self {
        Self {
            satellite: None,
            transmission_epoch,
            issue_of_data: None,
            regions,
        }
    }

    /// Whether a marker with this system, message token and subtype has this frame.
    pub(super) fn is_marked(system: Option<GnssSystem>, token: &str, subtype: &str) -> bool {
        system == Some(GnssSystem::Navic) && token == NAVIC_L1 && subtype == NAVIC_NEQUICK
    }

    /// Read the lines after the frame marker.
    pub(super) fn from_body(
        body: &[&str],
        satellite: Option<GnssSatelliteId>,
        sat: &str,
    ) -> Result<Self, NavParseError> {
        const FIELD: &str = "ionospheric correction";
        const LINES: usize = 7;
        if body.len() < LINES {
            return Err(NavParseError::TruncatedRecord(sat.to_string()));
        }
        let epoch = parse_record_epoch(
            body[0],
            Layout::V3,
            sat,
            FIELD,
            validate::CivilSecondPolicy::Continuous,
        )?;
        let values = frame_values(&body[..LINES], sat, FIELD)?;
        let get = |index: usize| values.get(index).copied().flatten();
        let need = |index: usize| {
            get(index).ok_or_else(|| NavParseError::BadField {
                satellite: sat.to_string(),
                field: FIELD,
            })
        };
        let region = |first: usize| -> Result<NavicNequickRegion, NavParseError> {
            Ok(NavicNequickRegion {
                coefficients: [need(first)?, need(first + 1)?, need(first + 2)?],
                disturbance_flag: get(first + 3),
                longitude_deg: [need(first + 4)?, need(first + 5)?],
                modip_deg: [need(first + 6)?, need(first + 7)?],
            })
        };
        Ok(Self {
            satellite,
            transmission_epoch: epoch,
            issue_of_data: get(0),
            regions: [region(3)?, region(11)?, region(19)?],
        })
    }

    /// The frame's values in the order of [`IonosphereFrame::values`].
    pub(super) fn values(&self) -> Vec<Option<f64>> {
        let mut values = vec![self.issue_of_data, None, None];
        for region in &self.regions {
            values.extend(region.coefficients.map(Some));
            values.push(region.disturbance_flag);
            values.extend(region.longitude_deg.map(Some));
            values.extend(region.modip_deg.map(Some));
        }
        values
    }

    /// The frame marker.
    pub(super) fn marker(&self) -> String {
        let satellite = self.satellite.unwrap_or(GnssSatelliteId {
            system: GnssSystem::Navic,
            prn: NO_SATELLITE_NUMBER,
        });
        format!(
            "> ION {} {NAVIC_L1} {NAVIC_NEQUICK}",
            marker_satellite(satellite)
        )
    }
}
