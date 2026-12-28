//! Keplerian RINEX 4 records from Tables A24–A26 and A31.

use crate::astro::time::{model::GnssWeekTow, TimeScale};
use crate::broadcast::{ClockPolynomial, KeplerianElements};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::validate;

use super::{
    epoch_week_tow, is_unknown_transmission_time_s, parse_record_epoch, raw_record_field,
    satellites_match, BeidouSppSignal, Layout, NavEpoch, NavParseError,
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
/// Read these records through [`super::NavFile::modern_ephemerides`], parse
/// one RINEX 4 frame through [`Self::from_rinex`], or build one in code with
/// [`Self::new`].
///
/// ```
/// use sidereon_core::astro::time::{GnssWeekTow, TimeScale};
/// use sidereon_core::ephemeris::{ClockPolynomial, KeplerianElements};
/// use sidereon_core::rinex::nav::{
///     BeidouCnavFields, BeidouSatelliteType, ModernBroadcastRecord, ModernNavMessage,
///     ModernNavParameters, NavEpoch,
/// };
/// use sidereon_core::GnssSystem;
///
/// assert_eq!(
///     ModernNavMessage::from_rinex(GnssSystem::BeiDou, "CNV2"),
///     Some(ModernNavMessage::BeidouCnav2),
/// );
/// assert_eq!(BeidouSatelliteType::Meo.reference_axis_m(), 27_906_100.0);
///
/// let sat = "C19".parse().unwrap();
/// let toc = GnssWeekTow::new(TimeScale::Bdt, 1044, 0.0).unwrap();
/// let epoch = NavEpoch { year: 2026, month: 1, day: 4, hour: 0, minute: 0, second: 0.0 };
/// let elements = KeplerianElements {
///     sqrt_a: 27_906_100.0_f64.sqrt(),
///     e: 0.001,
///     i0: 0.96,
///     omega0: 0.0,
///     omega: 0.0,
///     m0: 0.0,
///     delta_n: 0.0,
///     idot: 0.0,
///     omega_dot: 0.0,
///     cuc: 0.0, cus: 0.0, crc: 0.0, crs: 0.0, cic: 0.0, cis: 0.0,
///     toe_sow: 0.0,
/// };
/// let clock = ClockPolynomial { af0: 0.0, af1: 0.0, af2: 0.0, toc_sow: 0.0 };
/// let mut fields = BeidouCnavFields::new();
/// fields.satellite_type = Some(BeidouSatelliteType::Meo);
/// fields.integrity = Some(0);
/// let mut record = ModernBroadcastRecord::new(
///     sat,
///     ModernNavMessage::BeidouCnav1,
///     epoch,
///     toc,
///     toc,
///     elements,
///     clock,
///     ModernNavParameters::Beidou(fields),
/// )
/// .unwrap();
/// record.adot_m_s = Some(0.0);
/// record.delta_n_dot_rad_s2 = Some(0.0);
/// record.health = Some(0);
/// assert!(record.is_usable());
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
    ///
    /// Refuses records whose satellite system, parameter variant, time scale,
    /// orbit elements, clock polynomial, or message-specific fields do not
    /// belong to `message` or are out of range.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        satellite_id: GnssSatelliteId,
        message: ModernNavMessage,
        clock_epoch: NavEpoch,
        toc: GnssWeekTow,
        toe: GnssWeekTow,
        elements: KeplerianElements,
        clock: ClockPolynomial,
        parameters: ModernNavParameters,
    ) -> crate::Result<Self> {
        let record = Self {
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
        };
        record.validate()?;
        Ok(record)
    }

    fn validate_message_fields(&self) -> Result<(), &'static str> {
        if ModernNavMessage::from_rinex(self.satellite_id.system, self.message.rinex_token())
            != Some(self.message)
        {
            return Err("satellite_id does not belong to message");
        }
        let scale = self.message.time_scale();
        if self.toc.system != scale {
            return Err("toc time scale does not belong to message");
        }
        if self.toe.system != scale {
            return Err("toe time scale does not belong to message");
        }
        match (self.message, self.parameters) {
            (ModernNavMessage::BeidouCnav1, ModernNavParameters::Beidou(f)) => {
                if f.isc_b2ad_s.is_some() {
                    return Err("isc_b2ad_s does not belong to CNV1");
                }
                if f.tgd_b2bi_s.is_some() {
                    return Err("tgd_b2bi_s does not belong to CNV1");
                }
                if f.sismai.is_some_and(|v| !(-1..=15).contains(&v)) {
                    return Err("sismai out of range for CNV1");
                }
                if f.integrity.is_some_and(|v| v > 7) {
                    return Err("integrity out of range for CNV1");
                }
                if f.iodc.is_some_and(|v| v > 1023) {
                    return Err("iodc out of range for CNV1");
                }
                if self.health.is_some_and(|v| v > 3) {
                    return Err("health out of range for CNV1");
                }
            }
            (ModernNavMessage::BeidouCnav2, ModernNavParameters::Beidou(f)) => {
                if f.isc_b1cd_s.is_some() {
                    return Err("isc_b1cd_s does not belong to CNV2");
                }
                if f.tgd_b2bi_s.is_some() {
                    return Err("tgd_b2bi_s does not belong to CNV2");
                }
                if f.sismai.is_some_and(|v| !(-1..=15).contains(&v)) {
                    return Err("sismai out of range for CNV2");
                }
                if f.integrity.is_some_and(|v| v > 63) {
                    return Err("integrity out of range for CNV2");
                }
                if f.iodc.is_some_and(|v| v > 1023) {
                    return Err("iodc out of range for CNV2");
                }
                if self.health.is_some_and(|v| v > 3) {
                    return Err("health out of range for CNV2");
                }
            }
            (ModernNavMessage::BeidouCnav3, ModernNavParameters::Beidou(f)) => {
                if f.satellite_type == Some(BeidouSatelliteType::Geo) {
                    return Err("satellite_type Geo does not belong to CNV3");
                }
                if f.isc_b1cd_s.is_some() {
                    return Err("isc_b1cd_s does not belong to CNV3");
                }
                if f.isc_b2ad_s.is_some() {
                    return Err("isc_b2ad_s does not belong to CNV3");
                }
                if f.tgd_b1cp_s.is_some() {
                    return Err("tgd_b1cp_s does not belong to CNV3");
                }
                if f.tgd_b2ap_s.is_some() {
                    return Err("tgd_b2ap_s does not belong to CNV3");
                }
                if f.iode.is_some() {
                    return Err("iode does not belong to CNV3");
                }
                if f.iodc.is_some() {
                    return Err("iodc does not belong to CNV3");
                }
                if f.sismai.is_some_and(|v| !(-1..=15).contains(&v)) {
                    return Err("sismai out of range for CNV3");
                }
                if f.integrity.is_some_and(|v| v > 7) {
                    return Err("integrity out of range for CNV3");
                }
                if self.health.is_some_and(|v| v > 3) {
                    return Err("health out of range for CNV3");
                }
                if self.spare.iter().any(Option::is_some) {
                    return Err("spare does not belong to CNV3");
                }
            }
            (ModernNavMessage::NavicL1, ModernNavParameters::Navic(f)) => {
                if self.toe != self.toc || self.elements.toe_sow != self.toc.tow_s {
                    return Err("toe does not belong to L1NV separately from toc");
                }
                if f.iodec.is_some_and(|v| v > 15) {
                    return Err("iodec out of range for L1NV");
                }
                if f.urai.is_some_and(|v| !(-16..=15).contains(&v)) {
                    return Err("urai out of range for L1NV");
                }
                if f.rsf.is_some_and(|v| v > 1) {
                    return Err("rsf out of range for L1NV");
                }
                if self.health.is_some_and(|v| v > 1) {
                    return Err("health out of range for L1NV");
                }
                if self.spare[1..].iter().any(Option::is_some) {
                    return Err("spare does not belong to L1NV");
                }
                match f.rsf {
                    Some(0) => {
                        if f.tgd_s_l5_s.is_some() {
                            return Err("tgd_s_l5_s does not belong to L1NV with rsf 0");
                        }
                        if f.isc_l1p_s_s.is_some() {
                            return Err("isc_l1p_s_s does not belong to L1NV with rsf 0");
                        }
                        if f.isc_l1d_s_s.is_some() {
                            return Err("isc_l1d_s_s does not belong to L1NV with rsf 0");
                        }
                    }
                    Some(1) => {
                        if f.tgd_l1p_l5_s.is_some() {
                            return Err("tgd_l1p_l5_s does not belong to L1NV with rsf 1");
                        }
                        if f.isc_s_l1p_s.is_some() {
                            return Err("isc_s_l1p_s does not belong to L1NV with rsf 1");
                        }
                        if f.isc_l1d_l1p_s.is_some() {
                            return Err("isc_l1d_l1p_s does not belong to L1NV with rsf 1");
                        }
                    }
                    None => {
                        let has_rsf0 = f.tgd_l1p_l5_s.is_some()
                            || f.isc_s_l1p_s.is_some()
                            || f.isc_l1d_l1p_s.is_some();
                        if has_rsf0 {
                            if f.tgd_s_l5_s.is_some() {
                                return Err("tgd_s_l5_s conflicts with RSF 0 fields in L1NV");
                            }
                            if f.isc_l1p_s_s.is_some() {
                                return Err("isc_l1p_s_s conflicts with RSF 0 fields in L1NV");
                            }
                            if f.isc_l1d_s_s.is_some() {
                                return Err("isc_l1d_s_s conflicts with RSF 0 fields in L1NV");
                            }
                        }
                    }
                    Some(_) => {}
                }
            }
            _ => return Err("parameters does not belong to message"),
        }
        Ok(())
    }

    pub(super) fn validate(&self) -> crate::Result<()> {
        self.validate_message_fields()
            .map_err(|reason| crate::Error::InvalidInput(reason.into()))?;
        if !self.toc.tow_s.is_finite()
            || !(0.0..crate::constants::SECONDS_PER_WEEK).contains(&self.toc.tow_s)
        {
            return Err(crate::Error::InvalidInput(
                "modern broadcast toc.tow_s out of range".into(),
            ));
        }
        if !self.toe.tow_s.is_finite()
            || !(0.0..crate::constants::SECONDS_PER_WEEK).contains(&self.toe.tow_s)
        {
            return Err(crate::Error::InvalidInput(
                "modern broadcast toe.tow_s out of range".into(),
            ));
        }
        crate::broadcast::validate_elements(&self.elements)?;
        crate::broadcast::validate_clock(&self.clock)?;
        for (name, value) in [
            ("adot_m_s", self.adot_m_s),
            ("delta_n_dot_rad_s2", self.delta_n_dot_rad_s2),
            (
                "stated_transmission_time_sow",
                self.stated_transmission_time_sow,
            ),
        ] {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(crate::Error::InvalidInput(format!(
                    "modern broadcast {name} is not finite"
                )));
            }
        }
        match self.parameters {
            ModernNavParameters::Beidou(f) => {
                for (name, value) in [
                    ("top_sow", f.top_sow),
                    ("isc_b1cd_s", f.isc_b1cd_s),
                    ("isc_b2ad_s", f.isc_b2ad_s),
                    ("tgd_b1cp_s", f.tgd_b1cp_s),
                    ("tgd_b2ap_s", f.tgd_b2ap_s),
                    ("tgd_b2bi_s", f.tgd_b2bi_s),
                ] {
                    if value.is_some_and(|v| !v.is_finite()) {
                        return Err(crate::Error::InvalidInput(format!(
                            "modern broadcast {name} is not finite"
                        )));
                    }
                }
            }
            ModernNavParameters::Navic(f) => {
                for (name, value) in [
                    ("tgd_l1p_l5_s", f.tgd_l1p_l5_s),
                    ("tgd_s_l5_s", f.tgd_s_l5_s),
                    ("isc_s_l1p_s", f.isc_s_l1p_s),
                    ("isc_l1d_l1p_s", f.isc_l1d_l1p_s),
                    ("isc_l1p_s_s", f.isc_l1p_s_s),
                    ("isc_l1d_s_s", f.isc_l1d_s_s),
                ] {
                    if value.is_some_and(|v| !v.is_finite()) {
                        return Err(crate::Error::InvalidInput(format!(
                            "modern broadcast {name} is not finite"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn beidou_orbit_is_defined(&self, fields: BeidouCnavFields) -> bool {
        // Tables 7-8 (B1C/B2a) and 7-6 (B2b) use a signed 26-bit
        // axis difference scaled by 2^-9 m. Allow for the RINEX sqrt(A0) grid.
        matches!(
            fields.satellite_type,
            Some(BeidouSatelliteType::Meo | BeidouSatelliteType::Igso)
        ) && self
            .delta_a_m()
            .is_some_and(|delta| delta.abs() <= 65_536.000_01)
    }

    /// Code delay in seconds to subtract from this record's satellite clock.
    /// A code whose terms are missing or belong to another message returns an error.
    ///
    /// BDS-SIS-ICD-B1C/B2a-1.0 Table 7-6 and equations 7-4/7-5,
    /// and BDS-SIS-ICD-B2b-1.0 Table 7-4 and equation 7-4 use the B3I datum.
    /// Select the explicit data or pilot code for B1C and B2a.
    pub fn beidou_code_delay_s(&self, signal: BeidouSppSignal) -> crate::Result<f64> {
        use BeidouSppSignal as Signal;
        let missing = || {
            crate::Error::MissingBroadcastGroupDelay(format!(
                "{} {} lacks a clock correction for {signal:?}",
                self.satellite_id,
                self.message.rinex_token()
            ))
        };
        let ModernNavParameters::Beidou(f) = self.parameters else {
            return Err(missing());
        };
        let delay = match (self.message, signal) {
            (_, Signal::B3i) => Some(0.0),
            (ModernNavMessage::BeidouCnav1 | ModernNavMessage::BeidouCnav2, Signal::B1cPilot) => {
                f.tgd_b1cp_s
            }
            (ModernNavMessage::BeidouCnav1, Signal::B1cData) => {
                f.tgd_b1cp_s.zip(f.isc_b1cd_s).map(|(tgd, isc)| tgd + isc)
            }
            (ModernNavMessage::BeidouCnav1 | ModernNavMessage::BeidouCnav2, Signal::B2aPilot) => {
                f.tgd_b2ap_s
            }
            (ModernNavMessage::BeidouCnav2, Signal::B2aData) => {
                f.tgd_b2ap_s.zip(f.isc_b2ad_s).map(|(tgd, isc)| tgd + isc)
            }
            (ModernNavMessage::BeidouCnav3, Signal::B2bI) => f.tgd_b2bi_s,
            _ => None,
        };
        delay.filter(|value| value.is_finite()).ok_or_else(missing)
    }

    /// Code delay in seconds for an ionosphere-free combination referenced
    /// to this record's clock, using both code corrections from this record.
    pub fn beidou_ionosphere_free_delay_s(
        &self,
        first: BeidouSppSignal,
        second: BeidouSppSignal,
    ) -> crate::Result<f64> {
        crate::combinations::ionosphere_free(
            self.beidou_code_delay_s(first)?,
            self.beidou_code_delay_s(second)?,
            first.frequency_hz(),
            second.frequency_hz(),
        )
        .map_err(|_| {
            crate::Error::InvalidInput("undefined BeiDou ionosphere-free code correction".into())
        })
    }

    /// NavIC L1 pilot or data correction in seconds to subtract from the
    /// record's clock, using the reference signal flag (NavIC L1 Appendix C).
    pub fn navic_l1_code_delay_s(&self, data: bool) -> crate::Result<f64> {
        let missing = || {
            crate::Error::MissingBroadcastGroupDelay(format!(
                "{} {} lacks a NavIC L1 {} clock correction",
                self.satellite_id,
                self.message.rinex_token(),
                if data { "data" } else { "pilot" },
            ))
        };
        let ModernNavParameters::Navic(f) = self.parameters else {
            return Err(missing());
        };
        let delay = match (f.rsf, data) {
            (Some(0), false) => f.tgd_l1p_l5_s,
            (Some(0), true) => f
                .tgd_l1p_l5_s
                .zip(f.isc_l1d_l1p_s)
                .map(|(tgd, isc)| tgd - isc),
            (Some(1), false) => f.tgd_s_l5_s.zip(f.isc_l1p_s_s).map(|(tgd, isc)| tgd - isc),
            (Some(1), true) => f.tgd_s_l5_s.zip(f.isc_l1d_s_s).map(|(tgd, isc)| tgd - isc),
            _ => None,
        };
        delay.filter(|value| value.is_finite()).ok_or_else(missing)
    }

    /// NavIC L5 correction in seconds, with the frequency conversion from
    /// the reference signal in Appendix C of the NavIC L1 ICD.
    pub fn navic_l5_code_delay_s(&self) -> crate::Result<f64> {
        let missing = || {
            crate::Error::MissingBroadcastGroupDelay(format!(
                "{} {} lacks a NavIC L5 clock correction",
                self.satellite_id,
                self.message.rinex_token()
            ))
        };
        let ModernNavParameters::Navic(f) = self.parameters else {
            return Err(missing());
        };
        let (frequency, tgd) = match f.rsf {
            Some(0) => (crate::constants::F_L1_HZ, f.tgd_l1p_l5_s),
            Some(1) => (super::NAVIC_S_HZ, f.tgd_s_l5_s),
            _ => return Err(missing()),
        };
        let ratio = frequency / super::NAVIC_L5_HZ;
        tgd.map(|seconds| ratio * ratio * seconds)
            .filter(|value| value.is_finite())
            .ok_or_else(missing)
    }

    pub(super) fn positioning_variance_m2(&self) -> f64 {
        // NavIC L1 ICD Table 22, upper bounds for URAI -15 through 14.
        const NAVIC_URA_MAX_M: [f64; 30] = [
            0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.15, 0.21, 0.30, 0.43, 0.60, 0.85, 1.20,
            1.70, 2.40, 3.40, 4.85, 6.85, 9.65, 13.65, 24.00, 48.00, 96.00, 192.00, 384.00, 768.00,
            1536.00, 3072.00, 6144.00,
        ];
        let accuracy = match self.parameters {
            super::ModernNavParameters::Navic(f) => f
                .urai
                .and_then(|index| {
                    NAVIC_URA_MAX_M
                        .get((i16::from(index) + 15) as usize)
                        .copied()
                })
                .unwrap_or(30.0),
            // Version 1.0 of the B1C/B2a ICDs leaves the mapping for an update.
            super::ModernNavParameters::Beidou(_) => 30.0,
        };
        accuracy * accuracy
    }

    /// The message's ephemeris issue (IODE or IODEC), when carried and present.
    pub const fn issue(&self) -> Option<u8> {
        match self.parameters {
            ModernNavParameters::Beidou(f) => f.iode,
            ModernNavParameters::Navic(f) => f.iodec,
        }
    }

    /// Age limit in seconds measured from the ephemeris reference time.
    ///
    /// BeiDou uses a one-hour limit based on the open-service nominal update
    /// period. NavIC uses the IODEC validity duration from its L1 ICD Table 20.
    pub const fn validity_limit_s(&self) -> Option<f64> {
        match self.parameters {
            ModernNavParameters::Beidou(_) => Some(3600.0),
            ModernNavParameters::Navic(f) => match f.iodec {
                Some(0..=5 | 14..=15) => Some(7200.0),
                Some(6..=9) => Some(1800.0),
                _ => None,
            },
        }
    }

    /// Whether the message can be selected for positioning.
    ///
    /// Requires healthy status, valid finite orbit elements, clock polynomial,
    /// and orbit rate fields (`sqrt_a > 0`, `0 <= e < 1`). BeiDou requires an
    /// MEO or IGSO satellite type, clear data and signal integrity flags
    /// (B1C/B2a Table 7-23 and B2b Table 7-21), and matching IODE and
    /// IODC when both are present. AIF qualifies the monitoring index.
    /// NavIC requires an assigned IODEC and a URAI with an accuracy
    /// prediction (NavIC L1 Tables 20–22).
    pub fn is_usable(&self) -> bool {
        if self.health != Some(0) || self.rates().is_none() || self.validate().is_err() {
            return false;
        }
        match self.parameters {
            ModernNavParameters::Beidou(f) => {
                self.beidou_orbit_is_defined(f)
                    && f.integrity.is_some_and(|bits| bits & 0b110110 == 0)
                    && f.iode
                        .zip(f.iodc)
                        .is_none_or(|(iode, iodc)| u16::from(iode) == iodc & 0xff)
            }
            ModernNavParameters::Navic(f) => {
                self.validity_limit_s().is_some()
                    && f.urai.is_some_and(|index| (-15..=14).contains(&index))
            }
        }
    }

    fn rates(&self) -> Option<crate::broadcast::CnavRates> {
        Some(crate::broadcast::CnavRates {
            adot_m_s: self.adot_m_s?,
            delta_n0_dot_rad_s2: self.delta_n_dot_rad_s2?,
        })
    }

    /// The Earth-fixed orbit, code-independent clock, and velocity in metres
    /// per second, at offsets from the record's toe and toc in seconds.
    ///
    /// BDS-SIS-ICD-B1C and B2a Table 7-9 and B2b Table 7-7 give the direct
    /// BDCS solution for MEO and IGSO. Geostationary civilian ephemerides
    /// have no user algorithm in those tables. NavIC L1 uses Appendices A–B.
    pub fn evaluate(
        &self,
        toe_offset_s: f64,
        toc_offset_s: f64,
    ) -> crate::Result<(crate::broadcast::SatelliteState, [f64; 3])> {
        use crate::broadcast::ConstellationConstants;
        let navic = match self.parameters {
            ModernNavParameters::Navic(_) => true,
            ModernNavParameters::Beidou(f) => {
                if !self.beidou_orbit_is_defined(f) {
                    return Err(crate::Error::InvalidInput(
                        "BeiDou civilian orbit requires an MEO or IGSO SatType and a matching semi-major axis".into(),
                    ));
                }
                false
            }
        };
        let rates = self.rates().ok_or_else(|| {
            crate::Error::InvalidInput("modern ephemeris lacks ADOT or delta n0 dot".into())
        })?;
        let constants = if navic {
            ConstellationConstants::GPS
        } else {
            ConstellationConstants::BEIDOU
        };
        crate::broadcast::satellite_state_modern_at_deltas(
            &self.elements,
            &rates,
            &self.clock,
            &constants,
            toe_offset_s,
            toc_offset_s,
            navic,
        )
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
        self.validate_message_fields().map_err(invalid)?;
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
                    let isc_row = if message == ModernNavMessage::BeidouCnav1 {
                        [f.isc_b1cd_s, None, f.tgd_b1cp_s, f.tgd_b2ap_s]
                    } else {
                        [None, f.isc_b2ad_s, f.tgd_b1cp_s, f.tgd_b2ap_s]
                    };
                    rows.push(isc_row);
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
        let read =
            Self::from_rinex(&text).map_err(|_| invalid("invalid modern broadcast fields"))?;
        for (agrees, reason) in [
            (
                super::held::same_instant(self.toc, read.toc),
                "toc is not the instant of clock_epoch",
            ),
            (
                self.clock.toc_sow == read.clock.toc_sow,
                "clock.toc_sow is not the time of week of clock_epoch",
            ),
            (
                self.elements.toe_sow == read.elements.toe_sow,
                "elements.toe_sow does not read back as it is",
            ),
            (
                super::held::same_instant(self.toe, read.toe),
                "toe is not the instant elements.toe_sow states within half a week of toc",
            ),
        ] {
            if !agrees {
                return Err(invalid(reason));
            }
        }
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
        match fields.rsf {
            Some(0) => {
                if fields.tgd_s_l5_s.is_some() {
                    return Err(bad_field(sat, "tgd_s_l5_s"));
                }
                if fields.isc_l1p_s_s.is_some() {
                    return Err(bad_field(sat, "isc_l1p_s_s"));
                }
                if fields.isc_l1d_s_s.is_some() {
                    return Err(bad_field(sat, "isc_l1d_s_s"));
                }
            }
            Some(1) => {
                if fields.tgd_l1p_l5_s.is_some() {
                    return Err(bad_field(sat, "tgd_l1p_l5_s"));
                }
                if fields.isc_s_l1p_s.is_some() {
                    return Err(bad_field(sat, "isc_s_l1p_s"));
                }
                if fields.isc_l1d_l1p_s.is_some() {
                    return Err(bad_field(sat, "isc_l1d_l1p_s"));
                }
            }
            None => {
                let has_rsf0 = fields.tgd_l1p_l5_s.is_some()
                    || fields.isc_s_l1p_s.is_some()
                    || fields.isc_l1d_l1p_s.is_some();
                if has_rsf0 {
                    if fields.tgd_s_l5_s.is_some() {
                        return Err(bad_field(sat, "tgd_s_l5_s"));
                    }
                    if fields.isc_l1p_s_s.is_some() {
                        return Err(bad_field(sat, "isc_l1p_s_s"));
                    }
                    if fields.isc_l1d_s_s.is_some() {
                        return Err(bad_field(sat, "isc_l1d_s_s"));
                    }
                }
            }
            Some(_) => {}
        }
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
    const OREKIT: &str = include_str!("../../tests/fixtures/rinex_nav_modern/orekit.tsv");
    const ICD: &str = include_str!("../../tests/fixtures/rinex_nav_modern/icd.tsv");
    const PRECISE: &str = include_str!("../../tests/fixtures/rinex_nav_modern/precise.tsv");

    #[test]
    fn modern_navigation_orekit() {
        let bds = parse_nav_file(BEIDOU).unwrap();
        let navic = parse_nav_file(NAVIC).unwrap();
        let records: Vec<_> = bds
            .modern_ephemerides()
            .chain(navic.modern_ephemerides())
            .collect::<Result<_, _>>()
            .unwrap();
        let data = |line: &&str| !line.starts_with('#');
        assert_eq!(OREKIT.lines().filter(data).count(), 21);
        assert_eq!(ICD.lines().filter(data).count(), 21);
        for (row, reference) in OREKIT.lines().filter(data).zip(ICD.lines().filter(data)) {
            let columns: Vec<_> = row.split_whitespace().collect();
            let reference: Vec<_> = reference.split_whitespace().collect();
            assert_eq!(columns[..3], reference[..3]);
            let bits: Vec<_> = columns[3..]
                .iter()
                .map(|word| u64::from_str_radix(word, 16).unwrap())
                .collect();
            let sat = columns[0].parse::<GnssSatelliteId>().unwrap();
            let message = ModernNavMessage::from_rinex(sat.system, columns[1]).unwrap();
            let record = records
                .iter()
                .find(|r| r.message == message && r.satellite_id == sat)
                .unwrap();
            let offset = columns[2].parse::<f64>().unwrap();
            let (state, velocity) = record.evaluate(offset, offset).unwrap();
            let result = [
                state.orbit.x_m,
                state.orbit.y_m,
                state.orbit.z_m,
                velocity[0],
                velocity[1],
                velocity[2],
                state.clock.dt_clock_poly_s,
                state.clock.dt_rel_s,
            ];
            assert_eq!(
                result[6].to_bits(),
                bits[6],
                "{sat} {message:?} clock polynomial"
            );
            if sat.system == GnssSystem::BeiDou || offset == 0.0 {
                assert_eq!(
                    result[..6]
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    bits[..6],
                    "{sat} {message:?} {offset}"
                );
            }
            // Orekit evaluates NavIC mean motion using A0 at all times and
            // the relativistic term with -2 r·v/c². Compare the ICD outputs
            // with the corresponding 80-digit reference equations.
            // The allowances cover about 100 binary64 epsilons at the state
            // scales of 42 Mm, 3 km/s and 10 ns, including anomaly reduction.
            let tolerances = [1e-6, 1e-6, 1e-6, 1e-10, 1e-10, 1e-10, 1e-21];
            let values = result[..6].iter().copied().chain([result[7]]);
            for ((value, reference), limit) in values.zip(&reference[3..]).zip(tolerances) {
                let expected = reference.parse::<f64>().unwrap();
                assert!(
                    (value - expected).abs() <= limit,
                    "{sat} {message:?} {offset}: {value} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn modern_navigation_store_selection() {
        use crate::rinex_nav::{BroadcastStore, NavMessagePreference};
        use crate::spp::EphemerisSource;

        let mut store = BroadcastStore::from_nav(BEIDOU).unwrap();
        let file = parse_nav_file(BEIDOU).unwrap();
        let legacy = BroadcastStore::new(file.keplerian_records().collect()).unwrap();
        let sat = "C19".parse().unwrap();
        let record = &store.modern_records()[0];
        let epoch =
            super::super::week_tow_native_j2000_s(record.toe) + crate::constants::GPST_MINUS_BDT_S;
        assert_eq!(store.modern_records().len(), 6);
        assert!(store.skipped().is_empty());
        for record in store.modern_records() {
            for offset in [-600.0, 0.0, 600.0] {
                let sat = record.satellite_id;
                let query = epoch + offset;
                let legacy_state = legacy.position_clock_at_j2000_s(sat, query).unwrap();
                assert_eq!(
                    store.position_clock_at_j2000_s(sat, query),
                    Some(legacy_state)
                );
                assert!(store.select_modern_record_at(sat, query).is_none());
                let (modern, _) = record.evaluate(offset, offset).unwrap();
                let position = modern.orbit.position().unwrap().as_array();
                let distance = position
                    .into_iter()
                    .zip(legacy_state.0)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                let clock = (modern.clock.dt_clock_total_s - legacy_state.1).abs();
                assert!(
                    distance < 2.0 && clock < 1e-9,
                    "{sat} {offset}: {distance} m / {clock} s"
                );
                eprintln!(
                    "{sat} {:?} {offset}: {distance} m / {clock} s",
                    record.message
                );
            }
        }
        store.set_message_preference(NavMessagePreference::PreferModern);
        assert!(store.select_modern_record_at(sat, epoch).is_some());
        assert!(store
            .select_modern_record_at(sat, epoch + 3600.125)
            .is_none());
        let issue = store
            .select_modern_by_issue_at(sat, ModernNavMessage::BeidouCnav1, 0, epoch)
            .unwrap();
        let mut flagged = issue.clone();
        let ModernNavParameters::Beidou(ref mut params) = flagged.parameters else {
            unreachable!()
        };
        params.integrity = Some(0b100);
        assert!(!flagged.is_usable());
        let mut modern_only = BroadcastStore::new(Vec::new()).unwrap();
        modern_only.extend_modern_records([issue.clone()]).unwrap();
        for offset in [-600.0, 600.0] {
            // Under default preference and default legacy signals, modern-only
            // satellites do not take part so 4.6.0 behavior holds bit for bit.
            assert_eq!(
                modern_only.position_clock_at_j2000_s(sat, epoch + offset),
                None
            );
            assert_eq!(
                modern_only.selected_record_velocity(sat, epoch + offset),
                None
            );
        }
        modern_only.set_message_preference(NavMessagePreference::PreferModern);
        for offset in [-600.0, 600.0] {
            let (expected, velocity) = issue.evaluate(offset, offset).unwrap();
            let position = expected.orbit.position().unwrap().as_array();
            assert_eq!(
                modern_only.position_clock_at_j2000_s(sat, epoch + offset),
                Some((position, expected.clock.dt_clock_total_s))
            );
            assert_eq!(
                modern_only.selected_record_velocity(sat, epoch + offset),
                Some(velocity)
            );
        }
    }

    #[test]
    fn modern_navigation_compares_with_precise_orbit() {
        let file = parse_nav_file(BEIDOU).unwrap();
        let records: Vec<_> = file.modern_ephemerides().collect::<Result<_, _>>().unwrap();
        let mut max_position_m: f64 = 0.0;
        let mut max_clock_ns: f64 = 0.0;
        for sample in PRECISE.lines().filter(|line| !line.starts_with('#')) {
            let (satellite, values) = sample.split_once(' ').unwrap();
            let sat = satellite.parse::<GnssSatelliteId>().unwrap();
            let values: Vec<_> = values
                .split_whitespace()
                .map(|value| value.parse::<f64>().unwrap())
                .collect();
            let offset = values[0] - crate::constants::GPST_MINUS_BDT_S;
            for record in records.iter().filter(|record| record.satellite_id == sat) {
                let (state, _) = record.evaluate(offset, offset).unwrap();
                let observed = state.orbit.position().unwrap().as_array();
                let distance = observed
                    .into_iter()
                    .zip(&values[1..4])
                    .map(|(a, b)| (a - b * 1e3) * (a - b * 1e3))
                    .sum::<f64>()
                    .sqrt();
                max_position_m = max_position_m.max(distance);
                let clock = (state.clock.dt_clock_total_s - values[4] * 1e-6).abs();
                max_clock_ns = max_clock_ns.max(clock * 1e9);
            }
        }
        // SP3 position refers to the center of mass and its clock has the
        // precise product's datum. Broadcast refers to the antenna and B3I.
        assert!(max_position_m < 3.0 && max_clock_ns < 100.0);
        eprintln!("CODE MGEX maxima: {max_position_m} m / {max_clock_ns} ns");
    }

    #[test]
    fn modern_navigation_code_delays_use_the_selected_clock() {
        use super::super::BroadcastStore;
        use crate::astro::time::RtklibEpoch;
        use crate::spp::EphemerisSource;
        use BeidouSppSignal as Signal;

        let mut store = BroadcastStore::from_nav(BEIDOU).unwrap();
        let sat = "C19".parse().unwrap();
        let epoch =
            super::super::week_tow_native_j2000_s(store.modern_records()[0].toe) as i64 + 14;
        let rtklib_epoch = RtklibEpoch::new(epoch, 0.0).unwrap();
        for (code, message, expected_s) in [
            (
                Signal::B1cData,
                ModernNavMessage::BeidouCnav1,
                9.487848728895e-9 - 8.731149137020e-10,
            ),
            (
                Signal::B2aData,
                ModernNavMessage::BeidouCnav2,
                1.222360879183e-9 - 2.735760062933e-9,
            ),
            (
                Signal::B2bI,
                ModernNavMessage::BeidouCnav3,
                1.920852810144e-9,
            ),
        ] {
            store.set_beidou_spp_signals(code, Signal::B3i).unwrap();
            let selected = store.select_modern_record_at(sat, epoch as f64).unwrap();
            assert_eq!(selected.message, message);
            assert_eq!(selected.beidou_code_delay_s(code).unwrap(), expected_s);
            assert!(selected.beidou_code_delay_s(Signal::B1i).is_err());
            assert!(selected.beidou_code_delay_s(Signal::B1c).is_err());
            assert_eq!(
                store.single_frequency_group_delay_s(sat, epoch as f64),
                Some(expected_s)
            );
            let placed = store
                .rtklib_placed_satellite(sat, rtklib_epoch, 24e6)
                .unwrap();
            assert_eq!(placed.code_delay_m, expected_s * crate::constants::C_M_S);
            let weighted_s = selected
                .beidou_ionosphere_free_delay_s(code, Signal::B3i)
                .unwrap();
            assert_eq!(
                placed.beidou_if_code_delay_m,
                weighted_s * crate::constants::C_M_S
            );
        }
        store
            .set_beidou_spp_signals(Signal::B1cData, Signal::B2aData)
            .unwrap();
        let selected = store.select_modern_record_at(sat, epoch as f64).unwrap();
        assert!(selected
            .beidou_ionosphere_free_delay_s(Signal::B1cData, Signal::B2aData)
            .is_err());
        assert!(store
            .set_beidou_spp_signals(Signal::B2i, Signal::B2bI)
            .is_err());
    }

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
    fn modern_navigation_accepts_negative_sismai() {
        use crate::rinex_nav::BroadcastStore;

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
        // Line 9 (body line 8) column 0 is SISMAI; IGS BRD4 emits -1 when unavailable.
        lines[9].replace_range(4..23, "-1.000000000000e+00");
        let frame = lines.join("\n");
        let record = ModernBroadcastRecord::from_rinex(&frame).unwrap();
        let ModernNavParameters::Beidou(fields) = record.parameters else {
            panic!("expected a BeiDou CNAV ephemeris");
        };
        assert_eq!(fields.sismai, Some(-1));
        assert!(record.is_usable());

        let written = record.to_rinex().unwrap();
        let reparsed = ModernBroadcastRecord::from_rinex(&written).unwrap();
        assert_eq!(reparsed, record);

        let nav_text = format!(
            "     4.02           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
             \x20                                                           END OF HEADER\n\
             {frame}\n"
        );
        let store = BroadcastStore::from_nav(&nav_text).unwrap();
        assert!(store.skipped().is_empty());
        assert_eq!(store.modern_records().len(), 1);
        assert_eq!(store.modern_records()[0], record);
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

        // Multi-byte UTF-8 characters inside both spare columns of line 9 (CNV1)
        // must neither panic nor corrupt the trailing IODE column.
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
        // Build an exact 80-byte line: 4 indent + 19 t_tm + 19 spare1 + 19 spare2 + 19 IODE.
        // "é" is 2 bytes, so pad spare1 with 17 spaces and spare2 with 17 spaces.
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

    #[test]
    fn modern_navigation_programmatic_constructor() {
        use crate::rinex_nav::BroadcastStore;

        let sat: GnssSatelliteId = "C19".parse().unwrap();
        let toc = GnssWeekTow::new(TimeScale::Bdt, 1044, 0.0).unwrap();
        let clock_epoch = NavEpoch {
            year: 2026,
            month: 1,
            day: 4,
            hour: 0,
            minute: 0,
            second: 0.0,
        };
        let elements = KeplerianElements {
            sqrt_a: BeidouSatelliteType::Meo.reference_axis_m().sqrt(),
            e: 0.001,
            i0: 0.96,
            omega0: 0.1,
            omega: 0.2,
            m0: 0.3,
            delta_n: 1.0e-9,
            idot: 0.0,
            omega_dot: -6.5e-9,
            cuc: 0.0,
            cus: 0.0,
            crc: 0.0,
            crs: 0.0,
            cic: 0.0,
            cis: 0.0,
            toe_sow: 0.0,
        };
        let clock = ClockPolynomial {
            af0: 1.0e-4,
            af1: 0.0,
            af2: 0.0,
            toc_sow: 0.0,
        };
        let mut fields = BeidouCnavFields::new();
        fields.satellite_type = Some(BeidouSatelliteType::Meo);
        fields.sismai = Some(-1);
        fields.integrity = Some(0);
        fields.tgd_b1cp_s = Some(5.0e-9);
        fields.iode = Some(3);
        fields.iodc = Some(3);
        let mut record = ModernBroadcastRecord::new(
            sat,
            ModernNavMessage::BeidouCnav1,
            clock_epoch,
            toc,
            toc,
            elements,
            clock,
            ModernNavParameters::Beidou(fields),
        )
        .unwrap();
        record.adot_m_s = Some(0.0);
        record.delta_n_dot_rad_s2 = Some(0.0);
        record.health = Some(0);
        record.stated_transmission_time_sow = Some(18.0);
        assert!(record.is_usable());

        let mut store = BroadcastStore::new(Vec::new()).unwrap();
        store.extend_modern_records([record.clone()]).unwrap();
        let epoch = super::super::week_tow_native_j2000_s(toc) + crate::constants::GPST_MINUS_BDT_S;
        assert_eq!(store.select_modern_record_at(sat, epoch), None);
        store.set_message_preference(crate::rinex_nav::NavMessagePreference::PreferModern);
        assert_eq!(store.select_modern_record_at(sat, epoch), Some(&record));

        let text = record.to_rinex().unwrap();
        let reparsed = ModernBroadcastRecord::from_rinex(&text).unwrap();
        assert_eq!(reparsed.satellite_id, sat);
        assert_eq!(reparsed.message, ModernNavMessage::BeidouCnav1);
        assert_eq!(reparsed.issue(), Some(3));

        // The frame states the instants by the clock epoch and the time of week.
        type Set = fn(&mut ModernBroadcastRecord);
        let cases: [(&str, Set); 4] = [
            ("toc", |r| r.toc.week += 1),
            ("clock.toc_sow", |r| r.clock.toc_sow = 30.0),
            ("elements.toe_sow", |r| {
                r.elements.toe_sow = 0.000_000_123_456_789_123
            }),
            ("toe", |r| r.toe.tow_s = 600.0),
        ];
        for (field, set) in cases {
            let mut changed = record.clone();
            set(&mut changed);
            let error = changed.to_rinex().unwrap_err().to_string();
            assert!(error.contains(field), "{field}: {error}");
        }

        let navic_fields = NavicL1Fields::new();
        assert_eq!(navic_fields.iodec, None);
    }

    #[test]
    fn modern_navigation_latest_usable_week_rollover_transmission_time() {
        use crate::rinex_nav::{BroadcastSelectionPolicy, BroadcastStore};

        let file = parse_nav_file(BEIDOU).unwrap();
        let base = file
            .modern_ephemerides()
            .map(Result::unwrap)
            .find(|r| {
                r.satellite_id.to_string() == "C19" && r.message == ModernNavMessage::BeidouCnav1
            })
            .unwrap();
        let sat = base.satellite_id;

        // Case 1: toc at week start (tow = 0), transmission in previous week (604782 s).
        // With week adjustment, t_tm is 18 s before toc (already transmitted at toc) and
        // must beat a candidate transmitted earlier (604700 s) or with unknown t_tm.
        let mut prev_week_recent = base.clone();
        prev_week_recent.stated_transmission_time_sow = Some(604_782.0);
        if let ModernNavParameters::Beidou(ref mut f) = prev_week_recent.parameters {
            f.iode = Some(11);
            f.iodc = Some(11);
        }
        let mut unknown_ttr = base.clone();
        unknown_ttr.stated_transmission_time_sow = None;
        if let ModernNavParameters::Beidou(ref mut f) = unknown_ttr.parameters {
            f.iode = Some(10);
            f.iodc = Some(10);
        }
        let mut store = BroadcastStore::new(Vec::new()).unwrap();
        store.set_message_preference(crate::rinex_nav::NavMessagePreference::PreferModern);
        store.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        store
            .extend_modern_records([unknown_ttr.clone(), prev_week_recent.clone()])
            .unwrap();
        let epoch_week_start =
            super::super::week_tow_native_j2000_s(base.toc) + crate::constants::GPST_MINUS_BDT_S;
        let selected = store
            .select_modern_record_at(sat, epoch_week_start)
            .unwrap();
        assert_eq!(selected.issue(), Some(11));

        // Case 2: toc near end of week (604740 s), one record already transmitted at
        // 604720 s and another transmitted across rollover in the next week at 18 s
        // (78 s in the future relative to toc). At query = toc, the next-week record
        // is in the future and must lose to the already-transmitted record.
        let mut end_week_base = base.clone();
        end_week_base.toc = GnssWeekTow::new(TimeScale::Bdt, base.toc.week - 1, 604_740.0).unwrap();
        end_week_base.toe = end_week_base.toc;
        end_week_base.clock.toc_sow = 604_740.0;
        end_week_base.elements.toe_sow = 604_740.0;

        let mut past_record = end_week_base.clone();
        past_record.stated_transmission_time_sow = Some(604_720.0);
        if let ModernNavParameters::Beidou(ref mut f) = past_record.parameters {
            f.iode = Some(21);
            f.iodc = Some(21);
        }
        let mut future_next_week = end_week_base.clone();
        future_next_week.stated_transmission_time_sow = Some(18.0);
        if let ModernNavParameters::Beidou(ref mut f) = future_next_week.parameters {
            f.iode = Some(22);
            f.iodc = Some(22);
        }
        let mut store2 = BroadcastStore::new(Vec::new()).unwrap();
        store2.set_message_preference(crate::rinex_nav::NavMessagePreference::PreferModern);
        store2.set_selection_policy(BroadcastSelectionPolicy::LatestUsable);
        store2
            .extend_modern_records([future_next_week, past_record])
            .unwrap();
        let epoch_week_end = super::super::week_tow_native_j2000_s(end_week_base.toc)
            + crate::constants::GPST_MINUS_BDT_S;
        let selected2 = store2.select_modern_record_at(sat, epoch_week_end).unwrap();
        assert_eq!(selected2.issue(), Some(21));
    }

    #[test]
    fn modern_navigation_rejects_invalid_elements_and_clock_overflow() {
        use crate::astro::time::ExactEpoch;
        use crate::rinex_nav::BroadcastStore;
        use crate::spp::EphemerisSource;

        let file = parse_nav_file(BEIDOU).unwrap();
        let valid = file
            .modern_ephemerides()
            .map(Result::unwrap)
            .find(|r| {
                r.satellite_id.to_string() == "C19" && r.message == ModernNavMessage::BeidouCnav1
            })
            .unwrap();
        let sat = valid.satellite_id;
        let epoch_s =
            super::super::week_tow_native_j2000_s(valid.toe) + crate::constants::GPST_MINUS_BDT_S;

        let mut nan_clock = valid.clone();
        nan_clock.clock.af0 = f64::NAN;
        assert!(!nan_clock.is_usable());

        let mut inf_rate = valid.clone();
        inf_rate.adot_m_s = Some(f64::INFINITY);
        assert!(!inf_rate.is_usable());

        let mut neg_sqrt_a = valid.clone();
        neg_sqrt_a.elements.sqrt_a = -valid.elements.sqrt_a;
        assert_eq!(neg_sqrt_a.delta_a_m(), None);
        assert!(!neg_sqrt_a.is_usable());

        let mut store = BroadcastStore::new(Vec::new()).unwrap();
        for bad in [nan_clock, inf_rate, neg_sqrt_a] {
            assert!(store.extend_modern_records([bad]).is_err());
        }
        assert!(store.modern_records().is_empty());

        // A finite clock polynomial that overflows at dt must return Err (never Ok(NaN)).
        let mut overflow_clock = valid.clone();
        overflow_clock.clock.af2 = 1.0e305;
        store.set_message_preference(crate::rinex_nav::NavMessagePreference::PreferModern);
        store
            .set_beidou_spp_signals(BeidouSppSignal::B1cPilot, BeidouSppSignal::B3i)
            .unwrap();
        store.extend_modern_records([overflow_clock]).unwrap();
        let query = ExactEpoch::from_binary_j2000_seconds(epoch_s + 100.0).unwrap();
        let selection = ExactEpoch::from_binary_j2000_seconds(epoch_s).unwrap();
        assert!(matches!(
            store.try_transmit_epoch_clock_at_epoch_query(sat, &query, &selection),
            Err(crate::Error::InvalidInput(_))
        ));
        assert!(matches!(
            store.try_transmit_epoch_clock_s(sat, epoch_s + 100.0, epoch_s),
            Err(crate::Error::InvalidInput(_))
        ));
        assert_eq!(
            store.transmit_epoch_clock_s(sat, epoch_s + 100.0, epoch_s),
            None
        );

        // Even a negative sqrt_a read from a malformed RINEX line cannot pass is_usable
        // or shadow a valid record in select_modern.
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
        let mut bad_lines = entry.text.clone();
        // Line 3 (orbit line 2), column 3 is sqrt(A).
        bad_lines[3].replace_range(61..80, "-5.282642873460e+03");
        let combined = format!(
            "     4.02           NAVIGATION DATA     M                   RINEX VERSION / TYPE\n\
             \x20                                                           END OF HEADER\n\
             {}\n{}\n",
            entry.text.join("\n"),
            bad_lines.join("\n")
        );
        let mut parsed_store = BroadcastStore::from_nav(&combined).unwrap();
        parsed_store.set_message_preference(crate::rinex_nav::NavMessagePreference::PreferModern);
        let selected = parsed_store.select_modern_record_at(sat, epoch_s).unwrap();
        assert!(selected.elements.sqrt_a > 0.0);
    }

    #[test]
    fn modern_navigation_refuses_disallowed_fields_on_build_and_write() {
        use crate::rinex_nav::NavWriteError;

        let bds_file = parse_nav_file(BEIDOU).unwrap();
        let cnv1 = bds_file
            .modern_ephemerides()
            .map(Result::unwrap)
            .find(|r| r.message == ModernNavMessage::BeidouCnav1)
            .unwrap();
        let cnv2 = bds_file
            .modern_ephemerides()
            .map(Result::unwrap)
            .find(|r| r.message == ModernNavMessage::BeidouCnav2)
            .unwrap();
        let cnv3 = bds_file
            .modern_ephemerides()
            .map(Result::unwrap)
            .find(|r| r.message == ModernNavMessage::BeidouCnav3)
            .unwrap();
        let l1nv = parse_nav_file(NAVIC)
            .unwrap()
            .modern_ephemerides()
            .next()
            .unwrap()
            .unwrap();

        let assert_refused = |mutated: ModernBroadcastRecord, field_name: &str| {
            let built = ModernBroadcastRecord::new(
                mutated.satellite_id,
                mutated.message,
                mutated.clock_epoch,
                mutated.toc,
                mutated.toe,
                mutated.elements,
                mutated.clock,
                mutated.parameters,
            );
            let Err(build_err) = built else {
                panic!("new() should refuse {field_name}");
            };
            let build_err = build_err.to_string();
            assert!(
                build_err.contains(field_name),
                "new() error `{build_err}` should name `{field_name}`"
            );
            let Err(write_err) = mutated.to_rinex() else {
                panic!("to_rinex() should refuse {field_name}");
            };
            let NavWriteError::NotRepresentable { reason, .. } = write_err;
            assert!(
                reason.contains(field_name),
                "to_rinex() error `{reason}` should name `{field_name}`"
            );
        };

        // Cross-constellation / wrong parameters / wrong time scale checks.
        let mut bad = cnv1.clone();
        bad.satellite_id = "I10".parse().unwrap();
        assert_refused(bad, "satellite_id");

        let mut bad = cnv1.clone();
        bad.parameters = ModernNavParameters::Navic(NavicL1Fields::new());
        assert_refused(bad, "parameters");

        let mut bad = cnv1.clone();
        bad.toc = GnssWeekTow::new(TimeScale::Gpst, bad.toc.week, bad.toc.tow_s).unwrap();
        assert_refused(bad, "toc");

        let mut bad = cnv1.clone();
        bad.toe = GnssWeekTow::new(TimeScale::Gpst, bad.toe.week, bad.toe.tow_s).unwrap();
        assert_refused(bad, "toe");

        // CNV1 disallowed fields & ranges.
        for (field, mutate) in [
            (
                "isc_b2ad_s",
                Box::new(|f: &mut BeidouCnavFields| f.isc_b2ad_s = Some(1.0e-9))
                    as Box<dyn Fn(&mut BeidouCnavFields)>,
            ),
            ("tgd_b2bi_s", Box::new(|f| f.tgd_b2bi_s = Some(1.0e-9))),
            ("sismai", Box::new(|f| f.sismai = Some(-2))),
            ("sismai", Box::new(|f| f.sismai = Some(16))),
            ("integrity", Box::new(|f| f.integrity = Some(8))),
            ("iodc", Box::new(|f| f.iodc = Some(1024))),
        ] {
            let mut rec = cnv1.clone();
            if let ModernNavParameters::Beidou(ref mut f) = rec.parameters {
                mutate(f);
            }
            assert_refused(rec, field);
        }

        // CNV2 disallowed fields & ranges.
        for (field, mutate) in [
            (
                "isc_b1cd_s",
                Box::new(|f: &mut BeidouCnavFields| f.isc_b1cd_s = Some(1.0e-9))
                    as Box<dyn Fn(&mut BeidouCnavFields)>,
            ),
            ("tgd_b2bi_s", Box::new(|f| f.tgd_b2bi_s = Some(1.0e-9))),
            ("sismai", Box::new(|f| f.sismai = Some(16))),
            ("integrity", Box::new(|f| f.integrity = Some(64))),
            ("iodc", Box::new(|f| f.iodc = Some(1024))),
        ] {
            let mut rec = cnv2.clone();
            if let ModernNavParameters::Beidou(ref mut f) = rec.parameters {
                mutate(f);
            }
            assert_refused(rec, field);
        }

        // CNV3 disallowed fields & ranges.
        for (field, mutate) in [
            (
                "satellite_type",
                Box::new(|f: &mut BeidouCnavFields| {
                    f.satellite_type = Some(BeidouSatelliteType::Geo)
                }) as Box<dyn Fn(&mut BeidouCnavFields)>,
            ),
            ("isc_b1cd_s", Box::new(|f| f.isc_b1cd_s = Some(1.0e-9))),
            ("isc_b2ad_s", Box::new(|f| f.isc_b2ad_s = Some(1.0e-9))),
            ("tgd_b1cp_s", Box::new(|f| f.tgd_b1cp_s = Some(1.0e-9))),
            ("tgd_b2ap_s", Box::new(|f| f.tgd_b2ap_s = Some(1.0e-9))),
            ("iode", Box::new(|f| f.iode = Some(1))),
            ("iodc", Box::new(|f| f.iodc = Some(1))),
            ("sismai", Box::new(|f| f.sismai = Some(-2))),
            ("integrity", Box::new(|f| f.integrity = Some(8))),
        ] {
            let mut rec = cnv3.clone();
            if let ModernNavParameters::Beidou(ref mut f) = rec.parameters {
                mutate(f);
            }
            assert_refused(rec, field);
        }

        // Health out of range (only check write/validate since `new` starts health at None).
        for (rec, bad_health) in [(&cnv1, 4), (&cnv2, 4), (&cnv3, 4), (&l1nv, 2)] {
            let mut mutated = rec.clone();
            mutated.health = Some(bad_health);
            let NavWriteError::NotRepresentable { reason, .. } = mutated.to_rinex().unwrap_err();
            assert!(reason.contains("health"), "got `{reason}`");
            assert!(mutated
                .validate()
                .unwrap_err()
                .to_string()
                .contains("health"));
        }

        // L1NV disallowed fields & ranges (separate toe, RSF=0 vs RSF=1, RSF=None conflict).
        let mut bad_toe = l1nv.clone();
        bad_toe.toe =
            GnssWeekTow::new(TimeScale::Gpst, bad_toe.toe.week, bad_toe.toe.tow_s + 900.0).unwrap();
        assert_refused(bad_toe, "toe");

        // l1nv fixture has rsf = 1, so RSF 0 fields do not belong.
        for (field, mutate) in [
            (
                "iodec",
                Box::new(|f: &mut NavicL1Fields| f.iodec = Some(16))
                    as Box<dyn Fn(&mut NavicL1Fields)>,
            ),
            ("urai", Box::new(|f| f.urai = Some(-17))),
            ("urai", Box::new(|f| f.urai = Some(16))),
            ("rsf", Box::new(|f| f.rsf = Some(2))),
            ("tgd_l1p_l5_s", Box::new(|f| f.tgd_l1p_l5_s = Some(1.0e-9))),
            ("isc_s_l1p_s", Box::new(|f| f.isc_s_l1p_s = Some(1.0e-9))),
            (
                "isc_l1d_l1p_s",
                Box::new(|f| f.isc_l1d_l1p_s = Some(1.0e-9)),
            ),
        ] {
            let mut rec = l1nv.clone();
            if let ModernNavParameters::Navic(ref mut f) = rec.parameters {
                mutate(f);
            }
            assert_refused(rec, field);
        }

        // Build an RSF=0 L1NV record and verify RSF=1 fields are refused.
        let mut l1nv_rsf0 = l1nv.clone();
        if let ModernNavParameters::Navic(ref mut f) = l1nv_rsf0.parameters {
            f.rsf = Some(0);
            f.tgd_s_l5_s = None;
            f.isc_l1p_s_s = None;
            f.isc_l1d_s_s = None;
            f.tgd_l1p_l5_s = Some(-2.0e-9);
            f.isc_s_l1p_s = Some(1.0e-9);
            f.isc_l1d_l1p_s = Some(2.0e-9);
        }
        assert!(l1nv_rsf0.to_rinex().is_ok());
        for (field, mutate) in [
            (
                "tgd_s_l5_s",
                Box::new(|f: &mut NavicL1Fields| f.tgd_s_l5_s = Some(1.0e-9))
                    as Box<dyn Fn(&mut NavicL1Fields)>,
            ),
            ("isc_l1p_s_s", Box::new(|f| f.isc_l1p_s_s = Some(1.0e-9))),
            ("isc_l1d_s_s", Box::new(|f| f.isc_l1d_s_s = Some(1.0e-9))),
        ] {
            let mut rec = l1nv_rsf0.clone();
            if let ModernNavParameters::Navic(ref mut f) = rec.parameters {
                mutate(f);
            }
            assert_refused(rec, field);
        }

        // RSF=None with conflicting RSF=0 and RSF=1 fields.
        for (field, mutate) in [
            (
                "tgd_s_l5_s",
                Box::new(|f: &mut NavicL1Fields| f.tgd_s_l5_s = Some(1.0e-9))
                    as Box<dyn Fn(&mut NavicL1Fields)>,
            ),
            ("isc_l1p_s_s", Box::new(|f| f.isc_l1p_s_s = Some(1.0e-9))),
            ("isc_l1d_s_s", Box::new(|f| f.isc_l1d_s_s = Some(1.0e-9))),
        ] {
            let mut rec = l1nv_rsf0.clone();
            if let ModernNavParameters::Navic(ref mut f) = rec.parameters {
                f.rsf = None;
                mutate(f);
            }
            assert_refused(rec, field);
        }
    }
}
