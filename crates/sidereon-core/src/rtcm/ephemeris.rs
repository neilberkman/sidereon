//! RTCM 3 broadcast ephemeris messages 1019 (GPS), 1020 (GLONASS),
//! 1041 (NavIC), 1042 (BeiDou), 1044 (QZSS), and 1045/1046 (Galileo).
//!
//! Message 1019 (RTCM 10403.3 Table 3.5-21) carries one complete set of GPS
//! LNAV ephemeris and clock parameters; message 1020 (Table 3.5-22) carries one
//! GLONASS satellite's ephemeris. The GLONASS message stores its orbit terms in
//! sign-and-magnitude form (the leading bit is the sign), which the bit reader's
//! [`super::bits::BitReader::ism`] handles.
//!
//! Every field is stored as its raw transmitted integer (the `DFxxx` quantity),
//! preserving the integer-vs-sign-magnitude distinction exactly, so the body
//! round-trips byte-for-byte. The standard per-field scale factors are noted in
//! the struct docs; applying them yields the engineering-unit ephemeris that
//! [`crate::broadcast`] consumes.

use crate::astro::time::model::{GnssWeekTow, TimeScale};
use crate::astro::time::{RtklibEpoch, GLONASST_MINUS_UTC_S};
use crate::broadcast::{ClockPolynomial, KeplerianElements};
use crate::constants::{GPS_EPOCH_TO_J2000_S, SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_WEEK};
use crate::error::{Error, Result};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::rinex_nav::{
    gps_fit_interval_from_flag, gps_minus_utc_at_utc_j2000_s, gps_ura_index_to_meters,
    BroadcastGroupDelays, BroadcastIssue, BroadcastRecord, GlonassRecord, NavMessage,
    StatedNavFields,
};

use super::bits::{fits_sign_magnitude, BitReader, FieldWriter};
use super::{decode_body, write_trailing, DecodeContext, DecodeResult, RtcmDeparture, RtcmPolicy};
use super::{RtcmConversionError, RtcmEncodeError};

const GALILEO_WEEK_OFFSET_TO_GPS: u32 = 1024;

// RTKLIB's RTCM decoder uses the IS-GPS-200 semicircle factor and the
// literal binary64 scales below, including the inexact powers of two.
#[allow(clippy::approx_constant)]
const SC2RAD: f64 = 3.141_592_653_589_8;
const P2_31: f64 = 4.656_612_873_077_393e-10;
const P2_32: f64 = 2.328_306_436_538_696e-10;
const P2_33: f64 = 1.164_153_218_269_348e-10;
const P2_34: f64 = 5.820_766_091_346_74e-11;
const P2_41: f64 = 4.547_473_508_864_641e-13;
const P2_43: f64 = 1.136_868_377_216_16e-13;
const P2_46: f64 = 1.421_085_471_520_2e-14;
const P2_55: f64 = 2.775_557_561_562_891e-17;
const P2_59: f64 = 1.734_723_475_976_81e-18;
const P2_66: f64 = 1.355_252_715_606_88e-20;

fn rtklib_semicircle(value: impl Into<i64>, scale: f64) -> f64 {
    (value.into() as f64) * scale * SC2RAD
}

fn scaled_i(value: impl Into<i64>, exponent: i32) -> f64 {
    (value.into() as f64) * crate::astro::math::powi(2.0, exponent)
}

fn scaled_u(value: u64, exponent: i32) -> f64 {
    (value as f64) * crate::astro::math::powi(2.0, exponent)
}

fn gnss_week_tow(
    system: TimeScale,
    week: u32,
    tow_s: f64,
    field: &'static str,
) -> Result<GnssWeekTow> {
    GnssWeekTow::new(system, week, tow_s)
        .and_then(GnssWeekTow::normalized)
        .map_err(|_| RtcmConversionError::TimeNotRepresentable { field }.into())
}

/// First DF009 satellite ID that names an SBAS satellite rather than a GPS PRN.
const DF009_FIRST_SBAS_ID: u8 = 40;
/// Last DF009 satellite ID the six-bit field carries.
const DF009_LAST_ID: u8 = 63;
/// DF009 SBAS satellite ID to SBAS broadcast PRN offset (`40` is PRN 120).
const DF009_SBAS_PRN_OFFSET: u16 = 80;

/// Refuse a raw satellite field value wider than the message's field.
fn raw_satellite_field(
    satellite_id: u8,
    field_bits: u8,
    field: &'static str,
    message_number: u16,
) -> Result<()> {
    let widest = (1u16 << field_bits) - 1;
    if u16::from(satellite_id) > widest {
        return Err(RtcmEncodeError::SatelliteIdOutOfRange {
            message_number,
            field,
            value: satellite_id,
            width: field_bits,
        }
        .into());
    }
    Ok(())
}

/// Build the identifier for an ephemeris message's raw satellite field.
///
/// Two independent things are checked here, in order, and neither stands in for
/// the other:
///
/// 1. Raw representability: the value must fit the message's satellite field -
///    six bits for GPS 1019, GLONASS 1020, BeiDou 1042 and Galileo 1045/1046,
///    four bits for QZSS 1044. A decoder can never produce a wider value, but
///    every field on these structs is public, so a caller can write one in. A
///    `satellite_id` of 100 in a six-bit field is not a satellite this message
///    can name: re-encoding it would drop the high bits and emit 36, quietly
///    relabelling the ephemeris as another satellite's.
/// 2. Token syntax: the value must be a spellable satellite token, which is
///    what rejects 0. The shared range is `1..=99` for every constellation, so
///    for these messages the raw field width is the tighter of the two bounds.
///
/// The refusal is typed and lossless. The raw struct keeps whatever it held, so
/// a decoded body still round-trips byte for byte and no value is zeroed,
/// clamped or aliased onto a different satellite. Passing says the value is a
/// well-formed identifier that the message can carry; it does not assert that
/// the satellite is on orbit or that the constellation assigned that number.
fn raw_satellite(
    system: GnssSystem,
    satellite_id: u8,
    field_bits: u8,
    field: &'static str,
    message_number: u16,
) -> Result<GnssSatelliteId> {
    let widest = (1u16 << field_bits) - 1;
    if u16::from(satellite_id) > widest {
        return Err(RtcmConversionError::SatelliteIdOutOfRange {
            message_number,
            field,
            value: satellite_id,
            width: field_bits,
        }
        .into());
    }
    GnssSatelliteId::new(system, satellite_id).map_err(|error| {
        RtcmConversionError::InvalidSatellite {
            message_number,
            field,
            value: satellite_id,
            error,
        }
        .into()
    })
}

fn galileo_sisa_m(index: u8) -> Result<f64> {
    match index {
        0..=49 => Ok(f64::from(index) * 0.01),
        50..=74 => Ok(0.50 + f64::from(index - 50) * 0.02),
        75..=99 => Ok(1.00 + f64::from(index - 75) * 0.04),
        100..=125 => Ok(2.00 + f64::from(index - 100) * 0.16),
        126..=254 => Err(RtcmConversionError::SisaSpare { index }.into()),
        255 => Err(RtcmConversionError::SisaNoPrediction.into()),
    }
}

fn gps_ura_to_meters(index: u8, system: GnssSystem) -> Result<f64> {
    if index > 15 {
        return Err(RtcmConversionError::UraOutOfRange { system, index }.into());
    }
    gps_ura_index_to_meters(i64::from(index))
        .ok_or_else(|| RtcmConversionError::UraNoPrediction { system, index }.into())
}

fn raw_health(healthy: bool) -> f64 {
    if healthy {
        0.0
    } else {
        1.0
    }
}

/// A decoded GPS broadcast ephemeris (message 1019).
///
/// Angular quantities are in semicircles (scale noted per field), harmonic
/// correction terms in radians, distances in meters, and clock terms in
/// seconds, each recovered by multiplying the raw integer by its scale factor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpsEphemeris {
    /// GPS satellite PRN (DF009).
    pub satellite_id: u8,
    /// GPS week number (DF076, 10 bits).
    pub week_number: u16,
    /// SV accuracy / URA index (DF077, 4 bits).
    pub sv_accuracy: u8,
    /// Code on L2 (DF078, 2 bits).
    pub code_on_l2: u8,
    /// Rate of inclination angle IDOT (DF079, int14, scale 2^-43 semicircles/s).
    pub idot: i32,
    /// Issue of data, ephemeris (DF071, 8 bits).
    pub iode: u8,
    /// Clock data reference time t_oc (DF081, uint16, scale 2^4 s).
    pub t_oc: u16,
    /// Clock drift rate a_f2 (DF082, int8, scale 2^-55 s/s^2).
    pub a_f2: i16,
    /// Clock drift a_f1 (DF083, int16, scale 2^-43 s/s).
    pub a_f1: i32,
    /// Clock bias a_f0 (DF084, int22, scale 2^-31 s).
    pub a_f0: i32,
    /// Issue of data, clock (DF085, 10 bits).
    pub iodc: u16,
    /// Orbit-radius sine correction C_rs (DF086, int16, scale 2^-5 m).
    pub c_rs: i32,
    /// Mean-motion difference dn (DF087, int16, scale 2^-43 semicircles/s).
    pub delta_n: i32,
    /// Mean anomaly at reference time M_0 (DF088, int32, scale 2^-31 semicircles).
    pub m0: i64,
    /// Latitude-argument cosine correction C_uc (DF089, int16, scale 2^-29 rad).
    pub c_uc: i32,
    /// Eccentricity e (DF090, uint32, scale 2^-33).
    pub eccentricity: u64,
    /// Latitude-argument sine correction C_us (DF091, int16, scale 2^-29 rad).
    pub c_us: i32,
    /// Square root of the semi-major axis sqrt(A) (DF092, uint32, scale 2^-19).
    pub sqrt_a: u64,
    /// Ephemeris reference time t_oe (DF093, uint16, scale 2^4 s).
    pub t_oe: u16,
    /// Inclination cosine correction C_ic (DF094, int16, scale 2^-29 rad).
    pub c_ic: i32,
    /// Longitude of ascending node Omega_0 (DF095, int32, scale 2^-31 semicircles).
    pub omega0: i64,
    /// Inclination sine correction C_is (DF096, int16, scale 2^-29 rad).
    pub c_is: i32,
    /// Inclination at reference time i_0 (DF097, int32, scale 2^-31 semicircles).
    pub i0: i64,
    /// Orbit-radius cosine correction C_rc (DF098, int16, scale 2^-5 m).
    pub c_rc: i32,
    /// Argument of perigee omega (DF099, int32, scale 2^-31 semicircles).
    pub omega: i64,
    /// Rate of right ascension Omega-dot (DF100, int24, scale 2^-43 semicircles/s).
    pub omega_dot: i32,
    /// Group delay differential t_GD (DF101, int8, scale 2^-31 s).
    pub t_gd: i16,
    /// SV health (DF102, 6 bits).
    pub sv_health: u8,
    /// L2 P-data flag (DF103).
    pub l2_p_data_flag: bool,
    /// Fit-interval flag (DF137).
    pub fit_interval: bool,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl GpsEphemeris {
    /// The satellite identifier for this ephemeris.
    ///
    /// Refuses a `satellite_id` that does not fit the six-bit DF009 field or is
    /// not a spellable satellite token; see `raw_satellite`.
    ///
    /// DF009 values 40..=63 name SBAS satellites, broadcast PRN `value + 80`,
    /// not GPS PRNs. RTKLIB `decode_type1019` reads the rest of the message the
    /// same way and relabels the satellite, so this returns the SBAS satellite,
    /// `S20`..`S43`.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        if (DF009_FIRST_SBAS_ID..=DF009_LAST_ID).contains(&self.satellite_id) {
            let broadcast_prn = u16::from(self.satellite_id) + DF009_SBAS_PRN_OFFSET;
            return crate::sbas::store::sbas_prn_to_sat(broadcast_prn).ok_or_else(|| {
                RtcmConversionError::SbasPrnOutsideWindow {
                    value: self.satellite_id,
                    broadcast_prn,
                }
                .into()
            });
        }
        raw_satellite(GnssSystem::Gps, self.satellite_id, 6, "GPS PRN", 1019)
    }

    /// Decode a message 1019 body (without the transport frame).
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1019 {
            return Err(Error::Parse(format!(
                "message {message_number} is not GPS ephemeris 1019"
            ))
            .into());
        }
        Ok(Self {
            satellite_id: r.u(6)? as u8,
            week_number: r.u(10)? as u16,
            sv_accuracy: r.u(4)? as u8,
            code_on_l2: r.u(2)? as u8,
            idot: r.i(14)? as i32,
            iode: r.u(8)? as u8,
            t_oc: r.u(16)? as u16,
            a_f2: r.i(8)? as i16,
            a_f1: r.i(16)? as i32,
            a_f0: r.i(22)? as i32,
            iodc: r.u(10)? as u16,
            c_rs: r.i(16)? as i32,
            delta_n: r.i(16)? as i32,
            m0: r.i(32)?,
            c_uc: r.i(16)? as i32,
            eccentricity: r.u(32)?,
            c_us: r.i(16)? as i32,
            sqrt_a: r.u(32)?,
            t_oe: r.u(16)? as u16,
            c_ic: r.i(16)? as i32,
            omega0: r.i(32)?,
            c_is: r.i(16)? as i32,
            i0: r.i(32)?,
            c_rc: r.i(16)? as i32,
            omega: r.i(32)?,
            omega_dot: r.i(24)? as i32,
            t_gd: r.i(8)? as i16,
            sv_health: r.u(6)? as u8,
            l2_p_data_flag: r.flag()?,
            fit_interval: r.flag()?,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode this GPS ephemeris body (without the transport frame).
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 6-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field: an unsigned field of `n` bits holds
    /// `0..=2^n - 1`, a two's-complement one `-2^(n-1)..=2^(n-1) - 1`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 6, "GPS PRN", 1019)?;
        let mut w = FieldWriter::new(1019);
        w.u("message number", 1019, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 6)?;
        w.u("week_number", u64::from(self.week_number), 10)?;
        w.u("sv_accuracy", u64::from(self.sv_accuracy), 4)?;
        w.u("code_on_l2", u64::from(self.code_on_l2), 2)?;
        w.i("idot", i64::from(self.idot), 14)?;
        w.u("iode", u64::from(self.iode), 8)?;
        w.u("t_oc", u64::from(self.t_oc), 16)?;
        w.i("a_f2", i64::from(self.a_f2), 8)?;
        w.i("a_f1", i64::from(self.a_f1), 16)?;
        w.i("a_f0", i64::from(self.a_f0), 22)?;
        w.u("iodc", u64::from(self.iodc), 10)?;
        w.i("c_rs", i64::from(self.c_rs), 16)?;
        w.i("delta_n", i64::from(self.delta_n), 16)?;
        w.i("m0", self.m0, 32)?;
        w.i("c_uc", i64::from(self.c_uc), 16)?;
        w.u("eccentricity", self.eccentricity, 32)?;
        w.i("c_us", i64::from(self.c_us), 16)?;
        w.u("sqrt_a", self.sqrt_a, 32)?;
        w.u("t_oe", u64::from(self.t_oe), 16)?;
        w.i("c_ic", i64::from(self.c_ic), 16)?;
        w.i("omega0", self.omega0, 32)?;
        w.i("c_is", i64::from(self.c_is), 16)?;
        w.i("i0", self.i0, 32)?;
        w.i("c_rc", i64::from(self.c_rc), 16)?;
        w.i("omega", self.omega, 32)?;
        w.i("omega_dot", i64::from(self.omega_dot), 24)?;
        w.i("t_gd", i64::from(self.t_gd), 8)?;
        w.u("sv_health", u64::from(self.sv_health), 6)?;
        w.flag(self.l2_p_data_flag);
        w.flag(self.fit_interval);
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }

    /// Convert this decoded RTCM ephemeris to the broadcast record consumed by
    /// the solver. `full_week` is the caller-unrolled GPS week and must agree
    /// with the 10-bit RTCM week residue. Conversion fails with
    /// [`Error::RtcmConversion`] if the week residue disagrees, if an unrepresentable
    /// time or invalid satellite ID is encountered, if the satellite ID names an
    /// SBAS satellite (DF009 40..=63), or if the accuracy index lacks a defined
    /// numerical accuracy prediction (URA index 15) or exceeds the 4-bit domain.
    pub fn to_broadcast_record(&self, full_week: u32) -> Result<BroadcastRecord> {
        if full_week % 1024 != u32::from(self.week_number) {
            return Err(RtcmConversionError::WeekMismatch {
                message_number: 1019,
                full_week,
                week: self.week_number,
            }
            .into());
        }
        let satellite_id = self.satellite()?;
        // A DF009 SBAS satellite has no GPS LNAV record: the broadcast model
        // holds none for SBAS, and RTKLIB, which relabels it the same way,
        // positions SBAS satellites from their own GEO navigation message
        // rather than from this one. The raw message keeps every field.
        if satellite_id.system != GnssSystem::Gps {
            return Err(RtcmConversionError::NoLnavRecord {
                value: self.satellite_id,
                satellite: satellite_id,
            }
            .into());
        }
        let toe_sow = f64::from(self.t_oe) * 16.0;
        let toc_sow = f64::from(self.t_oc) * 16.0;
        let toe = gnss_week_tow(TimeScale::Gpst, full_week, toe_sow, "GPS toe")?;
        let toc = gnss_week_tow(TimeScale::Gpst, full_week, toc_sow, "GPS toc")?;
        let fit_interval_s = gps_fit_interval_from_flag(
            i64::from(u8::from(self.fit_interval)),
            i64::from(self.iode),
            i64::from(self.iodc),
        )
        .map_err(RtcmConversionError::FitInterval)?;
        Ok(BroadcastRecord {
            satellite_id,
            message: NavMessage::GpsLnav,
            issue_of_data: Some(BroadcastIssue {
                issue: u32::from(self.iode),
                message: NavMessage::GpsLnav,
            }),
            week: full_week,
            toe,
            toc,
            elements: KeplerianElements {
                sqrt_a: scaled_u(self.sqrt_a, -19),
                e: self.eccentricity as f64 * P2_33,
                m0: rtklib_semicircle(self.m0, P2_31),
                delta_n: rtklib_semicircle(self.delta_n, P2_43),
                omega0: rtklib_semicircle(self.omega0, P2_31),
                i0: rtklib_semicircle(self.i0, P2_31),
                omega: rtklib_semicircle(self.omega, P2_31),
                omega_dot: rtklib_semicircle(self.omega_dot, P2_43),
                idot: rtklib_semicircle(self.idot, P2_43),
                cuc: scaled_i(self.c_uc, -29),
                cus: scaled_i(self.c_us, -29),
                crc: scaled_i(self.c_rc, -5),
                crs: scaled_i(self.c_rs, -5),
                cic: scaled_i(self.c_ic, -29),
                cis: scaled_i(self.c_is, -29),
                toe_sow,
            },
            clock: ClockPolynomial {
                af0: scaled_i(self.a_f0, -31),
                af1: f64::from(self.a_f1) * P2_43,
                af2: f64::from(self.a_f2) * P2_55,
                toc_sow,
            },
            group_delays: BroadcastGroupDelays::gps_lnav(scaled_i(self.t_gd, -31)),
            cnav: None,
            sv_health: f64::from(self.sv_health),
            sv_accuracy_m: Some(gps_ura_to_meters(self.sv_accuracy, GnssSystem::Gps)?),
            fit_interval_s: Some(fit_interval_s),
            stated: StatedNavFields {
                orbit5_field2: Some(f64::from(self.code_on_l2)),
                orbit5_field4: Some(f64::from(u8::from(self.l2_p_data_flag))),
                orbit6_field4: Some(f64::from(self.iodc)),
                orbit7_field2: Some(fit_interval_s / SECONDS_PER_HOUR),
                ..StatedNavFields::default()
            },
        })
    }
}

/// A decoded Galileo F/NAV broadcast ephemeris (message 1045).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GalileoFnavEphemeris {
    /// Galileo SVID, decoded from the six-bit satellite field. [`Self::satellite`]
    /// validates it against the Galileo PRN range before creating a
    /// [`GnssSatelliteId`].
    pub satellite_id: u8,
    /// Galileo GST week number, as transmitted in the twelve-bit field.
    /// [`Self::to_broadcast_record`] adds the 1024-week Galileo-to-GPS epoch
    /// offset when it builds the GST-tagged reference times.
    pub week_number: u16,
    /// Ten-bit Galileo navigation-data issue copied to `BroadcastIssue.issue`.
    pub iod_nav: u16,
    /// Eight-bit Galileo SISA index; [`Self::to_broadcast_record`] converts it
    /// with the Galileo SISA table into meters.
    pub sisa: u8,
    /// Signed fourteen-bit inclination rate, scaled as 2^-43 semicircles/s in
    /// the wire message and converted to radians/s for broadcast evaluation.
    pub idot: i32,
    /// Clock reference count from the fourteen-bit field; each count is 60 s
    /// when [`Self::to_broadcast_record`] computes `toc_sow`.
    pub t_oc: u16,
    /// Signed six-bit clock drift rate, with a 2^-59 scale to s/s^2.
    pub a_f2: i16,
    /// Signed twenty-one-bit clock drift, with a 2^-46 scale to s/s.
    pub a_f1: i32,
    /// Signed thirty-one-bit clock bias, with a 2^-34 scale to seconds.
    pub a_f0: i64,
    /// Signed sixteen-bit orbit-radius sine correction, with a 2^-5 scale to
    /// meters.
    pub c_rs: i32,
    /// Signed sixteen-bit mean-motion difference, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub delta_n: i32,
    /// Signed thirty-two-bit mean anomaly, scaled as 2^-31 semicircles before
    /// conversion to radians.
    pub m0: i64,
    /// Signed sixteen-bit latitude-argument cosine correction, with a 2^-29
    /// scale to radians.
    pub c_uc: i32,
    /// Unsigned thirty-two-bit eccentricity, scaled by 2^-33 for the
    /// dimensionless broadcast element.
    pub eccentricity: u64,
    /// Signed sixteen-bit latitude-argument sine correction, with a 2^-29
    /// scale to radians.
    pub c_us: i32,
    /// Unsigned thirty-two-bit square-root semi-major axis, scaled by 2^-19
    /// to the square-root-meter value used by the broadcast evaluator.
    pub sqrt_a: u64,
    /// Ephemeris reference count from the fourteen-bit field; each count is 60 s
    /// when [`Self::to_broadcast_record`] computes `toe_sow`.
    pub t_oe: u16,
    /// Signed sixteen-bit inclination cosine correction, with a 2^-29 scale to
    /// radians.
    pub c_ic: i32,
    /// Signed thirty-two-bit ascending-node longitude, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub omega0: i64,
    /// Signed sixteen-bit inclination sine correction, with a 2^-29 scale to
    /// radians.
    pub c_is: i32,
    /// Signed thirty-two-bit reference inclination, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub i0: i64,
    /// Signed sixteen-bit orbit-radius cosine correction, with a 2^-5 scale to
    /// meters.
    pub c_rc: i32,
    /// Signed thirty-two-bit argument of perigee, scaled as 2^-31 semicircles
    /// before conversion to radians.
    pub omega: i64,
    /// Signed twenty-four-bit right-ascension rate, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub omega_dot: i32,
    /// Signed ten-bit E5a/E1 group-delay term, scaled by 2^-32 to seconds in
    /// the broadcast record.
    pub bgd_e5a_e1: i16,
    /// Two-bit E5a signal-health value. The broadcast conversion treats zero as
    /// healthy only when [`Self::e5a_data_validity`] is false.
    pub e5a_signal_health: u8,
    /// E5a data-validity flag; false is the value used by the broadcast health
    /// predicate for valid data.
    pub e5a_data_validity: bool,
    /// Seven-bit reserved tail retained by [`Self::encode`] for exact body
    /// round trips; it is not used in broadcast conversion.
    pub reserved: u8,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl GalileoFnavEphemeris {
    /// Validate the decoded SVID and return its Galileo [`GnssSatelliteId`].
    ///
    /// Refuses an SVID that does not fit the six-bit raw field or is not a
    /// spellable satellite token; see `raw_satellite`.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        raw_satellite(
            GnssSystem::Galileo,
            self.satellite_id,
            6,
            "Galileo SVID",
            1045,
        )
    }

    /// Decode an unframed RTCM 1045 body.
    ///
    /// The leading twelve-bit message number must be 1045; a different number
    /// is a parse error, and a body that ends before the fields are complete is
    /// reported as an input error.
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1045 {
            return Err(Error::Parse(format!(
                "message {message_number} is not Galileo F/NAV ephemeris 1045"
            ))
            .into());
        }
        Ok(Self {
            satellite_id: r.u(6)? as u8,
            week_number: r.u(12)? as u16,
            iod_nav: r.u(10)? as u16,
            sisa: r.u(8)? as u8,
            idot: r.i(14)? as i32,
            t_oc: r.u(14)? as u16,
            a_f2: r.i(6)? as i16,
            a_f1: r.i(21)? as i32,
            a_f0: r.i(31)?,
            c_rs: r.i(16)? as i32,
            delta_n: r.i(16)? as i32,
            m0: r.i(32)?,
            c_uc: r.i(16)? as i32,
            eccentricity: r.u(32)?,
            c_us: r.i(16)? as i32,
            sqrt_a: r.u(32)?,
            t_oe: r.u(14)? as u16,
            c_ic: r.i(16)? as i32,
            omega0: r.i(32)?,
            c_is: r.i(16)? as i32,
            i0: r.i(32)?,
            c_rc: r.i(16)? as i32,
            omega: r.i(32)?,
            omega_dot: r.i(24)? as i32,
            bgd_e5a_e1: r.i(10)? as i16,
            e5a_signal_health: r.u(2)? as u8,
            e5a_data_validity: r.flag()?,
            reserved: r.u(7)? as u8,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode the raw fields as an unframed RTCM 1045 body in decoder order.
    /// The result preserves every field, including the reserved tail, so a
    /// decode followed by an encode retains the 62-byte body used by the
    /// round-trip test.
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 6-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field: an unsigned field of `n` bits holds
    /// `0..=2^n - 1`, a two's-complement one `-2^(n-1)..=2^(n-1) - 1`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 6, "Galileo SVID", 1045)?;
        let mut w = FieldWriter::new(1045);
        w.u("message number", 1045, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 6)?;
        w.u("week_number", u64::from(self.week_number), 12)?;
        w.u("iod_nav", u64::from(self.iod_nav), 10)?;
        w.u("sisa", u64::from(self.sisa), 8)?;
        w.i("idot", i64::from(self.idot), 14)?;
        w.u("t_oc", u64::from(self.t_oc), 14)?;
        w.i("a_f2", i64::from(self.a_f2), 6)?;
        w.i("a_f1", i64::from(self.a_f1), 21)?;
        w.i("a_f0", self.a_f0, 31)?;
        w.i("c_rs", i64::from(self.c_rs), 16)?;
        w.i("delta_n", i64::from(self.delta_n), 16)?;
        w.i("m0", self.m0, 32)?;
        w.i("c_uc", i64::from(self.c_uc), 16)?;
        w.u("eccentricity", self.eccentricity, 32)?;
        w.i("c_us", i64::from(self.c_us), 16)?;
        w.u("sqrt_a", self.sqrt_a, 32)?;
        w.u("t_oe", u64::from(self.t_oe), 14)?;
        w.i("c_ic", i64::from(self.c_ic), 16)?;
        w.i("omega0", self.omega0, 32)?;
        w.i("c_is", i64::from(self.c_is), 16)?;
        w.i("i0", self.i0, 32)?;
        w.i("c_rc", i64::from(self.c_rc), 16)?;
        w.i("omega", self.omega, 32)?;
        w.i("omega_dot", i64::from(self.omega_dot), 24)?;
        w.i("bgd_e5a_e1", i64::from(self.bgd_e5a_e1), 10)?;
        w.u("e5a_signal_health", u64::from(self.e5a_signal_health), 2)?;
        w.flag(self.e5a_data_validity);
        w.u("reserved", u64::from(self.reserved), 7)?;
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }

    /// Convert this raw F/NAV message into the Galileo broadcast record used by
    /// the orbital evaluator. Reference counts become seconds of GST week,
    /// orbital and clock integers receive their broadcast scale factors, and
    /// `iod_nav`, SISA, group delay, and health are copied into their canonical
    /// record fields; an invalid SVID, overflowing aligned week, or SISA index
    /// lacking a defined numerical accuracy prediction (spare indices 126..=254
    /// or NAPA 255) is rejected with [`Error::RtcmConversion`].
    pub fn to_broadcast_record(&self) -> Result<BroadcastRecord> {
        galileo_to_record(
            self.satellite()?,
            u32::from(self.week_number),
            self.iod_nav,
            self.sisa,
            self.idot,
            self.t_oc,
            self.a_f2,
            self.a_f1,
            self.a_f0,
            self.c_rs,
            self.delta_n,
            self.m0,
            self.c_uc,
            self.eccentricity,
            self.c_us,
            self.sqrt_a,
            self.t_oe,
            self.c_ic,
            self.omega0,
            self.c_is,
            self.i0,
            self.c_rc,
            self.omega,
            self.omega_dot,
            self.bgd_e5a_e1,
            0,
            raw_health(self.e5a_signal_health == 0 && !self.e5a_data_validity),
            NavMessage::GalileoFnav,
        )
    }
}

/// A decoded Galileo I/NAV broadcast ephemeris (message 1046).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GalileoInavEphemeris {
    /// Galileo SVID, decoded from the six-bit satellite field. [`Self::satellite`]
    /// validates it against the Galileo PRN range before creating a
    /// [`GnssSatelliteId`].
    pub satellite_id: u8,
    /// Galileo GST week number, as transmitted in the twelve-bit field.
    /// [`Self::to_broadcast_record`] adds the 1024-week Galileo-to-GPS epoch
    /// offset when it builds the GST-tagged reference times.
    pub week_number: u16,
    /// Ten-bit Galileo navigation-data issue copied to `BroadcastIssue.issue`.
    pub iod_nav: u16,
    /// Eight-bit Galileo SISA index; [`Self::to_broadcast_record`] converts it
    /// with the Galileo SISA table into meters.
    pub sisa_index: u8,
    /// Signed fourteen-bit inclination rate, scaled as 2^-43 semicircles/s in
    /// the wire message and converted to radians/s for broadcast evaluation.
    pub idot: i32,
    /// Clock reference count from the fourteen-bit field; each count is 60 s
    /// when [`Self::to_broadcast_record`] computes `toc_sow`.
    pub t_oc: u16,
    /// Signed six-bit clock drift rate, with a 2^-59 scale to s/s^2.
    pub a_f2: i16,
    /// Signed twenty-one-bit clock drift, with a 2^-46 scale to s/s.
    pub a_f1: i32,
    /// Signed thirty-one-bit clock bias, with a 2^-34 scale to seconds.
    pub a_f0: i64,
    /// Signed sixteen-bit orbit-radius sine correction, with a 2^-5 scale to
    /// meters.
    pub c_rs: i32,
    /// Signed sixteen-bit mean-motion difference, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub delta_n: i32,
    /// Signed thirty-two-bit mean anomaly, scaled as 2^-31 semicircles before
    /// conversion to radians.
    pub m0: i64,
    /// Signed sixteen-bit latitude-argument cosine correction, with a 2^-29
    /// scale to radians.
    pub c_uc: i32,
    /// Unsigned thirty-two-bit eccentricity, scaled by 2^-33 for the
    /// dimensionless broadcast element.
    pub eccentricity: u64,
    /// Signed sixteen-bit latitude-argument sine correction, with a 2^-29
    /// scale to radians.
    pub c_us: i32,
    /// Unsigned thirty-two-bit square-root semi-major axis, scaled by 2^-19
    /// to the square-root-meter value used by the broadcast evaluator.
    pub sqrt_a: u64,
    /// Ephemeris reference count from the fourteen-bit field; each count is 60 s
    /// when [`Self::to_broadcast_record`] computes `toe_sow`.
    pub t_oe: u16,
    /// Signed sixteen-bit inclination cosine correction, with a 2^-29 scale to
    /// radians.
    pub c_ic: i32,
    /// Signed thirty-two-bit ascending-node longitude, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub omega0: i64,
    /// Signed sixteen-bit inclination sine correction, with a 2^-29 scale to
    /// radians.
    pub c_is: i32,
    /// Signed thirty-two-bit reference inclination, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub i0: i64,
    /// Signed sixteen-bit orbit-radius cosine correction, with a 2^-5 scale to
    /// meters.
    pub c_rc: i32,
    /// Signed thirty-two-bit argument of perigee, scaled as 2^-31 semicircles
    /// before conversion to radians.
    pub omega: i64,
    /// Signed twenty-four-bit right-ascension rate, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub omega_dot: i32,
    /// Signed ten-bit E5a/E1 group-delay term, scaled by 2^-32 to seconds in
    /// the broadcast record.
    pub bgd_e5a_e1: i16,
    /// Signed ten-bit E5b/E1 group-delay term, scaled by 2^-32 to seconds in
    /// the broadcast record.
    pub bgd_e5b_e1: i16,
    /// Two-bit E5b signal-health value; it must be zero, with both validity
    /// flags false and E1b health zero, for the broadcast record to be healthy.
    pub e5b_signal_health: u8,
    /// E5b data-validity flag; false is required by the combined healthy-data
    /// predicate in broadcast conversion.
    pub e5b_data_validity: bool,
    /// Two-bit E1b signal-health value; it must be zero, with both validity
    /// flags false and E5b health zero, for the broadcast record to be healthy.
    pub e1b_signal_health: u8,
    /// E1b data-validity flag; false is required by the combined healthy-data
    /// predicate in broadcast conversion.
    pub e1b_data_validity: bool,
    /// Two-bit reserved tail retained by [`Self::encode`] for exact body round
    /// trips; it is not used in broadcast conversion.
    pub reserved: u8,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl GalileoInavEphemeris {
    /// Validate the decoded SVID and return its Galileo [`GnssSatelliteId`].
    ///
    /// Refuses an SVID that does not fit the six-bit raw field or is not a
    /// spellable satellite token; see `raw_satellite`.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        raw_satellite(
            GnssSystem::Galileo,
            self.satellite_id,
            6,
            "Galileo SVID",
            1046,
        )
    }

    /// Decode an unframed RTCM 1046 body.
    ///
    /// The leading twelve-bit message number must be 1046; a different number
    /// is a parse error, and a body that ends before the fields are complete is
    /// reported as an input error.
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1046 {
            return Err(Error::Parse(format!(
                "message {message_number} is not Galileo I/NAV ephemeris 1046"
            ))
            .into());
        }
        Ok(Self {
            satellite_id: r.u(6)? as u8,
            week_number: r.u(12)? as u16,
            iod_nav: r.u(10)? as u16,
            sisa_index: r.u(8)? as u8,
            idot: r.i(14)? as i32,
            t_oc: r.u(14)? as u16,
            a_f2: r.i(6)? as i16,
            a_f1: r.i(21)? as i32,
            a_f0: r.i(31)?,
            c_rs: r.i(16)? as i32,
            delta_n: r.i(16)? as i32,
            m0: r.i(32)?,
            c_uc: r.i(16)? as i32,
            eccentricity: r.u(32)?,
            c_us: r.i(16)? as i32,
            sqrt_a: r.u(32)?,
            t_oe: r.u(14)? as u16,
            c_ic: r.i(16)? as i32,
            omega0: r.i(32)?,
            c_is: r.i(16)? as i32,
            i0: r.i(32)?,
            c_rc: r.i(16)? as i32,
            omega: r.i(32)?,
            omega_dot: r.i(24)? as i32,
            bgd_e5a_e1: r.i(10)? as i16,
            bgd_e5b_e1: r.i(10)? as i16,
            e5b_signal_health: r.u(2)? as u8,
            e5b_data_validity: r.flag()?,
            e1b_signal_health: r.u(2)? as u8,
            e1b_data_validity: r.flag()?,
            reserved: r.u(2)? as u8,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode the raw fields as an unframed RTCM 1046 body in decoder order.
    /// The result preserves every field, including the reserved tail, so a
    /// decode followed by an encode retains the 63-byte body used by the
    /// round-trip test.
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 6-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field: an unsigned field of `n` bits holds
    /// `0..=2^n - 1`, a two's-complement one `-2^(n-1)..=2^(n-1) - 1`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 6, "Galileo SVID", 1046)?;
        let mut w = FieldWriter::new(1046);
        w.u("message number", 1046, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 6)?;
        w.u("week_number", u64::from(self.week_number), 12)?;
        w.u("iod_nav", u64::from(self.iod_nav), 10)?;
        w.u("sisa_index", u64::from(self.sisa_index), 8)?;
        w.i("idot", i64::from(self.idot), 14)?;
        w.u("t_oc", u64::from(self.t_oc), 14)?;
        w.i("a_f2", i64::from(self.a_f2), 6)?;
        w.i("a_f1", i64::from(self.a_f1), 21)?;
        w.i("a_f0", self.a_f0, 31)?;
        w.i("c_rs", i64::from(self.c_rs), 16)?;
        w.i("delta_n", i64::from(self.delta_n), 16)?;
        w.i("m0", self.m0, 32)?;
        w.i("c_uc", i64::from(self.c_uc), 16)?;
        w.u("eccentricity", self.eccentricity, 32)?;
        w.i("c_us", i64::from(self.c_us), 16)?;
        w.u("sqrt_a", self.sqrt_a, 32)?;
        w.u("t_oe", u64::from(self.t_oe), 14)?;
        w.i("c_ic", i64::from(self.c_ic), 16)?;
        w.i("omega0", self.omega0, 32)?;
        w.i("c_is", i64::from(self.c_is), 16)?;
        w.i("i0", self.i0, 32)?;
        w.i("c_rc", i64::from(self.c_rc), 16)?;
        w.i("omega", self.omega, 32)?;
        w.i("omega_dot", i64::from(self.omega_dot), 24)?;
        w.i("bgd_e5a_e1", i64::from(self.bgd_e5a_e1), 10)?;
        w.i("bgd_e5b_e1", i64::from(self.bgd_e5b_e1), 10)?;
        w.u("e5b_signal_health", u64::from(self.e5b_signal_health), 2)?;
        w.flag(self.e5b_data_validity);
        w.u("e1b_signal_health", u64::from(self.e1b_signal_health), 2)?;
        w.flag(self.e1b_data_validity);
        w.u("reserved", u64::from(self.reserved), 2)?;
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }

    /// Convert this raw I/NAV message into the Galileo broadcast record used by
    /// the orbital evaluator. Reference counts become seconds of GST week,
    /// orbital and clock integers receive their broadcast scale factors, and
    /// both group delays plus the combined signal-health state are retained;
    /// an invalid SVID, overflowing aligned week, or SISA index lacking a
    /// defined numerical accuracy prediction (spare indices 126..=254 or NAPA
    /// 255) is rejected with [`Error::RtcmConversion`].
    pub fn to_broadcast_record(&self) -> Result<BroadcastRecord> {
        galileo_to_record(
            self.satellite()?,
            u32::from(self.week_number),
            self.iod_nav,
            self.sisa_index,
            self.idot,
            self.t_oc,
            self.a_f2,
            self.a_f1,
            self.a_f0,
            self.c_rs,
            self.delta_n,
            self.m0,
            self.c_uc,
            self.eccentricity,
            self.c_us,
            self.sqrt_a,
            self.t_oe,
            self.c_ic,
            self.omega0,
            self.c_is,
            self.i0,
            self.c_rc,
            self.omega,
            self.omega_dot,
            self.bgd_e5a_e1,
            self.bgd_e5b_e1,
            raw_health(
                self.e1b_signal_health == 0
                    && !self.e1b_data_validity
                    && self.e5b_signal_health == 0
                    && !self.e5b_data_validity,
            ),
            NavMessage::GalileoInav,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn galileo_to_record(
    satellite_id: GnssSatelliteId,
    week: u32,
    iod_nav: u16,
    sisa: u8,
    idot: i32,
    t_oc: u16,
    a_f2: i16,
    a_f1: i32,
    a_f0: i64,
    c_rs: i32,
    delta_n: i32,
    m0: i64,
    c_uc: i32,
    eccentricity: u64,
    c_us: i32,
    sqrt_a: u64,
    t_oe: u16,
    c_ic: i32,
    omega0: i64,
    c_is: i32,
    i0: i64,
    c_rc: i32,
    omega: i64,
    omega_dot: i32,
    bgd_e5a_e1: i16,
    bgd_e5b_e1: i16,
    sv_health: f64,
    message: NavMessage,
) -> Result<BroadcastRecord> {
    let toe_sow = f64::from(t_oe) * 60.0;
    let toc_sow = f64::from(t_oc) * 60.0;
    let gps_aligned_week = week
        .checked_add(GALILEO_WEEK_OFFSET_TO_GPS)
        .ok_or(RtcmConversionError::GalileoWeekOverflow)?;
    let toe = gnss_week_tow(TimeScale::Gst, gps_aligned_week, toe_sow, "Galileo toe")?;
    let toc = gnss_week_tow(TimeScale::Gst, gps_aligned_week, toc_sow, "Galileo toc")?;
    Ok(BroadcastRecord {
        satellite_id,
        message,
        issue_of_data: Some(BroadcastIssue {
            issue: u32::from(iod_nav),
            message,
        }),
        week: gps_aligned_week,
        toe,
        toc,
        elements: KeplerianElements {
            sqrt_a: scaled_u(sqrt_a, -19),
            e: eccentricity as f64 * P2_33,
            m0: rtklib_semicircle(m0, P2_31),
            delta_n: rtklib_semicircle(delta_n, P2_43),
            omega0: rtklib_semicircle(omega0, P2_31),
            i0: rtklib_semicircle(i0, P2_31),
            omega: rtklib_semicircle(omega, P2_31),
            omega_dot: rtklib_semicircle(omega_dot, P2_43),
            idot: rtklib_semicircle(idot, P2_43),
            cuc: scaled_i(c_uc, -29),
            cus: scaled_i(c_us, -29),
            crc: scaled_i(c_rc, -5),
            crs: scaled_i(c_rs, -5),
            cic: scaled_i(c_ic, -29),
            cis: scaled_i(c_is, -29),
            toe_sow,
        },
        clock: ClockPolynomial {
            af0: a_f0 as f64 * P2_34,
            af1: f64::from(a_f1) * P2_46,
            af2: f64::from(a_f2) * P2_59,
            toc_sow,
        },
        group_delays: BroadcastGroupDelays::galileo(
            f64::from(bgd_e5a_e1) * P2_32,
            f64::from(bgd_e5b_e1) * P2_32,
        ),
        cnav: None,
        sv_health,
        sv_accuracy_m: Some(galileo_sisa_m(sisa)?),
        fit_interval_s: None,
        // The data-source word RTKLIB's RTCM decoder states for each message: I/NAV E1-B
        // and E5b-I with the E5b,E1 clock (517), F/NAV E5a-I with the E5a,E1 clock (258).
        stated: StatedNavFields {
            orbit5_field2: Some(match message {
                NavMessage::GalileoFnav => f64::from(0b10 | (1 << 8)),
                _ => f64::from(0b101 | (1 << 9)),
            }),
            ..StatedNavFields::default()
        },
    })
}

/// A decoded BeiDou broadcast ephemeris (message 1042).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BeidouEphemeris {
    /// BeiDou satellite number, decoded from the six-bit satellite field.
    /// [`Self::satellite`] validates it against the BeiDou PRN range before
    /// creating a [`GnssSatelliteId`].
    pub satellite_id: u8,
    /// Native BeiDou BDT week from the thirteen-bit field; the conversion uses
    /// it unchanged for the record week and both BDT reference times.
    pub week_number: u16,
    /// Four-bit BeiDou signal-in-space accuracy index, mapped to meters by the
    /// GPS URA table used in [`Self::to_broadcast_record`].
    pub sv_urai: u8,
    /// Signed fourteen-bit inclination rate, scaled as 2^-43 semicircles/s and
    /// converted to radians/s for broadcast evaluation.
    pub idot: i32,
    /// Five-bit ephemeris-data issue copied to `BroadcastIssue.issue`; the
    /// message is D1 or D2 according to the satellite's GEO classification.
    pub aode: u8,
    /// Clock reference count from the seventeen-bit field; each count is 8 s
    /// when [`Self::to_broadcast_record`] computes `toc_sow`.
    pub t_oc: u32,
    /// Signed eleven-bit clock drift rate, with a 2^-66 scale to s/s^2.
    pub a_f2: i16,
    /// Signed twenty-two-bit clock drift, with a 2^-50 scale to s/s.
    pub a_f1: i32,
    /// Signed twenty-four-bit clock bias, with a 2^-33 scale to seconds.
    pub a_f0: i32,
    /// Five-bit clock-data issue retained for raw round trips; broadcast issue
    /// metadata comes from [`Self::aode`] instead.
    pub aodc: u8,
    /// Signed eighteen-bit orbit-radius sine correction, with a 2^-6 scale to
    /// meters.
    pub c_rs: i32,
    /// Signed sixteen-bit mean-motion difference, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub delta_n: i32,
    /// Signed thirty-two-bit mean anomaly, scaled as 2^-31 semicircles before
    /// conversion to radians.
    pub m0: i64,
    /// Signed eighteen-bit latitude-argument cosine correction, with a 2^-31
    /// scale to radians.
    pub c_uc: i32,
    /// Unsigned thirty-two-bit eccentricity, scaled by 2^-33 for the
    /// dimensionless broadcast element.
    pub eccentricity: u64,
    /// Signed eighteen-bit latitude-argument sine correction, with a 2^-31
    /// scale to radians.
    pub c_us: i32,
    /// Unsigned thirty-two-bit square-root semi-major axis, scaled by 2^-19
    /// to the square-root-meter value used by the broadcast evaluator.
    pub sqrt_a: u64,
    /// Ephemeris reference count from the seventeen-bit field; each count is 8 s
    /// when [`Self::to_broadcast_record`] computes `toe_sow`.
    pub t_oe: u32,
    /// Signed eighteen-bit inclination cosine correction, with a 2^-31 scale to
    /// radians.
    pub c_ic: i32,
    /// Signed thirty-two-bit ascending-node longitude, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub omega0: i64,
    /// Signed eighteen-bit inclination sine correction, with a 2^-31 scale to
    /// radians.
    pub c_is: i32,
    /// Signed thirty-two-bit reference inclination, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub i0: i64,
    /// Signed eighteen-bit orbit-radius cosine correction, with a 2^-6 scale to
    /// meters.
    pub c_rc: i32,
    /// Signed thirty-two-bit argument of perigee, scaled as 2^-31 semicircles
    /// before conversion to radians.
    pub omega: i64,
    /// Signed twenty-four-bit right-ascension rate, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub omega_dot: i32,
    /// Signed ten-bit TGD1 value, multiplied by 1e-10 to produce seconds in the
    /// BeiDou group-delay record.
    pub t_gd1: i16,
    /// Signed ten-bit TGD2 value, multiplied by 1e-10 to produce seconds in the
    /// BeiDou group-delay record.
    pub t_gd2: i16,
    /// BeiDou health flag; false becomes `0.0` and true becomes `1.0` in the
    /// broadcast record.
    pub sv_health: bool,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl BeidouEphemeris {
    /// Validate the decoded satellite number and return its BeiDou
    /// [`GnssSatelliteId`].
    ///
    /// Refuses a satellite number that does not fit the six-bit raw field or is
    /// not a spellable satellite token; see `raw_satellite`. The value is
    /// taken as the BeiDou satellite number exactly as transmitted, with no
    /// offset applied.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        raw_satellite(
            GnssSystem::BeiDou,
            self.satellite_id,
            6,
            "BeiDou satellite ID",
            1042,
        )
    }

    /// Decode an unframed RTCM 1042 body.
    ///
    /// The leading twelve-bit message number must be 1042; a different number
    /// is a parse error, and a body that ends before the fields are complete is
    /// reported as an input error.
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1042 {
            return Err(Error::Parse(format!(
                "message {message_number} is not BeiDou ephemeris 1042"
            ))
            .into());
        }
        Ok(Self {
            satellite_id: r.u(6)? as u8,
            week_number: r.u(13)? as u16,
            sv_urai: r.u(4)? as u8,
            idot: r.i(14)? as i32,
            aode: r.u(5)? as u8,
            t_oc: r.u(17)? as u32,
            a_f2: r.i(11)? as i16,
            a_f1: r.i(22)? as i32,
            a_f0: r.i(24)? as i32,
            aodc: r.u(5)? as u8,
            c_rs: r.i(18)? as i32,
            delta_n: r.i(16)? as i32,
            m0: r.i(32)?,
            c_uc: r.i(18)? as i32,
            eccentricity: r.u(32)?,
            c_us: r.i(18)? as i32,
            sqrt_a: r.u(32)?,
            t_oe: r.u(17)? as u32,
            c_ic: r.i(18)? as i32,
            omega0: r.i(32)?,
            c_is: r.i(18)? as i32,
            i0: r.i(32)?,
            c_rc: r.i(18)? as i32,
            omega: r.i(32)?,
            omega_dot: r.i(24)? as i32,
            t_gd1: r.i(10)? as i16,
            t_gd2: r.i(10)? as i16,
            sv_health: r.flag()?,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode the raw fields as an unframed RTCM 1042 body in decoder order.
    /// The result preserves every field, including both delay terms, so a
    /// decode followed by an encode retains the 64-byte body used by the
    /// round-trip test.
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 6-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field: an unsigned field of `n` bits holds
    /// `0..=2^n - 1`, a two's-complement one `-2^(n-1)..=2^(n-1) - 1`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 6, "BeiDou satellite ID", 1042)?;
        let mut w = FieldWriter::new(1042);
        w.u("message number", 1042, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 6)?;
        w.u("week_number", u64::from(self.week_number), 13)?;
        w.u("sv_urai", u64::from(self.sv_urai), 4)?;
        w.i("idot", i64::from(self.idot), 14)?;
        w.u("aode", u64::from(self.aode), 5)?;
        w.u("t_oc", u64::from(self.t_oc), 17)?;
        w.i("a_f2", i64::from(self.a_f2), 11)?;
        w.i("a_f1", i64::from(self.a_f1), 22)?;
        w.i("a_f0", i64::from(self.a_f0), 24)?;
        w.u("aodc", u64::from(self.aodc), 5)?;
        w.i("c_rs", i64::from(self.c_rs), 18)?;
        w.i("delta_n", i64::from(self.delta_n), 16)?;
        w.i("m0", self.m0, 32)?;
        w.i("c_uc", i64::from(self.c_uc), 18)?;
        w.u("eccentricity", self.eccentricity, 32)?;
        w.i("c_us", i64::from(self.c_us), 18)?;
        w.u("sqrt_a", self.sqrt_a, 32)?;
        w.u("t_oe", u64::from(self.t_oe), 17)?;
        w.i("c_ic", i64::from(self.c_ic), 18)?;
        w.i("omega0", self.omega0, 32)?;
        w.i("c_is", i64::from(self.c_is), 18)?;
        w.i("i0", self.i0, 32)?;
        w.i("c_rc", i64::from(self.c_rc), 18)?;
        w.i("omega", self.omega, 32)?;
        w.i("omega_dot", i64::from(self.omega_dot), 24)?;
        w.i("t_gd1", i64::from(self.t_gd1), 10)?;
        w.i("t_gd2", i64::from(self.t_gd2), 10)?;
        w.flag(self.sv_health);
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }

    /// Convert this raw message into the BDT-tagged BeiDou broadcast record
    /// used by the orbital evaluator. The satellite selects the D1 or D2
    /// message tag, integer fields receive their broadcast scales, and both
    /// TGD terms are retained; an invalid satellite, unrepresentable time, or
    /// URA index lacking a defined numerical accuracy prediction (index 15) or
    /// exceeding the 4-bit domain is rejected with [`Error::RtcmConversion`].
    pub fn to_broadcast_record(&self) -> Result<BroadcastRecord> {
        let satellite_id = self.satellite()?;
        let week = u32::from(self.week_number);
        let toe_sow = f64::from(self.t_oe) * 8.0;
        let toc_sow = f64::from(self.t_oc) * 8.0;
        let toe = gnss_week_tow(TimeScale::Bdt, week, toe_sow, "BeiDou toe")?;
        let toc = gnss_week_tow(TimeScale::Bdt, week, toc_sow, "BeiDou toc")?;
        let message = if crate::rinex_nav::is_beidou_geo(satellite_id) {
            NavMessage::BeidouD2
        } else {
            NavMessage::BeidouD1
        };
        Ok(BroadcastRecord {
            satellite_id,
            message,
            issue_of_data: Some(BroadcastIssue {
                issue: u32::from(self.aode),
                message,
            }),
            week,
            toe,
            toc,
            elements: KeplerianElements {
                sqrt_a: scaled_u(self.sqrt_a, -19),
                e: self.eccentricity as f64 * P2_33,
                m0: rtklib_semicircle(self.m0, P2_31),
                delta_n: rtklib_semicircle(self.delta_n, P2_43),
                omega0: rtklib_semicircle(self.omega0, P2_31),
                i0: rtklib_semicircle(self.i0, P2_31),
                omega: rtklib_semicircle(self.omega, P2_31),
                omega_dot: rtklib_semicircle(self.omega_dot, P2_43),
                idot: rtklib_semicircle(self.idot, P2_43),
                cuc: scaled_i(self.c_uc, -31),
                cus: scaled_i(self.c_us, -31),
                crc: scaled_i(self.c_rc, -6),
                crs: scaled_i(self.c_rs, -6),
                cic: scaled_i(self.c_ic, -31),
                cis: scaled_i(self.c_is, -31),
                toe_sow,
            },
            clock: ClockPolynomial {
                af0: f64::from(self.a_f0) * P2_33,
                af1: scaled_i(self.a_f1, -50),
                af2: f64::from(self.a_f2) * P2_66,
                toc_sow,
            },
            group_delays: BroadcastGroupDelays::beidou(
                f64::from(self.t_gd1) * 1.0e-10,
                f64::from(self.t_gd2) * 1.0e-10,
            ),
            cnav: None,
            sv_health: f64::from(u8::from(self.sv_health)),
            sv_accuracy_m: Some(gps_ura_to_meters(self.sv_urai, GnssSystem::BeiDou)?),
            fit_interval_s: None,
            stated: StatedNavFields {
                orbit7_field2: Some(f64::from(self.aodc)),
                ..StatedNavFields::default()
            },
        })
    }
}

/// A decoded QZSS broadcast ephemeris (message 1044).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QzssEphemeris {
    /// QZSS satellite number, decoded from the four-bit satellite field.
    /// [`Self::satellite`] validates it against the QZSS PRN range before
    /// creating a [`GnssSatelliteId`].
    pub satellite_id: u8,
    /// Clock reference count from the sixteen-bit field; each count is 16 s
    /// when [`Self::to_broadcast_record`] computes `toc_sow`.
    pub t_oc: u16,
    /// Signed eight-bit clock drift rate, with a 2^-55 scale to s/s^2.
    pub a_f2: i16,
    /// Signed sixteen-bit clock drift, with a 2^-43 scale to s/s.
    pub a_f1: i32,
    /// Signed twenty-two-bit clock bias, with a 2^-31 scale to seconds.
    pub a_f0: i32,
    /// Eight-bit ephemeris-data issue copied to `BroadcastIssue.issue`.
    pub iode: u8,
    /// Signed sixteen-bit orbit-radius sine correction, with a 2^-5 scale to
    /// meters.
    pub c_rs: i32,
    /// Signed sixteen-bit mean-motion difference, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub delta_n: i32,
    /// Signed thirty-two-bit mean anomaly, scaled as 2^-31 semicircles before
    /// conversion to radians.
    pub m0: i64,
    /// Signed sixteen-bit latitude-argument cosine correction, with a 2^-29
    /// scale to radians.
    pub c_uc: i32,
    /// Unsigned thirty-two-bit eccentricity, scaled by 2^-33 for the
    /// dimensionless broadcast element.
    pub eccentricity: u64,
    /// Signed sixteen-bit latitude-argument sine correction, with a 2^-29
    /// scale to radians.
    pub c_us: i32,
    /// Unsigned thirty-two-bit square-root semi-major axis, scaled by 2^-19
    /// to the square-root-meter value used by the broadcast evaluator.
    pub sqrt_a: u64,
    /// Ephemeris reference count from the sixteen-bit field; each count is 16 s
    /// when [`Self::to_broadcast_record`] computes `toe_sow`.
    pub t_oe: u16,
    /// Signed sixteen-bit inclination cosine correction, with a 2^-29 scale to
    /// radians.
    pub c_ic: i32,
    /// Signed thirty-two-bit ascending-node longitude, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub omega0: i64,
    /// Signed sixteen-bit inclination sine correction, with a 2^-29 scale to
    /// radians.
    pub c_is: i32,
    /// Signed thirty-two-bit reference inclination, scaled as 2^-31
    /// semicircles before conversion to radians.
    pub i0: i64,
    /// Signed sixteen-bit orbit-radius cosine correction, with a 2^-5 scale to
    /// meters.
    pub c_rc: i32,
    /// Signed thirty-two-bit argument of perigee, scaled as 2^-31 semicircles
    /// before conversion to radians.
    pub omega: i64,
    /// Signed twenty-four-bit right-ascension rate, scaled as 2^-43
    /// semicircles/s before conversion to radians/s.
    pub omega_dot: i32,
    /// Signed fourteen-bit inclination rate, scaled as 2^-43 semicircles/s and
    /// converted to radians/s for broadcast evaluation.
    pub idot: i32,
    /// Two-bit L2 code value retained by [`Self::encode`]; the broadcast record
    /// does not consume this raw signal indicator.
    pub codes_on_l2: u8,
    /// Ten-bit GPS week residue checked against the caller-supplied `full_week`
    /// by [`Self::to_broadcast_record`].
    pub week_number: u16,
    /// Four-bit GPS URA index, mapped to meters by the GPS URA table.
    pub ura: u8,
    /// Six-bit satellite-health word copied numerically to the broadcast
    /// record, where zero is the healthy convention.
    pub sv_health: u8,
    /// Signed eight-bit GPS-style group-delay value, scaled by 2^-31 to
    /// seconds.
    pub t_gd: i16,
    /// Ten-bit clock-data issue retained for exact encoding; broadcast issue
    /// metadata comes from [`Self::iode`] instead.
    pub iodc: u16,
    /// Fit-interval flag: false becomes two hours and true becomes six hours in
    /// `BroadcastRecord.fit_interval_s`.
    pub fit_interval: bool,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl QzssEphemeris {
    /// Validate the decoded satellite number and return its QZSS
    /// [`GnssSatelliteId`].
    ///
    /// The 1044 satellite field is four bits, so only `1..=15` converts; see
    /// `raw_satellite`. The shared satellite-token range is wider than that,
    /// which is why the width is checked here rather than left to the
    /// identifier constructor.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        raw_satellite(
            GnssSystem::Qzss,
            self.satellite_id,
            4,
            "QZSS satellite ID",
            1044,
        )
    }

    /// Decode an unframed RTCM 1044 body.
    ///
    /// The leading twelve-bit message number must be 1044; a different number
    /// is a parse error, and a body that ends before the fields are complete is
    /// reported as an input error.
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1044 {
            return Err(Error::Parse(format!(
                "message {message_number} is not QZSS ephemeris 1044"
            ))
            .into());
        }
        Ok(Self {
            satellite_id: r.u(4)? as u8,
            t_oc: r.u(16)? as u16,
            a_f2: r.i(8)? as i16,
            a_f1: r.i(16)? as i32,
            a_f0: r.i(22)? as i32,
            iode: r.u(8)? as u8,
            c_rs: r.i(16)? as i32,
            delta_n: r.i(16)? as i32,
            m0: r.i(32)?,
            c_uc: r.i(16)? as i32,
            eccentricity: r.u(32)?,
            c_us: r.i(16)? as i32,
            sqrt_a: r.u(32)?,
            t_oe: r.u(16)? as u16,
            c_ic: r.i(16)? as i32,
            omega0: r.i(32)?,
            c_is: r.i(16)? as i32,
            i0: r.i(32)?,
            c_rc: r.i(16)? as i32,
            omega: r.i(32)?,
            omega_dot: r.i(24)? as i32,
            idot: r.i(14)? as i32,
            codes_on_l2: r.u(2)? as u8,
            week_number: r.u(10)? as u16,
            ura: r.u(4)? as u8,
            sv_health: r.u(6)? as u8,
            t_gd: r.i(8)? as i16,
            iodc: r.u(10)? as u16,
            fit_interval: r.flag()?,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode the raw fields as an unframed RTCM 1044 body in decoder order.
    /// The result preserves every field, including the clock-data issue, so a
    /// decode followed by an encode retains the 61-byte body used by the
    /// round-trip test.
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 4-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field: an unsigned field of `n` bits holds
    /// `0..=2^n - 1`, a two's-complement one `-2^(n-1)..=2^(n-1) - 1`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 4, "QZSS satellite ID", 1044)?;
        let mut w = FieldWriter::new(1044);
        w.u("message number", 1044, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 4)?;
        w.u("t_oc", u64::from(self.t_oc), 16)?;
        w.i("a_f2", i64::from(self.a_f2), 8)?;
        w.i("a_f1", i64::from(self.a_f1), 16)?;
        w.i("a_f0", i64::from(self.a_f0), 22)?;
        w.u("iode", u64::from(self.iode), 8)?;
        w.i("c_rs", i64::from(self.c_rs), 16)?;
        w.i("delta_n", i64::from(self.delta_n), 16)?;
        w.i("m0", self.m0, 32)?;
        w.i("c_uc", i64::from(self.c_uc), 16)?;
        w.u("eccentricity", self.eccentricity, 32)?;
        w.i("c_us", i64::from(self.c_us), 16)?;
        w.u("sqrt_a", self.sqrt_a, 32)?;
        w.u("t_oe", u64::from(self.t_oe), 16)?;
        w.i("c_ic", i64::from(self.c_ic), 16)?;
        w.i("omega0", self.omega0, 32)?;
        w.i("c_is", i64::from(self.c_is), 16)?;
        w.i("i0", self.i0, 32)?;
        w.i("c_rc", i64::from(self.c_rc), 16)?;
        w.i("omega", self.omega, 32)?;
        w.i("omega_dot", i64::from(self.omega_dot), 24)?;
        w.i("idot", i64::from(self.idot), 14)?;
        w.u("codes_on_l2", u64::from(self.codes_on_l2), 2)?;
        w.u("week_number", u64::from(self.week_number), 10)?;
        w.u("ura", u64::from(self.ura), 4)?;
        w.u("sv_health", u64::from(self.sv_health), 6)?;
        w.i("t_gd", i64::from(self.t_gd), 8)?;
        w.u("iodc", u64::from(self.iodc), 10)?;
        w.flag(self.fit_interval);
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }

    /// Convert this raw message into the GPST-tagged QZSS L/NAV broadcast record
    /// used by the orbital evaluator. `full_week` must have the same ten-bit
    /// residue as [`Self::week_number`]; reference counts and scale factors are
    /// applied before the record is returned, and mismatched weeks, invalid
    /// satellite IDs, unrepresentable times, or URA indices lacking a defined
    /// numerical accuracy prediction (index 15) or exceeding the 4-bit domain
    /// are rejected with [`Error::RtcmConversion`].
    pub fn to_broadcast_record(&self, full_week: u32) -> Result<BroadcastRecord> {
        if full_week % 1024 != u32::from(self.week_number) {
            return Err(RtcmConversionError::WeekMismatch {
                message_number: 1044,
                full_week,
                week: self.week_number,
            }
            .into());
        }
        let satellite_id = self.satellite()?;
        let toe_sow = f64::from(self.t_oe) * 16.0;
        let toc_sow = f64::from(self.t_oc) * 16.0;
        let toe = gnss_week_tow(TimeScale::Gpst, full_week, toe_sow, "QZSS toe")?;
        let toc = gnss_week_tow(TimeScale::Gpst, full_week, toc_sow, "QZSS toc")?;
        Ok(BroadcastRecord {
            satellite_id,
            message: NavMessage::QzssLnav,
            issue_of_data: Some(BroadcastIssue {
                issue: u32::from(self.iode),
                message: NavMessage::QzssLnav,
            }),
            week: full_week,
            toe,
            toc,
            elements: KeplerianElements {
                sqrt_a: scaled_u(self.sqrt_a, -19),
                e: self.eccentricity as f64 * P2_33,
                m0: rtklib_semicircle(self.m0, P2_31),
                delta_n: rtklib_semicircle(self.delta_n, P2_43),
                omega0: rtklib_semicircle(self.omega0, P2_31),
                i0: rtklib_semicircle(self.i0, P2_31),
                omega: rtklib_semicircle(self.omega, P2_31),
                omega_dot: rtklib_semicircle(self.omega_dot, P2_43),
                idot: rtklib_semicircle(self.idot, P2_43),
                cuc: scaled_i(self.c_uc, -29),
                cus: scaled_i(self.c_us, -29),
                crc: scaled_i(self.c_rc, -5),
                crs: scaled_i(self.c_rs, -5),
                cic: scaled_i(self.c_ic, -29),
                cis: scaled_i(self.c_is, -29),
                toe_sow,
            },
            clock: ClockPolynomial {
                af0: scaled_i(self.a_f0, -31),
                af1: f64::from(self.a_f1) * P2_43,
                af2: f64::from(self.a_f2) * P2_55,
                toc_sow,
            },
            group_delays: BroadcastGroupDelays::gps_lnav(scaled_i(self.t_gd, -31)),
            cnav: None,
            sv_health: f64::from(self.sv_health),
            sv_accuracy_m: Some(gps_ura_to_meters(self.ura, GnssSystem::Qzss)?),
            // IS-QZSS-PNT: flag 0 is a two-hour fit, 1 more than two hours; RTKLIB
            // `decode_type1044` and `decode_eph` both read 1 as four hours, so a record
            // from RTCM and the same record from RINEX agree.
            fit_interval_s: Some(crate::rinex_nav::qzss_fit_interval_s(f64::from(u8::from(
                self.fit_interval,
            )))),
            stated: StatedNavFields {
                orbit5_field2: Some(f64::from(self.codes_on_l2)),
                orbit6_field4: Some(f64::from(self.iodc)),
                orbit7_field2: Some(f64::from(u8::from(self.fit_interval))),
                ..StatedNavFields::default()
            },
        })
    }
}

/// A decoded GLONASS broadcast ephemeris (message 1020).
///
/// The orbit position / velocity / acceleration terms use sign-and-magnitude
/// integers (DF111..DF119). Every field below is the raw transmitted integer;
/// the noted scale factors recover km, km/s, km/s^2, and seconds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlonassEphemeris {
    /// GLONASS satellite slot number (DF038, 6 bits).
    pub satellite_id: u8,
    /// Frequency channel number (DF040, 5 bits; the wire value is k + 7).
    pub frequency_channel: u8,
    /// Almanac health C_n (DF104).
    pub almanac_health: bool,
    /// Almanac health availability (DF105).
    pub almanac_health_availability: bool,
    /// P1 flag (DF106, 2 bits).
    pub p1: u8,
    /// Frame time t_k (DF107, 12 bits).
    pub t_k: u16,
    /// MSB of the B_n health word (DF108).
    pub b_n_msb: bool,
    /// P2 flag (DF109).
    pub p2: bool,
    /// Ephemeris reference time t_b (DF110, 7 bits).
    pub t_b: u8,
    /// X-velocity (DF111, sign-magnitude 24-bit, scale 2^-20 km/s).
    pub xn_dot: i32,
    /// X-position (DF112, sign-magnitude 27-bit, scale 2^-11 km).
    pub xn: i32,
    /// X-acceleration (DF113, sign-magnitude 5-bit, scale 2^-30 km/s^2).
    pub xn_dot_dot: i8,
    /// Y-velocity (DF114, sign-magnitude 24-bit, scale 2^-20 km/s).
    pub yn_dot: i32,
    /// Y-position (DF115, sign-magnitude 27-bit, scale 2^-11 km).
    pub yn: i32,
    /// Y-acceleration (DF116, sign-magnitude 5-bit, scale 2^-30 km/s^2).
    pub yn_dot_dot: i8,
    /// Z-velocity (DF117, sign-magnitude 24-bit, scale 2^-20 km/s).
    pub zn_dot: i32,
    /// Z-position (DF118, sign-magnitude 27-bit, scale 2^-11 km).
    pub zn: i32,
    /// Z-acceleration (DF119, sign-magnitude 5-bit, scale 2^-30 km/s^2).
    pub zn_dot_dot: i8,
    /// P3 flag (DF120).
    pub p3: bool,
    /// Relative carrier-frequency offset gamma_n (DF121, sign-magnitude 11-bit,
    /// scale 2^-40).
    pub gamma_n: i16,
    /// GLONASS-M P flag (DF122, 2 bits).
    pub m_p: u8,
    /// Third-string l_n health flag (DF123).
    pub m_l_n_third: bool,
    /// Clock bias tau_n (DF124, sign-magnitude 22-bit, scale 2^-30 s).
    pub tau_n: i32,
    /// Inter-frequency bias delta_tau_n (DF125, sign-magnitude 5-bit, scale
    /// 2^-30 s).
    pub delta_tau_n: i8,
    /// Age of operation E_n (DF126, 5 bits, days).
    pub e_n: u8,
    /// GLONASS-M P4 flag (DF127).
    pub m_p4: bool,
    /// GLONASS-M F_t accuracy index (DF128, 4 bits).
    pub m_f_t: u8,
    /// GLONASS-M N_t calendar day number (DF129, 11 bits).
    pub m_n_t: u16,
    /// GLONASS-M M satellite type (DF130, 2 bits).
    pub m_m: u8,
    /// Additional data availability (DF131).
    pub additional_data_available: bool,
    /// N_A almanac reference day (DF132, 11 bits).
    pub n_a: u16,
    /// System time scale offset tau_c (DF133, sign-magnitude 32-bit, scale
    /// 2^-31 s).
    pub tau_c: i64,
    /// GLONASS-M N_4 four-year interval number (DF134, 5 bits).
    pub m_n4: u8,
    /// GLONASS-M tau_GPS offset to GPS time (DF135, sign-magnitude 22-bit, scale
    /// 2^-30 s).
    pub m_tau_gps: i32,
    /// Fifth-string l_n health flag (DF136).
    pub m_l_n_fifth: bool,
    /// Reserved field DF001 (7 bits), preserved for exact round-trip.
    pub reserved: u8,
    /// The sign-magnitude fields transmitted as negative zero: sign bit set,
    /// magnitude zero. Each is read as `0`, as RTKLIB `getbitg` reads it, and
    /// its bit here (one of the `NEGATIVE_ZERO_*` constants) keeps the sign so
    /// the body re-encodes as transmitted. Zero for a message built by hand.
    pub negative_zero: u16,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl GlonassEphemeris {
    /// [`Self::negative_zero`] bit for `xn_dot` (DF111).
    pub const NEGATIVE_ZERO_XN_DOT: u16 = 1 << 0;
    /// [`Self::negative_zero`] bit for `xn` (DF112).
    pub const NEGATIVE_ZERO_XN: u16 = 1 << 1;
    /// [`Self::negative_zero`] bit for `xn_dot_dot` (DF113).
    pub const NEGATIVE_ZERO_XN_DOT_DOT: u16 = 1 << 2;
    /// [`Self::negative_zero`] bit for `yn_dot` (DF114).
    pub const NEGATIVE_ZERO_YN_DOT: u16 = 1 << 3;
    /// [`Self::negative_zero`] bit for `yn` (DF115).
    pub const NEGATIVE_ZERO_YN: u16 = 1 << 4;
    /// [`Self::negative_zero`] bit for `yn_dot_dot` (DF116).
    pub const NEGATIVE_ZERO_YN_DOT_DOT: u16 = 1 << 5;
    /// [`Self::negative_zero`] bit for `zn_dot` (DF117).
    pub const NEGATIVE_ZERO_ZN_DOT: u16 = 1 << 6;
    /// [`Self::negative_zero`] bit for `zn` (DF118).
    pub const NEGATIVE_ZERO_ZN: u16 = 1 << 7;
    /// [`Self::negative_zero`] bit for `zn_dot_dot` (DF119).
    pub const NEGATIVE_ZERO_ZN_DOT_DOT: u16 = 1 << 8;
    /// [`Self::negative_zero`] bit for `gamma_n` (DF121).
    pub const NEGATIVE_ZERO_GAMMA_N: u16 = 1 << 9;
    /// [`Self::negative_zero`] bit for `tau_n` (DF124).
    pub const NEGATIVE_ZERO_TAU_N: u16 = 1 << 10;
    /// [`Self::negative_zero`] bit for `delta_tau_n` (DF125).
    pub const NEGATIVE_ZERO_DELTA_TAU_N: u16 = 1 << 11;
    /// [`Self::negative_zero`] bit for `tau_c` (DF133).
    pub const NEGATIVE_ZERO_TAU_C: u16 = 1 << 12;
    /// [`Self::negative_zero`] bit for `m_tau_gps` (DF135).
    pub const NEGATIVE_ZERO_M_TAU_GPS: u16 = 1 << 13;
    /// Every defined [`Self::negative_zero`] bit.
    const NEGATIVE_ZERO_FIELDS: u16 = (1 << 14) - 1;

    fn is_negative_zero(&self, field: u16) -> bool {
        self.negative_zero & field != 0
    }

    /// The satellite identifier for this ephemeris.
    ///
    /// Refuses a slot number that does not fit the six-bit raw field or is not a
    /// spellable satellite token; see `raw_satellite`. Extended slots above
    /// the 24-satellite nominal constellation, such as `R28`, are ordinary
    /// six-bit values and convert normally.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        raw_satellite(
            GnssSystem::Glonass,
            self.satellite_id,
            6,
            "GLONASS slot",
            1020,
        )
    }

    /// Convert this RTCM 1020 message to a GLONASS broadcast record.
    ///
    /// `reception_gpst_j2000_s` gives the reception epoch in GPS seconds since
    /// J2000. Its UTC label places the reference time and message frame time
    /// within half a day of reception, including before the GPS origin. The record
    /// carries the position, velocity and acceleration in SI units and the
    /// clock bias as `-tau_n`. Bits 7 and 8 of its status flags hold the
    /// transmitted type indicator `M`. RTKLIB `decode_type1020` reads `M` from
    /// the first two bits of the calendar day number `N_T`.
    ///
    /// Returns [`Error::RtcmConversion`] for an invalid slot, a frequency
    /// channel above 31, a status field (`p1`, `m_p` or `m_m`) above 3,
    /// an age, accuracy, orbit or clock value wider than its field, a frame
    /// time outside 00:00:00 through 23:59:30, or a reference time outside
    /// quarter-hours 0 through 95. The reception time must fit the continuous
    /// whole-second range, and the record must hold the reference epoch exactly.
    pub fn to_broadcast_record(&self, reception_gpst_j2000_s: f64) -> Result<GlonassRecord> {
        const P2_30: f64 = 1.0 / 1_073_741_824.0;
        const P2_40: f64 = 9.094_947_017_729_28e-13;

        let satellite_id = self.satellite()?;
        if self.frequency_channel > 31 {
            return Err(RtcmConversionError::GlonassFrequencyChannelOutOfRange {
                value: self.frequency_channel,
            }
            .into());
        }
        for (field, value) in [("p1", self.p1), ("m_p", self.m_p), ("m_m", self.m_m)] {
            if value > 3 {
                return Err(RtcmConversionError::GlonassStatusOutOfRange { field, value }.into());
            }
        }
        for (field, value, width) in [("e_n", self.e_n, 5), ("m_f_t", self.m_f_t, 4)] {
            if value >= 1 << width {
                return Err(RtcmConversionError::GlonassUnsignedOutOfRange {
                    field,
                    value,
                    width,
                }
                .into());
            }
        }
        for (field, value, width) in [
            ("xn", i64::from(self.xn), 27),
            ("yn", i64::from(self.yn), 27),
            ("zn", i64::from(self.zn), 27),
            ("xn_dot", i64::from(self.xn_dot), 24),
            ("yn_dot", i64::from(self.yn_dot), 24),
            ("zn_dot", i64::from(self.zn_dot), 24),
            ("xn_dot_dot", i64::from(self.xn_dot_dot), 5),
            ("yn_dot_dot", i64::from(self.yn_dot_dot), 5),
            ("zn_dot_dot", i64::from(self.zn_dot_dot), 5),
            ("gamma_n", i64::from(self.gamma_n), 11),
            ("tau_n", i64::from(self.tau_n), 22),
            ("delta_tau_n", i64::from(self.delta_tau_n), 5),
        ] {
            if !fits_sign_magnitude(value, width) {
                return Err(RtcmConversionError::GlonassSignMagnitudeOutOfRange {
                    field,
                    value,
                    width,
                }
                .into());
            }
        }
        // Validate the local time before placing it on the nearest UTC day.
        let hour = self.t_k >> 7;
        let minute = (self.t_k >> 1) & 63;
        if hour >= 24 {
            return Err(RtcmConversionError::TimeNotRepresentable {
                field: "GLONASS t_k hour",
            }
            .into());
        }
        if minute >= 60 {
            return Err(RtcmConversionError::TimeNotRepresentable {
                field: "GLONASS t_k minute",
            }
            .into());
        }
        if self.t_b >= 96 {
            return Err(RtcmConversionError::TimeNotRepresentable {
                field: "GLONASS t_b",
            }
            .into());
        }
        let reception = RtklibEpoch::from_binary_seconds(reception_gpst_j2000_s)
            .and_then(RtklibEpoch::gps_to_utc)
            .ok_or(RtcmConversionError::TimeNotRepresentable {
                field: "GLONASS reception time",
            })?;
        let tow = reception.gps_time_of_week();
        // Before the GPS origin, time2gpst can give a negative time of week.
        // Count from the preceding midnight so one day adjustment suffices.
        let tod = tow.rem_euclid(SECONDS_PER_DAY);
        let week_s = SECONDS_PER_WEEK as i128;
        let gps_epoch_to_j2000 = GPS_EPOCH_TO_J2000_S as i128;
        let reception_s = i128::from(reception.parts().0) + gps_epoch_to_j2000;
        let week = reception_s / week_s;
        let midnight = week * week_s + (tow - tod) as i128;
        let midpoint_offset = |midpoint_tod: f64| {
            if reception_s < 0 {
                // RTKLIB leaves pre-GPS reception in GPST. Compare against
                // the UTC midpoint in GPST using the record's signed offset.
                let midpoint = midnight + midpoint_tod as i128 - gps_epoch_to_j2000;
                gps_minus_utc_at_utc_j2000_s(midpoint as f64)
            } else {
                0.0
            }
        };
        let place = |glonass_tod: f64| {
            let mut utc_tod = glonass_tod - GLONASST_MINUS_UTC_S;
            let half_day = SECONDS_PER_DAY / 2.0;
            if utc_tod < (tod - midpoint_offset(utc_tod + half_day)) - half_day {
                utc_tod += SECONDS_PER_DAY;
            } else if utc_tod > (tod - midpoint_offset(utc_tod - half_day)) + half_day {
                utc_tod -= SECONDS_PER_DAY;
            }
            midnight + utc_tod as i128
        };
        let toe = place(f64::from(self.t_b) * 900.0) - gps_epoch_to_j2000;
        let frame_time = place(
            f64::from(hour) * SECONDS_PER_HOUR
                + f64::from(minute) * 60.0
                + f64::from(self.t_k & 1) * 30.0,
        );
        let toe_utc_j2000_s = toe as f64;
        // Compare as i128 so the cast back is exact even just above i64::MAX.
        if i64::try_from(toe).is_err() || toe_utc_j2000_s as i128 != toe {
            return Err(RtcmConversionError::TimeNotRepresentable {
                field: "GLONASS toe",
            }
            .into());
        }
        let scale = |value: i32, zero_bit, factor| {
            if value == 0 && self.is_negative_zero(zero_bit) {
                -0.0
            } else {
                f64::from(value) * factor
            }
        };
        let pos_m = [
            (self.xn, Self::NEGATIVE_ZERO_XN),
            (self.yn, Self::NEGATIVE_ZERO_YN),
            (self.zn, Self::NEGATIVE_ZERO_ZN),
        ]
        .map(|(value, bit)| scale(value, bit, 1.0 / 2048.0) * 1000.0);
        let vel_m_s = [
            (self.xn_dot, Self::NEGATIVE_ZERO_XN_DOT),
            (self.yn_dot, Self::NEGATIVE_ZERO_YN_DOT),
            (self.zn_dot, Self::NEGATIVE_ZERO_ZN_DOT),
        ]
        .map(|(value, bit)| scale(value, bit, 1.0 / 1_048_576.0) * 1000.0);
        let acc_m_s2 = [
            (self.xn_dot_dot, Self::NEGATIVE_ZERO_XN_DOT_DOT),
            (self.yn_dot_dot, Self::NEGATIVE_ZERO_YN_DOT_DOT),
            (self.zn_dot_dot, Self::NEGATIVE_ZERO_ZN_DOT_DOT),
        ]
        .map(|(value, bit)| scale(i32::from(value), bit, P2_30) * 1000.0);
        let freq_channel = i32::from(self.frequency_channel) - 7;
        let health_flags = u8::from(self.almanac_health)
            | (u8::from(self.almanac_health_availability) << 1)
            | (u8::from(self.m_l_n_third) << 2);
        let status_flags = (u16::from(self.m_m) << 7)
            | (u16::from(self.m_p4) << 6)
            | (u16::from(self.p3) << 5)
            | (u16::from(self.p2) << 4)
            | (u16::from(self.p1) << 2)
            | u16::from(self.m_p);
        Ok(GlonassRecord {
            satellite_id,
            toe_utc_j2000_s,
            epoch_utc_j2000_s: toe_utc_j2000_s,
            pos_m,
            vel_m_s,
            acc_m_s2,
            clk_bias: -scale(self.tau_n, Self::NEGATIVE_ZERO_TAU_N, P2_30),
            gamma_n: scale(i32::from(self.gamma_n), Self::NEGATIVE_ZERO_GAMMA_N, P2_40),
            sv_health: f64::from(u8::from(self.b_n_msb)),
            freq_channel,
            stated_freq_channel: freq_channel,
            message_frame_time_s: Some(frame_time.rem_euclid(week_s) as f64),
            age_days: Some(f64::from(self.e_n)),
            status_flags: Some(f64::from(status_flags)),
            l1_l2_group_delay_field_s: Some(scale(
                i32::from(self.delta_tau_n),
                Self::NEGATIVE_ZERO_DELTA_TAU_N,
                P2_30,
            )),
            urai: Some(f64::from(self.m_f_t)),
            health_flags: Some(f64::from(health_flags)),
        })
    }

    /// Decode a message 1020 body (without the transport frame).
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1020 {
            return Err(Error::Parse(format!(
                "message {message_number} is not GLONASS ephemeris 1020"
            ))
            .into());
        }
        let mut negative_zero = 0u16;
        let mut ism = |r: &mut BitReader<'_>, bits: usize, field: u16| -> DecodeResult<i64> {
            let (value, is_negative_zero) = r.ism_signed_zero(bits)?;
            if is_negative_zero {
                negative_zero |= field;
            }
            Ok(value)
        };
        let mut eph = Self {
            satellite_id: r.u(6)? as u8,
            frequency_channel: r.u(5)? as u8,
            almanac_health: r.flag()?,
            almanac_health_availability: r.flag()?,
            p1: r.u(2)? as u8,
            t_k: r.u(12)? as u16,
            b_n_msb: r.flag()?,
            p2: r.flag()?,
            t_b: r.u(7)? as u8,
            xn_dot: ism(r, 24, Self::NEGATIVE_ZERO_XN_DOT)? as i32,
            xn: ism(r, 27, Self::NEGATIVE_ZERO_XN)? as i32,
            xn_dot_dot: ism(r, 5, Self::NEGATIVE_ZERO_XN_DOT_DOT)? as i8,
            yn_dot: ism(r, 24, Self::NEGATIVE_ZERO_YN_DOT)? as i32,
            yn: ism(r, 27, Self::NEGATIVE_ZERO_YN)? as i32,
            yn_dot_dot: ism(r, 5, Self::NEGATIVE_ZERO_YN_DOT_DOT)? as i8,
            zn_dot: ism(r, 24, Self::NEGATIVE_ZERO_ZN_DOT)? as i32,
            zn: ism(r, 27, Self::NEGATIVE_ZERO_ZN)? as i32,
            zn_dot_dot: ism(r, 5, Self::NEGATIVE_ZERO_ZN_DOT_DOT)? as i8,
            p3: r.flag()?,
            gamma_n: ism(r, 11, Self::NEGATIVE_ZERO_GAMMA_N)? as i16,
            m_p: r.u(2)? as u8,
            m_l_n_third: r.flag()?,
            tau_n: ism(r, 22, Self::NEGATIVE_ZERO_TAU_N)? as i32,
            delta_tau_n: ism(r, 5, Self::NEGATIVE_ZERO_DELTA_TAU_N)? as i8,
            e_n: r.u(5)? as u8,
            m_p4: r.flag()?,
            m_f_t: r.u(4)? as u8,
            m_n_t: r.u(11)? as u16,
            m_m: r.u(2)? as u8,
            additional_data_available: r.flag()?,
            n_a: r.u(11)? as u16,
            tau_c: ism(r, 32, Self::NEGATIVE_ZERO_TAU_C)?,
            m_n4: r.u(5)? as u8,
            m_tau_gps: ism(r, 22, Self::NEGATIVE_ZERO_M_TAU_GPS)? as i32,
            m_l_n_fifth: r.flag()?,
            reserved: r.u(7)? as u8,
            negative_zero: 0,
            trailing_bits: Vec::new(),
        };
        eph.negative_zero = negative_zero;
        Ok(eph)
    }

    /// Encode this GLONASS ephemeris body (without the transport frame).
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 6-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field (a sign-magnitude field holds
    /// `-(2^(n-1) - 1)..=2^(n-1) - 1`), when [`Self::negative_zero`] marks a
    /// field that holds a nonzero value, or when it sets a bit that names no
    /// field.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 6, "GLONASS slot", 1020)?;
        if self.negative_zero & !Self::NEGATIVE_ZERO_FIELDS != 0 {
            return Err(RtcmEncodeError::NegativeZeroMask {
                message_number: 1020,
                mask: self.negative_zero,
            }
            .into());
        }
        let mut w = FieldWriter::new(1020);
        w.u("message number", 1020, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 6)?;
        w.u("frequency_channel", u64::from(self.frequency_channel), 5)?;
        w.flag(self.almanac_health);
        w.flag(self.almanac_health_availability);
        w.u("p1", u64::from(self.p1), 2)?;
        w.u("t_k", u64::from(self.t_k), 12)?;
        w.flag(self.b_n_msb);
        w.flag(self.p2);
        w.u("t_b", u64::from(self.t_b), 7)?;
        w.ism(
            "xn_dot",
            i64::from(self.xn_dot),
            24,
            self.is_negative_zero(Self::NEGATIVE_ZERO_XN_DOT),
        )?;
        w.ism(
            "xn",
            i64::from(self.xn),
            27,
            self.is_negative_zero(Self::NEGATIVE_ZERO_XN),
        )?;
        w.ism(
            "xn_dot_dot",
            i64::from(self.xn_dot_dot),
            5,
            self.is_negative_zero(Self::NEGATIVE_ZERO_XN_DOT_DOT),
        )?;
        w.ism(
            "yn_dot",
            i64::from(self.yn_dot),
            24,
            self.is_negative_zero(Self::NEGATIVE_ZERO_YN_DOT),
        )?;
        w.ism(
            "yn",
            i64::from(self.yn),
            27,
            self.is_negative_zero(Self::NEGATIVE_ZERO_YN),
        )?;
        w.ism(
            "yn_dot_dot",
            i64::from(self.yn_dot_dot),
            5,
            self.is_negative_zero(Self::NEGATIVE_ZERO_YN_DOT_DOT),
        )?;
        w.ism(
            "zn_dot",
            i64::from(self.zn_dot),
            24,
            self.is_negative_zero(Self::NEGATIVE_ZERO_ZN_DOT),
        )?;
        w.ism(
            "zn",
            i64::from(self.zn),
            27,
            self.is_negative_zero(Self::NEGATIVE_ZERO_ZN),
        )?;
        w.ism(
            "zn_dot_dot",
            i64::from(self.zn_dot_dot),
            5,
            self.is_negative_zero(Self::NEGATIVE_ZERO_ZN_DOT_DOT),
        )?;
        w.flag(self.p3);
        w.ism(
            "gamma_n",
            i64::from(self.gamma_n),
            11,
            self.is_negative_zero(Self::NEGATIVE_ZERO_GAMMA_N),
        )?;
        w.u("m_p", u64::from(self.m_p), 2)?;
        w.flag(self.m_l_n_third);
        w.ism(
            "tau_n",
            i64::from(self.tau_n),
            22,
            self.is_negative_zero(Self::NEGATIVE_ZERO_TAU_N),
        )?;
        w.ism(
            "delta_tau_n",
            i64::from(self.delta_tau_n),
            5,
            self.is_negative_zero(Self::NEGATIVE_ZERO_DELTA_TAU_N),
        )?;
        w.u("e_n", u64::from(self.e_n), 5)?;
        w.flag(self.m_p4);
        w.u("m_f_t", u64::from(self.m_f_t), 4)?;
        w.u("m_n_t", u64::from(self.m_n_t), 11)?;
        w.u("m_m", u64::from(self.m_m), 2)?;
        w.flag(self.additional_data_available);
        w.u("n_a", u64::from(self.n_a), 11)?;
        w.ism(
            "tau_c",
            self.tau_c,
            32,
            self.is_negative_zero(Self::NEGATIVE_ZERO_TAU_C),
        )?;
        w.u("m_n4", u64::from(self.m_n4), 5)?;
        w.ism(
            "m_tau_gps",
            i64::from(self.m_tau_gps),
            22,
            self.is_negative_zero(Self::NEGATIVE_ZERO_M_TAU_GPS),
        )?;
        w.flag(self.m_l_n_fifth);
        w.u("reserved", u64::from(self.reserved), 7)?;
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }
}

impl super::TrailingBits for GpsEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

impl super::TrailingBits for GalileoFnavEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

impl super::TrailingBits for GalileoInavEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

impl super::TrailingBits for BeidouEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

impl super::TrailingBits for QzssEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

impl super::TrailingBits for GlonassEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

/// A decoded NavIC (IRNSS) broadcast ephemeris (message 1041).
///
/// The fields and their order are RTCM 10403.3 Amendment 2's message 1041
/// (DF516..DF545); the scale factors are those of the IRNSS SPS ICD, as RTKLIB
/// `decode_type1041` applies them. Every field is the raw transmitted integer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NavicEphemeris {
    /// NavIC satellite PRN (DF516, 6 bits).
    pub satellite_id: u8,
    /// Week number (DF517, 10 bits), the GPS week modulo 1024.
    pub week_number: u16,
    /// Clock bias a_f0 (DF518, int22, scale 2^-31 s).
    pub a_f0: i32,
    /// Clock drift a_f1 (DF519, int16, scale 2^-43 s/s).
    pub a_f1: i32,
    /// Clock drift rate a_f2 (DF520, int8, scale 2^-55 s/s^2).
    pub a_f2: i16,
    /// User range accuracy index (DF521, 4 bits), on the GPS URA table.
    pub ura: u8,
    /// Clock reference time t_oc (DF522, uint16, scale 16 s).
    pub t_oc: u16,
    /// Total group delay T_GD (DF523, int8, scale 2^-31 s).
    pub t_gd: i16,
    /// Mean-motion difference dn (DF524, int22, scale 2^-41 semicircles/s).
    pub delta_n: i32,
    /// Issue of data, ephemeris and clock IODEC (DF525, 8 bits).
    pub iodec: u8,
    /// The ten reserved bits after IODEC (DF526), kept for the round trip.
    pub reserved: u16,
    /// L5 health flag (DF527).
    pub l5_flag: bool,
    /// S health flag (DF528).
    pub s_flag: bool,
    /// Latitude-argument cosine correction C_uc (DF529, int15, scale 2^-28
    /// rad).
    pub c_uc: i32,
    /// Latitude-argument sine correction C_us (DF530, int15, scale 2^-28 rad).
    pub c_us: i32,
    /// Inclination cosine correction C_ic (DF531, int15, scale 2^-28 rad).
    pub c_ic: i32,
    /// Inclination sine correction C_is (DF532, int15, scale 2^-28 rad).
    pub c_is: i32,
    /// Orbit-radius cosine correction C_rc (DF533, int15, scale 2^-4 m).
    pub c_rc: i32,
    /// Orbit-radius sine correction C_rs (DF534, int15, scale 2^-4 m).
    pub c_rs: i32,
    /// Rate of inclination IDOT (DF535, int14, scale 2^-43 semicircles/s).
    pub idot: i32,
    /// Mean anomaly M_0 (DF536, int32, scale 2^-31 semicircles).
    pub m0: i64,
    /// Ephemeris reference time t_oe (DF537, uint16, scale 16 s).
    pub t_oe: u16,
    /// Eccentricity e (DF538, uint32, scale 2^-33).
    pub eccentricity: u64,
    /// Square root of the semi-major axis (DF539, uint32, scale 2^-19
    /// m^(1/2)).
    pub sqrt_a: u64,
    /// Longitude of the ascending node Omega_0 (DF540, int32, scale 2^-31
    /// semicircles).
    pub omega0: i64,
    /// Argument of perigee omega (DF541, int32, scale 2^-31 semicircles).
    pub omega: i64,
    /// Rate of right ascension Omega-dot (DF542, int22, scale 2^-41
    /// semicircles/s).
    pub omega_dot: i32,
    /// Inclination i_0 (DF543, int32, scale 2^-31 semicircles).
    pub i0: i64,
    /// The two spare bits DF544, kept for the round trip.
    pub spare_df544: u8,
    /// The two spare bits DF545, kept for the round trip.
    pub spare_df545: u8,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty when the bits after the last field
    /// are fewer than eight zeros, for every body read under
    /// [`RtcmPolicy::Strict`], and for a message built by hand; `encode`
    /// refuses a nonempty value. A tail set by hand is zero-padded to the byte
    /// when written and reads back with that padding.
    pub trailing_bits: Vec<bool>,
}

impl NavicEphemeris {
    /// The satellite identifier for this ephemeris.
    ///
    /// Refuses a `satellite_id` that does not fit the six-bit DF516 field or is
    /// not a spellable satellite token; see `raw_satellite`.
    pub fn satellite(&self) -> Result<GnssSatelliteId> {
        raw_satellite(GnssSystem::Navic, self.satellite_id, 6, "NavIC PRN", 1041)
    }

    /// The health word RTKLIB `decode_type1041` stores: the L5 flag in bit 1
    /// and the S flag in bit 0.
    pub fn health(&self) -> u8 {
        (u8::from(self.l5_flag) << 1) | u8::from(self.s_flag)
    }

    /// Decode a message 1041 body (without the transport frame).
    pub fn decode(body: &[u8]) -> Result<Self> {
        decode_body(body, &mut DecodeContext::new(RtcmPolicy::Strict), |r, _| {
            Self::read(r)
        })
        .map_err(Into::into)
    }

    pub(crate) fn read(r: &mut BitReader<'_>) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        if message_number != 1041 {
            return Err(Error::Parse(format!(
                "message {message_number} is not NavIC ephemeris 1041"
            ))
            .into());
        }
        Ok(Self {
            satellite_id: r.u(6)? as u8,
            week_number: r.u(10)? as u16,
            a_f0: r.i(22)? as i32,
            a_f1: r.i(16)? as i32,
            a_f2: r.i(8)? as i16,
            ura: r.u(4)? as u8,
            t_oc: r.u(16)? as u16,
            t_gd: r.i(8)? as i16,
            delta_n: r.i(22)? as i32,
            iodec: r.u(8)? as u8,
            reserved: r.u(10)? as u16,
            l5_flag: r.flag()?,
            s_flag: r.flag()?,
            c_uc: r.i(15)? as i32,
            c_us: r.i(15)? as i32,
            c_ic: r.i(15)? as i32,
            c_is: r.i(15)? as i32,
            c_rc: r.i(15)? as i32,
            c_rs: r.i(15)? as i32,
            idot: r.i(14)? as i32,
            m0: r.i(32)?,
            t_oe: r.u(16)? as u16,
            eccentricity: r.u(32)?,
            sqrt_a: r.u(32)?,
            omega0: r.i(32)?,
            omega: r.i(32)?,
            omega_dot: r.i(22)? as i32,
            i0: r.i(32)?,
            spare_df544: r.u(2)? as u8,
            spare_df545: r.u(2)? as u8,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode this NavIC ephemeris body (without the transport frame).
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] when `satellite_id` does not fit the 6-bit
    /// satellite field; writing it would keep only its low bits and name
    /// another satellite. [`Error::RtcmEncode`] naming the field when any
    /// other value is wider than its field: an unsigned field of `n` bits holds
    /// `0..=2^n - 1`, a two's-complement one `-2^(n-1)..=2^(n-1) - 1`.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`] nonempty
    /// `trailing_bits` are written after the last field and reported as an
    /// [`RtcmDeparture::TrailingBits`]; every other refusal of `encode` applies
    /// under both policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        raw_satellite_field(self.satellite_id, 6, "NavIC PRN", 1041)?;
        let mut w = FieldWriter::new(1041);
        w.u("message number", 1041, 12)?;
        w.u("satellite_id", u64::from(self.satellite_id), 6)?;
        w.u("week_number", u64::from(self.week_number), 10)?;
        w.i("a_f0", i64::from(self.a_f0), 22)?;
        w.i("a_f1", i64::from(self.a_f1), 16)?;
        w.i("a_f2", i64::from(self.a_f2), 8)?;
        w.u("ura", u64::from(self.ura), 4)?;
        w.u("t_oc", u64::from(self.t_oc), 16)?;
        w.i("t_gd", i64::from(self.t_gd), 8)?;
        w.i("delta_n", i64::from(self.delta_n), 22)?;
        w.u("iodec", u64::from(self.iodec), 8)?;
        w.u("reserved", u64::from(self.reserved), 10)?;
        w.flag(self.l5_flag);
        w.flag(self.s_flag);
        w.i("c_uc", i64::from(self.c_uc), 15)?;
        w.i("c_us", i64::from(self.c_us), 15)?;
        w.i("c_ic", i64::from(self.c_ic), 15)?;
        w.i("c_is", i64::from(self.c_is), 15)?;
        w.i("c_rc", i64::from(self.c_rc), 15)?;
        w.i("c_rs", i64::from(self.c_rs), 15)?;
        w.i("idot", i64::from(self.idot), 14)?;
        w.i("m0", self.m0, 32)?;
        w.u("t_oe", u64::from(self.t_oe), 16)?;
        w.u("eccentricity", self.eccentricity, 32)?;
        w.u("sqrt_a", self.sqrt_a, 32)?;
        w.i("omega0", self.omega0, 32)?;
        w.i("omega", self.omega, 32)?;
        w.i("omega_dot", i64::from(self.omega_dot), 22)?;
        w.i("i0", self.i0, 32)?;
        w.u("spare_df544", u64::from(self.spare_df544), 2)?;
        w.u("spare_df545", u64::from(self.spare_df545), 2)?;
        let departures = write_trailing(&mut w, &self.trailing_bits, policy)?;
        Ok((w.into_bytes(), departures))
    }

    /// Convert this raw message into the GPST-tagged NavIC LNAV broadcast
    /// record used by the orbital evaluator, as a RINEX NavIC record reads:
    /// the week is the GPS week, the issue is IODEC, the health is
    /// [`Self::health`], and the accuracy is the URA index on the GPS table.
    /// `full_week` must have the same ten-bit residue as
    /// [`Self::week_number`]. Mismatched weeks, invalid satellite IDs,
    /// unrepresentable times, or URA indices lacking a defined numerical
    /// accuracy prediction (index 15) are rejected with
    /// [`Error::RtcmConversion`].
    pub fn to_broadcast_record(&self, full_week: u32) -> Result<BroadcastRecord> {
        if full_week % 1024 != u32::from(self.week_number) {
            return Err(RtcmConversionError::NavicWeekMismatch {
                full_week,
                week: self.week_number,
            }
            .into());
        }
        let satellite_id = self.satellite()?;
        let toe_sow = f64::from(self.t_oe) * 16.0;
        let toc_sow = f64::from(self.t_oc) * 16.0;
        let toe = gnss_week_tow(TimeScale::Gpst, full_week, toe_sow, "NavIC toe")?;
        let toc = gnss_week_tow(TimeScale::Gpst, full_week, toc_sow, "NavIC toc")?;
        Ok(BroadcastRecord {
            satellite_id,
            message: NavMessage::NavicLnav,
            issue_of_data: Some(BroadcastIssue {
                issue: u32::from(self.iodec),
                message: NavMessage::NavicLnav,
            }),
            week: full_week,
            toe,
            toc,
            elements: KeplerianElements {
                sqrt_a: scaled_u(self.sqrt_a, -19),
                e: self.eccentricity as f64 * P2_33,
                m0: rtklib_semicircle(self.m0, P2_31),
                delta_n: rtklib_semicircle(self.delta_n, P2_41),
                omega0: rtklib_semicircle(self.omega0, P2_31),
                i0: rtklib_semicircle(self.i0, P2_31),
                omega: rtklib_semicircle(self.omega, P2_31),
                omega_dot: rtklib_semicircle(self.omega_dot, P2_41),
                idot: rtklib_semicircle(self.idot, P2_43),
                cuc: scaled_i(self.c_uc, -28),
                cus: scaled_i(self.c_us, -28),
                crc: scaled_i(self.c_rc, -4),
                crs: scaled_i(self.c_rs, -4),
                cic: scaled_i(self.c_ic, -28),
                cis: scaled_i(self.c_is, -28),
                toe_sow,
            },
            clock: ClockPolynomial {
                af0: scaled_i(self.a_f0, -31),
                af1: f64::from(self.a_f1) * P2_43,
                af2: f64::from(self.a_f2) * P2_55,
                toc_sow,
            },
            group_delays: BroadcastGroupDelays::gps_lnav(scaled_i(self.t_gd, -31)),
            cnav: None,
            sv_health: f64::from(self.health()),
            sv_accuracy_m: Some(gps_ura_to_meters(self.ura, GnssSystem::Navic)?),
            fit_interval_s: None,
            stated: StatedNavFields::default(),
        })
    }
}

impl super::TrailingBits for NavicEphemeris {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}
