//! SSR ionosphere VTEC spherical-harmonics messages: RTCM 1264 and the IGS SSR
//! message 4076 subtype 201.
//!
//! Both carry the same fields after their identification (RTCM 10403.3
//! DF472..DF478; IGS SSR Format Version 1.00, §8.4.1 Tables 24–27, pp. 42–43,
//! IDF035..IDF041): the SSR header
//! without a satellite count, a VTEC quality indicator, and one to four
//! ionospheric layers, each with its height, degree `N`, order `M`, cosine
//! coefficients `C_nm` for `m = 0..=M`, `n = m..=N` and sine coefficients
//! `S_nm` for `m = 1..=M`, `n = m..=N`, in that order. Every value is the raw
//! transmitted integer.

use std::array::from_fn;
use std::cmp::Ordering;
use std::f64::consts::PI;
use std::ops::{Add, Mul, Neg, Sub};

use crate::astro::math::exact::{nearest, Dd, Formula, Real, Undecided, Wide};
use crate::constants::SECONDS_PER_DAY as VTEC_SECONDS_PER_DAY;
use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use crate::error::{Error, Result};

use super::bits::{BitReader, FieldWriter};
use super::ssr::IGS_SSR_MESSAGE_NUMBER;
use super::{
    decode_body, write_trailing, DecodeContext, DecodeResult, RtcmConversionError, RtcmDeparture,
    RtcmEncodeError, RtcmPolicy, RtcmRecordKind, VtecEvaluationProblem,
};

/// Mean Earth radius, 6370 km (IGS SSR Format Version 1.00, section 4.5.1).
const VTEC_EARTH_RADIUS_M: f64 = 6_370_000.0;

/// Unit of the layer height, 10 km (IDF036).
const VTEC_LAYER_HEIGHT_STEP_M: f64 = 10_000.0;

/// Units of a harmonic coefficient per TECU. The resolution is 0.005 TECU
/// (IDF039, IDF040).
const VTEC_UNITS_PER_TECU: f64 = 200.0;

/// `40.3 * 10^16`, which is a double.
const VTEC_IONO_DISPERSION_CONSTANT: f64 = 40.3e16;

/// Time of day of the TEC maximum, 14:00.
const VTEC_SUN_PHASE_SHIFT_S: f64 = 50_400.0;

const VTEC_HALF_DAY_S: f64 = VTEC_SECONDS_PER_DAY / 2.0;

const RTCM_VTEC_MESSAGE_NUMBER: u16 = 1264;

/// IGS SSR message number (IDF002) of the VTEC message.
pub(crate) const IGS_SSR_VTEC_SUBTYPE: u8 = 201;

/// A decoded SSR ionosphere VTEC spherical-harmonics message: RTCM 1264, or
/// IGS SSR 4076 subtype 201.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrVtecMessage {
    /// 1264, or 4076 for the IGS SSR message.
    pub message_number: u16,
    /// IGS SSR version (IDF001, 3 bits) of a 4076 message; `None` for 1264.
    pub igs_ssr_version: Option<u8>,
    /// SSR epoch time, GPS seconds of week (DF385, IDF003, 20 bits).
    pub epoch_time_s: u32,
    /// SSR update interval index (DF391, IDF004, 4 bits).
    pub update_interval: u8,
    /// Multiple-message indicator (DF388, IDF005).
    pub multiple_message: bool,
    /// IOD SSR (DF413, IDF007, 4 bits).
    pub iod_ssr: u8,
    /// SSR provider ID (DF414, IDF008).
    pub provider_id: u16,
    /// SSR solution ID (DF415, IDF009, 4 bits).
    pub solution_id: u8,
    /// VTEC quality indicator (DF478, IDF041, 9 bits), scale 0.05 TECU.
    pub quality_indicator: u16,
    /// The ionospheric layers, one to four (the count is transmitted less one
    /// in DF472, IDF035).
    pub layers: Vec<SsrVtecLayer>,
    /// Every body bit after the last field, the zeros that align the body to a
    /// byte included, kept whenever those bits are anything other than fewer
    /// than eight zeros: read under [`RtcmPolicy::Lenient`] and written back
    /// after the last field by `encode_with_policy` under that policy, so the
    /// body re-encodes byte for byte. Empty for every body read under
    /// [`RtcmPolicy::Strict`] and for a message built by hand; `encode`
    /// refuses a nonempty value.
    pub trailing_bits: Vec<bool>,
}

/// One ionospheric layer of an SSR VTEC message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrVtecLayer {
    /// Height of the layer (DF473, IDF036, 8 bits), scale 10 km.
    pub height: u8,
    /// Spherical-harmonics degree `N`, `1..=16`; transmitted as `N - 1`
    /// (DF474, IDF037, 4 bits).
    pub degree: u8,
    /// Spherical-harmonics order `M`, `1..=16`; transmitted as `M - 1` (DF475,
    /// IDF038, 4 bits).
    pub order: u8,
    /// Cosine coefficients `C_nm` (DF476, IDF039, int16, scale 0.005 TECU) for
    /// `m = 0..=M`, `n = m..=N`, in that order.
    pub cosine: Vec<i16>,
    /// Sine coefficients `S_nm` (DF477, IDF040, int16, scale 0.005 TECU) for
    /// `m = 1..=M`, `n = m..=N`, in that order.
    pub sine: Vec<i16>,
}

/// The VTEC and mapped STEC contribution for one thin ionosphere layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsrVtecLayerEvaluation {
    /// Geocentric latitude of the layer pierce point, radians.
    pub pierce_latitude_rad: f64,
    /// Geocentric longitude of the layer pierce point, radians in `(-pi, pi]`.
    pub pierce_longitude_rad: f64,
    /// Mean-sun-fixed longitude used by the harmonic model, radians in `[0, 2*pi)`.
    /// The double nearest to a value next to the upper end can be
    /// [`TAU`](std::f64::consts::TAU), so an index computed from
    /// `longitude / TAU` can be one past the last.
    pub sun_fixed_longitude_rad: f64,
    /// Evaluated VTEC, TECU, after the specification's negative-value clamp.
    pub vtec_tecu: f64,
    /// Thin-shell mapping factor `1 / sin(elevation + central_angle)`.
    pub mapping_factor: f64,
    /// Layer slant TEC, TECU.
    pub stec_tecu: f64,
}

/// Evaluated IGS/RTCM VTEC model at one receiver-satellite geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct SsrVtecEvaluation {
    /// Per-layer geometry and TEC contributions, in message order.
    pub layers: Vec<SsrVtecLayerEvaluation>,
    /// Sum of layer slant TEC values, TECU.
    pub stec_tecu: f64,
    /// First-order ionospheric pseudorange delay at the requested frequency, m.
    pub pseudorange_delay_m: f64,
    /// First-order ionospheric carrier-phase advance at the requested frequency, m.
    pub phase_range_advance_m: f64,
}

impl SsrVtecLayer {
    /// The number of cosine and sine coefficients a layer of degree `degree`
    /// and order `order` carries: the terms of the sequence the formats state,
    /// `C_nm` for `m = 0..=M`, `n = m..=N` and `S_nm` for `m = 1..=M`,
    /// `n = m..=N`. IGS SSR v1.00 §4.5.1 requires `M <= N`; callers validating
    /// a message must enforce that relation before using these counts. Lenient
    /// codec handling of `M > N` uses this degree-limited sequence as an
    /// explicit nonconforming interpretation; for `M >= N + 2` it differs
    /// from the IGS coefficient-count formula.
    pub fn coefficient_counts(degree: u8, order: u8) -> (usize, usize) {
        let n = usize::from(degree);
        let terms = |m: usize| (n + 1).saturating_sub(m);
        let cosine = (0..=usize::from(order)).map(terms).sum();
        let sine = (1..=usize::from(order)).map(terms).sum();
        (cosine, sine)
    }
}

pub(crate) fn is_rtcm_vtec(message_number: u16) -> bool {
    message_number == RTCM_VTEC_MESSAGE_NUMBER
}

impl SsrVtecMessage {
    /// Evaluates the thin-shell model of IGS SSR Format Version 1.00, section
    /// 4.5.1.
    ///
    /// Every number returned is the exact value of the equations for the given
    /// doubles, rounded once to the nearest double, ties to even. The STEC of a
    /// layer, for example, is not the product of the rounded VTEC and mapping
    /// factor. The refusals of a satellite below the horizon and of a layer that
    /// is not above the receiver are decided on exact values too; a satellite on
    /// the horizon is accepted.
    ///
    /// # Equations
    ///
    /// The satellite position is that at signal transmission. It is turned into
    /// the frame of reception about the z axis by the angle
    /// `-omega |satellite - receiver| / c`. The pierce point of a layer is where
    /// the straight line from the receiver to the satellite meets the sphere of
    /// radius `R = 6370 km + height` about the origin. Its latitude is
    /// geocentric. The sun-fixed longitude is
    /// `longitude + (t - 50400) pi / 43200` modulo `2 pi`, where `t` is
    /// `gps_seconds_of_day`, the SSR epoch modulo 86400 s and not a later query
    /// time.
    ///
    /// The VTEC is the sum of `(C_nm cos(m l) + S_nm sin(m l)) P_nm(sin b)` for
    /// the sun-fixed longitude `l` and the latitude `b`. The `P_nm` are the fully
    /// normalized associated Legendre functions without the factor `(-1)^m`,
    /// whose squares have the sum `2n + 1` over the orders of a degree. A
    /// negative sum is replaced by zero. The mapping factor is
    /// `1 / sin(E + psi)` for the elevation `E` at the receiver and the angle
    /// `psi` between receiver and pierce point, seen from the origin. The delay is
    /// `40.3e16 STEC / f^2` for the STEC in TECU, summed over the layers.
    ///
    /// # Constants
    ///
    /// The numbers printed in the specification are exact: 6370 km, 0.005 TECU
    /// for a coefficient unit, 40.3, 50400 s, 43200 s. The Earth's rotation rate
    /// and the speed of light are not printed there; they are the doubles
    /// [`OMEGA_E_DOT_RAD_S`] and [`C_M_S`].
    ///
    /// # Definitions
    ///
    /// - The longitude of a pierce point on the Earth's axis is zero, and that of
    ///   one opposite to the zero meridian is pi.
    /// - The double nearest to a sun-fixed longitude just below `2 pi` can be
    ///   [`TAU`](std::f64::consts::TAU), which is below `2 pi`.
    /// - A zero is positive, except for a phase advance of zero, which is `-0.0`.
    /// - A layer with a coefficient of `-32768`, which marks one that is not
    ///   available, is refused.
    pub fn evaluate(
        &self,
        receiver_ecef_m: [f64; 3],
        satellite_transmit_ecef_m: [f64; 3],
        gps_seconds_of_day: f64,
        frequency_hz: f64,
    ) -> Result<SsrVtecEvaluation> {
        if !gps_seconds_of_day.is_finite()
            || !(0.0..VTEC_SECONDS_PER_DAY).contains(&gps_seconds_of_day)
        {
            return Err(vtec_error(VtecEvaluationProblem::ComputationTime));
        }
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err(vtec_error(VtecEvaluationProblem::Frequency));
        }
        if !receiver_ecef_m.iter().all(|c| c.is_finite())
            || !satellite_transmit_ecef_m.iter().all(|c| c.is_finite())
        {
            return Err(vtec_error(VtecEvaluationProblem::NonFiniteCoordinates));
        }
        let valid_identity = match (self.message_number, self.igs_ssr_version) {
            (RTCM_VTEC_MESSAGE_NUMBER, None) => true,
            (IGS_SSR_MESSAGE_NUMBER, Some(version)) => version <= 7,
            _ => false,
        };
        if !valid_identity {
            return Err(vtec_error(VtecEvaluationProblem::MessageIdentity {
                message_number: self.message_number,
            }));
        }
        if !(1..=4).contains(&self.layers.len()) {
            return Err(vtec_error(VtecEvaluationProblem::LayerCount {
                layers: self.layers.len(),
            }));
        }
        for (layer_index, layer) in self.layers.iter().enumerate() {
            if layer.degree == 0
                || layer.degree > 16
                || layer.order == 0
                || layer.order > 16
                || layer.order > layer.degree
            {
                return Err(vtec_error(VtecEvaluationProblem::LayerDegreeOrder {
                    layer_index,
                    degree: layer.degree,
                    order: layer.order,
                }));
            }
            let (cosine_expected, sine_expected) =
                SsrVtecLayer::coefficient_counts(layer.degree, layer.order);
            if layer.cosine.len() != cosine_expected || layer.sine.len() != sine_expected {
                return Err(vtec_error(VtecEvaluationProblem::CoefficientCounts {
                    layer_index,
                    cosine_expected,
                    cosine_actual: layer.cosine.len(),
                    sine_expected,
                    sine_actual: layer.sine.len(),
                }));
            }
            if layer.cosine.contains(&i16::MIN) || layer.sine.contains(&i16::MIN) {
                return Err(vtec_error(VtecEvaluationProblem::UnavailableCoefficient {
                    layer_index,
                }));
            }
        }

        if receiver_ecef_m == [0.0; 3]
            || satellite_transmit_ecef_m == [0.0; 3]
            || receiver_ecef_m == satellite_transmit_ecef_m
        {
            return Err(vtec_error(VtecEvaluationProblem::InvalidGeometry));
        }

        let shells = ThinShells {
            layers: &self.layers,
            receiver: receiver_ecef_m,
            satellite: satellite_transmit_ecef_m,
            seconds_of_day: gps_seconds_of_day,
            frequency: frequency_hz,
        };
        if self.layers.len() == 1 {
            shells.solve::<9>()
        } else {
            shells.solve::<27>()
        }
    }

    /// Decode a 1264 or 4076 subtype 201 body (without the transport frame)
    /// under [`RtcmPolicy::Strict`]: bits after the last field other than the
    /// zero byte alignment are refused.
    pub fn decode(body: &[u8]) -> Result<Self> {
        Self::decode_with_policy(body, RtcmPolicy::Strict).map(|(message, _)| message)
    }

    /// Decode under `policy`, returning departures read under the lenient
    /// policy. For an order above degree, lenient decoding follows the
    /// transmitted coefficient sequence (`m` through `min(M, N)`); this is
    /// explicitly nonconforming and for `M >= N + 2` differs from the IGS
    /// count formula. Strict decoding refuses the layer.
    pub fn decode_with_policy(
        body: &[u8],
        policy: RtcmPolicy,
    ) -> Result<(Self, Vec<RtcmDeparture>)> {
        let mut ctx = DecodeContext::new(policy);
        let message = decode_body(body, &mut ctx, Self::read)?;
        Ok((message, ctx.into_departures()))
    }

    pub(crate) fn read(r: &mut BitReader<'_>, ctx: &mut DecodeContext) -> DecodeResult<Self> {
        let message_number = r.u(12)? as u16;
        let igs_ssr_version = match message_number {
            RTCM_VTEC_MESSAGE_NUMBER => None,
            IGS_SSR_MESSAGE_NUMBER => {
                let version = r.u(3)? as u8;
                let subtype = r.u(8)? as u8;
                if subtype != IGS_SSR_VTEC_SUBTYPE {
                    return Err(Error::Parse(format!(
                        "IGS SSR message number {subtype} is not the VTEC message 201"
                    ))
                    .into());
                }
                Some(version)
            }
            _ => {
                return Err(Error::Parse(format!(
                    "message {message_number} is not an SSR VTEC message 1264/4076"
                ))
                .into());
            }
        };
        let epoch_time_s = r.u(20)? as u32;
        let update_interval = r.u(4)? as u8;
        let multiple_message = r.flag()?;
        let iod_ssr = r.u(4)? as u8;
        let provider_id = r.u(16)? as u16;
        let solution_id = r.u(4)? as u8;
        let quality_indicator = r.u(9)? as u16;
        let layer_count = r.u(2)? as usize + 1;
        let mut layers = Vec::with_capacity(layer_count);
        for layer_index in 0..layer_count {
            let height = r.u(8)? as u8;
            let degree = r.u(4)? as u8 + 1;
            let order = r.u(4)? as u8 + 1;
            if order > degree {
                ctx.depart(RtcmDeparture::OrderExceedsDegree {
                    message_number,
                    layer_index,
                    degree,
                    order,
                })?;
            }
            let (cosines, sines) = SsrVtecLayer::coefficient_counts(degree, order);
            let mut cosine = Vec::with_capacity(cosines);
            for _ in 0..cosines {
                cosine.push(r.i(16)? as i16);
            }
            let mut sine = Vec::with_capacity(sines);
            for _ in 0..sines {
                sine.push(r.i(16)? as i16);
            }
            layers.push(SsrVtecLayer {
                height,
                degree,
                order,
                cosine,
                sine,
            });
        }
        Ok(Self {
            message_number,
            igs_ssr_version,
            epoch_time_s,
            update_interval,
            multiple_message,
            iod_ssr,
            provider_id,
            solution_id,
            quality_indicator,
            layers,
            trailing_bits: Vec::new(),
        })
    }

    /// Encode this message body (without the transport frame).
    ///
    /// # Errors
    ///
    /// [`Error::RtcmEncode`] naming what the message cannot state: a message
    /// number other than 1264 and 4076, an IGS SSR version held for 1264 or
    /// missing for 4076, no layer or more than four, a degree or order outside
    /// `1..=16`, an order greater than degree under strict policy, a coefficient
    /// list whose length differs from the count the
    /// degree and order give ([`SsrVtecLayer::coefficient_counts`]), or a value
    /// wider than its field.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.encode_with_policy(RtcmPolicy::Strict)
            .map(|(body, _)| body)
    }

    /// Encode this body under `policy`. Under [`RtcmPolicy::Lenient`], an
    /// order above degree uses the degree-limited coefficient sequence and is
    /// reported as [`RtcmDeparture::OrderExceedsDegree`]; for `M >= N + 2`
    /// this interpretation differs from the IGS count formula. Nonempty
    /// `trailing_bits` are also written and reported as
    /// [`RtcmDeparture::TrailingBits`]. Other refusals apply under both
    /// policies.
    pub fn encode_with_policy(&self, policy: RtcmPolicy) -> Result<(Vec<u8>, Vec<RtcmDeparture>)> {
        let number = self.message_number;
        match (number, self.igs_ssr_version) {
            (RTCM_VTEC_MESSAGE_NUMBER, None) | (IGS_SSR_MESSAGE_NUMBER, Some(_)) => {}
            (RTCM_VTEC_MESSAGE_NUMBER, Some(_)) => {
                return Err(RtcmEncodeError::FieldPresence {
                    message_number: number,
                    record: RtcmRecordKind::SsrVtec {
                        message_number: number,
                    },
                    field: "IGS SSR version",
                    carried: false,
                }
                .into());
            }
            (IGS_SSR_MESSAGE_NUMBER, None) => {
                return Err(RtcmEncodeError::FieldPresence {
                    message_number: number,
                    record: RtcmRecordKind::SsrVtec {
                        message_number: number,
                    },
                    field: "IGS SSR version",
                    carried: true,
                }
                .into());
            }
            _ => {
                return Err(RtcmEncodeError::MessageNumber {
                    message_number: number,
                    record: RtcmRecordKind::SsrVtec {
                        message_number: number,
                    },
                }
                .into());
            }
        }
        if !(1..=4).contains(&self.layers.len()) {
            return Err(RtcmEncodeError::ValueOutOfRange {
                message_number: number,
                field: "VTEC layer count".to_string(),
                value: self.layers.len() as i128,
                minimum: 1,
                maximum: 4,
            }
            .into());
        }
        let mut w = FieldWriter::new(number);
        w.u("message number", u64::from(number), 12)?;
        if let Some(version) = self.igs_ssr_version {
            w.u("IGS SSR version", u64::from(version), 3)?;
            w.u("IGS SSR message number", u64::from(IGS_SSR_VTEC_SUBTYPE), 8)?;
        }
        w.u("epoch time", u64::from(self.epoch_time_s), 20)?;
        w.u("update interval", u64::from(self.update_interval), 4)?;
        w.flag(self.multiple_message);
        w.u("IOD SSR", u64::from(self.iod_ssr), 4)?;
        w.u("provider ID", u64::from(self.provider_id), 16)?;
        w.u("solution ID", u64::from(self.solution_id), 4)?;
        w.u(
            "VTEC quality indicator",
            u64::from(self.quality_indicator),
            9,
        )?;
        w.u("number of layers", self.layers.len() as u64 - 1, 2)?;
        let mut departures = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            for (name, value) in [("degree", layer.degree), ("order", layer.order)] {
                if !(1..=16).contains(&value) {
                    return Err(RtcmEncodeError::ValueOutOfRange {
                        message_number: number,
                        field: format!("VTEC layer {index} {name}"),
                        value: i128::from(value),
                        minimum: 1,
                        maximum: 16,
                    }
                    .into());
                }
            }
            if layer.order > layer.degree {
                let departure = RtcmDeparture::OrderExceedsDegree {
                    message_number: number,
                    layer_index: index,
                    degree: layer.degree,
                    order: layer.order,
                };
                if policy == RtcmPolicy::Strict {
                    return Err(RtcmEncodeError::StrictDeparture(departure).into());
                }
                departures.push(departure);
            }
            let (cosines, sines) = SsrVtecLayer::coefficient_counts(layer.degree, layer.order);
            for (name, held, count) in [
                ("cosine", layer.cosine.len(), cosines),
                ("sine", layer.sine.len(), sines),
            ] {
                if held != count {
                    return Err(RtcmEncodeError::CountMismatch {
                        message_number: number,
                        field: if name == "cosine" {
                            "VTEC cosine coefficient"
                        } else {
                            "VTEC sine coefficient"
                        },
                        expected: count,
                        actual: held,
                    }
                    .into());
                }
            }
            w.u(
                format_args!("layer {index} height"),
                u64::from(layer.height),
                8,
            )?;
            w.u(
                format_args!("layer {index} degree"),
                u64::from(layer.degree - 1),
                4,
            )?;
            w.u(
                format_args!("layer {index} order"),
                u64::from(layer.order - 1),
                4,
            )?;
            for &c in layer.cosine.iter().chain(&layer.sine) {
                w.i(format_args!("layer {index} coefficient"), i64::from(c), 16)?;
            }
        }
        departures.extend(write_trailing(&mut w, &self.trailing_bits, policy)?);
        Ok((w.into_bytes(), departures))
    }
}

impl super::TrailingBits for SsrVtecMessage {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

fn vtec_error(problem: VtecEvaluationProblem) -> Error {
    RtcmConversionError::VtecEvaluation(problem).into()
}

/// The equations of [`SsrVtecMessage::evaluate`] for one receiver and satellite.
///
/// The results are the state (see below), the slant TEC, the delay and then
/// six numbers for each layer in the order of [`SsrVtecLayerEvaluation`]. What
/// is left of `M` is zero.
struct ThinShells<'a> {
    layers: &'a [SsrVtecLayer],
    receiver: [f64; 3],
    satellite: [f64; 3],
    seconds_of_day: f64,
    frequency: f64,
}

/// Values of the state. A shell that is not above the receiver is
/// `SHELL_BELOW` plus its layer index.
const EVALUATED: f64 = 0.0;
const BELOW_HORIZON: f64 = 1.0;
const SHELL_BELOW: f64 = 2.0;

impl ThinShells<'_> {
    /// Rounds the results.
    ///
    /// Where 2,304 bits leave a rounding open, the exact value agrees with a tie
    /// in some 2,200 bits, and [`Undecided::assume`] takes it for that tie. A
    /// receiver on the Earth's axis can see the angle of rotation as the
    /// longitude, which is a tie for some distances.
    ///
    /// Where 2,304 bits leave a comparison open, the results are the doubles
    /// nearest to those computed with 2,304 bits. No input is known for that. The
    /// sides of a comparison can only be equal where the rotation does not
    /// matter, and there they are exact with 2,304 bits for every receiver below
    /// a shell.
    fn solve<const M: usize>(&self) -> Result<SsrVtecEvaluation> {
        let results: [f64; M] = nearest(self)
            .or_else(Undecided::assume)
            .unwrap_or_else(|open| {
                let best: [Wide<36>; M] = self.evaluate();
                from_fn(|i| {
                    if open.assumed[i].is_nan() {
                        best[i].to_f64()
                    } else {
                        open.assumed[i]
                    }
                })
            });
        let [state, stec_tecu, pseudorange_delay_m] = [results[0], results[1], results[2]];
        if state == BELOW_HORIZON {
            return Err(vtec_error(VtecEvaluationProblem::BelowHorizon));
        }
        if state != EVALUATED {
            return Err(vtec_error(VtecEvaluationProblem::ShellNotAboveReceiver {
                layer_index: (state - SHELL_BELOW) as usize,
            }));
        }
        if !pseudorange_delay_m.is_finite() {
            return Err(vtec_error(
                VtecEvaluationProblem::PhysicalResultOutOfRange {
                    field: "pseudorange delay",
                },
            ));
        }
        let (layers, _) = results[3..].as_chunks::<6>();
        let layers = layers
            .iter()
            .take(self.layers.len())
            .map(
                |&[latitude, longitude, sun_longitude, vtec, mapping, stec]| {
                    SsrVtecLayerEvaluation {
                        pierce_latitude_rad: latitude,
                        pierce_longitude_rad: longitude,
                        sun_fixed_longitude_rad: sun_longitude,
                        vtec_tecu: vtec,
                        mapping_factor: mapping,
                        stec_tecu: stec,
                    }
                },
            )
            .collect();
        Ok(SsrVtecEvaluation {
            layers,
            stec_tecu,
            pseudorange_delay_m,
            phase_range_advance_m: -pseudorange_delay_m,
        })
    }
}

impl<const M: usize> Formula<M> for ThinShells<'_> {
    fn evaluate<T: Real>(&self) -> [T; M] {
        let (receiver, satellite) = (self.receiver, self.satellite);
        let zero = T::from(0.0);
        let mut results = [zero; M];

        // The rotation by the angle `a` around the z axis changes a position by
        // `sin a (y, -x) - (1 - cos a) (x, y)`.
        let sent = [
            T::from(satellite[0]) - receiver[0],
            T::from(satellite[1]) - receiver[1],
            T::from(satellite[2]) - receiver[2],
        ];
        let range = sum_of_squares(sent).sqrt();
        let half_angle = less_half_turns((range * OMEGA_E_DOT_RAD_S / C_M_S).scale(-1));
        let (sine, cosine) = half_angle.sin_cos();
        let rotation_sine = (sine * cosine).scale(1);
        let rotation_versine = (sine * sine).scale(1);
        let path = [
            sent[0] + (rotation_sine * satellite[1] - rotation_versine * satellite[0]),
            sent[1] - (rotation_sine * satellite[0] + rotation_versine * satellite[1]),
            sent[2],
        ];

        // `|r| |d| sin E` for the receiver `r` and the path `d`.
        let rise = path[0] * receiver[0] + path[1] * receiver[1] + path[2] * receiver[2];
        match rise.compare(zero) {
            None => return [T::undecided(); M],
            Some(Ordering::Less) => {
                results[0] = T::from(BELOW_HORIZON);
                return results;
            }
            Some(_) => {}
        }
        let path_square = sum_of_squares(path);
        let path_length = path_square.sqrt();
        let receiver_square = T::dot(&receiver, &receiver);

        // `t + shift` seconds as an angle.
        let day_angle =
            |shift: f64| (T::from(self.seconds_of_day) + shift) * T::pi() / VTEC_HALF_DAY_S;
        let sun_angle = day_angle(-VTEC_SUN_PHASE_SHIFT_S);
        // Its sine and cosine from the angle to the nearest multiple of pi/2.
        const QUARTER_DAY_S: f64 = VTEC_HALF_DAY_S / 2.0;
        let quarters = libm::round((self.seconds_of_day - VTEC_SUN_PHASE_SHIFT_S) / QUARTER_DAY_S);
        let (sine, cosine) =
            day_angle(-VTEC_SUN_PHASE_SHIFT_S - quarters * QUARTER_DAY_S).sin_cos();
        let (sun_sine, sun_cosine) = match quarters as i32 & 3 {
            0 => (sine, cosine),
            1 => (cosine, -sine),
            2 => (-sine, -cosine),
            _ => (-cosine, sine),
        };

        // Slant TEC in units of the coefficients.
        let mut slant_units = zero;
        for (index, layer) in self.layers.iter().enumerate() {
            let shell_radius =
                VTEC_EARTH_RADIUS_M + f64::from(layer.height) * VTEC_LAYER_HEIGHT_STEP_M;
            let clearance = -receiver_square + shell_radius * shell_radius;
            match clearance.compare(zero) {
                None => return [T::undecided(); M],
                Some(Ordering::Greater) => {}
                Some(_) => {
                    results[0] = T::from(SHELL_BELOW + index as f64);
                    return results;
                }
            }

            // The pierce point is `r + k d` with `|r + k d| = R`. The root of
            // the quadratic equation for `k` is `(R^2 - r^2) / (w + r.d)`, where
            // `w = sqrt((r.d)^2 + (R^2 - r^2) d^2) = R |d| sin(E + psi)`.
            let root = (rise * rise + clearance * path_square).sqrt();
            let fraction = clearance / (root + rise);
            let pierce = [
                path[0] * fraction + receiver[0],
                path[1] * fraction + receiver[1],
                path[2] * fraction + receiver[2],
            ];
            let mapping = path_length * shell_radius / root;

            let from_axis = (pierce[0] * pierce[0] + pierce[1] * pierce[1]).sqrt();
            let latitude = pierce[2].atan2(from_axis);
            let ([x, y], eighths) = if satellite[0] == 0.0 && satellite[1] == 0.0 {
                // The rotation does not move a satellite on the Earth's axis, and
                // the path stays in the half plane of the receiver up to there.
                let side = match satellite[2].abs().total_cmp(&shell_radius) {
                    Ordering::Less => -1.0,
                    Ordering::Equal => 0.0,
                    Ordering::Greater => 1.0,
                };
                let [x, y] = [side * receiver[0], side * receiver[1]];
                ([T::from(x), T::from(y)], eighth_turns(x, y))
            } else {
                ([pierce[0], pierce[1]], None)
            };
            let (longitude, mut sun_longitude) = if let Some(eighths) = eighths {
                // Exactly zero where the multiple of pi and the time cancel.
                let shift = eighths * (VTEC_HALF_DAY_S / 4.0) - VTEC_SUN_PHASE_SHIFT_S;
                (T::pi() * (eighths / 4.0), day_angle(shift))
            } else {
                let longitude = y.atan2(x);
                (longitude, longitude + sun_angle)
            };
            // At least -13/6 pi and below 11/6 pi before this.
            for _ in 0..2 {
                match sun_longitude.compare(zero) {
                    None => sun_longitude = T::undecided(),
                    Some(Ordering::Less) => sun_longitude = sun_longitude + T::pi().scale(1),
                    Some(_) => break,
                }
            }

            let (x, y) = (pierce[0] / shell_radius, pierce[1] / shell_radius);
            let toward_sun = [
                x * sun_cosine - y * sun_sine,
                y * sun_cosine + x * sun_sine,
                pierce[2] / shell_radius,
            ];
            let sum = if T::BITS <= LOOSE_BITS {
                loose_harmonic_sum(layer, toward_sun)
            } else {
                harmonic_sum::<T, 1>(layer, toward_sun)
            };
            let vertical_units = sum.max(zero);
            let layer_units = vertical_units * mapping;
            slant_units = slant_units + layer_units;

            results[3 + 6 * index..][..6].copy_from_slice(&[
                latitude,
                longitude,
                sun_longitude,
                vertical_units / VTEC_UNITS_PER_TECU,
                mapping,
                layer_units / VTEC_UNITS_PER_TECU,
            ]);
        }
        results[1] = slant_units / VTEC_UNITS_PER_TECU;
        results[2] = slant_units * (VTEC_IONO_DISPERSION_CONSTANT / VTEC_UNITS_PER_TECU)
            / T::product(self.frequency, self.frequency);
        results
    }
}

/// The angle of the point `(x, y)` in units of pi/4, if it is an integer.
///
/// No other angle of two doubles is a rational multiple of pi. The longitude of
/// a pierce point is none either, unless the satellite is on the Earth's axis:
/// the rotation angle is an algebraic number other than zero, so its sine and
/// cosine satisfy no algebraic equation (Lindemann).
fn eighth_turns(x: f64, y: f64) -> Option<f64> {
    let upper = if y == 0.0 {
        if x < 0.0 {
            4.0
        } else {
            0.0
        }
    } else if x == 0.0 {
        2.0
    } else if x == y.abs() {
        1.0
    } else if -x == y.abs() {
        3.0
    } else {
        return None;
    };
    Some(if y < 0.0 { -upper } else { upper })
}

#[inline(always)]
fn sum_of_squares<T: Real>([x, y, z]: [T; 3]) -> T {
    x * x + y * y + z * z
}

/// `angle` less a multiple of pi, with a magnitude that every number type takes
/// the sine of. Only ranges above `10^18` m need it.
fn less_half_turns<T: Real>(mut angle: T) -> T {
    while angle.to_f64().abs() > 1.0e6 {
        angle = angle - T::pi() * libm::round(angle.to_f64() / PI);
    }
    angle
}

/// Largest degree and order of a layer (IDF037, IDF038).
const MAX_DEGREE: usize = 16;

/// Orders 0 to 16, and one more that makes their number even.
const ORDERS: usize = MAX_DEGREE + 2;

/// The square roots of a fraction from 0.01 to 100 for every order.
struct Roots {
    numerator: [f64; ORDERS],
    denominator: [f64; ORDERS],
    /// The root is `high + low` with a relative error below `2^-105`, and `high`
    /// is the double nearest to it.
    high: [f64; ORDERS],
    low: [f64; ORDERS],
}

impl Roots {
    const ONES: Self = Self {
        numerator: [1.0; ORDERS],
        denominator: [1.0; ORDERS],
        high: [1.0; ORDERS],
        low: [0.0; ORDERS],
    };

    const fn set(&mut self, order: usize, numerator: u64, denominator: u64) {
        let root = root_in_units(numerator, denominator);
        let high = root as f64;
        // `high` is an integer.
        let low = (root as i128 - high as i128) as f64;
        self.numerator[order] = numerator as f64;
        self.denominator[order] = denominator as f64;
        self.high[order] = high / ROOT_UNITS;
        self.low[order] = low / ROOT_UNITS;
    }
}

/// `2^112`.
const ROOT_UNITS: f64 = (1u128 << ROOT_BITS) as f64;
const ROOT_BITS: u32 = 112;

/// The integer part of `2^112 sqrt(numerator / denominator)`, for a fraction
/// below 128.
///
/// It is found bit by bit: after the bits `p`, with what `p^2` leaves of the
/// fraction and its next two bits as `rest`, the next bit is one if
/// `4 p + 1 <= rest`.
const fn root_in_units(numerator: u64, denominator: u64) -> u128 {
    // The integer part of the fraction has 4 pairs of bits.
    let mut fraction = numerator;
    let scale = denominator << 8;
    let (mut root, mut rest) = (0u128, 0u128);
    let mut place = 0;
    while place < 4 + ROOT_BITS {
        fraction *= 4;
        rest = 4 * rest + (fraction / scale) as u128;
        fraction %= scale;
        root *= 2;
        if 2 * root < rest {
            rest -= 2 * root + 1;
            root += 1;
        }
        place += 1;
    }
    root
}

/// `sqrt((4 n^2 - 1) / (n^2 - m^2))` and, for `n > m + 1`,
/// `sqrt((2n + 1) ((n - 1)^2 - m^2) / ((2n - 3) (n^2 - m^2)))` for the order `m`
/// as `[n][0]` and `[n][1]`. The others are 1.
static RECURSION: [[Roots; 2]; MAX_DEGREE + 1] = {
    let mut table = [const { [Roots::ONES; 2] }; MAX_DEGREE + 1];
    let mut n = 1;
    while n <= MAX_DEGREE as u64 {
        let mut m = 0;
        while m < n {
            let span = n * n - m * m;
            table[n as usize][0].set(m as usize, 4 * n * n - 1, span);
            if m + 1 < n {
                let before = (n - 1) * (n - 1) - m * m;
                table[n as usize][1].set(m as usize, (2 * n + 1) * before, (2 * n - 3) * span);
            }
            m += 1;
        }
        n += 1;
    }
    table
};

/// `P_mm / cos(latitude)^m`: the root of 3 times `(2k + 1) / 2k` for `k = 2..=m`.
static SECTORAL: Roots = {
    let mut table = Roots::ONES;
    let (mut numerator, mut denominator) = (3, 1);
    let mut m = 1;
    while m <= MAX_DEGREE as u64 {
        if m > 1 {
            numerator *= 2 * m + 1;
            denominator *= 2 * m;
        }
        let (mut divisor, mut rest) = (numerator, denominator);
        while rest > 0 {
            (divisor, rest) = (rest, divisor % rest);
        }
        numerator /= divisor;
        denominator /= divisor;
        table.set(m as usize, numerator, denominator);
        m += 1;
    }
    table
};

/// The numbers that [`harmonic_sum`] takes, for `L` orders at a time.
trait Number<const L: usize>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    /// The number for one order.
    type Single: Number<1, Single = Self::Single>;

    fn from_doubles(x: [f64; L]) -> Self;
    /// The same number for every order.
    fn spread(x: Self::Single) -> Self;
    fn single(self, lane: usize) -> Self::Single;
    fn times(self, x: [f64; L]) -> Self;
    /// The roots for the orders from `first`.
    fn roots(roots: &Roots, first: usize) -> Self;
}

impl<T: Real> Number<1> for T {
    type Single = T;

    fn from_doubles([x]: [f64; 1]) -> Self {
        T::from(x)
    }
    fn spread(x: T) -> Self {
        x
    }
    fn single(self, _: usize) -> T {
        self
    }
    fn times(self, [x]: [f64; 1]) -> Self {
        self * x
    }
    fn roots(roots: &Roots, first: usize) -> Self {
        (T::from(roots.numerator[first]) / roots.denominator[first]).sqrt()
    }
}

/// The sum of the spherical harmonics of a layer in units of its coefficients,
/// at a point of the unit sphere whose longitude is the sun-fixed one.
///
/// With `z = sin(latitude)` and `u = cos(latitude)`, the fully normalized
/// associated Legendre functions are `P_nm = u^m p_n q_m` with the numbers `q_m`
/// of [`SECTORAL`] and `p_n = a_nm z p_(n-1) - b_nm p_(n-2)` from `p_m = 1` with
/// the numbers of [`RECURSION`]. With `x + i y = u exp(i longitude)`, the sum is
/// the real part of the sum over `m` of `(A_m - i B_m) q_m (x + i y)^m`, where
/// `A_m` and `B_m` are the sums of `C_nm p_n` and `S_nm p_n` over `n`.
///
/// Orders do not depend on each other up to `A_m` and `B_m`, so `L` of them are
/// computed at a time. The sum over `m` is made of `L` sums in powers of
/// `(x + i y)^L`.
fn harmonic_sum<T: Number<L>, const L: usize>(
    layer: &SsrVtecLayer,
    [x, y, z]: [T::Single; 3],
) -> T::Single {
    let (degree, order) = (usize::from(layer.degree), usize::from(layer.order));
    let zero = T::from_doubles([0.0; L]);
    let z = T::spread(z);
    // For the orders `L i` to `L i + L - 1` at `i`.
    let mut last = [zero; ORDERS];
    let mut before = [zero; ORDERS];
    let mut cosine_sums = [zero; ORDERS];
    let mut sine_sums = [zero; ORDERS];

    for n in 0..=degree {
        let [a, b] = &RECURSION[n];
        // `C_nm` is at `offset + n`, where `offset + m` is the number of
        // coefficients of lower orders, and `S_nm` is `degree + 1` earlier.
        let mut position = n;
        for i in 0..=n.min(order) / L {
            // Zero for the orders from `n` on.
            let mut legendre = last[i] * z * T::roots(a, L * i) - before[i] * T::roots(b, L * i);
            let (mut cosine, mut sine) = ([0.0; L], [0.0; L]);
            for lane in 0..L {
                let m = L * i + lane;
                if m <= n.min(order) {
                    cosine[lane] = f64::from(layer.cosine[position]);
                    if m > 0 {
                        sine[lane] = f64::from(layer.sine[position - (degree + 1)]);
                    }
                    position += degree - m;
                }
            }
            if n / L == i {
                let start = from_fn(|lane| if L * i + lane == n { 1.0 } else { 0.0 });
                legendre = legendre + T::from_doubles(start);
            }
            before[i] = last[i];
            last[i] = legendre;
            cosine_sums[i] = cosine_sums[i] + legendre.times(cosine);
            sine_sums[i] = sine_sums[i] + legendre.times(sine);
        }
    }

    // `(x + i y)^L`.
    let mut power = [x, y];
    for _ in 1..L {
        let [real, imaginary] = power;
        power = [real * x - imaginary * y, real * y + imaginary * x];
    }
    let [power_x, power_y] = power.map(T::spread);
    // The sums `a - i b`.
    let (mut a, mut b) = (zero, zero);
    for i in (0..=order / L).rev() {
        let factor = T::roots(&SECTORAL, L * i);
        let (real, imaginary) = (a * power_x + b * power_y, a * power_y - b * power_x);
        a = cosine_sums[i] * factor + real;
        b = sine_sums[i] * factor - imaginary;
    }
    let (mut real, mut minus_imaginary) = (a.single(L - 1), b.single(L - 1));
    for lane in (0..L - 1).rev() {
        (real, minus_imaginary) = (
            a.single(lane) + (real * x + minus_imaginary * y),
            b.single(lane) - (real * y - minus_imaginary * x),
        );
    }
    real
}

/// A sum `high + low` that is not normalized, and the value `size` of its
/// expression with every term and factor replaced by its magnitude.
///
/// It has about half the operations of a double-double, and one bound for a
/// whole [`harmonic_sum`] instead of one that follows every operation. With
/// `u = 2^-53`, let `|low| <= k u size`, and let the number be off by at most
/// `e u^2 size`. Counting every rounding and the product of the low parts, which
/// is left out, gives
///
/// | Result | `k` | `e` |
/// |---|---|---|
/// | `v + w` | `max(k, l) + 1` | `max(e, f) + 2 max(k, l) + 1` |
/// | `v w` | `k + l + 1` | `e + f + k l + 3 (k + l) + 1` |
/// | `v x` | `k + 1` | `e + 2 k + 1` |
///
/// for `v` with `k` and `e`, `w` with `l` and `f`, and a double `x`. A double
/// starts with 0 and 0, a coordinate with 1 and 0, and a number of the tables
/// with 1 and 2. For degree and order 16 the sum has `e = 9252`. The bound in use,
/// [`LOOSE_ERROR`], has 16384, and the difference covers terms in `u^3` and the
/// roundings of `size`.
///
/// What underflows in a product is below `2^-1070`. The size of a coordinate is
/// at least `2^-10` and a term has at most 16 of them, so `u^2 size` is far above
/// that.
#[derive(Clone, Copy, Debug)]
struct Loose<const L: usize> {
    high: [f64; L],
    low: [f64; L],
    size: [f64; L],
}

/// The precision of a [`Dd`], in place of which [`Loose`] is used.
const LOOSE_BITS: i32 = 106;
/// `2^14 u^2 = 2^-92`.
const LOOSE_ERROR: f64 = 1.0 / (1u128 << 92) as f64;
const LEAST_SIZE: f64 = 1.0 / 1024.0;

/// [`harmonic_sum`] at the point `p`.
///
/// It is computed at the point `q` of the high and low parts. Let every
/// coordinate of `p - q` be at most `t` times the size of that coordinate.
/// Each term of the sum has at most 16 coordinates as factors, so the sum
/// changes by at most `((1 + t)^16 - 1) size`. For `t <= 1/32` that is below
/// `33 t size`. For larger `t` the bound `33 t size` is above the sum itself,
/// so that neither its sign nor its rounding is decided.
fn loose_harmonic_sum<T: Real>(layer: &SsrVtecLayer, [x, y, z]: [T; 3]) -> T {
    let ((x, dx), (y, dy), (z, dz)) = (loose(x), loose(y), loose(z));
    let sum = harmonic_sum::<Loose<2>, 2>(layer, [x, y, z]);
    let ([high], [low], [size]) = (sum.high, sum.low, sum.size);
    (T::from(high) + low)
        .with_remainder(T::from(size * LOOSE_ERROR))
        .with_remainder((dx + dy + dz) * (33.0 / LEAST_SIZE * size))
}

/// The high and low part of a coordinate, and the distance from their sum.
#[inline(always)]
fn loose<T: Real>(coordinate: T) -> (Loose<1>, T) {
    let high = coordinate.to_f64();
    let rest = coordinate - high;
    let low = rest.to_f64();
    let number = Loose {
        high: [high],
        low: [low],
        size: [high.abs() + LEAST_SIZE],
    };
    (number, (rest - low).abs())
}

impl<const L: usize> Loose<L> {
    /// The numbers `exact[i] + low(i)` with the size `size(i)`.
    #[inline(always)]
    fn new(exact: [Dd; L], low: impl Fn(usize) -> f64, size: impl Fn(usize) -> f64) -> Self {
        Self {
            high: from_fn(|i| exact[i].hi),
            low: from_fn(|i| exact[i].lo + low(i)),
            size: from_fn(size),
        }
    }
}

impl<const L: usize> Number<L> for Loose<L> {
    type Single = Loose<1>;

    #[inline(always)]
    fn from_doubles(x: [f64; L]) -> Self {
        Self {
            high: x,
            low: [0.0; L],
            size: x.map(f64::abs),
        }
    }
    #[inline(always)]
    fn spread(x: Loose<1>) -> Self {
        Self {
            high: [x.high[0]; L],
            low: [x.low[0]; L],
            size: [x.size[0]; L],
        }
    }
    #[inline(always)]
    fn single(self, lane: usize) -> Loose<1> {
        Loose {
            high: [self.high[lane]],
            low: [self.low[lane]],
            size: [self.size[lane]],
        }
    }
    #[inline(always)]
    fn times(self, x: [f64; L]) -> Self {
        Self::new(
            from_fn(|i| Dd::product(self.high[i], x[i])),
            |i| self.low[i] * x[i],
            |i| self.size[i] * x[i].abs(),
        )
    }
    #[inline(always)]
    fn roots(roots: &Roots, first: usize) -> Self {
        let high = from_fn(|i| roots.high[first + i]);
        Self {
            high,
            low: from_fn(|i| roots.low[first + i]),
            size: high,
        }
    }
}

impl<const L: usize> Add for Loose<L> {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self::new(
            from_fn(|i| Dd::sum(self.high[i], rhs.high[i])),
            |i| self.low[i] + rhs.low[i],
            |i| self.size[i] + rhs.size[i],
        )
    }
}

impl<const L: usize> Neg for Loose<L> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            high: self.high.map(|x| -x),
            low: self.low.map(|x| -x),
            size: self.size,
        }
    }
}

impl<const L: usize> Sub for Loose<L> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}

impl<const L: usize> Mul for Loose<L> {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            from_fn(|i| Dd::product(self.high[i], rhs.high[i])),
            |i| self.high[i] * rhs.low[i] + self.low[i] * rhs.high[i],
            |i| self.size[i] * rhs.size[i],
        )
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::astro::math::exact::Wide;

    fn packed(fields: &[(u64, usize)]) -> Vec<u8> {
        let bit_count: usize = fields.iter().map(|(_, width)| width).sum();
        let mut bytes = vec![0u8; bit_count.div_ceil(8)];
        let mut bit = 0;
        for &(value, width) in fields {
            for shift in (0..width).rev() {
                if value >> shift & 1 != 0 {
                    bytes[bit / 8] |= 1 << (7 - bit % 8);
                }
                bit += 1;
            }
        }
        bytes
    }

    fn twos(value: i16) -> u64 {
        u64::from(value as u16)
    }

    fn malformed_order_body(message_number: u16, order: u8) -> Vec<u8> {
        let mut fields = vec![(u64::from(message_number), 12)];
        if message_number == 4076 {
            fields.extend([(1, 3), (u64::from(IGS_SSR_VTEC_SUBTYPE), 8)]);
        }
        fields.extend([
            (50_400, 20),
            (0, 4),
            (0, 1),
            (3, 4),
            (0x1234, 16),
            (2, 4),
            (7, 9),
            (0, 2),
            (45, 8),
            (0, 4),
            (u64::from(order - 1), 4),
            (twos(100), 16),
            (twos(-200), 16),
            (twos(300), 16),
            (twos(400), 16),
        ]);
        packed(&fields)
    }

    fn constant_model(cosine: Vec<i16>) -> SsrVtecMessage {
        SsrVtecMessage {
            message_number: 4076,
            igs_ssr_version: Some(1),
            epoch_time_s: 50_400,
            update_interval: 0,
            multiple_message: false,
            iod_ssr: 1,
            provider_id: 256,
            solution_id: 1,
            quality_indicator: 0,
            layers: vec![SsrVtecLayer {
                height: 45,
                degree: 1,
                order: 1,
                cosine,
                sine: vec![0],
            }],
            trailing_bits: Vec::new(),
        }
    }

    fn vtec_problem(result: Result<SsrVtecEvaluation>) -> VtecEvaluationProblem {
        match result.expect_err("expected VTEC evaluation refusal") {
            Error::RtcmConversion(boxed) => match *boxed {
                RtcmConversionError::VtecEvaluation(problem) => problem,
                other => panic!("unexpected RTCM conversion error: {other}"),
            },
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn vtec_invalid_harmonic_model_returns_typed_evaluation_problem() {
        let mut model = constant_model(vec![100, 200, 0]);
        model.layers[0].order = 2;
        assert_eq!(
            vtec_problem(model.evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, 26_000_000.0],
                50_400.0,
                1.0e9,
            )),
            VtecEvaluationProblem::LayerDegreeOrder {
                layer_index: 0,
                degree: 1,
                order: 2,
            }
        );
    }

    /// IDF039/IDF040 reserve -163.84 TECU (raw -32768) for unavailable or
    /// out-of-range coefficients; it is not a negative physical coefficient.
    #[test]
    fn unavailable_vtec_coefficient_is_not_evaluated_as_zero_tec() {
        let model = constant_model(vec![i16::MIN, 0, 0]);
        let result = model.evaluate(
            [0.0, 0.0, VTEC_EARTH_RADIUS_M],
            [0.0, 0.0, 26_000_000.0],
            50_400.0,
            1.0e9,
        );
        assert_eq!(
            vtec_problem(result),
            VtecEvaluationProblem::UnavailableCoefficient { layer_index: 0 }
        );
    }

    #[test]
    fn vtec_native_and_igs_valid_packed_vectors_obey_order_at_most_degree() {
        let native_fields = [
            (1264, 12),
            (50_400, 20),
            (0, 4),
            (0, 1),
            (3, 4),
            (0x1234, 16),
            (2, 4),
            (7, 9),
            (0, 2),
            (45, 8),
            (1, 4),
            (0, 4),
            (twos(100), 16),
            (twos(-200), 16),
            (twos(300), 16),
            (twos(400), 16),
            (twos(-500), 16),
            (twos(0), 16),
            (twos(50), 16),
        ];
        let native_body = packed(&native_fields);
        let native = SsrVtecMessage::decode(&native_body).expect("packed native VTEC");
        assert_eq!(native.message_number, 1264);
        assert_eq!(native.igs_ssr_version, None);
        assert_eq!(native.layers[0].degree, 2);
        assert_eq!(native.layers[0].order, 1);
        assert_eq!(native.layers[0].cosine, [100, -200, 300, 400, -500]);
        assert_eq!(native.layers[0].sine, [0, 50]);
        assert_eq!(native.encode().expect("encode native VTEC"), native_body);

        let igs_fields = [
            (4076, 12),
            (1, 3),
            (201, 8),
            (50_400, 20),
            (0, 4),
            (0, 1),
            (3, 4),
            (0x1234, 16),
            (2, 4),
            (7, 9),
            (0, 2),
            (45, 8),
            (1, 4),
            (0, 4),
            (twos(-1), 16),
            (twos(2), 16),
            (twos(0), 16),
            (twos(3), 16),
            (twos(-4), 16),
            (twos(5), 16),
            (twos(6), 16),
        ];
        let igs_body = packed(&igs_fields);
        let igs = SsrVtecMessage::decode(&igs_body).expect("packed IGS VTEC");
        assert_eq!(igs.message_number, 4076);
        assert_eq!(igs.igs_ssr_version, Some(1));
        assert_eq!(igs.layers[0].degree, 2);
        assert_eq!(igs.layers[0].order, 1);
        assert_eq!(igs.layers[0].cosine, [-1, 2, 0, 3, -4]);
        assert_eq!(igs.layers[0].sine, [5, 6]);
        assert_eq!(igs.encode().expect("encode IGS VTEC"), igs_body);
    }

    #[test]
    fn vtec_order_above_degree_policy_round_trips_degree_limited_wire_sequence() {
        for message_number in [1264, 4076] {
            for order in [2, 3] {
                let body = malformed_order_body(message_number, order);
                let departure = RtcmDeparture::OrderExceedsDegree {
                    message_number,
                    layer_index: 0,
                    degree: 1,
                    order,
                };

                assert!(SsrVtecMessage::decode(&body).is_err());
                assert!(crate::rtcm::Message::decode(&body).is_err());

                let (decoded, departures) =
                    SsrVtecMessage::decode_with_policy(&body, RtcmPolicy::Lenient)
                        .expect("lenient VTEC sequence interpretation");
                assert_eq!(departures, vec![departure.clone()]);
                assert_eq!(decoded.layers[0].degree, 1);
                assert_eq!(decoded.layers[0].order, order);
                assert_eq!(decoded.layers[0].cosine, [100, -200, 300]);
                assert_eq!(decoded.layers[0].sine, [400]);
                assert_eq!(
                    vtec_problem(decoded.evaluate(
                        [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                        [0.0, 0.0, 26_000_000.0],
                        50_400.0,
                        1.0e9,
                    )),
                    VtecEvaluationProblem::LayerDegreeOrder {
                        layer_index: 0,
                        degree: 1,
                        order,
                    }
                );

                let (generic, generic_departures) =
                    crate::rtcm::Message::decode_with_policy(&body, RtcmPolicy::Lenient)
                        .expect("generic lenient VTEC decode");
                assert!(matches!(&generic, crate::rtcm::Message::SsrVtec(_)));
                assert_eq!(generic_departures, vec![departure.clone()]);
                let (generic_encoded, generic_encode_departures) = generic
                    .encode_with_policy(RtcmPolicy::Lenient)
                    .expect("generic lenient VTEC encode");
                assert_eq!(generic_encode_departures, vec![departure.clone()]);
                assert_eq!(generic_encoded, body);

                assert!(decoded.encode().is_err());
                let (encoded, encode_departures) = decoded
                    .encode_with_policy(RtcmPolicy::Lenient)
                    .expect("lenient VTEC encode");
                assert_eq!(encode_departures, vec![departure]);
                assert_eq!(encoded, body);
            }
        }
    }

    #[test]
    fn vtec_rejects_coincident_and_below_horizon_rays() {
        let model = constant_model(vec![100, 0, 0]);
        let receiver = [VTEC_EARTH_RADIUS_M, 0.0, 0.0];
        for (satellite, expected) in [
            (receiver, VtecEvaluationProblem::InvalidGeometry),
            (
                [-26_000_000.0, 0.0, 0.0],
                VtecEvaluationProblem::BelowHorizon,
            ),
        ] {
            assert_eq!(
                vtec_problem(model.evaluate(receiver, satellite, 50_400.0, 1.0e9)),
                expected
            );
        }
    }

    #[test]
    fn vtec_rejects_invalid_scalars_coordinates_identity_and_counts() {
        let base = constant_model(vec![100, 0, 0]);
        let rx = [0.0, 0.0, VTEC_EARTH_RADIUS_M];
        let sat = [0.0, 0.0, 26_000_000.0];

        for bad_t in [f64::NAN, f64::INFINITY, -1.0e-9, 86_400.0, 100_000.0] {
            assert_eq!(
                vtec_problem(base.evaluate(rx, sat, bad_t, 1.0e9)),
                VtecEvaluationProblem::ComputationTime
            );
        }
        for bad_f in [f64::NAN, f64::INFINITY, 0.0, -1.0e9] {
            assert_eq!(
                vtec_problem(base.evaluate(rx, sat, 50_400.0, bad_f)),
                VtecEvaluationProblem::Frequency
            );
        }
        for (bad_rx, bad_sat) in [
            ([f64::NAN, 0.0, VTEC_EARTH_RADIUS_M], sat),
            (rx, [0.0, f64::INFINITY, 26_000_000.0]),
        ] {
            assert_eq!(
                vtec_problem(base.evaluate(bad_rx, bad_sat, 50_400.0, 1.0e9)),
                VtecEvaluationProblem::NonFiniteCoordinates
            );
        }

        for (msg_num, ver) in [(1000, None), (1264, Some(1)), (4076, None), (4076, Some(8))] {
            let mut m = base.clone();
            m.message_number = msg_num;
            m.igs_ssr_version = ver;
            assert_eq!(
                vtec_problem(m.evaluate(rx, sat, 50_400.0, 1.0e9)),
                VtecEvaluationProblem::MessageIdentity {
                    message_number: msg_num,
                }
            );
        }

        let mut empty = base.clone();
        empty.layers.clear();
        assert_eq!(
            vtec_problem(empty.evaluate(rx, sat, 50_400.0, 1.0e9)),
            VtecEvaluationProblem::LayerCount { layers: 0 }
        );
        let mut five = base.clone();
        five.layers = vec![base.layers[0].clone(); 5];
        assert_eq!(
            vtec_problem(five.evaluate(rx, sat, 50_400.0, 1.0e9)),
            VtecEvaluationProblem::LayerCount { layers: 5 }
        );

        let mut bad_counts = base.clone();
        bad_counts.layers[0].sine.clear();
        assert_eq!(
            vtec_problem(bad_counts.evaluate(rx, sat, 50_400.0, 1.0e9)),
            VtecEvaluationProblem::CoefficientCounts {
                layer_index: 0,
                cosine_expected: 3,
                cosine_actual: 3,
                sine_expected: 1,
                sine_actual: 0,
            }
        );

        let mut bad_sine_sentinel = base.clone();
        bad_sine_sentinel.layers[0].sine[0] = i16::MIN;
        assert_eq!(
            vtec_problem(bad_sine_sentinel.evaluate(rx, sat, 50_400.0, 1.0e9)),
            VtecEvaluationProblem::UnavailableCoefficient { layer_index: 0 }
        );

        assert_eq!(
            vtec_problem(base.evaluate([0.0, 0.0, 0.0], sat, 50_400.0, 1.0e9)),
            VtecEvaluationProblem::InvalidGeometry
        );
        assert_eq!(
            vtec_problem(base.evaluate(rx, [0.0, 0.0, 0.0], 50_400.0, 1.0e9)),
            VtecEvaluationProblem::InvalidGeometry
        );
    }

    #[test]
    fn negative_vtec_is_clamped_to_zero_per_igs_v100() {
        let model = constant_model(vec![-400, 0, 0]);
        let eval = model
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, 26_000_000.0],
                50_400.0,
                1.0e9,
            )
            .expect("clamped negative VTEC");
        assert_eq!(eval.layers[0].vtec_tecu.to_bits(), 0.0_f64.to_bits());
        assert_eq!(eval.layers[0].stec_tecu.to_bits(), 0.0_f64.to_bits());
        assert_eq!(eval.stec_tecu.to_bits(), 0.0_f64.to_bits());
        assert_eq!(eval.pseudorange_delay_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(eval.phase_range_advance_m.to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn polar_zenith_longitudes_and_vanishing_positive_order_harmonics() {
        // Model with only positive-order (m = 1) terms: vanishes identically at both poles.
        let m1_only = SsrVtecMessage {
            message_number: 1264,
            igs_ssr_version: None,
            epoch_time_s: 50_400,
            update_interval: 0,
            multiple_message: false,
            iod_ssr: 1,
            provider_id: 1,
            solution_id: 1,
            quality_indicator: 0,
            layers: vec![SsrVtecLayer {
                height: 45,
                degree: 3,
                order: 3,
                // C_00..C_30 = 0, C_m>0 nonzero
                cosine: vec![0, 0, 0, 0, 2000, -1500, 1000, 3000, -2500, 4000],
                sine: vec![1200, -800, 600, 1800, -900, 2200],
            }],
            trailing_bits: Vec::new(),
        };

        for rx in [
            [0.0, 0.0, VTEC_EARTH_RADIUS_M],
            [-0.0, -0.0, VTEC_EARTH_RADIUS_M],
            [-0.0, 0.0, -VTEC_EARTH_RADIUS_M],
        ] {
            let sat = [0.0, 0.0, rx[2].signum() * 26_000_000.0];
            // Even at ultra-low frequency 1e-200 Hz, zero STEC gives exact 0 delay.
            let eval = m1_only
                .evaluate(rx, sat, 50_400.0, 1.0e-200)
                .expect("polar zenith m>=1 vanishes");
            let layer = eval.layers[0];
            assert_eq!(layer.pierce_longitude_rad.to_bits(), 0.0_f64.to_bits());
            assert_eq!(layer.sun_fixed_longitude_rad.to_bits(), 0.0_f64.to_bits());
            assert_eq!(layer.vtec_tecu.to_bits(), 0.0_f64.to_bits());
            assert_eq!(eval.stec_tecu.to_bits(), 0.0_f64.to_bits());
            assert_eq!(eval.pseudorange_delay_m.to_bits(), 0.0_f64.to_bits());
            assert_eq!(eval.phase_range_advance_m.to_bits(), (-0.0_f64).to_bits());
        }
    }

    #[test]
    fn exact_shell_boundary_and_grazing_incidence() {
        let model = constant_model(vec![100, 0, 0]);
        let shell_r = 6_820_000.0_f64;

        // On the shell and just outside the shell must be refused.
        for rx in [
            [shell_r, 0.0, 0.0],
            [shell_r.next_up(), 0.0, 0.0],
            [0.0, 0.0, shell_r],
        ] {
            assert_eq!(
                vtec_problem(model.evaluate(
                    rx,
                    [26_000_000.0, 0.0, 26_000_000.0],
                    50_400.0,
                    1.0e9
                )),
                VtecEvaluationProblem::ShellNotAboveReceiver { layer_index: 0 }
            );
        }

        // Just inside the shell (1 ULP below R_I), even at exact polar grazing
        // incidence, must succeed with finite positive mapping factor.
        let r_in = shell_r.next_down();
        let eval = model
            .evaluate([0.0, 0.0, r_in], [20_000_000.0, 0.0, r_in], 50_400.0, 1.0e9)
            .expect("grazing ray 1 ULP inside shell");
        assert!(eval.layers[0].mapping_factor.is_finite() && eval.layers[0].mapping_factor > 1.0e7);
        assert!(eval.pseudorange_delay_m.is_finite() && eval.pseudorange_delay_m > 0.0);
    }

    #[test]
    fn sagnac_horizon_classification_at_tangency_and_poles() {
        let model = constant_model(vec![100, 0, 0]);
        let r = VTEC_EARTH_RADIUS_M;

        // Polar exact tangency (z_sat == z_rx) is on the horizon (accepted);
        // 1 ULP below is refused.
        let polar_tangent = model
            .evaluate([0.0, 0.0, r], [20_000_000.0, 0.0, r], 50_400.0, 1.0e9)
            .expect("polar tangency accepted");
        assert_eq!(polar_tangent.layers[0].vtec_tecu, 0.5);
        assert_eq!(
            vtec_problem(model.evaluate(
                [0.0, 0.0, r],
                [20_000_000.0, 0.0, r.next_down()],
                50_400.0,
                1.0e9,
            )),
            VtecEvaluationProblem::BelowHorizon
        );

        // Equatorial receiver at (+R, 0, 0): a satellite due East at (+R, +d, 0)
        // rotates slightly above the reception-time horizon via R_3(+alpha),
        // even for tiny d where d*alpha < 1 ULP of R; due West (+R, -d, 0)
        // rotates below the horizon.
        for d in [1.0e-6, 20_000_000.0] {
            let east = model
                .evaluate([r, 0.0, 0.0], [r, d, 0.0], 50_400.0, 1.0e9)
                .expect("east tangent ray rises above horizon under Sagnac");
            assert_eq!(east.layers[0].vtec_tecu, 0.5);

            assert_eq!(
                vtec_problem(model.evaluate([r, 0.0, 0.0], [r, -d, 0.0], 50_400.0, 1.0e9)),
                VtecEvaluationProblem::BelowHorizon
            );
        }
    }

    #[test]
    fn horizon_at_extreme_scale_ratios() {
        let model = constant_model(vec![100, 0, 0]);

        // The square of the receiver radius is below the least double.
        assert_eq!(
            vtec_problem(model.evaluate(
                [1.0e-160, 0.0, 0.0],
                [-6_512_305_631_359.782, -7_588_799_336_111.06, 0.0],
                50_400.0,
                1.0e9,
            )),
            VtecEvaluationProblem::BelowHorizon
        );
        let small_rx_ok = model
            .evaluate(
                [1.0e-160, 0.0, 0.0],
                [6_512_305_631_359.782, 7_588_799_336_111.06, 0.0],
                50_400.0,
                1.0e9,
            )
            .expect("above-horizon tiny receiver");
        assert!(small_rx_ok.layers[0].mapping_factor.is_finite());

        // The rotation angle is about 9.5e5 rad.
        assert_eq!(
            vtec_problem(model.evaluate(
                [VTEC_EARTH_RADIUS_M, 0.0, 0.0],
                [
                    -3.143_942_676_210_409_5e18,
                    -2.307_731_450_733_149_7e18,
                    0.0
                ],
                50_400.0,
                1.0e9,
            )),
            VtecEvaluationProblem::BelowHorizon
        );
    }

    #[test]
    fn extreme_frequencies_ranges_and_subnormal_coordinates() {
        let model = constant_model(vec![100, 0, 0]);
        let rx = [0.0, 0.0, VTEC_EARTH_RADIUS_M];
        let sat = [0.0, 0.0, 26_000_000.0];

        // f = 1e200 Hz: true delay 2.015e-384 genuinely underflows to +0.0 / -0.0.
        let huge_f = model
            .evaluate(rx, sat, 50_400.0, 1.0e200)
            .expect("genuine underflow to signed zero");
        assert_eq!(huge_f.pseudorange_delay_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(huge_f.phase_range_advance_m.to_bits(), (-0.0_f64).to_bits());

        // f = 1e-160 Hz with positive STEC genuinely overflows f64 -> PhysicalResultOutOfRange.
        assert_eq!(
            vtec_problem(model.evaluate(rx, sat, 50_400.0, 1.0e-160)),
            VtecEvaluationProblem::PhysicalResultOutOfRange {
                field: "pseudorange delay",
            }
        );

        // Overflowing squared range & unrepresentable range (f64::MAX).
        // Note: [0, 0, 1e200] from [R_e, 0, 0] has r . (s - r) = -R_e^2 < 0 (below horizon);
        // [R_e, 0, 1e200] is exactly tangent and [1e200, 0, 1e200] is above the horizon.
        assert_eq!(
            vtec_problem(model.evaluate(
                [VTEC_EARTH_RADIUS_M, 0.0, 0.0],
                [0.0, 0.0, 1.0e200],
                50_400.0,
                1.0e9,
            )),
            VtecEvaluationProblem::BelowHorizon
        );
        let huge_sat = model
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [1.0e200, 0.0, 1.0e200],
                50_400.0,
                1.0e9,
            )
            .expect("overflowing squared range");
        assert_eq!(huge_sat.layers[0].vtec_tecu, 0.5);
        assert!(huge_sat.pseudorange_delay_m.is_finite());

        let max_sat = model
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, f64::MAX],
                50_400.0,
                1.0e9,
            )
            .expect("f64::MAX satellite range");
        assert_eq!(max_sat.pseudorange_delay_m.to_bits(), 0.2015_f64.to_bits());

        // Subnormal receiver and ray coordinates keep their direction cleanly.
        let sub = model
            .evaluate(
                [1.0e-320, 0.0, 0.0],
                [2.0e-320, 1.0e-320, 1.0e-320],
                50_400.0,
                1.0e9,
            )
            .expect("subnormal receiver and ray");
        assert_eq!(sub.layers[0].vtec_tecu, 0.5);
        assert_eq!(sub.pseudorange_delay_m.to_bits(), 0.2015_f64.to_bits());
    }

    /// The rules for `k` and `e` of [`Loose`].
    #[derive(Clone, Copy)]
    struct Units(u32, u32);

    impl<const L: usize> Number<L> for Units {
        type Single = Self;

        fn from_doubles(_: [f64; L]) -> Self {
            Self(0, 0)
        }
        fn spread(x: Self) -> Self {
            x
        }
        fn single(self, _: usize) -> Self {
            self
        }
        fn times(self, _: [f64; L]) -> Self {
            Self(self.0 + 1, self.1 + 2 * self.0 + 1)
        }
        fn roots(_: &Roots, _: usize) -> Self {
            Self(1, 2)
        }
    }
    impl Add for Units {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            let k = self.0.max(rhs.0);
            Self(k + 1, self.1.max(rhs.1) + 2 * k + 1)
        }
    }
    impl Sub for Units {
        type Output = Self;
        fn sub(self, rhs: Self) -> Self {
            self.add(rhs)
        }
    }
    impl Mul for Units {
        type Output = Self;
        fn mul(self, rhs: Self) -> Self {
            let (Self(k, e), Self(l, f)) = (self, rhs);
            Self(k + l + 1, e + f + k * l + 3 * (k + l) + 1)
        }
    }

    /// Random numbers from -1 to 1.
    struct Uniform(u64);

    impl Uniform {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }

        fn unit_vector(&mut self) -> [f64; 3] {
            let v = [self.next(), self.next(), self.next()];
            let length = libm::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            v.map(|c| c / length)
        }

        fn layer(&mut self, degree: u8, order: u8) -> SsrVtecLayer {
            let (cosine, sine) = SsrVtecLayer::coefficient_counts(degree, order);
            let mut coefficients = |count| -> Vec<i16> {
                (0..count)
                    .map(|_| (self.next() * 32_767.0) as i16)
                    .collect()
            };
            SsrVtecLayer {
                height: 45,
                degree,
                order,
                cosine: coefficients(cosine),
                sine: coefficients(sine),
            }
        }
    }

    fn loose_point(high: [f64; 3], low: [f64; 3]) -> [Loose<1>; 3] {
        from_fn(|i| Loose {
            high: [high[i]],
            low: [low[i]],
            size: [high[i].abs() + LEAST_SIZE],
        })
    }

    fn wide(x: Loose<1>) -> Wide<8> {
        Wide::from(x.high[0]) + Wide::from(x.low[0])
    }

    fn loose_sum(layer: &SsrVtecLayer, point: [Loose<1>; 3]) -> Loose<1> {
        harmonic_sum::<Loose<2>, 2>(layer, point)
    }

    fn wide_sum(layer: &SsrVtecLayer, point: [Wide<8>; 3]) -> Wide<8> {
        harmonic_sum::<Wide<8>, 1>(layer, point)
    }

    /// The error of `sum`, and the bound that [`Loose`] states for it.
    fn error_and_bound(layer: &SsrVtecLayer, point: [Loose<1>; 3]) -> (f64, f64) {
        let sum = loose_sum(layer, point);
        let exact = wide_sum(layer, point.map(wide));
        let error = (exact - wide(sum)).to_f64().abs();
        (error, sum.size[0] * LOOSE_ERROR)
    }

    #[test]
    fn loose_harmonic_sums_stay_within_their_bound() {
        let mut uniform = Uniform(0x9e37_79b9_7f4a_7c15);
        let mut worst = 0;
        for degree in 1..=16 {
            for order in 1..=degree {
                let layer = uniform.layer(degree, order);
                let Units(_, units) = harmonic_sum::<Units, 2>(&layer, [Units(1, 0); 3]);
                worst = worst.max(units);

                // Next to a pole, products of the first two coordinates underflow.
                for scale in [1.0, 1.0e-200, 1.0e-320] {
                    let [x, y, z] = uniform.unit_vector();
                    let point = [x * scale, y * scale, z];
                    let low = point.map(|c| c * uniform.next() * (f64::EPSILON / 4.0));
                    let (error, bound) = error_and_bound(&layer, loose_point(point, low));
                    assert!(
                        error <= bound,
                        "degree {degree}, order {order}, scale {scale:e}: {error:e} above {bound:e}"
                    );
                }
            }
        }
        assert_eq!(worst, 9252);
        assert!(f64::from(worst) * f64::EPSILON * f64::EPSILON / 4.0 < LOOSE_ERROR);
    }

    /// A coordinate that is off by `t` times its size changes the sum by at
    /// most `33 t` times the size of the sum, for `t` up to 1/32.
    #[test]
    fn harmonic_sums_change_within_the_bound_for_an_uncertain_point() {
        assert!((0..=1000).map(|i| f64::from(i) / 32_000.0).all(|t| {
            let factors = (0..16).fold(1.0, |product, _| product * (1.0 + t));
            factors - 1.0 <= 33.0 * t
        }));
        let mut uniform = Uniform(0x2545_f491_4f6c_dd1d);
        for degree in 1..=16 {
            let layer = uniform.layer(degree, degree);
            for t in [1.0 / 32.0, 1.0e-3, 1.0e-9] {
                let point = loose_point(uniform.unit_vector(), [0.0; 3]);
                let moved = point.map(|c| {
                    let step = t * c.size[0] * if uniform.next() < 0.0 { -1.0 } else { 1.0 };
                    wide(c) + Wide::from(step)
                });
                let change = wide_sum(&layer, moved) - wide_sum(&layer, point.map(wide));
                let bound = 33.0 * t * loose_sum(&layer, point).size[0];
                assert!(change.to_f64().abs() <= bound, "degree {degree}, t {t:e}");
            }
        }
    }

    /// The squares of the `P_nm` of a degree have the sum `2n + 1` everywhere.
    #[test]
    fn legendre_functions_are_fully_normalized() {
        let mut uniform = Uniform(0x1234_5678_9abc_def1);
        // Rounded coordinates are off the sphere by some 2^-53.
        let on_sphere = |[x, y, _]: [f64; 3]| -> [Wide<8>; 3] {
            let (x, y) = (Wide::from(x), Wide::from(y));
            [x, y, (Wide::from(1.0) - x * x - y * y).sqrt()]
        };
        for n in 1..=16u8 {
            let point = on_sphere(uniform.unit_vector());
            let mut layer = uniform.layer(n, n);
            layer.cosine.fill(0);
            layer.sine.fill(0);
            let (mut cosine, mut sine) = (usize::from(n), usize::from(n) - 1);
            let mut squares = Wide::<8>::from(0.0);
            for m in 0..=usize::from(n) {
                // The terms P_nm cos(m l) and P_nm sin(m l).
                layer.cosine[cosine] = 1;
                let term = wide_sum(&layer, point);
                squares = squares + term * term;
                layer.cosine[cosine] = 0;
                cosine += usize::from(n) - m;
                if m > 0 {
                    layer.sine[sine] = 1;
                    let term = wide_sum(&layer, point);
                    squares = squares + term * term;
                    layer.sine[sine] = 0;
                    sine += usize::from(n) - m;
                }
            }
            let difference = (squares - f64::from(2 * u32::from(n) + 1)).to_f64();
            assert!(difference.abs() < 1.0e-100, "degree {n}: {difference:e}");
        }
    }

    #[test]
    fn eighth_turns_are_the_multiples_of_a_quarter_of_pi() {
        for (x, y, turns) in [
            (2.5, 0.0, 0.0),
            (2.5, -0.0, 0.0),
            (0.0, 0.0, 0.0),
            (-0.0, -0.0, 0.0),
            (2.5, 2.5, 1.0),
            (0.0, 2.5, 2.0),
            (-0.0, 2.5, 2.0),
            (-2.5, 2.5, 3.0),
            (-2.5, 0.0, 4.0),
            (-2.5, -0.0, 4.0),
            (-2.5, -2.5, -3.0),
            (0.0, -2.5, -2.0),
            (2.5, -2.5, -1.0),
        ] {
            assert_eq!(eighth_turns(x, y), Some(turns), "({x}, {y})");
            let angle = Wide::<8>::from(y + 0.0).atan2(Wide::from(x));
            let difference = angle - Wide::pi() * (turns / 4.0);
            assert!(difference.to_f64().abs() < 1.0e-140, "({x}, {y})");
        }
        for (x, y) in [(2.5, 2.5_f64.next_up()), (-1.0, 5.0e-324), (5.0e-324, 1.0)] {
            assert_eq!(eighth_turns(x, y), None, "({x}, {y})");
        }
    }

    #[test]
    fn half_turns_leave_the_rotation_unchanged() {
        // Half the angle of rotation for a range of 10^18 m.
        let half_angle = |range: f64| range * OMEGA_E_DOT_RAD_S / C_M_S / 2.0;
        assert!(half_angle(1.0e18) < 1.0e6);
        for angle in [half_angle(1.0e18), -2.0e6, half_angle(1.0e19), 1.0e15] {
            let angle = Wide::<8>::from(angle);
            let less = less_half_turns(angle);
            assert!(less.to_f64().abs() <= 1.0e6);
            // sin(2a) and 1 - cos(2a) have the period pi.
            let ((sine, cosine), (less_sine, less_cosine)) = (angle.sin_cos(), less.sin_cos());
            let products = [
                sine * cosine - less_sine * less_cosine,
                sine * sine - less_sine * less_sine,
            ];
            assert!(products.iter().all(|d| d.to_f64().abs() < 1.0e-100));
        }
        // The largest range of two positions.
        let largest = Wide::<36>::from(f64::MAX) * 1.0e-12;
        assert!(less_half_turns(largest).to_f64().abs() <= 1.0e6);
    }

    /// Sides that are equal, or differ in the last of some 2,200 bits.
    #[test]
    fn horizon_and_shell_are_decided_exactly() {
        let model = constant_model(vec![100, 0, 0]);
        let evaluate = |receiver, satellite| model.evaluate(receiver, satellite, 50_400.0, 1.0e9);
        let least = 5.0e-324;

        // r_z (s_z - r_z) = r_x^2 for these powers of two.
        let (x, z) = (2_097_152.0, 4_194_304.0);
        let horizon = z + 1_048_576.0;
        assert!(evaluate([x, 0.0, z], [0.0, 0.0, horizon]).is_ok());
        for (receiver, satellite) in [
            ([x, least, z], horizon),
            ([x, 0.0, z], f64::next_down(horizon)),
        ] {
            assert_eq!(
                vtec_problem(evaluate(receiver, [0.0, 0.0, satellite])),
                VtecEvaluationProblem::BelowHorizon
            );
        }

        // 4,092,000^2 + 5,456,000^2 = 6,820,000^2.
        let above = [4.0e7, 5.0e7, 0.0];
        for receiver in [[4.092e6, 5.456e6, 0.0], [4.092e6, 5.456e6, least]] {
            assert_eq!(
                vtec_problem(evaluate(receiver, above)),
                VtecEvaluationProblem::ShellNotAboveReceiver { layer_index: 0 }
            );
        }
        assert!(evaluate([4.092e6, f64::next_down(5.456e6), least], above).is_ok());
    }

    /// The rotation angle for a distance of `3 c / 2` is a tie, and 2,304 bits
    /// cannot tell its arc tangent from it.
    #[test]
    fn open_roundings_are_ties() {
        let model = constant_model(vec![100, 0, 0]);
        let shells = |satellite| ThinShells {
            layers: &model.layers,
            receiver: [0.0, 0.0, VTEC_EARTH_RADIUS_M],
            satellite,
            seconds_of_day: 50_400.0,
            frequency: 1.0e9,
        };
        let distance = 1.5 * C_M_S;
        let tie = shells([distance, 0.0, VTEC_EARTH_RADIUS_M]);
        let open = nearest::<9>(&tie).unwrap_err();
        assert!(open.assume().is_ok());
        let longitude = tie.solve::<9>().unwrap().layers[0].pierce_longitude_rad;
        // Three halves of a double are exact in two, and their sum is to even.
        assert_eq!(longitude, -(OMEGA_E_DOT_RAD_S + 0.5 * OMEGA_E_DOT_RAD_S));

        let other = shells([distance + 1.0, 0.0, VTEC_EARTH_RADIUS_M]);
        assert!(nearest::<9>(&other).is_ok());
        assert_eq!(other.solve::<9>().unwrap(), other.solve::<27>().unwrap());
    }

    #[test]
    fn sun_fixed_longitudes_are_in_one_turn() {
        use std::f64::consts::TAU;
        let model = constant_model(vec![100, 0, 0]);
        let sun_longitude = |x: f64, y: f64, seconds: f64| {
            let receiver = [x * 4.0e6, y * 4.0e6, 4.0e6];
            let satellite = [x * 2.0e7, y * 2.0e7, 2.0e7];
            let evaluation = model.evaluate(receiver, satellite, seconds, 1.0e9);
            evaluation.unwrap().layers[0].sun_fixed_longitude_rad
        };
        // Just past the meridian of 180 degrees at the start of the day, -13/6 pi
        // become 11/6 pi, and the largest sum, at its end, is below 11/6 pi.
        let first = sun_longitude(-1.0, -1.0e-4, 0.0);
        assert!((first - 11.0 / 12.0 * TAU).abs() < 1.0e-3);
        let last = sun_longitude(-1.0, 1.0e-3, 86_400.0_f64.next_down());
        assert!(last < 11.0 / 12.0 * TAU && last > 5.7);
        for direction in 0..64 {
            let (y, x) = libm::sincos(f64::from(direction) * TAU / 64.0);
            for step in 0..48 {
                let angle = sun_longitude(x, y, f64::from(step) * 1_800.0);
                assert!((0.0..=TAU).contains(&angle), "{direction} {step}: {angle}");
            }
        }
    }

    #[test]
    fn delay_constant_is_a_double() {
        assert_eq!(VTEC_IONO_DISPERSION_CONSTANT as u64, 403 * 10_u64.pow(15));
        let per_unit = VTEC_IONO_DISPERSION_CONSTANT / VTEC_UNITS_PER_TECU;
        assert_eq!(per_unit as u64, 2_015 * 10_u64.pow(12));
    }

    #[test]
    fn tables_hold_the_square_roots() {
        let mut tables: Vec<&Roots> = RECURSION.iter().flatten().collect();
        tables.push(&SECTORAL);
        for table in tables {
            for order in 0..ORDERS {
                let (high, low) = (table.high[order], table.low[order]);
                assert!((0.1..10.0).contains(&high));
                assert!(high + low == high);
                let root: Wide<8> = Number::<1>::roots(table, order);
                let difference = (root - high - low).to_f64().abs();
                assert!(difference < high * f64::EPSILON * f64::EPSILON / 2.0);
            }
        }
    }
}
