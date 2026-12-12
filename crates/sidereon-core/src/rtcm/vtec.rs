//! SSR ionosphere VTEC spherical-harmonics messages: RTCM 1264 and the IGS SSR
//! message 4076 subtype 201.
//!
//! Both carry the same fields after their identification (RTCM 10403.3
//! DF472..DF478; IGS SSR v1.00 Tables 24-27, IDF035..IDF041): the SSR header
//! without a satellite count, a VTEC quality indicator, and one to four
//! ionospheric layers, each with its height, degree `N`, order `M`, cosine
//! coefficients `C_nm` for `m = 0..=M`, `n = m..=N` and sine coefficients
//! `S_nm` for `m = 1..=M`, `n = m..=N`, in that order. Every value is the raw
//! transmitted integer.

use core::f64::consts::{FRAC_PI_2, PI, TAU};

use num_bigint::{BigInt, BigUint};

use crate::astro::math::dyadic::{round_binary64, scale_exact, BINARY64_SHIFT};
use crate::error::{Error, Result};

use super::bits::{BitReader, FieldWriter};
use super::ssr::IGS_SSR_MESSAGE_NUMBER;
use super::{
    decode_body, write_trailing, DecodeContext, DecodeResult, RtcmConversionError, RtcmDeparture,
    RtcmEncodeError, RtcmPolicy, RtcmRecordKind, VtecEvaluationProblem,
};

const VTEC_EARTH_RADIUS_M: f64 = 6_370_000.0;
const EARTH_ROTATION_RAD_S: f64 = 7.292_115_146_7e-5;
const VTEC_COEFFICIENT_SCALE_TECU: f64 = 0.005;

/// RTCM message number of the RTCM SSR VTEC message.
const RTCM_VTEC_MESSAGE_NUMBER: u16 = 1264;

/// IGS SSR message number (IDF002) of the VTEC message.
pub(crate) const IGS_SSR_VTEC_SUBTYPE: u8 = 201;

fn physical_result_out_of_range(field: &'static str) -> Error {
    RtcmConversionError::VtecEvaluation(VtecEvaluationProblem::PhysicalResultOutOfRange { field })
        .into()
}

fn ionospheric_delay_m(stec_tecu: f64, frequency_hz: f64) -> Option<f64> {
    if !stec_tecu.is_finite() || stec_tecu < 0.0 {
        return None;
    }
    if stec_tecu == 0.0 {
        return Some(0.0);
    }

    // BNC 2.13.7 t_pppSatObs forms the metres per TECU first.
    let square = libm::pow(frequency_hz, 2.0);
    let metres_per_tecu = 40.3e16 / square;
    let delay = metres_per_tecu * stec_tecu;
    if square.is_finite() && metres_per_tecu.is_finite() && delay.is_finite() {
        return Some(delay);
    }

    // Non-finite intermediate exception. The frequency square or the
    // conversion factor can overflow even for a representable delay.
    use crate::astro::math::dyadic::{binary64_integer, BINARY64_SHIFT};
    use crate::astro::time::exact::nearest_binary_ratio;
    let (tec, tec_shift) = binary64_integer(stec_tecu)?;
    let (frequency, frequency_shift) = binary64_integer(frequency_hz)?;
    let frequency = u128::from(frequency.unsigned_abs());
    let delay = nearest_binary_ratio(
        u128::from(tec.unsigned_abs()) * 403_000_000_000_000_000,
        frequency * frequency,
        tec_shift as i32 - 2 * frequency_shift as i32 + BINARY64_SHIFT as i32,
    );
    (delay.is_finite() && delay > 0.0).then_some(delay)
}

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
    /// Geocentric longitude of the layer pierce point, radians in `[-pi, pi]`.
    pub pierce_longitude_rad: f64,
    /// Mean-sun-fixed longitude used by the harmonic model, radians in `[0, 2*pi)`.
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

    // BNC t_iono::vtecSingleLayerContribution sums by degree. The wire
    // groups coefficients by order, with no order-zero sine coefficients.
    fn harmonic_sum(&self, latitude: f64, phase: f64) -> f64 {
        let degree = usize::from(self.degree);
        let order = usize::from(self.order);
        let t = libm::sin(latitude);
        let mut sum = 0.0;
        for n in 0..=degree {
            for m in 0..=n.min(order) {
                // Before column m there are m*(N+1) - m*(m-1)/2
                // coefficients, and degree n is entry n-m in that column.
                let index = m * (2 * degree + 1 - m) / 2 + n;
                let cosine = f64::from(self.cosine[index]) * VTEC_COEFFICIENT_SCALE_TECU;
                let sine = if m == 0 {
                    0.0
                } else {
                    f64::from(self.sine[index - degree - 1]) * VTEC_COEFFICIENT_SCALE_TECU
                };
                let angle = m as f64 * phase;
                let p = normalized_legendre(n, m, t);
                sum += (sine * libm::sin(angle) + cosine * libm::cos(angle)) * p;
            }
        }
        sum
    }
}

/// Whether `message_number` is the RTCM SSR VTEC message.
pub(crate) fn is_rtcm_vtec(message_number: u16) -> bool {
    message_number == RTCM_VTEC_MESSAGE_NUMBER
}

impl SsrVtecMessage {
    /// Evaluate this model using the IGS SSR v1.00 thin-shell spherical-harmonic
    /// definition. Satellite coordinates are ECEF at signal transmission and
    /// are rotated into the reception frame using the geometric light time.
    /// `gps_seconds_of_day` is the transmitted SSR computation epoch modulo one
    /// GPS day, not the later time at which a retained model is queried.
    /// Coefficients are converted from their transmitted integer scale of
    /// 0.005 TECU; Legendre functions use the fully normalized, no-Condon-Shortley
    /// convention. The reserved -32768 coefficient sentinel is refused rather
    /// than interpreted as a physical value. Negative layer VTEC is replaced
    /// by zero as required by IGS.
    ///
    /// BNC 2.13.7 supplies the pierce point, signed solar phase, harmonic
    /// sum and frequency conversion. Returned longitudes use the ranges on
    /// [`SsrVtecLayerEvaluation`]. The IGS SSR v1.00 §4.5.1 reciprocal mapping
    /// is retained because multiplying by the sine in BNC's `t_iono::stec`
    /// attenuates slant content away from zenith. On the rotation axis,
    /// where BNC's station conversion fails, latitude is ±π/2 and station
    /// longitude is zero.
    pub fn evaluate(
        &self,
        receiver_ecef_m: [f64; 3],
        satellite_transmit_ecef_m: [f64; 3],
        gps_seconds_of_day: f64,
        frequency_hz: f64,
    ) -> Result<SsrVtecEvaluation> {
        if !gps_seconds_of_day.is_finite() || !(0.0..86_400.0).contains(&gps_seconds_of_day) {
            return Err(RtcmConversionError::VtecEvaluation(
                VtecEvaluationProblem::ComputationTime,
            )
            .into());
        }
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err(
                RtcmConversionError::VtecEvaluation(VtecEvaluationProblem::Frequency).into(),
            );
        }
        if receiver_ecef_m
            .iter()
            .chain(&satellite_transmit_ecef_m)
            .any(|coordinate| !coordinate.is_finite())
        {
            return Err(RtcmConversionError::VtecEvaluation(
                VtecEvaluationProblem::NonFiniteCoordinates,
            )
            .into());
        }
        if self.layers.is_empty() {
            return Err(
                RtcmConversionError::VtecEvaluation(VtecEvaluationProblem::LayerCount {
                    layers: 0,
                })
                .into(),
            );
        }
        if !(1..=4).contains(&self.layers.len()) {
            return Err(
                RtcmConversionError::VtecEvaluation(VtecEvaluationProblem::LayerCount {
                    layers: self.layers.len(),
                })
                .into(),
            );
        }
        if !matches!(
            (self.message_number, self.igs_ssr_version),
            (RTCM_VTEC_MESSAGE_NUMBER, None) | (IGS_SSR_MESSAGE_NUMBER, Some(0..=7))
        ) {
            return Err(RtcmConversionError::VtecEvaluation(
                VtecEvaluationProblem::MessageIdentity {
                    message_number: self.message_number,
                },
            )
            .into());
        }

        let receiver_radius = norm(receiver_ecef_m);
        if !receiver_radius.is_finite() || receiver_radius <= 0.0 {
            return Err(RtcmConversionError::VtecEvaluation(
                VtecEvaluationProblem::InvalidGeometry,
            )
            .into());
        }
        let (delta, rho) = reception_ray(receiver_ecef_m, satellite_transmit_ecef_m)?;

        // BNC 2.13.7 t_iono::stec applies xyz2neu before dividing by rho.
        let latitude = station_latitude(receiver_ecef_m);
        let [x, y, _] = receiver_ecef_m;
        let longitude = if x == 0.0 && y == 0.0 {
            0.0
        } else {
            libm::atan2(y, x)
        };
        let (sp, cp) = (libm::sin(latitude), libm::cos(latitude));
        let (sl, cl) = (libm::sin(longitude), libm::cos(longitude));
        let [dx, dy, dz] = delta;
        let north = -sp * cl * dx - sp * sl * dy + cp * dz;
        let east = -sl * dx + cl * dy;
        let horizontal = norm([north, east, 0.0]);
        let elevation = libm::acos((horizontal / rho).min(1.0));
        let azimuth = libm::atan2(east, north);
        let (sa, ca) = (libm::sin(azimuth), libm::cos(azimuth));

        let mut layers = Vec::with_capacity(self.layers.len());
        let mut stec_tecu = 0.0;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            if !(1..=16).contains(&layer.degree)
                || !(1..=16).contains(&layer.order)
                || layer.order > layer.degree
            {
                return Err(RtcmConversionError::VtecEvaluation(
                    VtecEvaluationProblem::LayerDegreeOrder {
                        layer_index,
                        degree: layer.degree,
                        order: layer.order,
                    },
                )
                .into());
            }
            let (cosine_count, sine_count) =
                SsrVtecLayer::coefficient_counts(layer.degree, layer.order);
            if layer.cosine.len() != cosine_count || layer.sine.len() != sine_count {
                return Err(RtcmConversionError::VtecEvaluation(
                    VtecEvaluationProblem::CoefficientCounts {
                        layer_index,
                        cosine_expected: cosine_count,
                        cosine_actual: layer.cosine.len(),
                        sine_expected: sine_count,
                        sine_actual: layer.sine.len(),
                    },
                )
                .into());
            }
            if layer
                .cosine
                .iter()
                .chain(&layer.sine)
                .any(|&coefficient| coefficient == i16::MIN)
            {
                return Err(RtcmConversionError::VtecEvaluation(
                    VtecEvaluationProblem::UnavailableCoefficient { layer_index },
                )
                .into());
            }
            let shell_radius = VTEC_EARTH_RADIUS_M + f64::from(layer.height) * 10_000.0;
            let Some(central_angle) =
                shell_angle(receiver_ecef_m, receiver_radius, shell_radius, elevation)
            else {
                return Err(RtcmConversionError::VtecEvaluation(
                    VtecEvaluationProblem::ShellNotAboveReceiver { layer_index },
                )
                .into());
            };
            // BNC t_iono::piercePoint selects the far side of a pole before
            // applying the solar rotation. Its signed phase feeds the harmonics.
            let (s, c) = (libm::sin(central_angle), libm::cos(central_angle));
            let pierce_latitude = libm::asin((sp * c + cp * s * ca).clamp(-1.0, 1.0));
            let tangent = libm::tan(central_angle) * ca;
            let crosses_pole = (latitude > 0.0 && tangent > libm::tan(FRAC_PI_2 - latitude))
                || (latitude < 0.0 && -tangent > libm::tan(FRAC_PI_2 + latitude));
            let offset = libm::asin(s * sa / libm::cos(pierce_latitude));
            let lambda = if !offset.is_finite() {
                // At a polar tangency the asin argument can exceed one.
                // Use both components of the horizontal projection instead.
                longitude + libm::atan2(s * sa, cp * c - sp * s * ca)
            } else if crosses_pole {
                longitude + PI - offset
            } else {
                longitude + offset
            };
            let phase = libm::fmod(
                lambda + (gps_seconds_of_day - 50_400.0) * PI / 43_200.0,
                TAU,
            );
            let vtec = layer.harmonic_sum(pierce_latitude, phase);
            if !vtec.is_finite() {
                return Err(physical_result_out_of_range("VTEC"));
            }
            let vtec_tecu = vtec.max(0.0);
            let mapping_denominator = libm::sin(elevation + central_angle);
            if mapping_denominator <= 0.0 {
                return Err(RtcmConversionError::VtecEvaluation(
                    VtecEvaluationProblem::InvalidMappingFactor { layer_index },
                )
                .into());
            }
            let mapping_factor = 1.0 / mapping_denominator;
            if !mapping_factor.is_finite() {
                return Err(physical_result_out_of_range("mapping factor"));
            }
            let layer_stec = vtec_tecu * mapping_factor;
            if !layer_stec.is_finite() {
                return Err(physical_result_out_of_range("layer STEC"));
            }
            stec_tecu += layer_stec;
            if !stec_tecu.is_finite() {
                return Err(physical_result_out_of_range("STEC"));
            }
            // Only the public longitudes use the documented principal ranges.
            let pierce_longitude = if lambda.abs() > PI {
                lambda - TAU.copysign(lambda)
            } else {
                lambda
            };
            let sun_fixed_longitude = if phase < 0.0 {
                (phase + TAU) % TAU
            } else {
                phase
            };
            layers.push(SsrVtecLayerEvaluation {
                pierce_latitude_rad: pierce_latitude,
                pierce_longitude_rad: pierce_longitude,
                sun_fixed_longitude_rad: sun_fixed_longitude,
                vtec_tecu,
                mapping_factor,
                stec_tecu: layer_stec,
            });
        }
        let pseudorange_delay_m = ionospheric_delay_m(stec_tecu, frequency_hz)
            .ok_or_else(|| physical_result_out_of_range("pseudorange delay"))?;
        Ok(SsrVtecEvaluation {
            layers,
            stec_tecu,
            pseudorange_delay_m,
            phase_range_advance_m: -pseudorange_delay_m,
        })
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

fn shell_angle(receiver: [f64; 3], radius: f64, shell: f64, elevation: f64) -> Option<f64> {
    use crate::astro::math::dyadic::{root_mean_square, squared_norm};

    // A square, two additions and a square root can put a station on
    // either side of a nearby shell. Compare the exact squared radii there.
    let margin = 4.0 * f64::EPSILON * shell;
    if radius - shell > margin {
        return None;
    }
    let height = radius - VTEC_EARTH_RADIUS_M;
    let q = (VTEC_EARTH_RADIUS_M + height) / shell;
    let angle = FRAC_PI_2 - elevation - libm::asin(q * libm::cos(elevation));
    if shell - radius > margin {
        return Some(angle);
    }
    let r2 = squared_norm(&receiver)?;
    let shell2 = squared_norm(&[shell])?;
    if r2 >= shell2 {
        return None;
    }
    if elevation + angle > 0.0 {
        return Some(angle);
    }

    // Non-finite intermediate exception. At grazing incidence the BNC
    // projection can give an infinite reciprocal or an invalid asin.
    // sin²(e + psi) = sin²(e) + (R² - r²) cos²(e) / R².
    let gap = root_mean_square(&(shell2 - r2), 1) / shell;
    let projection = libm::hypot(libm::sin(elevation), gap * libm::cos(elevation));
    Some(libm::asin(projection) - elevation)
}

fn reception_ray(receiver: [f64; 3], transmit: [f64; 3]) -> Result<([f64; 3], f64)> {
    let invalid = || RtcmConversionError::VtecEvaluation(VtecEvaluationProblem::InvalidGeometry);
    // Non-finite intermediate exception. Even hypot can overflow while
    // light time is finite. A power of two keeps the rotated coordinates
    // and norm representable and cancels in the direction ratios.
    let scale = if transmit.iter().any(|v| v.abs() > f64::MAX / 4.0) {
        0.25
    } else {
        1.0
    };
    let station = receiver.map(|x| x * scale);
    let tx = transmit.map(|x| x * scale);
    let [dx, dy, dz] = subtract(transmit, receiver);
    let range_squared = dx * dx + dy * dy + dz * dz;
    let range = if range_squared.is_finite() && range_squared > 0.0 {
        libm::sqrt(range_squared) * scale
    } else {
        norm(subtract(tx, station))
    };
    if !range.is_finite() || range <= 0.0 {
        return Err(invalid().into());
    }
    let light_time_s = range / (crate::constants::C_M_S * scale);
    let rotation = if !range_squared.is_finite() {
        // BNC's Frobenius norm overflows when the squared range does.
        // Reduce the phase before conversion to retain the fractional turn.
        let squared = squared_rotation_numerator(receiver, transmit).ok_or_else(invalid)?;
        round_binary64(&reduced_rotation(&squared, 128), 128)
    } else {
        EARTH_ROTATION_RAD_S * light_time_s
    };
    let (s, c) = (libm::sin(rotation), libm::cos(rotation));
    let [x, y, z] = tx;
    let satellite = [x * c + y * s, y * c - x * s, z];
    let delta = subtract(satellite, station);
    let direction = scale_subnormal_direction(delta);
    let rho = norm(direction);
    if !rho.is_finite() || rho <= 0.0 {
        return Err(invalid().into());
    }

    if below_horizon(receiver, transmit, delta, rotation).ok_or_else(invalid)? {
        return Err(
            RtcmConversionError::VtecEvaluation(VtecEvaluationProblem::BelowHorizon).into(),
        );
    }
    Ok((direction, rho))
}

fn below_horizon(
    receiver: [f64; 3],
    transmit: [f64; 3],
    delta: [f64; 3],
    rotation: f64,
) -> Option<bool> {
    let [x, y, z] = receiver;
    if x == 0.0 && y == 0.0 {
        // Rotation preserves z. Scaling either endpoint can erase a subnormal.
        return Some(if z > 0.0 {
            transmit[2] < z
        } else {
            transmit[2] > z
        });
    }

    // The endpoint 1-norms bound the absolute terms through rotation and
    // projection. Phase error grows with light time, and sine and cosine
    // are 1-Lipschitz. The bound also covers quarter-scale displacements.
    let station = x.abs() + y.abs() + z.abs();
    let span = station + transmit[0].abs() + transmit[1].abs() + transmit[2].abs();
    let radial = x * delta[0] + y * delta[1] + z * delta[2];
    let bound = 16.0 * f64::EPSILON * (1.0 + rotation.abs()) * (station * span);
    if radial.abs() > bound.max(f64::MIN_POSITIVE) {
        return Some(radial < 0.0);
    }

    let [x, y, z] = exact_ecef(receiver)?;
    let [a, b, c] = exact_ecef(transmit)?;
    let cos_weight = &x * &a + &y * &b;
    let sin_weight = &x * &b - &y * &a;
    let rest = &z * (c - &z) - &x * &x - &y * &y;
    let weight = cos_weight.magnitude() + sin_weight.magnitude();
    if weight == BigUint::ZERO {
        return Some(rest < BigInt::ZERO);
    }

    let squared = squared_rotation_numerator(receiver, transmit)?;
    let mut bits = 128;
    loop {
        let phase = reduced_rotation(&squared, bits);
        let square = &phase * &phase;
        let (sin, sin_error) = fixed_trig(phase, 2, &square, bits);
        let (cos, cos_error) = fixed_trig(BigInt::from(1) << bits, 1, &square, bits);
        let radial = &cos_weight * cos + &sin_weight * sin + (&rest << bits);
        if radial.magnitude() > &(&weight * sin_error.max(cos_error)) {
            return Some(radial < BigInt::ZERO);
        }
        bits *= 2;
    }
}

fn exact_ecef([x, y, z]: [f64; 3]) -> Option<[BigInt; 3]> {
    let integer = |value| scale_exact(BigInt::from(1), value);
    Some([integer(x)?, integer(y)?, integer(z)?])
}

fn squared_rotation_numerator(receiver: [f64; 3], transmit: [f64; 3]) -> Option<BigUint> {
    // The numerator is omega² |tx-rx|² in units of 2^-4296.
    let omega = scale_exact(BigInt::from(1), EARTH_ROTATION_RAD_S)?;
    Some(
        exact_ecef(transmit)?
            .into_iter()
            .zip(exact_ecef(receiver)?)
            .map(|(tx, rx)| ((tx - rx) * &omega).magnitude().pow(2))
            .sum(),
    )
}

fn reduced_rotation(squared: &BigUint, bits: usize) -> BigInt {
    // The result is in units of 2^-bits. Since c > 2^28, the quotient
    // by 2*pi is at most 2^whole_bits. The extra precision bounds its
    // effect on the phase error to less than one output unit.
    let whole_bits = (squared.bits() as usize)
        .div_ceil(2)
        .saturating_sub(2 * BINARY64_SHIFT + 28);
    let extra = whole_bits + 16 + bits.ilog2() as usize;
    let precision = bits + extra;
    let shift = 2 * (precision as isize - 2 * BINARY64_SHIFT as isize);
    let square = if shift >= 0 {
        squared << shift as usize
    } else {
        squared >> shift.unsigned_abs()
    };
    let phase = square.sqrt() / crate::constants::C_M_S as u32;
    if phase <= BigUint::from(3u32) << precision {
        return BigInt::from(phase >> extra);
    }

    // Machin's formula for 2*pi. Each alternating series term is
    // truncated by less than one unit and has fewer terms than bits.
    let atan_reciprocal = |inverse: u32| {
        let mut power = (BigUint::from(1u32) << precision) / inverse;
        let mut sum = BigUint::ZERO;
        for k in (1u32..).step_by(2) {
            let term = &power / k;
            if term == BigUint::ZERO {
                break;
            }
            if k % 4 == 1 {
                sum += term;
            } else {
                sum -= term;
            }
            power /= inverse * inverse;
        }
        sum
    };
    let turn = 32u32 * atan_reciprocal(5) - 8u32 * atan_reciprocal(239);
    let phase = phase % &turn;
    let centered = if &phase << 1usize > turn {
        BigInt::from(phase) - BigInt::from(turn)
    } else {
        BigInt::from(phase)
    };
    centered >> extra
}

fn fixed_trig(first: BigInt, order: u32, square: &BigInt, bits: usize) -> (BigInt, u32) {
    let mut term = first;
    let mut sum = term.clone();
    let mut k = order;
    loop {
        let divisor = BigInt::from(u64::from(k) * u64::from(k + 1)) << (2 * bits);
        term = -(&term * square / divisor);
        if term == BigInt::ZERO {
            // On [-pi, pi] the first recurrence has exact inputs, the
            // second multiplier is below one, and later ones below 1/2.
            // Each term error is below two units. Include the omitted tail
            // and the two-unit phase error in the coefficient bound.
            return (sum, 2 * k + 4);
        }
        sum += &term;
        k += 2;
    }
}

fn scale_subnormal_direction(direction: [f64; 3]) -> [f64; 3] {
    if direction.iter().all(|v| v.abs() < f64::MIN_POSITIVE) {
        direction.map(|v| libm::scalbn(v, 1022))
    } else {
        direction
    }
}

fn norm([x, y, z]: [f64; 3]) -> f64 {
    let squared = x * x + y * y + z * z;
    if squared.is_finite() && squared > 0.0 {
        libm::sqrt(squared)
    } else {
        libm::hypot(libm::hypot(x, y), z)
    }
}

fn subtract(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
}

// BNC 2.13.7 xyz2ell followed by xyz2geoc. The iteration and the
// conversion back to spherical latitude both affect the horizontal basis.
fn station_latitude([x, y, z]: [f64; 3]) -> f64 {
    const A: f64 = 6_378_137.0;
    const B: f64 = A * (1.0 - 1.0 / 298.257_223_6);
    const E2: f64 = (A * A - B * B) / (A * A);
    const E2C: f64 = (A * A - B * B) / (B * B);

    let horizontal = libm::sqrt(x * x + y * y);
    if horizontal == 0.0 {
        // Non-finite intermediate exception. On the axis xyz2ell divides
        // by zero. The geocentric direction still exists.
        let [x, y, z] = scale_subnormal_direction([x, y, z]);
        return libm::atan2(z, libm::hypot(x, y));
    }
    let theta = libm::atan(z * A / (horizontal * B));
    let (s, c) = (libm::sin(theta), libm::cos(theta));
    let mut phi = libm::atan((z + E2C * B * (s * s * s)) / (horizontal - E2 * A * (c * c * c)));
    let normal = |phi| A / libm::sqrt(1.0 - E2 * libm::sin(phi) * libm::sin(phi));
    let mut height = horizontal / libm::cos(phi) - normal(phi);
    for _ in 0..100 {
        let n = normal(phi);
        let (previous_phi, previous_height) = (phi, height);
        height = horizontal / libm::cos(phi) - n;
        phi = libm::atan((z / horizontal) / (1.0 - E2 * n / (n + height)));
        if (previous_phi - phi).abs() <= 1.0e-11 && (previous_height - height).abs() <= 1.0e-5 {
            let rn = A / libm::sqrt(1.0 - E2 * libm::pow(libm::sin(phi), 2.0));
            let latitude = libm::atan((1.0 - E2 * rn / (rn + height)) * libm::tan(phi));
            if latitude.is_finite() {
                return latitude;
            }
            break;
        }
    }
    // The ellipsoidal iteration can also fail inside the ellipsoid.
    libm::atan2(z, horizontal)
}

// BNC factorial forms the products in ascending order up to (N+M)!.
const FACTORIAL: [f64; 33] = {
    let mut values = [1.0; 33];
    let mut i = 2;
    while i < values.len() {
        values[i] = i as f64 * values[i - 1];
        i += 1;
    }
    values
};

// BNC associatedLegendreFunction and the normalization in t_iono.
// The alternating sum loses precision near the poles, even for degree 15.
// Its finite result is part of the model.
fn normalized_legendre(n: usize, m: usize, t: f64) -> f64 {
    let mut sum = 0.0;
    for k in 0..=(n - m) / 2 {
        let power = n - m - 2 * k;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign * FACTORIAL[2 * n - 2 * k]
            / (FACTORIAL[k] * FACTORIAL[n - k] * FACTORIAL[power])
            * libm::pow(t, power as f64);
    }
    let factor = libm::pow(2.0, -(n as f64)) * libm::pow(1.0 - t * t, m as f64 / 2.0);
    let scale = if m == 0 {
        libm::sqrt((2 * n + 1) as f64)
    } else {
        libm::sqrt(2.0 * (2 * n + 1) as f64 * FACTORIAL[n - m] / FACTORIAL[n + m])
    };
    sum * factor * scale
}

impl super::TrailingBits for SsrVtecMessage {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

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
        let (degree, order, sine) = if cosine.len() == 3 {
            (1, 1, vec![0])
        } else {
            (1, 0, Vec::new())
        };
        SsrVtecMessage {
            message_number: 4076,
            igs_ssr_version: Some(1),
            epoch_time_s: 50_400,
            update_interval: 0,
            multiple_message: false,
            iod_ssr: 0,
            provider_id: 256,
            solution_id: 0,
            quality_indicator: 1,
            layers: vec![SsrVtecLayer {
                height: 45,
                degree,
                order,
                cosine,
                sine,
            }],
            trailing_bits: Vec::new(),
        }
    }

    fn vtec_problem(result: Result<SsrVtecEvaluation>) -> VtecEvaluationProblem {
        match result {
            Err(Error::RtcmConversion(error)) => match *error {
                RtcmConversionError::VtecEvaluation(problem) => problem,
                other => panic!("expected a VTEC evaluation refusal, got {other:?}"),
            },
            other => panic!("expected a VTEC evaluation refusal, got {other:?}"),
        }
    }

    /// IGS SSR v1.00 §4.5.1 requires negative layer VTEC to contribute zero,
    /// rather than a negative ionospheric delay.
    #[test]
    fn negative_vtec_is_clamped_per_igs_v100() {
        let model = constant_model(vec![-100, 0, 0]);
        let evaluated = model
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, 26_000_000.0],
                50_400.0,
                1.0e-200,
            )
            .unwrap();
        assert_eq!(evaluated.layers[0].vtec_tecu.to_bits(), 0.0_f64.to_bits());
        assert_eq!(evaluated.stec_tecu.to_bits(), 0.0_f64.to_bits());
        assert_eq!(evaluated.pseudorange_delay_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            evaluated.phase_range_advance_m.to_bits(),
            (-0.0_f64).to_bits()
        );
    }

    #[test]
    fn vtec_delay_scales_frequency_without_intermediate_square_overflow() {
        let model = constant_model(vec![100, 200, 0]);
        let evaluated = model
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, 26_000_000.0],
                50_400.0,
                1.0e160,
            )
            .expect("finite physical delay despite overflowing frequency square");
        // Regression lock for the non-finite intermediate exception.
        // At zenith STEC = 0.5 + sqrt(3). With that binary64 STEC and
        // frequency, 403 * 10^15 * STEC / f² gives these bits at 100 digits.
        let expected = f64::from_bits(0x0138_ac9e_97b5_737f);
        assert_eq!(evaluated.pseudorange_delay_m.to_bits(), expected.to_bits());
        assert_eq!(
            evaluated.phase_range_advance_m.to_bits(),
            (-expected).to_bits()
        );
    }

    #[test]
    fn vtec_delay_reports_only_unrepresentable_final_results() {
        let model = constant_model(vec![100, 200, 0]);
        let receiver = [0.0, 0.0, VTEC_EARTH_RADIUS_M];
        let satellite = [0.0, 0.0, 26_000_000.0];
        for frequency_hz in [1.0e-200, 1.0e200] {
            assert_eq!(
                vtec_problem(model.evaluate(receiver, satellite, 50_400.0, frequency_hz)),
                VtecEvaluationProblem::PhysicalResultOutOfRange {
                    field: "pseudorange delay"
                }
            );
        }
        assert_eq!(
            vtec_problem(model.evaluate(receiver, satellite, 50_400.0, 0.0)),
            VtecEvaluationProblem::Frequency
        );
    }

    fn rtcm_model(cosine: [i16; 3]) -> SsrVtecMessage {
        SsrVtecMessage {
            message_number: 1264,
            igs_ssr_version: None,
            ..constant_model(cosine.to_vec())
        }
    }

    #[test]
    fn vtec_accepts_exact_ecef_tangency() {
        // x = 4z and the transmitter is at 17z on the axis. The radial
        // product is exactly -16z² + 16z² = 0 after Earth rotation.
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [6_179_808.0, 0.0, 1_544_952.0],
                [0.0, 0.0, 26_264_184.0],
                50_400.0,
                1.0e9,
            )
            .expect("tangent ray");
        assert_eq!(result.layers[0].vtec_tecu.to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn vtec_rejects_just_below_ecef_horizon() {
        // x = 5z, so the tangent transmitter would be at 26z.
        let result = rtcm_model([100, 0, 0]).evaluate(
            [6_246_300.0, 0.0, 1_249_260.0],
            [0.0, 0.0, 32_480_760.0_f64.next_down()],
            50_400.0,
            1.0e9,
        );
        assert_eq!(vtec_problem(result), VtecEvaluationProblem::BelowHorizon);
    }

    #[test]
    fn vtec_polar_horizon_uses_only_axial_displacement() {
        let model = rtcm_model([100, 0, 0]);
        for sign in [-1.0, 1.0] {
            let z = sign * VTEC_EARTH_RADIUS_M;
            let receiver = [0.0, 0.0, z];
            model
                .evaluate(receiver, [-26_000_000.0, 0.0, z], 50_400.0, 1.0e9)
                .expect("polar tangency");
            let below = [26_000_000.0, 0.0, sign * VTEC_EARTH_RADIUS_M.next_down()];
            assert_eq!(
                vtec_problem(model.evaluate(receiver, below, 50_400.0, 1.0e9)),
                VtecEvaluationProblem::BelowHorizon
            );
        }
    }

    #[test]
    fn vtec_rotated_ray_below_horizon() {
        // For this station the radial sign is that of 3x' + 4z - 31850000.
        // With x' = x cos(omega |tx-rx| / c), 90 digits give -4.247e-9 m.
        let result = rtcm_model([100, 0, 0]).evaluate(
            [3_822_000.0, 0.0, 5_096_000.0],
            [-16_050_216.000_292_975, 0.0, 20_000_162.0],
            50_400.0,
            1.0e9,
        );
        assert_eq!(vtec_problem(result), VtecEvaluationProblem::BelowHorizon);
    }

    #[test]
    fn vtec_rotated_ray_above_horizon() {
        // Here 3x' + 4z - 31850000 is +3.735e-10 m at 90 digits.
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [3_822_000.0, 0.0, 5_096_000.0],
                [-16_050_417.333_626_317, 0.0, 20_000_313.0],
                50_400.0,
                1.0e9,
            )
            .expect("visible after Earth rotation");
        assert_eq!(result.layers[0].vtec_tecu.to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn vtec_visibility_includes_rotation_cosine_error_above_horizon() {
        // With binary64 inputs, 3x cos(omega |tx-rx| / c) + 4z - 31850000
        // is +1.2101e-9 m at 95 decimal digits.
        rtcm_model([100, 0, 0])
            .evaluate(
                [3_822_000.0, 0.0, 5_096_000.0],
                [-16_050_020.000_292_964, 0.0, 20_000_015.0],
                50_400.0,
                1.0e9,
            )
            .expect("visible after Earth rotation");
    }

    #[test]
    fn vtec_visibility_includes_rotation_cosine_error_below_horizon() {
        // The same radial expression is -1.3259e-9 m at 95 digits.
        let result = rtcm_model([100, 0, 0]).evaluate(
            [3_822_000.0, 0.0, 5_096_000.0],
            [-16_050_093.333_626_302, 0.0, 20_000_070.0],
            50_400.0,
            1.0e9,
        );
        assert_eq!(vtec_problem(result), VtecEvaluationProblem::BelowHorizon);
    }

    #[test]
    fn vtec_rotation_smaller_than_one_coordinate_ulp() {
        // Earth rotation adds 2.43e-11 m to x. The radial product is
        // +5.49e-5 m², but discarding that increment leaves -1e-4 m².
        rtcm_model([100, 0, 0])
            .evaluate(
                [VTEC_EARTH_RADIUS_M, 0.0, 1.0],
                [VTEC_EARTH_RADIUS_M, 10.0, 0.9999],
                50_400.0,
                1.0e9,
            )
            .expect("positive radial displacement");
    }

    #[test]
    fn vtec_scaled_polar_tangency() {
        for z in [f64::from_bits(1), -f64::from_bits(1)] {
            let result = rtcm_model([100, 0, 0])
                .evaluate([0.0, 0.0, z], [1.0e308, 0.0, z], 50_400.0, 1.0e9)
                .expect("rotation preserves the axial coordinate");
            assert_eq!(result.layers[0].vtec_tecu.to_bits(), 0.5_f64.to_bits());
        }
    }

    #[test]
    fn vtec_scaled_polar_ray_below_horizon() {
        for u in [f64::from_bits(1), -f64::from_bits(1)] {
            let result = rtcm_model([100, 0, 0]).evaluate(
                [0.0, 0.0, 4.0 * u],
                [1.0e308, 0.0, 3.0 * u],
                50_400.0,
                1.0e9,
            );
            assert_eq!(vtec_problem(result), VtecEvaluationProblem::BelowHorizon);
        }
    }

    #[test]
    fn vtec_just_inside_shell() {
        // The squared radius is 0.00060324 m² below the shell's.
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [6_820_000.0_f64.next_down(), 0.11, 0.0],
                [26_000_000.0, 0.0, 0.0],
                50_400.0,
                1.0e9,
            )
            .expect("receiver inside shell");
        assert_eq!(result.layers[0].vtec_tecu.to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn vtec_grazing_ray_inside_shell() {
        // Elevation is 2.91e-25 rad. At 90 digits the factor
        // R / sqrt(R² - r² + (r sin(elevation))²) is 277676635.56814769.
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [6_820_000.0_f64.next_down(), 0.0, 0.11],
                [0.0, 0.0, 422_840_000_000_000.0],
                50_400.0,
                1.0e9,
            )
            .expect("finite mapping at the inner edge of the shell");
        // Regression lock for a zero BNC projection with positive shell clearance.
        assert_eq!(
            result.layers[0].mapping_factor.to_bits(),
            0x41b0_8d02_5b91_7220
        );
    }

    #[test]
    fn vtec_just_outside_shell() {
        // The squared radius exceeds the shell's by 0.001219 m².
        let result = rtcm_model([100, 0, 0]).evaluate(
            [
                5_723_636.904_430_71,
                3_332_280.291_881_766,
                1_627_356.335_464_121_5,
            ],
            [26_000_000.0, 0.0, 0.0],
            50_400.0,
            1.0e9,
        );
        assert_eq!(
            vtec_problem(result),
            VtecEvaluationProblem::ShellNotAboveReceiver { layer_index: 0 }
        );
    }

    #[test]
    fn vtec_underflowing_squared_radius() {
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [0.0, 0.0, 1.0e-200],
                [0.0, 0.0, 26_000_000.0],
                50_400.0,
                1.0e9,
            )
            .expect("nonzero polar station");
        // Vertical incidence gives unit mapping and 0.5 TECU at 1 GHz.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0.2015_f64.to_bits());
    }

    #[test]
    fn vtec_polar_zenith_longitudes() {
        for x in [0.0, -0.0] {
            for y in [0.0, -0.0] {
                let result = rtcm_model([100, 0, 0])
                    .evaluate(
                        [x, y, VTEC_EARTH_RADIUS_M],
                        [0.0, 0.0, 26_000_000.0],
                        50_400.0,
                        1.0e9,
                    )
                    .expect("polar zenith");
                let layer = result.layers[0];
                assert_eq!(layer.pierce_longitude_rad.to_bits(), 0.0_f64.to_bits());
                assert_eq!(layer.sun_fixed_longitude_rad.to_bits(), 0.0_f64.to_bits());
            }
        }
    }

    #[test]
    fn vtec_vanishing_polar_harmonic() {
        // P11 contains sqrt(1 - sin²(phi)), exactly zero at the pole.
        let result = rtcm_model([0, 0, -100])
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, 26_000_000.0],
                50_400.0,
                1.0e-200,
            )
            .expect("zero content at any positive frequency");
        assert_eq!(result.stec_tecu.to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.phase_range_advance_m.to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn vtec_delay_with_unrepresentable_range() {
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [1.3e308, 0.0, 1.3e308],
                50_400.0,
                1.0e9,
            )
            .expect("finite light time and direction");
        // Regression lock for the non-finite intermediate exception. At
        // 45° elevation the delay is 0.2015 / sqrt(1 - (637/682)² / 2) m.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0x3fd1_2cbc_360c_845e);
    }

    #[test]
    fn vtec_rotation_with_unrepresentable_range() {
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [VTEC_EARTH_RADIUS_M, 0.0, 0.0],
                [1.4e308, 0.0, 1.4e308],
                50_400.0,
                1.0e9,
            )
            .expect("positive radial displacement after rotation");
        // Regression lock. At 550 digits the rotation cosine is +0.238990515245382.
        // With elevation sine cos(omega |tx-rx| / c)/sqrt(2), the closed form
        // 0.2015 / sqrt(1 - (637/682)^2 cos(e)^2) gives 0.51594630946047653 m.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0x3fe0_82a1_d5b3_fd0d);
    }

    #[test]
    fn vtec_rotation_with_overflowing_squared_range() {
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [VTEC_EARTH_RADIUS_M, 0.0, 0.0],
                [-1.0e180, 0.0, 1.0e180],
                50_400.0,
                1.0e9,
            )
            .expect("positive radial displacement after rotation");
        // Regression lock. The range fits in binary64, but its square does
        // not. The cosine is -0.47149427135228230 at 550 digits, and the
        // closed form with elevation sine -cos(omega |tx-rx| / c)/sqrt(2)
        // gives 0.42519620044599746 m.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0x3fdb_366a_1fd3_2323);
    }

    #[test]
    fn vtec_subnormal_station_direction() {
        let u = f64::from_bits(1);
        let result = rtcm_model([0, -100, 0])
            .evaluate([u, u, u], [1.0e7, 1.0e7, -1.9e7], 50_400.0, 1.0e9)
            .expect("nonzero oblique station");
        // Regression lock. At negligible station radius, the mapping is
        // one and the pierce latitude sine is -19/sqrt(561). The closed
        // form 0.2015 sqrt(3) * 19/sqrt(561) gives 0.27996764757707197 m.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0x3fd1_eafd_6c92_0555);
    }

    #[test]
    fn vtec_subnormal_ray_direction() {
        let u = f64::from_bits(1);
        let result = rtcm_model([0, 100, 0])
            .evaluate([0.0, 0.0, u], [u, 0.0, 2.0 * u], 50_400.0, 1.0e9)
            .expect("nonzero oblique displacement");
        // Regression lock. Equal axial and transverse components give 45
        // degrees at the pierce point, with unit mapping. The closed form
        // 0.2015 sqrt(3/2) gives 0.24678609158540519 m.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0x3fcf_96af_c83b_c5e2);
    }

    #[test]
    fn vtec_delay_with_underflowing_squared_range() {
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [1.0e-200, 0.0, VTEC_EARTH_RADIUS_M],
                50_400.0,
                1.0e9,
            )
            .expect("nonzero tangent displacement");
        // Regression lock. At the horizon the closed form
        // 0.2015 / sqrt(1 - (637/682)^2) gives 0.56406710109072599 m.
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0x3fe2_0cd6_72fd_e4eb);
    }

    #[test]
    fn vtec_near_zenith_harmonic_delay_overflow() {
        let mut model = rtcm_model([0, 0, 0]);
        model.layers[0].sine[0] = -100;
        let receiver = [VTEC_EARTH_RADIUS_M, 0.0, 0.0];
        let transmit = [26_000_000.0, 124.0, 0.0];
        let result = model.evaluate(receiver, transmit, 50_400.0, 1.0e-200);
        assert_eq!(
            vtec_problem(result),
            VtecEvaluationProblem::PhysicalResultOutOfRange {
                field: "pseudorange delay"
            }
        );
    }

    #[test]
    fn vtec_delay_with_overflowing_squared_range() {
        let result = rtcm_model([100, 0, 0])
            .evaluate(
                [0.0, 0.0, VTEC_EARTH_RADIUS_M],
                [0.0, 0.0, 1.0e155],
                50_400.0,
                1.0e9,
            )
            .expect("finite range");
        // At zenith the factor is one and 0.5 TECU at 1 GHz gives 0.2015 m.
        assert_eq!(result.stec_tecu.to_bits(), 0.5_f64.to_bits());
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0.2015_f64.to_bits());
    }

    #[test]
    fn vtec_positive_stec_can_give_zero_delay() {
        let result = rtcm_model([0, 1, 0])
            .evaluate(
                [6_820_000.0_f64.next_down(), 0.0, 0.0],
                [20_000_000.0, 20_000_000.0, 0.0],
                50_400.0,
                1.0e154,
            )
            .expect("finite underflow");
        assert!(result.stec_tecu > 0.0);
        assert_eq!(result.pseudorange_delay_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(result.phase_range_advance_m.to_bits(), (-0.0_f64).to_bits());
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
}
