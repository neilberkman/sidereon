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

use core::f64::consts::{PI, TAU};

use num_bigint::{BigInt, BigUint, Sign};
use num_traits::ToPrimitive;

use crate::astro::math::dyadic::{
    binary64_integer, round_binary64, sqrt_ratio, squared_norm, BINARY64_SHIFT,
};
use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use crate::error::{Error, Result};

use super::bits::{BitReader, FieldWriter};
use super::ssr::IGS_SSR_MESSAGE_NUMBER;
use super::{
    decode_body, write_trailing, DecodeContext, DecodeResult, RtcmConversionError, RtcmDeparture,
    RtcmEncodeError, RtcmPolicy, RtcmRecordKind, VtecEvaluationProblem,
};

/// Mean spherical Earth radius `R_e = 6370 km` in meters
/// (IGS SSR Format Version 1.00, §4.5.1, pp. 16–17; RTCM 10403.3 Message 1264).
const VTEC_EARTH_RADIUS_INT_M: u64 = 6_370_000;

/// Mean spherical Earth radius in meters as `f64` for tests.
#[cfg(test)]
const VTEC_EARTH_RADIUS_M: f64 = VTEC_EARTH_RADIUS_INT_M as f64;

/// Ionospheric layer height scale factor: 10 km per IDF036 / DF473 unit
/// (IGS SSR Format Version 1.00, §7.1 Table 7, p. 32).
const VTEC_LAYER_HEIGHT_STEP_M: u64 = 10_000;

/// Spherical-harmonic coefficient resolution: 0.005 TECU per IDF039/IDF040 /
/// DF476/DF477 unit (IGS SSR Format Version 1.00, §7.1 Table 7, p. 32).
const VTEC_COEFFICIENT_SCALE_TECU: f64 = 0.005;

/// First-order dispersive ionospheric delay constant `40.3 * 10^16`
/// (m * Hz^2 / TECU), exact in IEEE 754 binary64
/// (IGS SSR Format Version 1.00, §4.5.1, p. 18).
const VTEC_IONO_DISPERSION_CONSTANT: f64 = 40.3e16;

/// Mean-sun-fixed longitude phase offset: 14:00 local time = 50400 s
/// (IGS SSR Format Version 1.00, §4.5.1, p. 16).
const VTEC_SUN_PHASE_SHIFT_S: f64 = 50_400.0;

/// Half of one solar day in seconds, `43200 s`
/// (IGS SSR Format Version 1.00, §4.5.1, p. 16).
const VTEC_HALF_DAY_S: f64 = 43_200.0;

/// Length of one GPS day in seconds, `86400 s`
/// (IGS SSR Format Version 1.00, §4.5.1, p. 16).
const VTEC_SECONDS_PER_DAY: f64 = 86_400.0;

/// Exact integer speed of light in vacuum, `299_792_458 m/s`
/// (IS-GPS-200N, speed of light constant).
const SPEED_OF_LIGHT_INT_M_S: u64 = 299_792_458;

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
}

pub(crate) fn is_rtcm_vtec(message_number: u16) -> bool {
    message_number == RTCM_VTEC_MESSAGE_NUMBER
}

impl SsrVtecMessage {
    /// Evaluate this model using the thin-shell spherical-harmonic specification
    /// of IGS SSR Format Version 1.00 §4.5.1 (pp. 15–18) and RTCM 10403.3
    /// Message Type 1264.
    ///
    /// Satellite ECEF coordinates are supplied at signal transmission and are
    /// rotated into the reception frame around the Earth's Z axis by the
    /// Sagnac angle `omega_E * ||r_sat - r_rx|| / c` (IGS SSR Format Version
    /// 1.00 §4.5.1, p. 16; IS-GPS-200N speed of light and Earth rotation rate).
    /// Receiver latitude, longitude, height, azimuth, elevation, and each
    /// layer's ionospheric pierce point are defined on the spherical Earth
    /// model of mean radius `6370 km` (IGS SSR Format Version 1.00 §4.5.1,
    /// pp. 16–17). `gps_seconds_of_day` is the transmitted SSR computation
    /// epoch modulo `86400 s`, not a later query time.
    ///
    /// Transmitted integer coefficients are scaled by `0.005 TECU`; the
    /// reserved unavailable sentinel `-32768` (`-163.84 TECU`) is refused.
    /// Spherical harmonics use fully normalized real associated Legendre
    /// functions without Condon–Shortley phase (Heiskanen & Moritz, *Physical
    /// Geodesy*, 1967; Holmes & Featherstone, *Journal of Geodesy*, 2002,
    /// forward-column recursion). Negative per-layer VTEC values are clamped
    /// to `0.0` before mapping with `1 / sin(E + psi_PP)` and converting total
    /// STEC to first-order pseudorange delay and carrier-phase advance with
    /// `40.3e16 / f^2` (IGS SSR Format Version 1.00 §4.5.1, pp. 16–18).
    pub fn evaluate(
        &self,
        receiver_ecef_m: [f64; 3],
        satellite_transmit_ecef_m: [f64; 3],
        gps_seconds_of_day: f64,
        frequency_hz: f64,
    ) -> Result<SsrVtecEvaluation> {
        // 1. Validate scalar inputs and message metadata
        // (IGS SSR Format Version 1.00 §4.5.1, p. 16; §7.1 Table 7, pp. 32-33).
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

        // 2. Rotate satellite ECEF from signal transmission to signal reception
        // (Sagnac effect, IGS SSR Format Version 1.00 §4.5.1, p. 16;
        // IS-GPS-200N speed of light and WGS 84 Earth rotation rate) and check
        // spherical-Earth horizon visibility.
        let mut ray = reception_unit_ray(receiver_ecef_m, satellite_transmit_ecef_m)?;
        let rx_radius = scaled_norm(receiver_ecef_m);
        let mut rx_sq_dd: Option<(f64, f64)> = None;
        let mut rx_sq_exact: Option<BigUint> = None;

        // 3. Evaluate each thin spherical-harmonic ionosphere layer
        // (IGS SSR Format Version 1.00 §4.5.1, pp. 16-18).
        let sun_time_offset_rad =
            (gps_seconds_of_day - VTEC_SUN_PHASE_SHIFT_S) * (PI / VTEC_HALF_DAY_S);
        let mut layer_evals = Vec::with_capacity(self.layers.len());
        let mut total_stec_tecu = 0.0_f64;

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let shell_radius_int =
                VTEC_EARTH_RADIUS_INT_M + u64::from(layer.height) * VTEC_LAYER_HEIGHT_STEP_M;
            let shell_radius_m = shell_radius_int as f64;

            // Exact shell-above-receiver clearance R_I^2 - r_R^2 > 0 and its
            // square root, avoiding cancellation whenever r_R is comparable to R_I.
            let (delta_r2, sqrt_delta_r2) = shell_clearance_squared(
                receiver_ecef_m,
                rx_radius,
                &mut rx_sq_dd,
                &mut rx_sq_exact,
                shell_radius_int,
                layer_index,
            )?;

            // Direct ray-sphere intersection on the spherical Earth model of
            // radius R_e = 6370 km (IGS SSR Format Version 1.00 §4.5.1, p. 17):
            //   p_PP = r_R + s * d_hat,  ||p_PP|| = R_I = R_e + h_I
            //   b = r_R . d_hat = r_R * sin(E) >= 0
            //   sqrt(b^2 + R_I^2 - r_R^2) = R_I * sin(E + psi_PP)
            //   s = (R_I^2 - r_R^2) / (sqrt(b^2 + R_I^2 - r_R^2) + b).
            //
            // If b's uncertainty is significant relative to max(b, sqrt_delta_r2)
            // (for example, near-shell and near-horizon rays where binary64 r_R . u
            // cancels), refine (unit_ray, b) directly in certified high precision.
            let b_scale = ray.b_m.max(sqrt_delta_r2);
            let b_tol = if ray.from_fast_path {
                32.0 * f64::EPSILON * b_scale
            } else {
                0.5 * f64::EPSILON * b_scale
            };
            if ray.b_abs_err_m > b_tol {
                ray = reception_unit_ray_exact(
                    receiver_ecef_m,
                    satellite_transmit_ecef_m,
                    Some(sqrt_delta_r2),
                )?;
            }
            let unit_ray = ray.unit_ray;
            let b = ray.b_m;
            let sqrt_disc = libm::hypot(b, sqrt_delta_r2);

            let mapping_factor = (shell_radius_m / sqrt_disc).max(1.0);
            if !mapping_factor.is_finite() || mapping_factor <= 0.0 {
                return Err(vtec_error(VtecEvaluationProblem::InvalidMappingFactor {
                    layer_index,
                }));
            }

            let denom_s = sqrt_disc + b;
            let ray_distance_m = delta_r2 / denom_s;
            let pierce = [
                receiver_ecef_m[0] + ray_distance_m * unit_ray[0],
                receiver_ecef_m[1] + ray_distance_m * unit_ray[1],
                receiver_ecef_m[2] + ray_distance_m * unit_ray[2],
            ];
            let rho_pp = libm::hypot(pierce[0], pierce[1]);
            let r_pp = libm::hypot(rho_pp, pierce[2]);
            if !r_pp.is_finite() || r_pp <= 0.0 {
                return Err(vtec_error(VtecEvaluationProblem::InvalidGeometry));
            }

            let pierce_latitude_rad = libm::atan2(pierce[2], rho_pp);
            let pierce_longitude_rad = if pierce[0] == 0.0 && pierce[1] == 0.0 {
                0.0
            } else {
                let py = if pierce[1] == 0.0 { 0.0 } else { pierce[1] };
                libm::atan2(py, pierce[0])
            };

            // Mean sun-fixed longitude phase shifted by 2 h to 14:00 local time
            // modulo 2*pi in [0, 2*pi) (IGS SSR Format Version 1.00 §4.5.1, p. 16).
            let raw_sun_lon = pierce_longitude_rad + sun_time_offset_rad;
            let mut sun_fixed_longitude_rad = raw_sun_lon.rem_euclid(TAU);
            if sun_fixed_longitude_rad >= TAU || sun_fixed_longitude_rad == 0.0 {
                sun_fixed_longitude_rad = 0.0;
            }

            // Unit-sphere latitude components (exact sin = +-1, cos = 0 at the poles).
            let sin_phi = pierce[2] / r_pp;
            let cos_phi = rho_pp / r_pp;

            let raw_vtec = evaluate_spherical_harmonics(
                layer,
                layer_index,
                sin_phi,
                cos_phi,
                sun_fixed_longitude_rad,
            )?;
            if !raw_vtec.is_finite() {
                return Err(physical_result_out_of_range("VTEC"));
            }
            // IGS SSR Format Version 1.00 §4.5.1, p. 16:
            // "Negative VTEC values must be ignored by the rover and shall be
            // replaced by 0.0."
            let vtec_tecu = if raw_vtec > 0.0 { raw_vtec } else { 0.0 };

            // IGS SSR Format Version 1.00 §4.5.1, p. 18:
            //   STEC_i = VTEC_i / sin(E + psi_PP) = VTEC_i * mapping_factor.
            let layer_stec_tecu = vtec_tecu * mapping_factor;
            if !layer_stec_tecu.is_finite() {
                return Err(physical_result_out_of_range("STEC"));
            }

            total_stec_tecu += layer_stec_tecu;
            if !total_stec_tecu.is_finite() {
                return Err(physical_result_out_of_range("STEC"));
            }

            layer_evals.push(SsrVtecLayerEvaluation {
                pierce_latitude_rad,
                pierce_longitude_rad,
                sun_fixed_longitude_rad,
                vtec_tecu,
                mapping_factor,
                stec_tecu: layer_stec_tecu,
            });
        }

        // 4. First-order dispersive delay and phase advance
        // (IGS SSR Format Version 1.00 §4.5.1, p. 18):
        //   delta_PseudoRange(f) =  (40.3 / f^2) * STEC * 10^16
        //   delta_PhaseRange(f)  = -(40.3 / f^2) * STEC * 10^16.
        let pseudorange_delay_m = ionospheric_delay_m(total_stec_tecu, frequency_hz)
            .ok_or_else(|| physical_result_out_of_range("pseudorange delay"))?;
        let phase_range_advance_m = -pseudorange_delay_m;

        Ok(SsrVtecEvaluation {
            layers: layer_evals,
            stec_tecu: total_stec_tecu,
            pseudorange_delay_m,
            phase_range_advance_m,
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

impl super::TrailingBits for SsrVtecMessage {
    fn trailing_bits_mut(&mut self) -> &mut Vec<bool> {
        &mut self.trailing_bits
    }
}

fn vtec_error(problem: VtecEvaluationProblem) -> Error {
    RtcmConversionError::VtecEvaluation(problem).into()
}

fn physical_result_out_of_range(field: &'static str) -> Error {
    vtec_error(VtecEvaluationProblem::PhysicalResultOutOfRange { field })
}

/// Error-free sum: `s + e == a + b` exactly in IEEE 754 binary64.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Error-free product: `p + e == a * b` exactly for `1e-100 <= |a|, |b| < 2^500`.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    if a.abs() < 1.0e-100 || b.abs() < 1.0e-100 {
        return (0.0, 0.0);
    }
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let ca = SPLIT * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLIT * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let p = a * b;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Error-free square: `p + e == a * a` exactly for `1e-100 <= |a| < 2^500`,
/// returning `(0.0, 0.0)` when `|a| < 1e-100` (whose square `< 1e-200` is
/// negligible relative to ionospheric shell radii `>= 6.37e6 m`).
#[inline]
fn two_square(a: f64) -> (f64, f64) {
    if a.abs() < 1.0e-100 {
        return (0.0, 0.0);
    }
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLIT * a;
    let hi = c - (c - a);
    let lo = a - hi;
    let p = a * a;
    let err = ((hi * hi - p) + 2.0 * hi * lo) + lo * lo;
    (p, err)
}

/// Squared Euclidean norm of a receiver vector near Earth as a double-double
/// `(hi, lo)` with error `< 30 * u^2 * ||v||^2`.
#[inline]
fn squared_norm_dd(v: [f64; 3]) -> (f64, f64) {
    let (x_hi, x_lo) = two_square(v[0]);
    let (y_hi, y_lo) = two_square(v[1]);
    let (z_hi, z_lo) = two_square(v[2]);
    let (s1, e1) = two_sum(x_hi, y_hi);
    let (s2, e2) = two_sum(s1, z_hi);
    let err = ((e1 + e2) + x_lo) + (y_lo + z_lo);
    two_sum(s2, err)
}

/// Overflow- and underflow-safe Euclidean norm of a finite 3-vector.
#[inline]
fn scaled_norm(v: [f64; 3]) -> f64 {
    let max_abs = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if max_abs == 0.0 {
        return 0.0;
    }
    if (1.0e-100..=1.0e100).contains(&max_abs) {
        return libm::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }
    let exp = libm::frexp(max_abs).1;
    let s0 = libm::ldexp(v[0], -exp);
    let s1 = libm::ldexp(v[1], -exp);
    let s2 = libm::ldexp(v[2], -exp);
    libm::ldexp(libm::sqrt(s0 * s0 + s1 * s1 + s2 * s2), exp)
}

/// Compute exact `R_I^2 - r_R^2 > 0` and its square root, refusing receivers
/// on or outside the shell. Uses compensated double-double arithmetic in
/// `[0.5, 1.5] * R_I` whenever `|R_I^2 - r_R^2| > 1e-10 * R_I^2` (error below
/// `1e-4` ULP, avoiding heap allocations for every ground receiver), and falls
/// back to exact `BigUint` arithmetic within `1e-10 * R_I^2` of the shell.
fn shell_clearance_squared(
    receiver_ecef_m: [f64; 3],
    rx_radius: f64,
    rx_sq_dd_cache: &mut Option<(f64, f64)>,
    rx_sq_cache: &mut Option<BigUint>,
    shell_radius_int: u64,
    layer_index: usize,
) -> Result<(f64, f64)> {
    let shell_radius_m = shell_radius_int as f64;
    if rx_radius < shell_radius_m * 0.5 {
        let delta_r2 = (shell_radius_m - rx_radius) * (shell_radius_m + rx_radius);
        return Ok((delta_r2, libm::sqrt(delta_r2)));
    }
    if rx_radius > shell_radius_m * 1.5 {
        return Err(vtec_error(VtecEvaluationProblem::ShellNotAboveReceiver {
            layer_index,
        }));
    }

    // `shell_radius_int <= 8_920_000 < 2^24`, so `shell_radius_int^2 < 2^47`
    // is exact in binary64.
    let shell_sq = (shell_radius_int * shell_radius_int) as f64;
    let (rx_sq_hi, rx_sq_lo) =
        *rx_sq_dd_cache.get_or_insert_with(|| squared_norm_dd(receiver_ecef_m));
    let (d_hi, d_lo1) = two_sum(shell_sq, -rx_sq_hi);
    let (delta_hi, delta_lo) = two_sum(d_hi, d_lo1 - rx_sq_lo);
    let margin = 1.0e-10 * shell_sq;
    if delta_hi > margin {
        let delta_r2 = delta_hi + delta_lo;
        return Ok((delta_r2, libm::sqrt(delta_r2)));
    }
    if delta_hi < -margin {
        return Err(vtec_error(VtecEvaluationProblem::ShellNotAboveReceiver {
            layer_index,
        }));
    }

    let rx_sq = if let Some(cached) = rx_sq_cache.as_ref() {
        cached
    } else {
        let computed = squared_norm(&receiver_ecef_m)
            .ok_or_else(|| vtec_error(VtecEvaluationProblem::NonFiniteCoordinates))?;
        rx_sq_cache.insert(computed)
    };
    let shell_sq =
        (BigUint::from(shell_radius_int) * BigUint::from(shell_radius_int)) << (2 * BINARY64_SHIFT);
    if *rx_sq >= shell_sq {
        return Err(vtec_error(VtecEvaluationProblem::ShellNotAboveReceiver {
            layer_index,
        }));
    }
    let diff_u = shell_sq - rx_sq;
    let diff = BigInt::from(diff_u.clone());
    let delta_r2 = round_binary64(&diff, 2 * BINARY64_SHIFT);
    let sqrt_delta_r2 = sqrt_ratio(&diff_u, &BigUint::from(1u8));
    if !delta_r2.is_finite()
        || delta_r2 <= 0.0
        || !sqrt_delta_r2.is_finite()
        || sqrt_delta_r2 <= 0.0
    {
        return Err(vtec_error(VtecEvaluationProblem::ShellNotAboveReceiver {
            layer_index,
        }));
    }
    Ok((delta_r2, sqrt_delta_r2))
}

/// Reception-frame unit line-of-sight vector together with `b = r_R . d_hat`
/// in meters and an upper bound on `|b_m - b_true|`.
struct ReceptionRay {
    unit_ray: [f64; 3],
    b_m: f64,
    b_abs_err_m: f64,
    from_fast_path: bool,
}

/// Rotate the satellite transmission ECEF position into the reception frame by
/// the Sagnac angle `alpha = (omega_E / c) * ||r_sat - r_rx||` around +Z
/// (IGS SSR Format Version 1.00 §4.5.1, p. 16; IS-GPS-200N speed of light and
/// Earth rotation rate), verify spherical-Earth horizon visibility
/// `r_rx . (r_sat_rx - r_rx) >= 0`, and return the unit ray direction and
/// radial projection `b = r_rx . d_hat`.
fn reception_unit_ray(
    receiver_ecef_m: [f64; 3],
    satellite_transmit_ecef_m: [f64; 3],
) -> Result<ReceptionRay> {
    let rx_max = receiver_ecef_m[0]
        .abs()
        .max(receiver_ecef_m[1].abs())
        .max(receiver_ecef_m[2].abs());
    let sat_max = satellite_transmit_ecef_m[0]
        .abs()
        .max(satellite_transmit_ecef_m[1].abs())
        .max(satellite_transmit_ecef_m[2].abs());
    if rx_max == 0.0 || sat_max == 0.0 || receiver_ecef_m == satellite_transmit_ecef_m {
        return Err(vtec_error(VtecEvaluationProblem::InvalidGeometry));
    }

    // Exact polar-axis horizon check: when x_R = y_R = 0, the Z-axis Sagnac
    // rotation leaves z_S unchanged, so r_R . d = z_R * (z_S - z_R) exactly.
    let on_polar_axis = receiver_ecef_m[0] == 0.0 && receiver_ecef_m[1] == 0.0;
    if on_polar_axis {
        let z_r = receiver_ecef_m[2];
        let z_s = satellite_transmit_ecef_m[2];
        let below = if z_r > 0.0 { z_s < z_r } else { z_s > z_r };
        if below {
            return Err(vtec_error(VtecEvaluationProblem::BelowHorizon));
        }
    }

    // Keep the binary64 fast path strictly inside well-scaled normal range so
    // neither vector, its norm, nor `r . d` can underflow or overflow.
    let common_max = rx_max.max(sat_max);
    let exp = libm::frexp(common_max).1;
    let well_scaled =
        (-500..=500).contains(&exp) && rx_max >= sat_max * 1.0e-50 && sat_max >= rx_max * 1.0e-50;

    if well_scaled {
        let inv_scale = libm::ldexp(1.0, -exp);
        let scale = libm::ldexp(1.0, exp);
        let r = [
            receiver_ecef_m[0] * inv_scale,
            receiver_ecef_m[1] * inv_scale,
            receiver_ecef_m[2] * inv_scale,
        ];
        let s = [
            satellite_transmit_ecef_m[0] * inv_scale,
            satellite_transmit_ecef_m[1] * inv_scale,
            satellite_transmit_ecef_m[2] * inv_scale,
        ];
        let tx_diff = [s[0] - r[0], s[1] - r[1], s[2] - r[2]];
        let tx_norm_scaled = scaled_norm(tx_diff);
        let tx_range_m = tx_norm_scaled * scale;
        let alpha = (OMEGA_E_DOT_RAD_S / C_M_S) * tx_range_m;

        // Restrict fast path to alpha < 0.25 rad (~1e12 m, > 6 AU) so the
        // absolute Sagnac phase error stays below 1 ULP of 1 radian.
        if tx_range_m.is_finite() && alpha.is_finite() && alpha < 0.25 {
            let sin_a = libm::sin(alpha);
            let sin_half = libm::sin(0.5 * alpha);
            let cos_m1 = -2.0 * sin_half * sin_half;
            let d = [
                tx_diff[0] + (s[0] * cos_m1 + s[1] * sin_a),
                tx_diff[1] + (-s[0] * sin_a + s[1] * cos_m1),
                tx_diff[2],
            ];
            let d_norm = scaled_norm(d);
            let r_norm = scaled_norm(r);
            let s_norm = scaled_norm(s);
            let scale_d = r_norm + s_norm;
            if d_norm > 0.05 * scale_d && tx_norm_scaled > 0.05 * scale_d {
                let unit_ray = [d[0] / d_norm, d[1] / d_norm, d[2] / d_norm];
                if on_polar_axis {
                    let b_m = (receiver_ecef_m[2] * unit_ray[2]).max(0.0);
                    return Ok(ReceptionRay {
                        unit_ray,
                        b_m,
                        b_abs_err_m: 4.0 * f64::EPSILON * b_m,
                        from_fast_path: true,
                    });
                }
                // Compensated dot product r . (R_3(alpha) * s - r) =
                // (r . s - r . r) + (r_x s_x + r_y s_y) * (cos(alpha) - 1)
                //                 + (r_x s_y - r_y s_x) * sin(alpha),
                // avoiding O(u * ||r|| * (||r|| + ||s||)) cancellation at low
                // elevation and low ionospheric shell heights.
                let (p0, e0) = two_prod(r[0], s[0]);
                let (p1, e1) = two_prod(r[1], s[1]);
                let (p2, e2) = two_prod(r[2], s[2]);
                let (q0, f0) = two_square(r[0]);
                let (q1, f1) = two_square(r[1]);
                let (q2, f2) = two_square(r[2]);
                let (s_hi, se1) = two_sum(p0, p1);
                let (s_hi, se2) = two_sum(s_hi, p2);
                let (s_hi, se3) = two_sum(s_hi, -q0);
                let (s_hi, se4) = two_sum(s_hi, -q1);
                let (s_hi, se5) = two_sum(s_hi, -q2);
                let a_coef = p0 + p1;
                let b_coef = r[0] * s[1] - r[1] * s[0];
                let rot_dot = a_coef * cos_m1 + b_coef * sin_a;
                let (dot_hi, se6) = two_sum(s_hi, rot_dot);
                let dot_lo = (((e0 + e1) + e2) - ((f0 + f1) + f2))
                    + (((se1 + se2) + se3) + ((se4 + se5) + se6));
                let dot = dot_hi + dot_lo;
                let margin = (1.0e-11 * (1.0 + alpha) * r_norm * scale_d).max(f64::MIN_POSITIVE);
                if dot > margin {
                    let b_m = ((dot / d_norm) * scale).max(0.0);
                    let rx_r = r_norm * scale;
                    let b_abs_err_m = 2.0
                        * f64::EPSILON
                        * (b_m * (1.0 + scale_d / d_norm)
                            + rx_r * (s_norm / d_norm) * (4.0 * alpha + 1.0e-12));
                    return Ok(ReceptionRay {
                        unit_ray,
                        b_m,
                        b_abs_err_m,
                        from_fast_path: true,
                    });
                }
                if dot < -margin {
                    return Err(vtec_error(VtecEvaluationProblem::BelowHorizon));
                }
            }
        }
    }

    // Certified high-precision fallback for near-horizon rays, tiny
    // separations, extreme/overflowing ranges, extreme scale ratios, and
    // subnormal coordinates.
    reception_unit_ray_exact(receiver_ecef_m, satellite_transmit_ecef_m, None)
}

/// Convert a finite 3-vector to exact `BigInt` coordinates sharing `min_shift`.
fn exact_pair_scaled(a: [f64; 3], b: [f64; 3]) -> Option<([BigInt; 3], [BigInt; 3], usize)> {
    let mut a_parts = [(0i64, 0usize); 3];
    let mut b_parts = [(0i64, 0usize); 3];
    let mut min_shift = usize::MAX;
    for i in 0..3 {
        let pa = binary64_integer(a[i])?;
        let pb = binary64_integer(b[i])?;
        a_parts[i] = pa;
        b_parts[i] = pb;
        if pa.0 != 0 {
            min_shift = min_shift.min(pa.1);
        }
        if pb.0 != 0 {
            min_shift = min_shift.min(pb.1);
        }
    }
    if min_shift == usize::MAX {
        return None;
    }
    let to_big = |parts: [(i64, usize); 3]| {
        [
            if parts[0].0 == 0 {
                BigInt::ZERO
            } else {
                BigInt::from(parts[0].0) << (parts[0].1 - min_shift)
            },
            if parts[1].0 == 0 {
                BigInt::ZERO
            } else {
                BigInt::from(parts[1].0) << (parts[1].1 - min_shift)
            },
            if parts[2].0 == 0 {
                BigInt::ZERO
            } else {
                BigInt::from(parts[2].0) << (parts[2].1 - min_shift)
            },
        ]
    };
    Some((to_big(a_parts), to_big(b_parts), min_shift))
}

/// Compute `floor(atan(1 / inv_x) * 2^prec)` with error `< 2` ULPs.
fn fixed_atan_inv(inv_x: u64, prec: usize) -> BigInt {
    let denom = BigInt::from(inv_x);
    let denom_sq = &denom * &denom;
    let mut term = (BigInt::from(1u8) << prec) / &denom;
    let mut sum = BigInt::ZERO;
    let mut k = 1u64;
    let mut add = true;
    while term != BigInt::ZERO {
        let contrib = &term / BigInt::from(k);
        if contrib == BigInt::ZERO {
            break;
        }
        if add {
            sum += contrib;
        } else {
            sum -= contrib;
        }
        term /= &denom_sq;
        k += 2;
        add = !add;
    }
    sum
}

/// Compute `floor(pi * 2^prec)` via Machin's identity
/// `pi / 4 = 4 * atan(1/5) - atan(1/239)`.
fn fixed_pi(prec: usize) -> BigInt {
    let guard = prec + 32;
    let quarter = (fixed_atan_inv(5, guard) << 2) - fixed_atan_inv(239, guard);
    (quarter << 2) >> 32
}

/// Evaluate `(sin(x), cos(x))` in fixed-point `2^prec` for `0 <= x <= pi/4`,
/// returning `(sin_fp, cos_fp, max_err_fp)`.
fn fixed_sincos_octant(x: &BigInt, prec: usize) -> (BigInt, BigInt, BigInt) {
    let guard = prec + 32;
    let xg: BigInt = x << 32usize;
    let x2 = (&xg * &xg) >> guard;
    let one = BigInt::from(1u8) << guard;

    // cos(x) = 1 - x^2/2! + x^4/4! - ...
    let mut cos_sum = one.clone();
    let mut term = one;
    let mut n = 0u64;
    loop {
        n += 2;
        term = (&term * &x2) >> guard;
        term /= BigInt::from((n - 1) * n);
        if term == BigInt::ZERO {
            break;
        }
        if (n / 2) % 2 == 1 {
            cos_sum -= &term;
        } else {
            cos_sum += &term;
        }
    }

    // sin(x) = x - x^3/3! + x^5/5! - ...
    let mut sin_sum = xg.clone();
    let mut term = xg;
    let mut n = 1u64;
    loop {
        n += 2;
        term = (&term * &x2) >> guard;
        term /= BigInt::from((n - 1) * n);
        if term == BigInt::ZERO {
            break;
        }
        if (n / 2) % 2 == 1 {
            sin_sum -= &term;
        } else {
            sin_sum += &term;
        }
    }

    // Conservative bound covering input truncation + Taylor tail + shift rounding.
    (sin_sum >> 32, cos_sum >> 32, BigInt::from(16u8))
}

/// Evaluate `(sin(theta), cos(theta), max_err)` in fixed-point `2^prec` for
/// `0 <= theta < 2*pi` given `theta` and `pi_fp` at scale `2^prec`.
fn fixed_sincos_full(theta: &BigInt, pi_fp: &BigInt, prec: usize) -> (BigInt, BigInt, BigInt) {
    let quarter_pi = pi_fp >> 2;
    let half_pi = pi_fp >> 1;
    let three_quarter_pi = &half_pi + &quarter_pi;
    let five_quarter_pi = pi_fp + &quarter_pi;
    let three_half_pi = pi_fp + &half_pi;
    let seven_quarter_pi = &three_half_pi + &quarter_pi;
    let two_pi = pi_fp << 1;

    if theta <= &quarter_pi {
        fixed_sincos_octant(theta, prec)
    } else if theta <= &half_pi {
        let r = &half_pi - theta;
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (c, s, e)
    } else if theta <= &three_quarter_pi {
        let r = theta - &half_pi;
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (c, -s, e)
    } else if theta <= pi_fp {
        let r = pi_fp - theta;
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (s, -c, e)
    } else if theta <= &five_quarter_pi {
        let r = theta - pi_fp;
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (-s, -c, e)
    } else if theta <= &three_half_pi {
        let r = &three_half_pi - theta;
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (-c, -s, e)
    } else if theta <= &seven_quarter_pi {
        let r = theta - &three_half_pi;
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (-c, s, e)
    } else {
        let r = if &two_pi > theta {
            &two_pi - theta
        } else {
            BigInt::ZERO
        };
        let (s, c, e) = fixed_sincos_octant(&r, prec);
        (-s, c, e)
    }
}

/// Normalize a nonzero `BigInt` 3-vector to a unit `[f64; 3]` without overflow,
/// underflow, or cancellation.
fn normalize_bigint_vec3(v: &[BigInt; 3]) -> Option<[f64; 3]> {
    let max_bits = v
        .iter()
        .map(|c| c.magnitude().bits() as usize)
        .max()
        .unwrap_or(0);
    if max_bits == 0 {
        return None;
    }
    let shift = max_bits.saturating_sub(60);
    let mut f = [0.0_f64; 3];
    for i in 0..3 {
        f[i] = round_binary64(&v[i], shift);
    }
    let n = libm::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if !n.is_finite() || n == 0.0 {
        return None;
    }
    Some([f[0] / n, f[1] / n, f[2] / n])
}

/// Compute `(num / sqrt(den_sq)) * 2^exp2` in binary64 without overflow,
/// underflow, or cancellation (for nonzero `den_sq`).
fn ratio_to_f64_scaled(num: &BigUint, den_sq: &BigUint, exp2: i32) -> f64 {
    if *num == BigUint::ZERO {
        return 0.0;
    }
    let nb = num.bits() as i32;
    let sn = nb - 60;
    let num_s: u128 = if sn >= 0 {
        (num >> (sn as usize)).to_u128().unwrap_or(0)
    } else {
        (num << ((-sn) as usize)).to_u128().unwrap_or(0)
    };
    let db = den_sq.bits() as i32;
    let sd = (db / 2) - 60;
    let den_s: u128 = if sd >= 0 {
        (den_sq >> (2 * sd as usize)).sqrt().to_u128().unwrap_or(1)
    } else {
        (den_sq << (2 * (-sd) as usize))
            .sqrt()
            .to_u128()
            .unwrap_or(1)
    };
    let scaled_num = num_s << 60;
    let q = scaled_num / den_s;
    let r = scaled_num % den_s;
    let q_rounded = if (r << 1) >= den_s { q + 1 } else { q };
    libm::ldexp(q_rounded as f64, exp2 + sn - sd - 60)
}

/// Exact certified Sagnac rotation, horizon classification, unit ray, and
/// radial projection `b = r_R . d_hat`. When `target_b_m` is `Some(target)`,
/// precision is doubled until `b`'s uncertainty is well below 1 ULP of
/// `max(b, target)`.
fn reception_unit_ray_exact(
    receiver_ecef_m: [f64; 3],
    satellite_transmit_ecef_m: [f64; 3],
    target_b_m: Option<f64>,
) -> Result<ReceptionRay> {
    let (rx, sat, min_shift) = exact_pair_scaled(receiver_ecef_m, satellite_transmit_ecef_m)
        .ok_or_else(|| vtec_error(VtecEvaluationProblem::InvalidGeometry))?;
    let exp_b = (min_shift as i32) - (BINARY64_SHIFT as i32);

    let dx = &sat[0] - &rx[0];
    let dy = &sat[1] - &rx[1];
    let dz = &sat[2] - &rx[2];
    let rho2 = (dx.magnitude() * dx.magnitude())
        + (dy.magnitude() * dy.magnitude())
        + (dz.magnitude() * dz.magnitude());
    if rho2 == BigUint::ZERO {
        return Err(vtec_error(VtecEvaluationProblem::InvalidGeometry));
    }

    // Exact coefficients of r_R . (R_3(alpha) r_S - r_R) = A cos(alpha) + B sin(alpha) + C.
    let a_coef = &rx[0] * &sat[0] + &rx[1] * &sat[1];
    let b_coef = &rx[0] * &sat[1] - &rx[1] * &sat[0];
    let rx_sq = &rx[0] * &rx[0] + &rx[1] * &rx[1] + &rx[2] * &rx[2];
    let c_coef = &rx[2] * &sat[2] - &rx_sq;

    let ab_zero = a_coef == BigInt::ZERO && b_coef == BigInt::ZERO;
    if ab_zero {
        if c_coef.sign() == Sign::Minus {
            return Err(vtec_error(VtecEvaluationProblem::BelowHorizon));
        }
        // Satellite is on the polar axis (or receiver is on the polar axis).
        // If satellite is on the polar axis, rotation does not move it.
        if sat[0] == BigInt::ZERO && sat[1] == BigInt::ZERO {
            let d = [dx, dy, dz];
            let unit_ray = normalize_bigint_vec3(&d)
                .ok_or_else(|| vtec_error(VtecEvaluationProblem::InvalidGeometry))?;
            let b_m = ratio_to_f64_scaled(c_coef.magnitude(), &rho2, exp_b);
            return Ok(ReceptionRay {
                unit_ray,
                b_m,
                b_abs_err_m: 0.0,
                from_fast_path: false,
            });
        }
    }

    let (w_m, w_s) = binary64_integer(OMEGA_E_DOT_RAD_S)
        .ok_or_else(|| vtec_error(VtecEvaluationProblem::InvalidGeometry))?;
    let w_mag = BigUint::from(w_m.unsigned_abs());
    let c_mag = BigUint::from(SPEED_OF_LIGHT_INT_M_S);
    let w2_rho2 = &w_mag * &w_mag * &rho2;

    // Exponent of alpha = sqrt(w2_rho2) / c_mag * 2^(exp_alpha):
    // each coordinate has unit 2^(min_shift - 1074), omega_E has unit 2^(w_s - 1074).
    let exp_alpha: i64 = (min_shift as i64) + (w_s as i64) - 2 * (BINARY64_SHIFT as i64);
    let approx_alpha_bits = (w2_rho2.bits() as i64 / 2 + 1) + exp_alpha - (c_mag.bits() as i64) + 2;
    let int_bits = approx_alpha_bits.max(0) as usize;

    let ab_abs = BigInt::from(a_coef.magnitude() + b_coef.magnitude());

    // When alpha < 1/4 < pi/4, no 2*pi reduction is required and starting at
    // `(-approx_alpha_bits) + 128` resolves tiny Sagnac angles in one pass.
    let small_alpha = approx_alpha_bits <= -2;
    let initial_prec = if small_alpha {
        128usize.max((-approx_alpha_bits) as usize + 128)
    } else {
        128usize
    };
    let max_prec = initial_prec.saturating_mul(16).max(4096);

    let mut prec = initial_prec;
    while prec <= max_prec {
        let (sin_fp, cos_fp, total_trig_err) = if small_alpha {
            let total_shift = exp_alpha + (prec as i64);
            let alpha_fp_u = if total_shift >= 0 {
                (&w2_rho2 << (2 * total_shift as usize)).sqrt() / &c_mag
            } else {
                w2_rho2.sqrt() / (&c_mag << ((-total_shift) as usize))
            };
            let alpha_fp = BigInt::from(alpha_fp_u);
            let (s, c, trig_err) = fixed_sincos_octant(&alpha_fp, prec);
            (s, c, trig_err + BigInt::from(2u8))
        } else {
            let hi_prec = int_bits + prec + 32;
            let pi_hi = fixed_pi(hi_prec);
            let two_pi_hi = &pi_hi << 1;

            // Compute alpha_hi = floor(alpha * 2^hi_prec) with error <= 2.
            let total_shift = exp_alpha + (hi_prec as i64);
            let alpha_hi_u = if total_shift >= 0 {
                let shifted = &w2_rho2 << (2 * total_shift as usize);
                shifted.sqrt() / &c_mag
            } else {
                let neg = (-total_shift) as usize;
                let root = w2_rho2.sqrt();
                root / (&c_mag << neg)
            };
            let alpha_hi = BigInt::from(alpha_hi_u);

            let turns = &alpha_hi / &two_pi_hi;
            let rem_hi = &alpha_hi - &turns * &two_pi_hi;

            // Error in rem_hi is at most 2 + 4 * turns; shift down to `prec`.
            let down = hi_prec - prec;
            let theta = &rem_hi >> down;
            let pi_p = &pi_hi >> down;
            let theta_err =
                ((BigInt::from(4u8) * &turns + BigInt::from(4u8)) >> down) + BigInt::from(4u8);

            let (s, c, trig_err) = fixed_sincos_full(&theta, &pi_p, prec);
            (s, c, trig_err + theta_err)
        };

        let (dot_mid, dot_err) = if ab_zero {
            (&c_coef << prec, BigInt::ZERO)
        } else {
            let mid = &a_coef * &cos_fp + &b_coef * &sin_fp + (&c_coef << prec);
            let err = &ab_abs * &total_trig_err;
            if &mid + &err < BigInt::ZERO {
                return Err(vtec_error(VtecEvaluationProblem::BelowHorizon));
            }
            if &mid - &err < BigInt::ZERO {
                prec *= 2;
                continue;
            }
            (mid, err)
        };

        // Certified on or above horizon; compute reception-frame displacement.
        let d_rx = [
            &sat[0] * &cos_fp + &sat[1] * &sin_fp - (&rx[0] << prec),
            -&sat[0] * &sin_fp + &sat[1] * &cos_fp - (&rx[1] << prec),
            (&sat[2] - &rx[2]) << prec,
        ];
        // Ensure d_rx magnitude clearly exceeds the trig truncation error
        // (and check coincidence: ||d_rx|| == 0).
        let sat_xy = BigInt::from(sat[0].magnitude() + sat[1].magnitude());
        let d_err = &sat_xy * &total_trig_err;
        let d_max = d_rx
            .iter()
            .map(|c| BigInt::from(c.magnitude().clone()))
            .max()
            .unwrap_or(BigInt::ZERO);
        if d_max <= (&d_err << 60) {
            prec *= 2;
            continue;
        }
        let d_rx_sq = (d_rx[0].magnitude() * d_rx[0].magnitude())
            + (d_rx[1].magnitude() * d_rx[1].magnitude())
            + (d_rx[2].magnitude() * d_rx[2].magnitude());
        if d_rx_sq == BigUint::ZERO {
            return Err(vtec_error(VtecEvaluationProblem::InvalidGeometry));
        }
        let b_m = if dot_mid.sign() == Sign::Plus {
            ratio_to_f64_scaled(dot_mid.magnitude(), &d_rx_sq, exp_b)
        } else {
            0.0
        };
        let b_err_from_dot = ratio_to_f64_scaled(dot_err.magnitude(), &d_rx_sq, exp_b);
        let b_err_from_d = b_m * ratio_to_f64_scaled(d_err.magnitude(), &d_rx_sq, 0);
        let b_abs_err_m = b_err_from_dot + b_err_from_d;
        if let Some(target) = target_b_m {
            if b_err_from_dot > 0.125 * f64::EPSILON * b_m.max(target) {
                prec *= 2;
                continue;
            }
        }
        let unit_ray = normalize_bigint_vec3(&d_rx)
            .ok_or_else(|| vtec_error(VtecEvaluationProblem::InvalidGeometry))?;
        return Ok(ReceptionRay {
            unit_ray,
            b_m,
            b_abs_err_m,
            from_fast_path: false,
        });
    }

    Err(vtec_error(VtecEvaluationProblem::InvalidGeometry))
}

/// Exact IEEE 754 nearest-even square root for positive normal binary64 values,
/// used to populate compile-time Legendre recursion factor tables.
const fn const_sqrt_normal(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut mant = ((bits & ((1u64 << 52) - 1)) | (1u64 << 52)) as u128;
    if (exp & 1) != 0 {
        mant <<= 1;
        exp -= 1;
    }
    // Scale mantissa by 2^54 so `sqrt(n)` has 54 bits (53 significand + 1 round bit).
    let n = mant << 54;
    let mut root: u128 = 0;
    let mut bit: u128 = 1u128 << 106;
    while bit > n {
        bit >>= 2;
    }
    let mut rem = n;
    while bit != 0 {
        let trial = root + bit;
        if rem >= trial {
            rem -= trial;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    // `root` is floor(sqrt(n)) with 54 bits; round to 53-bit nearest-even.
    let round_bit = (root & 1) != 0;
    let sticky = rem != 0;
    let mut sig = (root >> 1) as u64;
    if round_bit && (sticky || (sig & 1) != 0) {
        sig += 1;
    }
    let mut biased_exp = ((exp >> 1) + 1023) as u64;
    if sig == (1u64 << 53) {
        sig >>= 1;
        biased_exp += 1;
    }
    f64::from_bits((biased_exp << 52) | (sig & ((1u64 << 52) - 1)))
}

struct LegendreTables {
    sectoral: [f64; 17],
    subdiag: [f64; 17],
    a: [[f64; 17]; 17],
    b: [[f64; 17]; 17],
}

const LEGENDRE_TABLES: LegendreTables = {
    let mut sectoral = [0.0_f64; 17];
    let mut subdiag = [0.0_f64; 17];
    let mut a = [[0.0_f64; 17]; 17];
    let mut b = [[0.0_f64; 17]; 17];

    sectoral[0] = 1.0;
    sectoral[1] = const_sqrt_normal(3.0);
    let mut m = 2usize;
    while m <= 16 {
        let fm = m as f64;
        sectoral[m] = const_sqrt_normal((2.0 * fm + 1.0) / (2.0 * fm));
        m += 1;
    }

    let mut m = 0usize;
    while m <= 15 {
        let fm = m as f64;
        subdiag[m] = const_sqrt_normal(2.0 * fm + 3.0);
        let mut n = m + 2;
        while n <= 16 {
            let fn_ = n as f64;
            let denom = (fn_ - fm) * (fn_ + fm);
            a[m][n] = const_sqrt_normal(((2.0 * fn_ - 1.0) * (2.0 * fn_ + 1.0)) / denom);
            b[m][n] = const_sqrt_normal(
                ((2.0 * fn_ + 1.0) * (fn_ + fm - 1.0) * (fn_ - fm - 1.0))
                    / (denom * (2.0 * fn_ - 3.0)),
            );
            n += 1;
        }
        m += 1;
    }

    LegendreTables {
        sectoral,
        subdiag,
        a,
        b,
    }
};

/// Evaluate the single-layer spherical-harmonic VTEC sum in TECU
/// (IGS SSR Format Version 1.00 §4.5.1, p. 16; RTCM 10403.3 Message 1264).
///
/// Uses fully normalized real associated Legendre functions `P̄_nm(sin φ)`
/// without Condon–Shortley phase, evaluated by forward column recursion over
/// degree `n` for each order `m` (Heiskanen & Moritz, *Physical Geodesy*,
/// 1967; Holmes & Featherstone, *Journal of Geodesy*, 2002, standard
/// forward-column recursion).
fn evaluate_spherical_harmonics(
    layer: &SsrVtecLayer,
    layer_index: usize,
    sin_phi: f64,
    cos_phi: f64,
    sun_fixed_lon_rad: f64,
) -> Result<f64> {
    let degree = usize::from(layer.degree);
    let order = usize::from(layer.order);

    let (cosine_expected, sine_expected) =
        SsrVtecLayer::coefficient_counts(layer.degree, layer.order);
    if layer.cosine.len() < cosine_expected {
        return Err(vtec_error(VtecEvaluationProblem::MissingCoefficient {
            layer_index,
            field: "cosine",
            index: layer.cosine.len(),
        }));
    }
    if layer.sine.len() < sine_expected {
        return Err(vtec_error(VtecEvaluationProblem::MissingCoefficient {
            layer_index,
            field: "sine",
            index: layer.sine.len(),
        }));
    }

    let mut total = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut cos_idx = 0usize;
    let mut sin_idx = 0usize;

    // Sectoral seed P̄_{m,m}(sin φ):
    //   P̄_{0,0} = 1
    //   P̄_{1,1} = sqrt(3) * cos(φ)
    //   P̄_{m,m} = cos(φ) * sqrt((2m + 1) / (2m)) * P̄_{m-1,m-1}   (m >= 2).
    let mut p_mm = 1.0_f64;

    let (sin_1, cos_1) = if order >= 1 {
        (libm::sin(sun_fixed_lon_rad), libm::cos(sun_fixed_lon_rad))
    } else {
        (0.0, 1.0)
    };
    let mut sin_ml = 0.0_f64;
    let mut cos_ml = 1.0_f64;

    let cosine = &layer.cosine[..cosine_expected];
    let sine = &layer.sine[..sine_expected];

    for m in 0..=order {
        if m == 1 {
            p_mm = LEGENDRE_TABLES.sectoral[1] * cos_phi;
            sin_ml = sin_1;
            cos_ml = cos_1;
        } else if m >= 2 {
            p_mm *= cos_phi * LEGENDRE_TABLES.sectoral[m];
            let next_sin = sin_ml * cos_1 + cos_ml * sin_1;
            let next_cos = cos_ml * cos_1 - sin_ml * sin_1;
            sin_ml = next_sin;
            cos_ml = next_cos;
        }

        let a_row = &LEGENDRE_TABLES.a[m];
        let b_row = &LEGENDRE_TABLES.b[m];
        let mut p_prev2 = 0.0_f64;
        let mut p_prev1 = p_mm;

        let col_len = degree + 1 - m;
        let cos_col = &cosine[cos_idx..cos_idx + col_len];
        cos_idx += col_len;

        if m == 0 {
            for (offset, &raw_c) in cos_col.iter().enumerate() {
                let n = offset;
                let p_nm = if n == 0 {
                    p_mm
                } else if n == 1 {
                    sin_phi * LEGENDRE_TABLES.subdiag[0] * p_mm
                } else {
                    a_row[n] * sin_phi * p_prev1 - b_row[n] * p_prev2
                };

                let term = f64::from(raw_c) * p_nm;
                let (next, err) = two_sum(total, term);
                comp += err;
                total = next;

                if n > 0 {
                    p_prev2 = p_prev1;
                    p_prev1 = p_nm;
                }
            }
        } else {
            let sin_col = &sine[sin_idx..sin_idx + col_len];
            sin_idx += col_len;
            for (offset, (&raw_c, &raw_s)) in cos_col.iter().zip(sin_col.iter()).enumerate() {
                let n = m + offset;
                let p_nm = if offset == 0 {
                    p_mm
                } else if offset == 1 {
                    sin_phi * LEGENDRE_TABLES.subdiag[m] * p_mm
                } else {
                    a_row[n] * sin_phi * p_prev1 - b_row[n] * p_prev2
                };

                let term = (f64::from(raw_c) * cos_ml + f64::from(raw_s) * sin_ml) * p_nm;
                let (next, err) = two_sum(total, term);
                comp += err;
                total = next;

                if offset > 0 {
                    p_prev2 = p_prev1;
                    p_prev1 = p_nm;
                }
            }
        }
    }

    Ok((total + comp) * VTEC_COEFFICIENT_SCALE_TECU)
}

/// Convert total slant TEC (TECU) at carrier frequency `frequency_hz` (Hz) into
/// first-order ionospheric pseudorange delay in meters:
/// `(40.3 / f^2) * STEC * 10^16` (IGS SSR Format Version 1.00 §4.5.1, p. 18).
///
/// Falls back to exact rational rounding when intermediate products or squares
/// leave the normal binary64 range, returning `None` only when the rounded
/// result overflows binary64.
fn ionospheric_delay_m(stec_tecu: f64, frequency_hz: f64) -> Option<f64> {
    if !stec_tecu.is_finite() || stec_tecu < 0.0 || !frequency_hz.is_finite() || frequency_hz <= 0.0
    {
        return None;
    }
    if stec_tecu == 0.0 {
        return Some(0.0);
    }

    let num = VTEC_IONO_DISPERSION_CONSTANT * stec_tecu;
    let den = frequency_hz * frequency_hz;
    if num.is_normal() && den.is_normal() {
        let delay = num / den;
        if delay.is_normal() {
            return Some(delay);
        }
    }

    // Exact IEEE 754 nearest-even evaluation of (k * stec) / f^2.
    let (k_m, k_s) = binary64_integer(VTEC_IONO_DISPERSION_CONSTANT)?;
    let (s_m, s_s) = binary64_integer(stec_tecu)?;
    let (f_m, f_s) = binary64_integer(frequency_hz)?;
    let num_u = BigUint::from(k_m.unsigned_abs()) * BigUint::from(s_m.unsigned_abs());
    let den_u = BigUint::from(f_m.unsigned_abs()) * BigUint::from(f_m.unsigned_abs());
    if den_u == BigUint::ZERO {
        return None;
    }
    let exp2: i32 = (k_s as i32 + s_s as i32) - 2 * (f_s as i32);

    // Exact k = floor(log2(num_u / den_u)).
    let nb = num_u.bits() as i32;
    let db = den_u.bits() as i32;
    let mut k = nb - db;
    let less = if k >= 0 {
        num_u < (&den_u << (k as usize))
    } else {
        (&num_u << ((-k) as usize)) < den_u
    };
    if less {
        k -= 1;
    }

    let e = exp2 + k;
    if e > 1023 {
        return None;
    }
    if e < -1075 {
        return Some(0.0);
    }

    let unit_exp = (e - 52).max(-1074);
    let scale_shift = exp2 - unit_exp;
    let (scaled_num, scaled_den) = if scale_shift >= 0 {
        (&num_u << (scale_shift as usize), den_u)
    } else {
        (num_u, &den_u << ((-scale_shift) as usize))
    };

    let mut q = &scaled_num / &scaled_den;
    let r = &scaled_num % &scaled_den;
    let twice_r = r << 1;
    if twice_r > scaled_den || (twice_r == scaled_den && q.bit(0)) {
        q += 1u8;
    }

    let q_u64 = q.to_u64()?;
    let rounded = libm::ldexp(q_u64 as f64, unit_exp);
    rounded.is_finite().then_some(rounded)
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
    fn vtec_extreme_scale_ratio_horizon_and_high_alpha_accuracy() {
        let model = constant_model(vec![100, 0, 0]);

        // Receiver much smaller than satellite (rx_max / sat_max < 1e-154):
        // squaring scaled receiver coordinates would underflow r_norm to 0.0
        // and disable the horizon fallback.
        assert_eq!(
            vtec_problem(model.evaluate(
                [1.0e-160, 0.0, 0.0],
                [-6_512_305_631_359.782, -7_588_799_336_111.06, 0.0],
                50_400.0,
                1.0e9,
            )),
            VtecEvaluationProblem::BelowHorizon
        );
        // Strictly above-horizon ray at the same extreme scale ratio succeeds.
        let small_rx_ok = model
            .evaluate(
                [1.0e-160, 0.0, 0.0],
                [6_512_305_631_359.782, 7_588_799_336_111.06, 0.0],
                50_400.0,
                1.0e9,
            )
            .expect("above-horizon tiny receiver");
        assert!(small_rx_ok.layers[0].mapping_factor.is_finite());

        // Large Sagnac rotation angle (alpha ~ 9.5e5 rad): binary64 alpha
        // rounding exceeds 1e-10 rad and must not classify a below-horizon ray
        // as visible or corrupt direction accuracy.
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

        let hi_alpha = model
            .evaluate(
                [VTEC_EARTH_RADIUS_M, 0.0, 0.0],
                [3.7e18, 0.0, 0.0],
                50_400.0,
                1.0e9,
            )
            .expect("above-horizon high-alpha ray");
        let exp_mf = 1.871_117_800_261_856_e0_f64;
        let exp_lon = 1.242_284_302_753_475_1e-1_f64;
        assert!(
            (hi_alpha.layers[0].mapping_factor - exp_mf).abs() <= 1.0e-14 * exp_mf,
            "mapping_factor={:.17e} vs {exp_mf:.17e}",
            hi_alpha.layers[0].mapping_factor
        );
        assert!(
            (hi_alpha.layers[0].pierce_longitude_rad - exp_lon).abs() <= 1.0e-14,
            "lon={:.17e} vs {exp_lon:.17e}",
            hi_alpha.layers[0].pierce_longitude_rad
        );
    }

    #[test]
    fn vtec_near_shell_clearance_and_horizon_dot_cancellation() {
        let model = constant_model(vec![100, 0, 0]);

        // r_R = R_I * (1 - 2e-12): outside a tight 1e-12 window, naive
        // (R_I - r_R) * (R_I + r_R) cancels ~39 bits.
        let near_shell = model
            .evaluate(
                [3_937_528.835_865_373; 3],
                [
                    -6_062_471.164_134_627,
                    13_937_528.835_865_373,
                    3_937_528.835_865_373,
                ],
                50_400.0,
                1.0e9,
            )
            .expect("near-shell clearance at 1 - 2e-12");
        let exp_mf = 2.900_241_984_631_887_e5_f64;
        assert!(
            (near_shell.layers[0].mapping_factor - exp_mf).abs() <= 1.0e-14 * exp_mf,
            "mapping_factor={:.17e} vs {exp_mf:.17e}",
            near_shell.layers[0].mapping_factor
        );

        // Valid layer.height = 0 (R_I = 6_370_000 m) with a sea-level WGS-84
        // receiver at 38.798 deg N (r_R slightly below 6_370_000 m).
        let mut h0 = model.clone();
        h0.layers[0].height = 0;
        let sea_h0 = h0
            .evaluate(
                [4_977_408.933_982_137, 0.0, 3_974_864.887_394_978],
                [4_977_408.933_982_137, 20_000_000.0, 3_974_864.887_394_978],
                50_400.0,
                1.0e9,
            )
            .expect("sea-level WGS-84 receiver with height=0 layer");
        let exp_h0_mf = 1.214_836_924_951_8e2_f64;
        assert!(
            (sea_h0.layers[0].mapping_factor - exp_h0_mf).abs() <= 1.0e-14 * exp_h0_mf,
            "h0 mapping_factor={:.17e} vs {exp_h0_mf:.17e}",
            sea_h0.layers[0].mapping_factor
        );

        // Near-shell (sqrt_delta_r2 ~ 1.028e-9 m) and near-horizon (b ~ 2.763e-10 m):
        // binary64 dot product rx . u would lose all significant digits in b.
        let near_both = model
            .evaluate(
                [
                    4_822_468.247_692_254,
                    4_822_468.247_692_253,
                    0.063_666_767_835_895_93,
                ],
                [
                    -5_177_600.551_040_063,
                    14_822_468.247_692_253,
                    0.063_666_767_835_895_93,
                ],
                50_400.0,
                1.0e9,
            )
            .expect("near-shell and near-horizon exact b");
        let exp_both_mf = 6.406_885_406_974_755e15_f64;
        assert!(
            (near_both.layers[0].mapping_factor - exp_both_mf).abs() <= 1.0e-14 * exp_both_mf,
            "near_both mapping_factor={:.17e} vs {exp_both_mf:.17e}",
            near_both.layers[0].mapping_factor
        );
    }

    #[test]
    fn extreme_frequencies_ranges_and_subnormal_coordinates() {
        let model = constant_model(vec![100, 0, 0]);
        let rx = [0.0, 0.0, VTEC_EARTH_RADIUS_M];
        let sat = [0.0, 0.0, 26_000_000.0];

        // f = 1e160 Hz: f^2 overflows f64, but 40.3e16 * 0.5 / 1e320 = 2.015e-303 is normal.
        let hi_f = model
            .evaluate(rx, sat, 50_400.0, 1.0e160)
            .expect("avoid intermediate f^2 overflow");
        let expected_hi = 2.015e-303_f64;
        assert!((hi_f.pseudorange_delay_m - expected_hi).abs() <= 2.0 * expected_hi * f64::EPSILON);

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

    #[test]
    fn normalized_legendre_satisfies_addition_theorem_and_pole_limits() {
        // For every degree n = 0..=16 and every latitude phi, the 4*pi-normalized
        // associated Legendre functions satisfy sum_{m=0}^n Pbar_nm(sin phi)^2 = 2n + 1,
        // Pbar_{n,0}(1) = sqrt(2n + 1), Pbar_{n,0}(-1) = (-1)^n sqrt(2n + 1),
        // and Pbar_{n,m}(+-1) = 0 for m >= 1.
        for &lat_deg in &[-90.0_f64, -89.9, -60.0, -23.5, 0.0, 37.2, 85.0, 89.99, 90.0] {
            let lat = lat_deg.to_radians();
            let (sin_phi, cos_phi) = if lat_deg == 90.0 {
                (1.0, 0.0)
            } else if lat_deg == -90.0 {
                (-1.0, 0.0)
            } else {
                (libm::sin(lat), libm::cos(lat))
            };

            let mut p_table = [[0.0_f64; 17]; 17];
            for n_target in 0..=16usize {
                for m_target in 0..=n_target {
                    let deg = n_target.max(1) as u8;
                    let ord = deg;
                    let (nc, ns) = SsrVtecLayer::coefficient_counts(deg, ord);
                    let mut cosine = vec![0i16; nc];
                    let sine = vec![0i16; ns];
                    // Wire order: m = 0..=ord, n = m..=deg.
                    let mut idx = 0usize;
                    for m in 0..=usize::from(ord) {
                        for n in m..=usize::from(deg) {
                            if n == n_target && m == m_target {
                                cosine[idx] = 200; // 200 * 0.005 = 1.0 TECU
                            }
                            idx += 1;
                        }
                    }
                    let layer = SsrVtecLayer {
                        height: 45,
                        degree: deg,
                        order: ord,
                        cosine,
                        sine,
                    };
                    // At sun_fixed_lon = 0, cos(m * 0) = 1 and sin(m * 0) = 0,
                    // so the harmonic sum equals Pbar_{n_target, m_target}.
                    let val = evaluate_spherical_harmonics(&layer, 0, sin_phi, cos_phi, 0.0)
                        .expect("harmonic evaluation");
                    p_table[n_target][m_target] = val;
                }
            }

            for (n, row) in p_table.iter().enumerate() {
                let sum_sq: f64 = row[..=n].iter().map(|p| p * p).sum();
                let expected = (2 * n + 1) as f64;
                assert!(
                    (sum_sq - expected).abs() <= 1.0e-12 * expected,
                    "lat={lat_deg} n={n}: sum_sq={sum_sq} vs {expected}"
                );
                if lat_deg == 90.0 {
                    assert!(
                        (row[0] - libm::sqrt(expected)).abs() <= 1.0e-14 * libm::sqrt(expected)
                    );
                    for &p_nm in &row[1..=n] {
                        assert_eq!(p_nm, 0.0);
                    }
                } else if lat_deg == -90.0 {
                    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                    assert!(
                        (row[0] - sign * libm::sqrt(expected)).abs()
                            <= 1.0e-14 * libm::sqrt(expected)
                    );
                    for &p_nm in &row[1..=n] {
                        assert_eq!(p_nm, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn legendre_tables_match_libm_sqrt_bit_for_bit() {
        assert_eq!(LEGENDRE_TABLES.sectoral[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            LEGENDRE_TABLES.sectoral[1].to_bits(),
            libm::sqrt(3.0).to_bits()
        );
        for m in 2..=16usize {
            let fm = m as f64;
            let expected = libm::sqrt((2.0 * fm + 1.0) / (2.0 * fm));
            assert_eq!(
                LEGENDRE_TABLES.sectoral[m].to_bits(),
                expected.to_bits(),
                "sectoral[{m}]"
            );
        }
        for m in 0..=15usize {
            let fm = m as f64;
            let expected_sub = libm::sqrt(2.0 * fm + 3.0);
            assert_eq!(
                LEGENDRE_TABLES.subdiag[m].to_bits(),
                expected_sub.to_bits(),
                "subdiag[{m}]"
            );
            for n in (m + 2)..=16usize {
                let fn_ = n as f64;
                let denom = (fn_ - fm) * (fn_ + fm);
                let expected_a = libm::sqrt(((2.0 * fn_ - 1.0) * (2.0 * fn_ + 1.0)) / denom);
                let expected_b = libm::sqrt(
                    ((2.0 * fn_ + 1.0) * (fn_ + fm - 1.0) * (fn_ - fm - 1.0))
                        / (denom * (2.0 * fn_ - 3.0)),
                );
                assert_eq!(
                    LEGENDRE_TABLES.a[m][n].to_bits(),
                    expected_a.to_bits(),
                    "a[{m}][{n}]"
                );
                assert_eq!(
                    LEGENDRE_TABLES.b[m][n].to_bits(),
                    expected_b.to_bits(),
                    "b[{m}][{n}]"
                );
            }
        }
    }

    #[test]
    fn shell_clearance_fast_path_matches_exact_integer_clearance() {
        let receivers = [
            [4_375_296.123, 581_234.456, 4_603_123.789],
            [6_378_137.0, 0.0, 0.0],
            [0.0, 0.0, 6_356_752.314_245],
            [4_977_408.933_982_137, 0.0, 3_974_864.887_394_978],
        ];
        for rx in receivers {
            let r = scaled_norm(rx);
            let rx_sq_exact = squared_norm(&rx).expect("finite receiver");
            let mut dd_cache = None;
            let mut exact_cache = None;
            for height in [0u8, 1, 10, 25, 45, 100, 255] {
                let shell_radius_int =
                    VTEC_EARTH_RADIUS_INT_M + u64::from(height) * VTEC_LAYER_HEIGHT_STEP_M;
                let shell_sq = (BigUint::from(shell_radius_int) * BigUint::from(shell_radius_int))
                    << (2 * BINARY64_SHIFT);
                let res = shell_clearance_squared(
                    rx,
                    r,
                    &mut dd_cache,
                    &mut exact_cache,
                    shell_radius_int,
                    0,
                );
                if rx_sq_exact >= shell_sq {
                    assert!(
                        res.is_err(),
                        "height={height} must reject receiver outside shell"
                    );
                } else {
                    let (delta_r2, sqrt_delta_r2) = res.expect("clearance above receiver");
                    let diff_u = shell_sq - &rx_sq_exact;
                    let exp_delta =
                        round_binary64(&BigInt::from(diff_u.clone()), 2 * BINARY64_SHIFT);
                    let exp_sqrt = sqrt_ratio(&diff_u, &BigUint::from(1u8));
                    let ulp_delta = delta_r2.to_bits().abs_diff(exp_delta.to_bits());
                    let ulp_sqrt = sqrt_delta_r2.to_bits().abs_diff(exp_sqrt.to_bits());
                    assert!(
                        ulp_delta <= 1,
                        "height={height}: delta_r2 ulp diff {ulp_delta}"
                    );
                    assert!(
                        ulp_sqrt <= 1,
                        "height={height}: sqrt_delta_r2 ulp diff {ulp_sqrt}"
                    );
                }
            }
        }
    }
}
