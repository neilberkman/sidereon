//! Static PPP measurement-model leaf: range-correction algebra, receiver and
//! satellite antenna PCO/PCV projection, troposphere slant and mapping,
//! satellite-clock and relativity corrections, elevation weighting, and the
//! local north/east/up frame geometry the antenna projection depends on.
//!
//! These are pure modeling helpers shared by the float and fixed solve clusters
//! in the parent module; they hold no solve state of their own.

use std::collections::BTreeMap;

use crate::astro::angles::normalize_geodetic_lon_rad;
use crate::astro::frames::transforms::itrs_to_geodetic_compute;
use crate::astro::math::interp::lerp_ratio;
use crate::astro::math::vec3::{dot3, sub3, unit3};
use crate::astro::time::civil::mjd_from_jd;
use crate::astro::time::model::{Instant, JulianDateSplit, TimeModelError, TimeScale};

use crate::antenna;
use crate::constants::{C_M_S, DEG_TO_RAD, GPS_EPOCH_TO_J2000_S, KM_TO_M};
use crate::observables::PlacedTransmitGeometry;
use crate::tropo::{extended_tropo_mapping, tropo_slant_with_mapping_unchecked, MappingModel};
use crate::{GnssSatelliteId, Wgs84Geodetic};

use super::{
    estimates_tropo_gradients, estimates_ztd, local_angles, missing_correction,
    missing_satellite_clock, FloatEpoch, FloatObservation, FloatSolveError, FloatState,
    MeasurementWeights, MissingCorrection, PppCorrectionLookup, RangeCorrections,
    ReceiverAntennaFrequency, ReceiverAntennaOptions, SatelliteClockCorrections, TropoMapping,
    TroposphereOptions, ELEVATION_WEIGHTING_OPTION, RECEIVER_ANTENNA_OPTION, TROPO_OPTION,
};

const MIN_ELEVATION_WEIGHT_SCALE: f64 = 1.0e-3;

#[derive(Debug, Clone, Copy)]
pub(super) struct TropoModelState {
    slant_m: f64,
    pub(super) ztd_mapping: f64,
    pub(super) gradient_mapping: [f64; 2],
}

pub(super) fn model_troposphere(
    pred: &PlacedTransmitGeometry,
    receiver_m: [f64; 3],
    epoch: &FloatEpoch,
    tropo: TroposphereOptions,
) -> Result<TropoModelState, FloatSolveError> {
    if !tropo.enabled {
        return Ok(TropoModelState {
            slant_m: 0.0,
            ztd_mapping: 0.0,
            gradient_mapping: [0.0; 2],
        });
    }
    let angles = local_angles(pred, TROPO_OPTION)?;

    let receiver = troposphere_receiver(receiver_m)?;
    let jd = JulianDateSplit::new(epoch.jd_whole, epoch.jd_fraction)
        .map_err(ppp_tropo_invalid_julian_split)?;
    let instant = Instant::from_julian_date(TimeScale::Gpst, jd);
    let elevation_rad = angles.elevation_deg.to_radians();
    // VMF nodes are tabulated in UTC; the ~18 s GPST-UTC offset is far below the
    // 6-hourly sampling and shifts the interpolated `a` coefficients by ~1e-9, so
    // the GPST MJD is used directly.
    let mapping_model = match tropo.mapping {
        TropoMapping::Niell => MappingModel::Niell,
        TropoMapping::Vmf1(series) => {
            let mjd = mjd_from_jd(epoch.jd_whole + epoch.jd_fraction);
            // Flag an epoch outside the VMF site series rather than reusing a
            // stale endpoint coefficient for every later epoch (the unbounded
            // clamp). A short clamp past each endpoint is still honored.
            let (ah, aw) = series.interpolate_checked(mjd).ok_or({
                FloatSolveError::InvalidInput {
                    field: "ppp tropo vmf epoch",
                    reason: "epoch is outside the VMF site-coefficient series span",
                }
            })?;
            MappingModel::Vmf1 { ah, aw }
        }
    };
    let slant_m = tropo_slant_with_mapping_unchecked(
        mapping_model,
        elevation_rad,
        receiver,
        tropo.met.for_solve(receiver.height_m),
        instant,
    );
    let ztd_mapping = if estimates_ztd(tropo) {
        extended_tropo_mapping(mapping_model, elevation_rad, receiver, instant).wet
    } else {
        0.0
    };
    let gradient_mapping = if estimates_tropo_gradients(tropo) {
        tropo_gradient_mapping(elevation_rad, angles.azimuth_deg.to_radians())
    } else {
        [0.0; 2]
    };
    Ok(TropoModelState {
        slant_m,
        ztd_mapping,
        gradient_mapping,
    })
}

fn troposphere_receiver(receiver_m: [f64; 3]) -> Result<Wgs84Geodetic, FloatSolveError> {
    let [x, y, z] = receiver_m.map(|coordinate| coordinate / KM_TO_M);
    let (lat_deg, lon_deg, height_km) =
        itrs_to_geodetic_compute(x, y, z).map_err(|_| FloatSolveError::SingularGeometry)?;
    Wgs84Geodetic::new(
        lat_deg.to_radians(),
        normalize_geodetic_lon_rad(lon_deg.to_radians()),
        height_km * KM_TO_M,
    )
    .map_err(|_| FloatSolveError::SingularGeometry)
}

/// Chen and Herring (1997) horizontal-gradient mapping:
/// `m_grad(el) = 1 / (sin(el) * tan(el) + 0.0032)`, with azimuth measured
/// clockwise from north, so the north/east partials are
/// `m_grad * cos(az)` and `m_grad * sin(az)`.
pub(super) fn tropo_gradient_mapping(elevation_rad: f64, azimuth_rad: f64) -> [f64; 2] {
    let mapping = 1.0 / (libm::sin(elevation_rad) * libm::tan(elevation_rad) + 0.0032);
    [
        mapping * libm::cos(azimuth_rad),
        mapping * libm::sin(azimuth_rad),
    ]
}

fn ppp_tropo_invalid_julian_split(error: TimeModelError) -> FloatSolveError {
    let TimeModelError::InvalidInput { field, reason } = error;
    let field = match field {
        "jd_whole" => "ppp epoch jd_whole",
        "fraction" => "ppp epoch jd_fraction",
        _ => "ppp epoch Julian date split",
    };
    FloatSolveError::InvalidInput { field, reason }
}

fn applied_troposphere_m(tropo_model: &TropoModelState, state: &FloatState) -> f64 {
    tropo_model.slant_m
        + state.ztd_m * tropo_model.ztd_mapping
        + state.tropo_gradient_north_m * tropo_model.gradient_mapping[0]
        + state.tropo_gradient_east_m * tropo_model.gradient_mapping[1]
}

/// One observation at one epoch, as the range corrections see it.
pub(super) struct CorrectedObservation<'a> {
    /// Transmit-time geometry of the observation.
    pub(super) pred: &'a PlacedTransmitGeometry,
    /// Satellite velocity, when the satellite clock relativity term needs it.
    pub(super) sat_velocity_m_s: Option<[f64; 3]>,
    /// Receiver position the geometry was formed from.
    pub(super) rx_pos: [f64; 3],
    /// Caller epoch index keying the per-epoch corrections.
    pub(super) epoch_idx: usize,
    /// The observation.
    pub(super) obs: &'a FloatObservation,
}

pub(super) fn range_corrections_m(
    observation: CorrectedObservation<'_>,
    tropo_model: &TropoModelState,
    state: &FloatState,
    corrections: &RangeCorrections,
) -> Result<f64, FloatSolveError> {
    let CorrectedObservation {
        pred,
        sat_velocity_m_s,
        rx_pos,
        epoch_idx,
        obs,
    } = observation;
    let receiver_antenna_m =
        receiver_antenna_correction_m(pred, rx_pos, obs, corrections.receiver_antenna.as_ref())?;
    let satellite_clock_m =
        satellite_clock_correction_m(pred, obs, corrections.satellite_clock.as_ref())?;
    let tide_m = solid_earth_tide_correction_m(pred, obs, epoch_idx, &corrections.ppp)?;
    let pole_tide_m = pole_tide_correction_m(pred, obs, epoch_idx, &corrections.ppp)?;
    let ocean_loading_m = ocean_loading_correction_m(pred, obs, epoch_idx, &corrections.ppp)?;
    let satellite_antenna_m =
        satellite_antenna_correction_m(pred, obs, epoch_idx, &corrections.ppp)?;
    let code_bias_m = clock_datum_code_bias_m(obs, epoch_idx, &corrections.ppp)?;
    Ok(applied_troposphere_m(tropo_model, state)
        + receiver_antenna_m
        + sat_clock_relativity_correction_m(pred, sat_velocity_m_s)
        + satellite_clock_m
        + tide_m
        + pole_tide_m
        + ocean_loading_m
        + satellite_antenna_m
        + code_bias_m)
}

pub(super) fn satellite_clock_m(
    pred: &PlacedTransmitGeometry,
    obs: &FloatObservation,
    clock: Option<&SatelliteClockCorrections>,
) -> Result<f64, FloatSolveError> {
    if let Some(sat_clock_s) = pred.sat_clock_s {
        return Ok(C_M_S * sat_clock_s);
    }
    let Some(clock) = clock else {
        return Err(missing_satellite_clock(obs));
    };
    clock
        .clock_s(obs.sat, pred.transmit_time_j2000_s)
        .map(|sat_clock_s| C_M_S * sat_clock_s)
        .ok_or_else(|| missing_satellite_clock(obs))
}

fn solid_earth_tide_correction_m(
    pred: &PlacedTransmitGeometry,
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &PppCorrectionLookup,
) -> Result<f64, FloatSolveError> {
    if !corrections.tide_enabled {
        return Ok(0.0);
    }
    corrections
        .tide
        .get(&epoch_idx)
        .map(|d| -dot3(*d, pred.los_unit))
        .ok_or_else(|| missing_correction(obs, MissingCorrection::SolidEarthTide))
}

fn pole_tide_correction_m(
    pred: &PlacedTransmitGeometry,
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &PppCorrectionLookup,
) -> Result<f64, FloatSolveError> {
    if !corrections.pole_tide_enabled {
        return Ok(0.0);
    }
    corrections
        .pole_tide
        .get(&epoch_idx)
        .map(|d| -dot3(*d, pred.los_unit))
        .ok_or_else(|| missing_correction(obs, MissingCorrection::PoleTide))
}

fn ocean_loading_correction_m(
    pred: &PlacedTransmitGeometry,
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &PppCorrectionLookup,
) -> Result<f64, FloatSolveError> {
    if !corrections.ocean_loading_enabled {
        return Ok(0.0);
    }
    corrections
        .ocean_loading
        .get(&epoch_idx)
        .map(|d| -dot3(*d, pred.los_unit))
        .ok_or_else(|| missing_correction(obs, MissingCorrection::OceanLoading))
}

fn satellite_antenna_correction_m(
    pred: &PlacedTransmitGeometry,
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &PppCorrectionLookup,
) -> Result<f64, FloatSolveError> {
    if !corrections.satellite_antenna_enabled {
        return Ok(0.0);
    }
    let key = (obs.sat, epoch_idx);
    let pco = corrections
        .sat_pco_ecef
        .get(&key)
        .ok_or_else(|| missing_correction(obs, MissingCorrection::SatelliteAntennaPco))?;
    let pcv_m = corrections
        .sat_pcv_m
        .get(&key)
        .copied()
        .ok_or_else(|| missing_correction(obs, MissingCorrection::SatelliteAntennaPcv))?;
    Ok(dot3(*pco, pred.los_unit) + pcv_m)
}

fn clock_datum_code_bias_m(
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &PppCorrectionLookup,
) -> Result<f64, FloatSolveError> {
    if !corrections.code_bias_enabled {
        return Ok(0.0);
    }
    corrections
        .code_bias_m
        .get(&(obs.sat, epoch_idx))
        .copied()
        .ok_or_else(|| missing_correction(obs, MissingCorrection::CodeBias))
}

pub(super) fn ssr_code_bias_m(
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &PppCorrectionLookup,
) -> Result<f64, FloatSolveError> {
    if !corrections.ssr_code_bias_enabled {
        return Ok(0.0);
    }
    corrections
        .ssr_code_bias_m
        .get(&(obs.sat, epoch_idx, obs.ambiguity_id.clone()))
        .copied()
        .ok_or_else(|| missing_correction(obs, MissingCorrection::SsrCodeBias))
}

pub(super) fn phase_windup_m(
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &RangeCorrections,
) -> Result<f64, FloatSolveError> {
    if !corrections.ppp.windup_enabled {
        return Ok(0.0);
    }
    corrections
        .ppp
        .windup_m
        .get(&(obs.sat, epoch_idx))
        .copied()
        .ok_or_else(|| missing_correction(obs, MissingCorrection::PhaseWindup))
}

pub(super) fn phase_bias_m(
    obs: &FloatObservation,
    epoch_idx: usize,
    corrections: &RangeCorrections,
) -> Result<f64, FloatSolveError> {
    if !corrections.ppp.phase_bias_enabled {
        return Ok(0.0);
    }
    corrections
        .ppp
        .phase_bias_m
        .get(&(obs.sat, epoch_idx, obs.ambiguity_id.clone()))
        .copied()
        .ok_or_else(|| missing_correction(obs, MissingCorrection::PhaseBias))
}

fn satellite_clock_correction_m(
    pred: &PlacedTransmitGeometry,
    obs: &FloatObservation,
    clock: Option<&SatelliteClockCorrections>,
) -> Result<f64, FloatSolveError> {
    let Some(clock) = clock else {
        return Ok(0.0);
    };
    match clock.clock_s(obs.sat, pred.transmit_time_j2000_s) {
        Some(rinex_clock_s) => Ok(pred
            .sat_clock_s
            .map(|sat_clock_s| C_M_S * (sat_clock_s - rinex_clock_s))
            .unwrap_or(0.0)),
        None => Err(missing_satellite_clock(obs)),
    }
}

impl SatelliteClockCorrections {
    /// The series clock at `t_j2000_s`, interpolated in J2000 seconds.
    ///
    /// Each node's GPS seconds are moved to J2000 by subtracting the whole-second
    /// `GPS_EPOCH_TO_J2000_S`, which is exact for a node on the grid of doubles near
    /// 1.4e9 s. Adding it to the query instead would round the query to that grid's
    /// 2.4e-7 s spacing and drop the last bit of a fractional transmission time.
    pub(super) fn clock_s(&self, sat: GnssSatelliteId, t_j2000_s: f64) -> Option<f64> {
        let records = self.series.get(&sat)?;
        interpolate_clock(records, GPS_EPOCH_TO_J2000_S, t_j2000_s)
    }
}

/// Clock at `t` from `records`, whose node times are `node_offset_s` ahead of `t`'s
/// scale: node `(ti, bi)` sits at `ti - node_offset_s`.
fn interpolate_clock(records: &[(f64, f64)], node_offset_s: f64, t: f64) -> Option<f64> {
    let node = |&(ti, bi): &(f64, f64)| (ti - node_offset_s, bi);
    let first = records.first().map(node)?;
    let last = records.last().map(node)?;
    let (t_first, _) = first;
    let (t_last, _) = last;

    // Clamped endpoint extrapolation at the arc boundaries. A transmit time can
    // land just outside the CLK node span: signal travel time pushes the first
    // epoch's transmit time ~0.07 s before the first node, and the last epoch
    // sits just past the last node. Without this, an interior-only lookup
    // returns `None` at the very first/last epoch of a 30 s-CLK arc and the
    // whole solve fails with "satellite clock unavailable".
    if t < t_first {
        return clamped_extrapolation(&first, records.get(1).map(node).as_ref(), t);
    }
    if t > t_last {
        let inner = records
            .len()
            .checked_sub(2)
            .and_then(|i| records.get(i))
            .map(node);
        return clamped_extrapolation(&last, inner.as_ref(), t);
    }

    let mut prev: Option<(f64, f64)> = None;
    for (ti, bi) in records.iter().map(node) {
        if ti == t {
            return Some(bi);
        }
        if ti > t {
            let (t0, b0) = prev?;
            return Some(lerp_ratio(b0, bi, t - t0, ti - t0));
        }
        prev = Some((ti, bi));
    }
    None
}

/// Clamped linear extrapolation past a CLK series endpoint, used only for a
/// transmit time just outside the node span. `edge` is the nearest endpoint
/// node and `inner` its neighbour; extrapolation along the boundary segment is
/// permitted within one node interval of the edge, beyond which the satellite
/// clock is genuinely unavailable (`None`).
fn clamped_extrapolation(edge: &(f64, f64), inner: Option<&(f64, f64)>, t: f64) -> Option<f64> {
    let &(t_edge, b_edge) = edge;
    let Some(&(t_inner, b_inner)) = inner else {
        // Single-node series: with no neighbour there is no segment to define a
        // slope or bound the extrapolation, so a clock is available only AT the
        // node itself - any other transmit time is genuinely unavailable, never a
        // silently held stale value.
        return (t == t_edge).then_some(b_edge);
    };
    // Nodes are validated finite upstream, so the interval is finite and the
    // ordering is total here.
    let interval = (t_edge - t_inner).abs();
    if interval <= 0.0 || (t - t_edge).abs() > interval {
        return None;
    }
    let slope = (b_edge - b_inner) / (t_edge - t_inner);
    Some(b_edge + slope * (t - t_edge))
}

fn receiver_antenna_correction_m(
    pred: &PlacedTransmitGeometry,
    rx_pos: [f64; 3],
    obs: &FloatObservation,
    receiver_antenna: Option<&ReceiverAntennaOptions>,
) -> Result<f64, FloatSolveError> {
    let Some(antenna) = receiver_antenna else {
        return Ok(0.0);
    };
    let c1 = single_freq_receiver_antenna_m(pred, rx_pos, obs, antenna, &antenna.freq1_label)?;
    let c2 = single_freq_receiver_antenna_m(pred, rx_pos, obs, antenna, &antenna.freq2_label)?;
    let gamma = antenna.freq1_hz * antenna.freq1_hz
        / (antenna.freq1_hz * antenna.freq1_hz - antenna.freq2_hz * antenna.freq2_hz);
    Ok(-(gamma * c1 - (gamma - 1.0) * c2))
}

fn single_freq_receiver_antenna_m(
    pred: &PlacedTransmitGeometry,
    rx_pos: [f64; 3],
    obs: &FloatObservation,
    antenna: &ReceiverAntennaOptions,
    frequency: &str,
) -> Result<f64, FloatSolveError> {
    let Some(freq) = antenna.frequencies.iter().find(|f| f.label == frequency) else {
        return Err(missing_correction(
            obs,
            MissingCorrection::ReceiverAntennaFrequency(frequency.to_string()),
        ));
    };
    if unit3(sub3(pred.sat_pos_ecef_m, rx_pos)).is_none() {
        return Err(missing_correction(
            obs,
            MissingCorrection::ReceiverAntennaGeometry,
        ));
    }
    // The PCO is projected, and the PCV looked up, at the geodetic
    // (ellipsoid-normal) azimuth and elevation of the line of sight, the ones
    // the elevation cutoff, the weights and the troposphere mapping take, as
    // RTKLIB `antmodel` takes both from `satazel`: the offset is projected on
    // the ENU line of sight `(sin az cos el, cos az cos el, sin el)` and the
    // PCV read at zenith `90 - el`.
    let angles = local_angles(pred, RECEIVER_ANTENNA_OPTION)?;
    let pco_projection = enu_los_projection(freq.pco_m, angles.azimuth_deg, angles.elevation_deg);
    let zenith_deg = 90.0 - angles.elevation_deg;
    let azimuth_deg = angles.azimuth_deg;
    let pcv_m = pcv(freq, zenith_deg, Some(azimuth_deg)).ok_or_else(|| {
        missing_correction(
            obs,
            MissingCorrection::ReceiverAntennaPcv(frequency.to_string()),
        )
    })?;
    Ok(pco_projection + pcv_m)
}

fn pcv(freq: &ReceiverAntennaFrequency, zenith_deg: f64, azimuth_deg: Option<f64>) -> Option<f64> {
    let noazi: Vec<(f64, f64)> = freq
        .pcv_samples
        .iter()
        .filter(|s| s.azimuth_deg.is_none())
        .map(|s| (s.zenith_deg, s.value_m))
        .collect();
    let has_azi = freq.pcv_samples.iter().any(|s| s.azimuth_deg.is_some());
    if azimuth_deg.is_none() || !has_azi {
        return interpolate_samples(noazi, zenith_deg);
    }

    let mut by_az: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new();
    for sample in freq.pcv_samples.iter().filter(|s| s.azimuth_deg.is_some()) {
        let az_key = (sample.azimuth_deg.unwrap() * 1.0e9).round() as i64;
        by_az
            .entry(az_key)
            .or_default()
            .push((sample.zenith_deg, sample.value_m));
    }
    if by_az.is_empty() {
        return interpolate_samples(noazi, zenith_deg);
    }
    interpolate_azimuth(by_az, azimuth_deg.unwrap(), zenith_deg)
}

fn interpolate_azimuth(
    azimuth_samples: BTreeMap<i64, Vec<(f64, f64)>>,
    azimuth_deg: f64,
    zenith_deg: f64,
) -> Option<f64> {
    let azimuths: Vec<f64> = azimuth_samples.keys().map(|k| *k as f64 / 1.0e9).collect();
    let azimuth = antenna::normalize_azimuth(azimuth_deg);
    let (low_deg, high_deg) = antenna::azimuth_bracket(&azimuths, azimuth);
    let low_samples = azimuth_samples
        .get(&((low_deg * 1.0e9).round() as i64))
        .cloned()
        .unwrap_or_default();
    let high_samples = azimuth_samples
        .get(&((high_deg * 1.0e9).round() as i64))
        .cloned()
        .unwrap_or_default();
    let low_value = interpolate_samples(low_samples, zenith_deg)?;
    let high_value = interpolate_samples(high_samples, zenith_deg)?;
    Some(antenna::blend_azimuth(
        low_deg, high_deg, azimuth, low_value, high_value,
    ))
}

fn interpolate_samples(mut samples: Vec<(f64, f64)>, zenith_deg: f64) -> Option<f64> {
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    antenna::interpolate_zenith_sorted(&samples, zenith_deg)
}

/// Satellite clock relativity correction, metres, `2 r·v / c`, when the satellite velocity
/// was formed because the correction is enabled.
fn sat_clock_relativity_correction_m(
    pred: &PlacedTransmitGeometry,
    sat_velocity_m_s: Option<[f64; 3]>,
) -> f64 {
    match sat_velocity_m_s {
        Some(velocity) => 2.0 * dot3(pred.sat_pos_ecef_m, velocity) / C_M_S,
        None => 0.0,
    }
}

/// The code or phase weight of an observation with geometry `pred`, scaled by the
/// elevation where `weights` asks for elevation weighting.
pub(super) fn measurement_weight(
    weights: MeasurementWeights,
    code: bool,
    pred: &PlacedTransmitGeometry,
) -> Result<f64, FloatSolveError> {
    let base = if code { weights.code } else { weights.phase };
    if weights.elevation_weighting {
        let angles = local_angles(pred, ELEVATION_WEIGHTING_OPTION)?;
        Ok(base * elevation_weight_scale(angles.elevation_deg))
    } else {
        Ok(base)
    }
}

fn elevation_weight_scale(elevation_deg: f64) -> f64 {
    let sin_el = libm::sin(elevation_deg * DEG_TO_RAD);
    if !sin_el.is_finite() || sin_el < MIN_ELEVATION_WEIGHT_SCALE {
        MIN_ELEVATION_WEIGHT_SCALE
    } else {
        sin_el
    }
}

/// A north/east/up offset projected on the line of sight at azimuth `az_deg`
/// and elevation `el_deg`, summed east, north, up as RTKLIB `antmodel` sums
/// `dot3(off, e)`.
fn enu_los_projection(neu_offset: [f64; 3], az_deg: f64, el_deg: f64) -> f64 {
    let (sin_az, cos_az) = libm::sincos(az_deg * DEG_TO_RAD);
    let (sin_el, cos_el) = libm::sincos(el_deg * DEG_TO_RAD);
    neu_offset[1] * (sin_az * cos_el) + neu_offset[0] * (cos_az * cos_el) + neu_offset[2] * sin_el
}

#[cfg(test)]
mod troposphere_tests {
    use super::*;
    use crate::constants::{WGS84_A_M, WGS84_F};
    use crate::observables::TransmitGeometry;
    use crate::ppp_corrections::CivilDateTime;

    #[test]
    fn model_troposphere_succeeds_at_an_on_axis_receiver() {
        let b_m = WGS84_A_M * (1.0 - WGS84_F);
        assert_eq!(
            troposphere_receiver([f64::NAN, 0.0, b_m]),
            Err(FloatSolveError::SingularGeometry)
        );

        let pred = PlacedTransmitGeometry::from(TransmitGeometry {
            signal_flight_time_s: 0.07,
            transmit_offset_us: 70_000,
            transmit_time_j2000_s: 0.0,
            sat_clock_s: Some(0.0),
            sat_pos_ecef_m: [15_000_000.0, 0.0, b_m + 15_000_000.0],
            geometric_range_m: libm::hypot(15_000_000.0, 15_000_000.0),
            los_unit: [
                core::f64::consts::FRAC_1_SQRT_2,
                0.0,
                core::f64::consts::FRAC_1_SQRT_2,
            ],
            elevation_deg: 45.0,
            azimuth_deg: 0.0,
        });
        let epoch = FloatEpoch {
            epoch: CivilDateTime {
                year: 2020,
                month: 6,
                day: 24,
                hour: 12,
                minute: 0,
                second: 0.0,
            },
            jd_whole: 2_459_024.5,
            jd_fraction: 0.5,
            t_rx_j2000_s: 0.0,
            observations: Vec::new(),
        };
        let mut tropo = TroposphereOptions::disabled();
        tropo.enabled = true;
        tropo.estimate_ztd = true;

        for (z_m, expected_lat) in [
            (b_m, core::f64::consts::FRAC_PI_2),
            (-b_m, -core::f64::consts::FRAC_PI_2),
        ] {
            let receiver = troposphere_receiver([0.0, 0.0, z_m]).expect("polar tropo receiver");
            assert_eq!(receiver.lat_rad.to_bits(), expected_lat.to_bits());
            assert_eq!(receiver.lon_rad.to_bits(), 0.0_f64.to_bits());
            assert!(receiver.height_m.abs() < 1.0e-8);

            let state = model_troposphere(&pred, [0.0, 0.0, z_m], &epoch, tropo)
                .expect("on-axis PPP troposphere succeeds");
            assert!(state.slant_m.is_finite() && state.slant_m > 2.0);
            assert!(state.ztd_mapping.is_finite() && state.ztd_mapping > 1.0);
        }
    }
}

#[cfg(test)]
mod clock_boundary_tests {
    use super::{clamped_extrapolation, interpolate_clock, lerp_ratio, SatelliteClockCorrections};
    use crate::constants::{GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
    use crate::{GnssSatelliteId, GnssSystem};

    // A 30 s CLK arc: three nodes at 0/30/60 s with a linear ramp.
    const RECORDS: &[(f64, f64)] = &[(0.0, 1.0e-6), (30.0, 1.3e-6), (60.0, 1.5e-6)];

    #[test]
    fn interior_query_is_unchanged_linear_interpolation() {
        let got = interpolate_clock(RECORDS, 0.0, 15.0).expect("interior resolves");
        assert!((got - 1.15e-6).abs() < 1.0e-18, "got {got}");
        // Exact node hit returns the node value.
        assert_eq!(interpolate_clock(RECORDS, 0.0, 30.0), Some(1.3e-6));
    }

    #[test]
    fn transmit_time_just_before_first_node_resolves() {
        // ~0.07 s before the first node (the signal-travel-time case that used to
        // return None and fail the whole first-epoch solve).
        let got = interpolate_clock(RECORDS, 0.0, -0.07).expect("pre-first-node resolves");
        let slope = (1.3e-6 - 1.0e-6) / 30.0;
        assert!(
            (got - (1.0e-6 + slope * -0.07)).abs() < 1.0e-18,
            "got {got}"
        );
    }

    #[test]
    fn transmit_time_just_after_last_node_resolves() {
        let got = interpolate_clock(RECORDS, 0.0, 60.05).expect("post-last-node resolves");
        let slope = (1.5e-6 - 1.3e-6) / 30.0;
        assert!((got - (1.5e-6 + slope * 0.05)).abs() < 1.0e-18, "got {got}");
    }

    #[test]
    fn extrapolation_beyond_one_node_interval_is_unavailable() {
        // More than one 30 s interval before/after the edge is genuinely missing.
        assert_eq!(interpolate_clock(RECORDS, 0.0, -31.0), None);
        assert_eq!(interpolate_clock(RECORDS, 0.0, 91.0), None);
    }

    #[test]
    fn single_node_series_resolves_only_at_the_node() {
        // A lone CLK node has no segment to extrapolate along, so a clock is
        // available only AT the node; any other time is unavailable rather than a
        // silently held stale value.
        let single = [(10.0, 4.2e-6)];
        assert_eq!(interpolate_clock(&single, 0.0, 10.0), Some(4.2e-6));
        assert_eq!(interpolate_clock(&single, 0.0, 9.0), None);
        assert_eq!(interpolate_clock(&single, 0.0, 11.0), None);
        assert_eq!(clamped_extrapolation(&single[0], None, 9.0), None);
        assert_eq!(clamped_extrapolation(&single[0], None, 10.0), Some(4.2e-6));
    }

    #[test]
    fn empty_series_is_unavailable() {
        assert_eq!(interpolate_clock(&[], 0.0, 0.0), None);
    }

    /// The CLK series is interpolated at every bit of a fractional transmission time.
    /// Nodes at GPS seconds `g` and `g + 30` near 1.47e9 s, and a query one ulp (2^-23 s)
    /// past the first node's J2000 instant: the query lies 2^-23 s into the segment.
    /// Adding `GPS_EPOCH_TO_J2000_S` to the query would round it onto the node, whose
    /// 2^-22 s grid has no point between, and return the node's value.
    #[test]
    fn clock_series_keeps_every_bit_of_the_query() {
        let first_node_j2000_s =
            f64::from(2425_u32) * SECONDS_PER_WEEK + 344_970.0 - GPS_EPOCH_TO_J2000_S;
        let first_node_gps_s = first_node_j2000_s + GPS_EPOCH_TO_J2000_S;
        let sat = GnssSatelliteId::new(GnssSystem::Gps, 30).expect("valid satellite id");
        let (b0, b1) = (2.8e-4, 2.8e-4 + 3.0e-9);
        let mut series = std::collections::BTreeMap::new();
        series.insert(
            sat,
            vec![(first_node_gps_s, b0), (first_node_gps_s + 30.0, b1)],
        );
        let clock = SatelliteClockCorrections { series };
        let t = f64::from_bits(first_node_j2000_s.to_bits() + 1);
        let into_segment_s = t - first_node_j2000_s;
        #[allow(clippy::disallowed_methods)] // literal exponent
        let expected_step = 2.0_f64.powi(-23);
        assert_eq!(into_segment_s.to_bits(), expected_step.to_bits());
        assert_eq!(
            (t + GPS_EPOCH_TO_J2000_S).to_bits(),
            first_node_gps_s.to_bits(),
            "the rounded query lands on the node"
        );
        let got = clock.clock_s(sat, t).expect("interior clock");
        assert_eq!(
            got.to_bits(),
            lerp_ratio(b0, b1, into_segment_s, 30.0).to_bits()
        );
        assert_ne!(got.to_bits(), b0.to_bits());
    }
}
