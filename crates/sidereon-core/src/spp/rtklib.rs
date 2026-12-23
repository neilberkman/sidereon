//! Single-frequency broadcast positioning with RTKLIB's observation model.
//!
//! GLONASS code corrections use the numeric RINEX group-delay field.

use super::estpos::{
    estimate, Atmosphere, EstposConfig, EstposError, EstposObservation, EstposSatellite,
};
use super::{PseudorangeCode, QzssClock, RejectionReason, SolveInputs};
use crate::astro::time::RtklibEpoch;
use crate::constants::C_M_S;
use crate::ephemeris::BroadcastEphemeris;
use crate::geometry::Dop;
use crate::GnssSatelliteId;
use core::f64::consts::PI;

pub(crate) const MAX_OBSERVATIONS: usize = 96;
const DEG_TO_RAD: f64 = PI / 180.0;

/// Options for RTKLIB's single-frequency broadcast estimator.
/// Defaults to a 10° elevation cutoff with fault exclusion off.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct RtklibSppOptions {
    /// Inclusive elevation cutoff, in radians.
    pub elevation_mask_rad: f64,
    /// Policy for trying one-satellite exclusions.
    pub fault_exclusion: RtklibFaultExclusion,
}

impl Default for RtklibSppOptions {
    fn default() -> Self {
        Self {
            elevation_mask_rad: 10.0 * DEG_TO_RAD,
            fault_exclusion: RtklibFaultExclusion::Off,
        }
    }
}

/// When to run RTKLIB's ordered leave-one-out search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RtklibFaultExclusion {
    /// Run the full solve alone.
    Off,
    /// Run exclusion when the full solve fails, as in `pntpos`.
    OnFailure,
    /// Run only the exclusion search. Returns [`RtklibSppError::Singular`]
    /// when there is no admissible candidate.
    Always,
}

/// Single-frequency broadcast estimate and final iteration diagnostics.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RtklibSppSolution {
    /// Receiver ECEF position in metres, after the last update.
    pub position_m: [f64; 3],
    /// GPS clock offset in seconds.
    pub gps_clock_s: f64,
    /// Inter-system clock offsets in seconds, in GLONASS, Galileo, BeiDou, NavIC and QZSS order.
    pub inter_system_clock_s: [f64; 5],
    /// Count of least-squares updates in the selected solve.
    pub iterations: usize,
    /// Reverse-order dot product of the pre-update whitened residuals.
    pub chi_square: f64,
    /// Satellites retained at the last pre-update iterate, in observation order.
    pub used_satellites: Vec<GnssSatelliteId>,
    /// Unweighted residuals in metres at the last pre-update iterate.
    pub residuals_m: Vec<f64>,
    /// Pseudorange variances in square metres at the last pre-update iterate.
    pub variances_m2: Vec<f64>,
    /// Satellite dropped by a successful fault exclusion.
    pub excluded: Option<GnssSatelliteId>,
    /// Single-clock geometry at the last pre-update iterate.
    pub dop: Dop,
}

/// Failure of the RTKLIB single-frequency estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RtklibSppError {
    /// Unsupported input or non-finite initial position, mask or active Klobuchar coefficient.
    #[error("unsupported RTKLIB SPP input")]
    InvalidInput,
    /// Too few usable satellites or a singular normal matrix.
    #[error("singular RTKLIB SPP geometry")]
    Singular,
    /// The residuals or updates did not converge.
    #[error("RTKLIB SPP iteration limit reached")]
    IterationLimit,
    /// GDOP was zero or exceeded 30.
    #[error("RTKLIB SPP GDOP outside the accepted range")]
    Gdop,
    /// The selected ephemeris lacks a correction for the observation's code.
    #[error("missing broadcast group delay for the selected code")]
    MissingGroupDelay,
}

/// Solve a single-frequency broadcast epoch using RTKLIB's iterative normal
/// equations and fixed inter-system bias columns.
///
/// `receive_epoch` in GPST supplies the reception time for ephemeris selection,
/// light time and ionosphere corrections. The three time fields of `inputs`
/// are ignored. Pseudoranges are the raw nominal first-frequency
/// codes (GPS and QZSS L1, GLONASS G1, Galileo E1, BeiDou B1I, NavIC L5
/// and SBAS L1), in receiver observation order. The estimator considers up to
/// 96 observations. Position starts at `inputs.initial_guess[..3]`. Clock and
/// inter-system bias states start at zero. `inputs.corrections` selects GPS Klobuchar for all
/// systems and standard-atmosphere Saastamoinen with relative humidity 0.7.
/// The estimator requires eight finite Klobuchar coefficients when the
/// ionosphere correction is enabled and ignores them when it is disabled.
/// Weighting uses the default broadcast code noise coefficients, and GLONASS
/// frequencies come from the navigation records. Broadcast records are selected as
/// RTKLIB `seleph`, `selgeph` and `selseph` select them, whatever
/// [`BroadcastSelectionPolicy`](crate::ephemeris::BroadcastSelectionPolicy) the store has.
pub fn solve_rtklib(
    source: &BroadcastEphemeris,
    inputs: &SolveInputs,
    receive_epoch: RtklibEpoch,
    options: RtklibSppOptions,
) -> Result<RtklibSppSolution, RtklibSppError> {
    let guess = [
        inputs.initial_guess[0],
        inputs.initial_guess[1],
        inputs.initial_guess[2],
    ];
    if inputs.pseudorange_code != PseudorangeCode::SingleFrequency
        || !guess.iter().all(|v| v.is_finite())
        || !options.elevation_mask_rad.is_finite()
        || (inputs.corrections.ionosphere
            && super::validate_klobuchar(&inputs.klobuchar, "klobuchar").is_err())
    {
        return Err(RtklibSppError::InvalidInput);
    }
    let mut observations: Vec<EstposObservation> =
        Vec::with_capacity(inputs.observations.len().min(MAX_OBSERVATIONS));
    for obs in inputs.observations.iter().take(MAX_OBSERVATIONS) {
        let satellite = if obs.pseudorange_m != 0.0 {
            match source.try_rtklib_spp_satellite(
                obs.satellite_id,
                receive_epoch,
                obs.pseudorange_m,
            ) {
                Ok(state) => state,
                Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                    return Err(RtklibSppError::MissingGroupDelay);
                }
                Err(_) => None,
            }
        } else {
            None
        };
        let used_fallback = satellite
            .as_ref()
            .is_some_and(|sat| sat.clock.used_fallback);
        observations.push(EstposObservation {
            id: obs.satellite_id,
            satellite: satellite
                .map(|sat| EstposSatellite {
                    position_m: sat.position,
                    clock_s: sat.clock.bias_s,
                    variance_m2: sat.variance,
                    unhealthy: sat.unhealthy,
                    code_m: sat.code,
                    carrier_hz: sat.carrier_hz,
                })
                .ok_or(RejectionReason::NoEphemeris),
        });
        // satposs writes the fallback variance to slot zero before exclusions.
        if used_fallback {
            if let Ok(first) = observations[0].satellite.as_mut() {
                first.variance_m2 = 900.0;
            }
        }
    }
    let config = EstposConfig {
        inputs,
        gps_time_of_week_s: receive_epoch.gps_time_of_week(),
        sbas_epoch_s: inputs.t_rx_j2000_s,
        atmosphere: Atmosphere::Rtklib,
        native_placement: true,
        qzss_clock: QzssClock::Separate,
        elevation_mask_rad: options.elevation_mask_rad,
        code: PseudorangeCode::SingleFrequency,
    };
    let full = || {
        let mut seed = guess;
        validated(&observations, None, &config, options, &mut seed)
    };
    let fallback = match options.fault_exclusion {
        RtklibFaultExclusion::Off => return full(),
        RtklibFaultExclusion::OnFailure => match full() {
            Ok(solution) => return Ok(solution),
            Err(error) => error,
        },
        RtklibFaultExclusion::Always => RtklibSppError::Singular,
    };
    if observations.len() < 6 {
        return Err(fallback);
    }

    let mut seed = [0.0; 3];
    let mut best = None;
    let mut best_rms = 100.0;
    for (i, item) in observations.iter().enumerate() {
        let Ok(mut candidate) = validated(&observations, Some(i), &config, options, &mut seed)
        else {
            continue;
        };
        if candidate.residuals_m.len() < 5 {
            continue;
        }
        let squared = candidate.residuals_m.iter().fold(0.0, |sum, v| sum + v * v);
        let rms = (squared / candidate.residuals_m.len() as f64).sqrt();
        if rms <= best_rms {
            best_rms = rms;
            candidate.excluded = Some(item.id);
            best = Some(candidate);
        }
    }
    best.ok_or(fallback)
}

/// RTKLIB `estpos` and `valsol`'s GDOP check.
fn validated(
    observations: &[EstposObservation],
    excluded: Option<usize>,
    config: &EstposConfig<'_>,
    options: RtklibSppOptions,
    initial: &mut [f64; 3],
) -> Result<RtklibSppSolution, RtklibSppError> {
    let end = estimate(observations, excluded, config, initial).map_err(|error| match error {
        EstposError::TooFewSatellites { .. } | EstposError::Singular => RtklibSppError::Singular,
        EstposError::IterationLimit => RtklibSppError::IterationLimit,
    })?;
    let dop = end
        .validated_dop(options.elevation_mask_rad)
        .ok_or(RtklibSppError::Gdop)?;
    Ok(RtklibSppSolution {
        position_m: [end.x[0], end.x[1], end.x[2]],
        gps_clock_s: end.x[3] / C_M_S,
        inter_system_clock_s: core::array::from_fn(|i| end.x[i + 4] / C_M_S),
        iterations: end.iterations,
        chi_square: end.chi_square,
        used_satellites: end.rows.iter().map(|row| row.id).collect(),
        residuals_m: end.rows.iter().map(|row| row.residual_m).collect(),
        variances_m2: end.rows.iter().map(|row| row.variance_m2).collect(),
        excluded: None,
        dop,
    })
}
