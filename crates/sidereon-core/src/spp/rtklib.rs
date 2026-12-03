//! Single-frequency broadcast positioning with RTKLIB's observation model.
//!
//! GLONASS code corrections use the numeric RINEX group-delay field.

use super::{KlobucharCoeffs, PseudorangeCode, SolveInputs};
use crate::astro::math::linear::rtklib_inverse;
use crate::astro::time::RtklibEpoch;
use crate::constants::{C_M_S, F_L1_HZ, WGS84_A_M};
use crate::ephemeris::BroadcastEphemeris;
use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_range_and_los, rtklib_satazel};
use crate::geometry::{dop_rtklib, Dop, Wgs84Geodetic};
use crate::rinex_nav::RtklibSppSatellite;
use crate::{GnssSatelliteId, GnssSystem};
use core::f64::consts::PI;

const NX: usize = 9;
const MAX_ITERATIONS: usize = 10;
const MAX_OBSERVATIONS: usize = 96;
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
    /// Unsupported input or non-finite initial position or mask.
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
}

struct BandObservation {
    id: GnssSatelliteId,
    satellite: Option<RtklibSppSatellite>,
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
/// Weighting uses the default broadcast code noise coefficients, and GLONASS
/// frequencies come from the navigation records.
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
    {
        return Err(RtklibSppError::InvalidInput);
    }
    let mut observations = Vec::with_capacity(inputs.observations.len().min(MAX_OBSERVATIONS));
    for obs in inputs.observations.iter().take(MAX_OBSERVATIONS) {
        let observation = BandObservation {
            id: obs.satellite_id,
            satellite: (obs.pseudorange_m != 0.0)
                .then(|| {
                    source.rtklib_spp_satellite(obs.satellite_id, receive_epoch, obs.pseudorange_m)
                })
                .flatten(),
        };
        let used_fallback = observation
            .satellite
            .as_ref()
            .is_some_and(|sat| sat.clock.used_fallback);
        observations.push(observation);
        // satposs writes the fallback variance to slot zero before exclusions.
        if used_fallback {
            if let Some(first) = observations[0].satellite.as_mut() {
                first.variance = 900.0;
            }
        }
    }
    let full = || {
        let mut seed = guess;
        estimate(
            &observations,
            None,
            inputs,
            receive_epoch,
            options,
            &mut seed,
        )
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
        let Ok(mut candidate) = estimate(
            &observations,
            Some(i),
            inputs,
            receive_epoch,
            options,
            &mut seed,
        ) else {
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

fn clock_column(system: GnssSystem) -> usize {
    match system {
        GnssSystem::Glonass => 4,
        GnssSystem::Galileo => 5,
        GnssSystem::BeiDou => 6,
        GnssSystem::Navic => 7,
        GnssSystem::Qzss => 8,
        _ => 3,
    }
}

#[allow(clippy::needless_range_loop)]
fn estimate(
    observations: &[BandObservation],
    excluded: Option<usize>,
    inputs: &SolveInputs,
    receive_epoch: RtklibEpoch,
    options: RtklibSppOptions,
    initial: &mut [f64; 3],
) -> Result<RtklibSppSolution, RtklibSppError> {
    let mut x = [0.0; NX];
    x[..3].copy_from_slice(initial);
    let mut angles = Vec::with_capacity(observations.len());
    let mut used = Vec::with_capacity(observations.len());
    let mut variances = Vec::with_capacity(observations.len());
    let mut residuals = Vec::with_capacity(observations.len());
    let mut normalized = Vec::with_capacity(observations.len() + NX - 3);
    for iteration in 0..MAX_ITERATIONS {
        angles.clear();
        used.clear();
        variances.clear();
        residuals.clear();
        normalized.clear();
        let position = [x[0], x[1], x[2]];
        let geo = rtklib_ecef2pos(position);
        let mut clock_seen = [false; NX - 3];
        let mut remaining = observations
            .iter()
            .enumerate()
            .filter(|(i, _)| excluded != Some(*i))
            .map(|(_, observation)| observation)
            .peekable();
        while let Some(observation) = remaining.next() {
            if remaining
                .peek()
                .is_some_and(|next| next.id == observation.id)
            {
                remaining.next();
                continue;
            }
            let Some(sat) = &observation.satellite else {
                continue;
            };
            let [sx, sy, sz] = sat.position;
            if (sz * sz + sy * sy + sx * sx).sqrt() < WGS84_A_M
                || sat.unhealthy
                || sat.variance > 300.0 * 300.0
            {
                continue;
            }
            let (range, los) = rtklib_range_and_los(position, sat.position);
            let azel = rtklib_satazel(geo, los);
            if range <= 0.0 || azel[1] < options.elevation_mask_rad || sat.code == 0.0 {
                continue;
            }
            let ((iono, iono_var), (tropo, tropo_var)) = if iteration == 0 {
                ((0.0, 0.0), (0.0, 0.0))
            } else {
                if sat.carrier_hz == 0.0 {
                    continue;
                }
                (
                    ionosphere(receive_epoch, geo, azel, sat.carrier_hz, inputs),
                    troposphere(geo, azel[1], inputs.corrections.troposphere),
                )
            };
            let mut residual = sat.code - (range + x[3] - C_M_S * sat.clock.bias_s + iono + tropo);
            let mut design = [0.0; NX];
            design[..3].copy_from_slice(&los.map(|v| -v));
            design[3] = 1.0;
            let column = clock_column(observation.id.system);
            if column != 3 {
                residual -= x[column];
                design[column] = 1.0;
            }
            let variance = sat.variance
                + square(0.3)
                + iono_var
                + tropo_var
                + measurement_variance(observation.id.system, azel[1]);
            let sigma = variance.sqrt();
            normalized.push((design.map(|v| v / sigma), residual / sigma));
            clock_seen[column - 3] = true;
            angles.push(azel);
            used.push(observation.id);
            variances.push(variance);
            residuals.push(residual);
        }
        for (i, present) in clock_seen.into_iter().enumerate() {
            if !present {
                let mut row = [0.0; NX];
                row[i + 3] = 1.0 / 0.01_f64.sqrt();
                normalized.push((row, 0.0));
            }
        }
        if normalized.len() < NX {
            return Err(RtklibSppError::Singular);
        }
        let mut normal = [[0.0; NX]; NX];
        let mut rhs = [0.0; NX];
        for (row, residual) in &normalized {
            for i in 0..NX {
                rhs[i] += row[i] * residual;
                for j in 0..NX {
                    normal[i][j] += row[i] * row[j];
                }
            }
        }
        let q = rtklib_inverse(normal).ok_or(RtklibSppError::Singular)?;
        let step = q.map(|row| {
            row.into_iter()
                .zip(rhs)
                .fold(0.0, |sum, (q, r)| sum + q * r)
        });
        for i in 0..NX {
            x[i] += step[i];
        }
        let norm = step
            .into_iter()
            .rev()
            .fold(0.0, |sum, v| sum + v * v)
            .sqrt();
        if norm < 1.0e-4 {
            initial.copy_from_slice(&x[..3]);
            let dop = dop_rtklib(&angles, options.elevation_mask_rad);
            if dop.gdop <= 0.0 || dop.gdop > 30.0 {
                return Err(RtklibSppError::Gdop);
            }
            return Ok(RtklibSppSolution {
                position_m: [x[0], x[1], x[2]],
                gps_clock_s: x[3] / C_M_S,
                inter_system_clock_s: core::array::from_fn(|i| x[i + 4] / C_M_S),
                iterations: iteration + 1,
                chi_square: normalized.iter().rev().fold(0.0, |sum, (_, v)| sum + v * v),
                used_satellites: used,
                residuals_m: residuals,
                variances_m2: variances,
                excluded: None,
                dop,
            });
        }
    }
    Err(RtklibSppError::IterationLimit)
}

fn square(x: f64) -> f64 {
    x * x
}

fn measurement_variance(system: GnssSystem, elevation: f64) -> f64 {
    let factor = match system {
        GnssSystem::Glonass | GnssSystem::Navic => 1.5,
        GnssSystem::Sbas => 3.0,
        _ => 1.0,
    };
    let minimum_elevation = 5.0 * DEG_TO_RAD;
    let elevation = if elevation < minimum_elevation {
        minimum_elevation
    } else {
        elevation
    };
    let variance = (square(0.003) + square(0.003) / libm::sin(elevation)) * square(300.0);
    square(factor) * variance
}

fn ionosphere(
    epoch: RtklibEpoch,
    pos: Wgs84Geodetic,
    [az, el]: [f64; 2],
    frequency: f64,
    inputs: &SolveInputs,
) -> (f64, f64) {
    let ratio2 = square(F_L1_HZ / frequency);
    if !inputs.corrections.ionosphere {
        return (0.0, 25.0 * square(ratio2));
    }
    if pos.height_m < -1000.0 || el <= 0.0 {
        return (0.0, 0.0);
    }
    let mut coefficients = inputs.klobuchar;
    if coefficients
        .alpha
        .iter()
        .chain(&coefficients.beta)
        .rev()
        .fold(0.0, |sum, v| sum + v * v)
        == 0.0
    {
        coefficients = KlobucharCoeffs {
            alpha: [0.1118e-7, -0.7451e-8, -0.5961e-7, 0.1192e-6],
            beta: [0.1167e6, -0.2294e6, -0.1311e6, 0.1049e7],
        };
    }
    let psi = 0.0137 / (el / PI + 0.11) - 0.022;
    let mut phi = (pos.lat_rad / PI + psi * libm::cos(az)).clamp(-0.416, 0.416);
    let lambda = pos.lon_rad / PI + psi * libm::sin(az) / libm::cos(phi * PI);
    phi += 0.064 * libm::cos((lambda - 1.617) * PI);
    let (whole, fraction) = epoch.parts();
    let tow = ((i128::from(whole) + 630_763_200) % 604_800) as f64 + fraction;
    let mut local_time = 43200.0 * lambda + tow;
    local_time -= (local_time / 86400.0).floor() * 86400.0;
    let factor = 1.0 + 16.0 * libm::pow(0.53 - el / PI, 3.0);
    let [a0, a1, a2, a3] = coefficients.alpha;
    let [b0, b1, b2, b3] = coefficients.beta;
    let amp = (a0 + phi * (a1 + phi * (a2 + phi * a3))).max(0.0);
    let period = (b0 + phi * (b1 + phi * (b2 + phi * b3))).max(72000.0);
    let phase = 2.0 * PI * (local_time - 50400.0) / period;
    let delay = C_M_S
        * factor
        * if phase.abs() < 1.57 {
            5.0e-9 + amp * (1.0 + phase * phase * (-0.5 + phase * phase / 24.0))
        } else {
            5.0e-9
        };
    (delay * ratio2, square(delay * 0.5) * square(ratio2))
}

fn troposphere(pos: Wgs84Geodetic, elevation: f64, enabled: bool) -> (f64, f64) {
    if !enabled {
        return (0.0, 9.0);
    }
    let variance = square(0.3 / (libm::sin(elevation) + 0.1));
    (
        crate::tropo::rtklib_tropmodel_m(elevation, pos, 0.7),
        variance,
    )
}
