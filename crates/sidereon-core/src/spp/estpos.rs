//! RTKLIB demo5 `estpos`: the iterated weighted least squares of a single-point
//! solve, over satellites placed once per epoch as `satposs` places them.
//!
//! Each iteration runs `rescode` at the current state: the receiver's geodetic
//! position from `ecef2pos`, the range and line of sight from `geodist`, the look
//! angles from `satazel`, the elevation mask, and from the second iteration on the
//! ionosphere and troposphere delays and their variances. The residual is
//! `P - (r + dtr - c dts + I + T)`, less the inter-system offset of the satellite's
//! system, and the design row `[-e, 1, 0.., 1, ..0]` carries one column for the
//! receiver clock and one for each system's offset from it, nine in all, as RTKLIB
//! builds `NX` with `QZSDT`. A column no satellite reaches is held by a pseudo
//! observation of zero with variance 0.01. Rows and residuals are divided by their
//! standard deviations and passed to `lsq`; the iteration ends with the first step
//! whose norm, summed in reverse, is below 1e-4 m, and fails after ten.

use super::{
    clock_system, code_error_variance_m2, ionosphere_for, nequick_g_slant_delay_m, Prepared,
    PseudorangeCode, QzssClock, RejectionReason, SatModelEnv, SppIonosphere, TroposphereModel,
    CODE_BIAS_ERROR_M, MAX_SELECTION_PASSES, RTKLIB_TROPOSPHERE_RELATIVE_HUMIDITY,
    SELECTION_STEP_TOL_M, TROPOSPHERE_MODEL_ERROR_M, UNCORRECTED_IONOSPHERE_ERROR_M,
    UNCORRECTED_TROPOSPHERE_ERROR_M,
};
use crate::astro::math::linear::{rtklib_lsq_with_inverse, RtklibInverseError};
use crate::constants::{C_M_S, F_L1_HZ};
use crate::dop::{dop_rtklib, Dop};
use crate::estimation::recipe::FrameRecipe;
use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_geodist, rtklib_satazel};
use crate::frame::Wgs84Geodetic;
use crate::{GnssSatelliteId, GnssSystem};

/// Estimated parameters: position, the receiver clock, and the GLONASS, Galileo,
/// BeiDou, NavIC and QZSS offsets from it.
pub(crate) const NX: usize = 9;

/// RTKLIB `MAXVAREPH`: a satellite whose ephemeris variance exceeds it is excluded.
const MAX_EPHEMERIS_VARIANCE_M2: f64 = 300.0 * 300.0;

/// RTKLIB `ERR_BRDCI`, the broadcast ionosphere model error factor.
const BROADCAST_IONOSPHERE_FACTOR: f64 = 0.5;

/// A satellite as `satposs` places it and `prange` corrects its code.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EstposSatellite {
    pub position_m: [f64; 3],
    pub clock_s: f64,
    pub variance_m2: f64,
    pub unhealthy: bool,
    pub code_m: f64,
    pub carrier_hz: f64,
}

impl EstposSatellite {
    pub(super) fn rtklib_excluded(&self) -> bool {
        self.unhealthy || self.variance_m2 > MAX_EPHEMERIS_VARIANCE_M2
    }
}

/// One observation in receiver order, with its placed satellite or the reason it
/// has none.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EstposObservation {
    pub id: GnssSatelliteId,
    pub satellite: Result<EstposSatellite, RejectionReason>,
}

/// The atmosphere models `rescode` evaluates.
#[derive(Clone, Copy)]
pub(crate) enum Atmosphere<'a> {
    /// GPS Klobuchar for every system (`IONOOPT_BRDC`) and RTKLIB `tropmodel`
    /// (`TROPOPT_SAAS`), each where `inputs.corrections` applies it.
    Rtklib,
    /// The ionosphere model [`ionosphere_for`] selects for each system and the
    /// troposphere model of [`SolveInputs::troposphere_model`].
    Inputs(&'a SatModelEnv<'a>),
}

/// Everything `rescode` reads besides the state and the satellites.
#[derive(Clone, Copy)]
pub(crate) struct EstposConfig<'a> {
    pub inputs: &'a Prepared<'a>,
    /// GPS seconds of week of the receive epoch, as `time2gpst` forms them for
    /// `ionmodel`.
    pub gps_time_of_week_s: f64,
    /// Receive epoch in J2000 seconds for SBAS grid variance aging.
    pub sbas_epoch_s: f64,
    pub atmosphere: Atmosphere<'a>,
    /// Whether satellite placement follows RTKLIB `satposs`.
    pub native_placement: bool,
    pub qzss_clock: QzssClock,
    pub elevation_mask_rad: f64,
    pub code: PseudorangeCode,
}

/// One satellite `rescode` used at an iterate.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EstposRow {
    /// Index of the observation in the order the estimator was given.
    pub index: usize,
    pub id: GnssSatelliteId,
    /// The unweighted residual `rescode` forms, metres.
    pub residual_m: f64,
    /// The pseudorange variance `rescode` forms, square metres.
    pub variance_m2: f64,
    /// The `geodist` unit vector from the receiver to the satellite.
    pub line_of_sight: [f64; 3],
    /// Azimuth and elevation from `satazel`, radians.
    pub azel_rad: [f64; 2],
}

/// The iterate at which `estpos` stopped.
#[derive(Debug, Clone)]
pub(crate) struct EstposEnd {
    /// The state after the last update: position, receiver clock and offsets, metres.
    pub x: [f64; NX],
    /// `lsq`'s covariance at the last iterate, square metres.
    pub covariance: [[f64; NX]; NX],
    /// Count of least-squares updates.
    pub iterations: usize,
    /// Reverse-order sum of the squared whitened residuals at the last iterate, the
    /// `dot(v, v, nv)` of RTKLIB `valsol`.
    pub chi_square: f64,
    /// Satellites `rescode` used at the last iterate, in observation order.
    pub rows: Vec<EstposRow>,
    /// Observations `rescode` left out at the last iterate, with the reason.
    pub rejected: Vec<(usize, RejectionReason)>,
}

impl EstposEnd {
    /// `valsol` checks the single-clock GDOP of the last residual iterate.
    pub(crate) fn validated_dop(&self, elevation_mask_rad: f64) -> Option<Dop> {
        const MAX_GDOP: f64 = 30.0;
        let angles: Vec<_> = self.rows.iter().map(|row| row.azel_rad).collect();
        let dop = dop_rtklib(&angles, elevation_mask_rad);
        (dop.gdop > 0.0 && dop.gdop <= MAX_GDOP).then_some(dop)
    }

    /// Residual at the reported state for a satellite from the final selection, with
    /// the media delays of the last iterate: none where the solve stopped at the
    /// first, as `rescode` adds them from the second on.
    pub(crate) fn postfit_residual(
        &self,
        observation: &EstposObservation,
        config: &EstposConfig<'_>,
    ) -> Option<f64> {
        residual_at(observation, config, &self.x, self.iterations > 1)
    }
}

/// The residual `rescode` forms for `observation` at the state `x`, with the
/// ionosphere and troposphere delays where `media` is set; `None` where the
/// satellite has no placement or range, or the ionosphere model gives no delay.
pub(crate) fn residual_at(
    observation: &EstposObservation,
    config: &EstposConfig<'_>,
    x: &[f64; NX],
    media: bool,
) -> Option<f64> {
    let sat = observation.satellite.ok()?;
    let position = [x[0], x[1], x[2]];
    let geo = rtklib_ecef2pos(position);
    let (range, los) = rtklib_geodist(position, sat.position_m)?;
    let (iono, tropo) = if media {
        let azel = rtklib_satazel(geo, los);
        let (iono, _) = ionosphere(config, observation.id, geo, azel, &sat).ok()?;
        (iono, troposphere(config, geo, azel[1]).0)
    } else {
        (0.0, 0.0)
    };
    let column = clock_column(observation.id.system, config.qzss_clock);
    let residual = residual_m(x, &sat, column, range, iono, tropo);
    residual.is_finite().then_some(residual)
}

/// Why `estpos` stopped without a solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EstposError {
    /// `rescode` returned fewer rows than parameters (`lack of valid sats`).
    TooFewSatellites {
        used: usize,
        required: usize,
        iteration: usize,
    },
    /// `lsq` failed.
    Singular,
    /// No step fell below 1e-4 m in ten iterations.
    IterationLimit,
}

/// The state column a satellite's system offset takes, `3` for the receiver clock
/// alone (GPS and SBAS, and QZSS on the GPS clock).
pub(crate) fn clock_column(system: GnssSystem, qzss_clock: QzssClock) -> usize {
    match clock_system(system, qzss_clock) {
        GnssSystem::Glonass => 4,
        GnssSystem::Galileo => 5,
        GnssSystem::BeiDou => 6,
        GnssSystem::Navic => 7,
        GnssSystem::Qzss => 8,
        GnssSystem::Gps | GnssSystem::Sbas => 3,
    }
}

/// The absolute receiver clock of `system`, metres: the receiver clock plus the
/// system's offset from it.
pub(crate) fn system_clock_m(x: &[f64; NX], system: GnssSystem, qzss_clock: QzssClock) -> f64 {
    match clock_column(system, qzss_clock) {
        3 => x[3],
        column => x[3] + x[column],
    }
}

/// RTKLIB `estpos` from the receiver position `initial`, the clock states at zero.
/// Observations at `excluded` are left out, as `raim_fde` removes them. On
/// convergence `initial` takes the solved position, as `estpos` writes `sol->rr`.
pub(crate) fn estimate(
    observations: &[EstposObservation],
    excluded: Option<usize>,
    config: &EstposConfig<'_>,
    initial: &mut [f64; 3],
) -> Result<EstposEnd, EstposError> {
    let mut x = [0.0; NX];
    x[..3].copy_from_slice(initial);
    // A user-supplied SBAS grid must be evaluated before accepting a fit.
    let apply_grid = !config.native_placement
        && config.inputs.corrections.ionosphere
        && config.inputs.sbas_iono.is_some();
    for iteration in 0..MAX_SELECTION_PASSES {
        let (rows, rejected, present) = rescode(observations, excluded, config, &x, iteration);
        let mut normalized = Vec::with_capacity(rows.len() + NX - 3);
        for row in &rows {
            if !row.variance_m2.is_finite() || row.variance_m2 <= 0.0 || !row.residual_m.is_finite()
            {
                return Err(EstposError::Singular);
            }
            let sigma = row.variance_m2.sqrt();
            if !sigma.is_finite() || sigma <= 0.0 {
                return Err(EstposError::Singular);
            }
            let mut design = [0.0; NX];
            for (target, &e) in design[..3].iter_mut().zip(&row.line_of_sight) {
                *target = -e;
            }
            design[3] = 1.0;
            let column = clock_column(row.id.system, config.qzss_clock);
            if column != 3 {
                design[column] = 1.0;
            }
            normalized.push((design.map(|v| v / sigma), row.residual_m / sigma));
        }
        for (i, seen) in present.into_iter().enumerate() {
            if !seen {
                let mut design = [0.0; NX];
                design[i + 3] = 1.0 / 0.01_f64.sqrt();
                normalized.push((design, 0.0));
            }
        }
        if normalized.len() < NX {
            let systems = present.iter().filter(|seen| **seen).count();
            return Err(EstposError::TooFewSatellites {
                used: rows.len(),
                required: 3 + systems.max(1),
                iteration,
            });
        }
        let (step, covariance) =
            rtklib_lsq_with_inverse(&normalized, NX).map_err(|error| match error {
                RtklibInverseError::Singular | RtklibInverseError::NonFinite => {
                    EstposError::Singular
                }
            })?;
        for (state, delta) in x.iter_mut().zip(step) {
            *state += delta;
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(EstposError::Singular);
        }
        let norm = step
            .into_iter()
            .rev()
            .fold(0.0, |sum, v| sum + v * v)
            .sqrt();
        if norm < SELECTION_STEP_TOL_M && (iteration > 0 || !apply_grid) {
            let chi_square = normalized.iter().rev().fold(0.0, |sum, (_, v)| sum + v * v);
            if !chi_square.is_finite() {
                return Err(EstposError::Singular);
            }
            initial.copy_from_slice(&x[..3]);
            return Ok(EstposEnd {
                x,
                covariance,
                iterations: iteration + 1,
                chi_square,
                rows,
                rejected,
            });
        }
    }
    Err(EstposError::IterationLimit)
}

/// Whether the first exclusion candidate can have enough rows to start at
/// the geocentre. Removing a satellite can replace a measurement with a clock
/// constraint, so it can never increase the total row count.
pub(super) fn can_start_at_geocentre(
    observations: &[EstposObservation],
    config: &EstposConfig<'_>,
) -> bool {
    let (rows, _, present) = rescode(observations, None, config, &[0.0; NX], 0);
    rows.len() + present.into_iter().filter(|&seen| !seen).count() >= NX
}

type Rescode = (
    Vec<EstposRow>,
    Vec<(usize, RejectionReason)>,
    [bool; NX - 3],
);

/// RTKLIB `rescode` at the state `x`, iteration `iteration`.
fn rescode(
    observations: &[EstposObservation],
    excluded: Option<usize>,
    config: &EstposConfig<'_>,
    x: &[f64; NX],
    iteration: usize,
) -> Rescode {
    let position = [x[0], x[1], x[2]];
    let geo = rtklib_ecef2pos(position);
    let mut present = [false; NX - 3];
    let mut rows = Vec::with_capacity(observations.len());
    let mut rejected = Vec::new();
    let mut remaining = observations
        .iter()
        .enumerate()
        .filter(|(i, _)| excluded != Some(*i))
        .peekable();
    while let Some((index, observation)) = remaining.next() {
        // A satellite observed twice in succession is left out with its repeat.
        if remaining
            .peek()
            .is_some_and(|(_, next)| next.id == observation.id)
        {
            remaining.next();
            continue;
        }
        let sat = match observation.satellite {
            Ok(sat) => sat,
            Err(reason) => {
                rejected.push((index, reason));
                continue;
            }
        };
        let excluded = if config.native_placement {
            sat.rtklib_excluded()
        } else {
            !sat.variance_m2.is_finite() || sat.variance_m2 < 0.0
        };
        if excluded {
            rejected.push((index, RejectionReason::NoEphemeris));
            continue;
        }
        let Some((range, los)) = rtklib_geodist(position, sat.position_m) else {
            rejected.push((index, RejectionReason::NoEphemeris));
            continue;
        };
        let azel = rtklib_satazel(geo, los);
        if azel[1] < config.elevation_mask_rad {
            rejected.push((index, RejectionReason::LowElevation));
            continue;
        }
        if matches!(config.atmosphere, Atmosphere::Inputs(_))
            && config.inputs.corrections.ionosphere
            && observation.id.system == GnssSystem::Glonass
            && sat.carrier_hz == 0.0
        {
            rejected.push((index, RejectionReason::IonosphereCarrierUnresolved));
            continue;
        }
        let ((iono, iono_var), (tropo, tropo_var)) = if iteration == 0 {
            ((0.0, 0.0), (0.0, 0.0))
        } else {
            let ionosphere = match ionosphere(config, observation.id, geo, azel, &sat) {
                Ok(ionosphere) => ionosphere,
                Err(reason) => {
                    rejected.push((index, reason));
                    continue;
                }
            };
            (ionosphere, troposphere(config, geo, azel[1]))
        };
        if sat.code_m == 0.0 {
            rejected.push((index, RejectionReason::NoEphemeris));
            continue;
        }
        let column = clock_column(observation.id.system, config.qzss_clock);
        present[column - 3] = true;
        let code_bias_m2 = match config.code {
            PseudorangeCode::SingleFrequency => CODE_BIAS_ERROR_M * CODE_BIAS_ERROR_M,
            PseudorangeCode::IonosphereFree => 0.0,
        };
        let variance = sat.variance_m2
            + code_bias_m2
            + iono_var
            + tropo_var
            + code_error_variance_m2(observation.id.system, azel[1], config.code);
        rows.push(EstposRow {
            index,
            id: observation.id,
            residual_m: residual_m(x, &sat, column, range, iono, tropo),
            variance_m2: variance,
            line_of_sight: los,
            azel_rad: azel,
        });
    }
    (rows, rejected, present)
}

fn residual_m(
    x: &[f64; NX],
    sat: &EstposSatellite,
    column: usize,
    range: f64,
    iono: f64,
    tropo: f64,
) -> f64 {
    let mut residual = sat.code_m - (range + x[3] - C_M_S * sat.clock_s + iono + tropo);
    if column != 3 {
        residual -= x[column];
    }
    residual
}

/// RTKLIB `ionocorr` on L1 carried to the satellite's carrier as `rescode` carries
/// it, or the models `inputs` selects, each from the carrier its set is for; the reason
/// the satellite is left out where the model gives no delay or the carrier is unknown.
fn ionosphere(
    config: &EstposConfig<'_>,
    sat: GnssSatelliteId,
    geo: Wgs84Geodetic,
    azel: [f64; 2],
    placed: &EstposSatellite,
) -> Result<(f64, f64), RejectionReason> {
    let inputs = config.inputs;
    let carrier_hz = placed.carrier_hz;
    let model = match config.atmosphere {
        Atmosphere::Rtklib => SppIonosphere::Klobuchar(inputs.klobuchar),
        Atmosphere::Inputs(_) => ionosphere_for(sat.system, inputs),
    };
    let from_carrier = |reference_hz: f64, delay_m: f64, variance_m2: f64| {
        if carrier_hz == 0.0 {
            return Err(RejectionReason::IonosphereCarrierUnresolved);
        }
        let ratio2 = square(reference_hz / carrier_hz);
        Ok((delay_m * ratio2, variance_m2 * square(ratio2)))
    };
    let on_carrier = |delay_m, variance_m2| from_carrier(F_L1_HZ, delay_m, variance_m2);
    if !inputs.corrections.ionosphere {
        return match config.code {
            PseudorangeCode::SingleFrequency => {
                on_carrier(0.0, square(UNCORRECTED_IONOSPHERE_ERROR_M))
            }
            PseudorangeCode::IonosphereFree => on_carrier(0.0, 0.0),
        };
    }
    match model {
        SppIonosphere::NequickG(coefficients) => {
            let Atmosphere::Inputs(env) = config.atmosphere else {
                unreachable!("NeQuick-G is selected only from the inputs' models")
            };
            if geo.height_m < -1.0e3 || azel[1] <= 0.0 {
                return on_carrier(0.0, 0.0);
            }
            let frequency = if carrier_hz == 0.0 {
                F_L1_HZ
            } else {
                carrier_hz
            };
            let delay = nequick_g_slant_delay_m(
                env,
                &coefficients,
                FrameRecipe::SppSkyfieldAuThreeIter,
                geo,
                placed.position_m,
                frequency,
            )
            .ok_or(RejectionReason::NoEphemeris)?;
            on_carrier(0.0, 0.0)?;
            Ok((delay, square(delay * BROADCAST_IONOSPHERE_FACTOR)))
        }
        SppIonosphere::SbasGrid(grid) => {
            if geo.height_m < -100.0 || azel[1] <= 0.0 {
                return on_carrier(0.0, 0.0);
            }
            let frequency = if carrier_hz == 0.0 {
                F_L1_HZ
            } else {
                carrier_hz
            };
            let delay = grid
                .slant_delay_m(geo, azel[1], azel[0], frequency)
                .ok_or(RejectionReason::SbasIonoUncovered)?;
            let variance = grid
                .slant_variance_m2(geo, azel[1], azel[0], frequency, config.sbas_epoch_s)
                .ok_or(RejectionReason::SbasIonoUncovered)?;
            on_carrier(0.0, 0.0)?;
            Ok((delay, variance))
        }
        _ => {
            let (coefficients, reference_hz) = model
                .klobuchar_at(geo)
                .ok_or(RejectionReason::NoEphemeris)?;
            let delay = crate::ionex::klobuchar_unchecked(
                &crate::ionex::KlobucharParams {
                    alpha: coefficients.alpha,
                    beta: coefficients.beta,
                },
                geo,
                azel[0],
                azel[1],
                config.gps_time_of_week_s,
                F_L1_HZ,
            );
            from_carrier(
                reference_hz,
                delay,
                square(delay * BROADCAST_IONOSPHERE_FACTOR),
            )
        }
    }
}

/// RTKLIB `tropcorr`: the troposphere delay and its variance, or the delay of
/// [`TroposphereModel::SaastamoinenNiell`] where the inputs select it.
fn troposphere(config: &EstposConfig<'_>, geo: Wgs84Geodetic, elevation: f64) -> (f64, f64) {
    let inputs = config.inputs;
    if !inputs.corrections.troposphere {
        return (0.0, square(UNCORRECTED_TROPOSPHERE_ERROR_M));
    }
    let variance = square(TROPOSPHERE_MODEL_ERROR_M / (libm::sin(elevation) + 0.1));
    let model = match config.atmosphere {
        Atmosphere::Rtklib => TroposphereModel::Rtklib,
        Atmosphere::Inputs(_) => inputs.troposphere_model,
    };
    let delay = match model {
        TroposphereModel::Rtklib => {
            crate::tropo::rtklib_tropmodel_m(elevation, geo, RTKLIB_TROPOSPHERE_RELATIVE_HUMIDITY)
        }
        TroposphereModel::SaastamoinenNiell => {
            super::saastamoinen_niell_m(elevation, geo, inputs.met.for_solve(), inputs.day_of_year)
        }
    };
    (delay, variance)
}

fn square(x: f64) -> f64 {
    x * x
}
