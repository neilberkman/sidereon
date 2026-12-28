//! Code-differential GNSS (DGPS) pseudorange corrections.
//!
//! This module owns the language-independent DGNSS modeling that used to live
//! in Sidereon: base-station pseudorange correction generation, rover observation
//! pairing, and the direct corrected-observation SPP orchestration.

use std::collections::{BTreeMap, BTreeSet};

use crate::astro::math::vec3;
use crate::astro::time::{ExactEpoch, ExactEpochQuery};
use crate::constants::C_M_S;
use crate::id::GnssSatelliteId;
use crate::observables::{
    pseudorange_placed_state_with_group_delay, pseudorange_range_and_los,
    pseudorange_transmit_epoch_j2000_s, ObservableEphemerisSource, ObservablesError,
    ObservablesInputErrorKind, PlacedTransmitGeometry,
};
use crate::spp::{
    self, EphemerisSource, Observation, ReceiverSolution, SolveInputs, SolvePolicy,
    SolvePolicyError, SppError,
};
use crate::validate;

/// A single code pseudorange observation keyed by its RINEX/SP3 satellite token.
#[derive(Debug, Clone, PartialEq)]
pub struct CodeObservation {
    /// Satellite token, e.g. `"G21"`.
    pub satellite_id: String,
    /// Measured pseudorange in meters.
    pub pseudorange_m: f64,
}

impl CodeObservation {
    /// Construct a pseudorange observation from a satellite token and range.
    pub fn new(satellite_id: impl Into<String>, pseudorange_m: f64) -> Self {
        Self {
            satellite_id: satellite_id.into(),
            pseudorange_m,
        }
    }
}

/// Result of applying base corrections to rover observations.
#[derive(Debug, Clone, PartialEq)]
pub struct AppliedCorrections {
    /// Corrected rover pseudoranges, in rover-observation order.
    pub corrected: Vec<CodeObservation>,
    /// Rover satellite tokens that had no matching correction, in rover order.
    pub dropped: Vec<String>,
}

/// DGNSS rover solve output.
#[derive(Debug, Clone)]
pub struct PositionSolution {
    /// Corrected rover SPP solution.
    pub solution: ReceiverSolution,
    /// Rover minus base ECEF vector in meters.
    pub baseline_vector_m: [f64; 3],
    /// Baseline length in meters.
    pub baseline_m: f64,
    /// Rover satellite tokens without matching base correction.
    pub dropped_sats: Vec<String>,
}

/// Error from the DGNSS position orchestration.
#[derive(Debug, Clone)]
pub enum DgnssError {
    /// A public DGNSS input was malformed, non-finite, or outside its physical
    /// domain.
    InvalidInput {
        /// The invalid input field.
        field: &'static str,
        /// The validation failure category.
        reason: &'static str,
    },
    /// Corrected-observation SPP solve failed.
    Spp(SppError),
    /// The ephemeris source refused a base satellite's state because producing
    /// it reads UT1 outside the UT1 table under a strict UT1 policy. The
    /// corrections fail rather than skipping that satellite.
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

impl core::fmt::Display for DgnssError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid DGNSS input {field}: {reason}")
            }
            Self::Spp(err) => write!(f, "{err}"),
            Self::Ut1OutsideCoverage(reason) => {
                write!(
                    f,
                    "the ephemeris source refused a base satellite state: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for DgnssError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spp(err) => Some(err),
            Self::InvalidInput { .. } | Self::Ut1OutsideCoverage(_) => None,
        }
    }
}

impl From<SppError> for DgnssError {
    fn from(value: SppError) -> Self {
        Self::Spp(value)
    }
}

/// Error from [`solve_position_with_policy`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum DgnssPolicyError {
    /// The corrections or the solution assembly failed, as in [`solve_position`].
    Dgnss(DgnssError),
    /// The rover solve failed, or the policy refused its fix.
    Rover(SolvePolicyError),
}

impl core::fmt::Display for DgnssPolicyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Dgnss(error) => write!(f, "{error}"),
            Self::Rover(error) => write!(f, "rover solve: {error}"),
        }
    }
}

impl std::error::Error for DgnssPolicyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dgnss(error) => Some(error),
            Self::Rover(error) => Some(error),
        }
    }
}

impl From<DgnssError> for DgnssPolicyError {
    fn from(error: DgnssError) -> Self {
        Self::Dgnss(error)
    }
}

/// Compute per-satellite pseudorange corrections from a surveyed base station.
///
/// The correction is `PRC = pr_base - (range_base - c * sat_clock)`, with the
/// range and satellite clock formed as the SPP model forms them and as RTKLIB
/// `zdres` forms them for a base station: the transmission epoch placed from the
/// base pseudorange as RTKLIB `satposs` places it, the `geodist` range with the
/// Sagnac term, and the satellite clock at that epoch less the source's
/// single-frequency group delay. Observations with malformed satellite
/// tokens or unavailable orbit/clock data are skipped, matching Sidereon'
/// historical "cannot correct this satellite" behavior. Duplicate base
/// observations that parse to the same satellite (including distinct token
/// spellings such as `"G05"` and `"G5"`) fail with
/// [`DgnssError::InvalidInput`] regardless of input order. A state the source
/// refuses because producing it reads UT1 outside the UT1 table under a strict
/// UT1 policy is not skipped: it fails with [`DgnssError::Ut1OutsideCoverage`].
/// [`pseudorange_corrections_validated`] also reports a departure accepted
/// under a permissive policy.
///
/// A precise product is read up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn pseudorange_corrections(
    source: &dyn ObservableEphemerisSource,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    t_rx_j2000_s: f64,
) -> Result<BTreeMap<String, f64>, DgnssError> {
    pseudorange_corrections_validated(source, base_position_m, base_observations, t_rx_j2000_s)
        .map(|corrections| corrections.value)
}

/// [`pseudorange_corrections`] with the first UT1 departure the source
/// accepted, under a permissive UT1 policy, while producing a base satellite
/// state, in [`Validated::degraded`](crate::astro::time::Validated::degraded).
///
/// A precise product is read up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn pseudorange_corrections_validated(
    source: &dyn ObservableEphemerisSource,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    t_rx_j2000_s: f64,
) -> Result<crate::astro::time::Validated<BTreeMap<String, f64>>, DgnssError> {
    let tracked = spp::Ut1Tracked::new(source);
    let corrections =
        tracked_pseudorange_corrections(&tracked, base_position_m, base_observations, t_rx_j2000_s);
    if let Some(reason) = tracked.refusal() {
        return Err(DgnssError::Ut1OutsideCoverage(reason));
    }
    Ok(crate::astro::time::Validated {
        value: corrections?,
        degraded: tracked.departure(),
    })
}

fn tracked_pseudorange_corrections(
    source: &dyn ObservableEphemerisSource,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    t_rx_j2000_s: f64,
) -> Result<BTreeMap<String, f64>, DgnssError> {
    validate_base_position(base_position_m)?;
    validate::finite(t_rx_j2000_s, "t_rx_j2000_s").map_err(dgnss_invalid_input)?;
    validate_base_observations(base_observations)?;

    let mut corrections = BTreeMap::new();
    for obs in base_observations {
        let pseudorange_m = obs.pseudorange_m;
        let Some(sat) = sat_from_token(&obs.satellite_id) else {
            continue;
        };
        // The base pseudorange places its transmission epoch as RTKLIB `satposs` places
        // it, and the state there is ranged with `geodist`, as RTKLIB `zdres` models a
        // base station.
        let (pred, group_delay) =
            match base_transmit_geometry(source, sat, base_position_m, t_rx_j2000_s, pseudorange_m)
            {
                Ok(placed) => placed,
                Err(ObservablesError::InvalidInput { field, kind }) => {
                    return Err(invalid_observable_input(field, kind));
                }
                Err(ObservablesError::Ephemeris(crate::Error::Ut1OutsideCoverage(reason))) => {
                    return Err(DgnssError::Ut1OutsideCoverage(reason));
                }
                Err(ObservablesError::Ephemeris(crate::Error::MissingBroadcastGroupDelay(_))) => {
                    return Err(DgnssError::InvalidInput {
                        field: "broadcast group delay for the selected code",
                        reason: "missing",
                    });
                }
                Err(_) => continue,
            };
        let Some(sat_clock_s) = pred.sat_clock_s else {
            continue;
        };
        let geometric_range_m =
            validate::finite(pred.geometric_range_m, "predicted.geometric_range_m")
                .map_err(dgnss_invalid_input)?;
        let sat_clock_s =
            validate::finite(sat_clock_s, "predicted.sat_clock_s").map_err(dgnss_invalid_input)?;
        // The predicted clock is RTKLIB's `satposs` clock, without the broadcast group
        // delay. The base pseudorange is single-frequency, and the rover is solved by the
        // SPP model, which takes the group delay from the clock; the base model takes it
        // the same way, so the correction carries none and the two stay consistent.
        // A product clock (SP3, RINEX CLK) takes the relativistic term RTKLIB `peph2pos`
        // applies for positioning, as the rover's SPP model applies it.
        // Where the term cannot be formed the satellite has no usable clock, as
        // `peph2pos` returns no state, and gets no correction.
        let sat_clock_s = match source.clock_relativity_s(sat, pred.transmit_time_j2000_s) {
            crate::spp::ClockRelativity::NotApplicable => sat_clock_s,
            crate::spp::ClockRelativity::Term(relativity_s) => sat_clock_s + relativity_s,
            crate::spp::ClockRelativity::Unavailable => continue,
        };
        let sat_clock_s = match group_delay {
            Some(group_delay_s) => sat_clock_s - group_delay_s,
            None => sat_clock_s,
        };
        let modeled_base_m =
            validate::finite(geometric_range_m - C_M_S * sat_clock_s, "modeled_base_m")
                .map_err(dgnss_invalid_input)?;
        let correction_m =
            validate::finite(pseudorange_m - modeled_base_m, "pseudorange_correction_m")
                .map_err(dgnss_invalid_input)?;
        corrections.insert(obs.satellite_id.clone(), correction_m);
    }
    Ok(corrections)
}

fn satposs_pseudorange_corrections<S: EphemerisSource + ?Sized>(
    source: &S,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    receive_epoch: &ExactEpochQuery,
    pseudorange_code: spp::PseudorangeCode,
) -> Result<BTreeMap<String, f64>, DgnssError> {
    validate_base_position(base_position_m)?;
    validate_base_observations(base_observations)?;

    let mut corrections = BTreeMap::new();
    for observation in base_observations {
        let pseudorange_m = observation.pseudorange_m;
        let Some(satellite) = sat_from_token(&observation.satellite_id) else {
            continue;
        };
        // RTKLIB `satposs`: `timeadd` of the flight time to the receive epoch, the
        // `ephclk` clock read there, and `timeadd` of that clock, each rounding the
        // fraction of a second, as the rover's codes are placed. A placement outside
        // signed 64-bit whole seconds leaves the satellite without a correction, as the
        // rover's row is rejected there.
        let Some(clock_epoch) =
            spp::RtklibPlacementClockEpoch::new(receive_epoch, pseudorange_m / C_M_S)
        else {
            continue;
        };
        let placement_clock_s = match source.try_transmit_epoch_clock_for_code_at_epoch_query(
            satellite,
            &clock_epoch.query,
            receive_epoch,
            pseudorange_code,
        ) {
            Ok(Some(clock)) => clock.value,
            Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                return Err(DgnssError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    reason: "missing",
                });
            }
            Ok(None) | Err(_) => continue,
        };
        validate::finite(placement_clock_s, "transmit epoch clock_s")
            .map_err(dgnss_invalid_input)?;
        let Some(transmit_epoch) = clock_epoch.transmit_epoch(placement_clock_s) else {
            continue;
        };
        let Some(state) = (match source.try_position_clock_code_delay_selected_at_epoch_query(
            satellite,
            &transmit_epoch,
            receive_epoch,
            pseudorange_code,
        ) {
            Ok(state) => state,
            Err(crate::Error::MissingBroadcastGroupDelay(_)) => {
                return Err(DgnssError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    reason: "missing",
                });
            }
            Err(_) => continue,
        }) else {
            continue;
        };
        let (satellite_position_m, satellite_clock_s, group_delay_s) = state.value;
        let satellite_clock_s = validate::finite(satellite_clock_s, "predicted.sat_clock_s")
            .map_err(dgnss_invalid_input)?;
        let relativity_s = match source.clock_relativity_for_state_at_epoch_query(
            satellite,
            &transmit_epoch,
            satellite_position_m,
        ) {
            spp::ClockRelativity::NotApplicable => 0.0,
            spp::ClockRelativity::Term(term_s) => {
                validate::finite(term_s, "predicted.sat_clock_s").map_err(dgnss_invalid_input)?;
                term_s
            }
            spp::ClockRelativity::Unavailable => continue,
        };
        let satellite_clock_s =
            validate::finite(satellite_clock_s + relativity_s, "predicted.sat_clock_s")
                .map_err(dgnss_invalid_input)?;
        let satellite_clock_s = match group_delay_s {
            Some(group_delay_s) => {
                let group_delay_s =
                    validate::finite(group_delay_s, "single_frequency_group_delay_s")
                        .map_err(dgnss_invalid_input)?;
                satellite_clock_s - group_delay_s
            }
            _ => satellite_clock_s,
        };
        let satellite_clock_s = validate::finite(satellite_clock_s, "predicted.sat_clock_s")
            .map_err(dgnss_invalid_input)?;
        let (geometric_range_m, _) =
            pseudorange_range_and_los(base_position_m, satellite_position_m, true)
                .map_err(dgnss_invalid_input)?;
        let modeled_base_m = validate::finite(
            geometric_range_m - C_M_S * satellite_clock_s,
            "modeled_base_m",
        )
        .map_err(dgnss_invalid_input)?;
        let correction_m =
            validate::finite(pseudorange_m - modeled_base_m, "pseudorange_correction_m")
                .map_err(dgnss_invalid_input)?;
        corrections.insert(observation.satellite_id.clone(), correction_m);
    }
    Ok(corrections)
}

/// Transmit-time geometry of a base pseudorange, with the single-frequency group delay of
/// the record it comes from: the transmission epoch placed from the pseudorange
/// ([`pseudorange_transmit_epoch_j2000_s`]) and the `geodist` range there with the Sagnac
/// term ([`crate::observables::pseudorange_transmit_geometry`]), the record selected at the
/// reception epoch as RTKLIB `satposs` selects it. The correction reads no local angle, so
/// a base at the geocentre, where the angles are undefined, still has one.
fn base_transmit_geometry(
    source: &dyn ObservableEphemerisSource,
    sat: GnssSatelliteId,
    base_position_m: [f64; 3],
    t_rx_j2000_s: f64,
    pseudorange_m: f64,
) -> Result<(PlacedTransmitGeometry, Option<f64>), ObservablesError> {
    let t_tx = pseudorange_transmit_epoch_j2000_s(source, sat, t_rx_j2000_s, pseudorange_m)?;
    pseudorange_placed_state_with_group_delay(
        source,
        sat,
        base_position_m,
        t_rx_j2000_s,
        t_tx,
        true,
    )
}

/// Apply base pseudorange corrections to rover observations by satellite.
///
/// Two tokens belong together if they name the same satellite, such as `"G05"`
/// and `"G5"`. A token that names no satellite belongs to the same text only. The
/// output keeps the tokens of the rover.
///
/// The output order follows the rover observation order. Corrections without a
/// rover observation are ignored; rover observations without a correction are
/// reported in `dropped`. Distinct correction keys that parse to the same
/// satellite (such as `"G05"` and `"G5"`) fail with
/// [`DgnssError::InvalidInput`].
pub fn apply_corrections(
    rover_observations: &[CodeObservation],
    corrections: &BTreeMap<String, f64>,
) -> Result<AppliedCorrections, DgnssError> {
    let mut by_satellite = BTreeMap::new();
    for (token, prc_m) in corrections {
        validate::finite(*prc_m, "pseudorange_correction_m").map_err(dgnss_invalid_input)?;
        if let Some(sat) = sat_from_token(token) {
            if by_satellite.insert(sat, prc_m).is_some() {
                return Err(DgnssError::InvalidInput {
                    field: "corrections",
                    reason: "duplicate satellite correction",
                });
            }
        }
    }

    let mut corrected = Vec::with_capacity(rover_observations.len());
    let mut dropped = Vec::new();
    for obs in rover_observations {
        let pseudorange_m =
            validate::finite_positive(obs.pseudorange_m, "rover_observation.pseudorange_m")
                .map_err(dgnss_invalid_input)?;
        let correction = match sat_from_token(&obs.satellite_id) {
            Some(sat) => by_satellite.get(&sat).copied(),
            None => corrections.get(&obs.satellite_id),
        };
        match correction {
            Some(prc_m) => {
                let corrected_pseudorange_m =
                    validate::finite_positive(pseudorange_m - prc_m, "corrected_pseudorange_m")
                        .map_err(dgnss_invalid_input)?;
                corrected.push(CodeObservation::new(
                    obs.satellite_id.clone(),
                    corrected_pseudorange_m,
                ));
            }
            None => dropped.push(obs.satellite_id.clone()),
        }
    }
    Ok(AppliedCorrections { corrected, dropped })
}

/// Compute DGNSS corrections, apply them to rover observations, and solve SPP.
///
/// `solve_inputs` supplies the receive-time scalars, initial guess, meteorology,
/// Klobuchar coefficients, and optional Huber configuration. Its observations
/// and atmospheric-correction flags are replaced: DGNSS solves the corrected
/// rover pseudoranges with ionosphere/troposphere disabled because the
/// differential already removed common path delays.
///
/// Base and rover states are queried through [`EphemerisSource`] at transmission
/// epochs placed from each receiver's own codes as RTKLIB `satposs` places them: the
/// flight time and then the placement clock are subtracted from the receive epoch by
/// two `timeadd` steps, each rounding the fraction of a second.
/// `solve_inputs.pseudorange_code` applies on both sides. Ionosphere-free code
/// uses the combined group delay for a BeiDou broadcast clock, and omits the
/// single-frequency group delay for the other constellations.
///
/// Each rover satellite's transmission epoch is placed from the rover's raw
/// pseudorange, as RTKLIB `rtkpos` calls `satposs` with the rover's own
/// observations; the corrected pseudorange forms only the residual. The correction
/// carries the base receiver clock, so placing from the corrected code would put each
/// satellite that clock's worth of its motion away from where the rover's signal left it.
///
/// Duplicate base observations that parse to the same satellite fail with
/// [`DgnssError::InvalidInput`] regardless of input order, and duplicate rover
/// observations fail with [`DgnssError::Spp`] carrying
/// [`SppError::DuplicateObservation`].
///
/// The fix has to be inside the limits of
/// [`SolutionValidationOptions::default`](crate::quality::SolutionValidationOptions),
/// or the solve fails with [`DgnssError::Spp`]; [`solve_position_with_policy`] takes
/// other limits.
///
/// A UT1 refusal fails the solve: [`DgnssError::Ut1OutsideCoverage`] for a
/// base satellite, [`SppError::Ut1OutsideCoverage`] for a rover satellite. A
/// departure accepted under a permissive UT1 policy, on either side, is
/// reported in the solution's
/// [`SolutionMetadata::ut1_degraded`](crate::spp::SolutionMetadata::ut1_degraded).
pub fn solve_position<S>(
    source: &S,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    rover_observations: &[CodeObservation],
    solve_inputs: SolveInputs,
    with_geodetic: bool,
) -> Result<PositionSolution, DgnssError>
where
    S: ObservableEphemerisSource + EphemerisSource,
{
    solve_position_with_policy(
        source,
        base_position_m,
        base_observations,
        rover_observations,
        solve_inputs,
        with_geodetic,
        SolvePolicy::default(),
    )
    .map_err(|error| match error {
        DgnssPolicyError::Dgnss(error) => error,
        DgnssPolicyError::Rover(error) => DgnssError::Spp(error.into_spp_error()),
    })
}

/// [`solve_position`] with the validation limits and coarse search of a
/// [`SolvePolicy`] for the rover solve, applied as
/// [`solve_with_policy`](crate::spp::solve_with_policy) applies them.
pub fn solve_position_with_policy<S>(
    source: &S,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    rover_observations: &[CodeObservation],
    solve_inputs: SolveInputs,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<PositionSolution, DgnssPolicyError>
where
    S: ObservableEphemerisSource + EphemerisSource,
{
    let tracked = spp::Ut1Tracked::new(source);
    let corrections = receive_epoch_corrections(
        &tracked,
        base_position_m,
        base_observations,
        solve_inputs.t_rx_j2000_s,
        solve_inputs.pseudorange_code,
    );
    if let Some(reason) = tracked.refusal() {
        return Err(DgnssError::Ut1OutsideCoverage(reason).into());
    }
    let corrections = corrections?;
    let correction_degradation = tracked.departure();
    let applied = apply_corrections(rover_observations, &corrections)?;
    let (rover_inputs, placement) =
        rover_solve_inputs(rover_observations, &applied.corrected, solve_inputs);

    let mut solution = spp::solve_placed(source, &rover_inputs, &placement, with_geodetic, policy)
        .map_err(DgnssPolicyError::Rover)?;
    // The rover solve reports its own departure; a base-correction departure
    // also shaped this position.
    solution.metadata.ut1_degraded = solution.metadata.ut1_degraded.or(correction_degradation);
    let (position_covariance, baseline_vector_m, baseline_m) =
        differential_covariance_and_baseline(
            solution.position.as_array(),
            solution.position_covariance.ecef_m2,
            base_position_m,
        )
        .ok_or(DgnssError::Spp(SppError::Singular(
            crate::astro::math::least_squares::SolveError::SingularJacobian,
        )))?;
    solution.position_covariance = position_covariance;

    Ok(PositionSolution {
        solution,
        baseline_vector_m,
        baseline_m,
        dropped_sats: applied.dropped,
    })
}

/// The single-point inputs of a differential rover: `solve_inputs` with the corrected
/// rover code as its observations and the atmospheric corrections off, and the rover's
/// raw code by satellite, which places each satellite.
fn rover_solve_inputs(
    rover_observations: &[CodeObservation],
    corrected: &[CodeObservation],
    mut solve_inputs: SolveInputs,
) -> (SolveInputs, BTreeMap<GnssSatelliteId, f64>) {
    solve_inputs.observations = corrected
        .iter()
        .filter_map(|obs| {
            sat_from_token(&obs.satellite_id).map(|satellite_id| Observation {
                satellite_id,
                pseudorange_m: obs.pseudorange_m,
            })
        })
        .collect();
    solve_inputs.corrections = spp::Corrections::NONE;
    let placement = rover_observations
        .iter()
        .filter_map(|obs| {
            sat_from_token(&obs.satellite_id).map(|satellite_id| (satellite_id, obs.pseudorange_m))
        })
        .collect();
    (solve_inputs, placement)
}

/// The covariance and baseline of a differential rover at `position_m` whose
/// single-point covariance is `ecef_m2`. Both covariance blocks are doubled. The
/// local block is rotated at the rover's geodetic position in the single-point
/// solve's frame. The baseline is the rover-minus-base vector and its length.
/// `None` where the covariance cannot be rotated or any doubled covariance or
/// baseline component overflows binary64.
fn differential_covariance_and_baseline(
    position_m: [f64; 3],
    ecef_m2: [[f64; 3]; 3],
    base_position_m: [f64; 3],
) -> Option<(crate::dop::PositionCovariance, [f64; 3], f64)> {
    let geodetic = crate::estimation::substrate::frames::geodetic_from_ecef(
        spp::SppModelRecipe::reference().frame,
        position_m,
    );
    let enu_m2 = crate::dop::rotate_covariance_ecef_to_enu_m2(ecef_m2, geodetic).ok()?;
    let mut covariance = crate::dop::PositionCovariance { ecef_m2, enu_m2 };
    scale_position_covariance(&mut covariance, 2.0);
    if !covariance
        .ecef_m2
        .iter()
        .chain(covariance.enu_m2.iter())
        .flatten()
        .all(|v| v.is_finite())
    {
        return None;
    }
    let baseline_vector_m = vec3::sub3(position_m, base_position_m);
    if !baseline_vector_m.iter().all(|v| v.is_finite()) {
        return None;
    }
    let baseline_m = {
        let dot = vec3::dot3(baseline_vector_m, baseline_vector_m);
        if dot.is_normal() || (dot == 0.0 && baseline_vector_m == [0.0; 3]) {
            dot.sqrt()
        } else {
            libm::hypot(
                libm::hypot(baseline_vector_m[0], baseline_vector_m[1]),
                baseline_vector_m[2],
            )
        }
    };
    if !baseline_m.is_finite() {
        return None;
    }
    Some((covariance, baseline_vector_m, baseline_m))
}

/// The base corrections [`solve_position`] applies to rover code received at the binary
/// epoch `t_rx_j2000_s`: each base pseudorange placed from itself by RTKLIB `satposs`'s
/// two `timeadd` steps, as the rover's codes are placed, and `pseudorange_code` taking
/// the single-frequency group delay or not, as for the rover.
///
/// A satellite whose state the source refuses is left without a correction; the caller
/// reads the refusal from the [`spp::Ut1Tracked`] view it passes as `source`.
pub(crate) fn receive_epoch_corrections<S: EphemerisSource + ?Sized>(
    source: &S,
    base_position_m: [f64; 3],
    base_observations: &[CodeObservation],
    t_rx_j2000_s: f64,
    pseudorange_code: spp::PseudorangeCode,
) -> Result<BTreeMap<String, f64>, DgnssError> {
    validate::finite(t_rx_j2000_s, "t_rx_j2000_s").map_err(dgnss_invalid_input)?;
    let receive_epoch =
        ExactEpoch::from_binary_j2000_seconds(t_rx_j2000_s).ok_or(DgnssError::InvalidInput {
            field: "t_rx_j2000_s",
            reason: "out of range",
        })?;
    satposs_pseudorange_corrections(
        source,
        base_position_m,
        base_observations,
        &receive_epoch,
        pseudorange_code,
    )
}

fn scale_position_covariance(covariance: &mut crate::dop::PositionCovariance, scale: f64) {
    for row in 0..3 {
        for col in 0..3 {
            covariance.ecef_m2[row][col] *= scale;
            covariance.enu_m2[row][col] *= scale;
        }
    }
}

fn sat_from_token(token: &str) -> Option<GnssSatelliteId> {
    token.parse::<GnssSatelliteId>().ok()
}

fn validate_base_position(base_position_m: [f64; 3]) -> Result<(), DgnssError> {
    const FIELDS: [&str; 3] = [
        "base_position_m[0]",
        "base_position_m[1]",
        "base_position_m[2]",
    ];
    for (value, field) in base_position_m.into_iter().zip(FIELDS) {
        validate::finite(value, field).map_err(dgnss_invalid_input)?;
    }
    Ok(())
}

fn validate_base_observations(base_observations: &[CodeObservation]) -> Result<(), DgnssError> {
    for obs in base_observations {
        validate::finite_positive(obs.pseudorange_m, "base_observation.pseudorange_m")
            .map_err(dgnss_invalid_input)?;
    }
    let mut seen = BTreeSet::new();
    for obs in base_observations {
        if let Some(sat) = sat_from_token(&obs.satellite_id) {
            if !seen.insert(sat) {
                return Err(DgnssError::InvalidInput {
                    field: "base_observations",
                    reason: "duplicate satellite observation",
                });
            }
        }
    }
    Ok(())
}

fn dgnss_invalid_input(error: validate::FieldError) -> DgnssError {
    DgnssError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

fn invalid_observable_input(field: &'static str, kind: ObservablesInputErrorKind) -> DgnssError {
    DgnssError::InvalidInput {
        field,
        reason: observable_input_reason(kind),
    }
}

fn observable_input_reason(kind: ObservablesInputErrorKind) -> &'static str {
    match kind {
        ObservablesInputErrorKind::NonFinite => "not finite",
        ObservablesInputErrorKind::NotPositive => "not positive",
        ObservablesInputErrorKind::Negative => "negative",
        ObservablesInputErrorKind::OutOfRange => "out of range",
        ObservablesInputErrorKind::Missing => "missing",
        ObservablesInputErrorKind::FloatParse => "invalid float",
        ObservablesInputErrorKind::IntParse => "invalid integer",
        ObservablesInputErrorKind::InvalidCivilDate => "invalid civil date",
        ObservablesInputErrorKind::InvalidCivilTime => "invalid civil time",
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod rover_tests;

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;
    use crate::astro::time::Validated;
    use crate::measurement_oracle::{bits, fixture, number, numbers};
    use crate::observables::ObservableState;
    use crate::spp::PositionClockGroupDelay;

    const POLE: [f64; 3] = [0.0, 0.0, 6_378_137.0];
    const TIED_SATELLITE: [f64; 3] = [25_165_824.0, 0.25, 6_378_137.25];

    struct FixedState {
        position: [f64; 3],
        placement_clock: f64,
        clock: f64,
        relativity: spp::ClockRelativity,
        group_delay_s: Option<f64>,
        scalar_epochs: Option<[u64; 2]>,
    }

    impl ObservableEphemerisSource for FixedState {
        fn observable_state_at_j2000_s(
            &self,
            _: GnssSatelliteId,
            epoch: f64,
        ) -> Result<ObservableState, ObservablesError> {
            if let Some([_, transmit]) = self.scalar_epochs {
                assert_eq!(epoch.to_bits(), transmit);
            }
            Ok(ObservableState {
                position_ecef_m: self.position,
                clock_s: Some(self.clock),
            })
        }

        fn clock_relativity_s(&self, _: GnssSatelliteId, _: f64) -> spp::ClockRelativity {
            self.relativity
        }

        fn single_frequency_group_delay_s(&self, _: GnssSatelliteId, _: f64) -> Option<f64> {
            self.group_delay_s
        }

        fn try_observable_transmit_epoch_clock_s(
            &self,
            _: GnssSatelliteId,
            epoch: f64,
            _: f64,
        ) -> Result<Validated<Option<f64>>, ObservablesError> {
            if let Some([clock, _]) = self.scalar_epochs {
                assert_eq!(epoch.to_bits(), clock);
            }
            Ok(Validated::ok(Some(self.placement_clock)))
        }
    }

    impl EphemerisSource for FixedState {
        fn position_clock_at_j2000_s(&self, _: GnssSatelliteId, _: f64) -> Option<([f64; 3], f64)> {
            Some((self.position, self.clock))
        }

        fn clock_relativity_s(&self, _: GnssSatelliteId, _: f64) -> spp::ClockRelativity {
            self.relativity
        }

        fn try_transmit_epoch_clock_at_epoch_query(
            &self,
            _: GnssSatelliteId,
            _: &ExactEpochQuery,
            _: &ExactEpochQuery,
        ) -> Result<Option<Validated<f64>>, crate::Error> {
            Ok(Some(Validated::ok(self.placement_clock)))
        }
    }

    fn check_base_routes(base: [f64; 3], position: [f64; 3], expected: Option<u64>) {
        let source = FixedState {
            position,
            placement_clock: 0.0,
            clock: 0.0,
            relativity: spp::ClockRelativity::NotApplicable,
            group_delay_s: None,
            scalar_epochs: None,
        };
        let code = [CodeObservation::new("G21", 1.0)];
        let placed = satposs_pseudorange_corrections(
            &source,
            base,
            &code,
            &ExactEpoch::J2000.query(),
            spp::PseudorangeCode::SingleFrequency,
        );
        let scalar = pseudorange_corrections(&source, base, &code, 0.0);
        let validated = pseudorange_corrections_validated(&source, base, &code, 0.0);
        for result in [placed, scalar, validated.map(|v| v.value)] {
            if let Some(bits) = expected {
                assert_eq!(result.unwrap()["G21"].to_bits(), bits);
            } else {
                assert!(
                    matches!(result, Err(DgnssError::InvalidInput { .. })),
                    "{result:?}"
                );
            }
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponent
    fn both_base_routes_recover_a_range_with_an_overflowing_square() {
        let range = 2.0_f64.powi(512);
        // One meter is smaller than half the spacing below the range.
        check_base_routes([0.0; 3], [range, 0.0, 0.0], Some((-range).to_bits()));
    }

    /// A base code whose `timeadd` placement leaves signed 64-bit whole seconds, before
    /// or after the placement clock, gets no correction, as the rover's row is rejected
    /// there.
    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponent
    fn base_placement_outside_whole_seconds_leaves_no_correction() {
        let code = [CodeObservation::new("G21", 20_000_000.0)];
        for (receive, placement_clock) in [
            // The flight time needs a carry of -1 from the least whole second.
            (ExactEpoch::new(i64::MIN, 0).unwrap().query(), 0.0),
            // The placement clock needs a carry of -2^64.
            (ExactEpoch::J2000.query(), 2.0_f64.powi(64)),
        ] {
            let source = FixedState {
                position: [26_000_000.0, 0.0, 0.0],
                placement_clock,
                clock: 0.0,
                relativity: spp::ClockRelativity::NotApplicable,
                group_delay_s: None,
                scalar_epochs: None,
            };
            let corrections = satposs_pseudorange_corrections(
                &source,
                [6_378_137.0, 0.0, 0.0],
                &code,
                &receive,
                spp::PseudorangeCode::SingleFrequency,
            )
            .unwrap();
            assert!(corrections.is_empty(), "{corrections:?}");
        }
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn scalar_base_correction_uses_placement_without_a_flight_time() {
        let source = FixedState {
            position: [2.0_f64.powi(512), 0.0, 0.0],
            placement_clock: f64::MAX,
            clock: 0.0,
            relativity: spp::ClockRelativity::NotApplicable,
            group_delay_s: None,
            scalar_epochs: None,
        };
        let code = C_M_S * 2.0_f64.powi(971);
        let corrections = pseudorange_corrections(
            &source,
            [0.0; 3],
            &[CodeObservation::new("G21", code)],
            2.0_f64.powi(1023),
        )
        .unwrap();
        assert_eq!(corrections["G21"].to_bits(), code.to_bits());
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponent
    fn sagnac_preserves_cancelled_products() {
        // The determinant is A² - (A+d)(A-d) = d². At A = 2^550,
        // the distance is negligible beside the Sagnac term (regression lock).
        let a = 2.0_f64.powi(550);
        let d = a * f64::EPSILON;
        check_base_routes(
            [a - d, a, 0.0],
            [a, a + d, 0.0],
            Some(0xfb91_1dcc_e070_1260),
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponent
    fn sagnac_preserves_cancellation_with_the_uncorrected_distance() {
        let r = f64::from_bits(0x428d_e9ae_845f_ea5e);
        // Regression lock for 1 - 2^600 (1 - omega R / c).
        check_base_routes(
            [0.0, -r, 0.0],
            [2.0_f64.powi(600), -r, 0.0],
            Some(0xe1d5_9593_8b71_1f0b),
        );
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponent
    fn sagnac_rejects_an_unrepresentable_corrected_range() {
        let a = 2.0_f64.powi(600);
        let d = a * f64::EPSILON;
        check_base_routes([a - d, a, 0.0], [a, a + d, 0.0], None);
    }

    #[test]
    #[allow(clippy::disallowed_methods)] // literal exponents
    fn base_corrections_need_only_the_corrected_range_and_direction() {
        let x = 2.0_f64.powi(1023);
        let y = 2.0_f64.powi(40);
        // Regression lock for 1 - (2^1024 - omega 2^1063 / c).
        check_base_routes([x, 0.0, 0.0], [-x, y, 0.0], Some(0xffeb_b88c_c7e3_fb68));
        let (_, los) = pseudorange_range_and_los([x, 0.0, 0.0], [-x, y, 0.0], true).unwrap();
        assert_eq!(los, [-1.0, 2.0_f64.powi(-984), 0.0]);
    }

    #[test]
    fn coincident_base_and_satellite_have_no_direction() {
        check_base_routes(POLE, POLE, None);
    }

    #[test]
    fn tied_range_matches_rtklib_geodist_and_rescode_on_both_routes() {
        let fixture = fixture();
        let [expected_range, correction] = numbers(&fixture["measurements"]["tied_range_residual"]);
        let source = FixedState {
            position: TIED_SATELLITE,
            placement_clock: 0.0,
            clock: 0.0,
            relativity: spp::ClockRelativity::NotApplicable,
            group_delay_s: None,
            scalar_epochs: None,
        };
        let code = CodeObservation::new("G21", 25_165_824.0);
        let sat = sat_from_token(&code.satellite_id).unwrap();
        let geometry = base_transmit_geometry(&source, sat, POLE, 0.0, code.pseudorange_m)
            .unwrap()
            .0;
        assert_eq!(
            geometry.geometric_range_m.to_bits(),
            expected_range.to_bits()
        );
        assert_eq!(
            pseudorange_corrections(&source, POLE, core::slice::from_ref(&code), 0.0).unwrap()
                ["G21"]
                .to_bits(),
            correction.to_bits()
        );
        let placed = satposs_pseudorange_corrections(
            &source,
            POLE,
            &[code],
            &ExactEpoch::J2000.query(),
            spp::PseudorangeCode::SingleFrequency,
        )
        .unwrap();
        assert_eq!(placed.len(), 1);
        assert_eq!(placed["G21"].to_bits(), correction.to_bits());
        assert_eq!(
            (25_165_824.0 - placed["G21"]).to_bits(),
            expected_range.to_bits()
        );
    }

    struct ExactTrace<'a> {
        state: &'a FixedState,
        receive: crate::astro::time::RtklibEpoch,
        clock_epoch: (i64, u64),
        transmit_epoch: (i64, u64),
    }

    /// The whole seconds and fraction bits of `epoch`, which must be exactly their sum.
    fn time_bits(epoch: &ExactEpochQuery) -> (i64, u64) {
        let split = crate::astro::time::RtklibEpoch::from_epoch_query(epoch).unwrap();
        assert_eq!(split.into_epoch_query().as_ref(), Some(epoch));
        let (whole, fraction) = split.parts();
        (whole, fraction.to_bits())
    }

    impl EphemerisSource for ExactTrace<'_> {
        fn position_clock_at_j2000_s(&self, _: GnssSatelliteId, _: f64) -> Option<([f64; 3], f64)> {
            panic!("expected exact query")
        }

        fn try_transmit_epoch_clock_at_epoch_query(
            &self,
            _: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            select: &ExactEpochQuery,
        ) -> Result<Option<Validated<f64>>, crate::Error> {
            let (whole, fraction) = self.receive.parts();
            assert_eq!(time_bits(select), (whole, fraction.to_bits()));
            assert_eq!(time_bits(epoch), self.clock_epoch);
            Ok(Some(Validated::ok(self.state.placement_clock)))
        }

        fn try_position_clock_group_delay_selected_at_epoch_query(
            &self,
            _: GnssSatelliteId,
            epoch: &ExactEpochQuery,
            select: &ExactEpochQuery,
        ) -> Result<Option<Validated<PositionClockGroupDelay>>, crate::Error> {
            let (whole, fraction) = self.receive.parts();
            assert_eq!(time_bits(select), (whole, fraction.to_bits()));
            assert_eq!(time_bits(epoch), self.transmit_epoch);
            Ok(Some(Validated::ok((
                self.state.position,
                self.state.clock,
                self.state.group_delay_s,
            ))))
        }

        fn clock_relativity_s(&self, _: GnssSatelliteId, _: f64) -> spp::ClockRelativity {
            self.state.relativity
        }
    }

    #[test]
    fn broadcast_and_product_clock_routes_match_rtklib_rescode() {
        use serde_json::Value;
        let fixture = fixture();
        let time = |value: &Value| (value[0].as_i64().unwrap(), bits(&value[1]));
        for (i, row) in fixture["measurements"]["dgnss"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let (whole, fraction) = time(&row["receive"]);
            let receive =
                crate::astro::time::RtklibEpoch::new(whole, f64::from_bits(fraction)).unwrap();
            let [x, y, z, _, _, _] = numbers(&row["state"]);
            let [code, placement_clock, raw_clock, corrected_clock, range] =
                numbers(&row["code_placement_raw_corrected_range"]);
            let clock = receive.checked_add_seconds(-code / C_M_S).unwrap();
            let transmit = clock.checked_add_seconds(-placement_clock).unwrap();
            for (epoch, key) in [(clock, "clock_epoch"), (transmit, "transmit_epoch")] {
                let (whole, fraction) = epoch.parts();
                assert_eq!((whole, fraction.to_bits()), time(&row[key]));
            }
            let sat = row["sat"].as_str().unwrap();
            let observations = [CodeObservation::new(sat, code)];
            let base = numbers(&row["base"]);
            let mut variants = vec![
                (
                    spp::ClockRelativity::NotApplicable,
                    None,
                    bits(&row["raw_clock_residual"]),
                ),
                (
                    spp::ClockRelativity::Term(corrected_clock - raw_clock),
                    None,
                    bits(&row["residual"]),
                ),
            ];
            if let Some(tgd) = row.get("tgd_s").map(number) {
                // Regression lock for the DGNSS clock adjustment. The code-side
                // adjustment in rescode has a different binary64 residual.
                const CLOCK_SIDE_TGD_BITS: u64 = 0x4144_47fb_993f_8a20;
                assert_ne!(CLOCK_SIDE_TGD_BITS, bits(&row["tgd_residual"]));
                variants.push((
                    spp::ClockRelativity::NotApplicable,
                    Some(tgd),
                    CLOCK_SIDE_TGD_BITS,
                ));
            }
            for (relativity, group_delay_s, expected) in variants {
                let source = FixedState {
                    position: [x, y, z],
                    placement_clock,
                    clock: raw_clock,
                    relativity,
                    group_delay_s,
                    // Regression locks for sequential subtraction from a binary64 epoch.
                    scalar_epochs: Some(
                        [
                            [0x41c3_4352_bffd_fc1f, 0x41c3_4352_bffd_fb99],
                            [0x41c3_42a9_fffd_fc1f, 0x41c3_42a9_fffd_fb9d],
                        ][i],
                    ),
                };
                let scalar_receive = whole as f64 + f64::from_bits(fraction);
                let geometry = base_transmit_geometry(
                    &source,
                    sat_from_token(sat).unwrap(),
                    base,
                    scalar_receive,
                    code,
                )
                .unwrap()
                .0;
                assert_eq!(geometry.geometric_range_m.to_bits(), range.to_bits());
                let map =
                    pseudorange_corrections(&source, base, &observations, scalar_receive).unwrap();
                assert_eq!(map.len(), 1);
                assert_eq!(map[sat].to_bits(), expected, "public map {sat}");
                let scalar =
                    pseudorange_corrections_validated(&source, base, &observations, scalar_receive)
                        .unwrap();
                assert_eq!(scalar.value.len(), 1);
                assert_eq!(scalar.value[sat].to_bits(), expected, "scalar {sat}");
                // The base is queried where RTKLIB `satposs` places it.
                let trace = ExactTrace {
                    state: &source,
                    receive,
                    clock_epoch: time(&row["clock_epoch"]),
                    transmit_epoch: time(&row["transmit_epoch"]),
                };
                let placed = satposs_pseudorange_corrections(
                    &trace,
                    base,
                    &observations,
                    &receive.into_epoch_query().unwrap(),
                    spp::PseudorangeCode::SingleFrequency,
                )
                .unwrap();
                assert_eq!(placed.len(), 1);
                assert_eq!(placed[sat].to_bits(), expected, "placed {sat}");
                let ionosphere_free = satposs_pseudorange_corrections(
                    &trace,
                    base,
                    &observations,
                    &receive.into_epoch_query().unwrap(),
                    spp::PseudorangeCode::IonosphereFree,
                )
                .unwrap();
                if group_delay_s.is_some() {
                    assert_eq!(
                        ionosphere_free[sat].to_bits(),
                        bits(&row["raw_clock_residual"])
                    );
                } else {
                    assert_eq!(ionosphere_free[sat].to_bits(), expected);
                }
            }
        }
    }

    #[test]
    fn differential_covariance_and_baseline_rejects_overflow_and_recovers_large_baseline() {
        let diag = [
            [1.0e308, 0.0, 0.0],
            [0.0, 1.0e308, 0.0],
            [0.0, 0.0, 1.0e308],
        ];
        // Doubling 1e308 overflows binary64 and must not return Ok with inf.
        assert!(differential_covariance_and_baseline(POLE, diag, POLE).is_none());

        // Opposite-sign extreme coordinates whose difference overflows binary64.
        assert!(differential_covariance_and_baseline(
            [1.0e308, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [-1.0e308, 0.0, 0.0],
        )
        .is_none());

        // Finite baseline vector whose squared norm overflows binary64 has
        // exact representable length 1.5e154 m.
        let (_, vec, norm) = differential_covariance_and_baseline(
            [0.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [-1.5e154, 0.0, 0.0],
        )
        .expect("representable baseline length");
        assert_eq!(vec, [1.5e154, 0.0, 0.0]);
        assert_eq!(norm.to_bits(), 1.5e154_f64.to_bits());

        // Small nonzero baseline whose squared norm underflows to zero or
        // subnormal keeps exact length rather than underflowing to 0.0 or
        // losing subnormal precision.
        let (_, small_vec, small_norm) = differential_covariance_and_baseline(
            [0.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [-1.0e-200, 0.0, 0.0],
        )
        .expect("small nonzero baseline length");
        assert_eq!(small_vec, [1.0e-200, 0.0, 0.0]);
        assert_eq!(small_norm.to_bits(), 1.0e-200_f64.to_bits());

        let sub_sq = libm::scalbn(1.5, -537);
        let (_, sub_vec, sub_norm) = differential_covariance_and_baseline(
            [sub_sq, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0, 0.0, 0.0],
        )
        .expect("subnormal-square baseline length");
        assert_eq!(sub_vec, [sub_sq, 0.0, 0.0]);
        assert_eq!(sub_norm.to_bits(), sub_sq.to_bits());

        let (_, zero_vec, zero_norm) = differential_covariance_and_baseline(
            [0.0, 0.0, 0.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [0.0, 0.0, 0.0],
        )
        .expect("zero baseline length");
        assert_eq!(zero_vec, [0.0, 0.0, 0.0]);
        assert_eq!(zero_norm.to_bits(), 0.0_f64.to_bits());
    }
}
