//! Static reference-station solve from paired rover/reference RINEX arcs.
//!
//! This module composes existing language-independent pieces: RINEX SPP epoch
//! assembly, code-DGNSS pseudorange corrections, stacked static SPP, and the RTK
//! RINEX arc builders/static carrier solver. It returns a station coordinate
//! with a covariance from the final normal equations, not from epoch scatter.

use std::collections::{BTreeMap, BTreeSet};

use crate::astro::math::netlib::pairwise_sum;
use crate::astro::math::vec3;
use crate::dgnss::{
    apply_corrections, receive_epoch_corrections, solve_position_with_policy, CodeObservation,
};
use crate::dop::rotate_covariance_ecef_to_enu_m2;
use crate::frame::{itrf_to_geodetic_radians, ItrfPositionM, Wgs84Geodetic};
use crate::id::GnssSatelliteId;
use crate::observables::ObservableEphemerisSource;
use crate::positioning::{
    spp_inputs_from_rinex_obs, EphemerisSource, RinexSppAssemblySource, RinexSppEpochInputs,
    RinexSppOptions, StaticEpoch, StaticSolution, StaticSolveOptions,
};
use crate::rinex::observations::{ObsEpochTime, RinexObs};
use crate::rtk_filter::{
    build_rinex_rtk_arc, IntegerStatus, RtkRinexArcOptions, RtkRinexUnresolvedCarrier,
    RtkStaticArcConfig, RtkStaticArcSolution,
};
use crate::spp::{Corrections, Observation, SolvePolicy, Ut1Tracked};
use crate::validate;

/// High-level solve mode selected for the reported station coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticReferenceStationMode {
    /// Code-DGNSS corrected pseudoranges stacked through the static SPP solver.
    CodeDgnss,
    /// Carrier RTK float baseline added to the surveyed reference coordinate.
    CarrierFloat,
    /// Carrier RTK integer-fixed baseline added to the surveyed reference coordinate.
    CarrierFixed,
}

/// Fix label for the reported station coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticReferenceFixStatus {
    /// Code-DGNSS solution; no carrier integer fix was attempted for the selected result.
    CodeDgnss,
    /// Carrier RTK float baseline.
    CarrierFloat,
    /// Carrier RTK integer-fixed baseline.
    CarrierFixed,
}

impl From<StaticReferenceFixStatus> for crate::fusion::GnssFixStatus {
    fn from(value: StaticReferenceFixStatus) -> Self {
        match value {
            StaticReferenceFixStatus::CodeDgnss => Self::Single,
            StaticReferenceFixStatus::CarrierFloat => Self::Float,
            StaticReferenceFixStatus::CarrierFixed => Self::Fixed,
        }
    }
}

/// Attempt status for one mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticReferenceModeStatus {
    /// The mode was enabled and solved.
    Solved,
    /// The mode was enabled but failed.
    Failed,
}

/// Position covariance for the returned station coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticReferenceStationCovariance {
    /// ECEF position covariance in square metres.
    pub position_ecef_m2: [[f64; 3]; 3],
    /// Local ENU position covariance in square metres.
    pub position_enu_m2: [[f64; 3]; 3],
}

/// Per-epoch diagnostic rollup for a solved mode.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticReferenceEpochDiagnostic {
    /// Mode that produced this diagnostic row.
    pub mode: StaticReferenceStationMode,
    /// Epoch index in the assembled solve input for this mode.
    pub epoch_index: usize,
    /// Satellites used by the epoch, sorted by the underlying solver.
    pub used_satellites: Vec<String>,
    /// Number of rejected satellites for code-DGNSS epochs.
    pub rejected_satellite_count: usize,
    /// Code residual RMS for the epoch, metres, when code rows are available.
    pub code_residual_rms_m: Option<f64>,
    /// Carrier residual RMS for the epoch, metres, when carrier rows are available.
    pub phase_residual_rms_m: Option<f64>,
    /// Total unweighted residual RMS for the epoch, metres.
    pub residual_rms_m: Option<f64>,
}

/// Report for a mode attempted by the wrapper.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticReferenceModeReport {
    /// Mode attempted.
    pub mode: StaticReferenceStationMode,
    /// Whether the mode solved or failed.
    pub status: StaticReferenceModeStatus,
    /// Solved epoch count or zero on failure.
    pub used_epochs: usize,
    /// Number of raw RINEX epochs skipped by the mode builder. A carrier mode
    /// whose arc was built reports its count even when the solve then failed.
    pub skipped_epochs: usize,
    /// Measurement rows used by the final solve, when known.
    pub used_measurements: usize,
    /// Failure detail, when the mode failed.
    pub error: Option<StaticReferenceModeError>,
    /// Carrier-phase measurements the carrier mode's RINEX arc left out of an
    /// epoch because their phase observable has no carrier frequency in the
    /// file's context, each naming the receiver, epoch, satellite and
    /// observable; see [`RtkRinexUnresolvedCarrier`]. A carrier mode whose arc
    /// was built reports them even when the solve then failed. Empty for the
    /// code-DGNSS mode, whose solve applies no carrier-dependent correction,
    /// and for a carrier mode whose arc could not be built.
    pub unresolved_carriers: Vec<RtkRinexUnresolvedCarrier>,
}

/// Typed failure detail for one attempted static reference-station mode.
#[derive(Debug, Clone, PartialEq)]
pub enum StaticReferenceModeError {
    /// RINEX/SPP input assembly failed before mode-specific solving.
    RinexAssembly {
        /// Observation side being assembled.
        side: &'static str,
        /// Source error text.
        reason: String,
    },
    /// Code-DGNSS reference and rover assemblies had no epoch in common.
    NoMatchedCodeEpochs,
    /// Code-DGNSS correction or single-epoch solve failed.
    CodeDgnss {
        /// Source error text.
        reason: String,
    },
    /// Multi-epoch static code solve failed.
    StaticSolve {
        /// Source error text.
        reason: String,
    },
    /// Carrier RTK arc construction failed.
    CarrierArc {
        /// Source error text.
        reason: String,
    },
    /// Carrier static RTK solve failed.
    CarrierSolve {
        /// Source error text.
        reason: String,
    },
    /// Frame, coordinate, or covariance conversion failed.
    Frame {
        /// Conversion field.
        field: &'static str,
        /// Source error text.
        reason: String,
    },
    /// Corrected code observations could not be applied or converted.
    CorrectedObservation {
        /// Source error text.
        reason: String,
    },
    /// A corrected satellite identifier could not be parsed back to a typed ID.
    InvalidCorrectedSatelliteId {
        /// Invalid satellite identifier text.
        satellite_id: String,
    },
    /// The ephemeris source refused a satellite state the mode read, because
    /// producing it reads UT1 outside the UT1 table under a strict UT1 policy.
    /// The mode fails rather than dropping that satellite.
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

impl core::fmt::Display for StaticReferenceModeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RinexAssembly { side, reason } => {
                write!(f, "{side} RINEX assembly failed: {reason}")
            }
            Self::NoMatchedCodeEpochs => f.write_str("no matched epochs"),
            Self::CodeDgnss { reason } => {
                write!(f, "code-DGNSS failed: {reason}")
            }
            Self::StaticSolve { reason } => {
                write!(f, "static code solve failed: {reason}")
            }
            Self::CarrierArc { reason } => {
                write!(f, "carrier RTK arc failed: {reason}")
            }
            Self::CarrierSolve { reason } => {
                write!(f, "carrier RTK solve failed: {reason}")
            }
            Self::Frame { field, reason } => {
                write!(f, "{field} conversion failed: {reason}")
            }
            Self::CorrectedObservation { reason } => {
                write!(f, "corrected observation failed: {reason}")
            }
            Self::InvalidCorrectedSatelliteId { satellite_id } => {
                write!(f, "invalid corrected satellite id {satellite_id}")
            }
            Self::Ut1OutsideCoverage(reason) => {
                write!(
                    f,
                    "the ephemeris source refused a satellite state: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for StaticReferenceModeError {}

/// Code-DGNSS static solve detail.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticReferenceCodeSolution {
    /// Solved rover/reference-station coordinate.
    pub position: ItrfPositionM,
    /// Geodetic coordinate when requested.
    pub geodetic: Option<Wgs84Geodetic>,
    /// Position covariance from the code-DGNSS normal equations.
    pub covariance: StaticReferenceStationCovariance,
    /// Multi-epoch static solution when the code path stacked more than one epoch.
    pub static_solution: Option<StaticSolution>,
    /// Baseline vector, rover minus reference, metres.
    pub baseline_vector_m: [f64; 3],
    /// Baseline length, metres.
    pub baseline_m: f64,
    /// Per-epoch diagnostic rollups.
    pub diagnostics: Vec<StaticReferenceEpochDiagnostic>,
    /// The first UT1 departure the ephemeris source accepted while producing
    /// a satellite state for this mode, under a permissive UT1 policy. `None`
    /// when every state was produced inside UT1 coverage or did not read UT1.
    pub ut1_degraded: Option<crate::astro::time::DegradeReason>,
}

/// Carrier RTK static solve detail.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticReferenceCarrierSolution {
    /// Solved rover/reference-station coordinate.
    pub position: ItrfPositionM,
    /// Geodetic coordinate when requested.
    pub geodetic: Option<Wgs84Geodetic>,
    /// Position covariance from the selected carrier baseline normal equations.
    pub covariance: StaticReferenceStationCovariance,
    /// Selected baseline vector, rover minus reference, metres.
    pub baseline_vector_m: [f64; 3],
    /// Baseline length, metres.
    pub baseline_m: f64,
    /// Integer ambiguity status from the fixed RTK solve.
    pub integer_status: IntegerStatus,
    /// Integer ratio from the fixed RTK solve, when a search ran.
    pub integer_ratio: Option<f64>,
    /// Full carrier static arc solution.
    pub rtk_solution: RtkStaticArcSolution,
    /// Per-epoch diagnostic rollups from the selected float/fixed residuals.
    pub diagnostics: Vec<StaticReferenceEpochDiagnostic>,
    /// The first UT1 departure the ephemeris source accepted while producing
    /// a satellite state for this mode, under a permissive UT1 policy. `None`
    /// when every state was produced inside UT1 coverage or did not read UT1.
    pub ut1_degraded: Option<crate::astro::time::DegradeReason>,
}

/// Final station solution returned by the RINEX wrapper.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticReferenceStationSolution {
    /// Selected mode used for the reported coordinate.
    pub mode: StaticReferenceStationMode,
    /// Reported fix status for the selected coordinate.
    pub fix_status: StaticReferenceFixStatus,
    /// Solved rover/reference-station coordinate.
    pub position: ItrfPositionM,
    /// Geodetic coordinate when requested.
    pub geodetic: Option<Wgs84Geodetic>,
    /// Position covariance for the reported coordinate.
    pub covariance: StaticReferenceStationCovariance,
    /// Baseline vector, rover minus reference, metres.
    pub baseline_vector_m: [f64; 3],
    /// Baseline length, metres.
    pub baseline_m: f64,
    /// Code-DGNSS solution detail when the mode was enabled and solved.
    pub code_solution: Option<StaticReferenceCodeSolution>,
    /// Carrier RTK solution detail when the mode was enabled and solved.
    pub carrier_solution: Option<StaticReferenceCarrierSolution>,
    /// Per-mode attempt reports.
    pub mode_reports: Vec<StaticReferenceModeReport>,
    /// Diagnostics for the selected mode.
    pub diagnostics: Vec<StaticReferenceEpochDiagnostic>,
    /// The selected mode's `ut1_degraded`: the first UT1 departure the
    /// ephemeris source accepted while producing a satellite state for the
    /// reported coordinate, under a permissive UT1 policy.
    pub ut1_degraded: Option<crate::astro::time::DegradeReason>,
}

/// Carrier RTK options for the RINEX station wrapper.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StaticReferenceCarrierRinexOptions {
    /// RINEX-to-RTK arc extraction options.
    pub arc_options: RtkRinexArcOptions,
    /// Static RTK solve configuration. The wrapper overwrites its base position
    /// and ambiguity scale maps from the function inputs and RINEX arc.
    pub static_config: RtkStaticArcConfig,
}

impl StaticReferenceCarrierRinexOptions {
    /// Build carrier RINEX options from the arc extraction and static solve
    /// configurations.
    #[must_use]
    pub const fn new(arc_options: RtkRinexArcOptions, static_config: RtkStaticArcConfig) -> Self {
        Self {
            arc_options,
            static_config,
        }
    }
}

/// RINEX wrapper options. `None` disables that mode.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StaticReferenceStationRinexOptions {
    /// Code-DGNSS RINEX/SPP assembly options.
    pub code_options: Option<RinexSppOptions>,
    /// Carrier RTK RINEX/static options.
    pub carrier_options: Option<StaticReferenceCarrierRinexOptions>,
    /// Whether to include geodetic coordinates in the selected and nested results.
    pub with_geodetic: bool,
    /// Limits the code-DGNSS solution has to meet, and the coarse search of its solve.
    pub code_policy: SolvePolicy,
}

impl StaticReferenceStationRinexOptions {
    /// Set [`Self::code_policy`].
    #[must_use]
    pub const fn with_code_policy(mut self, code_policy: SolvePolicy) -> Self {
        self.code_policy = code_policy;
        self
    }

    /// Build RINEX wrapper options from the optionally enabled modes.
    ///
    /// `None` disables the corresponding code or carrier mode.
    #[must_use]
    pub const fn new(
        code_options: Option<RinexSppOptions>,
        carrier_options: Option<StaticReferenceCarrierRinexOptions>,
        with_geodetic: bool,
    ) -> Self {
        Self {
            code_options,
            carrier_options,
            with_geodetic,
            code_policy: SolvePolicy::DEFAULT,
        }
    }

    /// Build options with both code-DGNSS and carrier RTK enabled.
    #[must_use]
    pub const fn code_and_carrier(
        code_options: RinexSppOptions,
        carrier_options: StaticReferenceCarrierRinexOptions,
        with_geodetic: bool,
    ) -> Self {
        Self {
            code_options: Some(code_options),
            carrier_options: Some(carrier_options),
            with_geodetic,
            code_policy: SolvePolicy::DEFAULT,
        }
    }

    /// Build options with only code-DGNSS enabled.
    #[must_use]
    pub const fn code_only(code_options: RinexSppOptions, with_geodetic: bool) -> Self {
        Self {
            code_options: Some(code_options),
            carrier_options: None,
            with_geodetic,
            code_policy: SolvePolicy::DEFAULT,
        }
    }

    /// Build options with only carrier RTK enabled.
    #[must_use]
    pub const fn carrier_only(
        carrier_options: StaticReferenceCarrierRinexOptions,
        with_geodetic: bool,
    ) -> Self {
        Self {
            code_options: None,
            carrier_options: Some(carrier_options),
            with_geodetic,
            code_policy: SolvePolicy::DEFAULT,
        }
    }
}

/// Error returned by [`solve_static_reference_station_rinex`].
#[derive(Debug, Clone, PartialEq)]
pub enum StaticReferenceStationError {
    /// Public input validation failed.
    InvalidInput {
        /// Invalid input field.
        field: &'static str,
        /// Validation reason.
        reason: &'static str,
    },
    /// Neither code-DGNSS nor carrier RTK mode was enabled.
    NoEnabledModes,
    /// Every enabled mode failed. Individual errors are carried in the reports.
    AllModesFailed {
        /// Reports for the failed modes.
        mode_reports: Vec<StaticReferenceModeReport>,
    },
}

impl core::fmt::Display for StaticReferenceStationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(
                    f,
                    "invalid static reference-station input {field}: {reason}"
                )
            }
            Self::NoEnabledModes => {
                f.write_str("static reference-station solve has no enabled modes")
            }
            Self::AllModesFailed { mode_reports } => {
                f.write_str("all static reference-station modes failed")?;
                for report in mode_reports {
                    if let Some(error) = &report.error {
                        write!(f, "; {}: {error}", mode_label(report.mode))?;
                    } else {
                        write!(f, "; {}: failed", mode_label(report.mode))?;
                    }
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for StaticReferenceStationError {}

/// Solve one rover/reference-station coordinate from paired reference and rover
/// RINEX observation files plus a known reference coordinate.
///
/// `reference_position_m` is the ECEF coordinate of the point represented by the
/// reference observations. The returned coordinate is the corresponding point
/// represented by the rover observations; caller-owned antenna marker/ARP
/// conversions should be applied consistently before and after this call.
///
/// The code mode pairs reference and rover epochs by their civil labels. Each matched
/// epoch is corrected as [`solve_position`](crate::dgnss::solve_position)
/// corrects one: the base corrections are
/// formed from the reference codes, and each rover satellite with a correction takes
/// its corrected code as its measurement while its raw rover code places it, as RTKLIB
/// `rtkpos` calls `satposs` with the rover's own observations. One matched epoch is
/// solved by [`solve_position`](crate::dgnss::solve_position); several are
/// stacked in the static solve.
pub fn solve_static_reference_station_rinex<S>(
    source: &S,
    reference_obs: &RinexObs,
    rover_obs: &RinexObs,
    reference_position_m: [f64; 3],
    options: &StaticReferenceStationRinexOptions,
) -> Result<StaticReferenceStationSolution, StaticReferenceStationError>
where
    S: EphemerisSource + ObservableEphemerisSource + RinexSppAssemblySource,
{
    validate::finite_vec3(reference_position_m, "reference_position_m")
        .map_err(static_reference_input_error)?;

    if options.code_options.is_none() && options.carrier_options.is_none() {
        return Err(StaticReferenceStationError::NoEnabledModes);
    }

    let mut reports = Vec::new();
    let code = match &options.code_options {
        Some(code_options) => match ut1_tracked_mode(source, |tracked| {
            solve_code_dgnss_static(
                tracked,
                reference_obs,
                rover_obs,
                reference_position_m,
                code_options,
                options.with_geodetic,
                options.code_policy,
            )
            .map(|solution| (solution, ()))
        })
        .map(|(mut solution, (), ut1_degraded)| {
            solution.ut1_degraded = ut1_degraded;
            solution
        }) {
            Ok(solution) => {
                reports.push(StaticReferenceModeReport {
                    mode: StaticReferenceStationMode::CodeDgnss,
                    status: StaticReferenceModeStatus::Solved,
                    used_epochs: solution.diagnostics.len(),
                    skipped_epochs: 0,
                    used_measurements: solution
                        .diagnostics
                        .iter()
                        .map(|row| row.used_satellites.len())
                        .sum(),
                    error: None,
                    unresolved_carriers: Vec::new(),
                });
                Some(solution)
            }
            Err(error) => {
                reports.push(failed_report(StaticReferenceStationMode::CodeDgnss, error));
                None
            }
        },
        None => None,
    };

    let carrier = match &options.carrier_options {
        Some(carrier_options) => {
            // What the arc builder left out, kept whether or not the solve that
            // follows succeeds.
            let mut arc_report = CarrierArcReport::default();
            match ut1_tracked_mode(source, |tracked| {
                solve_carrier_static(
                    tracked,
                    reference_obs,
                    rover_obs,
                    reference_position_m,
                    carrier_options,
                    options.with_geodetic,
                    &mut arc_report,
                )
                .map(|solution| (solution, ()))
            })
            .map(|(mut solution, (), ut1_degraded)| {
                solution.ut1_degraded = ut1_degraded;
                solution
            }) {
                Ok(solution) => {
                    reports.push(StaticReferenceModeReport {
                        mode: solution_mode_from_carrier(&solution),
                        status: StaticReferenceModeStatus::Solved,
                        used_epochs: solution.diagnostics.len(),
                        skipped_epochs: arc_report.skipped_epochs,
                        used_measurements: carrier_used_measurements(&solution),
                        error: None,
                        unresolved_carriers: arc_report.unresolved_carriers,
                    });
                    Some(solution)
                }
                Err(error) => {
                    let mut report = failed_report(StaticReferenceStationMode::CarrierFixed, error);
                    report.skipped_epochs = arc_report.skipped_epochs;
                    report.unresolved_carriers = arc_report.unresolved_carriers;
                    reports.push(report);
                    None
                }
            }
        }
        None => None,
    };

    let selected = select_solution(reference_position_m, code, carrier, reports)?;
    Ok(selected)
}

/// Run one mode reading `source` through a [`Ut1Tracked`] view. A UT1 refusal
/// anywhere in the mode fails it with [`StaticReferenceModeError::Ut1OutsideCoverage`],
/// taking precedence over the error or the reduced solution the missing state
/// led to; otherwise the mode's result is returned with the first accepted UT1
/// departure.
fn ut1_tracked_mode<S, T, U>(
    source: &S,
    mode: impl FnOnce(&Ut1Tracked<'_, S>) -> Result<(T, U), StaticReferenceModeError>,
) -> Result<(T, U, Option<crate::astro::time::DegradeReason>), StaticReferenceModeError>
where
    S: ?Sized,
{
    let tracked = Ut1Tracked::new(source);
    let result = mode(&tracked);
    if let Some(reason) = tracked.refusal() {
        return Err(StaticReferenceModeError::Ut1OutsideCoverage(reason));
    }
    result.map(|(solution, extra)| (solution, extra, tracked.departure()))
}

fn solve_code_dgnss_static<S>(
    source: &S,
    reference_obs: &RinexObs,
    rover_obs: &RinexObs,
    reference_position_m: [f64; 3],
    code_options: &RinexSppOptions,
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<StaticReferenceCodeSolution, StaticReferenceModeError>
where
    S: EphemerisSource + ObservableEphemerisSource + RinexSppAssemblySource,
{
    let reference_epochs =
        spp_inputs_from_rinex_obs(reference_obs, source, code_options).map_err(|error| {
            StaticReferenceModeError::RinexAssembly {
                side: "reference",
                reason: error.to_string(),
            }
        })?;
    let rover_epochs =
        spp_inputs_from_rinex_obs(rover_obs, source, code_options).map_err(|error| {
            StaticReferenceModeError::RinexAssembly {
                side: "rover",
                reason: error.to_string(),
            }
        })?;
    let matched = matched_code_epochs(&reference_epochs, &rover_epochs);
    if matched.is_empty() {
        return Err(StaticReferenceModeError::NoMatchedCodeEpochs);
    }

    if matched.len() == 1 {
        return solve_single_code_epoch(
            source,
            reference_position_m,
            matched[0],
            with_geodetic,
            policy,
        );
    }

    // Each matched epoch is corrected and placed as `solve_position` corrects and places
    // one: the corrected rover code forms the residual, and its raw code places the
    // satellite, as RTKLIB `rtkpos` calls `satposs` with the rover's own observations.
    let static_options = StaticSolveOptions::from_solve_inputs(&matched[0].1.inputs, with_geodetic)
        .with_validation(policy.validation)
        .with_coarse_search_seeds(policy.coarse_search_seeds);
    let mut static_epochs = Vec::with_capacity(matched.len());
    let mut placements = Vec::with_capacity(matched.len());
    for (reference_epoch, rover_epoch) in matched {
        let corrected = corrected_rover_observations(
            source,
            reference_position_m,
            reference_epoch,
            rover_epoch,
        )?;
        let mut inputs = rover_epoch.inputs.clone();
        inputs.observations = corrected.observations;
        inputs.corrections = Corrections::NONE;
        let mut static_epoch = StaticEpoch::from_solve_inputs(inputs);
        static_epoch.weights = Some(vec![0.5; static_epoch.measurements.len()]);
        static_epochs.push(static_epoch);
        placements.push(corrected.placement);
    }

    let static_solution = crate::static_positioning::solve_static_placed_without_influence(
        source,
        &static_epochs,
        &placements,
        static_options,
    )
    .map_err(|error| StaticReferenceModeError::StaticSolve {
        reason: error.to_string(),
    })?;
    let position = static_solution.position;
    let covariance = StaticReferenceStationCovariance {
        position_ecef_m2: static_solution.covariance.position_ecef_m2,
        position_enu_m2: static_solution.covariance.position_enu_m2,
    };
    let baseline_vector_m = vec3::sub3(position.as_array(), reference_position_m);
    let baseline_m = vec3::norm3(baseline_vector_m);
    let diagnostics = code_static_diagnostics(&static_solution);

    Ok(StaticReferenceCodeSolution {
        position,
        geodetic: static_solution.geodetic,
        covariance,
        static_solution: Some(static_solution),
        baseline_vector_m,
        baseline_m,
        diagnostics,
        ut1_degraded: None,
    })
}

fn solve_single_code_epoch<S>(
    source: &S,
    reference_position_m: [f64; 3],
    matched: (&RinexSppEpochInputs, &RinexSppEpochInputs),
    with_geodetic: bool,
    policy: SolvePolicy,
) -> Result<StaticReferenceCodeSolution, StaticReferenceModeError>
where
    S: EphemerisSource + ObservableEphemerisSource,
{
    let (reference_epoch, rover_epoch) = matched;
    let reference_codes = code_observations(&reference_epoch.inputs.observations);
    let rover_codes = code_observations(&rover_epoch.inputs.observations);
    let solution = solve_position_with_policy(
        source,
        reference_position_m,
        &reference_codes,
        &rover_codes,
        rover_epoch.inputs.clone(),
        with_geodetic,
        policy,
    )
    .map_err(|error| StaticReferenceModeError::CodeDgnss {
        reason: error.to_string(),
    })?;
    let covariance = StaticReferenceStationCovariance {
        position_ecef_m2: solution.solution.position_covariance.ecef_m2,
        position_enu_m2: solution.solution.position_covariance.enu_m2,
    };
    let position = solution.solution.position;
    let diagnostics = vec![StaticReferenceEpochDiagnostic {
        mode: StaticReferenceStationMode::CodeDgnss,
        epoch_index: 0,
        used_satellites: solution
            .solution
            .used_sats
            .iter()
            .map(ToString::to_string)
            .collect(),
        rejected_satellite_count: solution.solution.rejected_sats.len(),
        code_residual_rms_m: Some(solution.solution.residual_rms_m()),
        phase_residual_rms_m: None,
        residual_rms_m: Some(solution.solution.residual_rms_m()),
    }];

    Ok(StaticReferenceCodeSolution {
        position,
        geodetic: solution.solution.geodetic,
        covariance,
        static_solution: None,
        baseline_vector_m: solution.baseline_vector_m,
        baseline_m: solution.baseline_m,
        diagnostics,
        ut1_degraded: None,
    })
}

fn solve_carrier_static<S>(
    source: &S,
    reference_obs: &RinexObs,
    rover_obs: &RinexObs,
    reference_position_m: [f64; 3],
    carrier_options: &StaticReferenceCarrierRinexOptions,
    with_geodetic: bool,
    arc_report: &mut CarrierArcReport,
) -> Result<StaticReferenceCarrierSolution, StaticReferenceModeError>
where
    S: ObservableEphemerisSource,
{
    let arc = build_rinex_rtk_arc(
        source,
        reference_obs,
        rover_obs,
        &carrier_options.arc_options,
    )
    .map_err(|error| StaticReferenceModeError::CarrierArc {
        reason: error.to_string(),
    })?;
    arc_report.skipped_epochs = arc.skipped_epoch_count;
    arc_report.unresolved_carriers = arc.unresolved_carriers.clone();
    let mut config = carrier_options.static_config.clone();
    config.arc.base_m = reference_position_m;
    config.arc.wavelengths_m = arc.wavelengths_m.clone();
    config.arc.offsets_m = arc.offsets_m.clone();
    let rtk_solution =
        crate::rtk_filter::solve_static_rtk_arc(&arc.epochs, &config).map_err(|error| {
            StaticReferenceModeError::CarrierSolve {
                reason: error.to_string(),
            }
        })?;
    let fixed = &rtk_solution.fixed_solution.fixed_solution;
    let float = &rtk_solution.float_solution;
    let integer_status = fixed.search.integer_status;
    let integer_ratio = fixed.search.integer_ratio;
    let assembly = assemble_carrier(
        reference_position_m,
        integer_status,
        CarrierBranch {
            baseline_m: fixed.baseline_m,
            covariance_ecef_m2: fixed.baseline_covariance_m2,
            residuals: &fixed.residuals,
        },
        CarrierBranch {
            baseline_m: float.baseline_m,
            covariance_ecef_m2: float.baseline_covariance_m2,
            residuals: &float.residuals,
        },
        with_geodetic,
    )?;

    Ok(StaticReferenceCarrierSolution {
        position: assembly.position,
        geodetic: assembly.geodetic,
        covariance: assembly.covariance,
        baseline_vector_m: assembly.baseline_vector_m,
        baseline_m: assembly.baseline_m,
        integer_status,
        integer_ratio,
        rtk_solution,
        diagnostics: assembly.diagnostics,
        ut1_degraded: None,
    })
}

/// One carrier baseline estimate the station can report: the baseline, its
/// ECEF covariance and the residual rows of the solve that produced it.
#[derive(Clone, Copy)]
struct CarrierBranch<'a> {
    baseline_m: [f64; 3],
    covariance_ecef_m2: [[f64; 3]; 3],
    residuals: &'a [crate::rtk_filter::FloatResidual],
}

/// The station coordinate assembled from the carrier baseline selected by the
/// integer status.
#[derive(Debug)]
struct CarrierAssembly {
    position: ItrfPositionM,
    geodetic: Option<Wgs84Geodetic>,
    covariance: StaticReferenceStationCovariance,
    baseline_vector_m: [f64; 3],
    baseline_m: f64,
    diagnostics: Vec<StaticReferenceEpochDiagnostic>,
}

/// Report the fixed baseline when the integer search fixed and the float
/// baseline otherwise. The station coordinate is the reference coordinate
/// plus that baseline; its geodetic position keeps Skyfield's latitude and
/// longitude in radians; its covariance is the baseline's ECEF covariance,
/// rotated into ENU at that geodetic position as RTKLIB `covenu` rotates it;
/// its diagnostics group that baseline's residual rows by epoch.
fn assemble_carrier(
    reference_position_m: [f64; 3],
    integer_status: IntegerStatus,
    fixed: CarrierBranch<'_>,
    float: CarrierBranch<'_>,
    with_geodetic: bool,
) -> Result<CarrierAssembly, StaticReferenceModeError> {
    let (mode, branch) = if integer_status == IntegerStatus::Fixed {
        (StaticReferenceStationMode::CarrierFixed, fixed)
    } else {
        (StaticReferenceStationMode::CarrierFloat, float)
    };
    let baseline_vector_m = branch.baseline_m;
    let position_m = vec3::add3(reference_position_m, baseline_vector_m);
    let position =
        ItrfPositionM::new(position_m[0], position_m[1], position_m[2]).map_err(|error| {
            StaticReferenceModeError::Frame {
                field: "position",
                reason: error.to_string(),
            }
        })?;
    let geodetic =
        itrf_to_geodetic_radians(position).map_err(|error| StaticReferenceModeError::Frame {
            field: "geodetic",
            reason: error.to_string(),
        })?;
    let position_enu_m2 = rotate_covariance_ecef_to_enu_m2(branch.covariance_ecef_m2, geodetic)
        .map_err(|error| StaticReferenceModeError::Frame {
            field: "covariance",
            reason: error.to_string(),
        })?;

    Ok(CarrierAssembly {
        position,
        geodetic: with_geodetic.then_some(geodetic),
        covariance: StaticReferenceStationCovariance {
            position_ecef_m2: branch.covariance_ecef_m2,
            position_enu_m2,
        },
        baseline_vector_m,
        baseline_m: vec3::norm3(baseline_vector_m),
        diagnostics: carrier_diagnostics(mode, branch.residuals),
    })
}

/// What the carrier mode's RINEX arc builder left out: the epochs it skipped
/// and the measurements whose carrier it could not resolve. The mode report
/// carries both, whether the solve that follows succeeds or fails.
#[derive(Default)]
struct CarrierArcReport {
    skipped_epochs: usize,
    unresolved_carriers: Vec<RtkRinexUnresolvedCarrier>,
}

fn select_solution(
    reference_position_m: [f64; 3],
    code: Option<StaticReferenceCodeSolution>,
    carrier: Option<StaticReferenceCarrierSolution>,
    reports: Vec<StaticReferenceModeReport>,
) -> Result<StaticReferenceStationSolution, StaticReferenceStationError> {
    if code.is_none() && carrier.is_none() {
        return Err(StaticReferenceStationError::AllModesFailed {
            mode_reports: reports,
        });
    }

    let (
        mode,
        position,
        geodetic,
        covariance,
        baseline_vector_m,
        mut baseline_m,
        diagnostics,
        ut1_degraded,
    ) = match (carrier.as_ref(), code.as_ref()) {
        (Some(carrier), _)
            if solution_mode_from_carrier(carrier) == StaticReferenceStationMode::CarrierFixed =>
        {
            (
                StaticReferenceStationMode::CarrierFixed,
                carrier.position,
                carrier.geodetic,
                carrier.covariance,
                carrier.baseline_vector_m,
                carrier.baseline_m,
                carrier.diagnostics.clone(),
                carrier.ut1_degraded,
            )
        }
        (_, Some(code)) => (
            StaticReferenceStationMode::CodeDgnss,
            code.position,
            code.geodetic,
            code.covariance,
            code.baseline_vector_m,
            code.baseline_m,
            code.diagnostics.clone(),
            code.ut1_degraded,
        ),
        (Some(carrier), None) => (
            StaticReferenceStationMode::CarrierFloat,
            carrier.position,
            carrier.geodetic,
            carrier.covariance,
            carrier.baseline_vector_m,
            carrier.baseline_m,
            carrier.diagnostics.clone(),
            carrier.ut1_degraded,
        ),
        (None, None) => unreachable!("handled above"),
    };
    let baseline_vector_m = if baseline_vector_m.iter().all(|value| value.is_finite()) {
        baseline_vector_m
    } else {
        let fallback = vec3::sub3(position.as_array(), reference_position_m);
        baseline_m = vec3::norm3(fallback);
        fallback
    };

    Ok(StaticReferenceStationSolution {
        mode,
        fix_status: fix_status_from_mode(mode),
        position,
        geodetic,
        covariance,
        baseline_vector_m,
        baseline_m,
        code_solution: code,
        carrier_solution: carrier,
        mode_reports: reports,
        diagnostics,
        ut1_degraded,
    })
}

fn matched_code_epochs<'a>(
    reference_epochs: &'a [RinexSppEpochInputs],
    rover_epochs: &'a [RinexSppEpochInputs],
) -> Vec<(&'a RinexSppEpochInputs, &'a RinexSppEpochInputs)> {
    let rover_by_epoch = rover_epochs
        .iter()
        .map(|epoch| (epoch_key(epoch.epoch), epoch))
        .collect::<BTreeMap<_, _>>();
    reference_epochs
        .iter()
        .filter_map(|reference_epoch| {
            rover_by_epoch
                .get(&epoch_key(reference_epoch.epoch))
                .map(|&rover_epoch| (reference_epoch, rover_epoch))
        })
        .collect()
}

/// One matched epoch's rover rows for the stacked code solve.
struct CorrectedRoverEpoch {
    /// The corrected code of each rover satellite with a base correction, in rover order.
    observations: Vec<Observation>,
    /// The raw rover code of each of those satellites, which places it.
    placement: BTreeMap<GnssSatelliteId, f64>,
}

/// The rover rows of one matched epoch: the base corrections formed at the epoch as
/// [`solve_position`] forms them, applied to the rover codes, with the raw code of each
/// corrected satellite kept to place it.
fn corrected_rover_observations<S>(
    source: &S,
    reference_position_m: [f64; 3],
    reference_epoch: &RinexSppEpochInputs,
    rover_epoch: &RinexSppEpochInputs,
) -> Result<CorrectedRoverEpoch, StaticReferenceModeError>
where
    S: EphemerisSource + ?Sized,
{
    let corrections = receive_epoch_corrections(
        source,
        reference_position_m,
        &code_observations(&reference_epoch.inputs.observations),
        rover_epoch.inputs.t_rx_j2000_s,
        rover_epoch.inputs.pseudorange_code,
    )
    .map_err(|error| StaticReferenceModeError::CodeDgnss {
        reason: error.to_string(),
    })?;
    let rover_codes = code_observations(&rover_epoch.inputs.observations);
    let corrected = apply_corrections(&rover_codes, &corrections).map_err(|error| {
        StaticReferenceModeError::CorrectedObservation {
            reason: error.to_string(),
        }
    })?;
    // The corrected codes keep the rover order and leave out each code without a
    // correction.
    let raw_codes = rover_codes
        .iter()
        .filter(|obs| corrections.contains_key(&obs.satellite_id));
    let mut placement = BTreeMap::new();
    let observations = corrected
        .corrected
        .into_iter()
        .zip(raw_codes)
        .map(|(obs, raw)| {
            let satellite_id = obs.satellite_id.parse().map_err(|_| {
                StaticReferenceModeError::InvalidCorrectedSatelliteId {
                    satellite_id: obs.satellite_id.clone(),
                }
            })?;
            placement.insert(satellite_id, raw.pseudorange_m);
            Ok(Observation {
                satellite_id,
                pseudorange_m: obs.pseudorange_m,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(CorrectedRoverEpoch {
        observations,
        placement,
    })
}

fn code_observations(observations: &[Observation]) -> Vec<CodeObservation> {
    observations
        .iter()
        .map(|obs| CodeObservation::new(obs.satellite_id.to_string(), obs.pseudorange_m))
        .collect()
}

fn code_static_diagnostics(solution: &StaticSolution) -> Vec<StaticReferenceEpochDiagnostic> {
    let mut residuals_by_epoch = BTreeMap::<usize, Vec<f64>>::new();
    for residual in &solution.residuals_m {
        residuals_by_epoch
            .entry(residual.epoch_index)
            .or_default()
            .push(residual.residual_m);
    }

    solution
        .used_sats
        .iter()
        .enumerate()
        .map(|(epoch_index, sats)| {
            let residuals = residuals_by_epoch
                .get(&epoch_index)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let rms = residuals_rms(residuals);
            StaticReferenceEpochDiagnostic {
                mode: StaticReferenceStationMode::CodeDgnss,
                epoch_index,
                used_satellites: sats.iter().map(ToString::to_string).collect(),
                rejected_satellite_count: solution
                    .rejected_sats
                    .get(epoch_index)
                    .map_or(0, Vec::len),
                code_residual_rms_m: rms,
                phase_residual_rms_m: None,
                residual_rms_m: rms,
            }
        })
        .collect()
}

fn carrier_diagnostics(
    mode: StaticReferenceStationMode,
    residuals: &[crate::rtk_filter::FloatResidual],
) -> Vec<StaticReferenceEpochDiagnostic> {
    #[derive(Default)]
    struct Accum {
        sats: BTreeSet<String>,
        code: Vec<f64>,
        phase: Vec<f64>,
    }

    let mut by_epoch = BTreeMap::<usize, Accum>::new();
    for residual in residuals {
        let entry = by_epoch.entry(residual.epoch_index).or_default();
        entry.sats.insert(residual.satellite_id.clone());
        entry.code.push(residual.code_m);
        entry.phase.push(residual.phase_m);
    }

    by_epoch
        .into_iter()
        .map(|(epoch_index, accum)| {
            let total = accum
                .code
                .iter()
                .chain(accum.phase.iter())
                .copied()
                .collect::<Vec<_>>();
            StaticReferenceEpochDiagnostic {
                mode,
                epoch_index,
                used_satellites: accum.sats.into_iter().collect(),
                rejected_satellite_count: 0,
                code_residual_rms_m: residuals_rms(&accum.code),
                phase_residual_rms_m: residuals_rms(&accum.phase),
                residual_rms_m: residuals_rms(&total),
            }
        })
        .collect()
}

fn solution_mode_from_carrier(
    solution: &StaticReferenceCarrierSolution,
) -> StaticReferenceStationMode {
    if solution.integer_status == IntegerStatus::Fixed {
        StaticReferenceStationMode::CarrierFixed
    } else {
        StaticReferenceStationMode::CarrierFloat
    }
}

fn carrier_used_measurements(solution: &StaticReferenceCarrierSolution) -> usize {
    if solution.integer_status == IntegerStatus::Fixed {
        solution
            .rtk_solution
            .fixed_solution
            .fixed_solution
            .n_observations
    } else {
        solution.rtk_solution.float_solution.n_observations
    }
}

fn fix_status_from_mode(mode: StaticReferenceStationMode) -> StaticReferenceFixStatus {
    match mode {
        StaticReferenceStationMode::CodeDgnss => StaticReferenceFixStatus::CodeDgnss,
        StaticReferenceStationMode::CarrierFloat => StaticReferenceFixStatus::CarrierFloat,
        StaticReferenceStationMode::CarrierFixed => StaticReferenceFixStatus::CarrierFixed,
    }
}

fn mode_label(mode: StaticReferenceStationMode) -> &'static str {
    match mode {
        StaticReferenceStationMode::CodeDgnss => "code-DGNSS",
        StaticReferenceStationMode::CarrierFloat => "carrier-float",
        StaticReferenceStationMode::CarrierFixed => "carrier-fixed",
    }
}

/// NumPy's `sqrt(mean(square(values)))`: the squares summed pairwise as
/// `numpy.add.reduce` sums them, then divided by their count. `None` for no
/// values.
fn residuals_rms(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| {
        let sum = pairwise_sum(values.len(), &|i| values[i] * values[i]);
        (sum / values.len() as f64).sqrt()
    })
}

fn failed_report(
    mode: StaticReferenceStationMode,
    error: StaticReferenceModeError,
) -> StaticReferenceModeReport {
    StaticReferenceModeReport {
        mode,
        status: StaticReferenceModeStatus::Failed,
        used_epochs: 0,
        skipped_epochs: 0,
        used_measurements: 0,
        error: Some(error),
        unresolved_carriers: Vec::new(),
    }
}

fn epoch_key(epoch: ObsEpochTime) -> (i32, u8, u8, u8, u8, u64) {
    (
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        epoch.second.to_bits(),
    )
}

fn static_reference_input_error(error: validate::FieldError) -> StaticReferenceStationError {
    StaticReferenceStationError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

#[cfg(test)]
mod tests;
