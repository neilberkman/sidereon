//! Multi-epoch static positioning over stacked pseudorange epochs.
//!
//! The solve is sans-I/O: callers provide already formed pseudorange
//! measurements grouped by receive epoch and receive one static receiver
//! position. The measurement model is the existing SPP model. The only new
//! layout is the parameter vector, ordered as a shared ECEF position followed
//! by epoch-local receiver clocks.
//!
//! ```
//! use sidereon_core::ephemeris::EphemerisSource;
//! use sidereon_core::static_positioning::{
//!     solve_static, StaticSolveError, StaticSolveOptions,
//! };
//! use sidereon_core::GnssSatelliteId;
//!
//! struct EmptyEphemeris;
//!
//! impl EphemerisSource for EmptyEphemeris {
//!     fn position_clock_at_j2000_s(
//!         &self,
//!         _sat: GnssSatelliteId,
//!         _t_j2000_s: f64,
//!     ) -> Option<([f64; 3], f64)> {
//!         None
//!     }
//! }
//!
//! let result = solve_static(&EmptyEphemeris, &[], StaticSolveOptions::default());
//! assert!(matches!(result, Err(StaticSolveError::EmptyEpochs)));
//! ```

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, DVector};

use crate::astro::math::least_squares::{
    self, normal_covariance_with, singular_value_diagnostics, LeastSquaresProblem, SolveOptions,
    Status, TrustRegionSubproblem,
};
use crate::astro::math::linear::invert_symmetric_pd;
use crate::astro::math::portable;
use crate::astro::math::robust::{huber_weight, mad_scale, RobustError};
use crate::dop::{rotate_covariance_ecef_to_enu_m2, LineOfSight};
use crate::estimation::substrate::frames::geodetic_from_ecef;
use crate::frame::{ItrfPositionM, Wgs84Geodetic};
use crate::geometry_quality::{classify, GeometryQuality, GeometryQualityThresholds};
use crate::id::{GnssSatelliteId, GnssSystem};
use crate::quality::{
    validate_position_and_residuals, validate_solution_validation_options, SolutionValidationError,
    SolutionValidationOptions,
};
use crate::sbas::SbasIonoGrid;
use crate::spp::{
    clock_system, clock_systems, ionosphere_for, lost_grid_coverage, model_env,
    residual_unweighted_placed, rtklib_step_norm, sat_model_checked, select_at, solve_converged,
    validate_solve_inputs, weighted_design, weighted_normal_matrix, weighted_normal_step,
    whitened_step, Corrections, EphemerisSource, GalileoNequickCoeffs, IterateState,
    KlobucharCoeffs, Observation, Prepared, PseudorangeCode, QzssClock, RejectedSat, RobustConfig,
    SatModelGap, SolveInputs, SppError, SppInputErrorKind, SppModelRecipe, SurfaceMet,
    TroposphereModel, Ut1TrackedSource, C_M_S, DEFAULT_WITH_GEODETIC, MAX_SELECTION_PASSES,
    SELECTION_STEP_TOL_M,
};
use crate::validate;
use trust_region_least_squares::NetlibNumerics;

const STATIC_SOLVER: SolveOptions = SolveOptions {
    gtol: 1e-14,
    ftol: 1e-15,
    xtol: 1e-14,
    max_nfev: 400,
};
// ECEF coordinates can be close to zero even though the receiver is on Earth.
// The generic sqrt-eps relative step would then perturb a coordinate by a few
// nanometres, and subtracting two ~20,000 km ranges turns that into a noisy
// finite-difference column. A decimetre floor keeps the static range Jacobian
// in its linear regime while avoiding cancellation; clock columns retain the
// generic relative step because their residual dependence is affine.
const STATIC_POSITION_FD_MIN_STEP_M: f64 = 0.1;

/// One receive epoch for [`solve_static`].
///
/// `measurements` are raw pseudorange measurements in meters. `weights`, when
/// present, must be aligned with `measurements` and are multiplied by the
/// SPP weights, the inverse pseudorange variances. The clock seed is a receiver clock range
/// bias in meters for this epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticEpoch {
    /// Pseudorange measurements for this receive epoch.
    pub measurements: Vec<Observation>,
    /// Optional positive measurement-weight multipliers aligned with
    /// [`measurements`](Self::measurements).
    pub weights: Option<Vec<f64>>,
    /// Receive epoch, seconds since J2000 in the ephemeris source time scale.
    pub t_rx_j2000_s: f64,
    /// GPS second of day for the receive epoch. The Klobuchar delay takes it as
    /// [`SolveInputs::t_rx_second_of_day_s`] does.
    pub t_rx_second_of_day_s: f64,
    /// Fractional day of year for the receive epoch.
    pub day_of_year: f64,
    /// Initial receiver clock range bias for this epoch, in meters.
    pub clock_initial_m: f64,
    /// Correction terms applied to this epoch.
    pub corrections: Corrections,
    /// GPS broadcast Klobuchar coefficients used when ionosphere correction is on. With
    /// eight zeros they come from the broadcast product, as in
    /// [`SolveInputs::klobuchar`].
    pub klobuchar: KlobucharCoeffs,
    /// Optional BeiDou-specific Klobuchar coefficients. With `None` they come from the
    /// broadcast product, as in [`SolveInputs::beidou_klobuchar`].
    pub beidou_klobuchar: Option<KlobucharCoeffs>,
    /// Optional Galileo NeQuick-G coefficients, as in [`SolveInputs::galileo_nequick`].
    /// With ionosphere correction enabled, a supplied [`sbas_iono`](Self::sbas_iono)
    /// grid takes precedence, and a Galileo satellite can be excluded if its ray
    /// lies outside the grid's coverage. With `None` they come from the broadcast
    /// product; where it has none, Galileo takes the GPS Klobuchar delay.
    pub galileo_nequick: Option<GalileoNequickCoeffs>,
    /// Optional SBAS ionosphere grid. With `None`, an epoch that states no coefficients
    /// either takes the grid of the source at its receive time, as in
    /// [`SolveInputs::sbas_iono`].
    pub sbas_iono: Option<SbasIonoGrid>,
    /// GLONASS FDMA channel numbers keyed by GLONASS slot.
    pub glonass_channels: BTreeMap<u8, i8>,
    /// Weather at the receiver, read when the troposphere correction is on; see
    /// [`SolveInputs::met`].
    pub met: SurfaceMet,
    /// Which code the pseudoranges are; see [`PseudorangeCode`].
    pub pseudorange_code: PseudorangeCode,
}

impl StaticEpoch {
    /// Build a static epoch from existing SPP inputs.
    ///
    /// The SPP observations become [`measurements`](Self::measurements),
    /// `initial_guess[3]` becomes [`clock_initial_m`](Self::clock_initial_m),
    /// and the measurement-model fields are copied. The SPP robust option is
    /// not copied because static robust reweighting is configured on
    /// [`StaticSolveOptions`].
    pub fn from_solve_inputs(inputs: SolveInputs) -> Self {
        Self {
            measurements: inputs.observations,
            weights: None,
            t_rx_j2000_s: inputs.t_rx_j2000_s,
            t_rx_second_of_day_s: inputs.t_rx_second_of_day_s,
            day_of_year: inputs.day_of_year,
            clock_initial_m: inputs.initial_guess[3],
            corrections: inputs.corrections,
            klobuchar: inputs.klobuchar,
            beidou_klobuchar: inputs.beidou_klobuchar,
            galileo_nequick: inputs.galileo_nequick,
            sbas_iono: inputs.sbas_iono,
            glonass_channels: inputs.glonass_channels,
            met: inputs.met,
            pseudorange_code: inputs.pseudorange_code,
        }
    }
}

/// Options for [`solve_static`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct StaticSolveOptions {
    /// Initial shared receiver ECEF position in meters.
    pub initial_position_m: [f64; 3],
    /// Whether to return the solved position in geodetic coordinates too.
    /// [`DEFAULT_WITH_GEODETIC`] in the default options.
    pub with_geodetic: bool,
    /// Optional Huber iteratively reweighted least-squares configuration.
    pub robust: Option<RobustConfig>,
    /// Which receiver clock each epoch's QZSS pseudoranges are solved on; see
    /// [`QzssClock`].
    pub qzss_clock: QzssClock,
    /// The troposphere model each epoch's `corrections.troposphere` applies; see
    /// [`TroposphereModel`]. The Saastamoinen-Niell model reads each epoch's
    /// [`StaticEpoch::met`].
    pub troposphere_model: TroposphereModel,
    /// Method of the trust-region step. [`TrustRegionSubproblem::SciPy`] gives
    /// the steps of SciPy's `least_squares(method="trf")`.
    pub subproblem: TrustRegionSubproblem,
    /// Limits the solution has to meet: on the position, on the residuals of all epochs
    /// together, and, where stated, on the PDOP of the shared position and the GDOP of
    /// [`StaticSolution::geometry_quality`]. A refused solution is
    /// [`StaticSolveError::Singular`] naming the limit.
    pub validation: SolutionValidationOptions,
    /// Optional count of near-surface starts tried besides
    /// [`Self::initial_position_m`], for cold starts, as
    /// [`SolvePolicy::coarse_search_seeds`](crate::spp::SolvePolicy::coarse_search_seeds).
    /// Each start keeps the clock seeds of the epochs. The accepted solution with the
    /// most measurements, then the least residual RMS, is returned. It has to have
    /// converged with redundancy; if none did, the error is
    /// [`StaticSolveError::Singular`]. At most
    /// [`MAX_COARSE_SEARCH_SEEDS`](crate::positioning::MAX_COARSE_SEARCH_SEEDS).
    pub coarse_search_seeds: Option<usize>,
}

impl StaticSolveOptions {
    /// Build static options from an existing SPP input.
    ///
    /// The initial position, robust configuration, QZSS clock choice and troposphere
    /// model are copied.
    /// Static epoch clock seeds are still taken from each [`StaticEpoch`].
    pub fn from_solve_inputs(inputs: &SolveInputs, with_geodetic: bool) -> Self {
        Self {
            initial_position_m: [
                inputs.initial_guess[0],
                inputs.initial_guess[1],
                inputs.initial_guess[2],
            ],
            with_geodetic,
            robust: inputs.robust,
            qzss_clock: inputs.qzss_clock,
            troposphere_model: inputs.troposphere_model,
            subproblem: TrustRegionSubproblem::default(),
            validation: SolutionValidationOptions::default(),
            coarse_search_seeds: None,
        }
    }

    /// These options with the position of the first epoch's
    /// [`initial_guess`](SolveInputs::initial_guess) as the start where they state none:
    /// [`Self::initial_position_m`] zero, the Earth's centre, is no stated position.
    #[must_use]
    pub fn with_start_of_first_epoch(self, epochs: &[SolveInputs]) -> Self {
        match epochs.first() {
            Some(first) if self.initial_position_m == [0.0; 3] => {
                let [x_m, y_m, z_m, _] = first.initial_guess;
                self.with_initial_position_m([x_m, y_m, z_m])
            }
            _ => self,
        }
    }

    /// Set [`Self::validation`].
    #[must_use]
    pub const fn with_validation(mut self, validation: SolutionValidationOptions) -> Self {
        self.validation = validation;
        self
    }

    /// Set [`Self::coarse_search_seeds`]. `None` solves from
    /// [`Self::initial_position_m`] alone.
    #[must_use]
    pub const fn with_coarse_search_seeds(mut self, coarse_search_seeds: Option<usize>) -> Self {
        self.coarse_search_seeds = coarse_search_seeds;
        self
    }

    /// Set [`Self::initial_position_m`].
    #[must_use]
    pub const fn with_initial_position_m(mut self, initial_position_m: [f64; 3]) -> Self {
        self.initial_position_m = initial_position_m;
        self
    }

    /// Set [`Self::with_geodetic`](field@Self::with_geodetic).
    #[must_use]
    pub const fn with_geodetic(mut self, with_geodetic: bool) -> Self {
        self.with_geodetic = with_geodetic;
        self
    }

    /// Set [`Self::robust`]. `None` solves without reweighting.
    #[must_use]
    pub const fn with_robust(mut self, robust: Option<RobustConfig>) -> Self {
        self.robust = robust;
        self
    }

    /// Set [`Self::qzss_clock`].
    #[must_use]
    pub const fn with_qzss_clock(mut self, qzss_clock: QzssClock) -> Self {
        self.qzss_clock = qzss_clock;
        self
    }

    /// Set [`Self::troposphere_model`].
    #[must_use]
    pub const fn with_troposphere_model(mut self, troposphere_model: TroposphereModel) -> Self {
        self.troposphere_model = troposphere_model;
        self
    }

    /// Set [`Self::subproblem`].
    #[must_use]
    pub const fn with_subproblem(mut self, subproblem: TrustRegionSubproblem) -> Self {
        self.subproblem = subproblem;
        self
    }
}

impl Default for StaticSolveOptions {
    fn default() -> Self {
        Self {
            initial_position_m: [0.0; 3],
            with_geodetic: DEFAULT_WITH_GEODETIC,
            robust: None,
            qzss_clock: QzssClock::Gps,
            subproblem: TrustRegionSubproblem::default(),
            troposphere_model: TroposphereModel::default(),
            validation: SolutionValidationOptions::default(),
            coarse_search_seeds: None,
        }
    }
}

/// One solved epoch-local receiver clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticClockBias {
    /// Epoch index in the input slice.
    pub epoch_index: usize,
    /// GNSS system whose receiver clock column this value belongs to.
    pub system: GnssSystem,
    /// Receiver clock bias in seconds.
    pub clock_s: f64,
}

/// State covariance for a static solution.
///
/// The state order is `[x_m, y_m, z_m, epoch0_clock0_m, ...]`, where each clock
/// is a receiver clock range bias in meters. Clock columns are listed in
/// [`StaticSolution::per_epoch_clock`] order.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticCovariance {
    /// Full state covariance in square meters.
    pub state_m2: Vec<Vec<f64>>,
    /// ECEF position covariance block in square meters.
    pub position_ecef_m2: [[f64; 3]; 3],
    /// Local ENU position covariance block in square meters.
    pub position_enu_m2: [[f64; 3]; 3],
}

/// One post-fit residual from the static solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticResidual {
    /// Epoch index in the input slice.
    pub epoch_index: usize,
    /// Satellite associated with this residual.
    pub satellite_id: GnssSatelliteId,
    /// Unweighted observed-minus-computed pseudorange residual, in meters.
    pub residual_m: f64,
    /// Base row weight before robust reweighting.
    pub base_weight: f64,
    /// Final row weight after robust reweighting.
    pub effective_weight: f64,
    /// Ratio `effective_weight / base_weight`.
    pub robust_weight_ratio: f64,
}

/// Status for a leave-one-out diagnostic solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticInfluenceStatus {
    /// The leave-one-out solve completed.
    Solved,
    /// The omitted data left too few measurements.
    TooFewMeasurements,
    /// The omitted data left rank-deficient geometry.
    SingularGeometry,
    /// Input validation failed for the diagnostic subset.
    InvalidInput,
    /// Ephemeris was unavailable for the diagnostic subset.
    EphemerisUnavailable,
    /// The diagnostic subset failed for another solve reason.
    SolveFailed,
}

/// Leave-one-epoch-out diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticEpochInfluence {
    /// Epoch index omitted from the diagnostic solve.
    pub epoch_index: usize,
    /// Number of measurements omitted.
    pub omitted_measurements: usize,
    /// Diagnostic solve status.
    pub status: StaticInfluenceStatus,
    /// Difference `diagnostic_position - full_position`, in ECEF meters.
    pub position_delta_m: Option<[f64; 3]>,
    /// Norm of [`position_delta_m`](Self::position_delta_m), in meters.
    pub position_delta_norm_m: Option<f64>,
    /// Diagnostic solution residual RMS, in meters.
    pub residual_rms_m: Option<f64>,
    /// Minimum robust weight ratio among this epoch's used rows in the full solve.
    pub min_robust_weight_ratio: f64,
}

/// Leave-one-satellite-out diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSatelliteInfluence {
    /// Epoch index containing the omitted satellite.
    pub epoch_index: usize,
    /// Satellite omitted from the diagnostic solve.
    pub satellite_id: GnssSatelliteId,
    /// Diagnostic solve status.
    pub status: StaticInfluenceStatus,
    /// Difference `diagnostic_position - full_position`, in ECEF meters.
    pub position_delta_m: Option<[f64; 3]>,
    /// Norm of [`position_delta_m`](Self::position_delta_m), in meters.
    pub position_delta_norm_m: Option<f64>,
    /// Diagnostic solution residual RMS, in meters.
    pub residual_rms_m: Option<f64>,
    /// Full-solve residual for this satellite, in meters.
    pub residual_m: f64,
    /// Base row weight before robust reweighting.
    pub base_weight: f64,
    /// Final row weight after robust reweighting.
    pub effective_weight: f64,
    /// Ratio `effective_weight / base_weight`.
    pub robust_weight_ratio: f64,
}

/// Leave-one-satellite-out diagnostic across all epochs where a satellite appears.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSatelliteBatchInfluence {
    /// Satellite omitted from every epoch where it was used.
    pub satellite_id: GnssSatelliteId,
    /// Number of measurements omitted across the static batch.
    pub omitted_measurements: usize,
    /// Diagnostic solve status.
    pub status: StaticInfluenceStatus,
    /// Difference `diagnostic_position - full_position`, in ECEF meters.
    pub position_delta_m: Option<[f64; 3]>,
    /// Norm of [`position_delta_m`](Self::position_delta_m), in meters.
    pub position_delta_norm_m: Option<f64>,
    /// Diagnostic solution residual RMS, in meters.
    pub residual_rms_m: Option<f64>,
    /// Minimum robust weight ratio among this satellite's used rows in the full solve.
    pub min_robust_weight_ratio: f64,
}

/// Metadata describing the static solve.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSolutionMetadata {
    /// Number of accepted iterations: the trust-region iterations of every solve
    /// the selection passes and the robust reweighting ran, plus one for each
    /// least-squares step taken between them.
    pub iterations: usize,
    /// Whether the solve converged, as [`crate::spp::SolutionMetadata::converged`].
    pub converged: bool,
    /// How the solve ended, as [`crate::spp::SolutionMetadata::status`].
    pub status: Status,
    /// Number of robust outer iterations performed.
    pub outer_iterations: usize,
    /// Final MAD robust scale in meters, when robust reweighting ran.
    pub final_robust_scale_m: Option<f64>,
    /// Number of measurements used by the final solve.
    pub used_measurements: usize,
    /// Number of fitted state parameters.
    pub n_parameters: usize,
    /// Degrees of freedom, `used_measurements - n_parameters`.
    pub redundancy: isize,
    /// The first UT1 departure the ephemeris source accepted while producing
    /// a satellite state for this solve, under a permissive UT1 policy. `None`
    /// when every state was produced inside UT1 coverage or did not read UT1.
    pub ut1_degraded: Option<crate::astro::time::DegradeReason>,
}

/// Multi-epoch static receiver solution.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticSolution {
    /// Shared receiver position, ITRF/IGS ECEF meters.
    pub position: ItrfPositionM,
    /// Geodetic form of the position, when requested.
    pub geodetic: Option<Wgs84Geodetic>,
    /// Epoch-local receiver clocks in seconds.
    pub per_epoch_clock: Vec<StaticClockBias>,
    /// State covariance from the stacked normal equations.
    pub covariance: StaticCovariance,
    /// Leave-one-epoch-out diagnostics.
    pub per_epoch_influence: Vec<StaticEpochInfluence>,
    /// Leave-one-satellite-out diagnostics.
    pub per_satellite_influence: Vec<StaticSatelliteInfluence>,
    /// Leave-one-satellite-out diagnostics across all epochs per satellite.
    pub per_satellite_batch_influence: Vec<StaticSatelliteBatchInfluence>,
    /// Geometry observability and covariance validation diagnostics.
    pub geometry_quality: GeometryQuality,
    /// Post-fit residuals for all used measurements.
    pub residuals_m: Vec<StaticResidual>,
    /// Used satellites by epoch, in solver row order.
    pub used_sats: Vec<Vec<GnssSatelliteId>>,
    /// Rejected satellites by epoch.
    pub rejected_sats: Vec<Vec<RejectedSat>>,
    /// Iteration and redundancy metadata.
    pub metadata: StaticSolutionMetadata,
}

impl StaticSolution {
    /// Root-mean-square of the unweighted post-fit residuals.
    pub fn residual_rms_m(&self) -> f64 {
        residual_rms(
            &self
                .residuals_m
                .iter()
                .map(|r| r.residual_m)
                .collect::<Vec<_>>(),
        )
    }
}

/// Error returned by [`solve_static`].
#[derive(Debug, Clone)]
pub enum StaticSolveError {
    /// No epochs were supplied.
    EmptyEpochs,
    /// A public static solve input was malformed.
    InvalidInput {
        /// The invalid input field.
        field: &'static str,
        /// The validation failure category.
        kind: SppInputErrorKind,
    },
    /// A per-epoch SPP input was malformed.
    EpochInput {
        /// Epoch index in the input slice.
        epoch_index: usize,
        /// Underlying SPP input error.
        source: SppError,
    },
    /// The same satellite appears twice in one epoch.
    DuplicateObservation {
        /// Epoch index in the input slice.
        epoch_index: usize,
        /// Satellite that was duplicated.
        satellite: GnssSatelliteId,
    },
    /// Too few accepted measurements remained for the stacked state.
    TooFewMeasurements {
        /// Accepted measurement count.
        used: usize,
        /// Required measurement count.
        required: usize,
    },
    /// A satellite lost ephemeris during the solve.
    EphemerisLost {
        /// Epoch index in the input slice.
        epoch_index: usize,
        /// Satellite whose ephemeris was unavailable.
        satellite: GnssSatelliteId,
    },
    /// The design is rank deficient, its covariance is out of range, or the
    /// single-epoch broadcast GDOP check failed.
    Singular(least_squares::SolveError),
    /// The per-epoch satellite selection did not settle within 10
    /// passes, as the single-epoch SPP solve fails with [`SppError::SelectionUnsettled`].
    SelectionUnsettled {
        /// The number of passes run.
        passes: usize,
    },
    /// The ephemeris source refused a satellite state because producing it
    /// reads UT1 outside the UT1 table under a strict UT1 policy. The solve
    /// fails rather than dropping that satellite.
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

impl core::fmt::Display for StaticSolveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyEpochs => write!(f, "no static epochs supplied"),
            Self::InvalidInput { field, kind } => {
                write!(f, "invalid static solve input {field}: {kind}")
            }
            Self::EpochInput {
                epoch_index,
                source,
            } => write!(f, "invalid static epoch {epoch_index}: {source}"),
            Self::DuplicateObservation {
                epoch_index,
                satellite,
            } => write!(
                f,
                "static epoch {epoch_index} observes satellite {satellite} more than once"
            ),
            Self::TooFewMeasurements { used, required } => write!(
                f,
                "only {used} usable static measurements; need at least {required}"
            ),
            Self::EphemerisLost {
                epoch_index,
                satellite,
            } => write!(
                f,
                "static epoch {epoch_index} satellite {satellite} lost ephemeris during the solve"
            ),
            Self::Singular(error) => write!(f, "static geometry is singular: {error}"),
            Self::SelectionUnsettled { passes } => write!(
                f,
                "the static satellite selection did not settle in {passes} passes"
            ),
            Self::Ut1OutsideCoverage(reason) => {
                write!(
                    f,
                    "the ephemeris source refused a satellite state: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for StaticSolveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::EpochInput { source, .. } => Some(source),
            Self::Singular(error) => Some(error),
            _ => None,
        }
    }
}

impl StaticSolution {
    /// The used satellites of each epoch whose state `eph` extrapolated, as
    /// [`ReceiverSolution::extrapolated_sats`](crate::spp::ReceiverSolution::extrapolated_sats)
    /// reports them for one epoch. `eph` and `epochs` are those of the solve.
    pub fn extrapolated_sats(
        &self,
        eph: &dyn EphemerisSource,
        epochs: &[StaticEpoch],
    ) -> Vec<Vec<GnssSatelliteId>> {
        self.used_sats
            .iter()
            .zip(epochs)
            .map(|(used, epoch)| {
                crate::spp::extrapolated_sats(
                    eph,
                    epoch.t_rx_j2000_s,
                    &epoch.measurements,
                    None,
                    used,
                )
            })
            .collect()
    }
}

/// Solve one static receiver position from multiple epochs of pseudoranges.
///
/// The stacked state has one shared ECEF position and epoch-local receiver
/// clocks. If an epoch contains several GNSS clock systems, that epoch gets one
/// clock column per system, matching the single-epoch SPP clock model. With
/// [`crate::ephemeris::BroadcastEphemeris`], a single epoch without measurement weights
/// or robust reweighting uses RTKLIB `estpos` and reports that estimator's covariance.
///
/// A satellite state the ephemeris source refuses because producing it reads
/// UT1 outside the UT1 table under a strict UT1 policy fails the solve with
/// [`StaticSolveError::Ut1OutsideCoverage`]; a departure accepted under a
/// permissive policy is reported in [`StaticSolutionMetadata::ut1_degraded`].
///
/// The fix has to be inside the limits of [`StaticSolveOptions::validation`].
/// [`StaticSolution::extrapolated_sats`] names the satellites whose state came from
/// beyond the end of a precise product.
pub fn solve_static(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    options: StaticSolveOptions,
) -> Result<StaticSolution, StaticSolveError> {
    solve_static_with_model(eph, epochs, options, SppModelRecipe::reference())
}

/// [`solve_static`] with the geometric light-time measurement model the external
/// references (the Go fixture) were computed with: the transmission epoch iterated
/// from the receiver's time tag, which misses the receiver clock offset, where
/// [`solve_static`] places it from the pseudorange as RTKLIB `satposs` does. Only the
/// repository's replay of those references calls it.
#[cfg(feature = "test-replays")]
#[doc(hidden)]
pub fn solve_static_geometric_light_time_replay(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    options: StaticSolveOptions,
) -> Result<StaticSolution, StaticSolveError> {
    solve_static_with_model(
        eph,
        epochs,
        options,
        SppModelRecipe::geometric_light_time_replay(),
    )
}

fn solve_static_with_model(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    options: StaticSolveOptions,
    model: SppModelRecipe,
) -> Result<StaticSolution, StaticSolveError> {
    let _delays = crate::spp::KeepDelays::new();
    let tracked = Ut1TrackedSource::new(eph);
    let core = solve_static_starts(&tracked, epochs, None, options, model);
    ut1_refusal(&tracked)?;
    let core = core?;
    // After a coarse search the influence solves start at the solution: a start that
    // serves all epochs need not serve a subset.
    let options = match options.coarse_search_seeds {
        Some(_) => options.with_initial_position_m(core.position.as_array()),
        None => options,
    };
    let (per_epoch_influence, per_satellite_influence, per_satellite_batch_influence) =
        build_influence(&tracked, epochs, options, &core, model);
    ut1_refusal(&tracked)?;
    let mut solution = core.into_public(
        per_epoch_influence,
        per_satellite_influence,
        per_satellite_batch_influence,
    );
    solution.metadata.ut1_degraded = tracked.departure();
    Ok(solution)
}

#[cfg(test)]
pub(crate) fn solve_static_without_influence(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    options: StaticSolveOptions,
) -> Result<StaticSolution, StaticSolveError> {
    solve_static_core_without_influence(eph, epochs, None, options)
}

/// [`solve_static`] without the influence diagnostics, with each epoch's satellites
/// placed from the pseudoranges of its entry in `placements` while the residuals use
/// the epoch's measurements ([`crate::spp::SatModelEnv::placement_pseudoranges_m`]): a
/// differential rover is placed from its raw code and solved from its corrected code,
/// as RTKLIB `rtkpos` calls `satposs` with the rover's own observations. `placements`
/// holds one map per epoch.
pub(crate) fn solve_static_placed_without_influence(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    placements: &[Placement],
    options: StaticSolveOptions,
) -> Result<StaticSolution, StaticSolveError> {
    assert_eq!(
        placements.len(),
        epochs.len(),
        "one placement map per epoch"
    );
    solve_static_core_without_influence(eph, epochs, Some(placements), options)
}

fn solve_static_core_without_influence(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    placements: Option<&[Placement]>,
    options: StaticSolveOptions,
) -> Result<StaticSolution, StaticSolveError> {
    let tracked = Ut1TrackedSource::new(eph);
    let core = solve_static_starts(
        &tracked,
        epochs,
        placements,
        options,
        SppModelRecipe::reference(),
    );
    ut1_refusal(&tracked)?;
    let mut solution = core?.into_public(Vec::new(), Vec::new(), Vec::new());
    solution.metadata.ut1_degraded = tracked.departure();
    Ok(solution)
}

/// A UT1 refusal seen by `tracked` fails the solve, taking precedence over the
/// error or the reduced solution the missing state led to.
fn ut1_refusal(tracked: &Ut1TrackedSource<'_>) -> Result<(), StaticSolveError> {
    match tracked.refusal() {
        Some(reason) => Err(StaticSolveError::Ut1OutsideCoverage(reason)),
        None => Ok(()),
    }
}

#[derive(Debug, Clone)]
struct PreparedEpoch {
    input_index: usize,
    inputs: Prepared<'static>,
    used: Vec<GnssSatelliteId>,
    rejected: Vec<RejectedSat>,
    systems: Vec<GnssSystem>,
    clock_offset: usize,
    obs_by_id: Vec<(GnssSatelliteId, f64)>,
    /// Pseudoranges that place this epoch's listed satellites, where they differ from
    /// the measurements the residuals use.
    placement: Option<Placement>,
}

/// Pseudorange, metres, that places each listed satellite of one epoch
/// ([`crate::spp::SatModelEnv::placement_pseudoranges_m`]).
pub(crate) type Placement = BTreeMap<GnssSatelliteId, f64>;

#[derive(Debug, Clone, Copy)]
struct RowRef {
    epoch_index: usize,
    satellite_id: GnssSatelliteId,
    base_weight: f64,
}

#[derive(Debug, Clone)]
struct PreparedStatic {
    epochs: Vec<PreparedEpoch>,
    rows: Vec<RowRef>,
    base_weights: Vec<f64>,
    /// Per row: the line of sight at the state the rows were selected at.
    lines_of_sight: Vec<LineOfSight>,
    /// Per row: the state column of the row's clock.
    clock_columns: Vec<usize>,
    /// Per row: the residual at the state the rows were selected at.
    selection_residuals_m: Vec<f64>,
    /// Standard deviations of the selected rows in a single-epoch solve.
    selection_sigmas_m: Vec<f64>,
    /// Whether any selected row carries a non-unit caller weight multiplier.
    has_custom_weights: bool,
    /// The state the rows were selected at, in the stacked layout.
    x0: DVector<f64>,
    n_params: usize,
}

impl PreparedStatic {
    /// Each epoch's first clock column and clock systems.
    fn clock_groups(&self) -> Vec<(usize, &[GnssSystem])> {
        self.epochs
            .iter()
            .map(|epoch| (epoch.clock_offset, epoch.systems.as_slice()))
            .collect()
    }

    /// Whether every epoch uses the satellites it uses in `other`.
    fn used_sets(&self) -> Vec<Vec<GnssSatelliteId>> {
        self.epochs.iter().map(|epoch| epoch.used.clone()).collect()
    }

    fn same_sets(&self, other: &Self) -> bool {
        self.epochs.len() == other.epochs.len()
            && self
                .epochs
                .iter()
                .zip(&other.epochs)
                .all(|(a, b)| a.used == b.used)
    }
}

#[derive(Debug, Clone)]
struct CoreStaticSolution {
    position: ItrfPositionM,
    geodetic: Option<Wgs84Geodetic>,
    per_epoch_clock: Vec<StaticClockBias>,
    covariance: StaticCovariance,
    geometry_quality: GeometryQuality,
    /// PDOP of the shared position, every row at unit weight.
    pdop: f64,
    residuals_m: Vec<StaticResidual>,
    used_sats: Vec<Vec<GnssSatelliteId>>,
    rejected_sats: Vec<Vec<RejectedSat>>,
    metadata: StaticSolutionMetadata,
}

/// The limits of [`StaticSolveOptions::validation`]. The influence diagnostics solve
/// without them, so an omission that moves the position out of the limits still shows
/// by how much.
fn validate_static_solution(
    solution: &CoreStaticSolution,
    limits: SolutionValidationOptions,
) -> Result<(), StaticSolveError> {
    let above =
        |value: f64, limit: Option<f64>| limit.is_some_and(|limit| value.is_nan() || value > limit);
    let gdop = solution.geometry_quality.gdop;
    let result = if above(gdop, limits.max_gdop) {
        Err(SolutionValidationError::DegenerateGeometryGdop(gdop))
    } else if above(solution.pdop, limits.max_pdop) {
        Err(SolutionValidationError::DegenerateGeometryPdop(
            solution.pdop,
        ))
    } else {
        let residuals_m: Vec<f64> = solution.residuals_m.iter().map(|r| r.residual_m).collect();
        validate_position_and_residuals(solution.position.as_array(), &residuals_m, limits)
    };
    result.map_err(|error| match crate::spp::refused_fix(error) {
        SppError::Singular(error) => StaticSolveError::Singular(error),
        SppError::InvalidInput { field, kind } => StaticSolveError::InvalidInput { field, kind },
        source => StaticSolveError::EpochInput {
            epoch_index: 0,
            source,
        },
    })
}

impl CoreStaticSolution {
    fn into_public(
        self,
        per_epoch_influence: Vec<StaticEpochInfluence>,
        per_satellite_influence: Vec<StaticSatelliteInfluence>,
        per_satellite_batch_influence: Vec<StaticSatelliteBatchInfluence>,
    ) -> StaticSolution {
        StaticSolution {
            position: self.position,
            geodetic: self.geodetic,
            per_epoch_clock: self.per_epoch_clock,
            covariance: self.covariance,
            per_epoch_influence,
            per_satellite_influence,
            per_satellite_batch_influence,
            geometry_quality: self.geometry_quality,
            residuals_m: self.residuals_m,
            used_sats: self.used_sats,
            rejected_sats: self.rejected_sats,
            metadata: self.metadata,
        }
    }
}

/// [`solve_static_core`] from the initial position, or from each start of the coarse
/// search, under [`StaticSolveOptions::validation`]. The error is chosen as
/// [`crate::spp::solve_with_policy`] chooses it.
fn solve_static_starts(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    placements: Option<&[Placement]>,
    options: StaticSolveOptions,
    model: SppModelRecipe,
) -> Result<CoreStaticSolution, StaticSolveError> {
    best_static_start(options, |options| {
        solve_static_core(eph, epochs, placements, options, model)
    })
}

fn best_static_start(
    options: StaticSolveOptions,
    solve_from: impl Fn(StaticSolveOptions) -> Result<CoreStaticSolution, StaticSolveError>,
) -> Result<CoreStaticSolution, StaticSolveError> {
    let Some(seed_count) = options.coarse_search_seeds else {
        let core = solve_from(options)?;
        validate_static_solution(&core, options.validation)?;
        return Ok(core);
    };
    let seeds = crate::spp::coarse_seeds(seed_count).ok_or(StaticSolveError::InvalidInput {
        field: crate::spp::COARSE_SEEDS_FIELD,
        kind: SppInputErrorKind::OutOfRange,
    })?;
    let starts =
        std::iter::once(options.initial_position_m).chain(seeds.map(|[x, y, z, _]| [x, y, z]));
    let rms = |core: &CoreStaticSolution| {
        let residuals_m: Vec<f64> = core.residuals_m.iter().map(|r| r.residual_m).collect();
        crate::spp::residual_rms(&residuals_m)
    };
    let mut best: Option<CoreStaticSolution> = None;
    let mut refusal = None;
    let mut last_error = None;
    let mut missing_set = None;
    let mut reached_fix = false;
    for start in starts {
        let core = match solve_from(options.with_initial_position_m(start)) {
            Ok(core) => core,
            // The position a start reached can lie outside the area of the only
            // ionosphere set, and that of another start inside it.
            Err(StaticSolveError::EpochInput {
                epoch_index,
                source,
            }) if crate::spp::is_missing_gps_set(&source) => {
                missing_set = Some(StaticSolveError::EpochInput {
                    epoch_index,
                    source,
                });
                continue;
            }
            // Not a property of the start: no other start can avoid it.
            Err(
                error @ (StaticSolveError::EmptyEpochs
                | StaticSolveError::InvalidInput { .. }
                | StaticSolveError::EpochInput { .. }
                | StaticSolveError::DuplicateObservation { .. }
                | StaticSolveError::Ut1OutsideCoverage(_)),
            ) => return Err(error),
            Err(error) => {
                last_error = Some(error);
                continue;
            }
        };
        if let Err(error) = validate_static_solution(&core, options.validation) {
            refusal.get_or_insert(error);
            continue;
        }
        reached_fix = true;
        if !crate::spp::coarse_candidate_ended_well(core.metadata.status)
            || core.metadata.redundancy < 1
        {
            continue;
        }
        let better = best.as_ref().is_none_or(|held| {
            held.metadata
                .used_measurements
                .cmp(&core.metadata.used_measurements)
                .then_with(|| rms(&core).total_cmp(&rms(held)))
                .is_lt()
        });
        if better {
            best = Some(core);
        }
    }
    let no_candidate = StaticSolveError::Singular(least_squares::SolveError::SingularJacobian);
    best.ok_or(match (refusal, missing_set.or(last_error)) {
        (Some(refusal), _) => refusal,
        (None, Some(error)) if !reached_fix => error,
        _ => no_candidate,
    })
}

fn solve_static_core(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    placements: Option<&[Placement]>,
    options: StaticSolveOptions,
    model: SppModelRecipe,
) -> Result<CoreStaticSolution, StaticSolveError> {
    validate_static_options(options)?;
    if epochs.is_empty() {
        return Err(StaticSolveError::EmptyEpochs);
    }
    let epoch_inputs = validated_epoch_inputs(eph, epochs, options)?;
    if let [epoch] = epochs {
        if model == SppModelRecipe::reference()
            && eph.supports_rtklib_broadcast_spp()
            && epoch.weights.is_none()
            && options.robust.is_none()
        {
            return solve_static_epoch(eph, &epoch_inputs[0], options.with_geodetic);
        }
    }

    // Preserve the existing one-epoch SPP-equivalent path. The absolute
    // position floor is needed for the shared-position columns introduced by
    // stacked epochs; one epoch remains the established SPP compatibility path.
    let stacked = epochs.len() > 1;

    // Each epoch is selected, masked and weighted at the current iterate, as the
    // single-epoch SPP solve is ([`crate::spp`]): an iterate whose selection is new
    // in any epoch runs the trust-region solve over the stacked rows, and an
    // iterate whose selection holds in every epoch takes a weighted least-squares
    // step over the design `[-e, 1]`. The solve stops after the first step below
    // `SELECTION_STEP_TOL_M`, which it keeps. One epoch uses the SPP whitening
    // and least-squares step.
    let mut state = StaticState::new(epochs, options);
    let mut iterations = 0usize;
    let mut passes = 0usize;
    // The rows of the last pass, when its selection can end the solve.
    let mut last: Option<PreparedStatic> = None;
    let mut prepared = loop {
        let prepared = prepare_static(eph, epochs, &epoch_inputs, placements, model, &state)?;
        if last
            .as_ref()
            .is_some_and(|last_prepared| prepared.same_sets(last_prepared))
        {
            let dx = if stacked {
                stacked_step(&prepared, &prepared.base_weights)
            } else {
                whitened_step(
                    &prepared.lines_of_sight,
                    &prepared.clock_columns,
                    prepared.n_params,
                    prepared.selection_sigmas_m.iter().copied(),
                    &prepared.selection_residuals_m,
                )
            }
            .ok_or(StaticSolveError::Singular(
                least_squares::SolveError::SingularJacobian,
            ))?;
            if passes == MAX_SELECTION_PASSES {
                return Err(StaticSolveError::SelectionUnsettled { passes });
            }
            let x = &prepared.x0 + DVector::from_row_slice(&dx);
            state.update(&prepared, &x);
            passes += 1;
            iterations += 1;
            if rtklib_step_norm(&dx, &prepared.clock_groups()) < SELECTION_STEP_TOL_M {
                // The rows at the position reached when every epoch keeps its
                // selection there, else the rows stepped with, evaluated there.
                let post = prepare_static(eph, epochs, &epoch_inputs, placements, model, &state)?;
                if post.same_sets(&prepared) {
                    break post;
                }
                match residual_static_unweighted(eph, &prepared, x.as_slice(), model) {
                    Ok(_) => break prepared,
                    Err((epoch_index, satellite, SatModelGap::MissingGroupDelay)) => {
                        return Err(static_gap_error(
                            epoch_index,
                            satellite,
                            SatModelGap::MissingGroupDelay,
                        ));
                    }
                    Err((epoch_index, satellite, _))
                        if static_coverage_lost(
                            eph,
                            &prepared,
                            model,
                            epoch_index,
                            satellite,
                            x.as_slice(),
                        ) =>
                    {
                        // A satellite left the augmentation grid with the last
                        // step: the selection changed.
                        last = None;
                        continue;
                    }
                    Err((epoch_index, satellite, gap)) => {
                        return Err(static_gap_error(epoch_index, satellite, gap));
                    }
                }
            }
            last = Some(prepared);
            continue;
        }
        if passes == MAX_SELECTION_PASSES {
            return Err(StaticSolveError::SelectionUnsettled { passes });
        }
        // A new selection: the trust-region solve over it, from this iterate. Its
        // pass cannot end the solve; the next iterate is selected again.
        let weights = prepared.base_weights.clone();
        let end = solve_prepared(eph, &prepared, model, stacked, &weights, options.subproblem)?;
        passes += 1;
        match end {
            StaticPassEnd::Solved(report) => {
                iterations += report.iterations;
                state.update(&prepared, &report.x);
                last = Some(prepared);
            }
            StaticPassEnd::CoverageLost(x) => {
                // The last accepted iterate: its selection, if the same, is stepped
                // from rather than solved again.
                state.update(&prepared, &x);
                last = Some(prepared);
            }
        }
    };

    let mut status = Status::SelectionSettled;
    let mut final_weights = prepared.base_weights.clone();
    let mut outer_iterations = 0usize;
    let mut final_robust_scale_m = None;

    // Huber reweighting from the settled solve: each iteration weights the
    // selection at the current state by `huber(r / s)` and re-solves; it settles
    // when keyed position and receiver clocks move less than `outer_tol_m` in
    // their combined Euclidean norm and the selection at the new state is the
    // one solved with, and a solve whose budget runs out first ends
    // with `Status::OuterBudgetExhausted`. The reported rows are the ones the last
    // solve used, at the state it reached.
    if let Some(robust) = options.robust {
        let mut current = prepare_static(eph, epochs, &epoch_inputs, placements, model, &state)?;
        let mut settled = false;
        let mut oscillated = false;
        let initial_scale = mad_scale(&current.selection_residuals_m, robust.scale_floor_m)
            .map_err(map_robust_error)?;
        let initial_weights: Vec<f64> = current
            .selection_residuals_m
            .iter()
            .zip(current.base_weights.iter())
            .map(|(&r, &base)| base * huber_weight(r / initial_scale, robust.huber_k))
            .collect();
        let initial_clocks = static_cycle_clocks(&state);
        let mut cycles = crate::spp::OuterCycleDetector::new(crate::spp::OuterCycleSample {
            position_m: state.position_m(),
            clocks_m: initial_clocks,
            selection: current.used_sets(),
            scale_m: initial_scale,
            weights: initial_weights,
        });
        // How the last solve ended; a least-squares step ends at its own target.
        let mut last_inner = Status::SelectionSettled;
        // After a coverage loss the rows at the last accepted iterate, when every
        // epoch keeps the selection solved over, are stepped from rather than
        // solved again.
        let mut step_next = false;
        for _ in 0..robust.max_outer.saturating_sub(1) {
            let post = &current.selection_residuals_m;
            let scale = mad_scale(post, robust.scale_floor_m).map_err(map_robust_error)?;
            let effective: Vec<f64> = post
                .iter()
                .zip(current.base_weights.iter())
                .map(|(&r, &base)| base * huber_weight(r / scale, robust.huber_k))
                .collect();
            let x_prev = state.position_m();
            let clocks_prev = static_cycle_clocks(&state);
            outer_iterations += 1;
            if step_next {
                step_next = false;
                let dx = if stacked {
                    stacked_step(&current, &effective)
                } else {
                    weighted_normal_step(
                        &current.lines_of_sight,
                        &current.clock_columns,
                        current.n_params,
                        &effective,
                        &current.selection_residuals_m,
                    )
                }
                .ok_or(StaticSolveError::Singular(
                    least_squares::SolveError::SingularJacobian,
                ))?;
                let x = &current.x0 + DVector::from_row_slice(&dx);
                state.update(&current, &x);
                iterations += 1;
                last_inner = Status::SelectionSettled;
            } else {
                match solve_prepared(
                    eph,
                    &current,
                    model,
                    stacked,
                    &effective,
                    options.subproblem,
                )? {
                    StaticPassEnd::Solved(report) => {
                        iterations += report.iterations;
                        last_inner = report.status;
                        state.update(&current, &report.x);
                    }
                    StaticPassEnd::CoverageLost(x) => {
                        // The last accepted iterate, reported with the rows and
                        // weights there until a reweighted solve or step
                        // replaces them.
                        state.update(&current, &x);
                        let next =
                            prepare_static(eph, epochs, &epoch_inputs, placements, model, &state)?;
                        step_next = next.same_sets(&current);
                        current = next;
                        prepared = current.clone();
                        final_weights = prepared.base_weights.clone();
                        final_robust_scale_m = None;
                        continue;
                    }
                }
            }
            final_weights = effective;
            final_robust_scale_m = Some(scale);
            let x_now = state.position_m();
            let solved_clocks = static_cycle_clocks(&state);
            let state_step =
                crate::spp::outer_state_step_m(x_prev, &clocks_prev, x_now, &solved_clocks);
            let next = prepare_static(eph, epochs, &epoch_inputs, placements, model, &state)?;
            let same_sets = next.same_sets(&current);
            prepared = std::mem::replace(&mut current, next);
            if !same_sets {
                let x_now = state.parameters(&prepared);
                if let Err((epoch_index, satellite, gap)) =
                    residual_static_unweighted(eph, &prepared, x_now.as_slice(), model)
                {
                    if matches!(gap, SatModelGap::MissingGroupDelay) {
                        return Err(static_gap_error(epoch_index, satellite, gap));
                    }
                    if !static_coverage_lost(
                        eph,
                        &prepared,
                        model,
                        epoch_index,
                        satellite,
                        x_now.as_slice(),
                    ) {
                        return Err(static_gap_error(epoch_index, satellite, gap));
                    }
                    // A satellite left the augmentation grid: report the rows and
                    // weights at the state reached.
                    prepared = current.clone();
                    final_weights = prepared.base_weights.clone();
                    final_robust_scale_m = None;
                }
            }
            if crate::spp::outer_state_settled(state_step, same_sets, robust.outer_tol_m) {
                settled = true;
                break;
            }
            let scale = mad_scale(&current.selection_residuals_m, robust.scale_floor_m)
                .map_err(map_robust_error)?;
            let weights: Vec<f64> = current
                .selection_residuals_m
                .iter()
                .zip(current.base_weights.iter())
                .map(|(&r, &base)| base * huber_weight(r / scale, robust.huber_k))
                .collect();
            if cycles.closes_cycle(
                crate::spp::OuterCycleSample {
                    position_m: x_now,
                    clocks_m: solved_clocks,
                    selection: current.used_sets(),
                    scale_m: scale,
                    weights,
                },
                state_step,
                robust.outer_tol_m,
            ) {
                oscillated = true;
                break;
            }
        }
        status = if outer_iterations == 0 {
            Status::SelectionSettled
        } else if !solve_converged(last_inner) {
            last_inner
        } else if settled {
            Status::SelectionSettled
        } else if oscillated {
            Status::OuterOscillation
        } else {
            Status::OuterBudgetExhausted
        };
    }

    // The covariance and geometry diagnostics are the design at the reported
    // state, with the reported weights.
    let x = state.parameters(&prepared);
    let jacobian = static_jacobian(eph, &prepared, model, stacked, &x, &final_weights)?;
    finish_static(FinishStaticInput {
        eph,
        prepared: &prepared,
        options,
        model,
        x: x.as_slice(),
        jacobian: &jacobian,
        iterations,
        status,
        outer_iterations,
        final_robust_scale_m,
        final_weights: &final_weights,
    })
}

/// One epoch solved as single-point positioning solves it, with RTKLIB `estpos`, and
/// reported as a static solution: the estimator's covariance over the position and
/// the reported clocks, and each used satellite at its solution weight.
fn solve_static_epoch(
    eph: &dyn EphemerisSource,
    inputs: &SolveInputs,
    with_geodetic: bool,
) -> Result<CoreStaticSolution, StaticSolveError> {
    let solution = crate::spp::solve_without_limits(eph, inputs, with_geodetic).map_err(
        |error| match error {
            SppError::TooFewSatellites { used, required } => {
                StaticSolveError::TooFewMeasurements { used, required }
            }
            SppError::Singular(error) => StaticSolveError::Singular(error),
            SppError::DuplicateObservation { satellite } => {
                StaticSolveError::DuplicateObservation {
                    epoch_index: 0,
                    satellite,
                }
            }
            SppError::EphemerisLost { satellite } => StaticSolveError::EphemerisLost {
                epoch_index: 0,
                satellite,
            },
            SppError::SelectionUnsettled { passes } => {
                StaticSolveError::SelectionUnsettled { passes }
            }
            SppError::Ut1OutsideCoverage(reason) => StaticSolveError::Ut1OutsideCoverage(reason),
            source => StaticSolveError::EpochInput {
                epoch_index: 0,
                source,
            },
        },
    )?;
    let state_m2 = solution
        .estpos_diagnostics
        .as_ref()
        .and_then(|diagnostics| {
            diagnostics.state_covariance(&solution.metadata.systems, inputs.qzss_clock)
        })
        .ok_or(StaticSolveError::Singular(
            least_squares::SolveError::SingularJacobian,
        ))?;
    let n_parameters = state_m2.len();
    let covariance = StaticCovariance {
        state_m2,
        position_ecef_m2: solution.position_covariance.ecef_m2,
        position_enu_m2: solution.position_covariance.enu_m2,
    };
    let per_epoch_clock = solution
        .system_clocks_s
        .iter()
        .map(|&(system, clock_s)| StaticClockBias {
            epoch_index: 0,
            system,
            clock_s,
        })
        .collect();
    let residuals_m = solution
        .used_sats
        .iter()
        .zip(solution.residuals_m)
        .zip(solution.weights)
        .map(|((&satellite_id, residual_m), weight)| StaticResidual {
            epoch_index: 0,
            satellite_id,
            residual_m,
            base_weight: weight,
            effective_weight: weight,
            robust_weight_ratio: 1.0,
        })
        .collect();
    Ok(CoreStaticSolution {
        position: solution.position,
        geodetic: solution.geodetic,
        per_epoch_clock,
        covariance,
        geometry_quality: solution.geometry_quality,
        pdop: solution.dop.as_ref().map_or(f64::INFINITY, |dop| dop.pdop),
        residuals_m,
        used_sats: vec![solution.used_sats],
        rejected_sats: vec![solution.rejected_sats],
        metadata: StaticSolutionMetadata {
            iterations: solution.metadata.iterations,
            converged: solution.metadata.converged,
            status: solution.metadata.status,
            outer_iterations: solution.metadata.outer_iterations,
            final_robust_scale_m: solution.metadata.final_robust_scale_m,
            used_measurements: solution.metadata.used_count,
            n_parameters,
            redundancy: solution.metadata.redundancy,
            ut1_degraded: solution.metadata.ut1_degraded,
        },
    })
}

/// The line of sight of each row of `prepared` at the stacked state `x`.
fn static_lines_of_sight(
    eph: &dyn EphemerisSource,
    prepared: &PreparedStatic,
    x: &[f64],
    model: SppModelRecipe,
) -> Result<Vec<LineOfSight>, StaticSolveError> {
    let rx = [x[0], x[1], x[2]];
    let mut out = Vec::with_capacity(prepared.rows.len());
    for epoch in &prepared.epochs {
        let env = model_env(eph, &epoch.inputs, model, epoch.placement.as_ref());
        for &sat in &epoch.used {
            let lost = StaticSolveError::EphemerisLost {
                epoch_index: epoch.input_index,
                satellite: sat,
            };
            let p_meas = epoch
                .obs_by_id
                .iter()
                .find(|(id, _)| *id == sat)
                .map(|(_, p)| *p)
                .ok_or(lost.clone())?;
            let column = epoch.clock_offset
                + epoch
                    .systems
                    .iter()
                    .position(|s| *s == clock_system(sat.system, epoch.inputs.qzss_clock))
                    .unwrap_or(0);
            let m = match sat_model_checked(
                &env,
                sat,
                rx,
                x[column],
                p_meas,
                ionosphere_for(sat.system, &epoch.inputs),
            ) {
                Ok(m) => m,
                Err(SatModelGap::MissingGroupDelay) => {
                    return Err(StaticSolveError::EpochInput {
                        epoch_index: epoch.input_index,
                        source: SppError::InvalidInput {
                            field: "broadcast group delay for the selected code",
                            kind: SppInputErrorKind::Missing,
                        },
                    });
                }
                Err(_) => return Err(lost),
            };
            out.push(m.line_of_sight);
        }
    }
    Ok(out)
}

/// How one trust-region pass over the stacked rows ended.
enum StaticPassEnd {
    /// The solve over the rows ran to its end.
    Solved(least_squares::LeastSquaresReport),
    /// A satellite's line of sight left the augmentation ionosphere grid at a
    /// state the solve evaluated; the pass ends at the last accepted iterate, the
    /// given stacked state, as the SPP pass does.
    CoverageLost(DVector<f64>),
}

/// Whether `satellite` of epoch `epoch_index`, which has no model at the stacked
/// state `x`, has one there with the augmentation grid set aside.
fn static_coverage_lost(
    eph: &dyn EphemerisSource,
    prepared: &PreparedStatic,
    model: SppModelRecipe,
    epoch_index: usize,
    satellite: GnssSatelliteId,
    x: &[f64],
) -> bool {
    let Some(epoch) = prepared
        .epochs
        .iter()
        .find(|epoch| epoch.input_index == epoch_index)
    else {
        return false;
    };
    let Some(p_meas) = epoch
        .obs_by_id
        .iter()
        .find(|(id, _)| *id == satellite)
        .map(|(_, p)| *p)
    else {
        return false;
    };
    let column = epoch.clock_offset
        + epoch
            .systems
            .iter()
            .position(|s| *s == clock_system(satellite.system, epoch.inputs.qzss_clock))
            .unwrap_or(0);
    let env = model_env(eph, &epoch.inputs, model, epoch.placement.as_ref());
    lost_grid_coverage(
        &env,
        &epoch.inputs,
        satellite,
        [x[0], x[1], x[2]],
        x[column],
        p_meas,
    )
}

/// The iterate of a static solve: the shared position and each epoch's clocks.
struct StaticState {
    epochs: Vec<IterateState>,
}

impl StaticState {
    fn new(epochs: &[StaticEpoch], options: StaticSolveOptions) -> Self {
        let p = options.initial_position_m;
        Self {
            epochs: epochs
                .iter()
                .map(|epoch| {
                    IterateState::from_initial_guess([p[0], p[1], p[2], epoch.clock_initial_m])
                })
                .collect(),
        }
    }

    fn position_m(&self) -> [f64; 3] {
        self.epochs
            .first()
            .map_or([0.0; 3], |epoch| epoch.rx_ecef_m)
    }

    /// The state in the stacked layout of `prepared`: the position, then each
    /// epoch's clocks for the systems it has columns for.
    fn parameters(&self, prepared: &PreparedStatic) -> DVector<f64> {
        let mut x = self.position_m().to_vec();
        for (state, epoch) in self.epochs.iter().zip(&prepared.epochs) {
            x.extend(epoch.systems.iter().map(|&system| state.clock_m(system)));
        }
        DVector::from_vec(x)
    }

    /// Take the position and each epoch's clocks from the solution `x` of the
    /// stacked layout `prepared`. An epoch with no clock column keeps its clocks.
    fn update(&mut self, prepared: &PreparedStatic, x: &DVector<f64>) {
        for (state, epoch) in self.epochs.iter_mut().zip(&prepared.epochs) {
            let mut local = vec![x[0], x[1], x[2]];
            local.extend((0..epoch.systems.len()).map(|i| x[epoch.clock_offset + i]));
            if epoch.systems.is_empty() {
                state.rx_ecef_m = [x[0], x[1], x[2]];
            } else {
                state.update(&epoch.systems, &DVector::from_vec(local));
            }
        }
    }
}

fn static_cycle_clocks(state: &StaticState) -> Vec<(crate::spp::OuterClockKey, f64)> {
    let mut clocks = Vec::new();
    for (epoch_index, epoch) in state.epochs.iter().enumerate() {
        if epoch.explicit_clock_values().is_empty() {
            clocks.push((
                crate::spp::OuterClockKey::EpochReference { epoch_index },
                epoch.reference_clock_value_m(),
            ));
        } else {
            clocks.extend(
                epoch
                    .explicit_clock_values()
                    .iter()
                    .map(|&(system, clock_m)| {
                        (
                            crate::spp::OuterClockKey::EpochSystem {
                                epoch_index,
                                system,
                            },
                            clock_m,
                        )
                    }),
            );
        }
    }
    clocks
}

/// The weighted-residual Jacobian of the stacked rows of `prepared` at `x`, by the
/// forward difference the trust-region solve takes.
fn static_jacobian(
    eph: &dyn EphemerisSource,
    prepared: &PreparedStatic,
    model: SppModelRecipe,
    stacked: bool,
    x: &DVector<f64>,
    weights: &[f64],
) -> Result<DMatrix<f64>, StaticSolveError> {
    let lost = Cell::new(None::<(usize, GnssSatelliteId, SatModelGap)>);
    let sqrt_weights = DVector::from_row_slice(weights).map(f64::sqrt);
    let residual = |state: &DVector<f64>| -> DVector<f64> {
        match residual_static_unweighted(eph, prepared, state.as_slice(), model) {
            Ok(values) => DVector::from_vec(values).component_mul(&sqrt_weights),
            Err((epoch_index, satellite, gap)) => {
                lost.set(Some((epoch_index, satellite, gap)));
                DVector::zeros(prepared.rows.len())
            }
        }
    };
    let min_steps = if stacked {
        static_fd_min_steps(prepared.n_params)
    } else {
        DVector::zeros(prepared.n_params)
    };
    let f0 = residual(x);
    let jacobian = least_squares::jacobian_2point_with_min_steps(residual, x, &f0, &min_steps);
    if let Some((epoch_index, satellite, gap)) = lost.get() {
        if matches!(gap, SatModelGap::MissingGroupDelay) {
            return Err(StaticSolveError::EpochInput {
                epoch_index,
                source: SppError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    kind: SppInputErrorKind::Missing,
                },
            });
        }
        return Err(StaticSolveError::EphemerisLost {
            epoch_index,
            satellite,
        });
    }
    jacobian.map_err(StaticSolveError::Singular)
}

/// SciPy lstsq on the weighted lines of sight and clock indicators.
fn stacked_step(prepared: &PreparedStatic, weights: &[f64]) -> Option<Vec<f64>> {
    let mut design = weighted_design(
        &prepared.lines_of_sight,
        &prepared.clock_columns,
        prepared.n_params,
        weights,
    )?;
    let rhs = prepared
        .selection_residuals_m
        .iter()
        .zip(weights)
        .map(|(&r, &w)| r * w.sqrt())
        .collect();
    crate::astro::math::netlib::lstsq(design.as_mut_slice(), rhs, prepared.n_params)
}

/// One trust-region solve over the stacked rows of `prepared` with `weights`, from
/// the state `prepared` was made at.
fn solve_prepared(
    eph: &dyn EphemerisSource,
    prepared: &PreparedStatic,
    model: SppModelRecipe,
    stacked: bool,
    weights: &[f64],
    subproblem: TrustRegionSubproblem,
) -> Result<StaticPassEnd, StaticSolveError> {
    let opts = &STATIC_SOLVER;
    // The first measurement that has no model, and the state it had none at, are
    // recorded. A non-finite residual can also reject a trial, so retain the
    // last accepted state before the loss.
    let lost = std::cell::RefCell::new(None::<(usize, GnssSatelliteId, SatModelGap, DVector<f64>)>);
    let residual = |x: &DVector<f64>| -> DVector<f64> {
        match residual_static_unweighted(eph, prepared, x.as_slice(), model) {
            Ok(values) => DVector::from_vec(values),
            Err((epoch_index, satellite, gap)) => {
                let mut lost = lost.borrow_mut();
                if lost.is_none() {
                    *lost = Some((epoch_index, satellite, gap, x.clone()));
                }
                DVector::from_element(prepared.rows.len(), f64::NAN)
            }
        }
    };
    let mut last_accepted: Option<DVector<f64>> = None;
    let numerics = NetlibNumerics::without_contraction();
    let result = if stacked {
        let mut problem = LeastSquaresProblem::with_weights_and_fd_min_steps(
            &residual,
            prepared.x0.clone(),
            DVector::from_row_slice(weights),
            static_fd_min_steps(prepared.n_params),
        );
        let mut observe = |x: &[f64]| {
            if lost.borrow().is_none() {
                last_accepted = Some(DVector::from_column_slice(x));
            }
        };
        let result = least_squares::solve_trf_netlib_observed(
            &problem,
            opts,
            subproblem,
            &numerics,
            &mut observe,
        );
        // A common scale cancels in the minimizer. Retry only a failed
        // evaluation, leaving selection, diagnostics and covariance in
        // the original units. A coverage loss belongs to the first pass.
        if result.is_err() && lost.borrow().is_none() && problem.normalize_sqrt_weights() {
            least_squares::solve_trf_netlib_observed(
                &problem,
                opts,
                subproblem,
                &numerics,
                &mut observe,
            )
        } else {
            result
        }
    } else {
        use trust_region_least_squares::trf::{
            jacobian_2point, trf_no_bounds_with_options, JacobianLayout, TrfOptions,
            TrfSolveOptions,
        };

        let n_rows = prepared.rows.len();
        let n_params = prepared.n_params;
        let run_trf = |sqrt_weights: &[f64], last_accepted: &mut Option<DVector<f64>>| {
            let eval_weighted = |x: &[f64], out: &mut Vec<f64>| {
                out.clear();
                match residual_static_unweighted(eph, prepared, x, model) {
                    Ok(values) => {
                        out.extend(values.into_iter().zip(sqrt_weights).map(|(v, &sw)| v * sw));
                    }
                    Err((epoch_index, satellite, gap)) => {
                        let mut lost = lost.borrow_mut();
                        if lost.is_none() {
                            *lost = Some((epoch_index, satellite, gap, DVector::from_row_slice(x)));
                        }
                        out.resize(n_rows, f64::NAN);
                    }
                }
            };
            let mut fun = |x: &[f64], out: &mut Vec<f64>| eval_weighted(x, out);
            let mut scratch = Vec::new();
            let mut jac = |x: &[f64], f: &[f64], j: &mut Vec<f64>| {
                *last_accepted = Some(DVector::from_row_slice(x));
                if jacobian_2point(&mut |p, out| eval_weighted(p, out), x, f, j, &mut scratch)
                    .is_err()
                {
                    j.clear();
                }
            };
            let trf_opts = TrfOptions {
                ftol: opts.ftol,
                xtol: opts.xtol,
                gtol: opts.gtol,
                max_nfev: Some(opts.max_nfev),
                ..TrfOptions::default()
            };
            trf_no_bounds_with_options(
                &mut fun,
                &mut jac,
                prepared.x0.as_slice(),
                &numerics,
                &TrfSolveOptions::from_trf(trf_opts).with_subproblem(subproblem),
                JacobianLayout::RowMajor,
            )
        };
        let sqrt_weights: Vec<f64> = weights.iter().map(|&w| w.sqrt()).collect();
        let scaled_weights = |require_upscale: bool| {
            if !sqrt_weights.iter().all(|&sw| sw.is_finite() && sw >= 0.0) {
                return None;
            }
            let max_sw = sqrt_weights.iter().copied().fold(0.0_f64, f64::max);
            if !(max_sw.is_finite() && max_sw > 0.0) {
                return None;
            }
            let shift = -libm::frexp(max_sw).1;
            if shift == 0 || (require_upscale && shift < 0) {
                return None;
            }
            Some((
                shift,
                sqrt_weights
                    .iter()
                    .map(|&sw| libm::scalbn(sw, shift))
                    .collect::<Vec<_>>(),
            ))
        };
        let trf_result = match run_trf(&sqrt_weights, &mut last_accepted) {
            Ok(report) if lost.borrow().is_none() => {
                // Extreme weights can overflow trial residuals/cost (stalling
                // TRF at status == 0 or leaving non-finite diagnostics), shrink
                // ||J^T f||_inf below gtol prematurely (status == 1), or
                // underflow cost into subnormals. Retry with power-of-two
                // weight scaling, which leaves the minimizer invariant.
                let retry = if !report.cost.is_finite() || !report.optimality.is_finite() {
                    scaled_weights(false).map(|(_, sw)| sw)
                } else if report.status == 0 {
                    scaled_weights(false).and_then(|(shift, sw)| {
                        (prepared.has_custom_weights || shift.abs() >= 16).then_some(sw)
                    })
                } else if report.status == 1 {
                    scaled_weights(true).and_then(|(shift, sw)| {
                        let allow = prepared.has_custom_weights || shift >= 16;
                        let needs_retry = report.njev == 1
                            || (report.optimality == 0.0 && shift >= 256)
                            || libm::scalbn(report.optimality, 2 * shift) >= opts.gtol;
                        (allow && needs_retry).then_some(sw)
                    })
                } else if report.cost < f64::MIN_POSITIVE {
                    scaled_weights(true).and_then(|(shift, sw)| (shift >= 256).then_some(sw))
                } else {
                    None
                };
                if let Some(scaled_sw) = retry {
                    last_accepted = None;
                    run_trf(&scaled_sw, &mut last_accepted)
                } else {
                    Ok(report)
                }
            }
            Ok(report) => Ok(report),
            Err(err) if lost.borrow().is_none() => {
                // Power-of-two weight scaling leaves the weighted least-squares
                // objective's minimizer invariant when extreme weights cause
                // intermediate squares in TRF to overflow or underflow.
                if let Some((_, scaled_sw)) = scaled_weights(false) {
                    last_accepted = None;
                    run_trf(&scaled_sw, &mut last_accepted)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        };
        trf_result
            .map(|report| least_squares::LeastSquaresReport {
                x: DVector::from_vec(report.x),
                residual: DVector::from_vec(report.fun),
                cost: report.cost,
                jacobian: DMatrix::from_row_slice(n_rows, n_params, &report.jac),
                optimality_inf: report.optimality,
                iterations: report.njev.saturating_sub(1),
                status: match report.status {
                    1 => Status::GradientTolerance,
                    2 => Status::CostTolerance,
                    3 | 4 => Status::StepTolerance,
                    _ => Status::MaxEvaluations,
                },
            })
            .map_err(|_| least_squares::SolveError::SingularJacobian)
    };
    if let Some((epoch_index, satellite, gap, x)) = lost.into_inner() {
        if matches!(gap, SatModelGap::MissingGroupDelay) {
            return Err(StaticSolveError::EpochInput {
                epoch_index,
                source: SppError::InvalidInput {
                    field: "broadcast group delay for the selected code",
                    kind: SppInputErrorKind::Missing,
                },
            });
        }
        if static_coverage_lost(eph, prepared, model, epoch_index, satellite, x.as_slice()) {
            if let Some(accepted) = last_accepted {
                return Ok(StaticPassEnd::CoverageLost(accepted));
            }
        }
        return Err(StaticSolveError::EphemerisLost {
            epoch_index,
            satellite,
        });
    }
    result
        .map(StaticPassEnd::Solved)
        .map_err(StaticSolveError::Singular)
}

fn static_fd_min_steps(n_params: usize) -> DVector<f64> {
    DVector::from_iterator(
        n_params,
        (0..n_params).map(|index| {
            if index < 3 {
                STATIC_POSITION_FD_MIN_STEP_M
            } else {
                0.0
            }
        }),
    )
}

/// Each epoch's SPP inputs, with the ionosphere sets of the navigation product where the
/// epoch states none, validated once for every pass.
fn validated_epoch_inputs(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    options: StaticSolveOptions,
) -> Result<Vec<Prepared<'static>>, StaticSolveError> {
    epochs
        .iter()
        .enumerate()
        .map(|(epoch_index, epoch)| {
            validate_epoch_weights(epoch)?;
            if let Some(satellite) = duplicate_satellite(&epoch.measurements) {
                return Err(StaticSolveError::DuplicateObservation {
                    epoch_index,
                    satellite,
                });
            }
            let inputs = solve_inputs_for_epoch(epoch, options);
            validate_solve_inputs(&inputs)
                .and_then(|()| Prepared::new(eph, &inputs).map(Prepared::into_owned))
                .map_err(|source| StaticSolveError::EpochInput {
                    epoch_index,
                    source,
                })
        })
        .collect()
}

/// The stacked rows at `state`: each epoch's selection at the shared position
/// and that epoch's clocks.
fn prepare_static(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    epoch_inputs: &[Prepared<'static>],
    placements: Option<&[Placement]>,
    model: SppModelRecipe,
    state: &StaticState,
) -> Result<PreparedStatic, StaticSolveError> {
    let mut prepared_epochs = Vec::with_capacity(epochs.len());
    let mut rows = Vec::new();
    let mut base_weights = Vec::new();
    let mut lines_of_sight = Vec::new();
    let mut clock_columns = Vec::new();
    let mut selection_residuals_m = Vec::new();
    let mut selection_sigmas_m = Vec::new();
    let mut has_custom_weights = false;
    let position = state.position_m();
    let mut x0 = position.to_vec();
    let mut clock_offset = 3usize;

    for (epoch_index, (epoch, inputs)) in epochs.iter().zip(epoch_inputs).enumerate() {
        // A satellite whose carrier an ionosphere-corrected epoch cannot scale
        // to is excluded by the selection, reported in `rejected_sats` with
        // `RejectionReason::IonosphereCarrierUnresolved`, and the epoch keeps
        // its other satellites.
        let epoch_state = &state.epochs[epoch_index];
        let placement = placements.map(|placements| &placements[epoch_index]);
        let selection = select_at(eph, inputs, model, placement, position, &|system| {
            epoch_state.clock_m(system)
        })
        .map_err(|source| StaticSolveError::EpochInput {
            epoch_index,
            source,
        })?;
        let systems = clock_systems(&selection.used, inputs.qzss_clock);
        let weight_by_sat = measurement_weight_map(epoch);
        let obs_by_id: Vec<(GnssSatelliteId, f64)> =
            crate::spp::usable_observations(&inputs.observations)
                .map(|m| (m.satellite_id, m.pseudorange_m))
                .collect();

        for (row_idx, &satellite_id) in selection.used.iter().enumerate() {
            let multiplier = weight_by_sat.get(&satellite_id).copied().unwrap_or(1.0);
            if multiplier != 1.0 {
                has_custom_weights = true;
            }
            let base_weight = selection.weights[row_idx] * multiplier;
            rows.push(RowRef {
                epoch_index,
                satellite_id,
                base_weight,
            });
            base_weights.push(base_weight);
            lines_of_sight.push(selection.lines_of_sight[row_idx]);
            selection_residuals_m.push(selection.residuals_m[row_idx]);
            if epochs.len() == 1 {
                selection_sigmas_m.push(selection.variances_m2[row_idx].sqrt() / multiplier.sqrt());
            }
            let system_index = systems
                .iter()
                .position(|s| *s == clock_system(satellite_id.system, inputs.qzss_clock))
                .unwrap_or(0);
            clock_columns.push(clock_offset + system_index);
        }

        x0.extend(systems.iter().map(|&system| epoch_state.clock_m(system)));

        prepared_epochs.push(PreparedEpoch {
            input_index: epoch_index,
            inputs: inputs.clone(),
            used: selection.used,
            rejected: selection.rejected,
            systems,
            clock_offset,
            obs_by_id,
            placement: placement.cloned(),
        });
        clock_offset += prepared_epochs
            .last()
            .expect("prepared epoch just pushed")
            .systems
            .len();
    }

    let n_params = x0.len();
    if rows.len() < n_params {
        return Err(StaticSolveError::TooFewMeasurements {
            used: rows.len(),
            required: n_params,
        });
    }

    Ok(PreparedStatic {
        epochs: prepared_epochs,
        rows,
        base_weights,
        lines_of_sight,
        clock_columns,
        selection_residuals_m,
        selection_sigmas_m,
        has_custom_weights,
        x0: DVector::from_vec(x0),
        n_params,
    })
}

fn solve_inputs_for_epoch(epoch: &StaticEpoch, options: StaticSolveOptions) -> SolveInputs {
    SolveInputs {
        observations: epoch.measurements.clone(),
        t_rx_j2000_s: epoch.t_rx_j2000_s,
        t_rx_second_of_day_s: epoch.t_rx_second_of_day_s,
        day_of_year: epoch.day_of_year,
        initial_guess: [
            options.initial_position_m[0],
            options.initial_position_m[1],
            options.initial_position_m[2],
            epoch.clock_initial_m,
        ],
        corrections: epoch.corrections,
        klobuchar: epoch.klobuchar,
        beidou_klobuchar: epoch.beidou_klobuchar,
        galileo_nequick: epoch.galileo_nequick,
        sbas_iono: epoch.sbas_iono.clone(),
        glonass_channels: epoch.glonass_channels.clone(),
        met: epoch.met,
        robust: None,
        pseudorange_code: epoch.pseudorange_code,
        qzss_clock: options.qzss_clock,
        troposphere_model: options.troposphere_model,
    }
}

struct FinishStaticInput<'a> {
    eph: &'a dyn EphemerisSource,
    prepared: &'a PreparedStatic,
    options: StaticSolveOptions,
    model: SppModelRecipe,
    x: &'a [f64],
    jacobian: &'a DMatrix<f64>,
    iterations: usize,
    status: Status,
    outer_iterations: usize,
    final_robust_scale_m: Option<f64>,
    final_weights: &'a [f64],
}

fn finish_static(input: FinishStaticInput<'_>) -> Result<CoreStaticSolution, StaticSolveError> {
    let FinishStaticInput {
        eph,
        prepared,
        options,
        model,
        x,
        jacobian,
        iterations,
        status,
        outer_iterations,
        final_robust_scale_m,
        final_weights,
    } = input;
    let position = ItrfPositionM::new(x[0], x[1], x[2]).expect("valid static position");
    let receiver_geodetic = geodetic_from_ecef(model.frame, [x[0], x[1], x[2]]);
    let geodetic = if options.with_geodetic {
        Some(receiver_geodetic)
    } else {
        None
    };
    for epoch in &prepared.epochs {
        epoch
            .inputs
            .applied_at(&epoch.used, receiver_geodetic)
            .map_err(|source| StaticSolveError::EpochInput {
                epoch_index: epoch.input_index,
                source,
            })?;
    }
    let per_epoch_clock = epoch_clocks(prepared, x);
    let residual_values = residual_static_unweighted(eph, prepared, x, model)
        .map_err(|(epoch_index, satellite, gap)| static_gap_error(epoch_index, satellite, gap))?;
    let residuals_m = residual_values
        .iter()
        .zip(prepared.rows.iter())
        .zip(final_weights.iter())
        .map(|((&residual_m, row), &effective_weight)| StaticResidual {
            epoch_index: row.epoch_index,
            satellite_id: row.satellite_id,
            residual_m,
            base_weight: row.base_weight,
            effective_weight,
            robust_weight_ratio: if row.base_weight > 0.0 {
                effective_weight / row.base_weight
            } else if let (Some(robust), Some(scale)) = (options.robust, final_robust_scale_m) {
                huber_weight(residual_m / scale, robust.huber_k)
            } else {
                1.0
            },
        })
        .collect::<Vec<_>>();

    let numerics = NetlibNumerics::without_contraction();
    let covariance_matrix =
        normal_covariance_with(&numerics, jacobian, 1.0).map_err(StaticSolveError::Singular)?;
    let covariance = static_covariance(&covariance_matrix, receiver_geodetic)?;
    // The rank, singular values and condition number are those of the design
    // RTKLIB solves with, `sqrt(W) [-e, 1]` at the reported state with the reported
    // weights, as SPP reports them. The covariance keeps the finite-difference
    // design of the solve's own model, which carries the atmospheric and Sagnac
    // derivatives.
    let lines_of_sight = static_lines_of_sight(eph, prepared, x, model)?;
    let design = weighted_design(
        &lines_of_sight,
        &prepared.clock_columns,
        prepared.n_params,
        final_weights,
    )
    .ok_or(StaticSolveError::Singular(
        least_squares::SolveError::SingularJacobian,
    ))?;
    let design_max = design.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let scaled_design = (design_max > 0.0 && libm::frexp(design_max).1.abs() >= 400).then(|| {
        let shift = -libm::frexp(design_max).1;
        design.map(|v| libm::scalbn(v, shift))
    });
    let svd = portable::svd(scaled_design.as_ref().unwrap_or(&design), false, false);
    let singular_values: Vec<f64> = svd.singular_values.iter().map(|value| value.0).collect();
    let diagnostics = singular_value_diagnostics(&singular_values, design.nrows(), design.ncols());
    if diagnostics.rank < prepared.n_params {
        return Err(StaticSolveError::Singular(
            least_squares::SolveError::SingularJacobian,
        ));
    }
    // The GDOP is the geometry's alone, every row at unit weight, as RTKLIB `dops`
    // forms it: the covariance is in square metres of the pseudorange variances the
    // rows are weighted by.
    let unit_weights = vec![1.0_f64; lines_of_sight.len()];
    let singular = || StaticSolveError::Singular(least_squares::SolveError::SingularJacobian);
    let (gdop, pdop) = if prepared.epochs.len() == 1 {
        // Keep the single-epoch SPP evaluation.
        weighted_normal_matrix(
            &lines_of_sight,
            &prepared.clock_columns,
            prepared.n_params,
            &unit_weights,
        )
        .and_then(|normal| invert_symmetric_pd(&normal))
        .map(|q| {
            (
                (0..prepared.n_params).map(|i| q[i][i]).sum::<f64>().sqrt(),
                (0..3).map(|i| q[i][i]).sum::<f64>().sqrt(),
            )
        })
        .ok_or_else(singular)?
    } else {
        // Nearly equal elevations can erase a direction in H^T H. Form
        // the unit-weight cofactor directly from the SVD of H.
        let geometry = weighted_design(
            &lines_of_sight,
            &prepared.clock_columns,
            prepared.n_params,
            &unit_weights,
        )
        .ok_or_else(singular)?;
        let q = normal_covariance_with(&numerics, &geometry, 1.0)
            .map_err(StaticSolveError::Singular)?;
        (
            crate::astro::math::netlib::pairwise_sum(q.nrows(), &|i| q[(i, i)]).sqrt(),
            (0..3).map(|i| q[(i, i)]).sum::<f64>().sqrt(),
        )
    };
    let redundancy = prepared.rows.len() as isize - prepared.n_params as isize;
    let geometry_quality = classify(
        diagnostics.rank,
        prepared.n_params,
        redundancy as i32,
        diagnostics.condition_number,
        gdop,
        false,
        GeometryQualityThresholds::default(),
    );
    let converged = solve_converged(status);

    Ok(CoreStaticSolution {
        position,
        geodetic,
        per_epoch_clock,
        covariance,
        geometry_quality,
        pdop,
        residuals_m,
        used_sats: prepared
            .epochs
            .iter()
            .map(|epoch| epoch.used.clone())
            .collect(),
        rejected_sats: prepared
            .epochs
            .iter()
            .map(|epoch| epoch.rejected.clone())
            .collect(),
        metadata: StaticSolutionMetadata {
            iterations,
            converged,
            status,
            outer_iterations,
            final_robust_scale_m,
            used_measurements: prepared.rows.len(),
            n_parameters: prepared.n_params,
            redundancy,
            ut1_degraded: None,
        },
    })
}

fn static_gap_error(
    epoch_index: usize,
    satellite: GnssSatelliteId,
    gap: SatModelGap,
) -> StaticSolveError {
    if matches!(gap, SatModelGap::MissingGroupDelay) {
        StaticSolveError::EpochInput {
            epoch_index,
            source: SppError::InvalidInput {
                field: "broadcast group delay for the selected code",
                kind: SppInputErrorKind::Missing,
            },
        }
    } else {
        StaticSolveError::EphemerisLost {
            epoch_index,
            satellite,
        }
    }
}

fn residual_static_unweighted(
    eph: &dyn EphemerisSource,
    prepared: &PreparedStatic,
    x: &[f64],
    model: SppModelRecipe,
) -> Result<Vec<f64>, (usize, GnssSatelliteId, SatModelGap)> {
    let mut out = Vec::with_capacity(prepared.rows.len());
    for epoch in &prepared.epochs {
        if epoch.used.is_empty() {
            continue;
        }
        let mut local = Vec::with_capacity(3 + epoch.systems.len());
        local.extend_from_slice(&x[0..3]);
        for clock_idx in 0..epoch.systems.len() {
            local.push(x[epoch.clock_offset + clock_idx]);
        }
        let residuals = residual_unweighted_placed(
            eph,
            &epoch.used,
            &epoch.obs_by_id,
            &local,
            &epoch.inputs,
            model,
            epoch.placement.as_ref(),
            None,
        )
        .map_err(|(satellite, gap)| (epoch.input_index, satellite, gap))?;
        out.extend(residuals);
    }
    Ok(out)
}

fn static_covariance(
    covariance: &DMatrix<f64>,
    receiver: Wgs84Geodetic,
) -> Result<StaticCovariance, StaticSolveError> {
    let state_m2 = matrix_to_rows(covariance);
    let position_ecef_m2 = [
        [covariance[(0, 0)], covariance[(0, 1)], covariance[(0, 2)]],
        [covariance[(1, 0)], covariance[(1, 1)], covariance[(1, 2)]],
        [covariance[(2, 0)], covariance[(2, 1)], covariance[(2, 2)]],
    ];
    let position_enu_m2 =
        rotate_covariance_ecef_to_enu_m2(position_ecef_m2, receiver).map_err(|_| {
            StaticSolveError::Singular(least_squares::SolveError::InvalidInput {
                field: "position_enu_m2",
                reason: "not finite",
            })
        })?;
    Ok(StaticCovariance {
        state_m2,
        position_ecef_m2,
        position_enu_m2,
    })
}

fn epoch_clocks(prepared: &PreparedStatic, x: &[f64]) -> Vec<StaticClockBias> {
    let mut clocks = Vec::new();
    for epoch in &prepared.epochs {
        for (clock_idx, &system) in epoch.systems.iter().enumerate() {
            clocks.push(StaticClockBias {
                epoch_index: epoch.input_index,
                system,
                clock_s: x[epoch.clock_offset + clock_idx] / C_M_S,
            });
        }
    }
    clocks
}

fn validate_static_options(options: StaticSolveOptions) -> Result<(), StaticSolveError> {
    if let Err(SolutionValidationError::InvalidOptions { field, .. }) =
        validate_solution_validation_options(options.validation)
    {
        return Err(StaticSolveError::InvalidInput {
            field,
            kind: SppInputErrorKind::OutOfRange,
        });
    }
    validate::finite_slice(&options.initial_position_m, "initial_position_m")
        .map_err(map_static_input_error)?;
    if let Some(robust) = options.robust {
        if robust.max_outer == 0 {
            return Err(StaticSolveError::InvalidInput {
                field: "robust.max_outer",
                kind: SppInputErrorKind::NotPositive,
            });
        }
        validate::finite_positive(robust.huber_k, "robust.huber_k")
            .map_err(map_static_input_error)?;
        validate::finite_positive(robust.scale_floor_m, "robust.scale_floor_m")
            .map_err(map_static_input_error)?;
        validate::finite_positive(robust.outer_tol_m, "robust.outer_tol_m")
            .map_err(map_static_input_error)?;
    }
    Ok(())
}

fn validate_epoch_weights(epoch: &StaticEpoch) -> Result<(), StaticSolveError> {
    if let Some(weights) = &epoch.weights {
        if weights.len() != epoch.measurements.len() {
            return Err(StaticSolveError::InvalidInput {
                field: "epoch.weights",
                kind: SppInputErrorKind::OutOfRange,
            });
        }
        for &weight in weights {
            validate::finite_positive(weight, "epoch.weights").map_err(map_static_input_error)?;
        }
    }
    Ok(())
}

fn measurement_weight_map(epoch: &StaticEpoch) -> BTreeMap<GnssSatelliteId, f64> {
    epoch
        .weights
        .as_ref()
        .map(|weights| {
            epoch
                .measurements
                .iter()
                .zip(weights.iter())
                .filter(|(measurement, _)| {
                    measurement.pseudorange_m.is_finite() && measurement.pseudorange_m > 0.0
                })
                .map(|(measurement, &weight)| (measurement.satellite_id, weight))
                .collect()
        })
        .unwrap_or_default()
}

fn duplicate_satellite(measurements: &[Observation]) -> Option<GnssSatelliteId> {
    let mut ids: Vec<GnssSatelliteId> = crate::spp::usable_observations(measurements)
        .map(|m| m.satellite_id)
        .collect();
    ids.sort_unstable();
    ids.windows(2)
        .find(|pair| pair[0] == pair[1])
        .map(|pair| pair[0])
}

fn build_influence(
    eph: &dyn EphemerisSource,
    epochs: &[StaticEpoch],
    options: StaticSolveOptions,
    full: &CoreStaticSolution,
    model: SppModelRecipe,
) -> (
    Vec<StaticEpochInfluence>,
    Vec<StaticSatelliteInfluence>,
    Vec<StaticSatelliteBatchInfluence>,
) {
    let epoch_influence = (0..epochs.len())
        .map(|epoch_index| {
            let mut subset = epochs.to_vec();
            let omitted_measurements = subset[epoch_index].measurements.len();
            subset.remove(epoch_index);
            let result = solve_static_core(eph, &subset, None, options, model);
            let (status, position_delta_m, position_delta_norm_m, residual_rms_m) =
                influence_result(full.position.as_array(), result);
            StaticEpochInfluence {
                epoch_index,
                omitted_measurements,
                status,
                position_delta_m,
                position_delta_norm_m,
                residual_rms_m,
                min_robust_weight_ratio: min_epoch_weight_ratio(full, epoch_index),
            }
        })
        .collect();

    let satellite_ids = full
        .residuals_m
        .iter()
        .map(|row| row.satellite_id)
        .collect::<BTreeSet<_>>();
    let satellite_batch_influence = satellite_ids
        .into_iter()
        .map(|satellite_id| {
            let subset = omit_satellite_all_epochs(epochs, satellite_id);
            let result = solve_static_core(eph, &subset, None, options, model);
            let (status, position_delta_m, position_delta_norm_m, residual_rms_m) =
                influence_result(full.position.as_array(), result);
            StaticSatelliteBatchInfluence {
                satellite_id,
                omitted_measurements: full
                    .residuals_m
                    .iter()
                    .filter(|row| row.satellite_id == satellite_id)
                    .count(),
                status,
                position_delta_m,
                position_delta_norm_m,
                residual_rms_m,
                min_robust_weight_ratio: min_satellite_weight_ratio(full, satellite_id),
            }
        })
        .collect();

    let satellite_influence = full
        .residuals_m
        .iter()
        .map(|row| {
            let subset = omit_satellite(epochs, row.epoch_index, row.satellite_id);
            let result = solve_static_core(eph, &subset, None, options, model);
            let (status, position_delta_m, position_delta_norm_m, residual_rms_m) =
                influence_result(full.position.as_array(), result);
            StaticSatelliteInfluence {
                epoch_index: row.epoch_index,
                satellite_id: row.satellite_id,
                status,
                position_delta_m,
                position_delta_norm_m,
                residual_rms_m,
                residual_m: row.residual_m,
                base_weight: row.base_weight,
                effective_weight: row.effective_weight,
                robust_weight_ratio: row.robust_weight_ratio,
            }
        })
        .collect();

    (
        epoch_influence,
        satellite_influence,
        satellite_batch_influence,
    )
}

fn omit_satellite(
    epochs: &[StaticEpoch],
    epoch_index: usize,
    satellite_id: GnssSatelliteId,
) -> Vec<StaticEpoch> {
    let mut subset = epochs.to_vec();
    remove_satellite_from_epoch(&mut subset[epoch_index], satellite_id);
    subset
}

fn omit_satellite_all_epochs(
    epochs: &[StaticEpoch],
    satellite_id: GnssSatelliteId,
) -> Vec<StaticEpoch> {
    let mut subset = epochs.to_vec();
    for epoch in &mut subset {
        remove_satellite_from_epoch(epoch, satellite_id);
    }
    subset
}

fn remove_satellite_from_epoch(epoch: &mut StaticEpoch, satellite_id: GnssSatelliteId) {
    let old_measurements = std::mem::take(&mut epoch.measurements);
    let old_weights = epoch.weights.take();
    let mut measurements = Vec::with_capacity(old_measurements.len());
    let mut weights = old_weights
        .as_ref()
        .map(|_| Vec::with_capacity(old_measurements.len()));
    for (idx, measurement) in old_measurements.into_iter().enumerate() {
        if measurement.satellite_id == satellite_id {
            continue;
        }
        measurements.push(measurement);
        if let (Some(old), Some(new_weights)) = (&old_weights, &mut weights) {
            new_weights.push(old[idx]);
        }
    }
    epoch.measurements = measurements;
    epoch.weights = weights;
}

fn influence_result(
    full_position: [f64; 3],
    result: Result<CoreStaticSolution, StaticSolveError>,
) -> (
    StaticInfluenceStatus,
    Option<[f64; 3]>,
    Option<f64>,
    Option<f64>,
) {
    match result {
        Ok(solution) => {
            let position = solution.position.as_array();
            let delta = [
                position[0] - full_position[0],
                position[1] - full_position[1],
                position[2] - full_position[2],
            ];
            let norm = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            let residual_values = solution
                .residuals_m
                .iter()
                .map(|row| row.residual_m)
                .collect::<Vec<_>>();
            (
                StaticInfluenceStatus::Solved,
                Some(delta),
                Some(norm),
                Some(residual_rms(&residual_values)),
            )
        }
        Err(error) => (influence_status(&error), None, None, None),
    }
}

fn influence_status(error: &StaticSolveError) -> StaticInfluenceStatus {
    match error {
        StaticSolveError::TooFewMeasurements { .. } | StaticSolveError::EmptyEpochs => {
            StaticInfluenceStatus::TooFewMeasurements
        }
        StaticSolveError::Singular(_) => StaticInfluenceStatus::SingularGeometry,
        StaticSolveError::InvalidInput { .. }
        | StaticSolveError::EpochInput { .. }
        | StaticSolveError::DuplicateObservation { .. } => StaticInfluenceStatus::InvalidInput,
        StaticSolveError::EphemerisLost { .. } | StaticSolveError::Ut1OutsideCoverage(_) => {
            StaticInfluenceStatus::EphemerisUnavailable
        }
        StaticSolveError::SelectionUnsettled { .. } => StaticInfluenceStatus::SolveFailed,
    }
}

fn min_epoch_weight_ratio(full: &CoreStaticSolution, epoch_index: usize) -> f64 {
    full.residuals_m
        .iter()
        .filter(|row| row.epoch_index == epoch_index)
        .map(|row| row.robust_weight_ratio)
        .fold(1.0, f64::min)
}

fn min_satellite_weight_ratio(full: &CoreStaticSolution, satellite_id: GnssSatelliteId) -> f64 {
    full.residuals_m
        .iter()
        .filter(|row| row.satellite_id == satellite_id)
        .map(|row| row.robust_weight_ratio)
        .fold(1.0, f64::min)
}

fn matrix_to_rows(matrix: &DMatrix<f64>) -> Vec<Vec<f64>> {
    (0..matrix.nrows())
        .map(|row| (0..matrix.ncols()).map(|col| matrix[(row, col)]).collect())
        .collect()
}

fn residual_rms(residuals: &[f64]) -> f64 {
    if residuals.is_empty() {
        return 0.0;
    }
    let sum_sq = residuals.iter().map(|r| r * r).sum::<f64>();
    (sum_sq / residuals.len() as f64).sqrt()
}

fn map_static_input_error(error: validate::FieldError) -> StaticSolveError {
    StaticSolveError::InvalidInput {
        field: error.field(),
        kind: SppInputErrorKind::from(&error),
    }
}

fn map_robust_error(error: RobustError) -> StaticSolveError {
    let field = match error.field() {
        "scale_floor" => "robust.scale_floor_m",
        "residuals" | "values" => "robust.residuals",
        other => other,
    };
    let kind = match error.reason() {
        "not finite" => SppInputErrorKind::NonFinite,
        "not positive" => SppInputErrorKind::NotPositive,
        "negative" => SppInputErrorKind::Negative,
        "out of range" => SppInputErrorKind::OutOfRange,
        _ => SppInputErrorKind::OutOfRange,
    };
    StaticSolveError::InvalidInput { field, kind }
}

#[cfg(test)]
mod tests;
