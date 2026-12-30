//! Source localization from arrival times.
//!
//! This sans-I/O module solves for an event position from sensors at known
//! Cartesian coordinates. Coordinates are metres in a caller-chosen 2D or 3D
//! frame, times are seconds, and propagation speeds are metres per second.
//!
//! # Measurement models
//!
//! Absolute time of arrival (ToA) uses
//!
//! ```text
//! t_i = t0 + ||x - s_i|| / c_i,
//! ```
//!
//! with state `[x, t0]`: two or three position coordinates followed by the
//! origin time. Time difference of arrival (TDOA) uses
//!
//! ```text
//! t_i - t_ref = ||x - s_i|| / c_i - ||x - s_ref|| / c_ref,
//! ```
//!
//! with position-only state `[x]`. After a TDOA position solve, the origin time
//! is recovered from the absolute arrivals. Linear loss uses their arithmetic
//! mean exactly; a non-linear loss applies one iteratively reweighted refinement
//! so an arrival downweighted by the position solve is also downweighted in the
//! reported time.
//!
//! Both modes require at least `dimension + 1` sensors: three in 2D or four in
//! 3D. The closed-form seed is the spherical-intersection linearization of
//! H. C. Schau and A. Z. Robinson, *IEEE Transactions on Acoustics, Speech, and
//! Signal Processing* 35(8), 1987, followed by a quadratic in the reference
//! range (TDOA) or emission-distance unknown `c * t0` (ToA). See
//! [`closed_form_initial_guess`].
//!
//! Both modes use SciPy's dense trust-region reflective iteration with Jacobian
//! scaling, with the trust-region step of [`SourceLocateConfig::subproblem`].
//! The solution covariance is `(J^T J)^-1 * timing_sigma_s^2`, formed
//! from the SVD of the final loss-adjusted Jacobian. At the fitted
//! state this is the local estimate covariance. [`source_crlb`] evaluates the
//! same timing-information interpretation at a proposed source point through
//! the shared DOP machinery, where it is a Cramer-Rao lower bound (CRLB).
//! The final geometry rank uses the column-scaled singular-value cutoff
//! described by [`source_crlb`]. In TDOA, the rank calculation reconciles
//! near-cancelling differences from the reference for exactly equal derivative
//! components before column normalization.
//!
//! By default [`locate_source`] also measures each sensor's influence by running
//! one complete nonlinear leave-one-out solve per sensor. Each record reports
//! the full-solution ToA residual, held-out ToA residual, state displacement,
//! robust-loss weight, and normalized residual magnitude. Call
//! [`locate_source_with`] with a [`SourceLocateConfig`] whose
//! `include_influence` is `false` to skip those re-solves.
//!
//! # Example
//!
//! ```
//! use sidereon_core::source_localization::{
//!     locate_source_with, Sensor, SourceLocateConfig, SourceLocateOptions, SourceSolveMode,
//! };
//!
//! let sensors = vec![
//!     Sensor::new(vec![0.0, 0.0]),
//!     Sensor::new(vec![100.0, 0.0]),
//!     Sensor::new(vec![0.0, 100.0]),
//!     Sensor::new(vec![100.0, 100.0]),
//! ];
//! let source_m = [30.0, 40.0];
//! let origin_time_s = 2.0;
//! let propagation_speed_m_s = 50.0;
//! let arrival_times_s = sensors
//!     .iter()
//!     .map(|sensor| {
//!         let dx = source_m[0] - sensor.position_m[0];
//!         let dy = source_m[1] - sensor.position_m[1];
//!         origin_time_s + (dx * dx + dy * dy).sqrt() / propagation_speed_m_s
//!     })
//!     .collect::<Vec<_>>();
//!
//! let mut options = SourceLocateOptions::default();
//! options.mode = SourceSolveMode::Toa;
//! let mut config = SourceLocateConfig::from(options);
//! config.include_influence = false;
//! let solution = locate_source_with(
//!     &sensors,
//!     &arrival_times_s,
//!     propagation_speed_m_s,
//!     &config,
//! )?;
//!
//! assert!((solution.position_m[0] - source_m[0]).abs() < 1.0e-8);
//! assert!((solution.position_m[1] - source_m[1]).abs() < 1.0e-8);
//! assert!((solution.origin_time_s.unwrap() - origin_time_s).abs() < 1.0e-10);
//! # Ok::<(), sidereon_core::source_localization::SourceLocalizationError>(())
//! ```

use core::fmt;
use std::collections::BTreeMap;

use nalgebra::DMatrix;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
pub use trust_region_least_squares::loss::Loss;
use trust_region_least_squares::model::{solve_model_with_host_and_options, ResidualModel};
use trust_region_least_squares::trf::{
    HostNumerics, JacobianLayout, OutOfRange, TrfError, TrfOptions, TrfResult,
    TrustRegionSubproblem, XScale,
};
use trust_region_least_squares::NetlibNumerics;

use crate::astro::math::dyadic::{binary64_integer, BINARY64_SHIFT};
use crate::astro::math::fast_math::two_sum;
use crate::astro::math::least_squares::{
    cofactor_from_rational_columns, covariance_from_exact_cofactor, covariance_from_svd,
    exact_normal_inverse, singular_value_diagnostics_with_cutoff,
};
use crate::astro::math::netlib::pairwise_sum;
use crate::dop::{self, Dop, DopError};
use crate::geometry_quality::{classify, GeometryQuality, GeometryQualityThresholds};
use crate::validate;

/// Relative tolerance for classifying a quadratic coefficient or discriminant
/// as numerically zero. The closed-form coefficients contain several dot
/// products, so 32 machine epsilons covers their rounding accumulation while
/// remaining far below a meaningful root separation.
const QUADRATIC_REL_EPS: f64 = 32.0 * f64::EPSILON;

/// A sensor with a known Cartesian position.
///
/// `propagation_speed_m_s` overrides the call-level propagation speed for this
/// sensor when it is present. That is a simple per-path timing approximation;
/// no refraction or ray tracing is modeled.
#[derive(Debug, Clone, PartialEq)]
pub struct Sensor {
    /// Sensor position in metres. The vector length must be 2 or 3.
    pub position_m: Vec<f64>,
    /// Optional per-sensor propagation speed in metres per second.
    pub propagation_speed_m_s: Option<f64>,
}

impl Sensor {
    /// Construct a sensor that uses the call-level propagation speed.
    pub fn new(position_m: impl Into<Vec<f64>>) -> Self {
        Self {
            position_m: position_m.into(),
            propagation_speed_m_s: None,
        }
    }

    /// Construct a sensor with its own propagation speed.
    pub fn with_speed(position_m: impl Into<Vec<f64>>, propagation_speed_m_s: f64) -> Self {
        Self {
            position_m: position_m.into(),
            propagation_speed_m_s: Some(propagation_speed_m_s),
        }
    }
}

/// Measurement model used by [`locate_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SourceSolveMode {
    /// Absolute time of arrival. The state is `[position..., origin_time]`.
    #[default]
    Toa,
    /// Time difference of arrival against a reference sensor.
    ///
    /// The residual subtracts the reference sensor equation and does not solve
    /// an origin-time state. The returned origin time is estimated after the
    /// position solve from the absolute arrivals.
    Tdoa {
        /// Reference sensor index.
        reference_sensor: usize,
    },
}

/// Options for [`locate_source`].
///
/// This type keeps its 1.0 shape so struct literals stay valid. Settings added
/// after 1.0 live on [`SourceLocateConfig`] and are passed through
/// [`locate_source_with`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SourceLocateOptions {
    /// ToA or TDOA residual form.
    pub mode: SourceSolveMode,
    /// Timing standard deviation used for covariance, CRLB, and normalized
    /// influence scores.
    pub timing_sigma_s: f64,
    /// Loss function passed to the trust-region least-squares solver.
    pub loss: Loss,
    /// Residual scale in seconds for non-linear loss functions.
    pub f_scale_s: f64,
    /// Optional solver function tolerance.
    pub ftol: Option<f64>,
    /// Optional solver step tolerance.
    pub xtol: Option<f64>,
    /// Optional solver gradient tolerance.
    pub gtol: Option<f64>,
    /// Optional maximum residual evaluations.
    pub max_nfev: Option<usize>,
}

impl Default for SourceLocateOptions {
    fn default() -> Self {
        Self {
            mode: SourceSolveMode::Toa,
            timing_sigma_s: 1.0,
            loss: Loss::Linear,
            f_scale_s: 1.0,
            ftol: None,
            xtol: None,
            gtol: None,
            max_nfev: None,
        }
    }
}

/// Full configuration for [`locate_source_with`].
///
/// This type is `#[non_exhaustive]` so later settings can be added without
/// breaking callers. Construct it from a [`SourceLocateOptions`] with
/// [`SourceLocateConfig::from`] or start from [`SourceLocateConfig::default`],
/// then set fields:
///
/// ```
/// use sidereon_core::source_localization::{SourceLocateConfig, SourceLocateOptions};
///
/// let mut config = SourceLocateConfig::from(SourceLocateOptions::default());
/// config.include_influence = false;
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct SourceLocateConfig {
    /// Solver and measurement-model options, unchanged from [`locate_source`].
    pub options: SourceLocateOptions,
    /// Whether to compute per-sensor leave-one-out influence diagnostics.
    ///
    /// Influence runs one full nonlinear re-solve per sensor. The default is
    /// `true`; set this to `false` to skip all leave-one-out solves and return
    /// an empty [`SourceSolution::per_sensor_influence`] vector. Every other
    /// output is bit-identical either way.
    pub include_influence: bool,
    /// Method of the trust-region step. [`TrustRegionSubproblem::SciPy`] gives
    /// the steps of SciPy's `least_squares(method="trf")`.
    pub subproblem: TrustRegionSubproblem,
}

impl Default for SourceLocateConfig {
    fn default() -> Self {
        Self {
            options: SourceLocateOptions::default(),
            include_influence: true,
            subproblem: TrustRegionSubproblem::default(),
        }
    }
}

impl From<SourceLocateOptions> for SourceLocateConfig {
    fn from(options: SourceLocateOptions) -> Self {
        Self {
            options,
            include_influence: true,
            subproblem: TrustRegionSubproblem::default(),
        }
    }
}

/// Closed-form seed used to start the iterative solve.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceInitialGuess {
    /// Initial position in metres.
    pub position_m: Vec<f64>,
    /// Initial origin time in seconds when it can be inferred.
    pub origin_time_s: Option<f64>,
    /// Root-mean-square residual of the seed in seconds.
    pub residual_rms_s: f64,
}

/// One residual associated with a sensor row.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceResidual {
    /// Sensor index in the caller's input slice.
    pub sensor_index: usize,
    /// Reference sensor for a TDOA residual, or `None` for ToA.
    pub reference_sensor_index: Option<usize>,
    /// Residual in seconds.
    pub residual_s: f64,
}

/// Per-sensor leave-one-out diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceSensorInfluence {
    /// Sensor index in the caller's input slice.
    pub sensor_index: usize,
    /// ToA residual at the full solution and estimated origin time, in seconds.
    ///
    /// This is a ToA residual in both solve modes, including TDOA mode.
    pub residual_s: f64,
    /// Held-out ToA residual after solving without this sensor, in seconds.
    ///
    /// This is evaluated at the leave-one-out estimated origin time in both
    /// solve modes, including TDOA mode.
    pub leave_one_out_residual_s: Option<f64>,
    /// Position change between the full and leave-one-out solutions, in metres.
    pub position_delta_m: Option<f64>,
    /// Origin-time change between the full and leave-one-out solutions, in seconds.
    pub origin_time_delta_s: Option<f64>,
    /// First-derivative loss weight for the full-solution residual.
    ///
    /// This field carries robust-loss downweighting separately from [`score`](Self::score).
    pub loss_weight: f64,
    /// Normalized residual magnitude in timing-sigma units.
    ///
    /// This is `max(|residual_s|, |leave_one_out_residual_s|) /
    /// timing_sigma_s`, or `|residual_s| / timing_sigma_s` when the
    /// leave-one-out solve is unavailable. Robust-loss downweighting is
    /// reported separately by [`loss_weight`](Self::loss_weight).
    pub score: f64,
}

/// Timing-information covariance for a source state.
///
/// This is `(J^T J)^-1 * timing_sigma_s^2` at the evaluation point. At a fitted
/// solution it is the local estimate covariance; at a proposed point it is the
/// Cramer-Rao lower bound (CRLB).
#[derive(Debug, Clone, PartialEq)]
pub struct SourceCovariance {
    /// Full state covariance in solver state order.
    pub state: Vec<Vec<f64>>,
    /// Position covariance block in square metres.
    pub position_m2: Vec<Vec<f64>>,
    /// Origin-time variance in square seconds when origin time is in the state.
    pub origin_time_s2: Option<f64>,
    /// Timing sigma used to scale the cofactor.
    pub timing_sigma_s: f64,
}

/// Source solution from [`locate_source`].
#[derive(Debug, Clone, PartialEq)]
pub struct SourceSolution {
    /// Estimated source position in metres.
    pub position_m: Vec<f64>,
    /// Estimated origin time in seconds.
    pub origin_time_s: Option<f64>,
    /// State covariance scaled by [`SourceLocateOptions::timing_sigma_s`].
    pub covariance: Option<SourceCovariance>,
    /// Solver residuals in seconds.
    pub residuals: Vec<SourceResidual>,
    /// Per-sensor influence diagnostics.
    pub per_sensor_influence: Vec<SourceSensorInfluence>,
    /// Geometry observability and covariance-validation diagnostics for the
    /// final timing design. Snapshot source solves use no propagated prior, so
    /// `ZeroRedundancy` covariance bounds are unvalidated, `Weak` bounds are
    /// reported without clamping, and `RankDeficient` is routed through a typed
    /// geometry error instead of returning a solution.
    ///
    /// Rank uses the final loss-adjusted Jacobian with each nonzero column
    /// scaled to unit norm and retains singular values greater than
    /// `max(m, n) * f64::EPSILON * s_max` for an `m`-by-`n` design.
    pub geometry_quality: GeometryQuality,
    /// Closed-form seed used to start the iterative solve.
    pub initial_guess: SourceInitialGuess,
    /// Trust-region termination code: `0` maximum evaluations, `1` gradient
    /// tolerance, `2` function tolerance, `3` step tolerance, or `4` both
    /// function and step tolerances.
    pub status: i32,
    /// Residual evaluations used by the solver.
    pub nfev: usize,
    /// Jacobian evaluations used by the solver.
    pub njev: usize,
    /// Final least-squares cost.
    pub cost: f64,
    /// Infinity norm of the final gradient.
    pub optimality: f64,
}

impl SourceSolution {
    /// Return the covariance as the CRLB for the timing sigma used by the solve.
    pub fn crlb(&self) -> Option<&SourceCovariance> {
        self.covariance.as_ref()
    }
}

/// CRLB and DOP for a proposed sensor/source geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceCrlb {
    /// DOP scalars formed from the timing design matrix.
    pub dop: Dop,
    /// State covariance scaled by the requested timing sigma.
    pub covariance: SourceCovariance,
}

/// Source-localization failure.
#[derive(Debug, Clone, PartialEq)]
pub enum SourceLocalizationError {
    /// A boundary input is malformed.
    InvalidInput {
        /// Name of the malformed field.
        field: &'static str,
        /// Stable validation reason.
        reason: &'static str,
    },
    /// There are fewer sensors than the selected solve needs.
    TooFewSensors {
        /// Number of sensors supplied.
        sensors: usize,
        /// Minimum number of sensors required.
        needed: usize,
    },
    /// The closed-form initializer could not solve the geometry.
    InitializerSingular,
    /// Geometry DOP or CRLB failed.
    Geometry(DopError),
    /// The trust-region solver failed.
    Solver(TrfError),
    /// The trust-region solver exhausted its evaluation budget.
    DidNotConverge {
        /// Solver status code.
        status: i32,
    },
}

impl fmt::Display for SourceLocalizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid source localization input {field}: {reason}")
            }
            Self::TooFewSensors { sensors, needed } => {
                write!(
                    f,
                    "source localization has {sensors} sensors; need at least {needed}"
                )
            }
            Self::InitializerSingular => write!(f, "closed-form source initializer is singular"),
            Self::Geometry(err) => write!(f, "source geometry failed: {err}"),
            Self::Solver(err) => write!(f, "source solver failed: {err}"),
            Self::DidNotConverge { status } => {
                write!(f, "source solver did not converge, status {status}")
            }
        }
    }
}

impl std::error::Error for SourceLocalizationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Geometry(err) => Some(err),
            Self::Solver(err) => Some(err),
            _ => None,
        }
    }
}

impl From<DopError> for SourceLocalizationError {
    fn from(value: DopError) -> Self {
        Self::Geometry(value)
    }
}

impl From<TrfError> for SourceLocalizationError {
    fn from(value: TrfError) -> Self {
        Self::Solver(value)
    }
}

/// Locate a source from sensor arrival times.
///
/// `sensors` and `arrival_times_s` must have matching length. Positions must
/// all be 2D or all be 3D. The call-level propagation speed is used for every
/// sensor without a per-sensor override.
///
/// # Errors
///
/// Returns [`SourceLocalizationError::InvalidInput`] for malformed, non-finite,
/// or inconsistent inputs; [`SourceLocalizationError::TooFewSensors`] when the
/// selected dimension has fewer than `dimension + 1` sensors;
/// [`SourceLocalizationError::InitializerSingular`] when the closed-form seed
/// geometry is degenerate; [`SourceLocalizationError::Solver`] when the
/// trust-region solver rejects the problem; [`SourceLocalizationError::DidNotConverge`]
/// when its evaluation budget is exhausted; or
/// [`SourceLocalizationError::Geometry`] when the final Jacobian is singular
/// or the covariance cannot be represented. A final position coincident
/// with a sensor has no range derivative and gives [`SourceLocalizationError::InvalidInput`],
/// as does a solution whose cost or another result is beyond the range of binary64,
/// such as residuals above about `1e154` s.
pub fn locate_source(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    options: &SourceLocateOptions,
) -> Result<SourceSolution, SourceLocalizationError> {
    locate_source_inner(
        sensors,
        arrival_times_s,
        propagation_speed_m_s,
        options,
        TrustRegionSubproblem::default(),
        true,
    )
}

/// Locate a source from sensor arrival times with a full [`SourceLocateConfig`].
///
/// This is [`locate_source`] plus the settings that live on the config, such
/// as [`SourceLocateConfig::include_influence`]. With a default config the two
/// entry points are equivalent.
///
/// # Errors
///
/// The same [`SourceLocalizationError`] variants as [`locate_source`].
pub fn locate_source_with(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    config: &SourceLocateConfig,
) -> Result<SourceSolution, SourceLocalizationError> {
    locate_source_inner(
        sensors,
        arrival_times_s,
        propagation_speed_m_s,
        &config.options,
        config.subproblem,
        config.include_influence,
    )
}

/// Locate many sources with one sensor array, one after the other.
///
/// Element `i` of the result is [`locate_source_with`] applied to the arrival
/// times `events[i]` with the shared `sensors`, `propagation_speed_m_s` and
/// `config`, bit for bit. An event that cannot be solved has its error in its own
/// row and does not touch the others, and a fault in the shared arguments gives
/// every row the error of the single call. Without events the result is empty and
/// the shared arguments are not checked.
///
/// A panic in one event is not a row: it leaves this function.
///
/// [`locate_source_batch_parallel`] gives the same rows on several threads.
pub fn locate_source_batch_serial<T: AsRef<[f64]>>(
    sensors: &[Sensor],
    events: &[T],
    propagation_speed_m_s: f64,
    config: &SourceLocateConfig,
) -> Vec<Result<SourceSolution, SourceLocalizationError>> {
    events
        .iter()
        .map(|times| locate_source_with(sensors, times.as_ref(), propagation_speed_m_s, config))
        .collect()
}

/// Locate many sources with one sensor array on a rayon thread pool.
///
/// The rows are those of [`locate_source_batch_serial`], in the order of `events`
/// and equal to them bit for bit, whatever the number of threads. The call uses the
/// rayon pool it is made from, or the global pool when made from outside one.
///
/// Without the `parallel` feature the events are solved in order on the calling
/// thread.
pub fn locate_source_batch_parallel<T: AsRef<[f64]> + Sync>(
    sensors: &[Sensor],
    events: &[T],
    propagation_speed_m_s: f64,
    config: &SourceLocateConfig,
) -> Vec<Result<SourceSolution, SourceLocalizationError>> {
    #[cfg(feature = "parallel")]
    use rayon::prelude::*;
    #[cfg(feature = "parallel")]
    let events = events.par_iter();
    #[cfg(not(feature = "parallel"))]
    let events = events.iter();
    events
        .map(|times| locate_source_with(sensors, times.as_ref(), propagation_speed_m_s, config))
        .collect()
}

/// Compute the closed-form spherical-intersection seed used by [`locate_source`].
///
/// The seed uses the call-level propagation speed in the closed-form equations.
/// Per-sensor speed overrides are applied by the iterative residual model. The
/// TDOA branch is the spherical-intersection method of H. C. Schau and A. Z.
/// Robinson, *IEEE Transactions on Acoustics, Speech, and Signal Processing*
/// 35(8), 1987: position is affine in the unknown reference range, followed by
/// a quadratic in that range. Both modes form the linear system and score
/// candidate roots relative to the exact sensor bounding-box midpoint.
/// The reported residual RMS is evaluated at the returned position.
/// The ToA branch uses the same linearization in the emission-distance unknown
/// `propagation_speed_m_s * origin_time_s` and always uses sensor `0` as its
/// algebraic reference; any sensor is mathematically valid for that
/// linearization.
///
/// # Errors
///
/// Returns [`SourceLocalizationError::InvalidInput`] for malformed, non-finite,
/// or inconsistent inputs; [`SourceLocalizationError::TooFewSensors`] when the
/// selected dimension has fewer than `dimension + 1` sensors; or
/// [`SourceLocalizationError::InitializerSingular`] when the linear system or
/// quadratic is degenerate or has no admissible root.
pub fn closed_form_initial_guess(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    mode: SourceSolveMode,
) -> Result<SourceInitialGuess, SourceLocalizationError> {
    let options = SourceLocateOptions {
        mode,
        ..SourceLocateOptions::default()
    };
    let resolved =
        resolve_locate_inputs(sensors, arrival_times_s, propagation_speed_m_s, &options)?;
    closed_form_initial_guess_resolved(sensors, arrival_times_s, propagation_speed_m_s, &resolved)
}

/// Deprecated name for [`closed_form_initial_guess`].
///
/// The implemented initializer is the Schau-Robinson spherical-intersection
/// linearization, not the two-stage Chan-Ho weighted least-squares method.
///
/// # Errors
///
/// Returns the same [`SourceLocalizationError`] variants as
/// [`closed_form_initial_guess`].
#[deprecated(
    since = "1.1.0",
    note = "use closed_form_initial_guess; this is Schau-Robinson spherical intersection, not Chan-Ho"
)]
pub fn chan_ho_initial_guess(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    mode: SourceSolveMode,
) -> Result<SourceInitialGuess, SourceLocalizationError> {
    closed_form_initial_guess(sensors, arrival_times_s, propagation_speed_m_s, mode)
}

/// Compute timing DOP for a proposed source location.
///
/// The returned position DOP values multiply timing sigma in seconds to produce
/// metres. The local Cartesian axes are used for the horizontal and vertical
/// split.
///
/// The `m`-by-`n` ToA design must have `n` singular values strictly greater
/// than `max(m, n) * f64::EPSILON * s_max` after scaling each nonzero column
/// to unit norm. Here `s_max` is the largest singular value of the scaled design.
///
/// # Errors
///
/// Returns [`SourceLocalizationError::InvalidInput`] for malformed, non-finite,
/// inconsistent inputs, including a source coincident with a sensor. Returns
/// [`SourceLocalizationError::Geometry`] when the shared DOP machinery finds
/// too few sensors or a singular timing design.
pub fn source_dop(
    sensors: &[Sensor],
    source_position_m: &[f64],
    propagation_speed_m_s: f64,
) -> Result<Dop, SourceLocalizationError> {
    let resolved = resolve_geometry_inputs(sensors, source_position_m, propagation_speed_m_s)?;
    let design = TimingDesign::new(sensors, source_position_m, &resolved)?;
    let weights = vec![1.0; sensors.len()];
    timing_dop(&design, &weights).map_err(SourceLocalizationError::Geometry)
}

fn timing_dop(design: &TimingDesign<'_>, weights: &[f64]) -> Result<Dop, DopError> {
    let dimension = design.dimension;
    if design.rows.len() <= dimension {
        return Err(DopError::TooFewSatellites);
    }
    if design.rank() != Some(dimension + 1) {
        return Err(DopError::Singular);
    }
    if design.finite {
        match dop::dop_from_design_rows(&design.rows, weights, dimension, identity_rotation()) {
            Err(DopError::Singular) => (),
            result => return result,
        }
    }
    // Unit timing weights. If the normal matrix or its inverse overflows,
    // distinguish that case from exact dependence and take the roots before
    // converting the variances to binary64.
    let q = design.exact_cofactor().ok_or(DopError::Singular)?;
    let horizontal = &q[(0, 0)] + &q[(1, 1)];
    let vertical = if dimension == 3 {
        q[(2, 2)].clone()
    } else {
        BigRational::zero()
    };
    let position = &horizontal + &vertical;
    let time = &q[(dimension, dimension)];
    Ok(Dop {
        gdop: variance_root(&(&position + time))?,
        pdop: variance_root(&position)?,
        hdop: variance_root(&horizontal)?,
        vdop: variance_root(&vertical)?,
        tdop: variance_root(time)?,
        system_tdops: Vec::new(),
    })
}

fn variance_root(value: &BigRational) -> Result<f64, DopError> {
    scaled_variance_root(value, 0)
        .filter(|root| root.is_finite())
        .ok_or(DopError::Singular)
}

fn scaled_variance_root(value: &BigRational, exponent: i32) -> Option<f64> {
    // Divide by a power of four so the root's argument is in [1/2, 4)
    // for any positive variance, then restore the power of two.
    let e = (value.numer().bits() as i32 - value.denom().bits() as i32).div_euclid(2);
    let scaled = BigRational::new_raw(
        value.numer() << (2 * (-e).max(0)) as usize,
        value.denom() << (2 * e.max(0)) as usize,
    );
    Some(libm::scalbn(scaled.to_f64()?.sqrt(), e + exponent))
}

/// Compute a timing CRLB for a proposed source location.
///
/// The covariance is `(H^T H)^-1 * timing_sigma_s^2`, where each row is the ToA
/// timing derivative at `source_position_m`.
///
/// The `m`-by-`n` design must have `n` singular values strictly greater than
/// `max(m, n) * f64::EPSILON * s_max` after scaling each nonzero column to unit
/// norm. Here `s_max` is the largest singular value of the scaled design.
///
/// # Errors
///
/// Returns [`SourceLocalizationError::InvalidInput`] for malformed, non-finite,
/// non-positive, or inconsistent inputs. Returns
/// [`SourceLocalizationError::Geometry`] when the shared DOP machinery finds
/// too few sensors or a singular timing design. A source coincident with a
/// sensor is [`SourceLocalizationError::InvalidInput`].
pub fn source_crlb(
    sensors: &[Sensor],
    source_position_m: &[f64],
    propagation_speed_m_s: f64,
    timing_sigma_s: f64,
) -> Result<SourceCrlb, SourceLocalizationError> {
    validate_positive("timing_sigma_s", timing_sigma_s)?;
    let resolved = resolve_geometry_inputs(sensors, source_position_m, propagation_speed_m_s)?;
    let design = TimingDesign::new(sensors, source_position_m, &resolved)?;
    let weights = vec![1.0; sensors.len()];
    let rotation = identity_rotation();
    let dop = timing_dop(&design, &weights)?;
    let cofactor = if design.finite {
        match dop::geometry_cofactor_from_design_rows(
            &design.rows,
            &weights,
            resolved.dimension,
            rotation,
        ) {
            Ok(q) => Some(q.state),
            Err(DopError::Singular) => None,
            Err(error) => return Err(error.into()),
        }
    } else {
        None
    };
    let state = scale_cofactor(cofactor, timing_sigma_s, || design.exact_cofactor())
        .ok_or(DopError::Singular)?;
    let covariance = covariance_from_state(state, resolved.dimension, timing_sigma_s, true);
    Ok(SourceCrlb { dop, covariance })
}

#[derive(Debug, Clone)]
struct ResolvedInputs {
    dimension: usize,
    speeds_m_s: Vec<f64>,
    mode: SourceSolveMode,
}

#[derive(Debug, Clone)]
struct ResolvedGeometry {
    dimension: usize,
    speeds_m_s: Vec<f64>,
}

#[derive(Debug)]
struct SourceProblem<'a> {
    sensors: &'a [Sensor],
    arrival_times_s: &'a [f64],
    speeds_m_s: &'a [f64],
    dimension: usize,
    mode: SourceSolveMode,
}

impl SourceProblem<'_> {
    fn residual_records(&self, residuals: &[f64]) -> Vec<SourceResidual> {
        match self.mode {
            SourceSolveMode::Toa => residuals
                .iter()
                .enumerate()
                .map(|(sensor_index, &residual_s)| SourceResidual {
                    sensor_index,
                    reference_sensor_index: None,
                    residual_s,
                })
                .collect(),
            SourceSolveMode::Tdoa { reference_sensor } => {
                let mut out = Vec::with_capacity(residuals.len());
                let mut row = 0;
                for sensor_index in 0..self.sensors.len() {
                    if sensor_index == reference_sensor {
                        continue;
                    }
                    out.push(SourceResidual {
                        sensor_index,
                        reference_sensor_index: Some(reference_sensor),
                        residual_s: residuals[row],
                    });
                    row += 1;
                }
                out
            }
        }
    }

    fn remove_tdoa_derivative_residue(&self, position: &[f64], rows: &mut [f64]) {
        let SourceSolveMode::Tdoa { reference_sensor } = self.mode else {
            return;
        };
        let reference = &self.sensors[reference_sensor].position_m;
        let reference_speed = self.speeds_m_s[reference_sensor];
        let mut reference_derivatives = [0.0; 3];
        let reference_derivatives = &mut reference_derivatives[..self.dimension];
        fill_range_derivative(position, reference, reference_speed, reference_derivatives);
        let derivatives: Vec<_> = self
            .sensors
            .iter()
            .zip(self.speeds_m_s)
            .enumerate()
            .filter(|(i, _)| *i != reference_sensor)
            .map(|(_, (sensor, &speed))| {
                let mut derivative = [0.0; 3];
                let derivative = &mut derivative[..self.dimension];
                fill_range_derivative(position, &sensor.position_m, speed, derivative);
                let mut cancellation = [false; 3];
                let mut differences = [0.0; 3];
                for (axis, (&a, &b)) in derivative
                    .iter()
                    .zip(reference_derivatives.iter())
                    .enumerate()
                {
                    differences[axis] = a - b;
                    // Bound the error from the offset, norm, and divisions.
                    let error = 8.0 * f64::EPSILON * a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
                    cancellation[axis] = a.is_sign_negative() == b.is_sign_negative()
                        && (a != 0.0 || b != 0.0)
                        && error.is_finite()
                        && differences[axis].abs() <= error;
                }
                let exact = cancellation
                    .contains(&true)
                    .then(|| signed_squared_derivatives(position, &sensor.position_m, speed));
                (differences, cancellation, exact)
            })
            .collect();
        if derivatives.iter().all(|(_, _, exact)| exact.is_none()) {
            return;
        }
        let exact_reference = signed_squared_derivatives(position, reference, reference_speed);
        // Equal signed squares identify equal derivatives on any pair of
        // paths, including paths that both differ from the reference.
        let mut shared_differences = vec![BTreeMap::new(); self.dimension];
        for (differences, cancellation, exact) in &derivatives {
            let Some(exact) = exact else { continue };
            for axis in (0..self.dimension).filter(|&axis| cancellation[axis]) {
                let difference = differences[axis];
                let squared = &exact[axis];
                let reference_squared = &exact_reference[axis];
                let (first, corrected) = shared_differences[axis]
                    .entry(squared)
                    .or_insert((difference, None));
                if squared == reference_squared {
                    *corrected = Some(0.0);
                } else if corrected.is_none() && *first != difference {
                    // For same-sign derivatives, divide the difference of
                    // signed squares by the sum of the magnitudes.
                    let b = reference_derivatives[axis];
                    let a = b + difference;
                    let sum = BigRational::from_float(a.abs()).unwrap()
                        + BigRational::from_float(b.abs()).unwrap();
                    *corrected = ((squared - reference_squared) / sum).to_f64();
                }
            }
        }
        for ((differences, cancellation, exact), row) in derivatives
            .iter()
            .zip(rows.chunks_exact_mut(self.dimension))
        {
            let Some(exact) = exact else { continue };
            // Recover the loss multiplier from the largest raw difference.
            let Some(anchor) = (0..self.dimension)
                .filter(|&axis| differences[axis] != 0.0)
                .max_by(|&i, &j| differences[i].abs().total_cmp(&differences[j].abs()))
            else {
                continue;
            };
            let scale = row[anchor] / differences[anchor];
            for axis in (0..self.dimension).filter(|&axis| cancellation[axis]) {
                if let Some(corrected) = shared_differences[axis][&exact[axis]].1 {
                    row[axis] = corrected * scale;
                }
            }
        }
    }
}

impl ResidualModel for SourceProblem<'_> {
    fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
        out.clear();
        match self.mode {
            SourceSolveMode::Toa => {
                let origin_time_s = x[self.dimension];
                for (i, sensor) in self.sensors.iter().enumerate() {
                    let range_m = distance(&x[..self.dimension], &sensor.position_m);
                    out.push(
                        origin_time_s + range_m / self.speeds_m_s[i] - self.arrival_times_s[i],
                    );
                }
            }
            SourceSolveMode::Tdoa { reference_sensor } => {
                let ref_range_m = distance(
                    &x[..self.dimension],
                    &self.sensors[reference_sensor].position_m,
                );
                let ref_time_s = ref_range_m / self.speeds_m_s[reference_sensor];
                for (i, sensor) in self.sensors.iter().enumerate() {
                    if i == reference_sensor {
                        continue;
                    }
                    let range_m = distance(&x[..self.dimension], &sensor.position_m);
                    let predicted_s = range_m / self.speeds_m_s[i] - ref_time_s;
                    let observed_s =
                        self.arrival_times_s[i] - self.arrival_times_s[reference_sensor];
                    out.push(predicted_s - observed_s);
                }
            }
        }
    }

    fn jacobian_layout(&self) -> JacobianLayout {
        JacobianLayout::RowMajor
    }

    fn jacobian(&self, x: &[f64], _f0: &[f64], out: &mut Vec<f64>) {
        out.clear();
        match self.mode {
            SourceSolveMode::Toa => {
                let n = self.dimension + 1;
                out.resize(self.sensors.len() * n, 0.0);
                for (row, sensor) in self.sensors.iter().enumerate() {
                    fill_range_derivative(
                        &x[..self.dimension],
                        &sensor.position_m,
                        self.speeds_m_s[row],
                        &mut out[row * n..row * n + self.dimension],
                    );
                    out[row * n + self.dimension] = 1.0;
                }
            }
            SourceSolveMode::Tdoa { reference_sensor } => {
                let n = self.dimension;
                out.resize((self.sensors.len() - 1) * n, 0.0);
                let mut ref_derivative = vec![0.0; self.dimension];
                fill_range_derivative(
                    &x[..self.dimension],
                    &self.sensors[reference_sensor].position_m,
                    self.speeds_m_s[reference_sensor],
                    &mut ref_derivative,
                );
                let mut row = 0;
                for (i, sensor) in self.sensors.iter().enumerate() {
                    if i == reference_sensor {
                        continue;
                    }
                    let start = row * n;
                    fill_range_derivative(
                        &x[..self.dimension],
                        &sensor.position_m,
                        self.speeds_m_s[i],
                        &mut out[start..start + n],
                    );
                    for axis in 0..n {
                        out[start + axis] -= ref_derivative[axis];
                    }
                    row += 1;
                }
            }
        }
    }
}

fn locate_source_inner(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    options: &SourceLocateOptions,
    subproblem: TrustRegionSubproblem,
    include_influence: bool,
) -> Result<SourceSolution, SourceLocalizationError> {
    let resolved = resolve_locate_inputs(sensors, arrival_times_s, propagation_speed_m_s, options)?;
    let initial_guess = closed_form_initial_guess_resolved(
        sensors,
        arrival_times_s,
        propagation_speed_m_s,
        &resolved,
    )?;
    let mut x0 = initial_guess.position_m.clone();
    if matches!(resolved.mode, SourceSolveMode::Toa) {
        let origin_time_s = initial_guess
            .origin_time_s
            .ok_or(SourceLocalizationError::InitializerSingular)?;
        x0.push(origin_time_s);
    }

    let problem = SourceProblem {
        sensors,
        arrival_times_s,
        speeds_m_s: &resolved.speeds_m_s,
        dimension: resolved.dimension,
        mode: resolved.mode,
    };
    let result = solve_model_with_host_and_options(
        &problem,
        &x0,
        &NetlibNumerics::without_contraction(),
        &solver_options(options).with_subproblem(subproblem),
    )
    .map_err(|error| match error.out_of_range() {
        // Residuals above about 1e154 s are finite, but their squares are not.
        Some(OutOfRange::InitialCost) => invalid_input("cost", "must be finite"),
        _ => error.into(),
    })?;
    if !result.success() {
        return Err(SourceLocalizationError::DidNotConverge {
            status: result.status,
        });
    }

    let mut solution = build_solution(
        &problem,
        &resolved,
        &initial_guess,
        result,
        options.timing_sigma_s,
        options.loss,
        options.f_scale_s,
    )?;
    if include_influence {
        solution.per_sensor_influence = compute_influence(
            &solution,
            sensors,
            arrival_times_s,
            propagation_speed_m_s,
            options,
            subproblem,
        )?;
    }
    Ok(solution)
}

fn build_solution(
    problem: &SourceProblem<'_>,
    resolved: &ResolvedInputs,
    initial_guess: &SourceInitialGuess,
    result: TrfResult,
    timing_sigma_s: f64,
    loss: Loss,
    f_scale_s: f64,
) -> Result<SourceSolution, SourceLocalizationError> {
    let position_m = result.x[..resolved.dimension].to_vec();
    // A trial at a sensor can still move away. Only the reported point
    // must support every range derivative of the covariance design.
    for sensor in problem.sensors {
        checked_range(&position_m, &sensor.position_m)?;
    }
    let origin_time_s = match resolved.mode {
        SourceSolveMode::Toa => Some(result.x[resolved.dimension]),
        SourceSolveMode::Tdoa { .. } => Some(estimate_origin_time_for_loss_s(
            problem.sensors,
            problem.arrival_times_s,
            problem.speeds_m_s,
            &position_m,
            loss,
            f_scale_s,
        )),
    };
    if origin_time_s.is_some_and(|t| !t.is_finite()) {
        return Err(invalid_input("origin_time_s", "must be finite"));
    }
    validate::finite(result.cost, "cost").map_err(non_finite)?;
    validate::finite(result.optimality, "optimality").map_err(non_finite)?;
    let residuals = problem.residual_records(&result.fun);
    let parameter_count = result.x.len();
    let residual_count = result.fun.len();
    let mut rank_rows = result.jac.clone();
    problem.remove_tdoa_derivative_residue(&position_m, &mut rank_rows);
    let rank = timing_design_rank(rank_rows, residual_count, parameter_count)
        .filter(|&rank| rank == parameter_count)
        .ok_or(DopError::Singular)?;
    let jacobian = jacobian_svd_diagnostics(
        &result.jac,
        residual_count,
        parameter_count,
        timing_sigma_s,
        rank,
    )
    .ok_or(DopError::Singular)?;
    validate::finite(jacobian.condition_number, "condition_number").map_err(non_finite)?;
    validate::finite(jacobian.gdop, "gdop").map_err(non_finite)?;
    let geometry_quality =
        source_geometry_quality_from_svd(&jacobian, residual_count, parameter_count);
    let covariance = covariance_from_state(
        jacobian.state,
        resolved.dimension,
        timing_sigma_s,
        parameter_count == resolved.dimension + 1,
    );
    Ok(SourceSolution {
        position_m,
        origin_time_s,
        covariance: Some(covariance),
        residuals,
        per_sensor_influence: Vec::new(),
        geometry_quality,
        initial_guess: initial_guess.clone(),
        status: result.status,
        nfev: result.nfev,
        njev: result.njev,
        cost: result.cost,
        optimality: result.optimality,
    })
}

#[cfg(test)]
fn source_geometry_quality_from_jacobian(
    jac: &[f64],
    m: usize,
    n: usize,
) -> Result<GeometryQuality, SourceLocalizationError> {
    let rank = timing_design_rank(jac.to_vec(), m, n).ok_or(DopError::Singular)?;
    let diagnostics = jacobian_svd_diagnostics(jac, m, n, 1.0, rank).ok_or(DopError::Singular)?;
    Ok(source_geometry_quality_from_svd(&diagnostics, m, n))
}

fn source_geometry_quality_from_svd(
    diagnostics: &JacobianSvdDiagnostics,
    m: usize,
    n: usize,
) -> GeometryQuality {
    classify(
        diagnostics.rank,
        n,
        m as i32 - n as i32,
        diagnostics.condition_number,
        diagnostics.gdop,
        false,
        GeometryQualityThresholds::default(),
    )
}

fn closed_form_initial_guess_resolved(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    resolved: &ResolvedInputs,
) -> Result<SourceInitialGuess, SourceLocalizationError> {
    // A column of ones makes affine rank a property of the original sensor
    // coordinates. Forming baselines in binary64 can mask exact dependence.
    let rows: Vec<_> = sensors
        .iter()
        .map(|sensor| {
            let mut row = sensor.position_m.clone();
            row.push(1.0);
            row
        })
        .collect();
    if !crate::dop::design_rows_have_full_rank(&rows, &vec![1.0; sensors.len()]) {
        return Err(SourceLocalizationError::InitializerSingular);
    }

    match resolved.mode {
        SourceSolveMode::Toa => {
            closed_form_toa_initial_guess(sensors, arrival_times_s, propagation_speed_m_s, resolved)
        }
        SourceSolveMode::Tdoa { reference_sensor } => closed_form_tdoa_initial_guess(
            sensors,
            arrival_times_s,
            propagation_speed_m_s,
            resolved,
            reference_sensor,
        ),
    }
}

enum SeedOrigin {
    Binary64(f64),
    /// The exact midpoint of two coordinates, which need not be a binary64 number.
    Between(f64, f64),
}

/// `position + (a + b) / 2` with one rounding, to nearest and ties to even.
fn add_midpoint(position: f64, a: f64, b: f64) -> f64 {
    add_midpoint_i128(position, a, b).unwrap_or_else(|| {
        let [position, a, b] = [position, a, b].map(|x| BigRational::from_float(x).unwrap());
        (position + (a + b) / BigRational::from_integer(2.into()))
            .to_f64()
            .unwrap()
    })
}

/// [`add_midpoint`] where the sum fits in 128 bits and the result is far from
/// the limits of binary64.
fn add_midpoint_i128(position: f64, a: f64, b: f64) -> Option<f64> {
    let terms = [
        binary64_integer(position)?,
        binary64_integer(a)?,
        binary64_integer(b)?,
    ];
    let shifts = || terms.iter().filter(|term| term.0 != 0).map(|term| term.1);
    let (low, high) = (shifts().min()?, shifts().max()?);
    if !(64..=1900).contains(&low) || high - low > 70 {
        return None;
    }
    let term = |i: usize| {
        let (significand, shift) = terms[i];
        i128::from(significand) << shift.saturating_sub(low)
    };
    let twice = 2 * term(0) + term(1) + term(2);
    Some(libm::scalbn(
        twice as f64,
        low as i32 - BINARY64_SHIFT as i32 - 1,
    ))
}

impl SeedOrigin {
    fn midpoint(min: f64, max: f64) -> Self {
        let half_min = min * 0.5;
        let half_max = max * 0.5;
        let (midpoint, error) = two_sum(half_min, half_max);
        if error == 0.0 && half_min * 2.0 == min && half_max * 2.0 == max {
            return Self::Binary64(midpoint);
        }
        // A midpoint between adjacent coordinates must still give the
        // same offsets when the sensors are translated exactly.
        Self::Between(min, max)
    }

    fn subtract_from(&self, position: f64) -> f64 {
        match self {
            Self::Binary64(midpoint) => position - midpoint,
            Self::Between(min, max) => add_midpoint(position, -min, -max),
        }
    }

    fn add_to(&self, position: f64) -> f64 {
        match self {
            Self::Binary64(midpoint) => position + midpoint,
            Self::Between(min, max) if position.is_finite() => add_midpoint(position, *min, *max),
            Self::Between(..) => position,
        }
    }
}

struct SeedCoordinates {
    origin: Vec<SeedOrigin>,
    positions: Vec<Vec<f64>>,
    exponent: i32,
    baseline: f64,
}

impl SeedCoordinates {
    fn new(sensors: &[Sensor], reference: usize) -> Self {
        let ref_pos = &sensors[reference].position_m;
        let origin: Vec<_> = (0..ref_pos.len())
            .map(|axis| {
                let (min, max) =
                    sensors
                        .iter()
                        .fold((ref_pos[axis], ref_pos[axis]), |(lo, hi), sensor| {
                            let x = sensor.position_m[axis];
                            (lo.min(x), hi.max(x))
                        });
                SeedOrigin::midpoint(min, max)
            })
            .collect();
        let baseline = sensors
            .iter()
            .map(|sensor| distance(&sensor.position_m, ref_pos))
            .fold(0.0, f64::max);
        let exponent = if baseline.is_finite() && baseline > 0.0 {
            let e = libm::ilogb(baseline);
            // Keep the baseline, its square, and the normal-equation
            // products of a baseline and a square away from the limits.
            if !(-250..=250).contains(&e) {
                e
            } else {
                0
            }
        } else if !baseline.is_finite() {
            // Sensors span opposite signs past half of binary64 range; derive
            // the scale from the finite offsets to the bounding-box midpoint.
            let half_span = sensors
                .iter()
                .flat_map(|sensor| {
                    sensor
                        .position_m
                        .iter()
                        .zip(&origin)
                        .map(|(&x, midpoint)| midpoint.subtract_from(x).abs())
                })
                .fold(0.0, f64::max);
            if half_span.is_finite() && half_span > 0.0 {
                libm::ilogb(half_span)
            } else {
                0
            }
        } else {
            0
        };
        let positions = sensors
            .iter()
            .map(|sensor| {
                sensor
                    .position_m
                    .iter()
                    .zip(&origin)
                    .map(|(&x, midpoint)| libm::scalbn(midpoint.subtract_from(x), -exponent))
                    .collect()
            })
            .collect();
        Self {
            origin,
            positions,
            exponent,
            baseline,
        }
    }

    fn travel_times<'a>(
        &'a self,
        position: &'a [f64],
        speeds_m_s: &'a [f64],
    ) -> impl Iterator<Item = f64> + 'a {
        self.positions
            .iter()
            .zip(speeds_m_s)
            .map(move |(sensor, &speed)| {
                let d = distance(position, sensor);
                let range = libm::scalbn(d, self.exponent);
                if range.is_finite() {
                    range / speed
                } else {
                    d / libm::scalbn(speed, -self.exponent)
                }
            })
    }

    fn scale(&self, value: f64) -> f64 {
        libm::scalbn(value, -self.exponent)
    }

    fn scaled_range(&self, speed_m_s: f64, dt_s: f64) -> f64 {
        let range = speed_m_s * dt_s;
        if range.is_finite() {
            self.scale(range)
        } else {
            self.scale(speed_m_s) * dt_s
        }
    }

    fn linear_row(&self, sensors: &[Sensor], index: usize, reference: usize) -> (Vec<f64>, f64) {
        // Form baselines before subtracting the midpoint so two nearby
        // sensors retain their separation even far from that midpoint.
        // Fall back to the pre-scaled midpoint offsets when raw subtraction overflows.
        let row: Vec<_> = sensors[index]
            .position_m
            .iter()
            .zip(&sensors[reference].position_m)
            .enumerate()
            .map(|(axis, (&s, &r))| {
                let diff = s - r;
                if diff.is_finite() {
                    self.scale(diff)
                } else {
                    self.positions[index][axis] - self.positions[reference][axis]
                }
            })
            .collect();
        // Difference of squared norms, factored per axis to retain
        // transverse terms when one baseline component dominates.
        let delta_norm = row
            .iter()
            .zip(self.positions[index].iter().zip(&self.positions[reference]))
            .map(|(delta, (s, r))| delta * (s + r))
            .sum();
        (row, delta_norm)
    }

    fn restore(&self, position: &mut [f64]) {
        for (x, midpoint) in position.iter_mut().zip(&self.origin) {
            *x = midpoint.add_to(libm::scalbn(*x, self.exponent));
        }
    }
}

#[derive(Clone, Copy)]
enum SeedCost {
    Sse(f64),
    Scaled { exponent: i32, sse: f64 },
}

impl SeedCost {
    fn from_residuals(residuals: &[f64]) -> Option<Self> {
        if residuals.is_empty() || residuals.iter().any(|r| !r.is_finite()) {
            return None;
        }
        let count = residuals.len() as f64;
        let sse: f64 = residuals.iter().map(|v| v * v).sum();
        let mean = sse / count;
        if mean.is_normal() || (mean == 0.0 && residuals.iter().all(|&v| v == 0.0)) {
            return Some(Self::Sse(sse));
        }
        let max_abs = residuals.iter().fold(0.0_f64, |acc, &r| acc.max(r.abs()));
        let (_, exponent) = libm::frexp(max_abs);
        let scaled_sse: f64 = residuals
            .iter()
            .map(|&r| {
                let s = libm::scalbn(r, -exponent);
                s * s
            })
            .sum();
        scaled_sse.is_finite().then_some(Self::Scaled {
            exponent,
            sse: scaled_sse,
        })
    }

    fn normalized_log_order(self) -> Option<(i64, f64)> {
        match self {
            Self::Sse(sse) => {
                if sse == 0.0 {
                    None
                } else {
                    let (mantissa, exp) = libm::frexp(sse);
                    Some((i64::from(exp), mantissa))
                }
            }
            Self::Scaled { exponent, sse } => {
                let (mantissa, exp) = libm::frexp(sse);
                Some((i64::from(exp) + 2 * i64::from(exponent), mantissa))
            }
        }
    }

    fn is_better_than(self, best: Option<Self>) -> bool {
        let Some(best) = best else {
            return true;
        };
        match (self, best) {
            (Self::Sse(a), Self::Sse(b)) => a < b,
            _ => self.normalized_log_order() < best.normalized_log_order(),
        }
    }

    fn rms(self, count: f64) -> f64 {
        match self {
            Self::Sse(sse) => (sse / count).sqrt(),
            Self::Scaled { exponent, sse } => libm::scalbn((sse / count).sqrt(), exponent),
        }
    }
}

fn closed_form_toa_initial_guess(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    resolved: &ResolvedInputs,
) -> Result<SourceInitialGuess, SourceLocalizationError> {
    let d = resolved.dimension;
    let coordinates = SeedCoordinates::new(sensors, 0);
    let ref_pos = &coordinates.positions[0];
    // When squaring the epoch distance can bury a baseline squared in
    // the discriminant, measure emission distance from the first arrival.
    let epoch = {
        let d0 = propagation_speed_m_s * arrival_times_s[0];
        let use_first = if d0.is_finite() && coordinates.baseline.is_finite() {
            d0.abs() * QUADRATIC_REL_EPS.sqrt() >= coordinates.baseline
        } else {
            let scaled_d0 = coordinates.scaled_range(propagation_speed_m_s, arrival_times_s[0]);
            let scaled_baseline = coordinates
                .positions
                .iter()
                .map(|p| distance(p, ref_pos))
                .fold(0.0, f64::max);
            !scaled_d0.is_finite() || scaled_d0.abs() * QUADRATIC_REL_EPS.sqrt() >= scaled_baseline
        };
        if use_first {
            arrival_times_s[0]
        } else {
            0.0
        }
    };
    let z0 = coordinates.scaled_range(propagation_speed_m_s, arrival_times_s[0] - epoch);
    let mut a = Vec::with_capacity(sensors.len() - 1);
    let mut b = Vec::with_capacity(sensors.len() - 1);
    let mut h = Vec::with_capacity(sensors.len() - 1);
    for (i, &arrival) in arrival_times_s.iter().enumerate().skip(1) {
        let (row, delta_norm) = coordinates.linear_row(sensors, i, 0);
        let zi = coordinates.scaled_range(propagation_speed_m_s, arrival - epoch);
        let delta_z = zi - z0;
        a.push(row);
        b.push(0.5 * (delta_norm - (zi * zi - z0 * z0)));
        h.push(delta_z);
    }
    let [p0, p1] = least_squares(&a, [&b, &h])?;
    let q: Vec<f64> = p0.iter().zip(ref_pos.iter()).map(|(p, r)| p - r).collect();
    let roots = quadratic_roots(
        dot(&p1, &p1) - 1.0,
        2.0 * dot(&q, &p1) + 2.0 * z0,
        dot(&q, &q) - z0 * z0,
    )?;

    let mut best: Option<SourceInitialGuess> = None;
    let mut best_cost: Option<SeedCost> = None;
    let count = sensors.len() as f64;
    for tau_m in roots {
        let mut position_m: Vec<f64> = (0..d).map(|axis| p0[axis] + p1[axis] * tau_m).collect();
        // Emission may precede the time base of the linearization.
        // Let the ToA SSE select the physically consistent root.
        if !tau_m.is_finite() || position_m.iter().any(|value| !value.is_finite()) {
            continue;
        }
        let tau_scaled = libm::scalbn(tau_m, coordinates.exponent);
        let origin_time_s = if tau_scaled.is_finite() {
            epoch + tau_scaled / propagation_speed_m_s
        } else {
            epoch + tau_m / libm::scalbn(propagation_speed_m_s, -coordinates.exponent)
        };
        if !origin_time_s.is_finite() {
            continue;
        }
        let residuals: Vec<f64> = coordinates
            .travel_times(&position_m, &resolved.speeds_m_s)
            .zip(arrival_times_s)
            .map(|(travel, &arrival)| toa_residual_from_travel(origin_time_s, travel, arrival))
            .collect();
        let Some(cost) = SeedCost::from_residuals(&residuals) else {
            continue;
        };
        if cost.is_better_than(best_cost) {
            coordinates.restore(&mut position_m);
            if position_m.iter().any(|value| !value.is_finite()) {
                continue;
            }
            let reported_residuals = toa_residuals(
                sensors,
                arrival_times_s,
                &resolved.speeds_m_s,
                &position_m,
                origin_time_s,
            );
            let Some(reported_cost) = SeedCost::from_residuals(&reported_residuals) else {
                continue;
            };
            let rms = reported_cost.rms(count);
            if !rms.is_finite() {
                continue;
            }
            best_cost = Some(cost);
            best = Some(SourceInitialGuess {
                position_m,
                origin_time_s: Some(origin_time_s),
                residual_rms_s: rms,
            });
        }
    }
    best.ok_or(SourceLocalizationError::InitializerSingular)
}

fn closed_form_tdoa_initial_guess(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    resolved: &ResolvedInputs,
    reference_sensor: usize,
) -> Result<SourceInitialGuess, SourceLocalizationError> {
    let d = resolved.dimension;
    let coordinates = SeedCoordinates::new(sensors, reference_sensor);
    let ref_pos = &coordinates.positions[reference_sensor];
    let mut a = Vec::with_capacity(sensors.len() - 1);
    let mut b = Vec::with_capacity(sensors.len() - 1);
    let mut h = Vec::with_capacity(sensors.len() - 1);
    for (i, &arrival) in arrival_times_s.iter().enumerate() {
        if i == reference_sensor {
            continue;
        }
        let (row, delta_norm) = coordinates.linear_row(sensors, i, reference_sensor);
        let delta_range_m = coordinates.scaled_range(
            propagation_speed_m_s,
            arrival - arrival_times_s[reference_sensor],
        );
        a.push(row);
        b.push(0.5 * (delta_norm - delta_range_m * delta_range_m));
        h.push(-delta_range_m);
    }
    let [p0, p1] = least_squares(&a, [&b, &h])?;
    let q: Vec<f64> = p0.iter().zip(ref_pos.iter()).map(|(p, r)| p - r).collect();
    let roots = quadratic_roots(dot(&p1, &p1) - 1.0, 2.0 * dot(&q, &p1), dot(&q, &q))?;

    let mut best: Option<SourceInitialGuess> = None;
    let mut best_cost: Option<SeedCost> = None;
    let tdoa_count = (sensors.len() - 1) as f64;
    for rho_m in roots {
        if rho_m < 0.0 {
            continue;
        }
        let mut position_m: Vec<f64> = (0..d).map(|axis| p0[axis] + p1[axis] * rho_m).collect();
        let travel_times_s: Vec<_> = coordinates
            .travel_times(&position_m, &resolved.speeds_m_s)
            .collect();
        let residuals = tdoa_seed_residuals(&travel_times_s, arrival_times_s, reference_sensor);
        let Some(cost) = SeedCost::from_residuals(&residuals) else {
            continue;
        };
        if cost.is_better_than(best_cost) {
            coordinates.restore(&mut position_m);
            if position_m.iter().any(|value| !value.is_finite()) {
                continue;
            }
            let travel_times_s: Vec<_> = sensors
                .iter()
                .zip(&resolved.speeds_m_s)
                .map(|(sensor, &speed)| travel_time_s(&position_m, &sensor.position_m, speed))
                .collect();
            let origin_time_s = timing_mean(
                sensors.len(),
                |i| arrival_times_s[i] - travel_times_s[i],
                sensors.len() as f64,
            );
            let reported_residuals =
                tdoa_seed_residuals(&travel_times_s, arrival_times_s, reference_sensor);
            let Some(reported_cost) = SeedCost::from_residuals(&reported_residuals) else {
                continue;
            };
            let residual_rms_s = reported_cost.rms(tdoa_count);
            if !origin_time_s.is_finite() || !residual_rms_s.is_finite() {
                continue;
            }
            best_cost = Some(cost);
            best = Some(SourceInitialGuess {
                position_m,
                origin_time_s: Some(origin_time_s),
                residual_rms_s,
            });
        }
    }
    best.ok_or(SourceLocalizationError::InitializerSingular)
}

fn compute_influence(
    solution: &SourceSolution,
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    options: &SourceLocateOptions,
    subproblem: TrustRegionSubproblem,
) -> Result<Vec<SourceSensorInfluence>, SourceLocalizationError> {
    let speeds = sensor_speeds(sensors, propagation_speed_m_s)?;
    let origin_time_s = solution.origin_time_s.unwrap_or_else(|| {
        estimate_origin_time_for_loss_s(
            sensors,
            arrival_times_s,
            &speeds,
            &solution.position_m,
            options.loss,
            options.f_scale_s,
        )
    });
    let full_residuals = toa_residuals(
        sensors,
        arrival_times_s,
        &speeds,
        &solution.position_m,
        origin_time_s,
    );

    (0..sensors.len())
        .map(|sensor_index| {
            let loo = leave_one_out_solution(
                sensors,
                arrival_times_s,
                propagation_speed_m_s,
                options,
                subproblem,
                sensor_index,
            );
            let (leave_one_out_residual_s, position_delta_m, origin_time_delta_s) =
                if let Some((loo_solution, loo_origin)) =
                    loo.and_then(|solution| solution.origin_time_s.map(|time| (solution, time)))
                {
                    let held_out_residual = single_toa_residual(
                        &sensors[sensor_index],
                        arrival_times_s[sensor_index],
                        speeds[sensor_index],
                        &loo_solution.position_m,
                        loo_origin,
                    );
                    (
                        Some(held_out_residual),
                        Some(distance(&solution.position_m, &loo_solution.position_m)),
                        Some((origin_time_s - loo_origin).abs()),
                    )
                } else {
                    (None, None, None)
                };
            let loss_weight = loss_weight(
                options.loss,
                options.f_scale_s,
                full_residuals[sensor_index],
            );
            let score = influence_score(
                full_residuals[sensor_index],
                leave_one_out_residual_s,
                options.timing_sigma_s,
            );
            validate::finite(score, "influence.score").map_err(non_finite)?;
            validate::finite(full_residuals[sensor_index], "influence.residual_s")
                .map_err(non_finite)?;
            for value in [
                leave_one_out_residual_s,
                position_delta_m,
                origin_time_delta_s,
            ]
            .into_iter()
            .flatten()
            {
                validate::finite(value, "influence").map_err(non_finite)?;
            }
            Ok(SourceSensorInfluence {
                sensor_index,
                residual_s: full_residuals[sensor_index],
                leave_one_out_residual_s,
                position_delta_m,
                origin_time_delta_s,
                loss_weight,
                score,
            })
        })
        .collect()
}

fn leave_one_out_solution(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    options: &SourceLocateOptions,
    subproblem: TrustRegionSubproblem,
    excluded: usize,
) -> Option<SourceSolution> {
    let mut sub_sensors = Vec::with_capacity(sensors.len() - 1);
    let mut sub_arrivals = Vec::with_capacity(arrival_times_s.len() - 1);
    for (i, sensor) in sensors.iter().enumerate() {
        if i == excluded {
            continue;
        }
        sub_sensors.push(sensor.clone());
        sub_arrivals.push(arrival_times_s[i]);
    }
    let mut sub_options = options.clone();
    sub_options.mode = match options.mode {
        SourceSolveMode::Toa => SourceSolveMode::Toa,
        SourceSolveMode::Tdoa { reference_sensor } => {
            if excluded == reference_sensor {
                SourceSolveMode::Tdoa {
                    reference_sensor: 0,
                }
            } else if excluded < reference_sensor {
                SourceSolveMode::Tdoa {
                    reference_sensor: reference_sensor - 1,
                }
            } else {
                SourceSolveMode::Tdoa { reference_sensor }
            }
        }
    };
    locate_source_inner(
        &sub_sensors,
        &sub_arrivals,
        propagation_speed_m_s,
        &sub_options,
        subproblem,
        false,
    )
    .ok()
}

fn resolve_locate_inputs(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    propagation_speed_m_s: f64,
    options: &SourceLocateOptions,
) -> Result<ResolvedInputs, SourceLocalizationError> {
    if sensors.len() != arrival_times_s.len() {
        return Err(invalid_input(
            "arrival_times_s",
            "length must match sensors",
        ));
    }
    for &arrival in arrival_times_s {
        validate::finite(arrival, "arrival_times_s").map_err(non_finite)?;
    }
    validate_positive("timing_sigma_s", options.timing_sigma_s)?;
    if options.loss != Loss::Linear {
        validate_positive("f_scale_s", options.f_scale_s)?;
    }
    validate_optional_positive("ftol", options.ftol)?;
    validate_optional_positive("xtol", options.xtol)?;
    validate_optional_positive("gtol", options.gtol)?;
    if options.max_nfev == Some(0) {
        return Err(invalid_input("max_nfev", "must be positive"));
    }
    let geometry = resolve_geometry_inputs(
        sensors,
        sensors
            .first()
            .map(|sensor| sensor.position_m.as_slice())
            .unwrap_or(&[]),
        propagation_speed_m_s,
    )?;
    if let SourceSolveMode::Tdoa { reference_sensor } = options.mode {
        if reference_sensor >= sensors.len() {
            return Err(invalid_input("reference_sensor", "out of range"));
        }
    }
    let needed = geometry.dimension + 1;
    if sensors.len() < needed {
        return Err(SourceLocalizationError::TooFewSensors {
            sensors: sensors.len(),
            needed,
        });
    }
    Ok(ResolvedInputs {
        dimension: geometry.dimension,
        speeds_m_s: geometry.speeds_m_s,
        mode: options.mode,
    })
}

fn resolve_geometry_inputs(
    sensors: &[Sensor],
    source_position_m: &[f64],
    propagation_speed_m_s: f64,
) -> Result<ResolvedGeometry, SourceLocalizationError> {
    if sensors.is_empty() {
        return Err(invalid_input("sensors", "must not be empty"));
    }
    validate_positive("propagation_speed_m_s", propagation_speed_m_s)?;
    let dimension = sensors[0].position_m.len();
    if !(2..=3).contains(&dimension) {
        return Err(invalid_input("position_m", "length must be 2 or 3"));
    }
    if !source_position_m.is_empty() && source_position_m.len() != dimension {
        return Err(invalid_input(
            "source_position_m",
            "length must match sensors",
        ));
    }
    for sensor in sensors {
        if sensor.position_m.len() != dimension {
            return Err(invalid_input("position_m", "length must match sensors"));
        }
        for &value in &sensor.position_m {
            validate::finite(value, "position_m").map_err(non_finite)?;
        }
        if let Some(speed) = sensor.propagation_speed_m_s {
            validate_positive("sensor.propagation_speed_m_s", speed)?;
        }
    }
    for &value in source_position_m {
        validate::finite(value, "source_position_m").map_err(non_finite)?;
    }
    Ok(ResolvedGeometry {
        dimension,
        speeds_m_s: sensor_speeds(sensors, propagation_speed_m_s)?,
    })
}

fn sensor_speeds(
    sensors: &[Sensor],
    propagation_speed_m_s: f64,
) -> Result<Vec<f64>, SourceLocalizationError> {
    validate_positive("propagation_speed_m_s", propagation_speed_m_s)?;
    sensors
        .iter()
        .map(|sensor| {
            let speed = sensor
                .propagation_speed_m_s
                .unwrap_or(propagation_speed_m_s);
            validate_positive("sensor.propagation_speed_m_s", speed)?;
            Ok(speed)
        })
        .collect()
}

fn checked_range(position: &[f64], sensor: &[f64]) -> Result<f64, SourceLocalizationError> {
    let range = distance(position, sensor);
    if range == 0.0 {
        return Err(invalid_input(
            "source_position_m",
            "coincident with a sensor",
        ));
    }
    validate::finite(range, "range_m").map_err(non_finite)?;
    Ok(range)
}

struct TimingDesign<'a> {
    rows: Vec<Vec<f64>>,
    bearings: Vec<Vec<f64>>,
    speeds: &'a [f64],
    dimension: usize,
    finite: bool,
}

impl<'a> TimingDesign<'a> {
    fn new(
        sensors: &[Sensor],
        source_position_m: &[f64],
        resolved: &'a ResolvedGeometry,
    ) -> Result<Self, SourceLocalizationError> {
        let mut rows = Vec::with_capacity(sensors.len());
        let mut bearings = Vec::with_capacity(sensors.len());
        for (sensor, &speed) in sensors.iter().zip(&resolved.speeds_m_s) {
            let range_m = checked_range(source_position_m, &sensor.position_m)?;
            let bearing: Vec<_> = source_position_m
                .iter()
                .zip(&sensor.position_m)
                .map(|(x, s)| (x - s) / range_m)
                .collect();
            rows.push(
                bearing
                    .iter()
                    .map(|v| v / speed)
                    .chain([1.0])
                    .collect::<Vec<_>>(),
            );
            bearings.push(bearing);
        }
        let finite = rows.iter().flatten().all(|v| v.is_finite());
        Ok(Self {
            rows,
            bearings,
            speeds: &resolved.speeds_m_s,
            dimension: resolved.dimension,
            finite,
        })
    }

    fn rank(&self) -> Option<usize> {
        let m = self.rows.len();
        let n = self.dimension + 1;
        let rows = if self.finite {
            self.rows.iter().flatten().copied().collect()
        } else {
            // Divide overflowing derivatives by each column's largest
            // magnitude before converting them to binary64.
            let mut rows = vec![0.0; m.checked_mul(n)?];
            for (j, column) in self.rational_columns().into_iter().enumerate() {
                let max = column.iter().map(Signed::abs).max()?;
                if !max.is_zero() {
                    for (i, value) in column.into_iter().enumerate() {
                        rows[i * n + j] = (value / &max).to_f64()?;
                    }
                }
            }
            rows
        };
        timing_design_rank(rows, m, n)
    }

    fn exact_cofactor(&self) -> Option<DMatrix<BigRational>> {
        if self.finite {
            return exact_normal_inverse(&DMatrix::from_fn(
                self.rows.len(),
                self.dimension + 1,
                |i, j| self.rows[i][j],
            ))
            .ok();
        }
        cofactor_from_rational_columns(&self.rational_columns()).ok()
    }

    fn rational_columns(&self) -> Vec<Vec<BigRational>> {
        // Form the spatial derivatives in rationals if division by speed
        // itself overflows binary64.
        let speeds: Vec<_> = self
            .speeds
            .iter()
            .map(|&s| BigRational::from_float(s).unwrap())
            .collect();
        let mut columns: Vec<_> = (0..self.dimension)
            .map(|j| {
                self.bearings
                    .iter()
                    .zip(&speeds)
                    .map(|(row, speed)| BigRational::from_float(row[j]).unwrap() / speed)
                    .collect()
            })
            .collect();
        columns.push(vec![BigRational::from_integer(1.into()); speeds.len()]);
        columns
    }
}

fn timing_design_rank(mut rows: Vec<f64>, m: usize, n: usize) -> Option<usize> {
    if m == 0 || n == 0 || rows.len() != m.checked_mul(n)? || !rows.iter().all(|v| v.is_finite()) {
        return None;
    }
    for j in 0..n {
        let max = rows[j..]
            .iter()
            .step_by(n)
            .fold(0.0_f64, |max, v| max.max(v.abs()));
        if max == 0.0 {
            continue;
        }
        // A power-of-two scale keeps the sum of squares finite and nonzero.
        let exponent = libm::ilogb(max);
        for v in rows[j..].iter_mut().step_by(n) {
            *v = libm::scalbn(*v, -exponent);
        }
        let norm = pairwise_sum(m, &|i| {
            let v = rows[i * n + j];
            v * v
        })
        .sqrt();
        for v in rows[j..].iter_mut().step_by(n) {
            *v /= norm;
        }
    }
    let singular = NetlibNumerics::without_contraction()
        .singular_values(&rows, m, n)
        .ok()?;
    let diagnostics = singular_value_diagnostics_with_cutoff(&singular, n, |smax| {
        timing_singular_value_cutoff(m, n, smax)
    });
    Some(diagnostics.rank)
}

fn timing_singular_value_cutoff(m: usize, n: usize, smax: f64) -> f64 {
    m.max(n) as f64 * f64::EPSILON * smax
}

struct JacobianSvdDiagnostics {
    rank: usize,
    condition_number: f64,
    gdop: f64,
    state: Vec<Vec<f64>>,
}

#[cfg(test)]
fn cofactor_trace_from_jacobian(jac: &[f64], m: usize, n: usize) -> Option<f64> {
    let cofactor = cofactor_from_jacobian(jac, m, n)?;
    Some(cofactor_trace(&cofactor))
}

#[cfg(test)]
fn cofactor_from_jacobian(jac: &[f64], m: usize, n: usize) -> Option<Vec<Vec<f64>>> {
    let rank = timing_design_rank(jac.to_vec(), m, n)?;
    Some(jacobian_svd_diagnostics(jac, m, n, 1.0, rank)?.state)
}

fn jacobian_svd_diagnostics(
    jac: &[f64],
    m: usize,
    n: usize,
    sigma: f64,
    rank: usize,
) -> Option<JacobianSvdDiagnostics> {
    let numerics = NetlibNumerics::without_contraction();
    let svd = numerics.singular_values_and_vt(jac, m, n);
    let (singular_values, vt, exponent) = match svd {
        Ok((s, vt)) if s.iter().all(|v| v.is_finite()) => (s, vt, 0),
        _ => {
            // A singular value can overflow even with finite entries.
            // Scaling the entire design preserves its rank and condition.
            let max = jac.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
            if max == 0.0 {
                return None;
            }
            let exponent = libm::ilogb(max);
            let scaled: Vec<_> = jac.iter().map(|&v| libm::scalbn(v, -exponent)).collect();
            let (s, vt) = numerics.singular_values_and_vt(&scaled, m, n).ok()?;
            (s, vt, exponent)
        }
    };
    // DGESDD orders singular values from largest to smallest. Only retained
    // rows of V^T contribute to the pseudoinverse.
    let cofactor = if exponent == 0 {
        covariance_from_svd(&numerics, &singular_values[..rank], &vt[..rank * n], n, 1.0)
            .map(matrix_rows)
    } else {
        None
    };
    let exact_cofactor = || exact_normal_inverse(&DMatrix::from_row_slice(m, n, jac)).ok();
    let smax = *singular_values.first()?;
    let smin = *singular_values.last()?;
    let mut recovered_cofactor = None;
    let (condition_number, gdop) = if rank < n {
        (f64::INFINITY, f64::INFINITY)
    } else if smin <= timing_singular_value_cutoff(m, n, smax) {
        // Column scaling establishes full rank. The unscaled SVD can lose
        // the smallest singular value while still resolving the largest.
        let inverse = exact_cofactor()?;
        let geometry = geometry_from_exact_cofactor(&numerics, &inverse, smax, exponent)?;
        recovered_cofactor = Some(inverse);
        geometry
    } else {
        let gdop = if let Some(trace) = cofactor
            .as_deref()
            .map(cofactor_trace)
            .filter(|t| t.is_finite())
        {
            trace.sqrt()
        } else {
            // trace(V S^-2 V^T) = sum(1/s_i^2). Avoid the squares when
            // the cofactor or its trace cannot be represented.
            singular_values.iter().fold(0.0, |norm, s| {
                libm::hypot(norm, libm::scalbn(s.recip(), -exponent))
            })
        };
        (smax / smin, gdop)
    };
    // The SVD product shares the lost smallest singular value, so the
    // covariance also comes from the exact inverse.
    let state = match recovered_cofactor {
        Some(inverse) => scale_cofactor(None, sigma, || Some(inverse))?,
        None => scale_cofactor(cofactor, sigma, exact_cofactor)?,
    };
    Some(JacobianSvdDiagnostics {
        rank,
        condition_number,
        gdop,
        state,
    })
}

fn geometry_from_exact_cofactor(
    numerics: &dyn HostNumerics,
    cofactor: &DMatrix<BigRational>,
    smax: f64,
    exponent: i32,
) -> Option<(f64, f64)> {
    // Q = (J^T J)^-1 has maximum eigenvalue 1/s_min^2 and trace GDOP^2.
    // Q / trace(Q) is symmetric with eigenvalues in [0, 1] and a largest
    // eigenvalue of at least 1/n, even if Q lies outside binary64 range.
    let n = cofactor.nrows();
    let trace: BigRational = (0..n).map(|i| &cofactor[(i, i)]).sum();
    let normalized = cofactor
        .iter()
        .map(|value| (value / &trace).to_f64())
        .collect::<Option<Vec<_>>>()?;
    let singular = numerics.singular_values(&normalized, n, n).ok()?;
    let largest = BigRational::from_float(*singular.first()?)?;
    let smax = BigRational::from_float(smax)?;
    let condition_squared = largest * &trace * &smax * smax;
    Some((
        scaled_variance_root(&condition_squared, exponent)?,
        scaled_variance_root(&trace, 0)?,
    ))
}

fn cofactor_trace(cofactor: &[Vec<f64>]) -> f64 {
    (0..cofactor.len()).map(|idx| cofactor[idx][idx]).sum()
}

fn matrix_rows(matrix: DMatrix<f64>) -> Vec<Vec<f64>> {
    matrix
        .row_iter()
        .map(|row| row.iter().copied().collect())
        .collect()
}

// Keep the reference product, including any finite underflow. If either
// square overflows, carry sigma through the exact inverse before conversion.
fn scale_cofactor(
    cofactor: Option<Vec<Vec<f64>>>,
    sigma: f64,
    exact: impl FnOnce() -> Option<DMatrix<BigRational>>,
) -> Option<Vec<Vec<f64>>> {
    if let Some(mut state) = cofactor {
        let scale = sigma * sigma;
        for value in state.iter_mut().flatten() {
            *value *= scale;
        }
        if state.iter().flatten().all(|v| v.is_finite()) {
            return Some(state);
        }
    }
    let sigma = BigRational::from_float(sigma)?;
    covariance_from_exact_cofactor(&exact()?, &(&sigma * &sigma))
        .ok()
        .map(matrix_rows)
}

fn covariance_from_state(
    state: Vec<Vec<f64>>,
    dimension: usize,
    timing_sigma_s: f64,
    has_origin_time: bool,
) -> SourceCovariance {
    let position_m2: Vec<Vec<f64>> = (0..dimension)
        .map(|i| (0..dimension).map(|j| state[i][j]).collect())
        .collect();
    SourceCovariance {
        origin_time_s2: if has_origin_time {
            Some(state[dimension][dimension])
        } else {
            None
        },
        state,
        position_m2,
        timing_sigma_s,
    }
}

fn solver_options(config: &SourceLocateOptions) -> TrfOptions {
    let mut options = TrfOptions::default();
    if let Some(ftol) = config.ftol {
        options.ftol = ftol;
    }
    if let Some(xtol) = config.xtol {
        options.xtol = xtol;
    }
    if let Some(gtol) = config.gtol {
        options.gtol = gtol;
    }
    options.max_nfev = config.max_nfev;
    options.x_scale = XScale::Jac;
    options.loss = config.loss;
    options.f_scale = config.f_scale_s;
    options
}

/// The least-squares solution of `a x = y` for two right-hand sides.
fn least_squares(a: &[Vec<f64>], y: [&[f64]; 2]) -> Result<[Vec<f64>; 2], SourceLocalizationError> {
    let n = a.first().map(Vec::len).unwrap_or(0);
    if n == 0 || y.iter().any(|y| a.len() != y.len()) || a.len() < n {
        return Err(SourceLocalizationError::InitializerSingular);
    }
    let mut normal = vec![vec![0.0_f64; n]; n];
    for row in a {
        if row.len() != n {
            return Err(SourceLocalizationError::InitializerSingular);
        }
        for i in 0..n {
            for j in 0..n {
                normal[i][j] += row[i] * row[j];
            }
        }
    }
    let inv = crate::astro::math::linear::invert_symmetric_pd(&normal)
        .ok_or(SourceLocalizationError::InitializerSingular)?;
    Ok(y.map(|y| {
        let mut rhs = vec![0.0_f64; n];
        for (row, &value) in a.iter().zip(y) {
            for i in 0..n {
                rhs[i] += row[i] * value;
            }
        }
        (0..n)
            .map(|i| (0..n).map(|j| inv[i][j] * rhs[j]).sum())
            .collect()
    }))
}

fn quadratic_roots(a: f64, b: f64, c: f64) -> Result<Vec<f64>, SourceLocalizationError> {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return Err(SourceLocalizationError::InitializerSingular);
    }
    // Only a = ||p1||^2 - 1 is dimensionless. Neither the linear
    // coefficient in metres nor the constant in m^2 sets its tolerance.
    if a.abs() <= QUADRATIC_REL_EPS {
        if b == 0.0 {
            return Err(SourceLocalizationError::InitializerSingular);
        }
        return Ok(vec![-c / b]);
    }
    let b_squared = b * b;
    let four_ac = 4.0 * a * c;
    let disc = b_squared - four_ac;
    let discriminant_scale = b_squared.abs().max(four_ac.abs()).max(1.0);
    if disc < -QUADRATIC_REL_EPS * discriminant_scale || !disc.is_finite() {
        return Err(SourceLocalizationError::InitializerSingular);
    }
    let root = disc.max(0.0).sqrt();
    Ok(vec![(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)])
}

fn tdoa_seed_residuals(
    travel_times_s: &[f64],
    arrival_times_s: &[f64],
    reference_sensor: usize,
) -> Vec<f64> {
    let ref_time = travel_times_s[reference_sensor];
    let mut residuals = Vec::with_capacity(travel_times_s.len().saturating_sub(1));
    for (i, time) in travel_times_s.iter().enumerate() {
        if i == reference_sensor {
            continue;
        }
        let predicted = time - ref_time;
        let observed = arrival_times_s[i] - arrival_times_s[reference_sensor];
        residuals.push(predicted - observed);
    }
    residuals
}

fn toa_residuals(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    speeds_m_s: &[f64],
    position_m: &[f64],
    origin_time_s: f64,
) -> Vec<f64> {
    sensors
        .iter()
        .enumerate()
        .map(|(i, sensor)| {
            single_toa_residual(
                sensor,
                arrival_times_s[i],
                speeds_m_s[i],
                position_m,
                origin_time_s,
            )
        })
        .collect()
}

fn toa_residual_from_travel(origin_time_s: f64, travel_s: f64, arrival_time_s: f64) -> f64 {
    let ordinary = origin_time_s + travel_s - arrival_time_s;
    if ordinary.is_finite() {
        ordinary
    } else {
        (origin_time_s - arrival_time_s) + travel_s
    }
}

fn travel_time_s(position_m: &[f64], sensor_position_m: &[f64], speed_m_s: f64) -> f64 {
    let ordinary = distance(position_m, sensor_position_m) / speed_m_s;
    if ordinary.is_finite() {
        return ordinary;
    }
    let max_coord = position_m
        .iter()
        .chain(sensor_position_m)
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !max_coord.is_finite() || max_coord == 0.0 || !speed_m_s.is_finite() || speed_m_s <= 0.0 {
        return ordinary;
    }
    let scale_exp = libm::ilogb(max_coord) + 1;
    let scaled_dist = position_m
        .iter()
        .zip(sensor_position_m)
        .fold(0.0_f64, |r, (&x, &y)| {
            libm::hypot(r, libm::scalbn(x, -scale_exp) - libm::scalbn(y, -scale_exp))
        });
    let scaled_speed = libm::scalbn(speed_m_s, -scale_exp);
    if scaled_speed > 0.0 && scaled_speed.is_finite() {
        scaled_dist / scaled_speed
    } else {
        let speed_exp = libm::ilogb(speed_m_s);
        let ratio = scaled_dist / libm::scalbn(speed_m_s, -speed_exp);
        libm::scalbn(ratio, scale_exp - speed_exp)
    }
}

fn single_toa_residual(
    sensor: &Sensor,
    arrival_time_s: f64,
    speed_m_s: f64,
    position_m: &[f64],
    origin_time_s: f64,
) -> f64 {
    toa_residual_from_travel(
        origin_time_s,
        travel_time_s(position_m, &sensor.position_m, speed_m_s),
        arrival_time_s,
    )
}

// NumPy mean and average reduce contiguous arrays in blocks. Where a
// partial sum overflows, carry the finite terms through division exactly.
fn timing_mean(n: usize, term: impl Fn(usize) -> f64, denominator: f64) -> f64 {
    let mean = pairwise_sum(n, &term) / denominator;
    if mean.is_finite() || denominator <= 0.0 || !denominator.is_finite() {
        return mean;
    }
    let sum: Option<BigRational> = (0..n).map(|i| BigRational::from_float(term(i))).sum();
    sum.and_then(|s| (s / BigRational::from_float(denominator)?).to_f64())
        .unwrap_or(mean)
}

fn estimate_origin_time_s(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    speeds_m_s: &[f64],
    position_m: &[f64],
) -> f64 {
    timing_mean(
        sensors.len(),
        |i| arrival_times_s[i] - travel_time_s(position_m, &sensors[i].position_m, speeds_m_s[i]),
        sensors.len() as f64,
    )
}

fn estimate_origin_time_for_loss_s(
    sensors: &[Sensor],
    arrival_times_s: &[f64],
    speeds_m_s: &[f64],
    position_m: &[f64],
    loss: Loss,
    f_scale_s: f64,
) -> f64 {
    let unweighted = estimate_origin_time_s(sensors, arrival_times_s, speeds_m_s, position_m);
    if loss == Loss::Linear {
        return unweighted;
    }

    let mut terms: Vec<_> = sensors
        .iter()
        .enumerate()
        .map(|(i, sensor)| {
            let candidate_s =
                arrival_times_s[i] - distance(position_m, &sensor.position_m) / speeds_m_s[i];
            let residual_s = unweighted - candidate_s;
            let weight = reference_loss_weight(loss, f_scale_s, residual_s);
            (candidate_s, weight)
        })
        .collect();
    if (loss == Loss::Arctan && terms.iter().any(|&(_, weight)| weight == 0.0))
        || terms.iter().all(|&(_, weight)| weight == 0.0)
    {
        return recover_weighted_time(&terms, unweighted, loss, f_scale_s).unwrap_or(f64::NAN);
    }
    for (candidate, weight) in &mut terms {
        if *weight == 0.0 {
            *weight = recover_loss_weight(loss, f_scale_s, unweighted - *candidate);
        }
    }
    let weight_sum = pairwise_sum(terms.len(), &|i| terms[i].1);
    timing_mean(terms.len(), |i| terms[i].0 * terms[i].1, weight_sum)
}

// Keep an Arctan weight through multiplication by its candidate time, since
// the weight can underflow even when the product is representable. For the
// other losses every denominator overflowed, so the relative weights suffice.
fn recover_weighted_time(
    terms: &[(f64, f64)],
    mean: f64,
    loss: Loss,
    f_scale_s: f64,
) -> Option<f64> {
    let mean = BigRational::from_float(mean)?;
    let scale = BigRational::from_float(f_scale_s)?;
    let mut total = BigRational::zero();
    let mut sum = BigRational::zero();
    for &(candidate, reference_weight) in terms {
        let time = BigRational::from_float(candidate)?;
        let delta = (&time - &mean).abs();
        let weight = match loss {
            Loss::Arctan if reference_weight == 0.0 => {
                ((delta / &scale).pow(4) + BigRational::from_integer(1.into())).recip()
            }
            Loss::Arctan => BigRational::from_float(reference_weight)?,
            Loss::Huber | Loss::SoftL1 if !delta.is_zero() => delta.recip(),
            Loss::Cauchy if !delta.is_zero() => delta.pow(-2),
            _ => return None,
        };
        sum += &weight * time;
        total += weight;
    }
    (sum / total).to_f64()
}

fn fill_range_derivative(position_m: &[f64], sensor_m: &[f64], speed_m_s: f64, out: &mut [f64]) {
    let range_m = distance(position_m, sensor_m);
    if range_m <= 0.0 || !range_m.is_finite() {
        out.fill(0.0);
        return;
    }
    for axis in 0..out.len() {
        out[axis] = (position_m[axis] - sensor_m[axis]) / range_m / speed_m_s;
    }
}

fn signed_squared_derivatives(position: &[f64], sensor: &[f64], speed: f64) -> Vec<BigRational> {
    let offsets: Vec<_> = position
        .iter()
        .zip(sensor)
        .map(|(&x, &s)| BigRational::from_float(x).unwrap() - BigRational::from_float(s).unwrap())
        .collect();
    let range_squared: BigRational = offsets.iter().map(|delta| delta * delta).sum();
    let denominator = range_squared * BigRational::from_float(speed).unwrap().pow(2);
    offsets
        .iter()
        .map(|delta| delta * delta.abs() / &denominator)
        .collect()
}

// SciPy evaluates rho' with the power ufunc for Huber and soft L1.
fn reference_loss_weight(loss: Loss, f_scale_s: f64, residual_s: f64) -> f64 {
    let ratio = residual_s / f_scale_s;
    let z = ratio * ratio;
    match loss {
        Loss::Linear => 1.0,
        Loss::Huber => {
            if z <= 1.0 {
                1.0
            } else {
                libm::pow(z, -0.5)
            }
        }
        Loss::SoftL1 => libm::pow(1.0 + z, -0.5),
        Loss::Cauchy => (1.0 + z).recip(),
        Loss::Arctan => (1.0 + z * z).recip(),
    }
}

fn recover_loss_weight(loss: Loss, f_scale_s: f64, residual_s: f64) -> f64 {
    let inv = f_scale_s / residual_s.abs();
    match loss {
        Loss::Linear => 1.0,
        Loss::Huber | Loss::SoftL1 => inv,
        Loss::Cauchy => inv * inv,
        Loss::Arctan => {
            let square = inv * inv;
            square * square
        }
    }
}

fn loss_weight(loss: Loss, f_scale_s: f64, residual_s: f64) -> f64 {
    let weight = reference_loss_weight(loss, f_scale_s, residual_s);
    if weight == 0.0 {
        recover_loss_weight(loss, f_scale_s, residual_s)
    } else {
        weight
    }
}

fn influence_score(residual_s: f64, leave_one_out_residual_s: Option<f64>, sigma_s: f64) -> f64 {
    leave_one_out_residual_s
        .unwrap_or(residual_s)
        .abs()
        .max(residual_s.abs())
        / sigma_s
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    let range = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt();
    if range == 0.0 || !range.is_finite() {
        // Recover a distinct point when squaring erased every component
        // or overflowed before the square root.
        a.iter().zip(b).fold(0.0, |r, (x, y)| libm::hypot(r, x - y))
    } else {
        range
    }
}

/// Dot product of two slices of any length, first element to last.
///
/// Kept local: `vec3` has only 3-vector forms.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

const fn identity_rotation() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn invalid_input(field: &'static str, reason: &'static str) -> SourceLocalizationError {
    SourceLocalizationError::InvalidInput { field, reason }
}

fn validate_optional_positive(
    field: &'static str,
    value: Option<f64>,
) -> Result<(), SourceLocalizationError> {
    if let Some(value) = value {
        validate_positive(field, value)?;
    }
    Ok(())
}

fn validate_positive(field: &'static str, value: f64) -> Result<(), SourceLocalizationError> {
    validate::finite(value, field).map_err(non_finite)?;
    if value <= 0.0 {
        return Err(invalid_input(field, "must be > 0"));
    }
    Ok(())
}

fn non_finite(error: validate::FieldError) -> SourceLocalizationError {
    invalid_input(error.field(), "must be finite")
}

#[cfg(test)]
mod tests {
    //! Analytic source-localization fixtures.
    //!
    //! The tests below use Euclidean ranges, closed-form normal equations, and
    //! synthetic corrupted arrivals. The independent SciPy reference for both
    //! timing models is `locate_source_matches_scipy_bits`.

    // Exercise the construction pattern available to callers of the
    // non-exhaustive options type.
    #![allow(clippy::field_reassign_with_default)]

    use super::*;

    fn arrivals(sensors: &[Sensor], source: &[f64], origin: f64, speed: f64) -> Vec<f64> {
        sensors
            .iter()
            .map(|sensor| {
                let s = sensor.propagation_speed_m_s.unwrap_or(speed);
                origin + distance(source, &sensor.position_m) / s
            })
            .collect()
    }

    fn no_influence(options: SourceLocateOptions) -> SourceLocateConfig {
        SourceLocateConfig {
            options,
            include_influence: false,
            ..SourceLocateConfig::default()
        }
    }

    fn assert_vec_close(actual: &[f64], expected: &[f64], tol: f64) {
        for (axis, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() < tol,
                "axis {axis}: actual {a}, expected {e}, tol {tol}"
            );
        }
    }

    fn assert_f64_bits(actual: f64, expected: f64, field: &str) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{field}: actual {actual:?}, expected {expected:?}"
        );
    }

    fn assert_covariance_bits(actual: &SourceCovariance, expected: &SourceCovariance, field: &str) {
        assert_eq!(actual.state.len(), expected.state.len());
        for (row_index, (actual_row, expected_row)) in
            actual.state.iter().zip(&expected.state).enumerate()
        {
            assert_eq!(actual_row.len(), expected_row.len());
            for (column_index, (&actual_value, &expected_value)) in
                actual_row.iter().zip(expected_row).enumerate()
            {
                assert_f64_bits(
                    actual_value,
                    expected_value,
                    &format!("{field}.state[{row_index}][{column_index}]"),
                );
            }
        }
        assert_eq!(actual.position_m2.len(), expected.position_m2.len());
        for (row_index, (actual_row, expected_row)) in actual
            .position_m2
            .iter()
            .zip(&expected.position_m2)
            .enumerate()
        {
            assert_eq!(actual_row.len(), expected_row.len());
            for (column_index, (&actual_value, &expected_value)) in
                actual_row.iter().zip(expected_row).enumerate()
            {
                assert_f64_bits(
                    actual_value,
                    expected_value,
                    &format!("{field}.position_m2[{row_index}][{column_index}]"),
                );
            }
        }
        match (actual.origin_time_s2, expected.origin_time_s2) {
            (Some(actual), Some(expected)) => {
                assert_f64_bits(actual, expected, &format!("{field}.origin_time_s2"));
            }
            (None, None) => {}
            pair => panic!("{field}.origin_time_s2 differs: {pair:?}"),
        }
        assert_f64_bits(
            actual.timing_sigma_s,
            expected.timing_sigma_s,
            &format!("{field}.timing_sigma_s"),
        );
    }

    fn assert_solution_bits_except_influence(actual: &SourceSolution, expected: &SourceSolution) {
        assert_eq!(actual.position_m.len(), expected.position_m.len());
        for (axis, (&actual, &expected)) in actual
            .position_m
            .iter()
            .zip(&expected.position_m)
            .enumerate()
        {
            assert_f64_bits(actual, expected, &format!("position_m[{axis}]"));
        }
        match (actual.origin_time_s, expected.origin_time_s) {
            (Some(actual), Some(expected)) => {
                assert_f64_bits(actual, expected, "origin_time_s");
            }
            (None, None) => {}
            pair => panic!("origin_time_s differs: {pair:?}"),
        }
        match (&actual.covariance, &expected.covariance) {
            (Some(actual), Some(expected)) => {
                assert_covariance_bits(actual, expected, "covariance");
            }
            (None, None) => {}
            pair => panic!("covariance presence differs: {pair:?}"),
        }
        assert_eq!(actual.residuals.len(), expected.residuals.len());
        for (index, (actual, expected)) in
            actual.residuals.iter().zip(&expected.residuals).enumerate()
        {
            assert_eq!(actual.sensor_index, expected.sensor_index);
            assert_eq!(
                actual.reference_sensor_index,
                expected.reference_sensor_index
            );
            assert_f64_bits(
                actual.residual_s,
                expected.residual_s,
                &format!("residuals[{index}].residual_s"),
            );
        }
        assert_eq!(actual.geometry_quality.tier, expected.geometry_quality.tier);
        assert_eq!(
            actual.geometry_quality.redundancy,
            expected.geometry_quality.redundancy
        );
        assert_eq!(actual.geometry_quality.rank, expected.geometry_quality.rank);
        assert_f64_bits(
            actual.geometry_quality.condition_number,
            expected.geometry_quality.condition_number,
            "geometry_quality.condition_number",
        );
        assert_f64_bits(
            actual.geometry_quality.gdop,
            expected.geometry_quality.gdop,
            "geometry_quality.gdop",
        );
        assert_eq!(
            actual.geometry_quality.raim_checkable,
            expected.geometry_quality.raim_checkable
        );
        assert_eq!(
            actual.geometry_quality.covariance_validated,
            expected.geometry_quality.covariance_validated
        );
        assert_eq!(
            actual.initial_guess.position_m.len(),
            expected.initial_guess.position_m.len()
        );
        for (axis, (&actual, &expected)) in actual
            .initial_guess
            .position_m
            .iter()
            .zip(&expected.initial_guess.position_m)
            .enumerate()
        {
            assert_f64_bits(
                actual,
                expected,
                &format!("initial_guess.position_m[{axis}]"),
            );
        }
        match (
            actual.initial_guess.origin_time_s,
            expected.initial_guess.origin_time_s,
        ) {
            (Some(actual), Some(expected)) => {
                assert_f64_bits(actual, expected, "initial_guess.origin_time_s");
            }
            (None, None) => {}
            pair => panic!("initial_guess.origin_time_s differs: {pair:?}"),
        }
        assert_f64_bits(
            actual.initial_guess.residual_rms_s,
            expected.initial_guess.residual_rms_s,
            "initial_guess.residual_rms_s",
        );
        assert_eq!(actual.status, expected.status);
        assert_eq!(actual.nfev, expected.nfev);
        assert_eq!(actual.njev, expected.njev);
        assert_f64_bits(actual.cost, expected.cost, "cost");
        assert_f64_bits(actual.optimality, expected.optimality, "optimality");
    }

    struct SplitMix64 {
        state: u64,
        spare_normal: Option<f64>,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self {
                state: seed,
                spare_normal: None,
            }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = self.state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^ (value >> 31)
        }

        fn unit_f64(&mut self) -> f64 {
            let bits = 0x3ff0_0000_0000_0000 | (self.next_u64() >> 12);
            f64::from_bits(bits) - 1.0
        }

        fn standard_normal(&mut self) -> f64 {
            if let Some(value) = self.spare_normal.take() {
                return value;
            }
            loop {
                let u = 2.0 * self.unit_f64() - 1.0;
                let v = 2.0 * self.unit_f64() - 1.0;
                let radius_squared = u * u + v * v;
                if radius_squared > 0.0 && radius_squared < 1.0 {
                    let scale = (-2.0 * libm::log(radius_squared) / radius_squared).sqrt();
                    self.spare_normal = Some(v * scale);
                    return u * scale;
                }
            }
        }
    }

    #[test]
    fn closed_form_toa_initializer_recovers_clean_3d() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![1200.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 700.0]),
            Sensor::new(vec![1100.0, 800.0, 600.0]),
        ];
        let source = vec![320.0, 260.0, 180.0];
        let origin = 12.5;
        let speed = 343.0;
        let times = arrivals(&sensors, &source, origin, speed);

        let seed =
            closed_form_initial_guess(&sensors, &times, speed, SourceSolveMode::Toa).expect("seed");
        assert_vec_close(&seed.position_m, &source, 1.0e-8);
        assert!((seed.origin_time_s.unwrap() - origin).abs() < 1.0e-10);
        assert!(seed.residual_rms_s < 1.0e-11);
    }

    #[test]
    fn locate_source_toa_recovers_clean_3d() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![1200.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 700.0]),
            Sensor::new(vec![1100.0, 800.0, 600.0]),
        ];
        let source = vec![320.0, 260.0, 180.0];
        let origin = 12.5;
        let speed = 343.0;
        let times = arrivals(&sensors, &source, origin, speed);
        let mut options = SourceLocateOptions::default();
        options.timing_sigma_s = 0.001;

        let solution = locate_source(&sensors, &times, speed, &options).expect("solution");
        assert_vec_close(&solution.position_m, &source, 1.0e-7);
        assert!((solution.origin_time_s.unwrap() - origin).abs() < 1.0e-10);
        assert!(solution.covariance.is_some());
        assert!(solution
            .residuals
            .iter()
            .all(|row| row.residual_s.abs() < 1.0e-10));
    }

    #[test]
    fn residuals_with_squares_beyond_binary64_are_refused() {
        let sensors: Vec<_> = [[0.0, 0.0], [1000.0, 0.0], [0.0, 800.0], [900.0, 900.0]]
            .map(|position| Sensor::new(position.to_vec()))
            .into();
        let times = [5.167613720075248, 180.0, 1.0e155, 6.580201435230742];
        let mut options = SourceLocateOptions::default();
        options.timing_sigma_s = 0.001;
        options.mode = SourceSolveMode::Tdoa {
            reference_sensor: 0,
        };
        assert_eq!(
            locate_source(&sensors, &times, 1.0e-160, &options).unwrap_err(),
            invalid_input("cost", "must be finite")
        );
    }

    #[test]
    fn locate_source_toa_recovers_clean_2d() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0]),
            Sensor::new(vec![700.0, 0.0]),
            Sensor::new(vec![0.0, 600.0]),
            Sensor::new(vec![650.0, 550.0]),
        ];
        let source = [210.0, 170.0];
        let origin = 2.75;
        let speed = 343.0;
        let times = arrivals(&sensors, &source, origin, speed);
        let options = SourceLocateOptions::default();
        let config = no_influence(options);

        let solution = locate_source_with(&sensors, &times, speed, &config).expect("solution");

        assert_vec_close(&solution.position_m, &source, 1.0e-8);
        assert!((solution.origin_time_s.unwrap() - origin).abs() < 1.0e-10);
        assert!(solution.per_sensor_influence.is_empty());
    }

    #[test]
    fn locate_source_toa_recovers_negative_origin_time() {
        // Arrival times measured against an epoch later than the emission:
        // the origin time is negative and the seed's emission-distance unknown
        // `c * t0` is negative with it. That is a valid problem, not a
        // rejected root.
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![1200.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 700.0]),
            Sensor::new(vec![1100.0, 800.0, 600.0]),
        ];
        let source = [320.0, 260.0, 180.0];
        let origin = -4.5;
        let speed = 343.0;
        let times = arrivals(&sensors, &source, origin, speed);
        let options = SourceLocateOptions::default();
        let config = no_influence(options);

        let seed =
            closed_form_initial_guess(&sensors, &times, speed, SourceSolveMode::Toa).expect("seed");
        assert!((seed.origin_time_s.unwrap() - origin).abs() < 1.0e-9);

        let solution = locate_source_with(&sensors, &times, speed, &config).expect("solution");
        assert_vec_close(&solution.position_m, &source, 1.0e-7);
        assert!((solution.origin_time_s.unwrap() - origin).abs() < 1.0e-10);
    }

    #[test]
    fn influence_opt_out_preserves_every_other_output_bit() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![1200.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 700.0]),
            Sensor::new(vec![1100.0, 800.0, 600.0]),
        ];
        let source = [320.0, 260.0, 180.0];
        let speed = 343.0;
        let mut times = arrivals(&sensors, &source, 12.5, speed);
        for (time, noise) in times
            .iter_mut()
            .zip([0.00031, -0.00022, 0.00017, -0.00008, 0.00041])
        {
            *time += noise;
        }
        let mut with_influence_options = SourceLocateOptions::default();
        with_influence_options.timing_sigma_s = 0.001;
        let with_influence = locate_source(&sensors, &times, speed, &with_influence_options)
            .expect("solution with influence");
        assert_eq!(with_influence.per_sensor_influence.len(), sensors.len());

        let without_influence_options = with_influence_options.clone();
        let without_influence_config = no_influence(without_influence_options);
        let without_influence =
            locate_source_with(&sensors, &times, speed, &without_influence_config)
                .expect("solution without influence");

        assert!(without_influence.per_sensor_influence.is_empty());
        assert_solution_bits_except_influence(&without_influence, &with_influence);
    }

    #[test]
    fn locate_source_toa_geometry_quality_is_nominal() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![2.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 2.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 2.0]),
            Sensor::new(vec![2.0, 2.0, 2.0]),
        ];
        let source = vec![0.4, 0.6, 0.5];
        let origin = 1.25;
        let speed = 1.0;
        let times = arrivals(&sensors, &source, origin, speed);

        let solution = locate_source(&sensors, &times, speed, &SourceLocateOptions::default())
            .expect("well-posed source solve");

        assert_eq!(
            solution.geometry_quality.tier,
            crate::geometry_quality::ObservabilityTier::Nominal
        );
        assert_eq!(solution.geometry_quality.rank, 4);
        assert_eq!(solution.geometry_quality.redundancy, 1);
        assert!(solution.geometry_quality.raim_checkable);
        assert!(solution.geometry_quality.covariance_validated);
    }

    #[test]
    fn locate_source_tdoa_recovers_clean_2d() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0]),
            Sensor::new(vec![1000.0, 0.0]),
            Sensor::new(vec![0.0, 800.0]),
            Sensor::new(vec![900.0, 900.0]),
        ];
        let source = vec![300.0, 260.0];
        let origin = 4.0;
        let speed = 340.0;
        let times = arrivals(&sensors, &source, origin, speed);
        let mut options = SourceLocateOptions::default();
        options.mode = SourceSolveMode::Tdoa {
            reference_sensor: 0,
        };
        options.timing_sigma_s = 0.001;

        let solution = locate_source(&sensors, &times, speed, &options).expect("solution");
        assert_vec_close(&solution.position_m, &source, 1.0e-7);
        assert!((solution.origin_time_s.unwrap() - origin).abs() < 1.0e-9);
        assert_eq!(solution.residuals.len(), sensors.len() - 1);
    }

    #[test]
    fn locate_source_tdoa_recovers_clean_3d() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![1000.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 800.0]),
            Sensor::new(vec![900.0, 850.0, 750.0]),
        ];
        let source = [280.0, 310.0, 190.0];
        let origin = 6.25;
        let speed = 343.0;
        let times = arrivals(&sensors, &source, origin, speed);
        let mut options = SourceLocateOptions::default();
        options.mode = SourceSolveMode::Tdoa {
            reference_sensor: 3,
        };
        let config = no_influence(options);

        let solution = locate_source_with(&sensors, &times, speed, &config).expect("solution");

        assert_vec_close(&solution.position_m, &source, 1.0e-7);
        assert!((solution.origin_time_s.unwrap() - origin).abs() < 1.0e-9);
        assert_eq!(solution.residuals.len(), sensors.len() - 1);
    }

    #[test]
    fn tdoa_influence_populates_excluded_reference_sensor() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0]),
            Sensor::new(vec![1000.0, 0.0]),
            Sensor::new(vec![0.0, 800.0]),
            Sensor::new(vec![900.0, 900.0]),
            Sensor::new(vec![-350.0, 500.0]),
        ];
        let source = [300.0, 260.0];
        let speed = 340.0;
        let times = arrivals(&sensors, &source, 4.0, speed);
        let reference_sensor = 2;
        let mut options = SourceLocateOptions::default();
        options.mode = SourceSolveMode::Tdoa { reference_sensor };
        options.timing_sigma_s = 0.001;

        let solution = locate_source(&sensors, &times, speed, &options).expect("solution");
        let reference = solution
            .per_sensor_influence
            .iter()
            .find(|record| record.sensor_index == reference_sensor)
            .expect("reference influence record");

        assert!(reference
            .leave_one_out_residual_s
            .is_some_and(f64::is_finite));
        assert!(reference
            .position_delta_m
            .is_some_and(|value| value.is_finite() && value >= 0.0));
        assert!(reference
            .origin_time_delta_s
            .is_some_and(|value| value.is_finite() && value >= 0.0));
        assert!(reference.score.is_finite());
    }

    #[test]
    fn per_sensor_speed_override_refines_from_uniform_seed() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::with_speed(vec![1200.0, 0.0, 0.0], 330.0),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 700.0]),
            Sensor::new(vec![1100.0, 800.0, 600.0]),
        ];
        let source = vec![320.0, 260.0, 180.0];
        let origin = 12.5;
        let speed = 343.0;
        let times = arrivals(&sensors, &source, origin, speed);

        let solution =
            locate_source(&sensors, &times, speed, &SourceLocateOptions::default()).expect("solve");
        assert_vec_close(&solution.position_m, &source, 1.0e-6);
        assert!((solution.origin_time_s.unwrap() - origin).abs() < 1.0e-9);
    }

    #[test]
    fn source_dop_matches_hand_computed_square_layout() {
        let sensors = vec![
            Sensor::new(vec![100.0, 0.0]),
            Sensor::new(vec![-100.0, 0.0]),
            Sensor::new(vec![0.0, 100.0]),
            Sensor::new(vec![0.0, -100.0]),
        ];
        let source = vec![0.0, 0.0];
        let speed = 10.0;

        let d = source_dop(&sensors, &source, speed).expect("dop");
        assert!((d.pdop - 10.0).abs() < 1.0e-12);
        assert!((d.hdop - 10.0).abs() < 1.0e-12);
        assert_eq!(d.vdop.to_bits(), 0.0_f64.to_bits());
        assert!((d.tdop - 0.5).abs() < 1.0e-12);
        assert!((d.gdop - 100.25_f64.sqrt()).abs() < 1.0e-12);

        let crlb = source_crlb(&sensors, &source, speed, 0.01).expect("crlb");
        assert!((crlb.covariance.position_m2[0][0] - 0.005).abs() < 1.0e-15);
        assert!((crlb.covariance.position_m2[1][1] - 0.005).abs() < 1.0e-15);
        assert!((crlb.covariance.origin_time_s2.unwrap() - 0.000025).abs() < 1.0e-18);
    }

    #[test]
    fn corrupted_arrival_is_downweighted_and_flagged() {
        let sensors = vec![
            Sensor::new(vec![100.0, 0.0]),
            Sensor::new(vec![-100.0, 0.0]),
            Sensor::new(vec![0.0, 100.0]),
            Sensor::new(vec![0.0, -100.0]),
            Sensor::new(vec![120.0, 120.0]),
            Sensor::new(vec![-120.0, 80.0]),
            Sensor::new(vec![80.0, -140.0]),
            Sensor::new(vec![-160.0, -100.0]),
            Sensor::new(vec![200.0, 0.0]),
            Sensor::new(vec![-200.0, 0.0]),
            Sensor::new(vec![0.0, 200.0]),
            Sensor::new(vec![0.0, -200.0]),
            Sensor::new(vec![300.0, 0.0]),
            Sensor::new(vec![-300.0, 0.0]),
            Sensor::new(vec![0.0, 300.0]),
            Sensor::new(vec![0.0, -300.0]),
            Sensor::new(vec![500.0, 0.0]),
            Sensor::new(vec![-500.0, 0.0]),
            Sensor::new(vec![0.0, 500.0]),
            Sensor::new(vec![0.0, -500.0]),
        ];
        let source = vec![15.0, -20.0];
        let origin = 1.25;
        let speed = 50.0;
        let mut times = arrivals(&sensors, &source, origin, speed);
        times[4] += 0.5;
        let mut options = SourceLocateOptions::default();
        options.loss = Loss::Huber;
        options.f_scale_s = 0.01;
        options.timing_sigma_s = 0.01;

        let solution = locate_source(&sensors, &times, speed, &options).expect("solution");
        let worst = solution
            .per_sensor_influence
            .iter()
            .max_by(|a, b| a.score.total_cmp(&b.score))
            .expect("influence");
        let runner_up = solution
            .per_sensor_influence
            .iter()
            .filter(|record| record.sensor_index != worst.sensor_index)
            .map(|record| record.score)
            .max_by(f64::total_cmp)
            .expect("runner-up influence");
        assert_eq!(worst.sensor_index, 4);
        assert!(worst.loss_weight < 0.05);
        assert!(
            worst.score > 20.0 * runner_up,
            "corrupted score {} was not twenty times runner-up {}",
            worst.score,
            runner_up
        );
        let expected = worst
            .leave_one_out_residual_s
            .unwrap_or(worst.residual_s)
            .abs()
            .max(worst.residual_s.abs())
            / options.timing_sigma_s;
        assert_f64_bits(worst.score, expected, "corrupted influence score");
    }

    #[test]
    fn influence_score_matches_hand_computation() {
        assert_f64_bits(
            influence_score(-0.03, Some(0.08), 0.01),
            8.0,
            "leave-one-out score",
        );
        assert_f64_bits(influence_score(-0.03, None, 0.01), 3.0, "fallback score");
    }

    #[test]
    fn tdoa_huber_origin_time_improves_on_unweighted_mean() {
        let sensors = vec![
            Sensor::new(vec![100.0, 0.0]),
            Sensor::new(vec![-100.0, 0.0]),
            Sensor::new(vec![0.0, 100.0]),
            Sensor::new(vec![0.0, -100.0]),
            Sensor::new(vec![120.0, 120.0]),
            Sensor::new(vec![-120.0, 80.0]),
        ];
        let source = [15.0, -20.0];
        let origin = 1.25;
        let speed = 50.0;
        let mut times = arrivals(&sensors, &source, origin, speed);
        times[4] += 0.5;
        let mut options = SourceLocateOptions::default();
        options.mode = SourceSolveMode::Tdoa {
            reference_sensor: 0,
        };
        options.loss = Loss::Huber;
        options.f_scale_s = 0.01;
        let config = no_influence(options);

        let solution = locate_source_with(&sensors, &times, speed, &config).expect("solution");
        let speeds = sensor_speeds(&sensors, speed).expect("speeds");
        let unweighted = estimate_origin_time_s(&sensors, &times, &speeds, &solution.position_m);
        let weighted = solution.origin_time_s.expect("TDOA origin time");

        assert!(
            (weighted - origin).abs() < (unweighted - origin).abs(),
            "weighted error {}, unweighted error {}",
            (weighted - origin).abs(),
            (unweighted - origin).abs()
        );
    }

    #[test]
    fn seeded_toa_noise_rms_tracks_crlb() {
        const TRIALS: usize = 256;
        const TIMING_SIGMA_S: f64 = 2.0e-4;

        let sensors = vec![
            Sensor::new(vec![-200.0, -100.0]),
            Sensor::new(vec![250.0, -80.0]),
            Sensor::new(vec![-150.0, 260.0]),
            Sensor::new(vec![220.0, 240.0]),
            Sensor::new(vec![20.0, -300.0]),
            Sensor::new(vec![350.0, 100.0]),
        ];
        let source = [40.0, 30.0];
        let origin = 3.0;
        let speed = 343.0;
        let clean_times = arrivals(&sensors, &source, origin, speed);
        let predicted = source_crlb(&sensors, &source, speed, TIMING_SIGMA_S)
            .expect("CRLB")
            .covariance
            .position_m2;
        let predicted_rms = (predicted[0][0] + predicted[1][1]).sqrt();
        let mut options = SourceLocateOptions::default();
        options.timing_sigma_s = TIMING_SIGMA_S;
        let config = no_influence(options);
        let mut rng = SplitMix64::new(0x534f_5552_4345_4d43);
        let mut squared_position_error_sum = 0.0;

        for _ in 0..TRIALS {
            let mut noisy_times = clean_times.clone();
            for time in &mut noisy_times {
                *time += TIMING_SIGMA_S * rng.standard_normal();
            }
            let solution =
                locate_source_with(&sensors, &noisy_times, speed, &config).expect("noisy solution");
            squared_position_error_sum += solution
                .position_m
                .iter()
                .zip(source)
                .map(|(estimated, truth)| (estimated - truth) * (estimated - truth))
                .sum::<f64>();
        }

        let sample_rms = (squared_position_error_sum / TRIALS as f64).sqrt();
        let ratio = sample_rms / predicted_rms;
        assert!(
            (0.8..=1.2).contains(&ratio),
            "sample RMS {sample_rms} m, predicted RMS {predicted_rms} m, ratio {ratio}"
        );
    }

    #[test]
    fn degenerate_seed_geometry_reports_initializer_singular() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0]),
            Sensor::new(vec![100.0, 0.0]),
            Sensor::new(vec![200.0, 0.0]),
            Sensor::new(vec![300.0, 0.0]),
        ];
        let times = arrivals(&sensors, &[50.0, 20.0], 1.0, 300.0);

        let error = closed_form_initial_guess(&sensors, &times, 300.0, SourceSolveMode::Toa)
            .expect_err("collinear seed must be singular");

        assert_eq!(error, SourceLocalizationError::InitializerSingular);
    }

    #[test]
    fn exhausted_solver_budget_reports_did_not_converge() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0, 0.0]),
            Sensor::new(vec![1200.0, 0.0, 0.0]),
            Sensor::new(vec![0.0, 900.0, 0.0]),
            Sensor::new(vec![0.0, 0.0, 700.0]),
            Sensor::new(vec![1100.0, 800.0, 600.0]),
        ];
        let source = [320.0, 260.0, 180.0];
        let speed = 343.0;
        let mut times = arrivals(&sensors, &source, 12.5, speed);
        for (time, noise) in times
            .iter_mut()
            .zip([0.00031, -0.00022, 0.00017, -0.00008, 0.00041])
        {
            *time += noise;
        }
        let mut options = SourceLocateOptions::default();
        options.max_nfev = Some(1);
        let config = no_influence(options);

        let error = locate_source_with(&sensors, &times, speed, &config)
            .expect_err("one evaluation cannot converge");

        assert_eq!(error, SourceLocalizationError::DidNotConverge { status: 0 });
    }

    #[test]
    fn empty_sensor_input_names_the_invalid_field() {
        let error = locate_source(&[], &[], 343.0, &SourceLocateOptions::default())
            .expect_err("empty sensors");

        assert_eq!(
            error,
            SourceLocalizationError::InvalidInput {
                field: "sensors",
                reason: "must not be empty",
            }
        );
    }

    #[test]
    fn degenerate_collinear_geometry_reports_singular_dop() {
        let sensors = vec![
            Sensor::new(vec![0.0, 0.0]),
            Sensor::new(vec![100.0, 0.0]),
            Sensor::new(vec![200.0, 0.0]),
            Sensor::new(vec![300.0, 0.0]),
        ];
        let err = source_dop(&sensors, &[50.0, 0.0], 300.0).expect_err("singular");
        assert!(matches!(
            err,
            SourceLocalizationError::Geometry(DopError::Singular)
        ));
    }

    #[test]
    fn tdoa_rank_preserves_small_nonzero_derivative_differences() {
        // The first two X derivatives equal -1/5. The third uses a
        // slightly different propagation speed and has a nonzero difference.
        let sensors = [[3., 4.], [1., 0.], [1., 0.]].map(Sensor::new);
        let problem = SourceProblem {
            sensors: &sensors,
            arrival_times_s: &[0.; 3],
            speeds_m_s: &[3., 5., 5. + 8. * f64::EPSILON],
            dimension: 2,
            mode: SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        };
        let position = [0.; 2];
        let mut rows = Vec::new();
        problem.jacobian(&position, &[], &mut rows);
        assert_ne!(rows[0], 0.0);
        assert_ne!(rows[2], 0.0);
        let nonzero = rows[2].to_bits();
        problem.remove_tdoa_derivative_residue(&position, &mut rows);
        assert_eq!(rows[0].to_bits(), 0);
        assert_eq!(rows[2].to_bits(), nonzero);
        assert_eq!(timing_design_rank(rows, 2, 2), Some(2));
    }

    #[test]
    fn source_collinear_timing_design_classifies_rank_deficient() {
        let jac = [
            1.0 / 300.0,
            0.0,
            1.0,
            -1.0 / 300.0,
            0.0,
            1.0,
            -1.0 / 300.0,
            0.0,
            1.0,
            -1.0 / 300.0,
            0.0,
            1.0,
        ];
        let quality = source_geometry_quality_from_jacobian(&jac, 4, 3).expect("quality");
        let pseudocofactor_trace =
            cofactor_trace_from_jacobian(&jac, 4, 3).expect("SVD pseudocofactor trace");

        assert_eq!(
            quality.tier,
            crate::geometry_quality::ObservabilityTier::RankDeficient
        );
        assert!(!quality.raim_checkable);
        assert!(!quality.covariance_validated);
        assert!(pseudocofactor_trace.is_finite() && pseudocofactor_trace >= 0.0);
    }

    #[test]
    fn closed_form_seeds_recover_when_residuals_overflow_squaring() {
        // Five 2D sensors with a 1 m delay on sensor 4 and speed 1e-160 m/s:
        // residuals are ~1e160 s (finite) while their squares overflow binary64.
        let sensors = [
            [0.0, 0.0],
            [100.0, 0.0],
            [0.0, 100.0],
            [100.0, 100.0],
            [50.0, 120.0],
        ]
        .map(Sensor::new);
        let speed = 1.0e-160;
        let truth = [50.0_f64, 50.0];
        let mut arrivals: Vec<f64> = sensors
            .iter()
            .map(|s| {
                let dx = truth[0] - s.position_m[0];
                let dy = truth[1] - s.position_m[1];
                (dx * dx + dy * dy).sqrt() / speed
            })
            .collect();
        arrivals[4] += 1.0 / speed;

        for mode in [
            SourceSolveMode::Toa,
            SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        ] {
            let guess = closed_form_initial_guess(&sensors, &arrivals, speed, mode)
                .unwrap_or_else(|err| panic!("{mode:?} seed failed: {err:?}"));
            assert!(guess.position_m.iter().all(|v| v.is_finite()));
            assert!(guess.residual_rms_s.is_finite() && guess.residual_rms_s > 0.0);
            assert!((guess.position_m[0] - truth[0]).abs() < 2.0);
            assert!((guess.position_m[1] - truth[1]).abs() < 2.0);
        }
    }

    #[test]
    fn closed_form_seeds_handle_opposite_sign_extreme_sensor_coordinates() {
        // Symmetric array spanning -1e308 to +1e308 m around the origin with
        // speed 1e308 m/s and exact source at (0, 0), t0 = 0 s (arrivals = 1 s).
        let sensors = [
            [-1.0e308, 0.0],
            [1.0e308, 0.0],
            [0.0, 1.0e308],
            [0.0, -1.0e308],
        ]
        .map(Sensor::new);
        let arrivals = [1.0; 4];
        for mode in [
            SourceSolveMode::Toa,
            SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        ] {
            let guess = closed_form_initial_guess(&sensors, &arrivals, 1.0e308, mode)
                .unwrap_or_else(|err| panic!("{mode:?} opposite-sign seed failed: {err:?}"));
            assert_eq!(guess.position_m, [0.0, 0.0]);
            assert_eq!(guess.origin_time_s, Some(0.0));
            assert_eq!(guess.residual_rms_s, 0.0);
        }
    }

    #[test]
    fn closed_form_seeds_handle_opposite_sign_extreme_sensors_off_origin() {
        // Symmetric array spanning -1e308 to +1e308 m around the origin with
        // speed 1e308 m/s and exact source away from the origin at (0.8e308, 0),
        // t0 = 0 s. The distance to (-1e308, 0) overflows unscaled subtraction
        // (1.8e308 > f64::MAX) even though the travel time 1.8 s is finite.
        let sensors = [
            [-1.0e308, 0.0],
            [1.0e308, 0.0],
            [0.0, 1.0e308],
            [0.0, -1.0e308],
        ]
        .map(Sensor::new);
        let d_transverse = libm::hypot(0.8, 1.0);
        let arrivals = [1.8, 0.2, d_transverse, d_transverse];
        for mode in [
            SourceSolveMode::Toa,
            SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        ] {
            let guess = closed_form_initial_guess(&sensors, &arrivals, 1.0e308, mode)
                .unwrap_or_else(|err| panic!("{mode:?} off-origin opposite-sign seed: {err:?}"));
            assert!(
                (guess.position_m[0] - 0.8e308).abs() <= 1.0e296,
                "{mode:?} x={}",
                guess.position_m[0]
            );
            assert!(
                guess.position_m[1].abs() <= 1.0e296,
                "{mode:?} y={}",
                guess.position_m[1]
            );
            assert!(
                guess.origin_time_s.unwrap().abs() <= 1.0e-12,
                "{mode:?} t0={:?}",
                guess.origin_time_s
            );
            assert!(
                guess.residual_rms_s.is_finite() && guess.residual_rms_s <= 1.0e-12,
                "{mode:?} rms={}",
                guess.residual_rms_s
            );
        }
    }

    #[test]
    fn closed_form_seeds_recover_when_residual_norm_overflows_with_finite_rms() {
        // Five unit-scale sensors with speed = 1e-308 m/s and finite arrivals
        // whose residuals have ||r||_2 > f64::MAX while RMS = ||r||_2 / sqrt(n)
        // stays finite and representable.
        let sensors =
            [[0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5], [0.0, 0.0]].map(Sensor::new);
        let speed = 1.0e-308;

        // ToA: zi = speed * arrival are ±1.0 m; the valid quadratic root gives
        // five finite residuals up to ~1.595e308 s so ||r||_2 ≈ 2.89e308 > f64::MAX
        // (overflowing libm::hypot) while RMS ≈ 1.29e308 <= f64::MAX.
        let toa_arrivals = [1.0e308, 1.0e308, -1.0e308, -1.0e308, -1.0e308];
        let toa_guess =
            closed_form_initial_guess(&sensors, &toa_arrivals, speed, SourceSolveMode::Toa)
                .expect("ToA seed with overflowing residual norm and finite RMS");
        assert!(toa_guess.position_m.iter().all(|v| v.is_finite()));
        assert!(toa_guess.origin_time_s.unwrap().is_finite());
        assert!(toa_guess.residual_rms_s.is_finite() && toa_guess.residual_rms_s > 1.0e308);
        let toa_res = toa_residuals(
            &sensors,
            &toa_arrivals,
            &[speed; 5],
            &toa_guess.position_m,
            toa_guess.origin_time_s.unwrap(),
        );
        assert!(
            toa_res.iter().copied().fold(0.0, libm::hypot).is_infinite(),
            "expected ToA Euclidean residual norm to overflow binary64"
        );

        // TDOA: arrival differences stay finite while the four residuals are
        // ~[0.50, 1.31, 1.31, 1.00] * 1e308 s, so ||r||_2 ≈ 2.16e308 > f64::MAX
        // (overflowing libm::hypot) while RMS ≈ 1.08e308 <= f64::MAX.
        let tdoa_arrivals = [0.0, 0.0, -1.0e308, -1.0e308, -1.0e308];
        let tdoa_guess = closed_form_initial_guess(
            &sensors,
            &tdoa_arrivals,
            speed,
            SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        )
        .expect("TDOA seed with overflowing residual norm and finite RMS");
        assert!(tdoa_guess.position_m.iter().all(|v| v.is_finite()));
        assert!(tdoa_guess.origin_time_s.unwrap().is_finite());
        assert!(tdoa_guess.residual_rms_s.is_finite() && tdoa_guess.residual_rms_s > 9.0e307);
        let tdoa_travel: Vec<f64> = sensors
            .iter()
            .map(|s| travel_time_s(&tdoa_guess.position_m, &s.position_m, speed))
            .collect();
        let tdoa_res = tdoa_seed_residuals(&tdoa_travel, &tdoa_arrivals, 0);
        assert!(
            tdoa_res
                .iter()
                .copied()
                .fold(0.0, libm::hypot)
                .is_infinite(),
            "expected TDOA Euclidean residual norm to overflow binary64"
        );
    }

    #[test]
    fn closed_form_seeds_select_true_root_and_report_rms_when_sse_underflows() {
        // Five 2D sensors with speed = 1e200 m/s and a 1 m bias on sensor 4:
        // residuals are ~1e-200 s so every squared residual underflows to 0.0.
        let sensors = [
            [0.0, 0.0],
            [100.0, 0.0],
            [0.0, 100.0],
            [100.0, 100.0],
            [50.0, 120.0],
        ]
        .map(Sensor::new);
        let truth = [50.0_f64, 50.0];
        let speed = 1.0e200;
        let mut arrivals: Vec<f64> = sensors
            .iter()
            .map(|s| libm::hypot(truth[0] - s.position_m[0], truth[1] - s.position_m[1]) / speed)
            .collect();
        arrivals[4] += 1.0 / speed;

        for mode in [
            SourceSolveMode::Toa,
            SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        ] {
            let guess = closed_form_initial_guess(&sensors, &arrivals, speed, mode)
                .unwrap_or_else(|err| panic!("{mode:?} underflowing SSE seed: {err:?}"));
            assert!(
                (guess.position_m[0] - truth[0]).abs() < 2.0
                    && (guess.position_m[1] - truth[1]).abs() < 2.0,
                "{mode:?} pos={:?}",
                guess.position_m
            );
            assert!(
                guess.residual_rms_s > 1.0e-202 && guess.residual_rms_s < 1.0e-199,
                "{mode:?} rms={:e}",
                guess.residual_rms_s
            );
        }

        // TDOA at 1e-200 m sensor scale with speed = 1.0 m/s.
        let tiny_sensors: Vec<Sensor> = sensors
            .iter()
            .map(|s| Sensor::new(vec![s.position_m[0] * 1.0e-200, s.position_m[1] * 1.0e-200]))
            .collect();
        let tiny_truth = [50.0e-200_f64, 50.0e-200];
        let mut tiny_arrivals: Vec<f64> = tiny_sensors
            .iter()
            .map(|s| {
                libm::hypot(
                    tiny_truth[0] - s.position_m[0],
                    tiny_truth[1] - s.position_m[1],
                )
            })
            .collect();
        tiny_arrivals[4] += 1.0e-200;
        let tiny_guess = closed_form_initial_guess(
            &tiny_sensors,
            &tiny_arrivals,
            1.0,
            SourceSolveMode::Tdoa {
                reference_sensor: 0,
            },
        )
        .expect("tiny-coordinate TDOA seed");
        assert!(
            (tiny_guess.position_m[0] - tiny_truth[0]).abs() < 2.0e-200
                && (tiny_guess.position_m[1] - tiny_truth[1]).abs() < 2.0e-200,
            "tiny TDOA pos={:?}",
            tiny_guess.position_m
        );
        assert!(
            tiny_guess.residual_rms_s > 1.0e-202 && tiny_guess.residual_rms_s < 1.0e-199,
            "tiny TDOA rms={:e}",
            tiny_guess.residual_rms_s
        );
    }

    #[test]
    fn a_midpoint_in_128_bits_has_the_bits_of_the_exact_rational() {
        let mut state = 3_u64;
        let mut bits = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut taken = 0;
        for case in 0..60_000 {
            // Coordinates of one array, of far apart scales, and any bits.
            let mut value = || {
                let x = f64::from_bits(bits());
                let scale = [0, 40, 2000][case % 3];
                let exponent = 1023 - scale / 2 + bits() % (scale + 3);
                let x = f64::from_bits((x.to_bits() & !(0x7ff << 52)) | (exponent << 52));
                match bits() % 8 {
                    0 => 0.0,
                    1 => f64::from_bits(x.to_bits() & (!0 << 40)),
                    2 => f64::from_bits(1.5_f64.to_bits() + bits() % 4),
                    _ => x,
                }
            };
            let (position, a, b) = (value(), value(), value());
            let exact = [position, a, b].map(|x| BigRational::from_float(x).unwrap());
            let exact = (&exact[0] + (&exact[1] + &exact[2]) / BigRational::from_integer(2.into()))
                .to_f64()
                .unwrap();
            assert_eq!(add_midpoint(position, a, b).to_bits(), exact.to_bits());
            taken += usize::from(add_midpoint_i128(position, a, b).is_some());
        }
        assert!((20_000..55_000).contains(&taken), "{taken}");
    }

    /// Events that are solved between events that fail for reasons of their own.
    fn mixed_events(sensors: &[Sensor]) -> Vec<Vec<f64>> {
        let mut events: Vec<Vec<f64>> = (0..40)
            .map(|i| {
                let shift = f64::from(i);
                arrivals(
                    sensors,
                    &[12.0 + 7.0 * shift, 90.0 - 3.0 * shift],
                    0.25 * shift,
                    343.0,
                )
            })
            .collect();
        events[3].pop();
        events[8][1] = f64::NAN;
        events[13].clear();
        events[21] = vec![1.0e200, -1.0e200, 3.0e200, 0.0, 1.0];
        events[30][4] += 0.5;
        events
    }

    #[test]
    fn batch_rows_are_the_single_solves_bit_for_bit() {
        let sensors = [
            [0.0, 0.0],
            [410.0, 5.0],
            [395.0, 300.0],
            [-10.0, 320.0],
            [180.0, 140.0],
        ]
        .map(Sensor::new);
        let events = mixed_events(&sensors);
        let mut configs = vec![SourceLocateConfig::default(); 4];
        configs[1].include_influence = false;
        configs[2].options.mode = SourceSolveMode::Tdoa {
            reference_sensor: 2,
        };
        // A fault of the shared arguments.
        configs[3].options.timing_sigma_s = -1.0;
        for (case, config) in configs.iter().enumerate() {
            // `Debug` writes a binary64 number so that it reads back to the same bits.
            let single: Vec<String> = events
                .iter()
                .map(|times| format!("{:?}", locate_source_with(&sensors, times, 343.0, config)))
                .collect();
            let failed = single.iter().filter(|row| row.starts_with("Err")).count();
            if case == 3 {
                assert_eq!(failed, events.len());
            } else {
                assert!(
                    (3..10).contains(&failed),
                    "{failed} rows failed in case {case}"
                );
            }
            let rows =
                |batch: Vec<Result<SourceSolution, SourceLocalizationError>>| -> Vec<String> {
                    batch.iter().map(|row| format!("{row:?}")).collect()
                };
            assert_eq!(
                rows(locate_source_batch_serial(&sensors, &events, 343.0, config)),
                single
            );
            assert_eq!(
                rows(locate_source_batch_parallel(
                    &sensors, &events, 343.0, config
                )),
                single
            );
            #[cfg(feature = "parallel")]
            for threads in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let batch =
                    pool.install(|| locate_source_batch_parallel(&sensors, &events, 343.0, config));
                assert_eq!(rows(batch), single, "{threads} threads");
            }
        }
        let none: [&[f64]; 0] = [];
        assert!(locate_source_batch_serial(&[], &none, 0.0, &configs[0]).is_empty());
        assert!(locate_source_batch_parallel(&[], &none, 0.0, &configs[0]).is_empty());
    }
}
