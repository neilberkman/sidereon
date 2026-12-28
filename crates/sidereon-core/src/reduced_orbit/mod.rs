//! Compact mean-element orbit approximation for fast position prediction.
//!
//! This is a **fitted, approximate** model of a satellite's motion - a small
//! set of mean elements that reproduce a position track over a window for
//! caching, transport, and visibility prediction. It is **not** orbit
//! determination: it discards short-period structure and is calibrated about the
//! residual it leaves behind (`rms_m`, `max_m`, and a source-backed drift
//! evaluation).
//!
//! Two models are available, selected at fit time via [`Model`]:
//!
//! - [`Model::CircularSecular`] (the default) - a circular orbit whose plane
//!   precesses at a constant nodal rate. Best for near-circular orbits
//!   (Galileo).
//! - [`Model::EccentricSecular`] - adds a nonsingular eccentricity so the
//!   radial `a·e` signal (~hundreds of km for GPS/BeiDou) is reproduced, while
//!   degrading smoothly to the circular case as `e -> 0`.
//!
//! # Model: `circular_secular`
//!
//! A circular orbit (eccentricity fixed at zero) whose plane precesses at a
//! constant nodal rate. The state is six mean elements plus an epoch:
//!
//! - semi-major axis `a`,
//! - inclination `i`,
//! - right ascension of the ascending node at epoch `raan0` and its rate
//!   `raan_rate`,
//! - argument of latitude at epoch `arg_lat0` and mean motion `n`.
//!
//! At an offset `dt = t - t0` the angles advance linearly,
//!
//! ```text
//! u(t)    = arg_lat0 + n * dt
//! raan(t) = raan0    + raan_rate * dt
//! e       = 0
//! ```
//!
//! and the inertial (GCRS) position is the in-plane circle rotated by the node
//! and inclination:
//!
//! ```text
//! r_orbit = a * [cos u, sin u, 0]
//! r_gcrs  = Rz(raan) * Rx(i) * r_orbit
//! ```
//!
//! # Model: `eccentric_secular`
//!
//! Adds eccentricity through a **nonsingular** `(h, k)` parameterization so
//! low-eccentricity fits stay well-conditioned and reduce exactly to the
//! circular model as `e -> 0`. The eight free elements are
//!
//! - `a`, `i`, `raan0`, `raan_rate` (as in the circular model),
//! - `h = e·sin ω`, `k = e·cos ω` (eccentricity vector components),
//! - `L0` - the mean argument of latitude at epoch (`ω + M0`),
//! - `n` - mean motion.
//!
//! Derived: `e = sqrt(h² + k²)`, `ω = atan2(h, k)`. At an offset `dt` the model
//! advances the mean argument of latitude linearly and solves Kepler's equation:
//!
//! ```text
//! λ(t) = L0 + n·dt                     # mean argument of latitude
//! M    = λ − ω                         # mean anomaly
//! E − e·sin E = M                      # Kepler (Newton)
//! ν    = atan2(sqrt(1−e²)·sin E, cos E − e)
//! r    = a·(1 − e·cos E)
//! u    = ω + ν                         # argument of latitude
//! r_gcrs = Rz(raan) · Rx(i) · [r·cos u, r·sin u, 0]
//! ```
//!
//! At `e = 0` this is identical to `circular_secular` with `arg_lat0 = L0`
//! (`u -> λ`), which is why the parameterization is nonsingular: no separate
//! `ω`/`M0` split is fitted, and conditioning stays good for near-circular
//! orbits.
//!
//! # Nodal regression seed
//!
//! `raan_rate` is **fitted**, but it is seeded from the J2 secular nodal
//! regression (Vallado, *Fundamentals of Astrodynamics and Applications*, the
//! mean-element secular rate):
//!
//! ```text
//! raan_rate_j2 = -1.5 * n * J2 * (Re / a)^2 * cos(i)
//! ```
//!
//! Both the fitted value and the J2 seed are retained on [`Elements`]
//! ([`Elements::raan_rate_rad_s`] and [`Elements::raan_rate_j2_rad_s`]); the
//! model does not claim to be a pure J2 propagation, only J2-seeded.
//!
//! # Frames and units
//!
//! Internally the fit and evaluation work in **GCRS**, kilometers, seconds.
//! Input samples are ITRF/IGS ECEF in **meters** (the SP3 convention); each is
//! converted to GCRS via the core IAU transform before fitting. Position output
//! is returned in **meters**, in ECEF by default or GCRS on request. ECEF
//! velocity includes the Earth-rotation (transport) term.

use crate::astro::constants::time::{SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE};
use crate::astro::constants::{J2_EARTH, MU_EARTH, RE_EARTH};
use crate::astro::frames::transforms::{
    gcrs_to_itrs_compute, gcrs_to_itrs_matrix, itrs_to_gcrs_compute, mat3_vec3_mul_unchecked,
    teme_to_gcrs_compute, FrameTransformError, TemeStateKm, Ut1Gate,
};
use crate::astro::math::least_squares::{self, NetlibNumerics, SolveOptions};
use crate::astro::math::vec3::{cross3_ref as cross, norm3_ref as norm};
use crate::astro::sgp4::{JulianDate, Satellite};
use crate::astro::time::civil::{civil_from_julian_day_number, split_julian_date};
use crate::astro::time::exact::ExactSeconds;
use crate::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use crate::astro::time::scales::{julian_day_number, validate_scale_label, TimeScales};
use crate::astro::time::{Validated, ValidityMode};

use crate::constants::{M_PER_KM, OMEGA_E_DOT_RAD_S};
use crate::sample_grid::{reserved, try_push, DEFAULT_LIST_BYTES};
use crate::sp3::Sp3;
use crate::tolerances::{
    ECCENTRICITY_ZERO_EPS, REDUCED_ORBIT_KEPLER_STEP_EPS_RAD, REDUCED_ORBIT_SOLVER_TOL,
    VECTOR_NORM_ZERO_EPS,
};
use crate::validate;
use crate::GnssSatelliteId;

mod time;
pub use time::CalendarEpoch;
use time::{dt_seconds, exact_tt_seconds};

/// Minimum number of samples the fitter accepts. The circular model solves five
/// free elements and the eccentric model eight; each ECEF sample contributes
/// three residuals, so four well-spread samples (twelve residuals) is the floor.
/// Below this the geometry seed and refinement are unreliable.
pub const MIN_SAMPLES: usize = 4;

/// Which mean-element model the fit and evaluation use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Model {
    /// Circular orbit, eccentricity fixed at zero. Best for near-circular
    /// orbits; the default.
    #[default]
    CircularSecular,
    /// Eccentric orbit via a nonsingular `(h, k)` parameterization. Reproduces
    /// the radial `a·e` signal and degrades to the circular case as `e -> 0`.
    EccentricSecular,
}

/// One fitting/drift truth sample: an epoch and an ECEF (ITRF) position in
/// meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EcefSample {
    /// The sample epoch.
    pub epoch: CalendarEpoch,
    /// ECEF X in meters.
    pub x_m: f64,
    /// ECEF Y in meters.
    pub y_m: f64,
    /// ECEF Z in meters.
    pub z_m: f64,
}

impl EcefSample {
    /// Construct a sample from an epoch and ECEF meter components.
    pub const fn new(epoch: CalendarEpoch, x_m: f64, y_m: f64, z_m: f64) -> Self {
        Self {
            epoch,
            x_m,
            y_m,
            z_m,
        }
    }
}

/// The fitted mean elements plus the kept J2 seed.
///
/// Lengths are meters, angles radians, rates radians-or-meters per second. The
/// `raan_rate` is the fitted value; `raan_rate_j2` is the J2 nodal-regression
/// seed it started from (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Elements {
    /// Which model these elements belong to.
    pub model: Model,
    /// Reference epoch `t0`; all linear angle advances are measured from here.
    pub epoch: CalendarEpoch,
    /// Semi-major axis `a` in meters.
    pub a_m: f64,
    /// Eccentricity. `0.0` for the circular model; `sqrt(h² + k²)` for the
    /// eccentric model.
    pub e: f64,
    /// Inclination `i` in radians.
    pub i_rad: f64,
    /// Right ascension of the ascending node at `t0`, radians.
    pub raan_rad: f64,
    /// Fitted nodal regression rate, radians per second.
    pub raan_rate_rad_s: f64,
    /// J2 nodal-regression seed for `raan_rate`, radians per second.
    pub raan_rate_j2_rad_s: f64,
    /// Argument of latitude at `t0`, radians. For the circular model this is
    /// `arg_lat0`; for the eccentric model it is `L0 = ω + M0`, the mean
    /// argument of latitude at epoch (equal to `arg_lat0` at `e = 0`).
    pub arg_lat_rad: f64,
    /// Mean motion `n`, radians per second.
    pub mean_motion_rad_s: f64,
    /// Eccentricity vector component `h = e·sin ω`. Zero for the circular model.
    pub h: f64,
    /// Eccentricity vector component `k = e·cos ω`. Zero for the circular model.
    pub k: f64,
    /// Argument of perigee `ω = atan2(h, k)`, radians. Zero for the circular
    /// model (where it is undefined).
    pub arg_perigee_rad: f64,
}

/// Residual statistics from a fit, in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitStats {
    /// Root-mean-square GCRS position residual over the samples, meters.
    pub rms_m: f64,
    /// Maximum GCRS position residual over the samples, meters.
    pub max_m: f64,
    /// Number of samples used in the fit.
    pub n_samples: usize,
}

/// A fitted model: elements plus the residual statistics of the fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReducedOrbit {
    /// The fitted mean elements.
    pub elements: Elements,
    /// Residual statistics of the fit.
    pub stats: FitStats,
}

/// Which reference frame a position/velocity result is expressed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    /// Inertial GCRS (ECI).
    Gcrs,
    /// Earth-fixed ITRF/IGS ECEF.
    Ecef,
}

/// A per-epoch drift entry: the model-vs-truth position error at one epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftEntry {
    /// The epoch evaluated.
    pub epoch: CalendarEpoch,
    /// Position error magnitude (model minus truth), meters.
    pub error_m: f64,
}

/// The result of a source-backed drift evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct DriftReport {
    /// Per-epoch errors, in input order.
    pub per_epoch: Vec<DriftEntry>,
    /// Maximum error over the horizon, meters.
    pub max_m: f64,
    /// Root-mean-square error over the horizon, meters.
    pub rms_m: f64,
    /// The first epoch at which the error crosses the requested threshold, or
    /// `None` if it never does over the supplied horizon.
    pub threshold_horizon: Option<CalendarEpoch>,
    /// Index into [`DriftReport::per_epoch`] of the first entry whose error
    /// crosses the threshold, or `None` if it never does. This is the same
    /// crossing as [`DriftReport::threshold_horizon`] expressed as plain data, so
    /// a binding can marshal the threshold (and look the epoch up in `per_epoch`)
    /// without fabricating a placeholder epoch when there is no crossing.
    pub threshold_index: Option<usize>,
}

/// Source used by source-backed reduced-orbit fit and drift drivers.
#[derive(Debug, Clone, Copy)]
pub enum ReducedOrbitSource<'a> {
    /// Precise SP3 product plus the satellite to sample.
    Sp3 {
        /// Product queried at each generated epoch; its header time scale
        /// determines the scale used for sampling. An epoch without a position
        /// is an error of the drivers.
        product: &'a Sp3,
        /// GNSS ID passed to the product position lookup for every generated
        /// epoch.
        satellite: GnssSatelliteId,
    },
    /// Initialized SGP4 satellite sampled in UTC.
    Sgp4 {
        /// Satellite propagated at each generated UTC epoch. An epoch SGP4
        /// refuses is an error of the drivers.
        satellite: &'a Satellite,
    },
}

/// Most cadence steps a source-backed driver generates by default, 2^31: two
/// thousand years at one step in 30 s.
///
/// The list of the steps takes 64 GiB of memory at this length. On targets with
/// 32-bit addresses the number is 2^25, at 1 GiB. The options of each driver take
/// another number.
pub const DEFAULT_MAX_SOURCE_STEPS: u64 =
    DEFAULT_LIST_BYTES / core::mem::size_of::<CalendarEpoch>() as u64;

/// Sampling window and cadence for source-backed reduced-orbit drivers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReducedOrbitSourceSampling {
    /// Start epoch validated in the source time scale and used as the first
    /// generated step and the lower bound for piecewise fitting.
    pub t0: CalendarEpoch,
    /// End epoch validated in the source time scale and used to bound generated
    /// steps and piecewise fitting coverage.
    pub t1: CalendarEpoch,
    /// Finite positive cadence in seconds. Generated offsets are rounded to
    /// whole seconds before conversion back to calendar epochs.
    pub cadence_s: f64,
}

impl ReducedOrbitSourceSampling {
    /// Store the sampling endpoints and cadence for a source driver.
    pub const fn new(t0: CalendarEpoch, t1: CalendarEpoch, cadence_s: f64) -> Self {
        Self { t0, t1, cadence_s }
    }
}

/// Options for [`fit_reduced_orbit_source`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ReducedOrbitSourceFitOptions {
    /// Sampling configuration used to produce source samples before fitting.
    pub sampling: ReducedOrbitSourceSampling,
    /// Model passed to [`fit_with_model`] after source sampling.
    pub model: Model,
    /// Most cadence steps to generate, [`DEFAULT_MAX_SOURCE_STEPS`] by default.
    /// A window with more is refused with
    /// [`ReducedOrbitSourceError::InvalidCadence`] before the source is read.
    pub max_steps: u64,
}

impl ReducedOrbitSourceFitOptions {
    /// Build reduced-orbit fit options from the sampling and model choices.
    #[must_use]
    pub const fn new(sampling: ReducedOrbitSourceSampling, model: Model) -> Self {
        Self {
            sampling,
            model,
            max_steps: DEFAULT_MAX_SOURCE_STEPS,
        }
    }

    /// Set [`Self::max_steps`].
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u64) -> Self {
        self.max_steps = max_steps;
        self
    }
}

/// Options for [`drift_reduced_orbit_source`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ReducedOrbitSourceDriftOptions {
    /// Sampling configuration used to produce truth samples for drift
    /// evaluation.
    pub sampling: ReducedOrbitSourceSampling,
    /// Meter threshold passed to [`drift`] or [`piecewise_drift`]; the first
    /// error strictly greater than it is recorded as the crossing.
    pub threshold_m: f64,
    /// Most cadence steps to generate, [`DEFAULT_MAX_SOURCE_STEPS`] by default.
    /// A window with more is refused with
    /// [`ReducedOrbitSourceError::InvalidCadence`] before the source is read.
    pub max_steps: u64,
}

impl ReducedOrbitSourceDriftOptions {
    /// Build reduced-orbit drift options from the sampling and required error
    /// threshold.
    #[must_use]
    pub const fn new(sampling: ReducedOrbitSourceSampling, threshold_m: f64) -> Self {
        Self {
            sampling,
            threshold_m,
            max_steps: DEFAULT_MAX_SOURCE_STEPS,
        }
    }

    /// Set [`Self::max_steps`].
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u64) -> Self {
        self.max_steps = max_steps;
        self
    }
}

/// Options for [`fit_piecewise_reduced_orbit_source`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PiecewiseOrbitSourceFitOptions {
    /// Sampling configuration used to produce source samples; its endpoints
    /// become the requested piecewise coverage bounds.
    pub sampling: ReducedOrbitSourceSampling,
    /// Model passed to [`fit_piecewise`] for every segment.
    pub model: Model,
    /// Requested segment length in seconds; it is validated, rounded to an
    /// integer, and used to tile the piecewise coverage.
    pub segment_s: f64,
    /// Most cadence steps to generate, [`DEFAULT_MAX_SOURCE_STEPS`] by default.
    /// A window with more is refused with
    /// [`ReducedOrbitSourceError::InvalidCadence`] before the source is read.
    pub max_steps: u64,
}

impl PiecewiseOrbitSourceFitOptions {
    /// Build piecewise-fit options from the sampling, model, and segment length.
    #[must_use]
    pub const fn new(sampling: ReducedOrbitSourceSampling, model: Model, segment_s: f64) -> Self {
        Self {
            sampling,
            model,
            segment_s,
            max_steps: DEFAULT_MAX_SOURCE_STEPS,
        }
    }

    /// Set [`Self::max_steps`].
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u64) -> Self {
        self.max_steps = max_steps;
        self
    }
}

/// A source-backed single-model fit and its sampling metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedOrbitSourceFit {
    /// [`ReducedOrbit`] returned by [`fit_with_model`] from the sampled source
    /// positions.
    pub orbit: ReducedOrbit,
    /// Number of cadence steps, each of which gave a position.
    pub requested_samples: usize,
}

/// A source-backed single-model drift report and its sampling metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ReducedOrbitSourceDrift {
    /// Report produced by [`drift`] or [`piecewise_drift`] over the sampled
    /// source positions.
    pub report: DriftReport,
    /// Number of cadence steps, each of which gave a position.
    pub requested_samples: usize,
}

/// A source-backed piecewise fit and its sampling metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewiseOrbitSourceFit {
    /// [`PiecewiseOrbit`] returned by [`fit_piecewise`] from the sampled source
    /// positions.
    pub orbit: PiecewiseOrbit,
    /// Number of cadence steps, each of which gave a position.
    pub requested_samples: usize,
}

/// One cadence step of [`sample_reduced_orbit_source_steps`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ReducedOrbitSourceStep {
    /// Epoch of the step in the time scale of the source.
    pub epoch: CalendarEpoch,
    /// The position of the source at the epoch, or why it has none.
    pub outcome: Result<EcefSample, ReducedOrbitSourceStepError>,
}

/// Why a source has no position at one cadence step.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ReducedOrbitSourceStepError {
    /// The label of the step names no instant: UTC skipped the last 0.05 s of
    /// 1961-07-31 and the last 0.1 s of 1968-01-31.
    #[error("the label of the step names no instant")]
    NoInstant,
    /// The SP3 product has no position of the satellite at the epoch.
    #[error("SP3 position: {0}")]
    Sp3(crate::Error),
    /// SGP4 refused the epoch.
    #[error("SGP4 propagation: {0}")]
    Sgp4(crate::astro::sgp4::Error),
    /// The SGP4 state has no conversion to the Earth-fixed frame.
    #[error("frame conversion: {0}")]
    Frame(FrameTransformError),
}

/// Error returned by source-backed reduced-orbit drivers.
#[derive(Debug, Clone)]
pub enum ReducedOrbitSourceError {
    /// The source span is non-finite or non-positive, or the truncated cadence
    /// count is non-finite or negative.
    InvalidWindow,
    /// The requested source cadence is non-finite or not positive, or it gives
    /// more steps than the options allow or the memory holds.
    InvalidCadence,
    /// The requested segment length is non-finite, non-positive, rounds below
    /// one second, or exceeds the `i64` range.
    InvalidSegment,
    /// No usable source positions remained for a source-driver drift path.
    TooFewSamples {
        /// Number of usable sampled positions; the empty-source paths set this
        /// to zero.
        got: usize,
        /// Minimum usable positions required by the source-driver drift path;
        /// the empty-source paths set this to one.
        required: usize,
    },
    /// A single-model fit, evaluation, or source-epoch validation failed, or the
    /// source has no position at one of the steps
    /// ([`ReducedOrbitError::InvalidInput`] with the field `source`).
    Reduced(ReducedOrbitError),
    /// A piecewise fit or piecewise drift evaluation failed.
    Piecewise(PiecewiseOrbitError),
}

impl core::fmt::Display for ReducedOrbitSourceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidWindow => write!(f, "invalid reduced-orbit source window"),
            Self::InvalidCadence => write!(f, "invalid reduced-orbit source cadence"),
            Self::InvalidSegment => write!(f, "invalid reduced-orbit source segment"),
            Self::TooFewSamples { got, required } => {
                write!(f, "only {got} source samples; need at least {required}")
            }
            Self::Reduced(error) => write!(f, "{error}"),
            Self::Piecewise(error) => write!(f, "{error:?}"),
        }
    }
}

impl std::error::Error for ReducedOrbitSourceError {}

/// One fitted segment in a piecewise reduced-orbit model.
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewiseSegment {
    /// Inclusive segment start.
    pub t0: CalendarEpoch,
    /// Exclusive segment end, except for the final segment where it is inclusive.
    pub t1: CalendarEpoch,
    /// Fitted reduced-orbit model for this segment.
    pub orbit: ReducedOrbit,
}

/// A long span represented by contiguous independently-fitted reduced-orbit segments.
#[derive(Debug, Clone, PartialEq)]
pub struct PiecewiseOrbit {
    /// Model fitted in every segment.
    pub model: Model,
    /// Advertised coverage start.
    pub t0: CalendarEpoch,
    /// Advertised coverage end, inclusive for the final segment.
    pub t1: CalendarEpoch,
    /// Rounded segment length used to tile the requested window, seconds.
    pub segment_s: i64,
    /// Contiguous fitted segments.
    pub segments: Vec<PiecewiseSegment>,
}

/// Errors from fitting or evaluating a reduced orbit.
#[derive(Debug, Clone)]
pub enum ReducedOrbitError {
    /// Fewer samples were supplied than the fit requires.
    TooFewSamples {
        /// The number of samples supplied.
        got: usize,
        /// The minimum number required ([`MIN_SAMPLES`]).
        required: usize,
    },
    /// The fit window is empty or inverted (`t1 <= t0`), or all samples share an
    /// epoch so no rate can be resolved.
    InvalidWindow,
    /// The samples are collinear or coincident, so the orbital plane normal is
    /// undefined and the seed cannot be built.
    SingularPlaneFit,
    /// The orbit is near-equatorial (`i ~ 0`): the ascending node, and hence
    /// `raan`, is undefined.
    RaanAmbiguous,
    /// The least-squares refinement hit a rank-deficient Jacobian.
    Singular(least_squares::SolveError),
    /// The least-squares refinement did not reach a stopping tolerance within
    /// the evaluation budget.
    FitDidNotConverge,
    /// A public evaluation input was non-finite or outside the model domain.
    InvalidInput {
        /// Input field name.
        field: &'static str,
        /// Human-readable validation failure.
        reason: &'static str,
    },
    /// Converting or evaluating in ECEF read UT1 at an instant outside the UT1
    /// table under [`ValidityMode::Strict`].
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
}

impl core::fmt::Display for ReducedOrbitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ReducedOrbitError::TooFewSamples { got, required } => {
                write!(f, "only {got} samples; need at least {required}")
            }
            ReducedOrbitError::InvalidWindow => {
                write!(f, "the fit window is empty, inverted, or has no time span")
            }
            ReducedOrbitError::SingularPlaneFit => {
                write!(
                    f,
                    "samples are collinear or coincident; orbital plane undefined"
                )
            }
            ReducedOrbitError::RaanAmbiguous => {
                write!(f, "near-equatorial orbit; ascending node (raan) undefined")
            }
            ReducedOrbitError::Singular(e) => write!(f, "degenerate fit geometry: {e}"),
            ReducedOrbitError::FitDidNotConverge => {
                write!(f, "least-squares refinement did not converge")
            }
            ReducedOrbitError::InvalidInput { field, reason } => {
                write!(f, "invalid reduced-orbit input {field}: {reason}")
            }
            ReducedOrbitError::Ut1OutsideCoverage(reason) => {
                write!(f, "reduced orbit reads UT1 outside the table: {reason}")
            }
        }
    }
}

impl std::error::Error for ReducedOrbitError {}

impl From<least_squares::SolveError> for ReducedOrbitError {
    fn from(e: least_squares::SolveError) -> Self {
        ReducedOrbitError::Singular(e)
    }
}

/// Errors from fitting or evaluating a piecewise reduced orbit.
#[derive(Debug, Clone)]
pub enum PiecewiseOrbitError {
    /// Segment length is missing, non-positive, or rounds below one second.
    InvalidSegment,
    /// Query epoch is outside the piecewise model coverage.
    OutOfRange,
    /// A fit/drift operation did not have enough samples for the requested step.
    TooFewSamples {
        /// The number of usable samples supplied.
        got: usize,
        /// The minimum number required.
        required: usize,
    },
    /// The underlying single-segment model returned an error.
    Reduced(ReducedOrbitError),
}

impl From<ReducedOrbitError> for PiecewiseOrbitError {
    fn from(e: ReducedOrbitError) -> Self {
        PiecewiseOrbitError::Reduced(e)
    }
}

/// Near-equatorial threshold (radians) below which `raan` is treated as
/// undefined.
const MIN_INCLINATION_RAD: f64 = 1.0e-3;

/// Relative floor on the averaged plane-normal magnitude, scaled by `a_km^2`
/// (the cross product of two position vectors scales as `r^2 ~ a^2`). A normal
/// below this is treated as a vanishing cross product from collinear/coincident
/// samples, i.e. a singular plane fit.
const PLANE_NORMAL_SINGULAR_REL_EPS: f64 = 1.0e-9;

// ---------------------------------------------------------------------------
// Element evaluation (GCRS), kilometers internally.
// ---------------------------------------------------------------------------

/// Free parameters in fit order: `[a_km, i, raan0, raan_rate, arg_lat0, n]`.
/// Eccentricity is held at zero and is not a free parameter.
const N_PARAMS: usize = 6;

/// Map a normalized fit vector back to physical parameters
/// `[a_km, i, raan0, raan_rate, arg_lat0, n]`. `a` is carried in units of the
/// seed semi-major axis and the two rates as the angle swept across the window
/// (`rate * window`), so the solver sees comparably scaled columns.
fn unscale_params(x: &[f64], a_scale: f64, rate_scale: f64) -> [f64; N_PARAMS] {
    [
        x[0] * a_scale,
        x[1],
        x[2],
        x[3] / rate_scale,
        x[4],
        x[5] / rate_scale,
    ]
}

/// Free parameters of the eccentric model, in fit order:
/// `[a_km, i, raan0, raan_rate, h, k, L0, n]`.
const N_PARAMS_ECC: usize = 8;

/// Map a normalized eccentric fit vector back to physical parameters
/// `[a_km, i, raan0, raan_rate, h, k, L0, n]`. The same normalization as the
/// circular model: `a` in units of the seed axis, the two rates as swept angle.
/// `h` and `k` are unscaled - at unit magnitude they perturb the position at the
/// `~a` kilometre level, comparable to the angle columns.
fn unscale_params_ecc(x: &[f64], a_scale: f64, rate_scale: f64) -> [f64; N_PARAMS_ECC] {
    [
        x[0] * a_scale,
        x[1],
        x[2],
        x[3] / rate_scale,
        x[4],
        x[5],
        x[6],
        x[7] / rate_scale,
    ]
}

/// Solve Kepler's equation `E − e·sin E = M` for the eccentric anomaly `E`
/// (radians) by Newton's method. `e < 1`. `M` is wrapped to `[0, 2π)` for
/// conditioning; the GNSS eccentricities here (`e ~ 0.01-0.17`) converge in a
/// few iterations.
fn solve_kepler(m: f64, e: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let m = m.rem_euclid(two_pi);
    let mut ee = if e < 0.8 { m } else { std::f64::consts::PI };
    for _ in 0..30 {
        let f = ee - e * libm::sin(ee) - m;
        let fp = 1.0 - e * libm::cos(ee);
        let d = f / fp;
        ee -= d;
        if d.abs() < REDUCED_ORBIT_KEPLER_STEP_EPS_RAD {
            break;
        }
    }
    ee
}

/// Evaluate the GCRS position (kilometers) of the `eccentric_secular` model from
/// a parameter vector `[a_km, i, raan0, raan_rate, h, k, L0, n]` at offset `dt`.
fn eval_gcrs_km_ecc(p: &[f64], dt: f64) -> [f64; 3] {
    let a = p[0];
    let i = p[1];
    let raan = p[2] + p[3] * dt;
    let h = p[4];
    let k = p[5];
    let lambda = p[6] + p[7] * dt;

    let e = (h * h + k * k).sqrt();
    if e < ECCENTRICITY_ZERO_EPS {
        // Circular fast path: u -> lambda, exactly the circular model.
        return eval_gcrs_km(&[a, i, p[2], p[3], p[6], p[7]], dt);
    }
    let omega = libm::atan2(h, k);
    let mm = lambda - omega;
    let big_e = solve_kepler(mm, e);
    let (se, ce) = (libm::sin(big_e), libm::cos(big_e));
    let r = a * (1.0 - e * ce);
    let nu = libm::atan2(((1.0 - e * e).sqrt()) * se, ce - e);
    let u = omega + nu;

    rotate_in_plane_km([r * libm::cos(u), r * libm::sin(u)], i, raan)
}

/// Rotate an in-plane (node-aligned) 2-vector `[x, y]` km by `Rx(i)` then
/// `Rz(raan)` into GCRS, matching the circular model's outer rotation.
fn rotate_in_plane_km(xy: [f64; 2], i: f64, raan: f64) -> [f64; 3] {
    let (si, ci) = (libm::sin(i), libm::cos(i));
    let (sr, cr) = (libm::sin(raan), libm::cos(raan));
    let x1 = xy[0];
    let y1 = xy[1] * ci;
    let z1 = xy[1] * si;
    [cr * x1 - sr * y1, sr * x1 + cr * y1, z1]
}

/// Analytic GCRS velocity (km/s) of the `eccentric_secular` model at offset `dt`.
/// Derivative of [`eval_gcrs_km_ecc`] with respect to time (`ω`, `e` constant,
/// `dM/dt = n`, `dRaan/dt = raan_rate`).
fn eval_gcrs_velocity_km_s_ecc(p: &[f64], dt: f64) -> [f64; 3] {
    let a = p[0];
    let i = p[1];
    let raan_rate = p[3];
    let h = p[4];
    let k = p[5];
    let n = p[7];
    let raan = p[2] + raan_rate * dt;
    let lambda = p[6] + n * dt;

    let e = (h * h + k * k).sqrt();
    if e < ECCENTRICITY_ZERO_EPS {
        return eval_gcrs_velocity_km_s(&[a, i, p[2], p[3], p[6], p[7]], dt);
    }
    let omega = libm::atan2(h, k);
    let mm = lambda - omega;
    let big_e = solve_kepler(mm, e);
    let (se, ce) = (libm::sin(big_e), libm::cos(big_e));
    // dE/dt from differentiating Kepler: (1 - e cos E) Edot = dM/dt = n.
    let edot = n / (1.0 - e * ce);
    let beta = (1.0 - e * e).sqrt();

    // Perifocal position/velocity (x toward perigee).
    let x_pf = a * (ce - e);
    let y_pf = a * beta * se;
    let xdot_pf = -a * se * edot;
    let ydot_pf = a * beta * ce * edot;

    // Rotate the perifocal frame into the node-aligned in-plane frame by ω.
    let (so, co) = (libm::sin(omega), libm::cos(omega));
    let x1 = co * x_pf - so * y_pf;
    let y1 = so * x_pf + co * y_pf;
    let dx1 = co * xdot_pf - so * ydot_pf;
    let dy1 = so * xdot_pf + co * ydot_pf;

    // Apply Rx(i) then Rz(raan) with the raan_rate coupling, exactly as the
    // circular velocity does (only the in-plane inputs differ).
    let (si, ci) = (libm::sin(i), libm::cos(i));
    let (sr, cr) = (libm::sin(raan), libm::cos(raan));
    let y1i = y1 * ci;
    let dy1i = dy1 * ci;

    let vx = cr * dx1 - sr * dy1i + raan_rate * (-sr * x1 - cr * y1i);
    let vy = sr * dx1 + cr * dy1i + raan_rate * (cr * x1 - sr * y1i);
    let vz = dy1 * si;
    [vx, vy, vz]
}

/// Evaluate the GCRS position (kilometers) of the `circular_secular` model from
/// a parameter vector at offset `dt` seconds from epoch.
fn eval_gcrs_km(p: &[f64], dt: f64) -> [f64; 3] {
    let a = p[0];
    let i = p[1];
    let raan = p[2] + p[3] * dt;
    let u = p[4] + p[5] * dt;

    // In-plane circle.
    let (su, cu) = (libm::sin(u), libm::cos(u));
    let xp = a * cu;
    let yp = a * su;

    // Rotate by inclination about x, then by raan about z.
    let (si, ci) = (libm::sin(i), libm::cos(i));
    let (sr, cr) = (libm::sin(raan), libm::cos(raan));

    // Rx(i) * [xp, yp, 0] = [xp, yp*ci, yp*si]
    let x1 = xp;
    let y1 = yp * ci;
    let z1 = yp * si;

    // Rz(raan) * [x1, y1, z1]
    [cr * x1 - sr * y1, sr * x1 + cr * y1, z1]
}

/// Analytic GCRS velocity (km/s) of the model at offset `dt`. Derivative of
/// [`eval_gcrs_km`] with respect to time.
fn eval_gcrs_velocity_km_s(p: &[f64], dt: f64) -> [f64; 3] {
    let a = p[0];
    let i = p[1];
    let raan_rate = p[3];
    let n = p[5];
    let raan = p[2] + raan_rate * dt;
    let u = p[4] + n * dt;

    let (su, cu) = (libm::sin(u), libm::cos(u));
    let (si, ci) = (libm::sin(i), libm::cos(i));
    let (sr, cr) = (libm::sin(raan), libm::cos(raan));

    let xp = a * cu;
    let yp = a * su;
    // d/dt of in-plane position.
    let dxp = -a * su * n;
    let dyp = a * cu * n;

    // Position in the inclined-but-not-yet-noded frame.
    let x1 = xp;
    let y1 = yp * ci;
    // Its time derivative (i constant).
    let dx1 = dxp;
    let dy1 = dyp * ci;

    // r_gcrs = Rz(raan) * [x1, y1, z1]; differentiate including dRaan/dt.
    // d/dt(cr) = -sr*raan_rate, d/dt(sr) = cr*raan_rate.
    let vx = cr * dx1 - sr * dy1 + raan_rate * (-sr * x1 - cr * y1);
    let vy = sr * dx1 + cr * dy1 + raan_rate * (cr * x1 - sr * y1);
    let vz = dyp * si;
    [vx, vy, vz]
}

// ---------------------------------------------------------------------------
// Seed extraction.
// ---------------------------------------------------------------------------

struct GcrsSample {
    dt: f64,
    r_km: [f64; 3],
}

/// Build the seed parameter vector from GCRS samples.
fn seed_params(samples: &[GcrsSample]) -> Result<[f64; N_PARAMS], ReducedOrbitError> {
    // Mean radius -> a.
    let a_km = samples.iter().map(|s| norm(&s.r_km)).sum::<f64>() / samples.len() as f64;
    if !a_km.is_finite() || a_km <= 0.0 {
        return Err(ReducedOrbitError::SingularPlaneFit);
    }

    // Averaged plane normal from consecutive cross products.
    let mut h = [0.0_f64; 3];
    for w in samples.windows(2) {
        let c = cross(&w[0].r_km, &w[1].r_km);
        h[0] += c[0];
        h[1] += c[1];
        h[2] += c[2];
    }
    let hn = norm(&h);
    if !hn.is_finite() || hn <= a_km * a_km * PLANE_NORMAL_SINGULAR_REL_EPS {
        // Cross products vanish: collinear/coincident samples.
        return Err(ReducedOrbitError::SingularPlaneFit);
    }
    let hhat = [h[0] / hn, h[1] / hn, h[2] / hn];

    // Inclination from the normal's z component.
    let i = libm::acos(hhat[2].clamp(-1.0, 1.0));
    if i < MIN_INCLINATION_RAD || (std::f64::consts::PI - i) < MIN_INCLINATION_RAD {
        return Err(ReducedOrbitError::RaanAmbiguous);
    }

    // RAAN from the node direction n = z_hat x h_hat (points to ascending node).
    let node = [-hhat[1], hhat[0], 0.0];
    let node_n = norm(&node);
    if node_n <= VECTOR_NORM_ZERO_EPS {
        return Err(ReducedOrbitError::RaanAmbiguous);
    }
    let raan0 = libm::atan2(node[1], node[0]);
    let nhat = [node[0] / node_n, node[1] / node_n, 0.0];

    // Argument of latitude of the first sample: angle from the node, measured in
    // the orbit plane (positive toward h x n direction of motion).
    let r0 = &samples[0].r_km;
    let cos_u = (r0[0] * nhat[0] + r0[1] * nhat[1] + r0[2] * nhat[2]) / norm(r0);
    // In-plane "perpendicular to node" axis: h_hat x n_hat.
    let p_axis = cross(&hhat, &nhat);
    let sin_u = (r0[0] * p_axis[0] + r0[1] * p_axis[1] + r0[2] * p_axis[2]) / norm(r0);
    let arg_lat0 = libm::atan2(sin_u, cos_u);

    // Mean motion from the Keplerian relation at the fitted a (km, MU in km^3/s^2).
    let n = (MU_EARTH / (a_km * a_km * a_km)).sqrt();

    // J2 nodal regression seed.
    let raan_rate = raan_rate_j2(n, i, a_km);

    Ok([a_km, i, raan0, raan_rate, arg_lat0, n])
}

/// J2 secular nodal-regression rate (Vallado), radians per second.
/// `a` in kilometers (matching `RE_EARTH`).
fn raan_rate_j2(n: f64, i: f64, a_km: f64) -> f64 {
    let re_over_a = RE_EARTH / a_km;
    -1.5 * n * J2_EARTH * re_over_a * re_over_a * libm::cos(i)
}

// ---------------------------------------------------------------------------
// Fit.
// ---------------------------------------------------------------------------

/// Fit the default `circular_secular` model to ECEF samples, with all epochs
/// interpreted in `scale` (e.g. an SP3 product's GPST).
///
/// `samples` are `(epoch, ECEF meters)`; they are ordered by time, the earliest
/// becomes the model epoch `t0`, each is converted ITRS->GCRS at the correct
/// Earth orientation, and the five free elements (`a`, `i`, `raan0`, `raan_rate`,
/// `arg_lat0`, `n`) are refined to minimize stacked GCRS position residuals.
///
/// Equivalent to [`fit_with_model`] with [`Model::CircularSecular`].
pub fn fit(samples: &[EcefSample], scale: TimeScale) -> Result<ReducedOrbit, ReducedOrbitError> {
    fit_with_model(samples, scale, Model::CircularSecular)
}

/// Fit a chosen [`Model`] to ECEF samples interpreted in `scale`.
///
/// The seed (mean axis, plane normal, node, mean motion, J2 nodal rate) and the
/// normalized Levenberg-Marquardt refinement are shared by both models; the
/// eccentric model adds the `h`, `k` eccentricity-vector columns (seeded at
/// zero) and solves Kepler's equation per residual.
pub fn fit_with_model(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
) -> Result<ReducedOrbit, ReducedOrbitError> {
    fit_with_validity(samples, scale, model, ValidityMode::Strict).map(|validated| validated.value)
}

/// [`fit_with_model`] under an explicit UT1 [`ValidityMode`].
///
/// Converting each sample from ECEF to GCRS reads UT1.
/// [`ValidityMode::Strict`] refuses the fit if any sample lies outside the UT1
/// table; [`ValidityMode::Permissive`] converts them all with the long-term
/// UT1 and reports the first departure in [`Validated::degraded`].
pub fn fit_with_validity(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
    mode: ValidityMode,
) -> Result<Validated<ReducedOrbit>, ReducedOrbitError> {
    let gate = Ut1Gate::new(mode);
    let orbit = fit_with_model_gated(samples, scale, model, &gate)?;
    finish_reduced(&gate, orbit)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FitSolverCounts {
    #[cfg_attr(not(all(test, sidereon_repo_tests)), allow(dead_code))]
    pub status: i32,
    #[cfg_attr(not(all(test, sidereon_repo_tests)), allow(dead_code))]
    pub nfev: usize,
    #[cfg_attr(not(all(test, sidereon_repo_tests)), allow(dead_code))]
    pub njev: usize,
}

#[cfg(all(test, sidereon_repo_tests))]
pub(crate) fn fit_with_model_counts(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
) -> Result<(ReducedOrbit, FitSolverCounts), ReducedOrbitError> {
    let gate = Ut1Gate::new(ValidityMode::Strict);
    match model {
        Model::CircularSecular => fit_circular_with_counts(samples, scale, &gate),
        Model::EccentricSecular => fit_eccentric_with_counts(samples, scale, &gate),
    }
}

fn fit_with_model_gated(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
    gate: &Ut1Gate,
) -> Result<ReducedOrbit, ReducedOrbitError> {
    match model {
        Model::CircularSecular => fit_circular_with_counts(samples, scale, gate).map(|(o, _)| o),
        Model::EccentricSecular => fit_eccentric_with_counts(samples, scale, gate).map(|(o, _)| o),
    }
}

fn fit_circular_with_counts(
    samples: &[EcefSample],
    scale: TimeScale,
    gate: &Ut1Gate,
) -> Result<(ReducedOrbit, FitSolverCounts), ReducedOrbitError> {
    if samples.len() < MIN_SAMPLES {
        return Err(ReducedOrbitError::TooFewSamples {
            got: samples.len(),
            required: MIN_SAMPLES,
        });
    }
    validate_fit_epochs(samples, scale)?;

    // Order by absolute time so the seed, t0, and consecutive-pair plane fit do
    // not depend on the caller's sample order.
    let ordered = order_by_tt(samples, scale);

    let t0_cal = ordered[0].1.epoch;
    let t0_tt = ordered[0].2.clone();

    // Convert every ECEF sample to GCRS km at its own epoch.
    let mut gcrs: Vec<GcrsSample> = Vec::with_capacity(samples.len());
    for (ts, s, tt) in &ordered {
        let admitted = gate.admit(*ts).map_err(frame_input)?;
        let (x, y, z) = itrs_to_gcrs_compute(
            s.x_m / M_PER_KM,
            s.y_m / M_PER_KM,
            s.z_m / M_PER_KM,
            &admitted,
        )
        .map_err(frame_input)?;
        let dt = dt_seconds(&t0_tt, tt);
        gcrs.push(GcrsSample {
            dt,
            r_km: [x, y, z],
        });
    }

    // Window must span time (also rejects a non-finite span).
    let dt_span = gcrs.iter().map(|s| s.dt).fold(f64::NEG_INFINITY, f64::max)
        - gcrs.iter().map(|s| s.dt).fold(f64::INFINITY, f64::min);
    if !dt_span.is_finite() || dt_span <= 0.0 {
        return Err(ReducedOrbitError::InvalidWindow);
    }

    let seed = seed_params(&gcrs)?;

    // The physical parameters span ~10 orders of magnitude (a ~ 2.7e4 km down to
    // the nodal rate ~ 1e-8 rad/s), and the core solver damps with a uniform
    // mu*I and no per-variable scaling. Left unscaled, the nodal rate is
    // effectively invisible to the solver and stays at its seed. Fit instead in a
    // normalized space where every parameter perturbs the position at the ~a
    // kilometre level: a is measured in units of the seed semi-major axis, and
    // the two rates are carried as the total angle they sweep across the window.
    let a_scale = seed[0];
    let rate_scale = dt_span; // raan_rate and n fit as (rate * window) = swept angle
    let seed_scaled = [
        seed[0] / a_scale,
        seed[1],
        seed[2],
        seed[3] * rate_scale,
        seed[4],
        seed[5] * rate_scale,
    ];

    // Stacked GCRS position residuals (km), one xyz block per sample.
    let gcrs_ref: Vec<(f64, [f64; 3])> = gcrs.iter().map(|s| (s.dt, s.r_km)).collect();
    let eval_residual = |xs: &[f64], out: &mut Vec<f64>| {
        out.clear();
        let p = unscale_params(xs, a_scale, rate_scale);
        let valid_axis = p[0] > 0.0;
        for &(dt, obs) in &gcrs_ref {
            let model = if valid_axis {
                eval_gcrs_km(&p, dt)
            } else {
                [f64::NAN; 3]
            };
            out.push(model[0] - obs[0]);
            out.push(model[1] - obs[1]);
            out.push(model[2] - obs[2]);
        }
    };
    let mut fun = |xs: &[f64], out: &mut Vec<f64>| eval_residual(xs, out);
    let mut scratch = Vec::new();
    let report = trust_region_least_squares::trf::trf_no_bounds(
        &mut fun,
        &mut |x, f, j| {
            if trust_region_least_squares::trf::jacobian_2point(
                &mut |p, out| eval_residual(p, out),
                x,
                f,
                j,
                &mut scratch,
            )
            .is_err()
            {
                j.clear();
            }
        },
        &seed_scaled,
        &NetlibNumerics,
        &trust_region_least_squares::trf::TrfOptions {
            gtol: REDUCED_ORBIT_SOLVER_TOL,
            ftol: REDUCED_ORBIT_SOLVER_TOL,
            xtol: REDUCED_ORBIT_SOLVER_TOL,
            max_nfev: Some(400),
            ..trust_region_least_squares::trf::TrfOptions::default()
        },
    )
    .map_err(|_| ReducedOrbitError::FitDidNotConverge)?;

    if !report.success() {
        return Err(ReducedOrbitError::FitDidNotConverge);
    }

    let p = unscale_params(&report.x, a_scale, rate_scale);
    // Residual stats in meters.
    let res = &report.fun;
    let n_samp = gcrs.len();
    let mut sumsq = 0.0;
    let mut maxsq = 0.0_f64;
    for k in 0..n_samp {
        let dx = res[3 * k] * M_PER_KM;
        let dy = res[3 * k + 1] * M_PER_KM;
        let dz = res[3 * k + 2] * M_PER_KM;
        let e2 = dx * dx + dy * dy + dz * dz;
        sumsq += e2;
        if e2 > maxsq {
            maxsq = e2;
        }
    }
    let rms_m = (sumsq / n_samp as f64).sqrt();
    let max_m = maxsq.sqrt();

    let elements = Elements {
        model: Model::CircularSecular,
        epoch: t0_cal,
        a_m: p[0] * M_PER_KM,
        e: 0.0,
        i_rad: p[1],
        raan_rad: p[2],
        raan_rate_rad_s: p[3],
        raan_rate_j2_rad_s: raan_rate_j2(p[5], p[1], p[0]),
        arg_lat_rad: p[4],
        mean_motion_rad_s: p[5],
        h: 0.0,
        k: 0.0,
        arg_perigee_rad: 0.0,
    };

    Ok((
        ReducedOrbit {
            elements,
            stats: FitStats {
                rms_m,
                max_m,
                n_samples: n_samp,
            },
        },
        FitSolverCounts {
            status: report.status,
            nfev: report.nfev,
            njev: report.njev,
        },
    ))
}

/// Convert ordered ECEF samples to GCRS-km samples and the model epoch.
fn to_gcrs_samples(
    samples: &[EcefSample],
    scale: TimeScale,
    gate: &Ut1Gate,
) -> Result<(CalendarEpoch, Vec<GcrsSample>, f64), ReducedOrbitError> {
    if samples.len() < MIN_SAMPLES {
        return Err(ReducedOrbitError::TooFewSamples {
            got: samples.len(),
            required: MIN_SAMPLES,
        });
    }
    validate_fit_epochs(samples, scale)?;

    let ordered = order_by_tt(samples, scale);

    let t0_cal = ordered[0].1.epoch;
    let t0_tt = ordered[0].2.clone();

    let mut gcrs: Vec<GcrsSample> = Vec::with_capacity(samples.len());
    for (ts, s, tt) in &ordered {
        let admitted = gate.admit(*ts).map_err(frame_input)?;
        let (x, y, z) = itrs_to_gcrs_compute(
            s.x_m / M_PER_KM,
            s.y_m / M_PER_KM,
            s.z_m / M_PER_KM,
            &admitted,
        )
        .map_err(frame_input)?;
        let dt = dt_seconds(&t0_tt, tt);
        gcrs.push(GcrsSample {
            dt,
            r_km: [x, y, z],
        });
    }

    let dt_span = gcrs.iter().map(|s| s.dt).fold(f64::NEG_INFINITY, f64::max)
        - gcrs.iter().map(|s| s.dt).fold(f64::INFINITY, f64::min);
    if !dt_span.is_finite() || dt_span <= 0.0 {
        return Err(ReducedOrbitError::InvalidWindow);
    }

    Ok((t0_cal, gcrs, dt_span))
}

/// Fit the `eccentric_secular` model. Reuses the circular seed and the same
/// normalized LM, adding the `h`, `k` columns (seeded at zero) and solving
/// Kepler's equation per residual.
fn fit_eccentric_with_counts(
    samples: &[EcefSample],
    scale: TimeScale,
    gate: &Ut1Gate,
) -> Result<(ReducedOrbit, FitSolverCounts), ReducedOrbitError> {
    let (t0_cal, gcrs, dt_span) = to_gcrs_samples(samples, scale, gate)?;

    // The circular seed supplies a, i, raan0, raan_rate, arg_lat0 (=L0), n.
    let seed_c = seed_params(&gcrs)?;
    let a_scale = seed_c[0];
    let rate_scale = dt_span;

    // Seed e = 0 (h = k = 0); L0 from the first sample's argument of latitude.
    // Normalized seed: a in seed-axis units, rates as swept angle, h/k unscaled.
    let seed_scaled = [
        1.0,                    // a / a_scale
        seed_c[1],              // i
        seed_c[2],              // raan0
        seed_c[3] * rate_scale, // raan_rate (swept angle)
        0.0,                    // h
        0.0,                    // k
        seed_c[4],              // L0 = arg_lat0
        seed_c[5] * rate_scale, // n (swept angle)
    ];

    let gcrs_ref: Vec<(f64, [f64; 3])> = gcrs.iter().map(|s| (s.dt, s.r_km)).collect();
    let eval_residual = |xs: &[f64], out: &mut Vec<f64>| {
        out.clear();
        let p = unscale_params_ecc(xs, a_scale, rate_scale);
        let valid = p[0] > 0.0 && p[4] * p[4] + p[5] * p[5] < 1.0;
        for &(dt, obs) in &gcrs_ref {
            let model = if valid {
                eval_gcrs_km_ecc(&p, dt)
            } else {
                [f64::NAN; 3]
            };
            out.push(model[0] - obs[0]);
            out.push(model[1] - obs[1]);
            out.push(model[2] - obs[2]);
        }
    };
    let mut fun = |xs: &[f64], out: &mut Vec<f64>| eval_residual(xs, out);
    let mut scratch = Vec::new();
    let report = trust_region_least_squares::trf::trf_no_bounds(
        &mut fun,
        &mut |x, f, j| {
            if trust_region_least_squares::trf::jacobian_2point(
                &mut |p, out| eval_residual(p, out),
                x,
                f,
                j,
                &mut scratch,
            )
            .is_err()
            {
                j.clear();
            }
        },
        &seed_scaled,
        &NetlibNumerics,
        &trust_region_least_squares::trf::TrfOptions {
            gtol: REDUCED_ORBIT_SOLVER_TOL,
            ftol: REDUCED_ORBIT_SOLVER_TOL,
            xtol: REDUCED_ORBIT_SOLVER_TOL,
            max_nfev: Some(400),
            ..trust_region_least_squares::trf::TrfOptions::default()
        },
    )
    .map_err(|_| ReducedOrbitError::FitDidNotConverge)?;

    if !report.success() {
        return Err(ReducedOrbitError::FitDidNotConverge);
    }

    let p = unscale_params_ecc(&report.x, a_scale, rate_scale);
    let res = &report.fun;
    let n_samp = gcrs.len();
    let mut sumsq = 0.0;
    let mut maxsq = 0.0_f64;
    for k in 0..n_samp {
        let dx = res[3 * k] * M_PER_KM;
        let dy = res[3 * k + 1] * M_PER_KM;
        let dz = res[3 * k + 2] * M_PER_KM;
        let e2 = dx * dx + dy * dy + dz * dz;
        sumsq += e2;
        if e2 > maxsq {
            maxsq = e2;
        }
    }
    let rms_m = (sumsq / n_samp as f64).sqrt();
    let max_m = maxsq.sqrt();

    let h = p[4];
    let k = p[5];
    let e = (h * h + k * k).sqrt();
    let arg_perigee_rad = if e < ECCENTRICITY_ZERO_EPS {
        0.0
    } else {
        libm::atan2(h, k)
    };

    let elements = Elements {
        model: Model::EccentricSecular,
        epoch: t0_cal,
        a_m: p[0] * M_PER_KM,
        e,
        i_rad: p[1],
        raan_rad: p[2],
        raan_rate_rad_s: p[3],
        raan_rate_j2_rad_s: raan_rate_j2(p[7], p[1], p[0]),
        arg_lat_rad: p[6],
        mean_motion_rad_s: p[7],
        h,
        k,
        arg_perigee_rad,
    };

    Ok((
        ReducedOrbit {
            elements,
            stats: FitStats {
                rms_m,
                max_m,
                n_samples: n_samp,
            },
        },
        FitSolverCounts {
            status: report.status,
            nfev: report.nfev,
            njev: report.njev,
        },
    ))
}

// ---------------------------------------------------------------------------
// Evaluation.
// ---------------------------------------------------------------------------

/// Fit a secular orbit to geocentric inertial positions in meters with a dense
/// SVD trust region. Each sample gives an elapsed time in SI seconds from
/// `initial.epoch` and a GCRS position. Rows are evaluated in the supplied order.
/// Supply at least four samples with finite times and positions, spanning at
/// least two distinct times. Each parameter scale must be finite and positive.
///
/// The diagonal parameter scales are in the order `a, i, Ω, dΩ/dt, u, n` for a
/// circular orbit and `a, i, Ω, dΩ/dt, h, k, L, n` for an eccentric orbit.
/// The epoch is interpreted in `scale` when validating the initial elements.
pub fn fit_gcrs_trust_region(
    samples: &[(f64, [f64; 3])],
    initial: &Elements,
    scale: TimeScale,
    parameter_scales: &[f64],
    options: &SolveOptions,
    numerics: &dyn trust_region_least_squares::trf::HostNumerics,
) -> Result<ReducedOrbit, ReducedOrbitError> {
    use trust_region_least_squares::trf::{jacobian_2point, trf_no_bounds, TrfOptions, XScale};

    least_squares::validate_options(options)?;
    validate_elements_for_evaluation(initial, scale)?;
    if samples.len() < MIN_SAMPLES {
        return Err(ReducedOrbitError::TooFewSamples {
            got: samples.len(),
            required: MIN_SAMPLES,
        });
    }
    let mut first = f64::INFINITY;
    let mut last = f64::NEG_INFINITY;
    for &(elapsed, position) in samples {
        validate::finite(elapsed, "sample elapsed seconds").map_err(non_finite)?;
        validate_vec3(position, "sample position")?;
        first = first.min(elapsed);
        last = last.max(elapsed);
    }
    if first == last {
        return Err(ReducedOrbitError::InvalidWindow);
    }

    let mut x0 = elements_in_meters(initial);
    let parameter_count = match initial.model {
        Model::CircularSecular => N_PARAMS,
        Model::EccentricSecular => N_PARAMS_ECC,
    };
    if parameter_scales.len() != parameter_count {
        return Err(invalid_input("parameter scales", "length mismatch"));
    }
    for &value in parameter_scales {
        validate_positive(value, "parameter scale")?;
    }
    if parameter_count == N_PARAMS {
        x0.copy_within(6..8, 4);
    }
    let mut residual = |x: &[f64], out: &mut Vec<f64>| {
        out.clear();
        let valid_axis = x[0] > 0.0;
        let valid_eccentricity = parameter_count == N_PARAMS || x[4] * x[4] + x[5] * x[5] < 1.0;
        for &(elapsed, position) in samples {
            let calculated = if !valid_axis || !valid_eccentricity {
                [f64::NAN; 3]
            } else if parameter_count == N_PARAMS {
                eval_gcrs_km(x, elapsed)
            } else {
                eval_gcrs_km_ecc(x, elapsed)
            };
            out.extend((0..3).map(|i| calculated[i] - position[i]));
        }
    };
    let mut probe = residual;
    let mut scratch = Vec::new();
    let report = trf_no_bounds(
        &mut residual,
        &mut |x, f, j| {
            if jacobian_2point(&mut probe, x, f, j, &mut scratch).is_err() {
                j.clear();
            }
        },
        &x0[..parameter_count],
        numerics,
        &TrfOptions {
            gtol: options.gtol,
            ftol: options.ftol,
            xtol: options.xtol,
            max_nfev: Some(options.max_nfev),
            x_scale: XScale::Values(parameter_scales.to_vec()),
            ..TrfOptions::default()
        },
    )
    .map_err(|_| ReducedOrbitError::FitDidNotConverge)?;
    if !report.success() {
        return Err(ReducedOrbitError::FitDidNotConverge);
    }
    let x = report.x;
    let (h, k, latitude, motion) = if parameter_count == N_PARAMS {
        (0.0, 0.0, x[4], x[5])
    } else {
        (x[4], x[5], x[6], x[7])
    };
    let e = (h * h + k * k).sqrt();
    let elements = Elements {
        a_m: x[0],
        i_rad: x[1],
        raan_rad: x[2],
        raan_rate_rad_s: x[3],
        raan_rate_j2_rad_s: raan_rate_j2(motion, x[1], x[0] / M_PER_KM),
        arg_lat_rad: latitude,
        mean_motion_rad_s: motion,
        e,
        h,
        k,
        arg_perigee_rad: if e < ECCENTRICITY_ZERO_EPS {
            0.0
        } else {
            libm::atan2(h, k)
        },
        ..*initial
    };
    validate_elements_for_evaluation(&elements, scale)?;
    let mut sum_sq = 0.0;
    let mut max_sq = 0.0_f64;
    for row in report.fun.as_chunks::<3>().0 {
        let sq = row[0] * row[0] + row[1] * row[1] + row[2] * row[2];
        sum_sq += sq;
        max_sq = max_sq.max(sq);
    }
    let stats = FitStats {
        rms_m: (sum_sq / samples.len() as f64).sqrt(),
        max_m: max_sq.sqrt(),
        n_samples: samples.len(),
    };
    let stats = if sum_sq.is_finite() && (sum_sq != 0.0 || report.fun.iter().all(|&v| v == 0.0)) {
        stats
    } else {
        use crate::astro::math::dyadic::{root_mean_square, squared_norm};
        use num_bigint::BigUint;

        let mut sum_sq = BigUint::ZERO;
        let mut max_sq = BigUint::ZERO;
        for row in report.fun.as_chunks::<3>().0 {
            let sq = squared_norm(row)
                .ok_or_else(|| invalid_input("fit residuals", "must be finite"))?;
            sum_sq += &sq;
            max_sq = max_sq.max(sq);
        }
        FitStats {
            rms_m: root_mean_square(&sum_sq, samples.len()),
            max_m: root_mean_square(&max_sq, 1),
            ..stats
        }
    };
    validate::finite(stats.rms_m, "fit RMS").map_err(non_finite)?;
    validate::finite(stats.max_m, "fit maximum").map_err(non_finite)?;
    Ok(ReducedOrbit { elements, stats })
}

/// Evaluate GCRS position in meters and velocity in meters per second from an
/// elapsed SI time relative to the elements' reference epoch.
/// Returns a [`ReducedOrbitError`] for invalid elements, a non-finite elapsed
/// time, or a non-finite position or velocity.
pub fn position_velocity_gcrs_at_offset(
    elements: &Elements,
    elapsed_seconds: f64,
    scale: TimeScale,
) -> Result<PositionVelocity, ReducedOrbitError> {
    validate_elements_for_evaluation(elements, scale)?;
    validate::finite(elapsed_seconds, "elapsed seconds").map_err(non_finite)?;
    let (position, velocity) = eval_gcrs_state_m(elements, elapsed_seconds);
    validate_vec3(position, "position")?;
    validate_vec3(velocity, "velocity")?;
    Ok((position, velocity))
}

fn eval_gcrs_state_m(elements: &Elements, dt: f64) -> PositionVelocity {
    let p = elements_in_meters(elements);
    let velocity = match elements.model {
        Model::CircularSecular => {
            eval_gcrs_velocity_km_s(&[p[0], p[1], p[2], p[3], p[6], p[7]], dt)
        }
        Model::EccentricSecular => eval_gcrs_velocity_km_s_ecc(&p, dt),
    };
    (eval_gcrs_position_m(elements, dt), velocity)
}

fn eval_gcrs_position_m(elements: &Elements, dt: f64) -> [f64; 3] {
    let p = elements_in_meters(elements);
    match elements.model {
        Model::CircularSecular => eval_gcrs_km(&[p[0], p[1], p[2], p[3], p[6], p[7]], dt),
        Model::EccentricSecular => eval_gcrs_km_ecc(&p, dt),
    }
}

fn elements_in_meters(e: &Elements) -> [f64; N_PARAMS_ECC] {
    [
        e.a_m,
        e.i_rad,
        e.raan_rad,
        e.raan_rate_rad_s,
        e.h,
        e.k,
        e.arg_lat_rad,
        e.mean_motion_rad_s,
    ]
}

/// Evaluate the model position at `epoch` (interpreted in `scale`) in the
/// requested frame, meters.
pub fn position(
    elements: &Elements,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
) -> Result<[f64; 3], ReducedOrbitError> {
    position_with_validity(elements, epoch, scale, frame, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`position`] under an explicit UT1 [`ValidityMode`]. Only
/// [`Frame::Ecef`] reads UT1: [`ValidityMode::Strict`] refuses an ECEF epoch
/// outside the UT1 table; [`ValidityMode::Permissive`] evaluates it with the
/// long-term UT1 and reports the departure in [`Validated::degraded`].
pub fn position_with_validity(
    elements: &Elements,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    mode: ValidityMode,
) -> Result<Validated<[f64; 3]>, ReducedOrbitError> {
    let gate = Ut1Gate::new(mode);
    let r = position_gated(elements, epoch, scale, frame, &gate)?;
    finish_reduced(&gate, r)
}

fn position_gated(
    elements: &Elements,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    gate: &Ut1Gate,
) -> Result<[f64; 3], ReducedOrbitError> {
    validate_elements_for_evaluation(elements, scale)?;
    validate_calendar_epoch(epoch, scale, "epoch")?;
    let t0_ts = elements.epoch.time_scales(scale);
    let ts = epoch.time_scales(scale);
    let dt = dt_seconds(
        &exact_tt_seconds(elements.epoch, &t0_ts, scale),
        &exact_tt_seconds(epoch, &ts, scale),
    );
    validate::finite(dt, "dt_s").map_err(non_finite)?;
    let r = match frame {
        Frame::Gcrs => eval_gcrs_position_m(elements, dt),
        Frame::Ecef => {
            let r_gcrs_m = eval_gcrs_position_m(elements, dt);
            let ts = gate.admit(ts).map_err(frame_input)?;
            let mat = gcrs_to_itrs_matrix(&ts).map_err(frame_transform_input)?;
            mat3_vec3_mul_unchecked(&mat, &r_gcrs_m)
        }
    };
    validate_vec3(r, "position_m")?;
    Ok(r)
}

/// Evaluate the model position and velocity at `epoch` in the requested frame.
/// Returns `(position_m, velocity_m_s)`. ECEF velocity includes the
/// Earth-rotation transport term.
pub fn position_velocity(
    elements: &Elements,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
) -> Result<([f64; 3], [f64; 3]), ReducedOrbitError> {
    position_velocity_with_validity(elements, epoch, scale, frame, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// A position and velocity, in the frame and units the returning function
/// states.
pub type PositionVelocity = ([f64; 3], [f64; 3]);

/// [`position_velocity`] under an explicit UT1 [`ValidityMode`], as
/// [`position_with_validity`].
pub fn position_velocity_with_validity(
    elements: &Elements,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    mode: ValidityMode,
) -> Result<Validated<PositionVelocity>, ReducedOrbitError> {
    let gate = Ut1Gate::new(mode);
    let state = position_velocity_gated(elements, epoch, scale, frame, &gate)?;
    finish_reduced(&gate, state)
}

fn position_velocity_gated(
    elements: &Elements,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    gate: &Ut1Gate,
) -> Result<([f64; 3], [f64; 3]), ReducedOrbitError> {
    validate_elements_for_evaluation(elements, scale)?;
    validate_calendar_epoch(epoch, scale, "epoch")?;
    let t0_ts = elements.epoch.time_scales(scale);
    let ts = epoch.time_scales(scale);
    let dt = dt_seconds(
        &exact_tt_seconds(elements.epoch, &t0_ts, scale),
        &exact_tt_seconds(epoch, &ts, scale),
    );
    validate::finite(dt, "dt_s").map_err(non_finite)?;
    let (r, v) = match frame {
        Frame::Gcrs => eval_gcrs_state_m(elements, dt),
        Frame::Ecef => {
            let (r_gcrs_m, v_gcrs_m_s) = eval_gcrs_state_m(elements, dt);
            let ts = gate.admit(ts).map_err(frame_input)?;
            let mat = gcrs_to_itrs_matrix(&ts).map_err(frame_transform_input)?;
            let r = mat3_vec3_mul_unchecked(&mat, &r_gcrs_m);
            let v = mat3_vec3_mul_unchecked(&mat, &v_gcrs_m_s);
            // Transport term: v_itrs = R v_gcrs - omega x r_itrs.
            (
                r,
                [
                    v[0] + OMEGA_E_DOT_RAD_S * r[1],
                    v[1] - OMEGA_E_DOT_RAD_S * r[0],
                    v[2],
                ],
            )
        }
    };
    validate_vec3(r, "position_m")?;
    validate_vec3(v, "velocity_m_s")?;
    Ok((r, v))
}

fn validate_elements_for_evaluation(
    elements: &Elements,
    scale: TimeScale,
) -> Result<(), ReducedOrbitError> {
    validate_calendar_epoch(elements.epoch, scale, "elements.epoch")?;
    validate_positive(elements.a_m, "elements.a_m")?;
    validate::finite(elements.e, "elements.e").map_err(non_finite)?;
    if !(0.0..1.0).contains(&elements.e) {
        return Err(invalid_input("elements.e", "must be in [0, 1)"));
    }
    validate::finite(elements.i_rad, "elements.i_rad").map_err(non_finite)?;
    if !(0.0..=std::f64::consts::PI).contains(&elements.i_rad) {
        return Err(invalid_input("elements.i_rad", "must be in [0, pi]"));
    }
    validate::finite(elements.raan_rad, "elements.raan_rad").map_err(non_finite)?;
    validate::finite(elements.raan_rate_rad_s, "elements.raan_rate_rad_s").map_err(non_finite)?;
    validate::finite(elements.raan_rate_j2_rad_s, "elements.raan_rate_j2_rad_s")
        .map_err(non_finite)?;
    validate::finite(elements.arg_lat_rad, "elements.arg_lat_rad").map_err(non_finite)?;
    validate_positive(elements.mean_motion_rad_s, "elements.mean_motion_rad_s")?;
    validate::finite(elements.h, "elements.h").map_err(non_finite)?;
    validate::finite(elements.k, "elements.k").map_err(non_finite)?;
    validate::finite(elements.arg_perigee_rad, "elements.arg_perigee_rad").map_err(non_finite)?;
    if elements.model == Model::EccentricSecular {
        let derived_e = (elements.h * elements.h + elements.k * elements.k).sqrt();
        validate::finite(derived_e, "elements.h_k").map_err(non_finite)?;
        if derived_e >= 1.0 {
            return Err(invalid_input("elements.h_k", "eccentricity must be < 1"));
        }
    }
    Ok(())
}

fn validate_calendar_epoch(
    epoch: CalendarEpoch,
    scale: TimeScale,
    field: &'static str,
) -> Result<(), ReducedOrbitError> {
    validate_scale_label(
        scale,
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        epoch.second,
    )
    .map_err(|_| invalid_input(field, "invalid calendar epoch"))
}

fn validate_fit_epochs(samples: &[EcefSample], scale: TimeScale) -> Result<(), ReducedOrbitError> {
    for sample in samples {
        validate_calendar_epoch(sample.epoch, scale, "epoch")?;
        validate::finite(sample.x_m, "sample.x_m").map_err(non_finite)?;
        validate::finite(sample.y_m, "sample.y_m").map_err(non_finite)?;
        validate::finite(sample.z_m, "sample.z_m").map_err(non_finite)?;
    }
    Ok(())
}

fn validate_truth_sample(sample: &EcefSample, scale: TimeScale) -> Result<(), ReducedOrbitError> {
    validate_calendar_epoch(sample.epoch, scale, "truth.epoch")?;
    validate::finite(sample.x_m, "truth.x_m").map_err(non_finite)?;
    validate::finite(sample.y_m, "truth.y_m").map_err(non_finite)?;
    validate::finite(sample.z_m, "truth.z_m")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_vec3(value: [f64; 3], field: &'static str) -> Result<(), ReducedOrbitError> {
    for component in value {
        validate::finite(component, field).map_err(non_finite)?;
    }
    Ok(())
}

fn non_finite(error: validate::FieldError) -> ReducedOrbitError {
    invalid_input(error.field(), "must be finite")
}

fn validate_positive(value: f64, field: &'static str) -> Result<(), ReducedOrbitError> {
    validate::finite(value, field).map_err(non_finite)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(invalid_input(field, "must be positive"))
    }
}

fn invalid_input(field: &'static str, reason: &'static str) -> ReducedOrbitError {
    ReducedOrbitError::InvalidInput { field, reason }
}

/// A frame-transform failure as a reduced-orbit error: a UT1 refusal keeps its
/// type, any other failure keeps its field and reason.
fn frame_input(error: FrameTransformError) -> ReducedOrbitError {
    match error {
        FrameTransformError::Ut1OutsideCoverage { reason } => {
            ReducedOrbitError::Ut1OutsideCoverage(reason)
        }
        FrameTransformError::InvalidInput { field, reason } => invalid_input(field, reason),
    }
}

/// A result under the call's UT1 policy.
fn finish_reduced<T>(gate: &Ut1Gate, value: T) -> Result<Validated<T>, ReducedOrbitError> {
    gate.finish(value).map_err(frame_input)
}

/// An evaluation-epoch frame-transform failure: a UT1 outside the UT1 table
/// keeps its type, and any other failure is reported against the epoch.
fn frame_transform_input(error: FrameTransformError) -> ReducedOrbitError {
    match error {
        FrameTransformError::Ut1OutsideCoverage { .. } => frame_input(error),
        FrameTransformError::InvalidInput { .. } => {
            invalid_input("epoch", "invalid frame transform")
        }
    }
}

// ---------------------------------------------------------------------------
// Drift.
// ---------------------------------------------------------------------------

/// Evaluate the model against truth ECEF samples and report the per-epoch error,
/// its statistics, and the first epoch the error crosses `threshold_m`.
///
/// The error is computed in ECEF meters (model ECEF minus truth ECEF). This is
/// source-backed: the caller supplies the truth `(epoch, ECEF)` samples; the
/// function does not compare the model against itself.
pub fn drift(
    elements: &Elements,
    truth: &[EcefSample],
    scale: TimeScale,
    threshold_m: f64,
) -> Result<DriftReport, ReducedOrbitError> {
    drift_with_validity(elements, truth, scale, threshold_m, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`drift`] under an explicit UT1 [`ValidityMode`]: every truth epoch is
/// evaluated in ECEF, so Strict refuses the report if any lies outside the UT1
/// table and Permissive reports the first departure in
/// [`Validated::degraded`].
pub fn drift_with_validity(
    elements: &Elements,
    truth: &[EcefSample],
    scale: TimeScale,
    threshold_m: f64,
    mode: ValidityMode,
) -> Result<Validated<DriftReport>, ReducedOrbitError> {
    let gate = Ut1Gate::new(mode);
    let report = drift_gated(elements, truth, scale, threshold_m, &gate)?;
    finish_reduced(&gate, report)
}

fn drift_error_m(model: [f64; 3], sample: &EcefSample) -> Result<f64, ReducedOrbitError> {
    let dx = model[0] - sample.x_m;
    let dy = model[1] - sample.y_m;
    let dz = model[2] - sample.z_m;
    let err = (dx * dx + dy * dy + dz * dz).sqrt();
    let err = if err.is_finite() {
        err
    } else {
        crate::astro::math::dyadic::squared_norm(&[dx, dy, dz]).map_or(f64::NAN, |sq| {
            crate::astro::math::dyadic::root_mean_square(&sq, 1)
        })
    };
    validate::finite(err, "drift.error_m").map_err(non_finite)?;
    Ok(err)
}

fn finish_drift_report(
    per_epoch: Vec<DriftEntry>,
    squared_errors: &[f64],
    max_m: f64,
    threshold_horizon: Option<CalendarEpoch>,
    threshold_index: Option<usize>,
) -> Result<DriftReport, ReducedOrbitError> {
    let rms_m = if per_epoch.is_empty() {
        0.0
    } else {
        let sumsq = trust_region_least_squares::loss::pairwise_sum(squared_errors);
        if sumsq.is_finite() {
            (sumsq / per_epoch.len() as f64).sqrt()
        } else {
            use crate::astro::math::dyadic::{root_mean_square, squared_norm};
            let errors: Vec<f64> = per_epoch.iter().map(|entry| entry.error_m).collect();
            let sum_sq = squared_norm(&errors)
                .ok_or_else(|| invalid_input("drift.error_m", "must be finite"))?;
            root_mean_square(&sum_sq, per_epoch.len())
        }
    };
    validate::finite(max_m, "drift.max_m").map_err(non_finite)?;
    validate::finite(rms_m, "drift.rms_m").map_err(non_finite)?;

    Ok(DriftReport {
        per_epoch,
        max_m,
        rms_m,
        threshold_horizon,
        threshold_index,
    })
}

fn drift_gated(
    elements: &Elements,
    truth: &[EcefSample],
    scale: TimeScale,
    threshold_m: f64,
    gate: &Ut1Gate,
) -> Result<DriftReport, ReducedOrbitError> {
    validate_elements_for_evaluation(elements, scale)?;
    validate::finite(threshold_m, "threshold_m").map_err(non_finite)?;
    let mut per_epoch = Vec::with_capacity(truth.len());
    let mut squared_errors = Vec::with_capacity(truth.len());
    let mut max_m = 0.0_f64;
    let mut threshold_horizon = None;
    let mut threshold_index = None;

    for s in truth {
        validate_truth_sample(s, scale)?;
        let model = position_gated(elements, s.epoch, scale, Frame::Ecef, gate)?;
        let err = drift_error_m(model, s)?;
        squared_errors.push(err * err);
        if err > max_m {
            max_m = err;
        }
        if threshold_horizon.is_none() && err > threshold_m {
            threshold_horizon = Some(s.epoch);
            threshold_index = Some(per_epoch.len());
        }
        per_epoch.push(DriftEntry {
            epoch: s.epoch,
            error_m: err,
        });
    }

    finish_drift_report(
        per_epoch,
        &squared_errors,
        max_m,
        threshold_horizon,
        threshold_index,
    )
}

/// Sample an SP3 or SGP4 source and fit a reduced orbit.
///
/// A step at which the source has no position is an error, for this function and
/// the other drivers. To fit the remaining positions, or to see which steps
/// failed, take them from [`sample_reduced_orbit_source_steps`] and pass them to
/// [`fit_with_model`], [`fit_piecewise`], [`drift`] or [`piecewise_drift`].
pub fn fit_reduced_orbit_source(
    source: ReducedOrbitSource<'_>,
    options: ReducedOrbitSourceFitOptions,
) -> Result<ReducedOrbitSourceFit, ReducedOrbitSourceError> {
    fit_reduced_orbit_source_with_validity(source, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`fit_reduced_orbit_source`] under an explicit UT1 [`ValidityMode`]: the
/// SGP4 source's TEME-to-ECEF sampling and the fit's ECEF-to-GCRS conversion
/// read UT1, with the policy of [`fit_with_validity`].
pub fn fit_reduced_orbit_source_with_validity(
    source: ReducedOrbitSource<'_>,
    options: ReducedOrbitSourceFitOptions,
    mode: ValidityMode,
) -> Result<Validated<ReducedOrbitSourceFit>, ReducedOrbitSourceError> {
    let gate = Ut1Gate::new(mode);
    let sampled = sample_reduced_orbit_source(source, options.sampling, options.max_steps, &gate)?;
    let orbit = fit_with_model_gated(&sampled.samples, sampled.scale, options.model, &gate)
        .map_err(ReducedOrbitSourceError::Reduced)?;
    finish_source(
        &gate,
        ReducedOrbitSourceFit {
            orbit,
            requested_samples: sampled.requested,
        },
    )
}

/// Sample an SP3 or SGP4 source and evaluate drift against those truth samples.
pub fn drift_reduced_orbit_source(
    elements: &Elements,
    source: ReducedOrbitSource<'_>,
    options: ReducedOrbitSourceDriftOptions,
) -> Result<ReducedOrbitSourceDrift, ReducedOrbitSourceError> {
    drift_reduced_orbit_source_with_validity(elements, source, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`drift_reduced_orbit_source`] under an explicit UT1 [`ValidityMode`], as
/// [`fit_reduced_orbit_source_with_validity`].
pub fn drift_reduced_orbit_source_with_validity(
    elements: &Elements,
    source: ReducedOrbitSource<'_>,
    options: ReducedOrbitSourceDriftOptions,
    mode: ValidityMode,
) -> Result<Validated<ReducedOrbitSourceDrift>, ReducedOrbitSourceError> {
    let gate = Ut1Gate::new(mode);
    let sampled = sample_reduced_orbit_source(source, options.sampling, options.max_steps, &gate)?;
    if sampled.samples.is_empty() {
        return Err(ReducedOrbitSourceError::TooFewSamples {
            got: 0,
            required: 1,
        });
    }
    let report = drift_gated(
        elements,
        &sampled.samples,
        sampled.scale,
        options.threshold_m,
        &gate,
    )
    .map_err(ReducedOrbitSourceError::Reduced)?;
    finish_source(
        &gate,
        ReducedOrbitSourceDrift {
            report,
            requested_samples: sampled.requested,
        },
    )
}

/// Sample an SP3 or SGP4 source and fit a piecewise reduced orbit.
pub fn fit_piecewise_reduced_orbit_source(
    source: ReducedOrbitSource<'_>,
    options: PiecewiseOrbitSourceFitOptions,
) -> Result<PiecewiseOrbitSourceFit, ReducedOrbitSourceError> {
    fit_piecewise_reduced_orbit_source_with_validity(source, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`fit_piecewise_reduced_orbit_source`] under an explicit UT1
/// [`ValidityMode`], as [`fit_reduced_orbit_source_with_validity`].
pub fn fit_piecewise_reduced_orbit_source_with_validity(
    source: ReducedOrbitSource<'_>,
    options: PiecewiseOrbitSourceFitOptions,
    mode: ValidityMode,
) -> Result<Validated<PiecewiseOrbitSourceFit>, ReducedOrbitSourceError> {
    let gate = Ut1Gate::new(mode);
    let sampled = sample_reduced_orbit_source(source, options.sampling, options.max_steps, &gate)?;
    let segment_s = rounded_segment_s(options.segment_s)?;
    let orbit = fit_piecewise_gated(
        &sampled.samples,
        sampled.scale,
        options.model,
        options.sampling.t0,
        options.sampling.t1,
        segment_s,
        &gate,
    )
    .map_err(ReducedOrbitSourceError::Piecewise)?;
    finish_source(
        &gate,
        PiecewiseOrbitSourceFit {
            orbit,
            requested_samples: sampled.requested,
        },
    )
}

/// Sample an SP3 or SGP4 source and evaluate a piecewise model's drift.
pub fn drift_piecewise_reduced_orbit_source(
    piecewise: &PiecewiseOrbit,
    source: ReducedOrbitSource<'_>,
    options: ReducedOrbitSourceDriftOptions,
) -> Result<ReducedOrbitSourceDrift, ReducedOrbitSourceError> {
    drift_piecewise_reduced_orbit_source_with_validity(
        piecewise,
        source,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`drift_piecewise_reduced_orbit_source`] under an explicit UT1
/// [`ValidityMode`], as [`fit_reduced_orbit_source_with_validity`].
pub fn drift_piecewise_reduced_orbit_source_with_validity(
    piecewise: &PiecewiseOrbit,
    source: ReducedOrbitSource<'_>,
    options: ReducedOrbitSourceDriftOptions,
    mode: ValidityMode,
) -> Result<Validated<ReducedOrbitSourceDrift>, ReducedOrbitSourceError> {
    let gate = Ut1Gate::new(mode);
    let sampled = sample_reduced_orbit_source(source, options.sampling, options.max_steps, &gate)?;
    if sampled.samples.is_empty() {
        return Err(ReducedOrbitSourceError::TooFewSamples {
            got: 0,
            required: 1,
        });
    }
    let report = piecewise_drift_gated(
        piecewise,
        &sampled.samples,
        sampled.scale,
        options.threshold_m,
        &gate,
    )
    .map_err(ReducedOrbitSourceError::Piecewise)?;
    finish_source(
        &gate,
        ReducedOrbitSourceDrift {
            report,
            requested_samples: sampled.requested,
        },
    )
}

fn finish_source<T>(gate: &Ut1Gate, value: T) -> Result<Validated<T>, ReducedOrbitSourceError> {
    gate.finish(value)
        .map_err(|error| ReducedOrbitSourceError::Reduced(frame_input(error)))
}

#[derive(Debug)]
struct SourceSamples {
    samples: Vec<EcefSample>,
    requested: usize,
    scale: TimeScale,
}

/// The position of an SP3 or SGP4 source at each cadence step of a window, or why
/// it has none there.
///
/// The steps are those of [`fit_reduced_orbit_source`] and the other drivers, in
/// the time scale of the source: that of the product header for SP3, UTC for
/// SGP4. `max_steps` limits their number like
/// [`ReducedOrbitSourceFitOptions::max_steps`], and `mode` is the UT1 policy of
/// the SGP4 positions. A bad window or cadence, and under
/// [`ValidityMode::Strict`] an SGP4 step outside the UT1 table, are errors of the
/// call.
pub fn sample_reduced_orbit_source_steps(
    source: ReducedOrbitSource<'_>,
    sampling: ReducedOrbitSourceSampling,
    max_steps: u64,
    mode: ValidityMode,
) -> Result<Validated<Vec<ReducedOrbitSourceStep>>, ReducedOrbitSourceError> {
    let gate = Ut1Gate::new(mode);
    let mut sampled = Vec::new();
    for epoch in source_steps(sampling, source_scale(source), max_steps)? {
        let outcome = sample_source_epoch(source, epoch, &gate)?;
        try_push(&mut sampled, ReducedOrbitSourceStep { epoch, outcome })
            .map_err(|_| ReducedOrbitSourceError::InvalidCadence)?;
    }
    finish_source(&gate, sampled)
}

fn source_scale(source: ReducedOrbitSource<'_>) -> TimeScale {
    match source {
        ReducedOrbitSource::Sp3 { product, .. } => product.header.time_scale,
        ReducedOrbitSource::Sgp4 { .. } => TimeScale::Utc,
    }
}

/// The samples of all steps. No samples at all are left to the caller, which
/// reports that it has too few.
fn sample_reduced_orbit_source(
    source: ReducedOrbitSource<'_>,
    sampling: ReducedOrbitSourceSampling,
    max_steps: u64,
    gate: &Ut1Gate,
) -> Result<SourceSamples, ReducedOrbitSourceError> {
    let scale = source_scale(source);
    let steps = source_steps(sampling, scale, max_steps)?;
    let mut samples = Vec::new();
    let mut failed = None;
    for epoch in &steps {
        match sample_source_epoch(source, *epoch, gate)? {
            Ok(sample) => {
                try_push(&mut samples, sample)
                    .map_err(|_| ReducedOrbitSourceError::InvalidCadence)?;
            }
            Err(error) => {
                failed.get_or_insert(error);
            }
        }
        if let (Some(error), false) = (&failed, samples.is_empty()) {
            let reason = match error {
                ReducedOrbitSourceStepError::NoInstant => {
                    "the label of a step of the window names no instant"
                }
                _ => "no position of the satellite at a step of the window",
            };
            return Err(ReducedOrbitSourceError::Reduced(invalid_input(
                "source", reason,
            )));
        }
    }
    Ok(SourceSamples {
        samples,
        requested: steps.len(),
        scale,
    })
}

/// The sample of one step. A UT1 outside the UT1 table is an error of the call,
/// since every later step would be refused the same way.
fn sample_source_epoch(
    source: ReducedOrbitSource<'_>,
    epoch: CalendarEpoch,
    gate: &Ut1Gate,
) -> Result<Result<EcefSample, ReducedOrbitSourceStepError>, ReducedOrbitSourceError> {
    if !step_names_instant(epoch, source_scale(source)) {
        return Ok(Err(ReducedOrbitSourceStepError::NoInstant));
    }
    match source {
        ReducedOrbitSource::Sp3 { product, satellite } => {
            sample_sp3_epoch(product, satellite, epoch)
        }
        ReducedOrbitSource::Sgp4 { satellite } => sample_sgp4_epoch(satellite, epoch, gate)
            .map_err(|error| ReducedOrbitSourceError::Reduced(frame_input(error))),
    }
}

fn source_steps(
    sampling: ReducedOrbitSourceSampling,
    scale: TimeScale,
    max_steps: u64,
) -> Result<Vec<CalendarEpoch>, ReducedOrbitSourceError> {
    validate_calendar_epoch(sampling.t0, scale, "window.start")
        .map_err(ReducedOrbitSourceError::Reduced)?;
    validate_calendar_epoch(sampling.t1, scale, "window.end")
        .map_err(ReducedOrbitSourceError::Reduced)?;
    if !sampling.cadence_s.is_finite() || sampling.cadence_s <= 0.0 {
        return Err(ReducedOrbitSourceError::InvalidCadence);
    }
    let span_s = calendar_seconds(sampling.t1) - calendar_seconds(sampling.t0);
    if !span_s.is_finite() || span_s <= 0.0 {
        return Err(ReducedOrbitSourceError::InvalidWindow);
    }
    let count = (span_s / sampling.cadence_s).trunc();
    if !count.is_finite() || count < 0.0 {
        return Err(ReducedOrbitSourceError::InvalidWindow);
    }
    // The steps are `0..=count`.
    if count >= max_steps as f64 {
        return Err(ReducedOrbitSourceError::InvalidCadence);
    }
    let count = count as usize;
    let mut steps =
        reserved(count.saturating_add(1)).map_err(|_| ReducedOrbitSourceError::InvalidCadence)?;
    let start_s = calendar_seconds(sampling.t0);
    steps.extend(
        (0..=count)
            .map(|k| calendar_from_seconds(start_s + (k as f64 * sampling.cadence_s).round())),
    );
    Ok(steps)
}

/// Whether a sampling step's label in `scale` names an instant. Steps run on
/// 86400 s days, so a UTC label can land in the last 0.05 s of 1961-07-31 or
/// the last 0.1 s of 1968-01-31, which UTC skipped and
/// [`TimeScales::from_scale`] refuses.
fn step_names_instant(epoch: CalendarEpoch, scale: TimeScale) -> bool {
    validate_scale_label(
        scale,
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        epoch.second,
    )
    .is_ok()
}

fn sample_sp3_epoch(
    product: &Sp3,
    satellite: GnssSatelliteId,
    epoch: CalendarEpoch,
) -> Result<Result<EcefSample, ReducedOrbitSourceStepError>, ReducedOrbitSourceError> {
    let instant = instant_from_calendar(epoch, product.header.time_scale)?;
    Ok(product
        .position(satellite, instant)
        .map(|state| {
            EcefSample::new(
                epoch,
                state.position.x_m,
                state.position.y_m,
                state.position.z_m,
            )
        })
        .map_err(ReducedOrbitSourceStepError::Sp3))
}

/// One SGP4 sample in ECEF. The outer error is a UT1 outside the UT1 table.
fn sample_sgp4_epoch(
    satellite: &Satellite,
    epoch: CalendarEpoch,
    gate: &Ut1Gate,
) -> Result<Result<EcefSample, ReducedOrbitSourceStepError>, FrameTransformError> {
    let prediction = match satellite.propagate_jd(julian_date_from_calendar(epoch)) {
        Ok(prediction) => prediction,
        Err(error) => return Ok(Err(ReducedOrbitSourceStepError::Sgp4(error))),
    };
    let ts = gate.admit(epoch.time_scales(TimeScale::Utc))?;
    let gcrs = match teme_to_gcrs_compute(
        &TemeStateKm {
            position_km: prediction.position,
            velocity_km_s: prediction.velocity,
        },
        &ts,
        false,
    ) {
        Ok((gcrs, _)) => gcrs,
        Err(error) => return Ok(Err(ReducedOrbitSourceStepError::Frame(error))),
    };
    match gcrs_to_itrs_compute(gcrs.0, gcrs.1, gcrs.2, &ts, false) {
        Ok((x_km, y_km, z_km)) => Ok(Ok(EcefSample::new(
            epoch,
            x_km * M_PER_KM,
            y_km * M_PER_KM,
            z_km * M_PER_KM,
        ))),
        Err(error @ FrameTransformError::Ut1OutsideCoverage { .. }) => Err(error),
        Err(error @ FrameTransformError::InvalidInput { .. }) => {
            Ok(Err(ReducedOrbitSourceStepError::Frame(error)))
        }
    }
}

/// Samples with their time scales and exact TT seconds
/// ([`exact_tt_seconds`]), ordered by time, exactly; samples at one time keep
/// the caller's order.
fn order_by_tt(
    samples: &[EcefSample],
    scale: TimeScale,
) -> Vec<(TimeScales, &EcefSample, ExactSeconds)> {
    let mut ordered: Vec<(TimeScales, &EcefSample, ExactSeconds)> = samples
        .iter()
        .map(|s| {
            let ts = s.epoch.time_scales(scale);
            let tt = exact_tt_seconds(s.epoch, &ts, scale);
            (ts, s, tt)
        })
        .collect();
    ordered.sort_by(|a, b| a.2.sub(&b.2).sign());
    ordered
}

fn instant_from_calendar(
    epoch: CalendarEpoch,
    scale: TimeScale,
) -> Result<Instant, ReducedOrbitSourceError> {
    let (jd_whole, fraction) = split_julian_date(
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        epoch.second,
    );
    let split = JulianDateSplit::new(jd_whole, fraction)
        .map_err(|_| ReducedOrbitSourceError::InvalidWindow)?;
    Ok(Instant::from_julian_date(scale, split))
}

fn julian_date_from_calendar(epoch: CalendarEpoch) -> JulianDate {
    let (jd_whole, fraction) = split_julian_date(
        epoch.year,
        epoch.month,
        epoch.day,
        epoch.hour,
        epoch.minute,
        epoch.second,
    );
    JulianDate(jd_whole, fraction)
}

fn rounded_segment_s(segment_s: f64) -> Result<i64, ReducedOrbitSourceError> {
    if !segment_s.is_finite() || segment_s <= 0.0 {
        return Err(ReducedOrbitSourceError::InvalidSegment);
    }
    let rounded = segment_s.round();
    if rounded < 1.0 || rounded > i64::MAX as f64 {
        return Err(ReducedOrbitSourceError::InvalidSegment);
    }
    Ok(rounded as i64)
}

// ---------------------------------------------------------------------------
// Piecewise fit/evaluation.
// ---------------------------------------------------------------------------

// The fit/segmentation time axis is a monotonic continuous-seconds mapping on a
// JD-origin (`jdn * 86400 + sod`) axis. This must stay bit-identical: the large
// absolute magnitude sets the ULP at which sub-second epochs round near segment
// boundaries, so a different origin (e.g. J2000 seconds) would shift sample
// inclusion. The forward/inverse pair below is that exact legacy arithmetic.
fn calendar_seconds(t: CalendarEpoch) -> f64 {
    julian_day_number(t.year, t.month, t.day) as f64 * SECONDS_PER_DAY
        + (t.hour as f64) * SECONDS_PER_HOUR
        + (t.minute as f64) * SECONDS_PER_MINUTE
        + t.second
}

fn calendar_from_seconds(total_s: f64) -> CalendarEpoch {
    let mut jdn = (total_s / SECONDS_PER_DAY).floor() as i64;
    let mut sod = total_s - jdn as f64 * SECONDS_PER_DAY;
    if sod < 0.0 {
        jdn -= 1;
        sod += SECONDS_PER_DAY;
    }
    if sod >= SECONDS_PER_DAY {
        jdn += 1;
        sod -= SECONDS_PER_DAY;
    }

    let (year, month, day) = civil_from_julian_day_number(jdn);
    let hour = (sod / SECONDS_PER_HOUR).floor() as i32;
    let rem = sod - hour as f64 * SECONDS_PER_HOUR;
    let minute = (rem / SECONDS_PER_MINUTE).floor() as i32;
    let second = rem - minute as f64 * SECONDS_PER_MINUTE;

    CalendarEpoch::new(year as i32, month as i32, day as i32, hour, minute, second)
}

fn calendar_add_seconds(t: CalendarEpoch, seconds: i64) -> CalendarEpoch {
    calendar_from_seconds(calendar_seconds(t) + seconds as f64)
}

/// The segments of `[t0, t1]` in order, each with whether it is the last.
///
/// They are formed one at a time: a window can hold more segments than fit in
/// memory, and a fit ends at the first inner segment with too few samples.
fn segment_bounds(
    t0: CalendarEpoch,
    t1: CalendarEpoch,
    segment_s: i64,
) -> Result<impl Iterator<Item = (CalendarEpoch, CalendarEpoch, bool)>, PiecewiseOrbitError> {
    if segment_s < 1 {
        return Err(PiecewiseOrbitError::InvalidSegment);
    }
    if calendar_seconds(t1) <= calendar_seconds(t0) {
        return Err(PiecewiseOrbitError::Reduced(
            ReducedOrbitError::InvalidWindow,
        ));
    }

    let end_s = calendar_seconds(t1);
    let mut next = Some(t0);
    Ok(std::iter::from_fn(move || {
        let seg_t0 = next?;
        let mut seg_t1 = calendar_add_seconds(seg_t0, segment_s);
        if calendar_seconds(seg_t1) > end_s {
            seg_t1 = t1;
        }
        next = (calendar_seconds(seg_t1) < end_s).then_some(seg_t1);
        Some((seg_t0, seg_t1, next.is_none()))
    }))
}

fn is_too_few_or_invalid_window(e: &ReducedOrbitError) -> bool {
    matches!(
        e,
        ReducedOrbitError::TooFewSamples { .. } | ReducedOrbitError::InvalidWindow
    )
}

fn sample_in_bounds(sample: CalendarEpoch, t0: CalendarEpoch, t1: CalendarEpoch) -> bool {
    let s = calendar_seconds(sample);
    s >= calendar_seconds(t0) && s <= calendar_seconds(t1)
}

/// Fit contiguous reduced-orbit segments over `[t0, t1]`.
///
/// `segment_s` is the positive, already-rounded segment length in whole
/// seconds. The final short segment may be dropped if it has too few samples;
/// interior under-covered segments surface an error because they would create a
/// coverage gap. Sample epochs are partitioned by civil calendar seconds, while
/// each segment fit still interprets those epochs in `scale` for frame
/// transforms.
pub fn fit_piecewise(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
    t0: CalendarEpoch,
    t1: CalendarEpoch,
    segment_s: i64,
) -> Result<PiecewiseOrbit, PiecewiseOrbitError> {
    fit_piecewise_with_validity(
        samples,
        scale,
        model,
        t0,
        t1,
        segment_s,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_piecewise`] under an explicit UT1 [`ValidityMode`], with the policy
/// of [`fit_with_validity`] across every segment.
#[allow(clippy::too_many_arguments)]
pub fn fit_piecewise_with_validity(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
    t0: CalendarEpoch,
    t1: CalendarEpoch,
    segment_s: i64,
    mode: ValidityMode,
) -> Result<Validated<PiecewiseOrbit>, PiecewiseOrbitError> {
    let gate = Ut1Gate::new(mode);
    let orbit = fit_piecewise_gated(samples, scale, model, t0, t1, segment_s, &gate)?;
    finish_piecewise(&gate, orbit)
}

fn finish_piecewise<T>(gate: &Ut1Gate, value: T) -> Result<Validated<T>, PiecewiseOrbitError> {
    gate.finish(value)
        .map_err(|error| PiecewiseOrbitError::Reduced(frame_input(error)))
}

#[allow(clippy::too_many_arguments)]
fn fit_piecewise_gated(
    samples: &[EcefSample],
    scale: TimeScale,
    model: Model,
    t0: CalendarEpoch,
    t1: CalendarEpoch,
    segment_s: i64,
    gate: &Ut1Gate,
) -> Result<PiecewiseOrbit, PiecewiseOrbitError> {
    let bounds = segment_bounds(t0, t1, segment_s)?;
    let mut segments = Vec::new();

    for (seg_t0, seg_t1, is_last) in bounds {
        let subset: Vec<EcefSample> = samples
            .iter()
            .copied()
            .filter(|s| sample_in_bounds(s.epoch, seg_t0, seg_t1))
            .collect();

        match fit_with_model_gated(&subset, scale, model, gate) {
            Ok(orbit) => segments.push(PiecewiseSegment {
                t0: seg_t0,
                t1: seg_t1,
                orbit,
            }),
            Err(e) if is_last && is_too_few_or_invalid_window(&e) => {}
            Err(e) => return Err(PiecewiseOrbitError::Reduced(e)),
        }
    }

    let Some(last) = segments.last() else {
        return Err(PiecewiseOrbitError::TooFewSamples {
            got: 0,
            required: MIN_SAMPLES,
        });
    };

    Ok(PiecewiseOrbit {
        model,
        t0,
        t1: last.t1,
        segment_s,
        segments,
    })
}

/// Return the segment covering `epoch`.
///
/// Interior boundaries resolve to the later segment; the exact end of the final
/// segment resolves to that final segment.
pub fn select_piecewise_segment(
    piecewise: &PiecewiseOrbit,
    epoch: CalendarEpoch,
) -> Result<&PiecewiseSegment, PiecewiseOrbitError> {
    validate_piecewise_segments(piecewise)?;
    let e = calendar_seconds(epoch);
    if e < calendar_seconds(piecewise.t0) || e > calendar_seconds(piecewise.t1) {
        return Err(PiecewiseOrbitError::OutOfRange);
    }

    let Some((last, rest)) = piecewise.segments.split_last() else {
        return Err(PiecewiseOrbitError::OutOfRange);
    };

    for seg in rest {
        if e >= calendar_seconds(seg.t0) && e < calendar_seconds(seg.t1) {
            return Ok(seg);
        }
    }

    if e >= calendar_seconds(last.t0) && e <= calendar_seconds(last.t1) {
        Ok(last)
    } else {
        Err(PiecewiseOrbitError::OutOfRange)
    }
}

fn validate_piecewise_segments(piecewise: &PiecewiseOrbit) -> Result<(), PiecewiseOrbitError> {
    if piecewise.segment_s < 1 {
        return Err(PiecewiseOrbitError::InvalidSegment);
    }
    validate::require_strictly_increasing(
        piecewise
            .segments
            .iter()
            .map(|segment| calendar_seconds(segment.t0)),
        "piecewise.segments.t0",
    )
    .map_err(map_piecewise_order_error)?;

    for segment in &piecewise.segments {
        validate::require_strictly_increasing(
            [calendar_seconds(segment.t0), calendar_seconds(segment.t1)],
            "piecewise.segment bounds",
        )
        .map_err(map_piecewise_order_error)?;
    }
    Ok(())
}

fn map_piecewise_order_error(error: validate::FieldError) -> PiecewiseOrbitError {
    let reason = match error {
        validate::FieldError::NonFinite { .. } => "must be finite",
        validate::FieldError::OutOfRange { .. } => "must be strictly increasing",
        _ => error.reason(),
    };
    PiecewiseOrbitError::Reduced(invalid_input(error.field(), reason))
}

/// Evaluate a piecewise reduced orbit at `epoch`.
pub fn piecewise_position(
    piecewise: &PiecewiseOrbit,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
) -> Result<[f64; 3], PiecewiseOrbitError> {
    piecewise_position_with_validity(piecewise, epoch, scale, frame, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`piecewise_position`] under an explicit UT1 [`ValidityMode`], as
/// [`position_with_validity`].
pub fn piecewise_position_with_validity(
    piecewise: &PiecewiseOrbit,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    mode: ValidityMode,
) -> Result<Validated<[f64; 3]>, PiecewiseOrbitError> {
    let gate = Ut1Gate::new(mode);
    let r = piecewise_position_gated(piecewise, epoch, scale, frame, &gate)?;
    finish_piecewise(&gate, r)
}

fn piecewise_position_gated(
    piecewise: &PiecewiseOrbit,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    gate: &Ut1Gate,
) -> Result<[f64; 3], PiecewiseOrbitError> {
    validate_calendar_epoch(epoch, scale, "epoch").map_err(PiecewiseOrbitError::Reduced)?;
    let seg = select_piecewise_segment(piecewise, epoch)?;
    position_gated(&seg.orbit.elements, epoch, scale, frame, gate)
        .map_err(PiecewiseOrbitError::Reduced)
}

/// Evaluate piecewise reduced-orbit position and velocity at `epoch`.
pub fn piecewise_position_velocity(
    piecewise: &PiecewiseOrbit,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
) -> Result<([f64; 3], [f64; 3]), PiecewiseOrbitError> {
    piecewise_position_velocity_with_validity(piecewise, epoch, scale, frame, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`piecewise_position_velocity`] under an explicit UT1 [`ValidityMode`], as
/// [`position_with_validity`].
pub fn piecewise_position_velocity_with_validity(
    piecewise: &PiecewiseOrbit,
    epoch: CalendarEpoch,
    scale: TimeScale,
    frame: Frame,
    mode: ValidityMode,
) -> Result<Validated<PositionVelocity>, PiecewiseOrbitError> {
    validate_calendar_epoch(epoch, scale, "epoch").map_err(PiecewiseOrbitError::Reduced)?;
    let seg = select_piecewise_segment(piecewise, epoch)?;
    let gate = Ut1Gate::new(mode);
    let state = position_velocity_gated(&seg.orbit.elements, epoch, scale, frame, &gate)
        .map_err(PiecewiseOrbitError::Reduced)?;
    finish_piecewise(&gate, state)
}

/// Evaluate a piecewise model against truth ECEF samples.
///
/// Truth samples outside the model span are skipped, matching the source-backed
/// single-model drift behavior when product coverage clips a requested horizon.
pub fn piecewise_drift(
    piecewise: &PiecewiseOrbit,
    truth: &[EcefSample],
    scale: TimeScale,
    threshold_m: f64,
) -> Result<DriftReport, PiecewiseOrbitError> {
    piecewise_drift_with_validity(piecewise, truth, scale, threshold_m, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`piecewise_drift`] under an explicit UT1 [`ValidityMode`], as
/// [`drift_with_validity`].
pub fn piecewise_drift_with_validity(
    piecewise: &PiecewiseOrbit,
    truth: &[EcefSample],
    scale: TimeScale,
    threshold_m: f64,
    mode: ValidityMode,
) -> Result<Validated<DriftReport>, PiecewiseOrbitError> {
    let gate = Ut1Gate::new(mode);
    let report = piecewise_drift_gated(piecewise, truth, scale, threshold_m, &gate)?;
    finish_piecewise(&gate, report)
}

fn piecewise_drift_gated(
    piecewise: &PiecewiseOrbit,
    truth: &[EcefSample],
    scale: TimeScale,
    threshold_m: f64,
    gate: &Ut1Gate,
) -> Result<DriftReport, PiecewiseOrbitError> {
    validate::finite(threshold_m, "threshold_m")
        .map_err(non_finite)
        .map_err(PiecewiseOrbitError::Reduced)?;
    if truth.is_empty() {
        return Ok(DriftReport {
            per_epoch: Vec::new(),
            max_m: 0.0,
            rms_m: 0.0,
            threshold_horizon: None,
            threshold_index: None,
        });
    }

    let mut per_epoch = Vec::with_capacity(truth.len());
    let mut squared_errors = Vec::with_capacity(truth.len());
    let mut max_m = 0.0_f64;
    let mut threshold_horizon = None;
    let mut threshold_index = None;

    for s in truth {
        validate_truth_sample(s, scale).map_err(PiecewiseOrbitError::Reduced)?;
        // A truth epoch outside the piecewise model's coverage is skipped;
        // any other failure, a UT1 refusal included, fails the report.
        let model = match piecewise_position_gated(piecewise, s.epoch, scale, Frame::Ecef, gate) {
            Ok(model) => model,
            Err(PiecewiseOrbitError::OutOfRange) => continue,
            Err(error) => return Err(error),
        };
        let err = drift_error_m(model, s).map_err(PiecewiseOrbitError::Reduced)?;
        squared_errors.push(err * err);
        if err > max_m {
            max_m = err;
        }
        if threshold_horizon.is_none() && err > threshold_m {
            threshold_horizon = Some(s.epoch);
            threshold_index = Some(per_epoch.len());
        }
        per_epoch.push(DriftEntry {
            epoch: s.epoch,
            error_m: err,
        });
    }

    if per_epoch.is_empty() {
        return Err(PiecewiseOrbitError::TooFewSamples {
            got: 0,
            required: 1,
        });
    }

    finish_drift_report(
        per_epoch,
        &squared_errors,
        max_m,
        threshold_horizon,
        threshold_index,
    )
    .map_err(PiecewiseOrbitError::Reduced)
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;
