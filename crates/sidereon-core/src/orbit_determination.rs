//! SP3-anchored numerical orbit determination and residual ledgers.
//!
//! The fit estimates one inertial Cartesian initial state per satellite from a
//! batch of precise ephemeris samples. Input positions follow the SP3 convention:
//! ITRS/ECEF meters at scale-tagged epochs. They are transformed to GCRS
//! kilometers with the shared frame pipeline before the numerical propagator is
//! evaluated. Reported residuals are projected into the propagated state's RTN
//! frame and accumulated per satellite and per constellation, labelled with
//! the samples' own time scale. The trajectory is propagated as described in
//! "Time argument" below; the fitted initial state, and a caller-supplied
//! seed, carry the TDB epoch of the first sample.
//!
//! # State-only estimation
//!
//! The default estimator tries the normalized QR fit with six Cartesian
//! drivers and the convergence settings of [`OrbitParameterFitOptions::default`].
//! It uses a supplied seed or the first observation's velocity when available.
//! For nine equally spaced TT epochs it can estimate the initial velocity
//! from the derivative of the position interpolant. Short or irregular arcs
//! use a Herrick–Gibbs seed or a first difference.
//!
//! If normalized QR fails, the default returns the trust-region result.
//! Selecting a non-default linear solver or stopping tolerance uses trust
//! region directly. [`OrbitFitEstimator`] also permits selecting either fit
//! explicitly.
//!
//! # Force-parameter estimation
//!
//! [`fit_sp3_ecef_orbit_parameters`] and [`fit_inertial_orbit_parameters`]
//! estimate the initial Cartesian state of one satellite together with
//! selected dynamic parameters of its force models from the positions of an
//! arc: the cannonball solar radiation pressure coefficient
//! ([`SolarRadiationPressure::CR_PARAMETER`]), empirical accelerations in the
//! radial, along-track and cross-track frame ([`EmpiricalRtnAcceleration`]),
//! or any parameter a [`ForceModel`] lists through
//! [`ForceModel::parameters`]. The estimator reads parameters only through
//! that interface, so a force model added later plugs in by implementing it.
//!
//! ## Method
//!
//! Weighted batch least squares, iterated by Gauss-Newton (Montenbruck &
//! Gill, "Satellite Orbits", section 8.1). The partial derivatives of the
//! modelled positions with respect to the initial state and the force
//! parameters are the state transition and sensitivity matrices integrated
//! with the trajectory from the variational equations (section 7.2); no
//! perturbed trajectory is propagated.
//!
//! By default, [`OrbitParameterFitOptions::default`] selects
//! [`OrbitParameterEstimator::NormalizedQr`] with
//! `integrator = IntegratorKind::Dp54` and `integrator_options.method = None`,
//! which resolves to Dormand–Prince 8(5,3) (`position_tolerance_m = 1.0e-6` m
//! via `integrator_options.abs_tol`, `min_step = 1.0e-3` s,
//! `max_step = 300.0` s, `max_iterations = 40`, `convergence_threshold = 1.0e-3`,
//! `observation_sigma_m = 1.0` m). Both estimators resolve the effective
//! integrator with one rule: an explicit `integrator_options.method` takes
//! precedence; otherwise [`IntegratorKind::Rk4`] selects RK4; otherwise
//! ([`IntegratorKind::Dp54`]) each estimator uses its own default
//! (Dormand–Prince 8(5,3) for [`OrbitParameterEstimator::NormalizedQr`] and
//! Dormand–Prince 5(4) for [`OrbitParameterEstimator::ColumnScaled`]). With
//! Dormand–Prince 8(5,3), [`OrbitParameterEstimator::NormalizedQr`] integrates
//! the SI Cartesian system with eclipse boundary detection and Jacobian resets,
//! reproducing Orekit 13.1.10's `BatchLSEstimator` bit for bit; with
//! Dormand–Prince 5(4) or RK4 it integrates the SI system with the crate's
//! existing DP54 or RK4 variational integrator and handles shadow boundaries
//! directly in the force evaluations, as [`OrbitParameterEstimator::ColumnScaled`]
//! does. In every case it solves the weighted design matrix by QR factorization
//! in normalized driver units and checks each normalized component against
//! [`OrbitParameterFitOptions::convergence_threshold`].
//!
//! The 4.2.0 algorithm remains available by selecting
//! [`OrbitParameterEstimator::ColumnScaled`] with
//! `integrator_options = IntegratorOptions::default()` and
//! `max_iterations = 25` (`integrator` is already [`IntegratorKind::Dp54`] and
//! `integrator_options.method` is `None`). It
//! integrates the variational equations with [`propagate_variational`], scales
//! the columns of the weighted design matrix to unit length and solves it by
//! singular value decomposition (section 8.2), which also gives the condition
//! number of the normal equations. A step whose predicted decrease of the
//! weighted sum of squared residuals is large enough for the sum to resolve,
//! and which raises the sum instead, is halved, at most eight times; smaller
//! steps are taken whole, because the sum carries the integration error of the
//! trajectory and cannot rank them. The iteration has converged when a whole
//! step `dx` is shorter than [`OrbitParameterFitOptions::convergence_threshold`]
//! formal standard deviations: `sqrt(dx^T N dx)`, with `N` the normal matrix
//! of the a-priori weights. That length bounds the move of every parameter by
//! the same fraction of its formal standard deviation and, unlike the
//! parameters' moves taken one at a time, also bounds the move along
//! well-determined combinations of strongly correlated parameters. The result
//! is linearized at the last estimate.
//!
//! ## Weights, variance factor and covariance
//!
//! Every position component carries the weight `1 / sigma^2` with `sigma` =
//! [`OrbitParameterFitOptions::observation_sigma_m`]. With `m` residual
//! components (three per observation) and `n` estimated parameters, the
//! a-posteriori variance factor is `s0^2 = sum((o - c)^2 / sigma^2) / (m - n)`.
//! For every estimator, [`OrbitParameterFit::covariance`] reports the
//! a-posteriori scaled covariance `s0^2 (H^T W H)^-1` (section 8.1) in
//! [`OrbitParameterCovariance::Estimated`], which is independent of `sigma`
//! (for [`OrbitParameterEstimator::NormalizedQr`], each element is formed as
//! `variance_factor * c_ij` from Orekit's physical covariance `c_ij`, keeping
//! Orekit's scale-free correlations). Unscaled physical formal covariance
//! `(H^T W H)^-1` at the configured `sigma` is exposed through
//! [`FormalOrbitParameterFit::formal_covariance`] via
//! [`fit_inertial_orbit_parameters_with_formal_covariance`] or
//! [`fit_sp3_ecef_orbit_parameters_with_formal_covariance`] (and their
//! `_and_validity` variants), including when `m == n`. An arc with `m <= n`,
//! or whose formal or scaled covariance is singular or non-finite, reports
//! [`OrbitParameterCovariance::Unbounded`] on [`OrbitParameterFit`].
//!
//! ## Time argument
//!
//! Both fits, the state-only fit above included, convert every sample epoch
//! from its own time scale to TT and to TDB through the crate's time scales.
//! The equations of motion of an Earth satellite are
//! integrated with Terrestrial Time as the time argument (IERS Conventions
//! 2010, chapter 10), so the time between two samples is the difference of
//! their TT, exact SI seconds, which a difference of TDB is not (it departs
//! by up to 3.4e-10 of itself). The default
//! [`OrbitParameterEstimator::NormalizedQr`] estimator stores split TT epochs
//! and passes elapsed TT durations to the selected integrator. Normalized QR
//! uses each sample's TDB at its epoch and confines the frame, UT1 and
//! space-weather queries of the built-in force models to the observed arc
//! during seeding, iteration and residual evaluation. A custom force model can
//! query the attached frame provider at other epochs as well, and the
//! provider's own coverage decides those.
//! Dormand–Prince 8(5,3) buffers the measurement pass by one second on either
//! side when the force models need no frame or weather data there.
//! The IERS 2010 Earth orientation provider uses split TT for SP3 transforms;
//! other providers use TDB unless they override
//! [`EarthOrientationProvider::orientation_at_tt`]. In
//! [`OrbitParameterEstimator::ColumnScaled`] and [`OrbitFitEstimator::TrustRegion`], the force
//! models receive TDB as [`ForceModel::acceleration`] specifies: each sample's
//! own TDB at its epoch and, between samples, TDB that never leaves the span
//! of the two, so a body-fixed frame provider covering the samples' TDB covers
//! every evaluation. The analytic Sun and Moon series, defined in TT, are
//! evaluated at the TT of that TDB. The fitted initial state and the residual
//! epochs are TDB. [`OrbitRtnResidual::variational_epoch`] supplies elapsed TT
//! and TDB to [`propagate_variational`]. [`StatePropagator`] shares the same
//! TT/TDB epoch mapping and integrator, mapping requested TDB epochs to
//! elapsed TT through [`crate::astro::time::tt_from_tdb_j2000_seconds`].
//!
//! ## Default force model and validation
//!
//! [`OrbitParameterFitOptions::default`] uses
//! [`ForceModelKind::earth_phase_a`]`(None)`: central Earth gravity,
//! axisymmetric GCRF zonal harmonics J2 through J6, Sun and Moon third-body
//! point-mass gravity, and the geocentric Schwarzschild correction. With the
//! default [`PropagationContext`], the third-body Sun and Moon positions come
//! from the crate's analytic series (mean-of-date series rotated to GCRS by
//! IAU 2006 precession and frame bias), which has no built-in Orekit
//! counterpart; attaching a JPL DE ephemeris through
//! [`PropagationContext::with_de_ephemeris`] matches Orekit's built-in
//! `CelestialBodyFactory` ephemerides directly.
//!
//! `tests/orbit_parameter_fit_orekit.rs` pins the estimates, the unscaled
//! physical formal covariance (`FormalOrbitParameterFit::formal_covariance`),
//! the a-posteriori scaled covariance (`OrbitParameterFit::covariance`,
//! `variance_factor * c_ij`), the correlations, the variance factor, the
//! post-fit residuals, and the iteration counts bit for bit against Orekit
//! 13.1.10's `BatchLSEstimator`, run on GPS G03 of the CODE MGEX final orbit
//! of 2020-06-25 (`tests/fixtures/sp3/COD0MGXFIN_20201770000_01D_05M_ORB.SP3`)
//! and synthetic eclipse arcs: verbatim default options with
//! `earth_phase_a(None)` (both analytic Sun/Moon and DE440), cannonball SRP,
//! ECOM2 with configured degrees, empirical RTN accelerations, penumbra and
//! shadow boundary crossings, and direct IERS 2010 SP3 frame transforms.
//!
//! [`SolarRadiationPressure::CR_PARAMETER`]: crate::astro::forces::SolarRadiationPressure::CR_PARAMETER
//! [`EmpiricalRtnAcceleration`]: crate::astro::forces::EmpiricalRtnAcceleration
//! [`ForceModel`]: crate::astro::forces::ForceModel
//! [`ForceModel::parameters`]: crate::astro::forces::ForceModel::parameters
//! [`ForceModel::acceleration`]: crate::astro::forces::ForceModel::acceleration
//! [`propagate_variational`]: crate::astro::propagator::propagate_variational

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, DVector};

use crate::astro::covariance::{rtn_to_eci_rotation, RtnFrameError};
use crate::astro::error::PropagationError;
use crate::astro::forces::{DragParameters, ForceModel, SpaceWeatherSource};
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::frames::orientation::{EarthOrientation, EarthOrientationProvider};
use crate::astro::frames::transforms::{
    gcrs_to_itrs_matrix, mat3_vec3_mul, trust_region_itrs_rotation, FrameTransformError, Ut1Gate,
};
use crate::astro::iod;
use crate::astro::math::least_squares::{
    self, singular_value_diagnostics, solve_trf_with, LeastSquaresProblem, SolveError,
    SolveOptions, Status, TrustRegionSolve,
};
use crate::astro::math::portable;
use crate::astro::math::{mat3, vec3};
use crate::astro::propagator::variational::{checked_integration_method, propagate_trajectory};
use crate::astro::propagator::{
    ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions, PropagationContext,
    StatePropagator, VariationalEpoch, VariationalEquations,
};
use crate::astro::state::CartesianState;
use crate::astro::time::civil::{
    civil_fields_from_j2000_seconds, civil_leap_split, exact_j2000_seconds_of_split,
    j2000_seconds_from_split, seconds_from_split_exact,
};
use crate::astro::time::exact::ExactSeconds;
use crate::astro::time::model::{Instant, InstantRepr, TimeScale};
use crate::astro::time::scales::TimeScales;
use crate::astro::time::{Validated, ValidityMode};
use crate::constants::{J2000_JD, M_PER_KM, SECONDS_PER_DAY};
use crate::geometry_quality::{classify, GeometryQuality, GeometryQualityThresholds};
use crate::sp3::{sp3_ecef_state_to_eci, PreciseEphemerisSample, PreciseEphemerisStateSample, Sp3};
use crate::{GnssSatelliteId, GnssSystem};

#[cfg(all(test, sidereon_repo_tests))]
pub(crate) mod coverage_tests;
#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
pub(crate) mod options_tests;
mod orekit;
mod parameters;

pub use parameters::{
    fit_inertial_orbit_parameters, fit_inertial_orbit_parameters_with_formal_covariance,
    fit_inertial_orbit_parameters_with_formal_covariance_and_validity,
    fit_inertial_orbit_parameters_with_validity, fit_sp3_ecef_orbit_parameters,
    fit_sp3_ecef_orbit_parameters_with_formal_covariance,
    fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity,
    fit_sp3_ecef_orbit_parameters_with_validity, EstimatedForceParameter,
    FormalOrbitParameterCovariance, FormalOrbitParameterFit, InertialPositionSample,
    NormalizedQrOptions, OrbitParameterCovariance, OrbitParameterEstimator, OrbitParameterFit,
    OrbitParameterFitError, OrbitParameterFitOptions, OrbitRtnResidual, STATE_PARAMETER_NAMES,
};

const STATE_PARAM_COUNT: usize = 6;
const MIN_SEED_SAMPLES: usize = 2;
const DEFAULT_MIN_LEDGER_SAMPLES: usize = 3;
const DEFAULT_FIT_SOLVER_OPTIONS: SolveOptions = SolveOptions {
    gtol: 1.0e-12,
    ftol: 1.0e-12,
    xtol: 1.0e-12,
    max_nfev: 500,
};
const DEFAULT_FIT_LINEAR_SOLVE: TrustRegionSolve = TrustRegionSolve::OwnedGaussianFirstTie;
// The propagated position is obtained by subtracting nearly equal kilometre
// coordinates. A sqrt-eps perturbation in the scaled state can therefore be
// below the useful resolution of the propagation/frame chain. Keep the
// physical perturbation at 1 m and 1 mm/s before converting it to scaled
// parameter coordinates.
const ORBIT_FD_MIN_POSITION_STEP_KM: f64 = 1.0e-3;
const ORBIT_FD_MIN_VELOCITY_STEP_KM_S: f64 = 1.0e-6;

/// Least-squares estimator for a state-only precise-orbit fit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OrbitFitEstimator {
    /// Try normalized QR and use trust region if it fails. Non-default
    /// trust-region stopping tolerances or linear solver select trust region directly.
    #[default]
    Auto,
    /// Orekit's normalized Gauss–Newton iteration with six Cartesian drivers.
    /// Returns an error if the fit fails.
    NormalizedQr,
    /// The 4.3.0 Levenberg-damped solver with a finite-difference Jacobian,
    /// using the current force model.
    TrustRegion,
}

/// Options controlling a precise-orbit fit.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct OrbitFitOptions {
    /// Estimator selection and recovery policy. Defaults to [`OrbitFitEstimator::Auto`].
    pub estimator: OrbitFitEstimator,
    /// Force model used by the numerical propagator.
    pub force_model: ForceModelKind,
    /// With the default method selection, [`IntegratorKind::Dp54`] uses
    /// Dormand–Prince 8(5,3) for normalized QR and 5(4) for trust region.
    pub integrator: IntegratorKind,
    /// Step-size and tolerance controls for propagation. Normalized QR uses
    /// the orbit-parameter fit's default position tolerance and step bounds
    /// for fields left at their defaults.
    /// With `None` or `Some(Automatic)`, trust region retains the 4.3.0
    /// integration method selection and uses the 4.3.0 formulas for its
    /// ITRS position rotation, Herrick–Gibbs seed, covariance and RTN
    /// projection. An explicit method uses the current propagation and
    /// observation arithmetic.
    pub integrator_options: IntegratorOptions,
    /// Trust region reads all stopping tolerances and the evaluation budget.
    /// Normalized QR uses the orbit-parameter fit's convergence threshold
    /// and limits, with `max_nfev` as an additional evaluation limit.
    /// Under [`OrbitFitEstimator::Auto`], changing `gtol`, `ftol` or `xtol`
    /// from this fit's defaults selects trust region directly.
    pub solver_options: SolveOptions,
    /// Dense subproblem solver used by trust region. Under
    /// [`OrbitFitEstimator::Auto`], a non-default solver selects it directly.
    pub linear_solve: TrustRegionSolve,
    /// Geometry classifier thresholds for the final design matrix.
    pub geometry_thresholds: GeometryQualityThresholds,
    /// Minimum residual count before a ledger entry is no longer marked low-n.
    pub min_ledger_samples: usize,
    /// Optional atmospheric drag parameters layered on the selected force model.
    pub drag: Option<DragParameters>,
    /// Optional per-epoch space-weather source for drag.
    pub space_weather: Option<SpaceWeatherSource>,
    /// Propagation context shared with force models during fitting. Tide
    /// force models require a body-fixed frame provider here.
    pub propagation_context: PropagationContext,
}

impl Default for OrbitFitOptions {
    fn default() -> Self {
        Self {
            estimator: OrbitFitEstimator::Auto,
            force_model: ForceModelKind::earth_phase_a(None),
            integrator: IntegratorKind::Dp54,
            integrator_options: IntegratorOptions::default(),
            solver_options: DEFAULT_FIT_SOLVER_OPTIONS,
            linear_solve: DEFAULT_FIT_LINEAR_SOLVE,
            geometry_thresholds: GeometryQualityThresholds::default(),
            min_ledger_samples: DEFAULT_MIN_LEDGER_SAMPLES,
            drag: None,
            space_weather: None,
            propagation_context: PropagationContext::default(),
        }
    }
}

impl OrbitFitOptions {
    /// Select the damped finite-difference fit and its default integration
    /// settings. Use [`TrustRegionSolve::OwnedGaussianFirstTie`] for fixed-order
    /// Gaussian elimination.
    pub fn trust_region(linear_solve: TrustRegionSolve) -> Self {
        Self {
            estimator: OrbitFitEstimator::TrustRegion,
            linear_solve,
            ..Self::default()
        }
    }

    /// Set [`Self::estimator`].
    #[must_use]
    pub fn with_estimator(mut self, estimator: OrbitFitEstimator) -> Self {
        self.estimator = estimator;
        self
    }

    /// Set [`Self::force_model`].
    #[must_use]
    pub fn with_force_model(mut self, force_model: ForceModelKind) -> Self {
        self.force_model = force_model;
        self
    }

    /// Set [`Self::integrator`].
    #[must_use]
    pub fn with_integrator(mut self, integrator: IntegratorKind) -> Self {
        self.integrator = integrator;
        self
    }

    /// Set [`Self::integrator_options`].
    #[must_use]
    pub fn with_integrator_options(mut self, integrator_options: IntegratorOptions) -> Self {
        self.integrator_options = integrator_options;
        self
    }

    /// Set [`Self::solver_options`].
    #[must_use]
    pub fn with_solver_options(mut self, solver_options: SolveOptions) -> Self {
        self.solver_options = solver_options;
        self
    }

    /// Set [`Self::linear_solve`].
    #[must_use]
    pub fn with_linear_solve(mut self, linear_solve: TrustRegionSolve) -> Self {
        self.linear_solve = linear_solve;
        self
    }

    /// Set [`Self::geometry_thresholds`].
    #[must_use]
    pub fn with_geometry_thresholds(
        mut self,
        geometry_thresholds: GeometryQualityThresholds,
    ) -> Self {
        self.geometry_thresholds = geometry_thresholds;
        self
    }

    /// Set [`Self::min_ledger_samples`].
    #[must_use]
    pub fn with_min_ledger_samples(mut self, min_ledger_samples: usize) -> Self {
        self.min_ledger_samples = min_ledger_samples;
        self
    }

    /// Set [`Self::drag`].
    #[must_use]
    pub fn with_drag(mut self, drag: Option<DragParameters>) -> Self {
        self.drag = drag;
        self
    }

    /// Set [`Self::space_weather`].
    #[must_use]
    pub fn with_space_weather(mut self, space_weather: Option<SpaceWeatherSource>) -> Self {
        self.space_weather = space_weather;
        self
    }

    /// Set [`Self::propagation_context`].
    #[must_use]
    pub fn with_propagation_context(mut self, propagation_context: PropagationContext) -> Self {
        self.propagation_context = propagation_context;
        self
    }

    fn has_custom_trust_region_settings(&self) -> bool {
        self.linear_solve != DEFAULT_FIT_LINEAR_SOLVE
            || self.solver_options.gtol != DEFAULT_FIT_SOLVER_OPTIONS.gtol
            || self.solver_options.ftol != DEFAULT_FIT_SOLVER_OPTIONS.ftol
            || self.solver_options.xtol != DEFAULT_FIT_SOLVER_OPTIONS.xtol
    }

    fn uses_release_trust_region(&self) -> bool {
        matches!(
            self.integrator_options.method,
            None | Some(IntegrationMethod::Automatic)
        )
    }
}

/// State-covariance result for a fitted initial state.
#[derive(Debug, Clone, PartialEq)]
pub enum OrbitFitCovariance {
    /// Estimated row-major covariance for `[x_km, y_km, z_km, vx_km_s,
    /// vy_km_s, vz_km_s]`.
    Estimated {
        /// Row-major state covariance matrix.
        matrix: Box<[[f64; STATE_PARAM_COUNT]; STATE_PARAM_COUNT]>,
    },
    /// The arc has no positive residual degrees of freedom.
    Unbounded,
}

/// Initial-state fit result for one satellite.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitFitSolution {
    /// Satellite fitted by this solution.
    pub satellite: GnssSatelliteId,
    /// Estimated inertial initial state at the first sample, its epoch the
    /// TDB of that sample.
    pub initial_state: CartesianState,
    /// Fitted state covariance, or an unbounded marker for short arcs.
    pub covariance: OrbitFitCovariance,
    /// Singular-value geometry diagnostics for the final design matrix.
    pub geometry_quality: GeometryQuality,
    /// Three-dimensional RMS residual of the automatically seeded state, meters.
    pub seed_rms_3d_m: f64,
    /// Three-dimensional RMS residual of the fitted state, meters.
    pub fit_rms_3d_m: f64,
    /// Accepted nonlinear least-squares iterations.
    pub iterations: usize,
}

/// Arc span covered by a residual ledger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitArcSpan {
    /// Time scale shared by all residual epochs.
    pub time_scale: TimeScale,
    /// First residual epoch, seconds since J2000 in [`Self::time_scale`].
    pub start_j2000_s: f64,
    /// Last residual epoch, seconds since J2000 in [`Self::time_scale`].
    pub end_j2000_s: f64,
    /// `end_j2000_s - start_j2000_s`, seconds.
    pub duration_s: f64,
}

/// RTN residual RMS summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitResidualStats {
    /// Radial RMS residual, meters.
    pub radial_rms_m: f64,
    /// Along-track RMS residual, meters.
    pub along_rms_m: f64,
    /// Cross-track RMS residual, meters.
    pub cross_rms_m: f64,
    /// Three-dimensional RMS residual, meters.
    pub rms_3d_m: f64,
    /// Number of residual epochs accumulated into this entry.
    pub n: usize,
    /// Whether `n < OrbitFitOptions::min_ledger_samples` for this run.
    pub low_sample_count: bool,
}

/// Residual RMS ledger, grouped by satellite and constellation.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitResidualLedger {
    /// Per-satellite RTN residual RMS values.
    pub per_sat: BTreeMap<GnssSatelliteId, OrbitResidualStats>,
    /// Per-constellation RTN residual RMS values.
    pub per_constellation: BTreeMap<GnssSystem, OrbitResidualStats>,
    /// Time span covered by all residuals in this ledger.
    pub arc_span: OrbitArcSpan,
}

/// A provider whose UT1 policy an orbit fit checks against its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ut1ProviderRole {
    /// The Earth-orientation provider that rotates ECEF samples to GCRF.
    Orientation,
    /// The body-fixed frame provider in [`OrbitFitOptions::propagation_context`].
    Propagation,
}

/// Batch orbit-fit report for one or more satellites.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitFitReport {
    /// One fitted initial state per requested satellite.
    pub fits: BTreeMap<GnssSatelliteId, OrbitFitSolution>,
    /// RTN residual RMS ledger from the fitted states.
    pub ledger: OrbitResidualLedger,
}

/// One ECEF SP3 state sample paired with the Earth orientation for that epoch.
///
/// This is the state-sample fit input: the sample supplies ITRF position and
/// velocity, and the orientation supplies the cacheable GCRF/ITRF DCM plus
/// transport term for the same epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientedPreciseEphemerisStateSample {
    /// ECEF SP3 position and velocity sample.
    pub sample: PreciseEphemerisStateSample,
    /// Earth orientation evaluated at `sample.epoch`.
    pub orientation: EarthOrientation,
}

impl OrientedPreciseEphemerisStateSample {
    /// Pair an SP3 ECEF state sample with its evaluated Earth orientation.
    pub const fn new(sample: PreciseEphemerisStateSample, orientation: EarthOrientation) -> Self {
        Self {
            sample,
            orientation,
        }
    }
}

/// Error returned by precise-orbit fitting.
#[derive(Debug, Clone, thiserror::Error)]
pub enum OrbitFitError {
    /// No satellite was requested.
    #[error("no satellites selected for precise-orbit fitting")]
    EmptySelection,
    /// An option value is outside its accepted domain.
    #[error("invalid orbit-fit {field}: {reason}")]
    InvalidOption {
        /// Option field name.
        field: &'static str,
        /// Validation failure reason.
        reason: &'static str,
    },
    /// A satellite does not have enough samples to seed a state.
    #[error("satellite {satellite} has {got} samples; need at least {required}")]
    TooFewSamples {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Number of samples available.
        got: usize,
        /// Required sample count.
        required: usize,
    },
    /// A satellite's epochs are not strictly increasing.
    #[error("satellite {satellite} sample epochs are not strictly increasing")]
    NonMonotonicEpochs {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
    },
    /// Samples selected for one batch carry more than one time scale.
    #[error("precise-orbit fit samples carry mixed time scales")]
    MixedTimeScales,
    /// A sample epoch cannot be represented on the J2000 axis or time-scale
    /// bridge.
    #[error("satellite {satellite} has an invalid epoch: {reason}")]
    InvalidEpoch {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Validation failure reason.
        reason: String,
    },
    /// A sample position or fit state was non-finite.
    #[error("satellite {satellite} has an invalid observation: {reason}")]
    InvalidObservation {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Validation failure reason.
        reason: &'static str,
    },
    /// A frame conversion failed.
    #[error("satellite {satellite} frame transform failed: {source}")]
    Frame {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Source frame-transform error.
        source: FrameTransformError,
    },
    /// Propagation failed during the fit.
    #[error("satellite {satellite} propagation failed: {source}")]
    Propagation {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Source propagation error.
        source: PropagationError,
    },
    /// Least-squares failed before a usable fit report was produced.
    #[error("satellite {satellite} least-squares failed: {source}")]
    LeastSquares {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Source least-squares error.
        source: SolveError,
    },
    /// The final design matrix is rank deficient.
    #[error("satellite {satellite} has rank-deficient fit geometry")]
    SingularGeometry {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Geometry diagnostics from the singular design.
        geometry_quality: GeometryQuality,
    },
    /// The nonlinear least-squares iteration exhausted its evaluation budget.
    #[error("satellite {satellite} fit did not converge after {iterations} iterations")]
    DidNotConverge {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// Accepted iterations before termination.
        iterations: usize,
    },
    /// A fit read UT1 at an epoch outside the UT1 table, directly or through
    /// an orientation or propagation provider, under the fit's
    /// [`ValidityMode::Strict`].
    #[error("orbit fit reads UT1 outside the table: {0}")]
    Ut1OutsideCoverage(crate::astro::time::DegradeReason),
    /// The fit's UT1 [`ValidityMode`] differs from a provider's, so the fit and
    /// the provider would treat an epoch outside the UT1 table differently.
    #[error(
        "orbit fit UT1 mode {fit:?} differs from the {provider:?} provider's {provider_mode:?}"
    )]
    Ut1ValidityMismatch {
        /// The mode the fit was asked to run under.
        fit: ValidityMode,
        /// Which provider disagrees.
        provider: Ut1ProviderRole,
        /// That provider's mode.
        provider_mode: ValidityMode,
    },
    /// The RTN frame was undefined for a propagated state.
    #[error("satellite {satellite} RTN frame failed: {reason:?}")]
    RtnFrame {
        /// Satellite being fitted.
        satellite: GnssSatelliteId,
        /// RTN-frame failure reason.
        reason: RtnFrameError,
    },
}

/// Refusal of [`OrbitFitOptions`], or of their UT1 [`ValidityMode`].
///
/// No samples can be fitted with the refused options, except for fixed space
/// weather that is negative or not finite: a fit refuses it only when it reads
/// it, for a satellite between the drag cutoff altitude and 1000 km.
///
/// Each variant is the [`OrbitFitError`] variant of the same name that a fit
/// with these options returns, without a satellite.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum OrbitFitOptionsError {
    /// An option value is outside its accepted domain.
    #[error("invalid orbit-fit {field}: {reason}")]
    InvalidOption {
        /// Option field name.
        field: &'static str,
        /// Validation failure reason.
        reason: &'static str,
    },
    /// The fit's UT1 [`ValidityMode`] differs from a provider's.
    #[error(
        "orbit fit UT1 mode {fit:?} differs from the {provider:?} provider's {provider_mode:?}"
    )]
    Ut1ValidityMismatch {
        /// The mode the fit was asked to run under.
        fit: ValidityMode,
        /// Which provider disagrees.
        provider: Ut1ProviderRole,
        /// That provider's mode.
        provider_mode: ValidityMode,
    },
    /// The force model, drag, space weather, integrator options or
    /// propagation context cannot propagate the orbit.
    #[error("orbit-fit propagation refused: {0}")]
    Propagation(#[source] PropagationError),
    /// [`OrbitFitOptions::solver_options`] are outside the solver's domain.
    #[error("orbit-fit least squares refused: {0}")]
    LeastSquares(#[source] SolveError),
    /// [`SolveOptions::max_nfev`] is below the two evaluations normalized QR
    /// compares to converge.
    #[error("orbit fit cannot converge: its evaluation budget leaves {iterations} iterations")]
    DidNotConverge {
        /// Iterations the evaluation budget leaves.
        iterations: usize,
    },
}

impl OrbitFitOptionsError {
    /// The error of a fit of `satellite` with the refused options.
    fn for_satellite(self, satellite: GnssSatelliteId) -> OrbitFitError {
        match self {
            Self::InvalidOption { field, reason } => OrbitFitError::InvalidOption { field, reason },
            Self::Ut1ValidityMismatch {
                fit,
                provider,
                provider_mode,
            } => OrbitFitError::Ut1ValidityMismatch {
                fit,
                provider,
                provider_mode,
            },
            Self::Propagation(source) => OrbitFitError::Propagation { satellite, source },
            Self::LeastSquares(source) => OrbitFitError::LeastSquares { satellite, source },
            Self::DidNotConverge { iterations } => OrbitFitError::DidNotConverge {
                satellite,
                iterations,
            },
        }
    }
}

/// Fit one satellite from a parsed SP3 product.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_sp3_precise_orbit(
    product: &Sp3,
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_precise_orbit_with_validity(product, satellite, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`fit_sp3_precise_orbit`] under an explicit UT1 [`ValidityMode`]. Converting
/// each sample between ECEF and GCRS reads UT1: [`ValidityMode::Strict`]
/// refuses a sample epoch outside the UT1 table, or an orientation accepted
/// outside it; [`ValidityMode::Permissive`] fits with the long-term UT1 and
/// reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_sp3_precise_orbit_with_validity(
    product: &Sp3,
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_sp3_precise_orbit_gated(product, satellite, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_sp3_precise_orbit_gated(
    product: &Sp3,
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_precise_orbits_gated(product, &[satellite], options, gate)
}

/// Fit one satellite from a parsed SP3 product with a caller-supplied arc-start
/// initial-state seed. The seed's epoch is the TDB of the first sample,
/// seconds past J2000.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_sp3_precise_orbit_with_initial_state(
    product: &Sp3,
    satellite: GnssSatelliteId,
    initial_state: CartesianState,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_precise_orbit_with_initial_state_with_validity(
        product,
        satellite,
        initial_state,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_sp3_precise_orbit_with_initial_state`] under an explicit UT1
/// [`ValidityMode`]. Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_sp3_precise_orbit_with_initial_state_with_validity(
    product: &Sp3,
    satellite: GnssSatelliteId,
    initial_state: CartesianState,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_sp3_precise_orbit_with_initial_state_gated(
            product,
            satellite,
            initial_state,
            options,
            &gate,
        )
    })?;
    finish_fit(&gate, report)
}

fn fit_sp3_precise_orbit_with_initial_state_gated(
    product: &Sp3,
    satellite: GnssSatelliteId,
    initial_state: CartesianState,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    let samples = product.precise_ephemeris_samples();
    fit_precise_ephemeris_sample_orbit_with_initial_state_gated(
        &samples,
        Some(product.header.time_system),
        satellite,
        initial_state,
        options,
        gate,
    )
}

/// Fit selected satellites from a parsed SP3 product.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_sp3_precise_orbits(
    product: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_precise_orbits_with_validity(product, satellites, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`fit_sp3_precise_orbits`] under an explicit UT1 [`ValidityMode`].
/// Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_sp3_precise_orbits_with_validity(
    product: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_sp3_precise_orbits_gated(product, satellites, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_sp3_precise_orbits_gated(
    product: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    let samples = product.precise_ephemeris_samples();
    fit_precise_ephemeris_sample_orbits_gated(
        &samples,
        Some(product.header.time_system),
        satellites,
        options,
        gate,
    )
}

/// Fit every satellite declared in a parsed SP3 product.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_all_sp3_precise_orbits(
    product: &Sp3,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_all_sp3_precise_orbits_with_validity(product, options, ValidityMode::Strict)
        .map(|validated| validated.value)
}

/// [`fit_all_sp3_precise_orbits`] under an explicit UT1 [`ValidityMode`].
/// Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early. [`OrbitFitEstimator::NormalizedQr`] reads the label, but the arc span
/// of the ledger states it one second early with either estimator.
pub fn fit_all_sp3_precise_orbits_with_validity(
    product: &Sp3,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_all_sp3_precise_orbits_gated(product, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_all_sp3_precise_orbits_gated(
    product: &Sp3,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_precise_orbits_gated(product, product.satellites(), options, gate)
}

/// Fit one satellite from a parsed ECEF SP3 product using an Earth-orientation
/// provider.
///
/// Position records are transformed with the provider's ITRF to GCRF matrix at
/// each epoch. Products with real SP3 velocity records additionally use
/// [`sp3_ecef_state_to_eci`] at the matching epochs so the initial velocity seed
/// can include the rotating-frame transport term without dropping position-only
/// epochs from a mixed product.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early.
pub fn fit_sp3_ecef_precise_orbit(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_ecef_precise_orbit_with_validity(
        product,
        satellite,
        orientation_provider,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_sp3_ecef_precise_orbit`] under an explicit UT1 [`ValidityMode`].
/// Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early.
pub fn fit_sp3_ecef_precise_orbit_with_validity(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    check_provider_validity(mode, Ut1ProviderRole::Orientation, orientation_provider)?;
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_sp3_ecef_precise_orbit_gated(product, satellite, orientation_provider, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_sp3_ecef_precise_orbit_gated(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_ecef_precise_orbits_gated(product, &[satellite], orientation_provider, options, gate)
}

/// Fit selected satellites from a parsed ECEF SP3 product using an
/// Earth-orientation provider.
///
/// This is the parsed-product entry for real SP3 orbit products whose position
/// and optional velocity records are expressed in the ITRF/IGS Earth-fixed
/// frame. The returned residual ledger is computed against the original ECEF
/// observations. Its arc span is reported on the TDB axis used by the provider
/// and numerical propagator.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early.
pub fn fit_sp3_ecef_precise_orbits(
    product: &Sp3,
    satellites: &[GnssSatelliteId],
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_ecef_precise_orbits_with_validity(
        product,
        satellites,
        orientation_provider,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_sp3_ecef_precise_orbits`] under an explicit UT1 [`ValidityMode`].
/// Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early.
pub fn fit_sp3_ecef_precise_orbits_with_validity(
    product: &Sp3,
    satellites: &[GnssSatelliteId],
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    check_provider_validity(mode, Ut1ProviderRole::Orientation, orientation_provider)?;
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_sp3_ecef_precise_orbits_gated(product, satellites, orientation_provider, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_sp3_ecef_precise_orbits_gated(
    product: &Sp3,
    satellites: &[GnssSatelliteId],
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    validate_options(options)?;
    if satellites.is_empty() {
        return Err(OrbitFitError::EmptySelection);
    }

    let position_samples = product.precise_ephemeris_samples();
    let state_samples = product.precise_ephemeris_state_samples();
    let unique_satellites: BTreeSet<GnssSatelliteId> = satellites.iter().copied().collect();
    let mut fits = BTreeMap::new();
    let mut residuals = Vec::new();
    let mut time_scale = None;
    for satellite in unique_satellites {
        let work = fit_one_sp3_ecef_arc(
            &position_samples,
            &state_samples,
            product.header.time_system,
            satellite,
            orientation_provider,
            options,
            gate,
        )?;
        for residual in &work.residuals {
            match time_scale {
                None => time_scale = Some(residual.time_scale),
                Some(scale) if scale == residual.time_scale => {}
                Some(_) => return Err(OrbitFitError::MixedTimeScales),
            }
        }
        residuals.extend(work.residuals);
        fits.insert(satellite, work.solution);
    }

    let ledger = build_ledger(
        residuals,
        time_scale.ok_or(OrbitFitError::EmptySelection)?,
        options.min_ledger_samples,
    )?;
    Ok(OrbitFitReport { fits, ledger })
}

/// Fit every satellite declared in a parsed ECEF SP3 product using an
/// Earth-orientation provider.
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early.
pub fn fit_all_sp3_ecef_precise_orbits(
    product: &Sp3,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_all_sp3_ecef_precise_orbits_with_validity(
        product,
        orientation_provider,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_all_sp3_ecef_precise_orbits`] under an explicit UT1 [`ValidityMode`].
/// Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// [`OrbitFitEstimator::TrustRegion`], also as the fallback of
/// [`OrbitFitEstimator::Auto`], reads a `:60` epoch of the product one second
/// early.
pub fn fit_all_sp3_ecef_precise_orbits_with_validity(
    product: &Sp3,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    check_provider_validity(mode, Ut1ProviderRole::Orientation, orientation_provider)?;
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_all_sp3_ecef_precise_orbits_gated(product, orientation_provider, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_all_sp3_ecef_precise_orbits_gated(
    product: &Sp3,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_sp3_ecef_precise_orbits_gated(
        product,
        product.satellites(),
        orientation_provider,
        options,
        gate,
    )
}

/// Fit one satellite from precise ephemeris samples.
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_sample_orbit(
    samples: &[PreciseEphemerisSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_sample_orbit_with_validity(
        samples,
        satellite,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_precise_ephemeris_sample_orbit`] under an explicit UT1
/// [`ValidityMode`]. Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_sample_orbit_with_validity(
    samples: &[PreciseEphemerisSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_precise_ephemeris_sample_orbit_gated(samples, satellite, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_precise_ephemeris_sample_orbit_gated(
    samples: &[PreciseEphemerisSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_sample_orbits_gated(samples, None, &[satellite], options, gate)
}

/// Fit one satellite from precise ephemeris samples with a caller-supplied
/// arc-start initial-state seed. The seed's epoch is the TDB of the first
/// sample, seconds past J2000.
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_sample_orbit_with_initial_state(
    samples: &[PreciseEphemerisSample],
    satellite: GnssSatelliteId,
    initial_state: CartesianState,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity(
        samples,
        satellite,
        initial_state,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_precise_ephemeris_sample_orbit_with_initial_state`] under an explicit
/// UT1 [`ValidityMode`]. Converting each sample between ECEF and GCRS reads
/// UT1: [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table,
/// or an orientation accepted outside it; [`ValidityMode::Permissive`] fits
/// with the long-term UT1 and reports the first departure in
/// [`Validated::degraded`].
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_sample_orbit_with_initial_state_with_validity(
    samples: &[PreciseEphemerisSample],
    satellite: GnssSatelliteId,
    initial_state: CartesianState,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_precise_ephemeris_sample_orbit_with_initial_state_gated(
            samples,
            None,
            satellite,
            initial_state,
            options,
            &gate,
        )
    })?;
    finish_fit(&gate, report)
}

fn fit_precise_ephemeris_sample_orbit_with_initial_state_gated(
    samples: &[PreciseEphemerisSample],
    sp3_time_system: Option<crate::sp3::Sp3TimeSystem>,
    satellite: GnssSatelliteId,
    initial_state: CartesianState,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    validate_options(options)?;
    let work = fit_one_sample_arc(
        samples,
        sp3_time_system,
        satellite,
        options,
        Some(initial_state),
        gate,
    )?;
    let time_scale = work
        .residuals
        .first()
        .map(|residual| residual.time_scale)
        .ok_or(OrbitFitError::EmptySelection)?;
    let ledger = build_ledger(work.residuals, time_scale, options.min_ledger_samples)?;
    let mut fits = BTreeMap::new();
    fits.insert(satellite, work.solution);
    Ok(OrbitFitReport { fits, ledger })
}

/// Fit one satellite from ECEF state samples paired with Earth orientation.
///
/// The ECEF positions remain the residual observations. The ECEF velocities are
/// converted through [`sp3_ecef_state_to_eci`] and used as the arc-start inertial
/// seed, including the `omega x r` transport term.
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_state_sample_orbit(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_state_sample_orbit_with_validity(
        samples,
        satellite,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_precise_ephemeris_state_sample_orbit`] under an explicit UT1
/// [`ValidityMode`]. Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_state_sample_orbit_with_validity(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_precise_ephemeris_state_sample_orbit_gated(samples, satellite, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_precise_ephemeris_state_sample_orbit_gated(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_state_sample_orbits_gated(samples, &[satellite], options, gate)
}

/// Fit selected satellites from ECEF state samples paired with Earth
/// orientation.
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_state_sample_orbits(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_state_sample_orbits_with_validity(
        samples,
        satellites,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_precise_ephemeris_state_sample_orbits`] under an explicit UT1
/// [`ValidityMode`]. Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_state_sample_orbits_with_validity(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_precise_ephemeris_state_sample_orbits_gated(samples, satellites, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_precise_ephemeris_state_sample_orbits_gated(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    validate_options(options)?;
    if satellites.is_empty() {
        return Err(OrbitFitError::EmptySelection);
    }

    let unique_satellites: BTreeSet<GnssSatelliteId> = satellites.iter().copied().collect();
    let mut fits = BTreeMap::new();
    let mut residuals = Vec::new();
    let mut time_scale = None;
    for satellite in unique_satellites {
        let work = fit_one_state_sample_arc(samples, satellite, options, gate)?;
        for residual in &work.residuals {
            match time_scale {
                None => time_scale = Some(residual.time_scale),
                Some(scale) if scale == residual.time_scale => {}
                Some(_) => return Err(OrbitFitError::MixedTimeScales),
            }
        }
        residuals.extend(work.residuals);
        fits.insert(satellite, work.solution);
    }

    let ledger = build_ledger(
        residuals,
        time_scale.ok_or(OrbitFitError::EmptySelection)?,
        options.min_ledger_samples,
    )?;
    Ok(OrbitFitReport { fits, ledger })
}

/// Fit selected satellites from precise ephemeris samples.
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_sample_orbits(
    samples: &[PreciseEphemerisSample],
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
) -> Result<OrbitFitReport, OrbitFitError> {
    fit_precise_ephemeris_sample_orbits_with_validity(
        samples,
        satellites,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_precise_ephemeris_sample_orbits`] under an explicit UT1
/// [`ValidityMode`]. Converting each sample between ECEF and GCRS reads UT1:
/// [`ValidityMode::Strict`] refuses a sample epoch outside the UT1 table, or an
/// orientation accepted outside it; [`ValidityMode::Permissive`] fits with the
/// long-term UT1 and reports the first departure in [`Validated::degraded`].
///
/// A sample epoch that holds the `:60` label of an SP3 or RINEX clock epoch is
/// read one second early.
pub fn fit_precise_ephemeris_sample_orbits_with_validity(
    samples: &[PreciseEphemerisSample],
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    let gate = Ut1Gate::new(mode);
    let report = with_fit_ut1_record(options, &gate, |options| {
        fit_precise_ephemeris_sample_orbits_gated(samples, None, satellites, options, &gate)
    })?;
    finish_fit(&gate, report)
}

fn fit_precise_ephemeris_sample_orbits_gated(
    samples: &[PreciseEphemerisSample],
    sp3_time_system: Option<crate::sp3::Sp3TimeSystem>,
    satellites: &[GnssSatelliteId],
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<OrbitFitReport, OrbitFitError> {
    validate_options(options)?;
    if satellites.is_empty() {
        return Err(OrbitFitError::EmptySelection);
    }

    let unique_satellites: BTreeSet<GnssSatelliteId> = satellites.iter().copied().collect();
    let mut fits = BTreeMap::new();
    let mut residuals = Vec::new();
    let mut time_scale = None;
    for satellite in unique_satellites {
        let work = fit_one_sample_arc(samples, sp3_time_system, satellite, options, None, gate)?;
        for residual in &work.residuals {
            match time_scale {
                None => time_scale = Some(residual.time_scale),
                Some(scale) if scale == residual.time_scale => {}
                Some(_) => return Err(OrbitFitError::MixedTimeScales),
            }
        }
        residuals.extend(work.residuals);
        fits.insert(satellite, work.solution);
    }

    let ledger = build_ledger(
        residuals,
        time_scale.ok_or(OrbitFitError::EmptySelection)?,
        options.min_ledger_samples,
    )?;
    Ok(OrbitFitReport { fits, ledger })
}

/// Run a fit with its own departure record on the propagation context, so a
/// permissive body-fixed frame provider used by the force models is reported
/// by this fit alone, then pass that departure through the fit's UT1 policy
/// and back to the caller's context.
fn with_fit_ut1_record(
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
    fit: impl FnOnce(&OrbitFitOptions) -> Result<OrbitFitReport, OrbitFitError>,
) -> Result<OrbitFitReport, OrbitFitError> {
    if let Some(provider) = options.propagation_context.body_fixed_frame_provider() {
        check_provider_validity(gate.mode(), Ut1ProviderRole::Propagation, provider)?;
    }
    let run_options = OrbitFitOptions {
        propagation_context: options.propagation_context.with_fresh_departure_record(),
        ..options.clone()
    };
    // The caller's context receives the departure even when the fit fails.
    let result = fit(&run_options);
    let departure = run_options.propagation_context.ut1_departure();
    options.propagation_context.merge_departure(departure);
    let report = result?;
    gate.note(departure).map_err(fit_frame_error)?;
    Ok(report)
}

/// A fit report under the call's UT1 policy. Every refusal is returned where
/// it happens, with its satellite, so this only attaches the departure.
fn finish_fit(
    gate: &Ut1Gate,
    report: OrbitFitReport,
) -> Result<Validated<OrbitFitReport>, OrbitFitError> {
    gate.finish(report).map_err(fit_frame_error)
}

/// Refuse a provider whose UT1 policy differs from the fit's.
fn check_provider_validity(
    fit: ValidityMode,
    role: Ut1ProviderRole,
    provider: &dyn EarthOrientationProvider,
) -> Result<(), OrbitFitError> {
    match differing_ut1_validity(fit, provider) {
        None => Ok(()),
        Some(provider_mode) => Err(OrbitFitError::Ut1ValidityMismatch {
            fit,
            provider: role,
            provider_mode,
        }),
    }
}

fn differing_ut1_validity(
    fit: ValidityMode,
    provider: &dyn EarthOrientationProvider,
) -> Option<ValidityMode> {
    Some(provider.ut1_validity()).filter(|mode| *mode != fit)
}

/// A gate refusal that has no satellite to attach it to.
fn fit_frame_error(error: FrameTransformError) -> OrbitFitError {
    match error {
        FrameTransformError::Ut1OutsideCoverage { reason } => {
            OrbitFitError::Ut1OutsideCoverage(reason)
        }
        FrameTransformError::InvalidInput { field, reason } => {
            OrbitFitError::InvalidOption { field, reason }
        }
    }
}

fn validate_options(options: &OrbitFitOptions) -> Result<(), OrbitFitError> {
    match invalid_option(options) {
        None => Ok(()),
        Some((field, reason)) => Err(OrbitFitError::InvalidOption { field, reason }),
    }
}

/// The field and the reason of an option value outside its domain.
fn invalid_option(options: &OrbitFitOptions) -> Option<(&'static str, &'static str)> {
    (options.min_ledger_samples == 0).then_some(("min_ledger_samples", "not positive"))
}

/// Refuse options that no samples can be fitted with under `mode`, with the
/// checks the fit makes itself. Where the fit falls back to a second
/// estimator, only options both refuse are refused.
///
/// What a fit refuses at some epochs or positions only is left to the fit: the
/// coverage of a frame provider, an ephemeris or a space-weather table, UT1
/// outside the table, a step or evaluation budget the arc exceeds, and fixed
/// space weather, which [`unusable_weather`] finds behind the error of a fit.
pub(crate) fn check_fit_options(
    options: &OrbitFitOptions,
    mode: ValidityMode,
) -> Result<(), OrbitFitOptionsError> {
    if let Some(provider_mode) = options
        .propagation_context
        .body_fixed_frame_provider()
        .and_then(|provider| differing_ut1_validity(mode, provider))
    {
        return Err(OrbitFitOptionsError::Ut1ValidityMismatch {
            fit: mode,
            provider: Ut1ProviderRole::Propagation,
            provider_mode,
        });
    }
    if let Some((field, reason)) = invalid_option(options) {
        return Err(OrbitFitOptionsError::InvalidOption { field, reason });
    }
    let normalized_qr = || parameters::check_state_only(&parameters::state_only_options(options));
    let trust_region = || check_trust_region(&trust_region_options(options));
    match options.estimator {
        OrbitFitEstimator::NormalizedQr => normalized_qr(),
        OrbitFitEstimator::TrustRegion => trust_region(),
        OrbitFitEstimator::Auto => {
            if !options.has_custom_trust_region_settings() && normalized_qr().is_ok() {
                return Ok(());
            }
            trust_region()
        }
    }
}

/// The refusal of fixed space weather behind `error`, if that is what a fit
/// with `options` failed on. The density model reads the values only inside
/// the atmosphere, so a fit of an orbit above it accepts any.
pub(crate) fn unusable_weather(
    error: &OrbitFitError,
    options: &OrbitFitOptions,
) -> Option<OrbitFitOptionsError> {
    let OrbitFitError::Propagation { source, .. } = error else {
        return None;
    };
    let refusal = options.space_weather.as_ref()?.check_fixed().err()?;
    (*source == refusal).then_some(OrbitFitOptionsError::Propagation(refusal))
}

/// Refuse options [`trust_region_options`] returned that trust region cannot
/// fit any arc with.
fn check_trust_region(options: &OrbitFitOptions) -> Result<(), OrbitFitOptionsError> {
    let force = fit_force(options).map_err(OrbitFitOptionsError::Propagation)?;
    checked_integration_method(options.integrator, &options.integrator_options)
        .map_err(OrbitFitOptionsError::Propagation)?;
    check_propagation(
        force.as_ref(),
        &options.integrator_options,
        &options.propagation_context,
    )?;
    least_squares::validate_options(&options.solver_options)
        .map_err(OrbitFitOptionsError::LeastSquares)
}

/// Refuse a force model that no state can be evaluated with, and a step budget
/// that no arc fits in.
fn check_propagation(
    force: &dyn ForceModel,
    integrator_options: &IntegratorOptions,
    context: &PropagationContext,
) -> Result<(), OrbitFitOptionsError> {
    force
        .check_configuration(context)
        .map_err(OrbitFitOptionsError::Propagation)?;
    if integrator_options.max_steps == 0 {
        return Err(OrbitFitOptionsError::Propagation(
            PropagationError::MaxStepsExceeded,
        ));
    }
    Ok(())
}

struct FitWork {
    solution: OrbitFitSolution,
    residuals: Vec<RtnResidual>,
}

fn fit_with_estimator(
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
    fit: impl Fn(&OrbitFitOptions, &Ut1Gate, bool) -> Result<FitWork, OrbitFitError>,
) -> Result<FitWork, OrbitFitError> {
    match options.estimator {
        OrbitFitEstimator::NormalizedQr => fit(options, gate, true),
        OrbitFitEstimator::TrustRegion => fit(options, gate, false),
        OrbitFitEstimator::Auto => {
            if !options.has_custom_trust_region_settings() {
                let qr_options = OrbitFitOptions {
                    propagation_context: options.propagation_context.with_fresh_departure_record(),
                    ..options.clone()
                };
                let qr_gate = Ut1Gate::new(gate.mode());
                let result = fit(&qr_options, &qr_gate, true);
                let departure = qr_options.propagation_context.ut1_departure();
                if gate.mode() == ValidityMode::Permissive || departure.is_none() {
                    if let Ok(admitted) =
                        result.and_then(|work| qr_gate.finish(work).map_err(fit_frame_error))
                    {
                        gate.note(admitted.degraded).map_err(fit_frame_error)?;
                        options.propagation_context.merge_departure(departure);
                        return Ok(admitted.value);
                    }
                }
            }
            fit(options, gate, false)
        }
    }
}

fn fit_one_sample_arc(
    samples: &[PreciseEphemerisSample],
    sp3_time_system: Option<crate::sp3::Sp3TimeSystem>,
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    initial_seed: Option<CartesianState>,
    gate: &Ut1Gate,
) -> Result<FitWork, OrbitFitError> {
    fit_with_estimator(options, gate, |options, gate, normalized_qr| {
        let observations = collect_observations(
            samples,
            sp3_time_system,
            satellite,
            gate,
            options,
            normalized_qr,
        )?;
        fit_one_observation_arc(
            satellite,
            observations,
            options,
            initial_seed,
            normalized_qr,
        )
    })
}

fn fit_one_state_sample_arc(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellite: GnssSatelliteId,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<FitWork, OrbitFitError> {
    fit_with_estimator(options, gate, |options, gate, normalized_qr| {
        let observations = collect_state_observations(samples, satellite, gate, normalized_qr)?;
        fit_one_observation_arc(satellite, observations, options, None, normalized_qr)
    })
}

fn fit_one_sp3_ecef_arc(
    position_samples: &[PreciseEphemerisSample],
    state_samples: &[PreciseEphemerisStateSample],
    time_system: crate::sp3::Sp3TimeSystem,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    options: &OrbitFitOptions,
    gate: &Ut1Gate,
) -> Result<FitWork, OrbitFitError> {
    fit_with_estimator(options, gate, |options, gate, normalized_qr| {
        let observations = collect_provider_sp3_observations(
            position_samples,
            state_samples,
            satellite,
            orientation_provider,
            gate,
            normalized_qr.then_some(time_system),
        )?;
        fit_one_observation_arc(satellite, observations, options, None, normalized_qr)
    })
}

fn fit_one_observation_arc(
    satellite: GnssSatelliteId,
    observations: Vec<OrbitObservation>,
    options: &OrbitFitOptions,
    initial_seed: Option<CartesianState>,
    normalized_qr: bool,
) -> Result<FitWork, OrbitFitError> {
    let refused = |error: OrbitFitOptionsError| error.for_satellite(satellite);
    if normalized_qr {
        let options = parameters::state_only_options(options);
        parameters::check_state_only(&options).map_err(refused)?;
        let seed = match initial_seed {
            Some(seed) => validate_initial_seed(satellite, seed, &observations)?,
            None => {
                let first = &observations[0];
                match first
                    .observed_gcrs_velocity_km_s
                    .or_else(|| lagrange_velocity(&observations))
                {
                    Some(velocity) => CartesianState::new(
                        first.epoch_tdb_j2000_s,
                        first.observed_gcrs_km,
                        velocity,
                    ),
                    None => seed_initial_state(satellite, &observations, &options)?,
                }
            }
        };
        return parameters::fit_state_only(satellite, &observations, seed, &options);
    }

    let options = &*trust_region_options(options);
    check_trust_region(options).map_err(refused)?;
    let release_arithmetic = options.uses_release_trust_region();
    let seed = match initial_seed {
        Some(seed) => validate_initial_seed(satellite, seed, observations.as_slice())?,
        None => seed_initial_state(satellite, &observations, options)?,
    };
    let seed_vector = state_to_vector(seed);
    let param_scales = parameter_scales(&seed_vector);
    let seed_residual =
        residual_vector_for_params(satellite, &seed_vector, &observations, options)?;
    let seed_rms_3d_m = residual_rms_3d_m(seed_residual.as_slice());

    let residual_error = RefCell::new(None);
    let observations_for_closure = observations.clone();
    let residual = |x: &DVector<f64>| -> DVector<f64> {
        let physical = unscale_params(x.as_slice(), &param_scales);
        match residual_vector_for_params(satellite, &physical, &observations_for_closure, options) {
            Ok(values) => DVector::from_vec(values),
            Err(error) => {
                *residual_error.borrow_mut() = Some(error);
                DVector::from_element(observations_for_closure.len() * 3, f64::NAN)
            }
        }
    };

    let scaled_seed = DVector::from_vec(scale_params(&seed_vector, &param_scales).to_vec());
    let fd_min_steps = DVector::from_iterator(
        STATE_PARAM_COUNT,
        (0..STATE_PARAM_COUNT).map(|index| {
            let physical_step = if index < 3 {
                ORBIT_FD_MIN_POSITION_STEP_KM
            } else {
                ORBIT_FD_MIN_VELOCITY_STEP_KM_S
            };
            physical_step / param_scales[index]
        }),
    );
    let problem = LeastSquaresProblem::with_weights_and_fd_min_steps(
        residual,
        scaled_seed,
        DVector::from_element(observations.len() * 3, 1.0),
        fd_min_steps,
    );
    let report = match solve_trf_with(&problem, &options.solver_options, options.linear_solve) {
        Ok(report) => report,
        Err(SolveError::SingularJacobian) => {
            let geometry_quality = singular_geometry_quality(observations.len(), options);
            return Err(OrbitFitError::SingularGeometry {
                satellite,
                geometry_quality,
            });
        }
        Err(error) => {
            if let Some(source) = residual_error.into_inner() {
                return Err(source);
            }
            return Err(OrbitFitError::LeastSquares {
                satellite,
                source: error,
            });
        }
    };

    if matches!(report.status, Status::MaxEvaluations) {
        return Err(OrbitFitError::DidNotConverge {
            satellite,
            iterations: report.iterations,
        });
    }

    let physical_jacobian = physical_jacobian(&report.jacobian, &param_scales);
    let geometry_quality = classify_fit_geometry(&physical_jacobian, options, |jacobian| {
        if release_arithmetic {
            least_squares::trust_region_orbit_covariance(jacobian, None)
        } else {
            least_squares::normal_covariance(jacobian, 1.0)
        }
    });
    if geometry_quality.rank < STATE_PARAM_COUNT {
        return Err(OrbitFitError::SingularGeometry {
            satellite,
            geometry_quality,
        });
    }

    let covariance = fit_covariance(
        satellite,
        &physical_jacobian,
        report.cost,
        release_arithmetic,
    )?;
    let final_params = unscale_params(report.x.as_slice(), &param_scales);
    let initial_state = CartesianState::new(
        observations[0].epoch_tdb_j2000_s,
        [final_params[0], final_params[1], final_params[2]],
        [final_params[3], final_params[4], final_params[5]],
    );
    let fit_residuals = rtn_residuals_for_state(satellite, initial_state, &observations, options)?;
    let fit_rms_3d_m = ledger_rms_3d_m(&fit_residuals);

    Ok(FitWork {
        solution: OrbitFitSolution {
            satellite,
            initial_state,
            covariance,
            geometry_quality,
            seed_rms_3d_m,
            fit_rms_3d_m,
            iterations: report.iterations,
        },
        residuals: fit_residuals,
    })
}

fn fit_covariance(
    satellite: GnssSatelliteId,
    jacobian: &DMatrix<f64>,
    cost: f64,
    release_arithmetic: bool,
) -> Result<OrbitFitCovariance, OrbitFitError> {
    if jacobian.nrows() <= jacobian.ncols() {
        return Ok(OrbitFitCovariance::Unbounded);
    }
    let covariance = if release_arithmetic {
        least_squares::trust_region_orbit_covariance(jacobian, Some(cost))
    } else {
        least_squares::covariance_from_jacobian(jacobian, cost)
    }
    .map_err(|source| OrbitFitError::LeastSquares { satellite, source })?;
    Ok(OrbitFitCovariance::Estimated {
        matrix: Box::new(matrix6(&covariance)),
    })
}

#[derive(Debug, Clone)]
struct OrbitObservation {
    /// The sample's epoch in `time_scale`, seconds past J2000: the residual
    /// ledger's label.
    label_j2000_s: f64,
    /// TDB of the same instant, seconds past J2000: the epoch of the
    /// propagated state and of the force models.
    epoch_tdb_j2000_s: f64,
    /// TT of the same instant, seconds past J2000: the time argument of the
    /// propagation.
    epoch_tt_j2000_s: f64,
    time_scale: TimeScale,
    orientation: Option<EarthOrientation>,
    trust_region_rotation: Option<mat3::Mat3>,
    observed_itrs_km: [f64; 3],
    observed_gcrs_km: [f64; 3],
    si_observation: Option<(Offset, [f64; 3])>,
    observed_gcrs_velocity_km_s: Option<[f64; 3]>,
}

fn collect_observations(
    samples: &[PreciseEphemerisSample],
    sp3_time_system: Option<crate::sp3::Sp3TimeSystem>,
    satellite: GnssSatelliteId,
    gate: &Ut1Gate,
    options: &OrbitFitOptions,
    normalized_qr: bool,
) -> Result<Vec<OrbitObservation>, OrbitFitError> {
    let sp3_time_system = sp3_time_system.filter(|system| {
        matches!(
            system,
            crate::sp3::Sp3TimeSystem::Utc | crate::sp3::Sp3TimeSystem::Glonass
        )
    });
    let mut observations = Vec::new();
    for sample in samples.iter().filter(|sample| sample.sat == satellite) {
        validate_position(sample.position_ecef_m, satellite)?;
        let label_j2000_s = instant_j2000_seconds(sample.epoch, satellite)?;
        let ObservationEpoch {
            tdb: epoch_tdb_j2000_s,
            tt: epoch_tt_j2000_s,
            split_tt: tt,
            scales: ts,
        } = observation_epoch(
            sample.epoch,
            label_j2000_s,
            None,
            normalized_qr,
            sp3_time_system,
            satellite,
        )?;
        let ts = gate
            .admit(ts)
            .map_err(|source| OrbitFitError::Frame { satellite, source })?;
        let observed_itrs_km = sample.position_ecef_m.map(|m| m / M_PER_KM);
        let frame_error = |source| OrbitFitError::Frame { satellite, source };
        let (observed_gcrs_km, si_observation, trust_region_rotation) = if let Some(tt) = tt {
            let metres = EarthOrientation::from_time_scales(&ts)
                .and_then(|frame| frame.itrf_to_gcrf_position_m(sample.position_ecef_m))
                .map_err(frame_error)?;
            (metres.map(|m| m / M_PER_KM), Some((tt, metres)), None)
        } else {
            let rotation = if options.uses_release_trust_region() {
                trust_region_itrs_rotation(&ts)
            } else {
                gcrs_to_itrs_matrix(&ts)
            }
            .map_err(frame_error)?;
            let position = mat3_vec3_mul(&mat3::inline_tr(&rotation), &observed_itrs_km)
                .map_err(frame_error)?;
            (position, None, Some(rotation))
        };
        observations.push(OrbitObservation {
            label_j2000_s,
            epoch_tdb_j2000_s,
            epoch_tt_j2000_s,
            time_scale: sample.epoch.scale,
            orientation: None,
            trust_region_rotation,
            observed_itrs_km,
            observed_gcrs_km,
            si_observation,
            observed_gcrs_velocity_km_s: None,
        });
    }
    validate_observations(satellite, observations)
}

fn collect_state_observations(
    samples: &[OrientedPreciseEphemerisStateSample],
    satellite: GnssSatelliteId,
    gate: &Ut1Gate,
    normalized_qr: bool,
) -> Result<Vec<OrbitObservation>, OrbitFitError> {
    let mut observations = Vec::new();
    for oriented in samples
        .iter()
        .filter(|oriented| oriented.sample.sat == satellite)
    {
        validate_position(oriented.sample.position_ecef_m, satellite)?;
        validate_velocity(oriented.sample.velocity_ecef_m_s, satellite)?;
        gate.note(oriented.orientation.ut1_degraded())
            .map_err(|source| OrbitFitError::Frame { satellite, source })?;
        let inertial = sp3_ecef_state_to_eci(&oriented.sample, &oriented.orientation)
            .map_err(|source| OrbitFitError::Frame { satellite, source })?;
        let [x_m, y_m, z_m] = oriented.sample.position_ecef_m;
        let label_j2000_s = instant_j2000_seconds(oriented.sample.epoch, satellite)?;
        let ObservationEpoch {
            tdb: epoch_tdb_j2000_s,
            tt: epoch_tt_j2000_s,
            split_tt: tt,
            ..
        } = observation_epoch(
            oriented.sample.epoch,
            label_j2000_s,
            (!normalized_qr).then(|| oriented.orientation.time_scales()),
            normalized_qr,
            None,
            satellite,
        )?;
        let si_observation = if let Some(tt) = tt {
            let metres = oriented
                .orientation
                .itrf_to_gcrf_position_m(oriented.sample.position_ecef_m)
                .map_err(|source| OrbitFitError::Frame { satellite, source })?;
            Some((tt, metres))
        } else {
            None
        };
        observations.push(OrbitObservation {
            label_j2000_s,
            epoch_tdb_j2000_s,
            epoch_tt_j2000_s,
            time_scale: oriented.sample.epoch.scale,
            orientation: Some(oriented.orientation),
            trust_region_rotation: None,
            observed_itrs_km: [x_m / M_PER_KM, y_m / M_PER_KM, z_m / M_PER_KM],
            observed_gcrs_km: si_observation.map_or_else(
                || inertial.position_array(),
                |(_, m)| m.map(|x| x / M_PER_KM),
            ),
            si_observation,
            observed_gcrs_velocity_km_s: Some(inertial.velocity_array()),
        });
    }
    validate_observations(satellite, observations)
}

struct ObservationEpoch {
    tdb: f64,
    tt: f64,
    split_tt: Option<Offset>,
    scales: TimeScales,
}

fn observation_epoch(
    epoch: Instant,
    label: f64,
    orientation_scales: Option<TimeScales>,
    normalized_qr: bool,
    sp3_time_system: Option<crate::sp3::Sp3TimeSystem>,
    satellite: GnssSatelliteId,
) -> Result<ObservationEpoch, OrbitFitError> {
    let invalid_tt = || OrbitFitError::InvalidEpoch {
        satellite,
        reason: "TT epoch outside split time range".into(),
    };
    let tagged_tdb = if normalized_qr && epoch.scale == TimeScale::Tdb {
        Some(match epoch.repr {
            // Keep the subsecond value when a negative tag lies next to zero.
            InstantRepr::Nanos(nanos) => Offset::from_nanos(nanos)
                .ok_or_else(invalid_tt)?
                .as_seconds(),
            InstantRepr::JulianDate(jd) => {
                const J2000_DAY_SECONDS: i64 = (J2000_JD * SECONDS_PER_DAY) as i64;
                seconds_from_split_exact(jd.jd_whole, jd.fraction, J2000_DAY_SECONDS)
                    .unwrap_or(label)
            }
        })
    } else {
        None
    };
    // SP3's split civil label distinguishes a leap second from the ordinary
    // second with the same scalar calendar time.
    let leap = sp3_time_system
        .filter(|_| normalized_qr)
        .and_then(|system| crate::sp3::leap_record_epoch(epoch, system));
    let scales = if let Some((civil, _)) = leap {
        TimeScales::from_utc(
            civil.year as i32,
            civil.month as i32,
            civil.day as i32,
            civil.hour as i32,
            civil.minute as i32,
            civil.second,
        )
        .map_err(|error| OrbitFitError::InvalidEpoch {
            satellite,
            reason: error.to_string(),
        })?
    } else if let Some(scales) = orientation_scales {
        scales
    } else if let Some((year, month, day, hour, minute, second)) = normalized_qr
        .then(|| utc_label_before_midnight(epoch, label))
        .flatten()
    {
        TimeScales::from_utc(year, month, day, hour, minute, second).map_err(|error| {
            OrbitFitError::InvalidEpoch {
                satellite,
                reason: error.to_string(),
            }
        })?
    } else {
        time_scales_from_instant(epoch, tagged_tdb.unwrap_or(label), satellite)?
    };
    let (tdb, tt) = match tagged_tdb {
        Some(tdb) => (tdb, crate::astro::time::tt_from_tdb_j2000_seconds(tdb)),
        None => dynamical_seconds(&scales, satellite)?,
    };
    if !normalized_qr {
        return Ok(ObservationEpoch {
            tdb,
            tt,
            split_tt: None,
            scales,
        });
    }
    let split_tt = leap
        .map(|(_, tt)| tt)
        .or_else(|| {
            sp3_time_system
                .filter(|_| epoch.scale != TimeScale::Tdb)
                .and_then(|system| crate::sp3::record_epoch_tt(epoch, system, tt))
        })
        .or_else(|| Offset::tt_from_instant(epoch, tt))
        .ok_or_else(invalid_tt)?;
    Ok(ObservationEpoch {
        tdb,
        tt,
        split_tt: Some(split_tt),
        scales,
    })
}

fn utc_label_before_midnight(epoch: Instant, label: f64) -> Option<(i32, i32, i32, i32, i32, f64)> {
    let utc_shift = match epoch.scale {
        TimeScale::Utc => 0,
        TimeScale::Glonasst => crate::astro::time::scales::GLONASST_MINUS_UTC_S as i64,
        _ => return None,
    };
    let midnight = label - utc_shift as f64;
    if midnight.rem_euclid(SECONDS_PER_DAY) != SECONDS_PER_DAY / 2.0 {
        return None;
    }
    let civil = Offset::from_instant_label(epoch)?;
    let whole = civil.whole_seconds()?.checked_sub(utc_shift)? as f64;
    if whole != midnight - 1.0 {
        return None;
    }
    if let InstantRepr::JulianDate(jd) = epoch.repr {
        let exact = exact_j2000_seconds_of_split(jd.jd_whole, jd.fraction)?;
        let tagged_midnight = ExactSeconds::from_integer(midnight as i128 + i128::from(utc_shift));
        let before_midnight = tagged_midnight.sub(&exact);
        let second = ExactSeconds::from_integer(60)
            .sub(&before_midnight)
            .to_f64();
        // The split conversion recovers any representable second below 60.
        // Cap the second only if the exact tag precedes midnight.
        if !before_midnight.sign().is_gt() || second != 60.0 {
            return None;
        }
    }
    // The civil tag precedes midnight even when its scalar seconds land there.
    let (year, month, day, hour, minute, second) = civil_fields_from_j2000_seconds(whole)?;
    let second = (second + civil.subsecond_attoseconds() as f64 / 1.0e18).min(60.0_f64.next_down());
    Some((year, month, day, hour, minute, second))
}

fn collect_provider_sp3_observations(
    samples: &[PreciseEphemerisSample],
    state_samples: &[PreciseEphemerisStateSample],
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    gate: &Ut1Gate,
    exact_time_system: Option<crate::sp3::Sp3TimeSystem>,
) -> Result<Vec<OrbitObservation>, OrbitFitError> {
    let mut observations = Vec::new();
    for sample in samples.iter().filter(|sample| sample.sat == satellite) {
        validate_position(sample.position_ecef_m, satellite)?;
        let label = instant_j2000_seconds(sample.epoch, satellite)?;
        let ObservationEpoch {
            tdb: epoch_tdb_s,
            tt: epoch_tt_j2000_s,
            split_tt: tt,
            ..
        } = observation_epoch(
            sample.epoch,
            label,
            None,
            exact_time_system.is_some(),
            exact_time_system,
            satellite,
        )?;
        // Provider-based SP3 reports express their TDB labels on the split-TT
        // observation axis.
        let label_tdb_s = tt.map_or(epoch_tdb_s, |tt| {
            crate::astro::time::tdb_from_tt_j2000_seconds(tt.as_seconds())
        });
        let orientation = match tt {
            Some(tt) => orientation_provider.orientation_at_tt(tt, epoch_tdb_s),
            None => orientation_provider.orientation_at_tdb_seconds(epoch_tdb_s),
        }
        .map_err(|source| OrbitFitError::Frame { satellite, source })?;
        gate.note(orientation.ut1_degraded())
            .map_err(|source| OrbitFitError::Frame { satellite, source })?;
        let [x_m, y_m, z_m] = sample.position_ecef_m;
        let position_itrf_km = [x_m / M_PER_KM, y_m / M_PER_KM, z_m / M_PER_KM];
        let frame_error = |source| OrbitFitError::Frame { satellite, source };
        let (observed_gcrs_km, si_observation) = if let Some(tt) = tt {
            let metres = orientation
                .itrf_to_gcrf_position_m(sample.position_ecef_m)
                .map_err(frame_error)?;
            (metres.map(|m| m / M_PER_KM), Some((tt, metres)))
        } else {
            (
                orientation
                    .itrf_to_gcrf_position_km(position_itrf_km)
                    .map_err(frame_error)?,
                None,
            )
        };
        let observed_gcrs_velocity_km_s =
            matching_state_sample(state_samples, sample).map_or(Ok(None), |state_sample| {
                validate_velocity(state_sample.velocity_ecef_m_s, satellite)?;
                let state_at_position_epoch = PreciseEphemerisStateSample {
                    sat: sample.sat,
                    epoch: sample.epoch,
                    position_ecef_m: sample.position_ecef_m,
                    velocity_ecef_m_s: state_sample.velocity_ecef_m_s,
                    clock_s: sample.clock_s,
                    clock_rate_s_s: state_sample.clock_rate_s_s,
                    clock_event: sample.clock_event,
                };
                let inertial = sp3_ecef_state_to_eci(&state_at_position_epoch, &orientation)
                    .map_err(|source| OrbitFitError::Frame { satellite, source })?;
                Ok(Some(inertial.velocity_array()))
            })?;
        observations.push(OrbitObservation {
            label_j2000_s: label_tdb_s,
            epoch_tdb_j2000_s: epoch_tdb_s,
            epoch_tt_j2000_s,
            time_scale: TimeScale::Tdb,
            orientation: Some(orientation),
            trust_region_rotation: None,
            observed_itrs_km: position_itrf_km,
            observed_gcrs_km,
            si_observation,
            observed_gcrs_velocity_km_s,
        });
    }
    validate_observations(satellite, observations)
}

fn matching_state_sample<'a>(
    state_samples: &'a [PreciseEphemerisStateSample],
    sample: &PreciseEphemerisSample,
) -> Option<&'a PreciseEphemerisStateSample> {
    state_samples
        .iter()
        .find(|state_sample| state_sample.sat == sample.sat && state_sample.epoch == sample.epoch)
}

fn validate_observations(
    satellite: GnssSatelliteId,
    mut observations: Vec<OrbitObservation>,
) -> Result<Vec<OrbitObservation>, OrbitFitError> {
    // The propagation's time argument orders the arc.
    let order =
        |a: &OrbitObservation, b: &OrbitObservation| match (a.si_observation, b.si_observation) {
            (Some((a, _)), Some((b, _))) => a.cmp(&b),
            _ => a.epoch_tt_j2000_s.total_cmp(&b.epoch_tt_j2000_s),
        };
    observations.sort_by(order);
    if observations.len() < MIN_SEED_SAMPLES {
        return Err(OrbitFitError::TooFewSamples {
            satellite,
            got: observations.len(),
            required: MIN_SEED_SAMPLES,
        });
    }
    if observations
        .windows(2)
        .any(|window| !order(&window[0], &window[1]).is_lt())
    {
        return Err(OrbitFitError::NonMonotonicEpochs { satellite });
    }
    if observations
        .windows(2)
        .any(|window| window[1].time_scale != window[0].time_scale)
    {
        return Err(OrbitFitError::MixedTimeScales);
    }
    Ok(observations)
}

fn validate_position(
    position_ecef_m: [f64; 3],
    satellite: GnssSatelliteId,
) -> Result<(), OrbitFitError> {
    if position_ecef_m.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(OrbitFitError::InvalidObservation {
            satellite,
            reason: "position components must be finite",
        })
    }
}

fn validate_velocity(
    velocity_ecef_m_s: [f64; 3],
    satellite: GnssSatelliteId,
) -> Result<(), OrbitFitError> {
    if velocity_ecef_m_s.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(OrbitFitError::InvalidObservation {
            satellite,
            reason: "velocity components must be finite",
        })
    }
}

fn instant_j2000_seconds(
    instant: Instant,
    satellite: GnssSatelliteId,
) -> Result<f64, OrbitFitError> {
    let seconds = match instant.repr {
        InstantRepr::JulianDate(jd) => {
            let jd = civil_leap_split(instant.scale, jd).unwrap_or(jd);
            j2000_seconds_from_split(jd.jd_whole, jd.fraction)
        }
        // Whole and fractional seconds are converted apart so the fraction
        // keeps its nanoseconds.
        InstantRepr::Nanos(nanos) => {
            const NANOS_PER_SECOND: i128 = 1_000_000_000;
            nanos.div_euclid(NANOS_PER_SECOND) as f64
                + nanos.rem_euclid(NANOS_PER_SECOND) as f64 / NANOS_PER_SECOND as f64
        }
    };
    if seconds.is_finite() {
        Ok(seconds)
    } else {
        Err(OrbitFitError::InvalidEpoch {
            satellite,
            reason: "J2000 seconds are not finite".to_string(),
        })
    }
}

fn time_scales_from_instant(
    instant: Instant,
    epoch_j2000_s: f64,
    satellite: GnssSatelliteId,
) -> Result<TimeScales, OrbitFitError> {
    if instant.julian_date().is_some()
        && matches!(instant.scale, TimeScale::Utc | TimeScale::Glonasst)
    {
        return crate::astro::frames::orientation::time_scales_from_instant(instant).map_err(
            |error| OrbitFitError::InvalidEpoch {
                satellite,
                reason: error.to_string(),
            },
        );
    }
    let (year, month, day, hour, minute, second) = civil_fields_from_j2000_seconds(epoch_j2000_s)
        .ok_or_else(|| OrbitFitError::InvalidEpoch {
        satellite,
        reason: "J2000 seconds are outside calendar range".to_string(),
    })?;
    TimeScales::from_scale(instant.scale, year, month, day, hour, minute, second).map_err(|error| {
        OrbitFitError::InvalidEpoch {
            satellite,
            reason: error.to_string(),
        }
    })
}

/// TDB and TT seconds past J2000 of one instant.
#[cfg(test)]
fn dynamical_seconds_from_instant(
    instant: Instant,
    satellite: GnssSatelliteId,
) -> Result<(f64, f64), OrbitFitError> {
    let epoch_j2000_s = instant_j2000_seconds(instant, satellite)?;
    let ts = time_scales_from_instant(instant, epoch_j2000_s, satellite)?;
    dynamical_seconds(&ts, satellite)
}

/// TDB and TT seconds past J2000 of resolved time scales.
fn dynamical_seconds(
    ts: &TimeScales,
    satellite: GnssSatelliteId,
) -> Result<(f64, f64), OrbitFitError> {
    let tdb_seconds = j2000_seconds_from_split(ts.jd_whole, ts.tdb_fraction);
    let tt_seconds = j2000_seconds_from_split(ts.jd_whole, ts.tt_fraction);
    if tdb_seconds.is_finite() && tt_seconds.is_finite() {
        Ok((tdb_seconds, tt_seconds))
    } else {
        Err(OrbitFitError::InvalidEpoch {
            satellite,
            reason: "TDB or TT J2000 seconds are not finite".to_string(),
        })
    }
}

impl OrbitObservation {
    /// This epoch as a propagation epoch from `from`.
    fn propagation_epoch(&self, from: &OrbitObservation) -> VariationalEpoch {
        VariationalEpoch {
            tdb_j2000_s: self.epoch_tdb_j2000_s,
            elapsed_tt_s: self.epoch_tt_j2000_s - from.epoch_tt_j2000_s,
        }
    }
}

/// Derivative at the first node of the degree-eight Lagrange interpolant.
/// Only the first basis function needs all eight terms of the product rule.
fn lagrange_velocity(observations: &[OrbitObservation]) -> Option<[f64; 3]> {
    use crate::astro::math::fast_math::linear_combination_2;

    let arc = observations.get(..9)?;
    let (start, _) = arc[0].si_observation?;
    let step = arc[1].si_observation?.0.minus(start);
    let mut t = [0.0; 9];
    for (i, sample) in arc.iter().enumerate() {
        let elapsed = sample.si_observation?.0.minus(start);
        if elapsed != step.multiplied_by(i as u32) {
            return None;
        }
        t[i] = elapsed.as_seconds();
    }
    let mut velocity = [0.0; 3];
    for (j, sample) in arc.iter().enumerate() {
        let weight = if j == 0 {
            t[1..].iter().map(|&tk| -1.0 / tk).sum()
        } else {
            let mut term = 1.0 / t[j];
            for (k, &tk) in t.iter().enumerate().skip(1) {
                if k != j {
                    term *= -tk / (t[j] - tk);
                }
            }
            term
        };
        for (v, x) in velocity.iter_mut().zip(sample.si_observation?.1) {
            *v = linear_combination_2(1.0, *v, weight, x);
        }
    }
    velocity
        .iter()
        .all(|v| v.is_finite())
        .then(|| velocity.map(|v| v / M_PER_KM))
}

fn seed_initial_state(
    satellite: GnssSatelliteId,
    observations: &[OrbitObservation],
    options: &OrbitFitOptions,
) -> Result<CartesianState, OrbitFitError> {
    if let Some(velocity) = observations[0].observed_gcrs_velocity_km_s {
        return Ok(CartesianState::new(
            observations[0].epoch_tdb_j2000_s,
            observations[0].observed_gcrs_km,
            velocity,
        ));
    }

    if observations.len() >= 3 {
        let r1 = observations[0].observed_gcrs_km;
        let r2 = observations[1].observed_gcrs_km;
        let r3 = observations[2].observed_gcrs_km;
        let jd1 = observations[0].epoch_tt_j2000_s / SECONDS_PER_DAY;
        let jd2 = observations[1].epoch_tt_j2000_s / SECONDS_PER_DAY;
        let jd3 = observations[2].epoch_tt_j2000_s / SECONDS_PER_DAY;
        if let Ok(v2) = iod::trust_region_seed_velocity(&r1, &r2, &r3, jd1, jd2, jd3) {
            let midpoint = CartesianState::new(observations[1].epoch_tdb_j2000_s, r2, v2);
            let last = &observations[observations.len() - 1];
            let seed_options = observations[0]
                .si_observation
                .zip(observations[1].si_observation)
                .zip(last.si_observation)
                .map(
                    |(((first_tt, _), (middle_tt, _)), (last_tt, _))| OrbitFitOptions {
                        propagation_context: options.propagation_context.for_orbit_seed(
                            [
                                (midpoint.epoch_tdb_seconds, middle_tt),
                                (observations[0].epoch_tdb_j2000_s, first_tt),
                            ],
                            (last.epoch_tdb_j2000_s, last_tt),
                        ),
                        ..options.clone()
                    },
                );
            if let Ok(states) = propagate_states(
                satellite,
                midpoint,
                &[observations[0].propagation_epoch(&observations[1])],
                seed_options.as_ref().unwrap_or(options),
            ) {
                return Ok(states[0]);
            }
        }
    }

    let first = &observations[0];
    let second = &observations[1];
    let dt = second.epoch_tt_j2000_s - first.epoch_tt_j2000_s;
    if !dt.is_finite() || dt <= 0.0 {
        return Err(OrbitFitError::NonMonotonicEpochs { satellite });
    }
    let velocity = [
        (second.observed_gcrs_km[0] - first.observed_gcrs_km[0]) / dt,
        (second.observed_gcrs_km[1] - first.observed_gcrs_km[1]) / dt,
        (second.observed_gcrs_km[2] - first.observed_gcrs_km[2]) / dt,
    ];
    Ok(CartesianState::new(
        first.epoch_tdb_j2000_s,
        first.observed_gcrs_km,
        velocity,
    ))
}

fn validate_initial_seed(
    satellite: GnssSatelliteId,
    seed: CartesianState,
    observations: &[OrbitObservation],
) -> Result<CartesianState, OrbitFitError> {
    if seed.epoch_tdb_seconds != observations[0].epoch_tdb_j2000_s {
        return Err(OrbitFitError::InvalidEpoch {
            satellite,
            reason: "initial-state seed epoch must match the first sample".to_string(),
        });
    }
    let params = state_to_vector(seed);
    if params.iter().all(|value| value.is_finite()) {
        Ok(seed)
    } else {
        Err(OrbitFitError::InvalidObservation {
            satellite,
            reason: "initial-state seed components must be finite",
        })
    }
}

fn state_to_vector(state: CartesianState) -> [f64; STATE_PARAM_COUNT] {
    [
        state.position_km.x,
        state.position_km.y,
        state.position_km.z,
        state.velocity_km_s.x,
        state.velocity_km_s.y,
        state.velocity_km_s.z,
    ]
}

fn parameter_scales(params: &[f64; STATE_PARAM_COUNT]) -> [f64; STATE_PARAM_COUNT] {
    let position_scale = (params[0] * params[0] + params[1] * params[1] + params[2] * params[2])
        .sqrt()
        .max(1.0);
    let velocity_scale = (params[3] * params[3] + params[4] * params[4] + params[5] * params[5])
        .sqrt()
        .max(1.0);
    [
        position_scale,
        position_scale,
        position_scale,
        velocity_scale,
        velocity_scale,
        velocity_scale,
    ]
}

fn scale_params(
    params: &[f64; STATE_PARAM_COUNT],
    scales: &[f64; STATE_PARAM_COUNT],
) -> [f64; STATE_PARAM_COUNT] {
    [
        params[0] / scales[0],
        params[1] / scales[1],
        params[2] / scales[2],
        params[3] / scales[3],
        params[4] / scales[4],
        params[5] / scales[5],
    ]
}

fn unscale_params(params: &[f64], scales: &[f64; STATE_PARAM_COUNT]) -> [f64; STATE_PARAM_COUNT] {
    [
        params[0] * scales[0],
        params[1] * scales[1],
        params[2] * scales[2],
        params[3] * scales[3],
        params[4] * scales[4],
        params[5] * scales[5],
    ]
}

fn physical_jacobian(
    scaled_jacobian: &DMatrix<f64>,
    scales: &[f64; STATE_PARAM_COUNT],
) -> DMatrix<f64> {
    let mut jacobian = scaled_jacobian.clone();
    for col in 0..STATE_PARAM_COUNT {
        for row in 0..jacobian.nrows() {
            jacobian[(row, col)] /= scales[col];
        }
    }
    jacobian
}

fn residual_vector_for_params(
    satellite: GnssSatelliteId,
    params: &[f64],
    observations: &[OrbitObservation],
    options: &OrbitFitOptions,
) -> Result<Vec<f64>, OrbitFitError> {
    if params.len() != STATE_PARAM_COUNT {
        return Err(OrbitFitError::InvalidObservation {
            satellite,
            reason: "state parameter length mismatch",
        });
    }
    if !params.iter().all(|value| value.is_finite()) {
        return Err(OrbitFitError::InvalidObservation {
            satellite,
            reason: "state parameters must be finite",
        });
    }
    let initial = CartesianState::new(
        observations[0].epoch_tdb_j2000_s,
        [params[0], params[1], params[2]],
        [params[3], params[4], params[5]],
    );
    let states = propagate_to_observations(satellite, initial, observations, options)?;
    let mut residual = Vec::with_capacity(observations.len() * 3);
    for (state, observation) in states.iter().zip(observations) {
        let predicted_itrs =
            predicted_itrs_position(satellite, state.position_array(), observation)?;
        residual.push(predicted_itrs[0] - observation.observed_itrs_km[0]);
        residual.push(predicted_itrs[1] - observation.observed_itrs_km[1]);
        residual.push(predicted_itrs[2] - observation.observed_itrs_km[2]);
    }
    Ok(residual)
}

/// The trajectory from `initial`, at the first observation's epoch, to every
/// observation.
fn propagate_to_observations(
    satellite: GnssSatelliteId,
    initial: CartesianState,
    observations: &[OrbitObservation],
    options: &OrbitFitOptions,
) -> Result<Vec<CartesianState>, OrbitFitError> {
    let epochs: Vec<VariationalEpoch> = observations
        .iter()
        .map(|observation| observation.propagation_epoch(&observations[0]))
        .collect();
    propagate_states(satellite, initial, &epochs, options)
}

/// The trajectory from `initial` to `epochs` with TT as the time argument and
/// TDB handed to the force models, as the force-parameter fit propagates it.
fn propagate_states(
    satellite: GnssSatelliteId,
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    options: &OrbitFitOptions,
) -> Result<Vec<CartesianState>, OrbitFitError> {
    let propagation = |source| OrbitFitError::Propagation { satellite, source };
    let force = fit_force(options).map_err(propagation)?;
    let parameters: Vec<f64> = force.parameters().iter().map(|p| p.value).collect();
    propagate_trajectory(
        initial,
        epochs,
        &VariationalEquations {
            force: force.as_ref(),
            parameters: &parameters,
            sensitivity_parameters: &[],
        },
        options.integrator,
        &options.integrator_options,
        &options.propagation_context,
    )
    .map_err(propagation)
}

/// The options trust region runs with. Automatic method selection is `None`.
fn trust_region_options(options: &OrbitFitOptions) -> Cow<'_, OrbitFitOptions> {
    if options.integrator_options.method != Some(IntegrationMethod::Automatic) {
        return Cow::Borrowed(options);
    }
    let mut options = options.clone();
    options.integrator_options.method = None;
    Cow::Owned(options)
}

/// The force model of a fit: [`OrbitFitOptions::force_model`] with the drag.
fn fit_force(options: &OrbitFitOptions) -> Result<Box<dyn ForceModel>, PropagationError> {
    // The force model does not depend on the state.
    StatePropagator {
        initial: CartesianState::new(0.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        force_model: options.force_model,
        integrator: options.integrator,
        options: options.integrator_options,
        drag: options.drag,
        space_weather: options.space_weather.clone(),
    }
    .force_model_with_drag()
}

fn residual_rms_3d_m(residual_km: &[f64]) -> f64 {
    let n = residual_km.len() / 3;
    let sumsq_m2 = residual_km
        .iter()
        .map(|value| {
            let meters = value * M_PER_KM;
            meters * meters
        })
        .sum::<f64>();
    (sumsq_m2 / n as f64).sqrt()
}

fn singular_geometry_quality(
    observation_count: usize,
    options: &OrbitFitOptions,
) -> GeometryQuality {
    classify(
        0,
        STATE_PARAM_COUNT,
        observation_count as i32 * 3 - STATE_PARAM_COUNT as i32,
        f64::INFINITY,
        f64::INFINITY,
        false,
        options.geometry_thresholds,
    )
}

fn classify_fit_geometry(
    jacobian: &DMatrix<f64>,
    options: &OrbitFitOptions,
    cofactor: impl FnOnce(&DMatrix<f64>) -> Result<DMatrix<f64>, SolveError>,
) -> GeometryQuality {
    let singular = portable::svd(jacobian, false, false).singular_values;
    let singular_values: Vec<f64> = singular.iter().map(|value| value.0).collect();
    let diagnostics =
        singular_value_diagnostics(&singular_values, jacobian.nrows(), jacobian.ncols());
    let gdop = cofactor(jacobian)
        .map(|cofactor| {
            (0..cofactor.nrows())
                .map(|index| cofactor[(index, index)])
                .sum::<f64>()
                .sqrt()
        })
        .unwrap_or(f64::INFINITY);
    classify(
        diagnostics.rank,
        STATE_PARAM_COUNT,
        jacobian.nrows() as i32 - STATE_PARAM_COUNT as i32,
        diagnostics.condition_number,
        gdop,
        false,
        options.geometry_thresholds,
    )
}

fn matrix6(matrix: &DMatrix<f64>) -> [[f64; STATE_PARAM_COUNT]; STATE_PARAM_COUNT] {
    let mut out = [[0.0_f64; STATE_PARAM_COUNT]; STATE_PARAM_COUNT];
    for row in 0..STATE_PARAM_COUNT {
        for col in 0..STATE_PARAM_COUNT {
            out[row][col] = matrix[(row, col)];
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct RtnResidual {
    normalized_qr: bool,
    satellite: GnssSatelliteId,
    time_scale: TimeScale,
    epoch_j2000_s: f64,
    radial_m: f64,
    along_m: f64,
    cross_m: f64,
}

fn rtn_residuals_for_state(
    satellite: GnssSatelliteId,
    initial: CartesianState,
    observations: &[OrbitObservation],
    options: &OrbitFitOptions,
) -> Result<Vec<RtnResidual>, OrbitFitError> {
    let states = propagate_to_observations(satellite, initial, observations, options)?;
    let mut residuals = Vec::with_capacity(observations.len());
    for (state, observation) in states.iter().zip(observations) {
        let [radial, along, cross] = if options.uses_release_trust_region() {
            trust_region_rtn_axes(state)
        } else {
            rtn_to_eci_rotation(state.position_array(), state.velocity_array())
                .map(|rotation| mat3::inline_tr(&rotation))
        }
        .map_err(|reason| OrbitFitError::RtnFrame { satellite, reason })?;
        let predicted_itrs =
            predicted_itrs_position(satellite, state.position_array(), observation)?;
        let diff_itrs = [
            predicted_itrs[0] - observation.observed_itrs_km[0],
            predicted_itrs[1] - observation.observed_itrs_km[1],
            predicted_itrs[2] - observation.observed_itrs_km[2],
        ];
        let diff = itrs_residual_to_gcrs(satellite, diff_itrs, observation)?;
        let radial_km = vec3::dot3_ref(&diff, &radial);
        let along_km = vec3::dot3_ref(&diff, &along);
        let cross_km = vec3::dot3_ref(&diff, &cross);
        residuals.push(RtnResidual {
            normalized_qr: false,
            satellite,
            time_scale: observation.time_scale,
            epoch_j2000_s: observation.label_j2000_s,
            radial_m: radial_km * M_PER_KM,
            along_m: along_km * M_PER_KM,
            cross_m: cross_km * M_PER_KM,
        });
    }
    Ok(residuals)
}

fn trust_region_rtn_axes(state: &CartesianState) -> Result<[[f64; 3]; 3], RtnFrameError> {
    let position = state.position_array();
    let momentum = vec3::cross3(position, state.velocity_array());
    if vec3::norm3(position) < 1.0e-30 {
        return Err(RtnFrameError::ZeroPosition);
    }
    if vec3::norm3(momentum) < 1.0e-30 {
        return Err(RtnFrameError::ParallelPositionVelocity);
    }
    let radial = vec3::unit3_ref_unchecked(&position);
    let cross = vec3::unit3_ref_unchecked(&momentum);
    Ok([radial, vec3::cross3(cross, radial), cross])
}

fn predicted_itrs_position(
    satellite: GnssSatelliteId,
    position_gcrs_km: [f64; 3],
    observation: &OrbitObservation,
) -> Result<[f64; 3], OrbitFitError> {
    if let Some(orientation) = observation.orientation {
        return orientation
            .gcrf_to_itrf_position_km(position_gcrs_km)
            .map_err(|source| OrbitFitError::Frame { satellite, source });
    }

    let rotation = observation
        .trust_region_rotation
        .as_ref()
        .expect("unoriented fit rotation");
    mat3_vec3_mul(rotation, &position_gcrs_km)
        .map_err(|source| OrbitFitError::Frame { satellite, source })
}

fn itrs_residual_to_gcrs(
    satellite: GnssSatelliteId,
    diff_itrs_km: [f64; 3],
    observation: &OrbitObservation,
) -> Result<[f64; 3], OrbitFitError> {
    if let Some(orientation) = observation.orientation {
        return orientation
            .itrf_to_gcrf_position_km(diff_itrs_km)
            .map_err(|source| OrbitFitError::Frame { satellite, source });
    }

    let rotation = observation
        .trust_region_rotation
        .as_ref()
        .expect("unoriented fit rotation");
    mat3_vec3_mul(&mat3::inline_tr(rotation), &diff_itrs_km)
        .map_err(|source| OrbitFitError::Frame { satellite, source })
}

fn ledger_rms_3d_m(residuals: &[RtnResidual]) -> f64 {
    let mut sumsq = 0.0;
    for residual in residuals {
        sumsq += residual.radial_m * residual.radial_m;
        sumsq += residual.along_m * residual.along_m;
        sumsq += residual.cross_m * residual.cross_m;
    }
    (sumsq / residuals.len() as f64).sqrt()
}

#[derive(Default)]
struct ResidualAccum {
    has_trust_region: bool,
    radial_sumsq_m2: f64,
    along_sumsq_m2: f64,
    cross_sumsq_m2: f64,
    n: usize,
}

impl ResidualAccum {
    fn push(&mut self, residual: RtnResidual) {
        self.has_trust_region |= !residual.normalized_qr;
        self.radial_sumsq_m2 += residual.radial_m * residual.radial_m;
        self.along_sumsq_m2 += residual.along_m * residual.along_m;
        self.cross_sumsq_m2 += residual.cross_m * residual.cross_m;
        self.n += 1;
    }

    fn finish(&self, min_ledger_samples: usize) -> OrbitResidualStats {
        let n = self.n as f64;
        let radial = self.radial_sumsq_m2 / n;
        let along = self.along_sumsq_m2 / n;
        let cross = self.cross_sumsq_m2 / n;
        let mean_square = if self.has_trust_region {
            (self.radial_sumsq_m2 + self.along_sumsq_m2 + self.cross_sumsq_m2) / n
        } else {
            radial + along + cross
        };
        OrbitResidualStats {
            radial_rms_m: radial.sqrt(),
            along_rms_m: along.sqrt(),
            cross_rms_m: cross.sqrt(),
            rms_3d_m: mean_square.sqrt(),
            n: self.n,
            low_sample_count: self.n < min_ledger_samples,
        }
    }
}

fn build_ledger(
    residuals: Vec<RtnResidual>,
    time_scale: TimeScale,
    min_ledger_samples: usize,
) -> Result<OrbitResidualLedger, OrbitFitError> {
    if residuals.is_empty() {
        return Err(OrbitFitError::EmptySelection);
    }
    let mut per_sat_accum: BTreeMap<GnssSatelliteId, ResidualAccum> = BTreeMap::new();
    let mut per_constellation_accum: BTreeMap<GnssSystem, ResidualAccum> = BTreeMap::new();
    let mut start = f64::INFINITY;
    let mut end = f64::NEG_INFINITY;
    for residual in residuals {
        start = start.min(residual.epoch_j2000_s);
        end = end.max(residual.epoch_j2000_s);
        per_sat_accum
            .entry(residual.satellite)
            .or_default()
            .push(residual);
        per_constellation_accum
            .entry(residual.satellite.system)
            .or_default()
            .push(residual);
    }

    let per_sat = per_sat_accum
        .iter()
        .map(|(&sat, accum)| (sat, accum.finish(min_ledger_samples)))
        .collect();
    let per_constellation = per_constellation_accum
        .iter()
        .map(|(&system, accum)| (system, accum.finish(min_ledger_samples)))
        .collect();

    Ok(OrbitResidualLedger {
        per_sat,
        per_constellation,
        arc_span: OrbitArcSpan {
            time_scale,
            start_j2000_s: start,
            end_j2000_s: end,
            duration_s: end - start,
        },
    })
}

#[cfg(test)]
mod ut1_policy_tests {
    use super::*;
    use crate::astro::frames::TdbEarthOrientationProvider;
    use crate::astro::time::DegradeReason;
    use std::sync::Arc;

    fn options_with_provider(mode: ValidityMode) -> OrbitFitOptions {
        OrbitFitOptions {
            propagation_context: PropagationContext::new().with_body_fixed_frame_provider(
                Arc::new(TdbEarthOrientationProvider::new().with_validity(mode)),
            ),
            ..OrbitFitOptions::default()
        }
    }

    #[test]
    fn auto_discards_the_failed_attempts_ut1_departures_and_error() {
        let options = OrbitFitOptions::default();
        let gate = Ut1Gate::new(ValidityMode::Permissive);
        let result = fit_with_estimator(&options, &gate, |options, gate, normalized_qr| {
            if normalized_qr {
                gate.note(Some(DegradeReason::BeforeCoverage)).unwrap();
                options
                    .propagation_context
                    .merge_departure(Some(DegradeReason::AfterCoverage));
                Err(OrbitFitError::MixedTimeScales)
            } else {
                assert_eq!(gate.finish(()).unwrap().degraded, None);
                assert_eq!(options.propagation_context.ut1_departure(), None);
                Err(OrbitFitError::EmptySelection)
            }
        });
        assert!(matches!(result, Err(OrbitFitError::EmptySelection)));
        assert_eq!(gate.finish(()).unwrap().degraded, None);
        assert_eq!(options.propagation_context.ut1_departure(), None);
    }

    #[test]
    fn a_fit_refuses_a_propagation_provider_with_another_ut1_mode_up_front() {
        let satellite = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
        let permissive = options_with_provider(ValidityMode::Permissive);
        let error = fit_precise_ephemeris_sample_orbits(&[], &[satellite], &permissive)
            .expect_err("a strict fit with a permissive provider");
        assert!(matches!(
            error,
            OrbitFitError::Ut1ValidityMismatch {
                fit: ValidityMode::Strict,
                provider: Ut1ProviderRole::Propagation,
                provider_mode: ValidityMode::Permissive,
            }
        ));
        let error = fit_precise_ephemeris_sample_orbits_with_validity(
            &[],
            &[satellite],
            &options_with_provider(ValidityMode::Strict),
            ValidityMode::Permissive,
        )
        .expect_err("a permissive fit with a strict provider");
        assert!(matches!(
            error,
            OrbitFitError::Ut1ValidityMismatch {
                fit: ValidityMode::Permissive,
                provider: Ut1ProviderRole::Propagation,
                provider_mode: ValidityMode::Strict,
            }
        ));
        // Matching modes pass the check and reach the fit's own validation.
        let error = fit_precise_ephemeris_sample_orbits_with_validity(
            &[],
            &[satellite],
            &permissive,
            ValidityMode::Permissive,
        )
        .expect_err("no samples");
        assert!(!matches!(error, OrbitFitError::Ut1ValidityMismatch { .. }));
    }

    #[test]
    fn the_orientation_provider_mode_is_checked_against_the_fit() {
        let permissive = TdbEarthOrientationProvider::new().with_validity(ValidityMode::Permissive);
        assert!(matches!(
            check_provider_validity(
                ValidityMode::Strict,
                Ut1ProviderRole::Orientation,
                &permissive
            ),
            Err(OrbitFitError::Ut1ValidityMismatch {
                provider: Ut1ProviderRole::Orientation,
                ..
            })
        ));
        assert!(check_provider_validity(
            ValidityMode::Permissive,
            Ut1ProviderRole::Orientation,
            &permissive
        )
        .is_ok());
        assert!(check_provider_validity(
            ValidityMode::Strict,
            Ut1ProviderRole::Orientation,
            &TdbEarthOrientationProvider::new()
        )
        .is_ok());
    }

    #[test]
    fn ecef_observations_keep_leap_time_and_civil_labels() {
        use crate::astro::time::civil::j2000_seconds;
        use crate::bias::civil_datetime_instant;
        use crate::ppp_corrections::CivilDateTime;

        let satellite = GnssSatelliteId::new(GnssSystem::Gps, 7).unwrap();
        let labels = [
            (2016, 12, 31, 23, 59, 59.5),
            (2016, 12, 31, 23, 59, 60.5),
            (2017, 1, 1, 0, 0, 0.5),
        ];
        let samples = labels.map(|(year, month, day, hour, minute, second)| {
            let epoch = civil_datetime_instant(
                CivilDateTime {
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                },
                TimeScale::Utc,
            )
            .unwrap();
            PreciseEphemerisSample::new(satellite, epoch, [26_560_000.0, 1_000.0, 0.0], None)
        });
        let states = samples.map(|sample| {
            let orientation = EarthOrientation::from_instant(sample.epoch).unwrap();
            OrientedPreciseEphemerisStateSample::new(
                PreciseEphemerisStateSample::new(
                    satellite,
                    sample.epoch,
                    sample.position_ecef_m,
                    [0.0, 3_000.0, 0.0],
                    None,
                    None,
                ),
                orientation,
            )
        });
        let gate = Ut1Gate::new(ValidityMode::Permissive);
        let options = OrbitFitOptions::default();
        for observations in [
            collect_observations(&samples, None, satellite, &gate, &options, true).unwrap(),
            collect_state_observations(&states, satellite, &gate, true).unwrap(),
        ] {
            for ((observation, sample), (year, month, day, hour, minute, second)) in
                observations.iter().zip(samples).zip(labels)
            {
                let [month, day, hour, minute] = [month, day, hour, minute].map(i32::from);
                let scales = TimeScales::from_utc(year, month, day, hour, minute, second).unwrap();
                let (tdb, tt) = dynamical_seconds(&scales, satellite).unwrap();
                assert_eq!(observation.epoch_tdb_j2000_s.to_bits(), tdb.to_bits());
                assert_eq!(observation.epoch_tt_j2000_s.to_bits(), tt.to_bits());
                let metres = EarthOrientation::from_time_scales(&scales)
                    .unwrap()
                    .itrf_to_gcrf_position_m(sample.position_ecef_m)
                    .unwrap();
                assert_eq!(
                    observation.si_observation.unwrap().1.map(f64::to_bits),
                    metres.map(f64::to_bits)
                );
                assert_eq!(
                    observation.label_j2000_s.to_bits(),
                    j2000_seconds(year, month, day, hour, minute, second).to_bits()
                );
            }
        }
    }

    #[test]
    fn ecef_observations_distinguish_the_last_utc_tick_from_midnight() {
        let satellite = GnssSatelliteId::new(GnssSystem::Gps, 7).unwrap();
        let epochs = [
            Instant::from_utc_civil(2016, 12, 31, 23, 59, 59.999_999_99).unwrap(),
            Instant::from_utc_civil(2017, 1, 1, 0, 0, 0.0).unwrap(),
        ];
        let samples = epochs.map(|epoch| {
            PreciseEphemerisSample::new(satellite, epoch, [26_560_000.0, 1_000.0, 0.0], None)
        });
        let gate = Ut1Gate::new(ValidityMode::Permissive);
        let options = OrbitFitOptions::default();
        let observations =
            collect_observations(&samples, None, satellite, &gate, &options, true).unwrap();
        let last_tick = TimeScales::from_utc(2016, 12, 31, 23, 59, 59.999_999_99).unwrap();
        let (tdb, tt) = dynamical_seconds(&last_tick, satellite).unwrap();
        assert_eq!(observations[0].epoch_tdb_j2000_s.to_bits(), tdb.to_bits());
        assert_eq!(observations[0].epoch_tt_j2000_s.to_bits(), tt.to_bits());
        assert_eq!(
            observations[0].label_j2000_s.to_bits(),
            observations[1].label_j2000_s.to_bits()
        );
        assert!(observations[0].epoch_tt_j2000_s < observations[1].epoch_tt_j2000_s);
    }

    #[test]
    fn a_departure_without_a_satellite_is_a_typed_fit_error() {
        let gate = Ut1Gate::new(ValidityMode::Strict);
        let error = gate
            .note(Some(DegradeReason::AfterCoverage))
            .map_err(fit_frame_error)
            .expect_err("strict refusal");
        assert!(matches!(
            error,
            OrbitFitError::Ut1OutsideCoverage(DegradeReason::AfterCoverage)
        ));
    }

    #[test]
    fn multi_satellite_fits_ignore_duplicates_and_satellite_order() {
        use crate::astro::time::civil::j2000_seconds;

        let g01 = GnssSatelliteId::new(GnssSystem::Gps, 1).unwrap();
        let g02 = GnssSatelliteId::new(GnssSystem::Gps, 2).unwrap();
        let start = j2000_seconds(2020, 6, 25, 0, 0, 0.0) as i64;
        let provider = TdbEarthOrientationProvider::default();

        // Build two distinct two-body GPS arcs with small deterministic offsets
        // so residuals are non-zero and differ between G01 and G02.
        let make_samples = |sat: GnssSatelliteId, pos0: [f64; 3], vel0: [f64; 3], bias_m: f64| {
            let t0 = start as f64;
            let prop = StatePropagator {
                initial: CartesianState::new(t0, pos0, vel0),
                force_model: ForceModelKind::two_body(),
                integrator: IntegratorKind::Dp54,
                options: IntegratorOptions::default(),
                drag: None,
                space_weather: None,
            };
            let epochs: Vec<Instant> = (0..5i64)
                .map(|k| {
                    Instant::from_nanos(TimeScale::Tdb, i128::from(start + k * 300) * 1_000_000_000)
                })
                .collect();
            let tdb: Vec<f64> = (0..5i64).map(|k| (start + k * 300) as f64).collect();
            let states = prop.ephemeris(&tdb).unwrap();
            epochs
                .into_iter()
                .zip(states)
                .enumerate()
                .map(|(k, (epoch, state))| {
                    let orient = provider
                        .orientation_at_tdb_seconds(state.epoch_tdb_seconds)
                        .unwrap();
                    let itrf_km = orient
                        .gcrf_to_itrf_position_km(state.position_array())
                        .unwrap();
                    let offset_m = if k == 2 { bias_m } else { 0.0 };
                    PreciseEphemerisSample::new(
                        sat,
                        epoch,
                        [
                            itrf_km[0] * M_PER_KM + offset_m,
                            itrf_km[1] * M_PER_KM - 0.5 * offset_m,
                            itrf_km[2] * M_PER_KM,
                        ],
                        None,
                    )
                })
                .collect::<Vec<_>>()
        };

        let mut samples = make_samples(
            g01,
            [20_200.0, -11_300.0, 14_400.0],
            [1.25, 2.65, 2.05],
            1.7,
        );
        samples.extend(make_samples(
            g02,
            [-14_100.0, 18_500.0, 13_200.0],
            [-2.30, -1.75, 2.10],
            3.3,
        ));

        let options = OrbitFitOptions {
            force_model: ForceModelKind::two_body(),
            min_ledger_samples: 6,
            ..OrbitFitOptions::default()
        };

        let single = fit_precise_ephemeris_sample_orbits(&samples, &[g01], &options).unwrap();
        let duplicated =
            fit_precise_ephemeris_sample_orbits(&samples, &[g01, g01], &options).unwrap();
        assert_eq!(duplicated.fits.len(), 1);
        assert_eq!(duplicated.ledger.per_sat[&g01].n, 5);
        assert!(duplicated.ledger.per_sat[&g01].low_sample_count);
        assert_eq!(duplicated, single);

        let ab = fit_precise_ephemeris_sample_orbits(&samples, &[g01, g02], &options).unwrap();
        let ba = fit_precise_ephemeris_sample_orbits(&samples, &[g02, g01], &options).unwrap();
        let dup_ab =
            fit_precise_ephemeris_sample_orbits(&samples, &[g02, g01, g02], &options).unwrap();
        assert_eq!(
            ab.ledger.per_constellation[&GnssSystem::Gps]
                .rms_3d_m
                .to_bits(),
            ba.ledger.per_constellation[&GnssSystem::Gps]
                .rms_3d_m
                .to_bits()
        );
        assert_eq!(ab, ba);
        assert_eq!(ab, dup_ab);
    }
}
