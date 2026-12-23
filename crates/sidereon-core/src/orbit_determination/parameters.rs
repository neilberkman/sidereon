//! Force-parameter estimation in the batch orbit fit: the method, weights,
//! time argument and validation are described in the parent module's
//! documentation, section "Force-parameter estimation".

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use nalgebra::{DMatrix, Vector3};

#[cfg(test)]
use super::dynamical_seconds_from_instant;
use super::orekit::{
    fit_positions, BatchError, BatchFit, BatchIntegrator, BatchOptions, ParameterDriver,
    PositionMeasurement,
};
use super::{
    check_provider_validity, collect_provider_sp3_observations, fit_frame_error,
    instant_j2000_seconds, observation_epoch, FitWork, OrbitFitError, OrbitFitOptions,
    OrbitFitOptionsError, OrbitObservation, OrbitResidualStats, Ut1ProviderRole, MIN_SEED_SAMPLES,
};
use crate::astro::covariance::rtn_to_eci_rotation;
use crate::astro::error::PropagationError;
use crate::astro::forces::si::{EclipseDetectors, Evaluation, ParameterUnits};
use crate::astro::forces::{DragParameters, ForceModel, ForceParameter, SpaceWeatherSource};
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::frames::orientation::EarthOrientationProvider;
use crate::astro::frames::transforms::Ut1Gate;
use crate::astro::integrators::DormandPrince853;
use crate::astro::iod;
use crate::astro::math::ad::ScaledF64;
use crate::astro::math::portable;
use crate::astro::propagator::api::{stated_unread_field, without_unread_fields};
use crate::astro::propagator::variational::{checked_integration_method, propagate_trajectory};
use crate::astro::propagator::{
    propagate_variational, ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions,
    PropagationContext, StatePropagator, VariationalEpoch, VariationalEquations, VariationalState,
};
use crate::astro::state::CartesianState;
use crate::astro::time::model::Instant;
use crate::astro::time::{Validated, ValidityMode};
use crate::constants::{M_PER_KM, SECONDS_PER_DAY};
use crate::sp3::Sp3;
use crate::GnssSatelliteId;

/// Names of the six initial-state parameters, the first rows and columns of
/// [`OrbitParameterCovariance::Estimated`]: inertial position in km and
/// velocity in km/s.
pub const STATE_PARAMETER_NAMES: [&str; 6] =
    ["x_km", "y_km", "z_km", "vx_km_s", "vy_km_s", "vz_km_s"];

const STATE_PARAMETER_COUNT: usize = STATE_PARAMETER_NAMES.len();

/// Most halvings of one Gauss-Newton step that raises the weighted sum of
/// squared residuals; the last halved step is taken.
const MAX_STEP_HALVINGS: usize = 8;

/// A step is checked against the weighted sum of squared residuals only when
/// the decrease the linearization predicts for it, `dx^T N dx`, exceeds both
/// this absolute amount (a step of one formal standard deviation) and
/// [`LINE_SEARCH_RELATIVE_DECREASE`] of the sum. Smaller steps lie well inside
/// the region where the linearization holds.
const LINE_SEARCH_MIN_DECREASE: f64 = 1.0;

/// The relative part of the line-search threshold. The sum carries the
/// integration error of the trajectory: on a one-day GNSS arc it changes by
/// about 1e-8 of itself between evaluations at estimates that differ by less
/// than the noise, so a predicted decrease below 1e-6 of the sum is not
/// resolved by comparing sums.
const LINE_SEARCH_RELATIVE_DECREASE: f64 = 1.0e-6;

/// Components of the weakest parameter combination reported with
/// singular or ill-conditioned normal equations: those at least this large in
/// the unit singular vector of the column-scaled design.
const WEAKEST_COMPONENT_REPORT: f64 = 0.1;

/// Estimator of the initial state and selected force parameters.
///
/// # Effective integrator
///
/// Both estimators resolve the integration method with the same rule:
/// - if [`IntegratorOptions::method`] is `Some(m)` with `m` other than
///   [`IntegrationMethod::Automatic`], use `m`;
/// - otherwise, if [`OrbitParameterFitOptions::integrator`] is
///   [`IntegratorKind::Rk4`], use [`IntegrationMethod::RungeKutta4`];
/// - otherwise ([`IntegratorKind::Dp54`], the default), use the estimator's own
///   integrator: [`IntegrationMethod::DormandPrince853`] for
///   [`Self::NormalizedQr`] and [`IntegrationMethod::DormandPrince54`] for
///   [`Self::ColumnScaled`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum OrbitParameterEstimator {
    /// Column-scaled least squares with a line search and a convergence
    /// threshold in formal standard deviations.
    ///
    /// Its default integrator (when [`IntegratorOptions::method`] is `None` or
    /// [`IntegrationMethod::Automatic`] and
    /// [`OrbitParameterFitOptions::integrator`] is [`IntegratorKind::Dp54`]) is
    /// Dormand–Prince 5(4). To restore the 4.2.0 estimator and integrator
    /// settings, select this variant with `integrator = IntegratorKind::Dp54`,
    /// `integrator_options = IntegratorOptions::default()`, and
    /// `max_iterations = 25`. Explicit DP853 integrates the variational
    /// equations as [`propagate_variational`] does.
    ColumnScaled,
    /// Direct Gauss–Newton with normalized drivers and QR factorization.
    ///
    /// This is the default estimator. It integrates the SI Cartesian equations
    /// of motion and variational equations with whichever integrator the
    /// effective-integrator rule selects. The default Dormand–Prince 8(5,3)
    /// detects eclipse boundaries, truncates steps, and resets the state
    /// transition at crossings. Tested outputs match the Orekit 13.1.10
    /// `BatchLSEstimator` fixtures bit for bit. Dormand–Prince 5(4) and
    /// Runge–Kutta 4 use [`Self::ColumnScaled`] shadow handling.
    ///
    /// Position residuals are whitened by `1/σ`, and convergence is tested
    /// component by component in normalized coordinates. The fit reports the
    /// a-posteriori variance-factor-scaled covariance `s0^2 (H^T W H)^-1` on
    /// [`OrbitParameterFit::covariance`] (formed element by element as
    /// `variance_factor * c_ij` from the physical formal covariance `c_ij`,
    /// preserving scale-free correlations) and the unscaled physical formal
    /// covariance `(H^T W H)^-1` on
    /// [`FormalOrbitParameterFit::formal_covariance`].
    NormalizedQr(NormalizedQrOptions),
}

impl Default for OrbitParameterEstimator {
    fn default() -> Self {
        Self::NormalizedQr(NormalizedQrOptions::default())
    }
}

/// Driver scales and factorization thresholds for normalized Gauss–Newton.
///
/// Applies only to [`OrbitParameterEstimator::NormalizedQr`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NormalizedQrOptions {
    /// Finite positive position driver scale in metres. Defaults to `1e-3` m.
    /// The velocity scale follows from the initial position, velocity, and
    /// central gravitational parameter.
    pub position_scale_m: f64,
    /// Cartesian position tolerance in metres used to derive DP853 step
    /// tolerances. The default is `None`, which uses
    /// `integrator_options.abs_tol * 1000.0` for DP853 (`1e-6` m with
    /// [`OrbitParameterFitOptions::default`]). An explicit value must be
    /// finite and positive when DP853 is selected, and
    /// `integrator_options.abs_tol`, which it replaces, must then have its
    /// default: another value gives [`OrbitFitError::InvalidOption`]. DP54 and
    /// RK4 ignore this field.
    pub position_tolerance_m: Option<f64>,
    /// Finite nonnegative absolute threshold on the QR diagonal of the
    /// normalized design matrix. Defaults to `1e-11`.
    pub qr_threshold: f64,
    /// Finite nonnegative absolute threshold on the QR diagonal of the
    /// formal normal matrix. Defaults to `1e-14`.
    pub covariance_threshold: f64,
    /// Positive limit on evaluations of the measurements and their Jacobian.
    /// Defaults to 80.
    pub max_evaluations: usize,
    /// Force parameter scale overrides by name. Defaults to an empty map.
    /// Scales must be finite and positive and use SI for acceleration
    /// coefficients and the model's own units for other parameters.
    pub force_parameter_scales: BTreeMap<String, f64>,
}

impl Default for NormalizedQrOptions {
    fn default() -> Self {
        Self {
            position_scale_m: 1.0e-3,
            position_tolerance_m: None,
            qr_threshold: 1.0e-11,
            covariance_threshold: 1.0e-14,
            max_evaluations: 80,
            force_parameter_scales: BTreeMap::new(),
        }
    }
}

/// Options of a force-parameter orbit fit.
///
/// [`Default::default`] selects
/// [`OrbitParameterEstimator::NormalizedQr(NormalizedQrOptions::default())`](OrbitParameterEstimator::NormalizedQr)
/// with `integrator = IntegratorKind::Dp54` and `integrator_options.method = None`,
/// which resolves to Dormand–Prince 8(5,3) (`position_tolerance_m = 1.0e-6` m
/// via `integrator_options.abs_tol`, `min_step = 1.0e-3` s,
/// `max_step = 300.0` s), `max_iterations = 40`,
/// `convergence_threshold = 1.0e-3`, `observation_sigma_m = 1.0` m, and
/// `ForceModelKind::earth_phase_a(None)`. To restore the 4.2.0 estimator and
/// integrator settings, set `estimator = OrbitParameterEstimator::ColumnScaled`,
/// `integrator = IntegratorKind::Dp54`,
/// `integrator_options = IntegratorOptions::default()`, and `max_iterations = 25`.
#[derive(Clone)]
#[non_exhaustive]
pub struct OrbitParameterFitOptions {
    /// Gravity and the other built-in force components. Applies to both
    /// estimators.
    ///
    /// Defaults to [`ForceModelKind::earth_phase_a`] without solar radiation
    /// pressure: Earth two-body gravity, GCRF zonal harmonics J2 through J6,
    /// Sun and Moon third-body gravity, and Schwarzschild relativity. With the
    /// default [`PropagationContext`], third-body Sun and Moon positions come
    /// from the crate's analytic series, which has no built-in Orekit
    /// counterpart; attach a JPL DE ephemeris through
    /// [`PropagationContext::with_de_ephemeris`] to match Orekit's built-in
    /// planetary ephemerides.
    pub force_model: ForceModelKind,
    /// Optional atmospheric drag added to [`Self::force_model`]. Applies to
    /// both estimators.
    pub drag: Option<DragParameters>,
    /// Optional per-epoch space-weather source for the drag. Applies to both
    /// estimators.
    pub space_weather: Option<SpaceWeatherSource>,
    /// Force models added after [`Self::force_model`] and the drag, in order,
    /// for example an
    /// [`EmpiricalRtnAcceleration`](crate::astro::forces::EmpiricalRtnAcceleration).
    /// Applies to both estimators.
    pub additional_forces: Vec<Arc<dyn ForceModel>>,
    /// Names of the force-model parameters estimated with the initial state,
    /// in the order of the estimate and its covariance. Each must be listed by
    /// exactly one force model; the others keep the values their models hold.
    /// Applies to both estimators.
    pub estimated_parameters: Vec<String>,
    /// Estimator of the trajectory and selected force parameters.
    ///
    /// Defaults to [`OrbitParameterEstimator::NormalizedQr`]. See
    /// [`OrbitParameterEstimator`] for how the estimator participates in
    /// resolving the effective integrator.
    pub estimator: OrbitParameterEstimator,
    /// Integrator fallback used when [`IntegratorOptions::method`] is `None` or
    /// [`IntegrationMethod::Automatic`].
    ///
    /// Applies to both estimators and to observation seeding according to the
    /// effective-integrator rule:
    /// - if `integrator_options.method` is `Some(m)` with `m` other than
    ///   [`IntegrationMethod::Automatic`], use `m`;
    /// - otherwise, if `integrator` is [`IntegratorKind::Rk4`], use
    ///   [`IntegrationMethod::RungeKutta4`];
    /// - otherwise ([`IntegratorKind::Dp54`], the default), use the estimator's
    ///   own integrator: [`IntegrationMethod::DormandPrince853`] for
    ///   [`OrbitParameterEstimator::NormalizedQr`] and
    ///   [`IntegrationMethod::DormandPrince54`] for
    ///   [`OrbitParameterEstimator::ColumnScaled`].
    pub integrator: IntegratorKind,
    /// Step and tolerance controls of the integrator.
    ///
    /// Defaults to `method = None` (resolving to
    /// [`IntegrationMethod::DormandPrince853`] under the default
    /// [`OrbitParameterEstimator::NormalizedQr`] estimator),
    /// `abs_tol = 1.0e-6 / 1000.0` (km, yielding `1.0e-6` m position
    /// tolerance), `min_step = 1.0e-3` s, `max_step = 300.0` s, and the
    /// remaining fields from [`IntegratorOptions::default`].
    ///
    /// The effective integrator for both estimators is resolved as:
    /// - if `method` is `Some(m)` with `m` other than
    ///   [`IntegrationMethod::Automatic`], use `m`;
    /// - otherwise, if [`Self::integrator`] is [`IntegratorKind::Rk4`], use
    ///   [`IntegrationMethod::RungeKutta4`];
    /// - otherwise ([`IntegratorKind::Dp54`]), use
    ///   [`IntegrationMethod::DormandPrince853`] for
    ///   [`OrbitParameterEstimator::NormalizedQr`] and
    ///   [`IntegrationMethod::DormandPrince54`] for
    ///   [`OrbitParameterEstimator::ColumnScaled`].
    ///
    /// - Under [`OrbitParameterEstimator::NormalizedQr`] with DP853, the fit
    ///   uses `min_step`, `max_step`, `max_steps`, and
    ///   [`NormalizedQrOptions::position_tolerance_m`] when set or
    ///   `abs_tol * 1000.0` otherwise to obtain Orekit's Cartesian position
    ///   tolerance in metres. It uses automatic initial step selection, derives
    ///   relative tolerances from the orbit, interpolates at observation times
    ///   with eclipse boundary detection and Jacobian resets, and ignores
    ///   `dense_output` during fitting.
    /// - With DP54 or RK4, both estimators use DP54 (`abs_tol`, `rel_tol`,
    ///   `min_step`, `max_step`,
    ///   `initial_step`, `max_steps`) or RK4 (`initial_step`, `max_steps`)
    ///   integrator, handling shadow
    ///   boundaries directly in the force evaluations without eclipse-event
    ///   step truncation or Jacobian resets.
    /// - Under [`OrbitParameterEstimator::ColumnScaled`] with explicit DP853,
    ///   the fit integrates the variational equations as
    ///   [`propagate_variational`] does: SI forces, `min_step`, `max_step`,
    ///   `max_steps`, and Orekit's Cartesian tolerances derived from
    ///   `abs_tol`, with apparent-disc eclipse boundaries located during
    ///   integration and no Jacobian resets.
    ///
    /// A field that the method does not read must have its default, from here or
    /// from [`IntegratorOptions::default`]: see the table of
    /// [`IntegratorOptions`]. The same holds for `abs_tol` where
    /// [`NormalizedQrOptions::position_tolerance_m`] replaces it. Another value
    /// gives [`OrbitFitError::InvalidOption`].
    pub integrator_options: IntegratorOptions,
    /// Propagation context shared with the force models. Applies to both
    /// estimators.
    pub propagation_context: PropagationContext,
    /// A-priori standard deviation of each observed position component, m.
    /// Applies to both estimators (defaults to `1.0` m).
    ///
    /// It sets the weights `1 / sigma^2`, the a-posteriori variance factor
    /// `s0^2`, and the unscaled physical formal covariance `(H^T W H)^-1`
    /// reported on [`FormalOrbitParameterFit::formal_covariance`]. For both
    /// estimators, [`OrbitParameterFit::covariance`] reports the a-posteriori
    /// scaled covariance `s0^2 (H^T W H)^-1`, which is independent of `sigma`
    /// (up to rounding in [`OrbitParameterEstimator::NormalizedQr`]).
    pub observation_sigma_m: f64,
    /// Maximum number of Gauss–Newton steps for either estimator. Defaults to
    /// `40`; the 4.2.0 default was `25`.
    ///
    /// [`OrbitParameterEstimator::NormalizedQr`] also counts the initial
    /// evaluation against [`NormalizedQrOptions::max_evaluations`].
    pub max_iterations: usize,
    /// Convergence threshold. Applies to both estimators (defaults to
    /// `1.0e-3`).
    ///
    /// For [`OrbitParameterEstimator::NormalizedQr`], the largest allowed
    /// component change in normalized driver coordinates. For
    /// [`OrbitParameterEstimator::ColumnScaled`], the full-step length in
    /// formal standard deviations (`sqrt(dx^T N dx)`).
    pub convergence_threshold: f64,
    /// Largest accepted condition number of the normal equations after their
    /// columns are scaled to unit diagonal; `f64::INFINITY` accepts every
    /// numerically regular system.
    ///
    /// Applies only to [`OrbitParameterEstimator::ColumnScaled`] (defaults to
    /// `1.0e12`). Ignored by [`OrbitParameterEstimator::NormalizedQr`], which
    /// uses [`NormalizedQrOptions::qr_threshold`] and
    /// [`NormalizedQrOptions::covariance_threshold`].
    pub max_condition_number: f64,
    /// Residual count below which the residual statistics are marked low-n.
    /// Applies to both estimators (defaults to `3`).
    pub min_ledger_samples: usize,
}

impl OrbitParameterFitOptions {
    /// Resolve the integration method for every estimator:
    /// - if `integrator_options.method` is `Some(m)` other than `Automatic`,
    ///   use `m`;
    /// - otherwise, if `integrator` is `IntegratorKind::Rk4`, use RK4;
    /// - otherwise (`IntegratorKind::Dp54`), use the estimator's own
    ///   integrator (DP853 for `NormalizedQr`, DP54 for `ColumnScaled`).
    fn effective_integration_method(&self) -> IntegrationMethod {
        if let Some(method) = self
            .integrator_options
            .method
            .filter(|&method| method != IntegrationMethod::Automatic)
        {
            return method;
        }
        match self.integrator {
            IntegratorKind::Rk4 => IntegrationMethod::RungeKutta4,
            IntegratorKind::Dp54 => match self.estimator {
                OrbitParameterEstimator::NormalizedQr(_) => IntegrationMethod::DormandPrince853,
                OrbitParameterEstimator::ColumnScaled => IntegrationMethod::DormandPrince54,
            },
        }
    }

    /// The options of the propagation with the method that runs. The fields it
    /// does not read have the defaults of propagation, not those of the fit.
    fn effective_integrator_options(&self) -> IntegratorOptions {
        let method = self.effective_integration_method();
        without_unread_fields(method, self.integrator_options.with_method(Some(method)))
    }
}

impl Default for OrbitParameterFitOptions {
    fn default() -> Self {
        Self {
            force_model: ForceModelKind::earth_phase_a(None),
            drag: None,
            space_weather: None,
            additional_forces: Vec::new(),
            estimated_parameters: Vec::new(),
            estimator: OrbitParameterEstimator::default(),
            integrator: IntegratorKind::Dp54,
            integrator_options: IntegratorOptions {
                method: None,
                abs_tol: 1.0e-6 / M_PER_KM,
                min_step: 1.0e-3,
                max_step: 300.0,
                ..IntegratorOptions::default()
            },
            propagation_context: PropagationContext::default(),
            observation_sigma_m: 1.0,
            max_iterations: 40,
            convergence_threshold: 1.0e-3,
            max_condition_number: 1.0e12,
            min_ledger_samples: 3,
        }
    }
}

impl fmt::Debug for OrbitParameterFitOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let additional: Vec<Vec<String>> = self
            .additional_forces
            .iter()
            .map(|model| model.parameters().into_iter().map(|p| p.name).collect())
            .collect();
        f.debug_struct("OrbitParameterFitOptions")
            .field("force_model", &self.force_model)
            .field("drag", &self.drag)
            .field("space_weather", &self.space_weather.is_some())
            .field("additional_force_parameters", &additional)
            .field("estimated_parameters", &self.estimated_parameters)
            .field("estimator", &self.estimator)
            .field("integrator", &self.integrator)
            .field("integrator_options", &self.integrator_options)
            .field("observation_sigma_m", &self.observation_sigma_m)
            .field("max_iterations", &self.max_iterations)
            .field("convergence_threshold", &self.convergence_threshold)
            .field("max_condition_number", &self.max_condition_number)
            .field("min_ledger_samples", &self.min_ledger_samples)
            .finish_non_exhaustive()
    }
}

/// One observed position in the inertial frame of the propagation (GCRF).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InertialPositionSample {
    /// Observation epoch, in any time scale.
    pub epoch: Instant,
    /// Observed position, m.
    pub position_gcrf_m: [f64; 3],
}

/// One estimated force-model parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimatedForceParameter {
    /// Parameter name, as listed by its force model.
    pub name: String,
    /// The value the force model held, where the estimation started.
    pub initial_value: f64,
    /// The estimate, in the model's unit for the parameter.
    pub value: f64,
}

/// Covariance of a force-parameter orbit fit.
#[derive(Debug, Clone, PartialEq)]
pub enum OrbitParameterCovariance {
    /// Formal covariance scaled by the a-posteriori variance factor,
    /// `s0^2 (H^T W H)^-1`, for every estimator.
    Estimated {
        /// Covariance `s0^2 (H^T W H)^-1`, with rows and columns in the order
        /// of [`OrbitParameterFit::parameter_names`]: km, km/s and the force
        /// parameters' own units. For
        /// [`OrbitParameterEstimator::NormalizedQr`], each element is formed as
        /// `variance_factor * c_ij` from the unscaled physical formal
        /// covariance `c_ij`.
        matrix: DMatrix<f64>,
        /// Correlation coefficients of `matrix` (scale-free; identical to the
        /// formal covariance's correlation coefficients).
        correlation: DMatrix<f64>,
        /// The a-posteriori variance factor `s0^2`: the weighted sum of
        /// squared post-fit residuals over the degrees of freedom.
        variance_factor: f64,
        /// Residual components minus estimated parameters.
        degrees_of_freedom: usize,
    },
    /// No scaled covariance is reported: either the arc has no residual degrees
    /// of freedom, or the formal normal matrix is singular within the
    /// covariance threshold, or the formal or scaled covariance is not finite.
    /// Use [`fit_inertial_orbit_parameters_with_formal_covariance`] or
    /// [`fit_sp3_ecef_orbit_parameters_with_formal_covariance`] to obtain the
    /// unscaled physical formal covariance `(H^T W H)^-1` (including when the
    /// arc has zero residual degrees of freedom).
    Unbounded,
}

/// Unscaled physical formal covariance `(H^T W H)^-1` of a force-parameter
/// orbit fit (not scaled by `s0^2`), separating the formal covariance matrix
/// from the a-posteriori variance factor so it remains available both for
/// positive-degree-of-freedom fits and when the arc has zero residual degrees
/// of freedom.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FormalOrbitParameterCovariance {
    /// Unscaled physical formal covariance `(H^T W H)^-1`, with rows and
    /// columns in the order of [`OrbitParameterFit::parameter_names`]: km, km/s
    /// and the force parameters' own units.
    pub matrix: DMatrix<f64>,
    /// Correlation coefficients of `matrix`.
    pub correlation: DMatrix<f64>,
    /// The a-posteriori variance factor `s0^2`, or `None` when
    /// `degrees_of_freedom == 0`.
    pub variance_factor: Option<f64>,
    /// Residual components minus estimated parameters.
    pub degrees_of_freedom: usize,
}

/// Result of a force-parameter orbit fit together with its unscaled physical
/// formal covariance `(H^T W H)^-1` whenever the formal normal matrix is
/// non-singular and finite.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FormalOrbitParameterFit {
    /// Fitted initial state, force parameters, residuals, and a-posteriori
    /// scaled covariance `s0^2 (H^T W H)^-1` ([`OrbitParameterFit::covariance`]).
    pub fit: OrbitParameterFit,
    /// Unscaled physical formal covariance `(H^T W H)^-1` when defined and
    /// finite (for [`OrbitParameterEstimator::NormalizedQr`], Orekit's
    /// `getPhysicalCovariances` converted to fit units), including
    /// zero-degree-of-freedom arcs where `variance_factor` is `None` and
    /// [`OrbitParameterFit::covariance`] is
    /// [`OrbitParameterCovariance::Unbounded`].
    pub formal_covariance: Option<FormalOrbitParameterCovariance>,
    /// Number of measurement and Jacobian evaluations, including the seed,
    /// for [`OrbitParameterEstimator::NormalizedQr`].
    pub evaluations: Option<usize>,
}

impl FormalOrbitParameterFit {
    /// Unscaled formal standard deviation `sqrt(((H^T W H)^-1)_{ii})` of a
    /// parameter from [`Self::formal_covariance`], or `None` for an unknown
    /// name or when the formal covariance is unavailable.
    pub fn sigma(&self, name: &str) -> Option<f64> {
        let index = self.fit.parameter_index(name)?;
        self.formal_covariance
            .as_ref()
            .map(|cov| cov.matrix[(index, index)].sqrt())
    }

    /// Correlation coefficient of two parameters from [`Self::formal_covariance`],
    /// or `None` for an unknown name or when the formal covariance is unavailable.
    pub fn correlation(&self, first: &str, second: &str) -> Option<f64> {
        let row = self.fit.parameter_index(first)?;
        let column = self.fit.parameter_index(second)?;
        self.formal_covariance
            .as_ref()
            .map(|cov| cov.correlation[(row, column)])
    }
}

/// A post-fit residual, observed minus computed, in the radial, along-track
/// and cross-track frame of the fitted trajectory at the observation epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitRtnResidual {
    /// Observation epoch, TDB seconds past J2000.
    pub epoch_tdb_j2000_s: f64,
    /// TT seconds elapsed from the epoch of [`OrbitParameterFit::initial_state`]
    /// to the observation: how far the fitted trajectory was integrated.
    pub elapsed_tt_s: f64,
    /// Radial component, m.
    pub radial_m: f64,
    /// Along-track component, m.
    pub along_m: f64,
    /// Cross-track component, m.
    pub cross_m: f64,
}

/// Result of a force-parameter orbit fit.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitParameterFit {
    /// Satellite fitted.
    pub satellite: GnssSatelliteId,
    /// Estimated initial state at the first observation, epoch in TDB.
    /// [`OrbitRtnResidual::variational_epoch`] gives the epochs to propagate
    /// it to.
    pub initial_state: CartesianState,
    /// Estimated force parameters, in the order of
    /// [`OrbitParameterFitOptions::estimated_parameters`].
    pub force_parameters: Vec<EstimatedForceParameter>,
    /// [`STATE_PARAMETER_NAMES`] followed by the estimated force parameters:
    /// the order of the covariance.
    pub parameter_names: Vec<String>,
    /// A-posteriori variance-factor-scaled covariance `s0^2 (H^T W H)^-1` of
    /// the estimate, or [`OrbitParameterCovariance::Unbounded`].
    pub covariance: OrbitParameterCovariance,
    /// Post-fit residuals, one per observation.
    pub residuals: Vec<OrbitRtnResidual>,
    /// RMS of [`Self::residuals`] per axis and in 3D.
    pub residual_stats: OrbitResidualStats,
    /// Three-dimensional RMS residual of the initial guess, m.
    pub seed_rms_3d_m: f64,
    /// Gauss–Newton steps taken.
    pub iterations: usize,
    /// Condition number of the normal equations at the estimate, after their
    /// columns are scaled to unit diagonal.
    pub condition_number: f64,
}

impl OrbitRtnResidual {
    /// The observation epoch as a [`propagate_variational`] epoch from
    /// [`OrbitParameterFit::initial_state`].
    pub fn variational_epoch(&self) -> VariationalEpoch {
        VariationalEpoch {
            tdb_j2000_s: self.epoch_tdb_j2000_s,
            elapsed_tt_s: self.elapsed_tt_s,
        }
    }
}

impl OrbitParameterFit {
    /// Standard deviation of a parameter from the a-posteriori scaled
    /// covariance [`Self::covariance`] (`sqrt((s0^2 (H^T W H)^-1)_{ii})`), or
    /// `None` for an unknown name or an unbounded covariance.
    pub fn sigma(&self, name: &str) -> Option<f64> {
        let index = self.parameter_index(name)?;
        match &self.covariance {
            OrbitParameterCovariance::Estimated { matrix, .. } => {
                Some(matrix[(index, index)].sqrt())
            }
            OrbitParameterCovariance::Unbounded => None,
        }
    }

    /// Correlation coefficient of two parameters, or `None` for an unknown
    /// name or an unbounded covariance.
    pub fn correlation(&self, first: &str, second: &str) -> Option<f64> {
        let row = self.parameter_index(first)?;
        let column = self.parameter_index(second)?;
        match &self.covariance {
            OrbitParameterCovariance::Estimated { correlation, .. } => {
                Some(correlation[(row, column)])
            }
            OrbitParameterCovariance::Unbounded => None,
        }
    }

    /// The estimate of a force parameter by name.
    pub fn force_parameter(&self, name: &str) -> Option<&EstimatedForceParameter> {
        self.force_parameters
            .iter()
            .find(|parameter| parameter.name == name)
    }

    fn parameter_index(&self, name: &str) -> Option<usize> {
        self.parameter_names.iter().position(|entry| entry == name)
    }
}

/// Error returned by a force-parameter orbit fit.
#[derive(Debug, Clone, thiserror::Error)]
pub enum OrbitParameterFitError {
    /// Input, frame or propagation failure shared with the state-only fit.
    #[error(transparent)]
    Fit(#[from] OrbitFitError),
    /// A requested parameter is not estimable as named.
    #[error("estimated parameter {name:?} {reason}")]
    InvalidParameter {
        /// Requested name.
        name: String,
        /// Why it was refused.
        reason: &'static str,
    },
    /// A parameter's column of the design matrix is zero: the observations do
    /// not depend on it.
    #[error("satellite {satellite}: the observations do not depend on parameter {name:?}")]
    UnobservableParameter {
        /// Satellite fitted.
        satellite: GnssSatelliteId,
        /// Parameter name.
        name: String,
    },
    /// The normal equations are numerically singular: some combination of
    /// parameters has no effect on the observations within rounding.
    #[error(
        "satellite {satellite}: singular normal equations, condition number {condition_number:e}; weakest combination {weakest:?}"
    )]
    SingularNormalEquations {
        /// Satellite fitted.
        satellite: GnssSatelliteId,
        /// Condition number of the column-scaled normal equations,
        /// `f64::INFINITY` when a singular value is zero.
        condition_number: f64,
        /// The parameters of the weakest combination with their components
        /// in it, largest first.
        weakest: Vec<(String, f64)>,
    },
    /// The normal equations are regular but worse conditioned than
    /// [`OrbitParameterFitOptions::max_condition_number`].
    #[error(
        "satellite {satellite}: normal equations condition number {condition_number:e} exceeds {limit:e}; weakest combination {weakest:?}"
    )]
    IllConditionedNormalEquations {
        /// Satellite fitted.
        satellite: GnssSatelliteId,
        /// Condition number of the column-scaled normal equations.
        condition_number: f64,
        /// The accepted limit.
        limit: f64,
        /// The parameters of the weakest combination with their components
        /// in it, largest first.
        weakest: Vec<(String, f64)>,
    },
    /// A quantity of the fit is not finite, though every input is: the
    /// observations, weights or force models overflow binary64.
    #[error("satellite {satellite}: {quantity} not finite")]
    NumericalFailure {
        /// Satellite fitted.
        satellite: GnssSatelliteId,
        /// The quantity that overflowed.
        quantity: &'static str,
    },
    /// The iteration did not converge within
    /// [`OrbitParameterFitOptions::max_iterations`].
    #[error(
        "satellite {satellite}: fit did not converge in {iterations} iterations; the last step was {last_step_sigmas:e} formal standard deviations long"
    )]
    DidNotConverge {
        /// Satellite fitted.
        satellite: GnssSatelliteId,
        /// Iterations taken.
        iterations: usize,
        /// Length of the last step in formal standard deviations,
        /// `sqrt(dx^T N dx)`.
        last_step_sigmas: f64,
    },
}

/// Fit the initial state and selected force parameters of one satellite to
/// the positions of a parsed ECEF SP3 product.
///
/// Positions are rotated to GCRF with the provider's orientation at each
/// epoch; velocity records, where present, seed the initial velocity.
/// `initial_state`, when given, is the initial guess at the first epoch of
/// the satellite's arc (TDB); otherwise the guess comes from the first
/// observations. UT1 outside the table is refused; see
/// [`fit_sp3_ecef_orbit_parameters_with_validity`].
pub fn fit_sp3_ecef_orbit_parameters(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
) -> Result<OrbitParameterFit, OrbitParameterFitError> {
    fit_sp3_ecef_orbit_parameters_with_validity(
        product,
        satellite,
        orientation_provider,
        initial_state,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_sp3_ecef_orbit_parameters`] under an explicit UT1 [`ValidityMode`]:
/// [`ValidityMode::Strict`] refuses an epoch outside the UT1 table;
/// [`ValidityMode::Permissive`] fits with the long-term UT1 and reports the
/// first departure in [`Validated::degraded`].
pub fn fit_sp3_ecef_orbit_parameters_with_validity(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitParameterFit>, OrbitParameterFitError> {
    fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
        product,
        satellite,
        orientation_provider,
        initial_state,
        options,
        mode,
    )
    .map(|validated| Validated {
        value: validated.value.fit,
        degraded: validated.degraded,
    })
}

/// [`fit_sp3_ecef_orbit_parameters`] returning [`FormalOrbitParameterFit`],
/// which exposes the unscaled physical formal covariance `(H^T W H)^-1`
/// alongside the a-posteriori scaled [`OrbitParameterFit::covariance`]
/// (including when an arc has zero residual degrees of freedom).
pub fn fit_sp3_ecef_orbit_parameters_with_formal_covariance(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
) -> Result<FormalOrbitParameterFit, OrbitParameterFitError> {
    fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
        product,
        satellite,
        orientation_provider,
        initial_state,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_sp3_ecef_orbit_parameters_with_formal_covariance`] under an explicit
/// UT1 [`ValidityMode`].
pub fn fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
    product: &Sp3,
    satellite: GnssSatelliteId,
    orientation_provider: &dyn EarthOrientationProvider,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
    mode: ValidityMode,
) -> Result<Validated<FormalOrbitParameterFit>, OrbitParameterFitError> {
    check_provider_validity(mode, Ut1ProviderRole::Orientation, orientation_provider)?;
    let gate = Ut1Gate::new(mode);
    let fit = with_ut1_record(options, &gate, |options| {
        validate_options(options)?;
        let position_samples = product.precise_ephemeris_samples();
        let state_samples = product.precise_ephemeris_state_samples();
        let observations = collect_provider_sp3_observations(
            &position_samples,
            &state_samples,
            satellite,
            orientation_provider,
            &gate,
            matches!(options.estimator, OrbitParameterEstimator::NormalizedQr(_))
                .then_some(product.header.time_system),
        )?;
        let observations: Vec<ArcObservation> =
            observations.iter().map(ArcObservation::from).collect();
        fit_arc_detailed(satellite, &observations, initial_state, options)
    })?;
    gate.finish(fit)
        .map_err(|error| OrbitParameterFitError::Fit(fit_frame_error(error)))
}

/// Fit the initial state and selected force parameters of one satellite to
/// positions already in GCRF. `satellite` labels the result and its errors.
///
/// The samples need not be sorted; their epochs must differ. `initial_state`,
/// when given, is the initial guess at the earliest epoch (TDB).
pub fn fit_inertial_orbit_parameters(
    samples: &[InertialPositionSample],
    satellite: GnssSatelliteId,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
) -> Result<OrbitParameterFit, OrbitParameterFitError> {
    fit_inertial_orbit_parameters_with_validity(
        samples,
        satellite,
        initial_state,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_inertial_orbit_parameters`] under an explicit UT1 [`ValidityMode`].
/// The observations do not read UT1; a body-fixed frame provider of the
/// force models may, and its mode must match.
pub fn fit_inertial_orbit_parameters_with_validity(
    samples: &[InertialPositionSample],
    satellite: GnssSatelliteId,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
    mode: ValidityMode,
) -> Result<Validated<OrbitParameterFit>, OrbitParameterFitError> {
    fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
        samples,
        satellite,
        initial_state,
        options,
        mode,
    )
    .map(|validated| Validated {
        value: validated.value.fit,
        degraded: validated.degraded,
    })
}

/// [`fit_inertial_orbit_parameters`] returning [`FormalOrbitParameterFit`],
/// which exposes the unscaled physical formal covariance `(H^T W H)^-1`
/// alongside the a-posteriori scaled [`OrbitParameterFit::covariance`]
/// (including when an arc has zero residual degrees of freedom).
pub fn fit_inertial_orbit_parameters_with_formal_covariance(
    samples: &[InertialPositionSample],
    satellite: GnssSatelliteId,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
) -> Result<FormalOrbitParameterFit, OrbitParameterFitError> {
    fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
        samples,
        satellite,
        initial_state,
        options,
        ValidityMode::Strict,
    )
    .map(|validated| validated.value)
}

/// [`fit_inertial_orbit_parameters_with_formal_covariance`] under an explicit
/// UT1 [`ValidityMode`].
pub fn fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
    samples: &[InertialPositionSample],
    satellite: GnssSatelliteId,
    initial_state: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
    mode: ValidityMode,
) -> Result<Validated<FormalOrbitParameterFit>, OrbitParameterFitError> {
    let gate = Ut1Gate::new(mode);
    let fit = with_ut1_record(options, &gate, |options| {
        validate_options(options)?;
        let observations = collect_inertial_observations(
            samples,
            satellite,
            matches!(options.estimator, OrbitParameterEstimator::NormalizedQr(_)),
        )?;
        fit_arc_detailed(satellite, &observations, initial_state, options)
    })?;
    gate.finish(fit)
        .map_err(|error| OrbitParameterFitError::Fit(fit_frame_error(error)))
}

/// Run a fit with its own UT1 departure record on the propagation context,
/// then pass that departure through the fit's policy and back to the caller's
/// context, as the state-only fit does.
fn with_ut1_record<T>(
    options: &OrbitParameterFitOptions,
    gate: &Ut1Gate,
    fit: impl FnOnce(&OrbitParameterFitOptions) -> Result<T, OrbitParameterFitError>,
) -> Result<T, OrbitParameterFitError> {
    if let Some(provider) = options.propagation_context.body_fixed_frame_provider() {
        check_provider_validity(gate.mode(), Ut1ProviderRole::Propagation, provider)?;
    }
    let run_options = OrbitParameterFitOptions {
        propagation_context: options.propagation_context.with_fresh_departure_record(),
        ..options.clone()
    };
    let result = fit(&run_options);
    let departure = run_options.propagation_context.ut1_departure();
    options.propagation_context.merge_departure(departure);
    let value = result?;
    gate.note(departure)
        .map_err(|error| OrbitParameterFitError::Fit(fit_frame_error(error)))?;
    Ok(value)
}

fn validate_options(options: &OrbitParameterFitOptions) -> Result<(), OrbitFitError> {
    let invalid = |field: &'static str, reason: &'static str| {
        Err(OrbitFitError::InvalidOption { field, reason })
    };
    if !(options.observation_sigma_m.is_finite() && options.observation_sigma_m > 0.0) {
        return invalid("observation_sigma_m", "not finite and positive");
    }
    if options.max_iterations == 0 {
        return invalid("max_iterations", "not positive");
    }
    if !(options.convergence_threshold.is_finite() && options.convergence_threshold > 0.0) {
        return invalid("convergence_threshold", "not finite and positive");
    }
    if matches!(options.estimator, OrbitParameterEstimator::ColumnScaled)
        && (options.max_condition_number.is_nan() || options.max_condition_number <= 1.0)
    {
        return invalid("max_condition_number", "not greater than 1");
    }
    if options.min_ledger_samples == 0 {
        return invalid("min_ledger_samples", "not positive");
    }
    let defaults = [
        OrbitParameterFitOptions::default().integrator_options,
        IntegratorOptions::default(),
    ];
    if let Some(field) = stated_unread_field(
        options.effective_integration_method(),
        options.integrator_options,
        &defaults,
    ) {
        return invalid(field.name, field.reason);
    }
    if let OrbitParameterEstimator::NormalizedQr(configuration) = &options.estimator {
        if let Some(tolerance) = configuration.position_tolerance_m.filter(|_| {
            options.effective_integration_method() == IntegrationMethod::DormandPrince853
        }) {
            if !(tolerance.is_finite() && tolerance > 0.0) {
                return invalid("estimator.position_tolerance_m", "not finite and positive");
            }
            let abs_tol = options.integrator_options.abs_tol;
            if defaults.iter().all(|default| abs_tol != default.abs_tol) {
                return invalid(
                    "abs_tol",
                    "stated together with estimator.position_tolerance_m, which replaces it",
                );
            }
        }
    }
    Ok(())
}

/// One observation of the arc, in GCRF.
#[derive(Debug, Clone, Copy)]
struct ArcObservation {
    epoch_tdb_s: f64,
    epoch_tt_s: f64,
    position_km: Vector3<f64>,
    velocity_km_s: Option<Vector3<f64>>,
    si_observation: Option<(Offset, [f64; 3])>,
}

impl ArcObservation {
    /// This epoch as a propagation epoch from `from`.
    fn propagation_epoch(&self, from: &ArcObservation) -> VariationalEpoch {
        VariationalEpoch {
            tdb_j2000_s: self.epoch_tdb_s,
            elapsed_tt_s: match (self.si_observation, from.si_observation) {
                (Some((to, _)), Some((from, _))) => to.minus(from).as_seconds(),
                _ => self.epoch_tt_s - from.epoch_tt_s,
            },
        }
    }
}

impl From<&OrbitObservation> for ArcObservation {
    fn from(observation: &OrbitObservation) -> Self {
        Self {
            epoch_tdb_s: observation.epoch_tdb_j2000_s,
            epoch_tt_s: observation.epoch_tt_j2000_s,
            position_km: Vector3::from(observation.observed_gcrs_km),
            velocity_km_s: observation.observed_gcrs_velocity_km_s.map(Vector3::from),
            si_observation: observation.si_observation,
        }
    }
}

fn collect_inertial_observations(
    samples: &[InertialPositionSample],
    satellite: GnssSatelliteId,
    cartesian_si: bool,
) -> Result<Vec<ArcObservation>, OrbitFitError> {
    let mut observations = Vec::with_capacity(samples.len());
    for sample in samples {
        if !sample.position_gcrf_m.iter().all(|value| value.is_finite()) {
            return Err(OrbitFitError::InvalidObservation {
                satellite,
                reason: "position components must be finite",
            });
        }
        let label = instant_j2000_seconds(sample.epoch, satellite)?;
        let epoch = observation_epoch(sample.epoch, label, None, cartesian_si, None, satellite)?;
        let si_observation = epoch.split_tt.map(|tt| (tt, sample.position_gcrf_m));
        observations.push(ArcObservation {
            epoch_tdb_s: epoch.tdb,
            epoch_tt_s: epoch.tt,
            position_km: Vector3::from(sample.position_gcrf_m) / M_PER_KM,
            velocity_km_s: None,
            si_observation,
        });
    }
    let order = |a: &ArcObservation, b: &ArcObservation| match (a.si_observation, b.si_observation)
    {
        (Some((a, _)), Some((b, _))) => a.cmp(&b),
        _ => a.epoch_tt_s.total_cmp(&b.epoch_tt_s),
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
    Ok(observations)
}

/// The fixed parts of one fit: observations, force model and selection.
struct ArcProblem<'a> {
    satellite: GnssSatelliteId,
    observations: &'a [ArcObservation],
    /// The observation epochs as propagation epochs from the first one.
    epochs: Vec<VariationalEpoch>,
    force: Box<dyn ForceModel>,
    /// Values of every listed force parameter; the selected ones are replaced
    /// by the estimate.
    held_values: Vec<f64>,
    /// Indices of the estimated parameters in `held_values`.
    selected: Vec<usize>,
    /// [`STATE_PARAMETER_NAMES`] and the selected names.
    names: Vec<String>,
    options: &'a OrbitParameterFitOptions,
}

struct NormalizedBatch {
    fit: BatchFit,
    parameter_units: Vec<f64>,
    solver_order: Vec<usize>,
}

/// The residuals and design matrix at one estimate, unweighted: every
/// component carries the same weight. The a-priori sigma sets only the
/// formal length of a step ([`ArcProblem::step_sigmas`]) and the variance
/// factor; the residuals, the design matrix, the step and the covariance do
/// not depend on it.
struct Linearization {
    /// `observed - computed`, km, three components per observation.
    residual_km: Vec<f64>,
    /// `d computed / d parameters`, one row per residual component.
    design: DMatrix<f64>,
    /// Sum of squared residuals, km^2.
    sum_squares_km2: f64,
    /// Propagated states at the observations.
    states: Vec<CartesianState>,
}

/// The least-squares solution of one linearization.
struct NormalSolution {
    /// Gauss-Newton step.
    step: Vec<f64>,
    /// `|H step|`, km: the step's length in formal standard deviations times
    /// the a-priori sigma.
    step_km: f64,
    /// `V diag(1/s^2) V^T`: `(H^T H)^-1` with its rows and columns scaled by
    /// the column norms of `H`.
    scaled_cofactor: DMatrix<f64>,
    /// The column norms of `H`.
    norms: Vec<ColumnNorm>,
    /// Condition number of the column-scaled normal equations.
    condition_number: f64,
}

#[cfg(test)]
fn fit_arc(
    satellite: GnssSatelliteId,
    observations: &[ArcObservation],
    initial_seed: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
) -> Result<OrbitParameterFit, OrbitParameterFitError> {
    fit_arc_detailed(satellite, observations, initial_seed, options).map(|detailed| detailed.fit)
}

/// The options normalized QR fits the state with: its own defaults in place of
/// those of [`OrbitFitOptions`]. A stated field that the method does not read is
/// refused, by comparison with the defaults of [`OrbitFitOptions`].
pub(super) fn state_only_options(
    options: &OrbitFitOptions,
) -> Result<OrbitFitOptions, PropagationError> {
    let mut options = options.clone();
    let legacy = IntegratorOptions::default();
    let qr = OrbitParameterFitOptions::default().integrator_options;
    if options.integrator_options.method.is_none() {
        options.integrator_options.method = Some(IntegrationMethod::Automatic);
    }
    let method = checked_integration_method(options.integrator, &options.integrator_options)?;
    if options.integrator_options.abs_tol == legacy.abs_tol {
        options.integrator_options.abs_tol = qr.abs_tol;
    }
    if options.integrator_options.min_step == legacy.min_step {
        options.integrator_options.min_step = qr.min_step;
    }
    if options.integrator_options.max_step == legacy.max_step {
        options.integrator_options.max_step = qr.max_step;
    }
    options.integrator_options = without_unread_fields(method, options.integrator_options);
    Ok(options)
}

/// The force-parameter fit settings of a state-only fit, from options
/// [`state_only_options`] returned.
fn state_only_settings(
    options: &OrbitFitOptions,
) -> (OrbitParameterFitOptions, NormalizedQrOptions) {
    let settings = OrbitParameterFitOptions {
        force_model: options.force_model,
        drag: options.drag,
        space_weather: options.space_weather.clone(),
        integrator: options.integrator,
        integrator_options: options.integrator_options,
        propagation_context: options.propagation_context.clone(),
        min_ledger_samples: options.min_ledger_samples,
        ..OrbitParameterFitOptions::default()
    };
    let defaults = NormalizedQrOptions::default();
    let configuration = NormalizedQrOptions {
        max_evaluations: defaults
            .max_evaluations
            .min(options.solver_options.max_nfev),
        ..defaults
    };
    (settings, configuration)
}

/// Refuse options [`state_only_options`] returned that [`fit_state_only`]
/// cannot fit any arc with.
pub(super) fn check_state_only(options: &OrbitFitOptions) -> Result<(), OrbitFitOptionsError> {
    let (settings, configuration) = state_only_settings(options);
    let integrator_options = &settings.integrator_options;
    if settings.effective_integration_method() == IntegrationMethod::DormandPrince853 {
        crate::astro::propagator::api::validate_dp853_options(integrator_options)
            .map_err(OrbitFitOptionsError::Propagation)?;
    }
    let force = build_force(&settings).map_err(OrbitFitOptionsError::Propagation)?;
    let batch = batch_options(&settings, &configuration);
    batch
        .validate()
        .map_err(OrbitFitOptionsError::Propagation)?;
    super::check_propagation(
        force.as_ref(),
        integrator_options,
        &settings.propagation_context,
    )?;
    let limit = batch.evaluation_limit();
    if limit < 2 {
        return Err(OrbitFitOptionsError::DidNotConverge {
            iterations: limit.saturating_sub(1),
        });
    }
    Ok(())
}

/// Fit the initial state alone, with options [`state_only_options`] returned
/// and [`check_state_only`] accepted.
pub(super) fn fit_state_only(
    satellite: GnssSatelliteId,
    observations: &[OrbitObservation],
    seed: CartesianState,
    options: &OrbitFitOptions,
) -> Result<FitWork, OrbitFitError> {
    let (settings, configuration) = state_only_settings(options);
    let arc: Vec<_> = observations.iter().map(ArcObservation::from).collect();
    let problem = ArcProblem::new(satellite, &arc, &settings).map_err(|error| match error {
        OrbitParameterFitError::Fit(error) => error,
        _ => unreachable!("no force parameters selected"),
    })?;
    let mut optimum = None;
    let batch = problem
        .normalized_batch(
            &super::state_to_vector(seed),
            &configuration,
            |residuals, _, jacobian, drivers| {
                // Unit observation weights leave only the Cartesian driver scales.
                let scales = std::array::from_fn(|i| drivers[i].scale);
                let physical = super::physical_jacobian(jacobian, &scales);
                let cost_km2 = 0.5
                    * residuals
                        .iter()
                        .map(|r| crate::astro::math::powi(r / M_PER_KM, 2))
                        .sum::<f64>();
                optimum = Some((physical, cost_km2));
            },
        )
        .map_err(|error| match error {
            BatchError::Propagation(source) => problem.propagation_error(source),
            BatchError::RankDeficient => OrbitFitError::SingularGeometry {
                satellite,
                geometry_quality: super::singular_geometry_quality(arc.len(), options),
            },
            BatchError::DidNotConverge { iterations } => OrbitFitError::DidNotConverge {
                satellite,
                iterations,
            },
        })?;
    let (physical, cost_km2) = optimum.expect("converged batch has a final design");
    let geometry_quality = super::classify_fit_geometry(&physical, options, |jacobian| {
        super::least_squares::normal_covariance(jacobian, 1.0)
    });
    if geometry_quality.rank < STATE_PARAMETER_COUNT {
        return Err(OrbitFitError::SingularGeometry {
            satellite,
            geometry_quality,
        });
    }
    let fit = problem.finish_normalized_qr(batch).fit;
    let covariance = match fit.covariance {
        OrbitParameterCovariance::Estimated { matrix, .. } => {
            super::OrbitFitCovariance::Estimated {
                matrix: Box::new(super::matrix6(&matrix)),
            }
        }
        // A normalized normal-matrix diagonal can fall below the formal
        // covariance threshold even when the physical design has full rank.
        OrbitParameterCovariance::Unbounded => {
            super::fit_covariance(satellite, &physical, cost_km2)?
        }
    };
    let residuals = observations
        .iter()
        .zip(fit.residuals)
        .map(|(observation, residual)| super::RtnResidual {
            normalized_qr: true,
            satellite,
            time_scale: observation.time_scale,
            epoch_j2000_s: observation.label_j2000_s,
            radial_m: residual.radial_m,
            along_m: residual.along_m,
            cross_m: residual.cross_m,
        })
        .collect();
    Ok(FitWork {
        solution: super::OrbitFitSolution {
            satellite,
            initial_state: fit.initial_state,
            covariance,
            geometry_quality,
            seed_rms_3d_m: fit.seed_rms_3d_m,
            fit_rms_3d_m: fit.residual_stats.rms_3d_m,
            iterations: fit.iterations,
        },
        residuals,
    })
}

fn fit_arc_detailed(
    satellite: GnssSatelliteId,
    observations: &[ArcObservation],
    initial_seed: Option<CartesianState>,
    options: &OrbitParameterFitOptions,
) -> Result<FormalOrbitParameterFit, OrbitParameterFitError> {
    let problem = ArcProblem::new(satellite, observations, options)?;
    let mut estimate = problem.seed(initial_seed)?;
    if let OrbitParameterEstimator::NormalizedQr(configuration) = &options.estimator {
        return problem.fit_normalized_qr(&estimate, configuration);
    }
    estimate.extend(
        problem
            .selected
            .iter()
            .map(|&index| problem.held_values[index]),
    );

    let mut current = problem.linearize(&estimate)?;
    let seed_rms_3d_m = rms_3d_m(&current.residual_km);
    let mut iterations = 0;
    let mut last_step_sigmas = f64::INFINITY;
    while iterations < options.max_iterations {
        let solution = problem.solve(&current)?;
        iterations += 1;
        let full_step_km = solution.step_km;
        let step_sigmas = problem.step_sigmas(full_step_km);
        // The predicted decrease, `dx^T N dx`, is `step_sigmas^2` formal
        // variances and `full_step_km^2` km^2 of the sum.
        let resolvable = step_sigmas * step_sigmas > LINE_SEARCH_MIN_DECREASE
            && full_step_km * full_step_km
                > LINE_SEARCH_RELATIVE_DECREASE * current.sum_squares_km2;
        let mut scale = 1.0;
        let mut halvings = 0;
        let (candidate_estimate, candidate) = loop {
            let candidate_estimate: Vec<f64> = estimate
                .iter()
                .zip(&solution.step)
                .map(|(value, step)| value + scale * step)
                .collect();
            let candidate = problem.linearize(&candidate_estimate)?;
            if !resolvable
                || candidate.sum_squares_km2 < current.sum_squares_km2
                || halvings >= MAX_STEP_HALVINGS
            {
                break (candidate_estimate, candidate);
            }
            scale *= 0.5;
            halvings += 1;
        };
        estimate = candidate_estimate;
        current = candidate;
        last_step_sigmas = step_sigmas;
        if halvings == 0 && step_sigmas <= options.convergence_threshold {
            return problem.finish(estimate, current, iterations, seed_rms_3d_m);
        }
    }
    Err(OrbitParameterFitError::DidNotConverge {
        satellite,
        iterations,
        last_step_sigmas,
    })
}

fn rms_3d_m(residual_km: &[f64]) -> f64 {
    let sum: f64 = residual_km.iter().map(|value| value * value).sum();
    let observations = (residual_km.len() / 3) as f64;
    (sum / observations).sqrt() * M_PER_KM
}

impl<'a> ArcProblem<'a> {
    fn new(
        satellite: GnssSatelliteId,
        observations: &'a [ArcObservation],
        options: &'a OrbitParameterFitOptions,
    ) -> Result<Self, OrbitParameterFitError> {
        if matches!(options.estimator, OrbitParameterEstimator::NormalizedQr(_))
            && observations
                .windows(2)
                .any(|pair| pair[0].epoch_tdb_s > pair[1].epoch_tdb_s)
        {
            return Err(OrbitFitError::NonMonotonicEpochs { satellite }.into());
        }
        let force = build_force(options)
            .map_err(|source| OrbitFitError::Propagation { satellite, source })?;
        let listed = force.parameters();
        let selected = select_parameters(&listed, &options.estimated_parameters)?;
        let names = STATE_PARAMETER_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .chain(selected.iter().map(|&index| listed[index].name.clone()))
            .collect();
        let first = &observations[0];
        Ok(Self {
            satellite,
            observations,
            epochs: observations
                .iter()
                .map(|observation| observation.propagation_epoch(first))
                .collect(),
            force,
            held_values: listed.iter().map(|parameter| parameter.value).collect(),
            selected,
            names,
            options,
        })
    }

    fn normalized_batch(
        &self,
        seed: &[f64],
        configuration: &NormalizedQrOptions,
        observe_optimum: impl FnOnce(&[f64], f64, &DMatrix<f64>, &[ParameterDriver]),
    ) -> Result<NormalizedBatch, BatchError> {
        let options = self.options;
        let integration = batch_options(options, configuration);
        let observations: Vec<_> = self
            .observations
            .iter()
            .map(|sample| {
                let (tt, position_m) = sample.si_observation.expect("SI observation");
                PositionMeasurement {
                    tt,
                    position_m,
                    sigma_m: [options.observation_sigma_m; 3],
                    base_weight: [1.0; 3],
                }
            })
            .collect();
        let mut units = Vec::with_capacity(self.held_values.len());
        self.force
            .append_si_parameter_units(&mut ParameterUnits::new(&mut units));
        let mut physical: Vec<_> = self
            .held_values
            .iter()
            .zip(&units)
            .map(|(value, unit)| value * unit)
            .collect();
        let mut partials = vec![[0.0; 3]; physical.len()];
        let names = &self.names[6..];
        let mut solver_order: Vec<_> = (0..self.selected.len()).collect();
        solver_order.sort_by_cached_key(|&i| driver_sort_key(&names[i]));
        let ordered_selection: Vec<_> = solver_order.iter().map(|&i| self.selected[i]).collect();
        let drivers: Vec<_> = solver_order
            .iter()
            .zip(&ordered_selection)
            .map(|(&i, &index)| {
                let value = physical[index];
                let name = &names[i];
                let scale = configuration
                    .force_parameter_scales
                    .get(name)
                    .copied()
                    .unwrap_or_else(|| default_driver_scale(name));
                ParameterDriver {
                    initial_value: value,
                    reference_value: value,
                    scale,
                    minimum: f64::NEG_INFINITY,
                    maximum: f64::INFINITY,
                }
            })
            .collect();
        let seed = std::array::from_fn(|i| seed[i] * M_PER_KM);
        let mut occultors = Vec::new();
        self.force
            .append_eclipse_detectors(&mut EclipseDetectors::new(&mut occultors));
        let endpoints =
            |index: usize| (observations[index].tt, self.observations[index].epoch_tdb_s);
        let (first_tt, first_tdb) = endpoints(0);
        let (last_tt, last_tdb) = endpoints(observations.len() - 1);
        let context = options
            .propagation_context
            .for_orbit_arc([(first_tdb, first_tt), (last_tdb, last_tt)]);
        let buffer = context.for_outside_orbit_arc();
        let eclipses = super::orekit::Eclipses {
            occultors: &occultors,
            context: &context,
            limit_to_arc: false,
        };
        let fit = fit_positions(
            &observations,
            seed,
            &drivers,
            &integration,
            |epoch, state, selected, out| {
                for (&index, &value) in ordered_selection.iter().zip(selected) {
                    physical[index] = value;
                }
                let in_arc = (first_tt..=last_tt).contains(&epoch);
                let mut evaluation = if in_arc {
                    let tdb = match observations.binary_search_by_key(&epoch, |sample| sample.tt) {
                        Ok(index) => self.observations[index].epoch_tdb_s,
                        Err(_) => crate::astro::time::tdb_from_tt_j2000_seconds(epoch.as_seconds())
                            .clamp(first_tdb, last_tdb),
                    };
                    Evaluation::at_epoch(epoch, tdb, state, &context)
                } else {
                    Evaluation::new(epoch, state, &buffer)
                };
                let result = self
                    .force
                    .accumulate_si(&mut evaluation, &physical, &mut partials);
                if !in_arc {
                    buffer.check_orbit_probe()?;
                }
                result?;
                for (output, &index) in out.iter_mut().zip(&ordered_selection) {
                    *output = partials[index];
                }
                Ok(evaluation.finish())
            },
            eclipses,
            observe_optimum,
        )?;
        Ok(NormalizedBatch {
            fit,
            parameter_units: units,
            solver_order,
        })
    }

    fn fit_normalized_qr(
        &self,
        seed: &[f64],
        configuration: &NormalizedQrOptions,
    ) -> Result<FormalOrbitParameterFit, OrbitParameterFitError> {
        let batch = self
            .normalized_batch(seed, configuration, |_, _, _, _| {})
            .map_err(|error| self.propagation_error(error.into_propagation_error()))?;
        Ok(self.finish_normalized_qr(batch))
    }

    fn finish_normalized_qr(&self, batch: NormalizedBatch) -> FormalOrbitParameterFit {
        let NormalizedBatch {
            fit,
            parameter_units,
            solver_order,
        } = batch;
        let mut output_indices: Vec<_> = (0..self.names.len()).collect();
        for (solver_index, &output_index) in solver_order.iter().enumerate() {
            output_indices[6 + output_index] = 6 + solver_index;
        }
        let options = self.options;

        let force_parameters = self
            .selected
            .iter()
            .zip(&output_indices[6..])
            .zip(&self.names[6..])
            .map(|((&index, &solver_index), name)| EstimatedForceParameter {
                name: name.clone(),
                initial_value: self.held_values[index],
                value: fit.force_parameters[solver_index - 6] / parameter_units[index],
            })
            .collect();
        let units: Vec<_> = [M_PER_KM; 6]
            .into_iter()
            .chain(self.selected.iter().map(|&index| parameter_units[index]))
            .collect();
        let degrees_of_freedom = 3 * self.observations.len() - units.len();
        let formal_covariance = fit.covariance.and_then(|(raw_cov, raw_corr)| {
            let in_solver_order = |matrix: &DMatrix<f64>, row: usize, column: usize| {
                matrix[(output_indices[row], output_indices[column])]
            };
            let matrix = DMatrix::from_fn(units.len(), units.len(), |row, column| {
                let value = raw_cov[(output_indices[row], output_indices[column])];
                let si = value.to_f64();
                let denominator = units[row] * units[column];
                if si.is_finite()
                    && (si != 0.0 || value.is_zero())
                    && denominator.is_finite()
                    && denominator > 0.0
                {
                    si / denominator
                } else {
                    value
                        .div(
                            ScaledF64::from_f64(units[row]).mul(ScaledF64::from_f64(units[column])),
                        )
                        .to_f64()
                }
            });
            let correlation = DMatrix::from_fn(units.len(), units.len(), |row, column| {
                in_solver_order(&raw_corr, row, column)
            });
            let variance_factor = fit.variance_factor.filter(|value| value.is_finite());
            matrix
                .iter()
                .chain(correlation.iter())
                .all(|value| value.is_finite())
                .then_some(FormalOrbitParameterCovariance {
                    matrix,
                    correlation,
                    variance_factor,
                    degrees_of_freedom,
                })
        });
        let covariance = match &formal_covariance {
            Some(formal) => match formal.variance_factor {
                Some(variance_factor) => {
                    let matrix = formal.matrix.map(|c| variance_factor * c);
                    if matrix.iter().all(|value| value.is_finite()) {
                        OrbitParameterCovariance::Estimated {
                            matrix,
                            correlation: formal.correlation.clone(),
                            variance_factor,
                            degrees_of_freedom: formal.degrees_of_freedom,
                        }
                    } else {
                        OrbitParameterCovariance::Unbounded
                    }
                }
                None => OrbitParameterCovariance::Unbounded,
            },
            None => OrbitParameterCovariance::Unbounded,
        };
        let [x, y, z, vx, vy, vz] = fit.initial_state.map(|value| value / M_PER_KM);
        let initial_state =
            CartesianState::new(self.observations[0].epoch_tdb_s, [x, y, z], [vx, vy, vz]);
        let residuals: Vec<_> = self
            .observations
            .iter()
            .zip(fit.rtn_residuals_m)
            .map(|(sample, [radial_m, along_m, cross_m])| OrbitRtnResidual {
                epoch_tdb_j2000_s: sample.epoch_tdb_s,
                elapsed_tt_s: sample.propagation_epoch(&self.observations[0]).elapsed_tt_s,
                radial_m,
                along_m,
                cross_m,
            })
            .collect();
        let residual_stats = residual_statistics(&residuals, options.min_ledger_samples);
        FormalOrbitParameterFit {
            fit: OrbitParameterFit {
                satellite: self.satellite,
                initial_state,
                force_parameters,
                parameter_names: self.names.clone(),
                covariance,
                residuals,
                residual_stats,
                seed_rms_3d_m: fit.seed_rms_3d_m,
                iterations: fit.evaluations - 1,
                condition_number: fit.condition_number,
            },
            formal_covariance,
            evaluations: Some(fit.evaluations),
        }
    }

    /// `|H dx| / sigma`: the length of a step in formal standard deviations,
    /// `sqrt(dx^T N dx)`, from its length `|H dx|` in km.
    ///
    /// The sigma stays in metres: in km a sigma below about 2.5e-321 m is
    /// zero. `|H dx|` is at most the residual norm, whose square is finite,
    /// so its metres do not overflow. The ratio and its square overflow or
    /// underflow only where the exact value lies beyond every threshold it
    /// is compared with, so each comparison has the outcome of the exact
    /// one, to the rounding of the ratio.
    fn step_sigmas(&self, step_km: f64) -> f64 {
        step_km * M_PER_KM / self.options.observation_sigma_m
    }

    fn fit_error(&self, reason: &'static str) -> OrbitParameterFitError {
        OrbitParameterFitError::Fit(OrbitFitError::InvalidObservation {
            satellite: self.satellite,
            reason,
        })
    }

    fn numerical_failure(&self, quantity: &'static str) -> OrbitParameterFitError {
        OrbitParameterFitError::NumericalFailure {
            satellite: self.satellite,
            quantity,
        }
    }

    fn propagation_error(&self, source: PropagationError) -> OrbitFitError {
        OrbitFitError::Propagation {
            satellite: self.satellite,
            source,
        }
    }

    /// The initial state guess, `[r, v]` at the first observation.
    fn seed(
        &self,
        initial_seed: Option<CartesianState>,
    ) -> Result<Vec<f64>, OrbitParameterFitError> {
        let first = &self.observations[0];
        let state = match initial_seed {
            Some(seed) => {
                if seed.epoch_tdb_seconds != first.epoch_tdb_s {
                    return Err(OrbitFitError::InvalidEpoch {
                        satellite: self.satellite,
                        reason: "initial-state seed epoch must match the first sample".to_string(),
                    }
                    .into());
                }
                [seed.position_km, seed.velocity_km_s]
            }
            None => self.seed_from_observations()?,
        };
        let values: Vec<f64> = state[0].iter().chain(state[1].iter()).copied().collect();
        if values.iter().all(|value| value.is_finite()) {
            Ok(values)
        } else {
            Err(self.fit_error("initial-state seed components must be finite"))
        }
    }

    /// A velocity record, else Herrick-Gibbs on the first three positions
    /// propagated back to the first epoch, else the first difference.
    fn seed_from_observations(&self) -> Result<[Vector3<f64>; 2], OrbitParameterFitError> {
        let first = &self.observations[0];
        if let Some(velocity) = first.velocity_km_s {
            return Ok([first.position_km, velocity]);
        }
        if let [o1, o2, o3, ..] = self.observations {
            let day = |observation: &ArcObservation| observation.epoch_tt_s / SECONDS_PER_DAY;
            let r = |observation: &ArcObservation| {
                [
                    observation.position_km.x,
                    observation.position_km.y,
                    observation.position_km.z,
                ]
            };
            if let Ok(v2) =
                iod::trust_region_seed_velocity(&r(o1), &r(o2), &r(o3), day(o1), day(o2), day(o3))
            {
                let middle = CartesianState::new(o2.epoch_tdb_s, r(o2), v2);
                let equations = VariationalEquations {
                    force: self.force.as_ref(),
                    parameters: &self.held_values,
                    sensitivity_parameters: &[],
                };
                let effective_options = self.options.effective_integrator_options();
                let last = &self.observations[self.observations.len() - 1];
                let seed_context = o2
                    .si_observation
                    .zip(o1.si_observation)
                    .zip(last.si_observation)
                    .map(|(((middle_tt, _), (first_tt, _)), (last_tt, _))| {
                        self.options.propagation_context.for_orbit_seed(
                            [(o2.epoch_tdb_s, middle_tt), (o1.epoch_tdb_s, first_tt)],
                            (last.epoch_tdb_s, last_tt),
                        )
                    });
                if let Ok(states) = propagate_trajectory(
                    middle,
                    &[o1.propagation_epoch(o2)],
                    &equations,
                    self.options.integrator,
                    &effective_options,
                    seed_context
                        .as_ref()
                        .unwrap_or(&self.options.propagation_context),
                ) {
                    return Ok([first.position_km, states[0].velocity_km_s]);
                }
            }
        }
        let second = &self.observations[1];
        let dt = second.epoch_tt_s - first.epoch_tt_s;
        if !(dt.is_finite() && dt > 0.0) {
            return Err(OrbitFitError::NonMonotonicEpochs {
                satellite: self.satellite,
            }
            .into());
        }
        Ok([
            first.position_km,
            (second.position_km - first.position_km) / dt,
        ])
    }

    fn linearize(&self, estimate: &[f64]) -> Result<Linearization, OrbitParameterFitError> {
        if !estimate.iter().all(|value| value.is_finite()) {
            return Err(self.numerical_failure("estimate"));
        }
        let initial = CartesianState::new(
            self.observations[0].epoch_tdb_s,
            [estimate[0], estimate[1], estimate[2]],
            [estimate[3], estimate[4], estimate[5]],
        );
        let mut values = self.held_values.clone();
        for (offset, &index) in self.selected.iter().enumerate() {
            values[index] = estimate[STATE_PARAMETER_COUNT + offset];
        }
        let equations = VariationalEquations {
            force: self.force.as_ref(),
            parameters: &values,
            sensitivity_parameters: &self.selected,
        };
        let effective_options = self.options.effective_integrator_options();
        let propagated = propagate_variational(
            initial,
            &self.epochs,
            &equations,
            self.options.integrator,
            &effective_options,
            &self.options.propagation_context,
        )
        .map_err(|source| self.propagation_error(source))?;

        let rows = 3 * self.observations.len();
        let columns = self.names.len();
        let mut residual = Vec::with_capacity(rows);
        let mut design = DMatrix::zeros(rows, columns);
        for (index, (state, observation)) in propagated.iter().zip(self.observations).enumerate() {
            let VariationalState {
                state,
                state_transition,
                sensitivity,
            } = state;
            for axis in 0..3 {
                let row = 3 * index + axis;
                residual.push(observation.position_km[axis] - state.position_km[axis]);
                for column in 0..STATE_PARAMETER_COUNT {
                    design[(row, column)] = state_transition[(axis, column)];
                }
                for column in 0..sensitivity.ncols() {
                    design[(row, STATE_PARAMETER_COUNT + column)] = sensitivity[(axis, column)];
                }
            }
        }
        let sum_squares_km2: f64 = residual.iter().map(|value| value * value).sum();
        if !sum_squares_km2.is_finite() {
            return Err(self.numerical_failure("sum of squared residuals"));
        }
        Ok(Linearization {
            residual_km: residual,
            design,
            sum_squares_km2,
            states: propagated.into_iter().map(|state| state.state).collect(),
        })
    }

    /// Solve the column-scaled weighted design by singular value
    /// decomposition.
    fn solve(
        &self,
        linearization: &Linearization,
    ) -> Result<NormalSolution, OrbitParameterFitError> {
        let design = &linearization.design;
        let (rows, columns) = design.shape();
        let mut norms = Vec::with_capacity(columns);
        for column in 0..columns {
            let norm = column_norm(design.column(column).iter().copied())
                .ok_or_else(|| self.numerical_failure("design matrix"))?;
            if norm.fraction == 0.0 {
                return Err(OrbitParameterFitError::UnobservableParameter {
                    satellite: self.satellite,
                    name: self.names[column].clone(),
                });
            }
            norms.push(norm);
        }
        if rows < columns {
            return Err(OrbitParameterFitError::SingularNormalEquations {
                satellite: self.satellite,
                condition_number: f64::INFINITY,
                weakest: Vec::new(),
            });
        }
        let scaled = DMatrix::from_fn(rows, columns, |row, column| {
            norms[column].divide(design[(row, column)])
        });
        let svd = portable::svd(&scaled, true, true);
        let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
            return Err(self.numerical_failure("singular value decomposition"));
        };
        let singular: Vec<f64> = svd.singular_values.iter().map(|value| value.0).collect();
        let Some((weakest_index, s_min, s_max)) = singular_value_extremes(&singular) else {
            return Err(self.numerical_failure("design matrix"));
        };
        let condition_number = if s_min > 0.0 {
            crate::astro::math::powi(s_max / s_min, 2)
        } else {
            f64::INFINITY
        };
        let weakest = || -> Vec<(String, f64)> {
            let mut components: Vec<(String, f64)> = (0..columns)
                .map(|column| (self.names[column].clone(), v_t[(weakest_index, column)].0))
                .filter(|(_, component)| component.abs() >= WEAKEST_COMPONENT_REPORT)
                .collect();
            components.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
            components
        };
        if s_min <= s_max * (rows as f64) * f64::EPSILON {
            return Err(OrbitParameterFitError::SingularNormalEquations {
                satellite: self.satellite,
                condition_number,
                weakest: weakest(),
            });
        }
        if condition_number > self.options.max_condition_number {
            return Err(OrbitParameterFitError::IllConditionedNormalEquations {
                satellite: self.satellite,
                condition_number,
                limit: self.options.max_condition_number,
                weakest: weakest(),
            });
        }

        // Step: V diag(1/s) U^T r, unscaled by the column norms. Its length
        // |H dx| is |U^T r|.
        let along_columns: Vec<f64> = (0..singular.len())
            .map(|k| {
                (0..rows)
                    .map(|row| u[(row, k)].0 * linearization.residual_km[row])
                    .sum::<f64>()
            })
            .collect();
        let step_km = along_columns
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let projected: Vec<f64> = along_columns
            .iter()
            .zip(&singular)
            .map(|(value, s)| value / s)
            .collect();
        let step = (0..columns)
            .map(|column| {
                norms[column].divide(
                    (0..singular.len())
                        .map(|k| v_t[(k, column)].0 * projected[k])
                        .sum::<f64>(),
                )
            })
            .collect();
        // V diag(1/s^2) V^T; each entry is a sum of the same products in the
        // same order as its transpose, so the matrix is exactly symmetric.
        let scaled_cofactor = DMatrix::from_fn(columns, columns, |row, column| {
            (0..singular.len())
                .map(|k| v_t[(k, row)].0 * v_t[(k, column)].0 / (singular[k] * singular[k]))
                .sum::<f64>()
        });
        Ok(NormalSolution {
            step,
            step_km,
            scaled_cofactor,
            norms,
            condition_number,
        })
    }

    /// The covariance scaled by the variance factor, from the unweighted sum
    /// of squared residuals.
    ///
    /// With uniform weights `1 / sigma^2`, `s0^2 (H^T W H)^-1` is
    /// `(sum r^2 / dof) (H^T H)^-1`, which does not depend on the sigma, and
    /// the correlations are those of the column-scaled cofactor, which
    /// depend on neither the sigma nor the residuals. Each entry is
    /// `cofactor * (rms / |h_r|) * (rms / |h_c|)` with the powers of two of
    /// the rms and the column norms applied last, in one scaling. Computing
    /// them so keeps every reported value finite whenever it is
    /// representable, also for zero residuals, a column norm outside the
    /// binary64 range and an a-priori sigma at the edge of it; a value below
    /// the smallest subnormal, the variance factor included, is rounded to
    /// zero.
    fn covariance(
        &self,
        solution: &NormalSolution,
        sum_squares_km2: f64,
        degrees_of_freedom: usize,
    ) -> Result<OrbitParameterCovariance, OrbitParameterFitError> {
        let columns = self.names.len();
        let rms_km = (sum_squares_km2 / degrees_of_freedom as f64).sqrt();
        // The rms is at most the root of a finite sum, so its metres do not
        // overflow; the sigma stays in metres (see `step_sigmas`).
        let variance_factor =
            crate::astro::math::powi(rms_km * M_PER_KM / self.options.observation_sigma_m, 2);
        if !variance_factor.is_finite() {
            return Err(self.numerical_failure("variance factor"));
        }
        // rms / |h_j|, the scale of row and column j, as a fraction below 2
        // and a power of two; zero residuals give a zero fraction.
        let (rms_fraction, rms_exponent) = libm::frexp(rms_km);
        let scales: Vec<(f64, i32)> = solution
            .norms
            .iter()
            .map(|norm| (rms_fraction / norm.fraction, rms_exponent - norm.exponent))
            .collect();
        let cofactor = &solution.scaled_cofactor;
        let mut matrix = DMatrix::zeros(columns, columns);
        let mut correlation = DMatrix::identity(columns, columns);
        for row in 0..columns {
            for column in row..columns {
                let (row_fraction, row_exponent) = scales[row];
                let (column_fraction, column_exponent) = scales[column];
                let value = libm::scalbn(
                    cofactor[(row, column)] * row_fraction * column_fraction,
                    row_exponent + column_exponent,
                );
                matrix[(row, column)] = value;
                matrix[(column, row)] = value;
                if column != row {
                    let rho = cofactor[(row, column)]
                        / (cofactor[(row, row)].sqrt() * cofactor[(column, column)].sqrt());
                    correlation[(row, column)] = rho;
                    correlation[(column, row)] = rho;
                }
            }
        }
        if !matrix
            .iter()
            .chain(correlation.iter())
            .all(|value| value.is_finite())
        {
            return Err(self.numerical_failure("covariance"));
        }
        Ok(OrbitParameterCovariance::Estimated {
            matrix,
            correlation,
            variance_factor,
            degrees_of_freedom,
        })
    }

    fn formal_covariance_from_solution(
        &self,
        solution: &NormalSolution,
        variance_factor: Option<f64>,
        degrees_of_freedom: usize,
    ) -> Option<FormalOrbitParameterCovariance> {
        let columns = self.names.len();
        let (sigma_m_fraction, sigma_m_exponent) = libm::frexp(self.options.observation_sigma_m);
        let (km_fraction, km_exponent) = libm::frexp(M_PER_KM);
        let (sigma_fraction, sigma_exponent) = (
            sigma_m_fraction / km_fraction,
            sigma_m_exponent - km_exponent,
        );
        let scales: Vec<(f64, i32)> = solution
            .norms
            .iter()
            .map(|norm| {
                (
                    sigma_fraction / norm.fraction,
                    sigma_exponent - norm.exponent,
                )
            })
            .collect();
        let cofactor = &solution.scaled_cofactor;
        let mut matrix = DMatrix::zeros(columns, columns);
        let mut correlation = DMatrix::identity(columns, columns);
        for row in 0..columns {
            for column in row..columns {
                let (row_fraction, row_exponent) = scales[row];
                let (column_fraction, column_exponent) = scales[column];
                let value = libm::scalbn(
                    cofactor[(row, column)] * row_fraction * column_fraction,
                    row_exponent + column_exponent,
                );
                matrix[(row, column)] = value;
                matrix[(column, row)] = value;
                if column != row {
                    let rho = cofactor[(row, column)]
                        / (cofactor[(row, row)].sqrt() * cofactor[(column, column)].sqrt());
                    correlation[(row, column)] = rho;
                    correlation[(column, row)] = rho;
                }
            }
        }
        matrix
            .iter()
            .chain(correlation.iter())
            .all(|value| value.is_finite())
            .then_some(FormalOrbitParameterCovariance {
                matrix,
                correlation,
                variance_factor,
                degrees_of_freedom,
            })
    }

    fn finish(
        &self,
        estimate: Vec<f64>,
        linearization: Linearization,
        iterations: usize,
        seed_rms_3d_m: f64,
    ) -> Result<FormalOrbitParameterFit, OrbitParameterFitError> {
        let solution = self.solve(&linearization)?;
        let rows = linearization.residual_km.len();
        let columns = self.names.len();
        let degrees_of_freedom = rows.saturating_sub(columns);
        let (covariance, variance_factor) = if rows > columns {
            let cov =
                self.covariance(&solution, linearization.sum_squares_km2, degrees_of_freedom)?;
            let vf = match &cov {
                OrbitParameterCovariance::Estimated {
                    variance_factor, ..
                } => Some(*variance_factor),
                OrbitParameterCovariance::Unbounded => None,
            };
            (cov, vf)
        } else {
            (OrbitParameterCovariance::Unbounded, None)
        };
        let formal_covariance =
            self.formal_covariance_from_solution(&solution, variance_factor, degrees_of_freedom);

        let mut residuals = Vec::with_capacity(self.observations.len());
        for (state, observation) in linearization.states.iter().zip(self.observations) {
            let rotation = rtn_to_eci_rotation(state.position_array(), state.velocity_array())
                .map_err(|reason| OrbitFitError::RtnFrame {
                    satellite: self.satellite,
                    reason,
                })?;
            let difference_m = (observation.position_km - state.position_km) * M_PER_KM;
            let project = |axis: usize| {
                (0..3)
                    .map(|component| difference_m[component] * rotation[component][axis])
                    .sum::<f64>()
            };
            residuals.push(OrbitRtnResidual {
                epoch_tdb_j2000_s: observation.epoch_tdb_s,
                elapsed_tt_s: observation.epoch_tt_s - self.observations[0].epoch_tt_s,
                radial_m: project(0),
                along_m: project(1),
                cross_m: project(2),
            });
        }
        let residual_stats = residual_statistics(&residuals, self.options.min_ledger_samples);
        if !(residual_stats.rms_3d_m.is_finite() && seed_rms_3d_m.is_finite()) {
            return Err(self.numerical_failure("post-fit residuals"));
        }

        let first = &self.observations[0];
        Ok(FormalOrbitParameterFit {
            fit: OrbitParameterFit {
                satellite: self.satellite,
                initial_state: CartesianState::new(
                    first.epoch_tdb_s,
                    [estimate[0], estimate[1], estimate[2]],
                    [estimate[3], estimate[4], estimate[5]],
                ),
                force_parameters: self
                    .selected
                    .iter()
                    .enumerate()
                    .map(|(offset, &index)| EstimatedForceParameter {
                        name: self.names[STATE_PARAMETER_COUNT + offset].clone(),
                        initial_value: self.held_values[index],
                        value: estimate[STATE_PARAMETER_COUNT + offset],
                    })
                    .collect(),
                parameter_names: self.names.clone(),
                covariance,
                residuals,
                residual_stats,
                seed_rms_3d_m,
                iterations,
                condition_number: solution.condition_number,
            },
            formal_covariance,
            evaluations: None,
        })
    }
}

/// The index and value of the smallest singular value and the largest
/// singular value, or `None` when there is none or any is not finite.
fn singular_value_extremes(singular: &[f64]) -> Option<(usize, f64, f64)> {
    if singular.is_empty() || !singular.iter().all(|value| value.is_finite()) {
        return None;
    }
    let (weakest_index, s_min) =
        singular
            .iter()
            .copied()
            .enumerate()
            .fold((0, f64::INFINITY), |acc, (index, value)| {
                if value < acc.1 {
                    (index, value)
                } else {
                    acc
                }
            });
    let s_max = singular.iter().copied().fold(0.0, f64::max);
    Some((weakest_index, s_min, s_max))
}

/// The Euclidean norm of a design column, `fraction * 2^exponent`. A
/// column of finite entries can have a norm beyond the largest binary64
/// value, `sqrt(2) * f64::MAX` for two entries of `f64::MAX`; kept apart,
/// the power of two never overflows, and dividing by the norm applies it
/// last.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ColumnNorm {
    /// The norm of the column scaled by `2^-exponent`: in `[0.5, sqrt(n))`
    /// for `n` entries, zero for a zero column.
    fraction: f64,
    exponent: i32,
}

impl ColumnNorm {
    /// `value / norm`: the fractions divided, then the difference of the
    /// powers of two applied in one scaling. The scaling is exact unless the
    /// quotient is subnormal, where it rounds once more, or beyond the
    /// binary64 range, where it is infinite.
    fn divide(self, value: f64) -> f64 {
        let (fraction, exponent) = libm::frexp(value);
        libm::scalbn(fraction / self.fraction, exponent - self.exponent)
    }
}

/// The Euclidean norm of a column, from the column scaled by the power of
/// two of its largest magnitude so that no square overflows or loses its
/// value to underflow; `None` when an entry is not finite.
fn column_norm(column: impl Iterator<Item = f64> + Clone) -> Option<ColumnNorm> {
    let largest = column
        .clone()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if !largest.is_finite() || column.clone().any(f64::is_nan) {
        return None;
    }
    if largest == 0.0 {
        return Some(ColumnNorm {
            fraction: 0.0,
            exponent: 0,
        });
    }
    // largest = m * 2^exponent with m in [0.5, 1): every scaled entry is
    // below 1 in magnitude and the largest is at least 0.5.
    let (_, exponent) = libm::frexp(largest);
    let sum: f64 = column
        .map(|value| crate::astro::math::powi(libm::scalbn(value, -exponent), 2))
        .sum();
    Some(ColumnNorm {
        fraction: sum.sqrt(),
        exponent,
    })
}

fn residual_statistics(
    residuals: &[OrbitRtnResidual],
    min_ledger_samples: usize,
) -> OrbitResidualStats {
    let n = residuals.len();
    let mean_square = |component: fn(&OrbitRtnResidual) -> f64| {
        residuals
            .iter()
            .map(|residual| crate::astro::math::powi(component(residual), 2))
            .sum::<f64>()
            / n as f64
    };
    let radial = mean_square(|residual| residual.radial_m);
    let along = mean_square(|residual| residual.along_m);
    let cross = mean_square(|residual| residual.cross_m);
    OrbitResidualStats {
        radial_rms_m: radial.sqrt(),
        along_rms_m: along.sqrt(),
        cross_rms_m: cross.sqrt(),
        rms_3d_m: (radial + along + cross).sqrt(),
        n,
        low_sample_count: n < min_ledger_samples,
    }
}

/// The force model of a fit: [`OrbitParameterFitOptions::force_model`] with
/// the drag, then the additional forces.
fn build_force(
    options: &OrbitParameterFitOptions,
) -> Result<Box<dyn ForceModel>, PropagationError> {
    StatePropagator {
        initial: CartesianState::new(0.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        force_model: options.force_model,
        integrator: options.integrator,
        options: options.integrator_options,
        drag: options.drag,
        space_weather: options.space_weather.clone(),
    }
    .build_force_with_additional_forces(&options.additional_forces)
}

/// The normalized-QR propagation and iteration settings of a fit.
fn batch_options(
    options: &OrbitParameterFitOptions,
    configuration: &NormalizedQrOptions,
) -> BatchOptions {
    let integrator_options = options.integrator_options;
    let integrator = match options.effective_integration_method() {
        IntegrationMethod::DormandPrince853 => {
            let position_tolerance_m = configuration
                .position_tolerance_m
                .unwrap_or(integrator_options.abs_tol * M_PER_KM);
            BatchIntegrator::DormandPrince853 {
                integrator: DormandPrince853::new(
                    integrator_options.min_step,
                    integrator_options.max_step,
                    integrator_options.max_steps as usize,
                ),
                position_tolerance_m,
            }
        }
        IntegrationMethod::DormandPrince54 => BatchIntegrator::DormandPrince54(integrator_options),
        IntegrationMethod::RungeKutta4 => BatchIntegrator::RungeKutta4(integrator_options),
        IntegrationMethod::Automatic => unreachable!("the effective method is resolved"),
    };
    let central_mu = match options.force_model {
        ForceModelKind::TwoBody { mu_km3_s2 } | ForceModelKind::TwoBodyJ2 { mu_km3_s2, .. } => {
            mu_km3_s2
        }
        ForceModelKind::Composite { components } => components
            .two_body_mu_km3_s2
            .unwrap_or(crate::astro::constants::MU_EARTH),
    } * 1.0e9;
    BatchOptions {
        integrator,
        position_scale_m: configuration.position_scale_m,
        gravitational_parameter_m3_s2: central_mu,
        convergence_threshold: options.convergence_threshold,
        qr_threshold: configuration.qr_threshold,
        covariance_threshold: configuration.covariance_threshold,
        max_iterations: options.max_iterations,
        max_evaluations: configuration.max_evaluations,
    }
}

// Orekit sorts propagation drivers by their full names, including the
// polynomial coefficient suffix and the ECOM harmonic function and index.
fn driver_sort_key(name: &str) -> String {
    if name == crate::astro::forces::SolarRadiationPressure::CR_PARAMETER {
        return "reflection coefficient".into();
    }
    if name.starts_with("empirical.") && name.ends_with(".constant") {
        return format!("{name}[0]");
    }
    let Some(term) = name.strip_prefix("ecom2.") else {
        return name.into();
    };
    let Some((axis, suffix)) = term.split_at_checked(1) else {
        return name.into();
    };
    if let Some((index, trig)) = suffix
        .strip_suffix('c')
        .map(|i| (i, "cos"))
        .or_else(|| suffix.strip_suffix('s').map(|i| (i, "sin")))
    {
        if let Ok(degree) = index.parse::<usize>() {
            let index = degree.saturating_sub(if axis == "b" { 1 } else { 2 }) / 2;
            return format!(
                "ECOM coefficient {}{trig}{index}",
                axis.to_ascii_uppercase()
            );
        }
    }
    format!("ECOM coefficient {}", term.to_ascii_uppercase())
}

fn default_driver_scale(name: &str) -> f64 {
    if name == crate::astro::forces::SolarRadiationPressure::CR_PARAMETER {
        0.125
    } else if name.starts_with("ecom2.") {
        1.0 / 4_194_304.0
    } else if name.starts_with("empirical.") {
        1.0 / 1_048_576.0
    } else {
        1.0
    }
}

/// Indices of the requested parameters in the force model's listing.
fn select_parameters(
    listed: &[ForceParameter],
    requested: &[String],
) -> Result<Vec<usize>, OrbitParameterFitError> {
    let mut selected = Vec::with_capacity(requested.len());
    for (position, name) in requested.iter().enumerate() {
        let invalid = |reason: &'static str| OrbitParameterFitError::InvalidParameter {
            name: name.clone(),
            reason,
        };
        if requested[..position].contains(name) {
            return Err(invalid("is selected more than once"));
        }
        if STATE_PARAMETER_NAMES.contains(&name.as_str()) {
            return Err(invalid("is the name of an initial-state parameter"));
        }
        let mut matches = listed
            .iter()
            .enumerate()
            .filter(|(_, parameter)| &parameter.name == name)
            .map(|(index, _)| index);
        let index = matches
            .next()
            .ok_or_else(|| invalid("is not a parameter of the force models"))?;
        if matches.next().is_some() {
            return Err(invalid("is listed by more than one force model"));
        }
        if !listed[index].value.is_finite() {
            return Err(invalid("has a value that is not finite"));
        }
        selected.push(index);
    }
    Ok(selected)
}

#[cfg(test)]
#[path = "parameters_tests.rs"]
mod tests;
