//! Cartesian position batch estimation in SI units.
//!
//! The eclipse Jacobian reset follows Orekit's SwitchEventHandler.
//! Copyright CS GROUP and Orekit contributors. Licensed under Apache-2.0.

mod qr;
mod shift;

use std::cell::RefCell;

use nalgebra::{DMatrix, Vector3};

use self::qr::{normal_matrix, Qr};
use crate::astro::bodies::sun_moon::sun_moon_gcrs_field;
use crate::astro::error::PropagationError;
use crate::astro::events::eclipse::orekit::{eclipse_detector_g, eclipse_detector_g_field};
use crate::astro::events::eclipse::{EarthShadowModel, EclipseError};
use crate::astro::forces::si::{cartesian_tolerances, cartesian_velocity_tolerance, Evaluation};
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::integrators::dp853_events::ECLIPSE_THRESHOLD;
use crate::astro::integrators::DormandPrince853;
use crate::astro::math::ad::{FieldVec3, Grad, ScaledF64, Vec3};
use crate::astro::math::fast_math::{max, min};
use crate::astro::math::portable;
use crate::astro::propagator::api::{
    validate_adaptive_integrator_options, validate_integrator_options, IntegratorOptions,
};
use crate::astro::propagator::variational::{
    integrate_dp54_augmented, integrate_rk4_augmented, Augmented, Rate,
};
use crate::astro::propagator::PropagationContext;
use crate::constants::M_PER_KM;

/// A Cartesian position measurement for [fit_positions].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PositionMeasurement {
    /// Split TT seconds since J2000.
    pub tt: Offset,
    /// Inertial Cartesian position in metres.
    pub position_m: [f64; 3],
    /// A-priori standard deviation in metres for each component.
    pub sigma_m: [f64; 3],
    /// Orekit Position base weights, applied before division by sigma.
    pub base_weight: [f64; 3],
}

/// An estimated force parameter in the configured force model's units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ParameterDriver {
    /// Initial physical parameter value.
    pub initial_value: f64,
    /// Physical value corresponding to a normalized value of zero.
    pub reference_value: f64,
    /// Change in physical value per unit normalized increment.
    pub scale: f64,
    /// Inclusive physical lower bound.
    pub minimum: f64,
    /// Inclusive physical upper bound.
    pub maximum: f64,
}

impl ParameterDriver {
    fn normalized(self, physical: f64) -> f64 {
        (physical - self.reference_value) / self.scale
    }

    fn physical(self, normalized: f64) -> f64 {
        max(
            self.minimum,
            min(self.maximum, self.reference_value + self.scale * normalized),
        )
    }
}

/// Integrator configuration for a normalized-QR Cartesian position fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum BatchIntegrator {
    /// Dormand–Prince 8(5,3) with Cartesian position-derived tolerances and
    /// eclipse-event step truncation and STM resets.
    DormandPrince853 {
        /// Adaptive integration step bounds and budget.
        integrator: DormandPrince853,
        /// Position error in metres used to derive Cartesian step tolerances.
        position_tolerance_m: f64,
    },
    /// Adaptive Dormand–Prince 5(4) using the caller's step and tolerance options.
    DormandPrince54(IntegratorOptions),
    /// Fixed-step classical Runge–Kutta 4 using the caller's step options.
    RungeKutta4(IntegratorOptions),
}

/// Propagation and direct QR Gauss–Newton options for a Cartesian position fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub(super) struct BatchOptions {
    /// Selected integrator and its step and tolerance controls.
    pub integrator: BatchIntegrator,
    /// Position scale in metres used to normalize the Cartesian orbit drivers.
    pub position_scale_m: f64,
    /// Central gravitational parameter in m³/s², used to derive the Cartesian
    /// velocity tolerances and driver scales.
    pub gravitational_parameter_m3_s2: f64,
    /// Largest allowed component change in the normalized parameter vector.
    pub convergence_threshold: f64,
    /// Absolute threshold for the QR diagonal of the normalized design.
    pub qr_threshold: f64,
    /// Absolute threshold for the QR diagonal of the formal normal matrix.
    pub covariance_threshold: f64,
    /// Maximum number of Gauss–Newton steps.
    pub max_iterations: usize,
    /// Maximum number of measurement and Jacobian evaluations.
    pub max_evaluations: usize,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            integrator: BatchIntegrator::DormandPrince853 {
                integrator: DormandPrince853::new(1.0e-3, 300.0, 1_000_000),
                position_tolerance_m: 1.0e-6,
            },
            position_scale_m: 1.0e-3,
            gravitational_parameter_m3_s2: crate::astro::constants::MU_EARTH * 1.0e9,
            convergence_threshold: 1.0e-3,
            qr_threshold: 1.0e-11,
            covariance_threshold: 1.0e-14,
            max_iterations: 40,
            max_evaluations: 80,
        }
    }
}

impl BatchOptions {
    /// Refuse options no measurements can be fitted with.
    pub(super) fn validate(&self) -> Result<(), PropagationError> {
        let positive = |x: f64| x.is_finite() && x > 0.0;
        let nonnegative = |x: f64| x.is_finite() && x >= 0.0;
        let refused = || PropagationError::InvalidInput("Cartesian batch fit options".into());
        let valid = positive(self.position_scale_m)
            && positive(self.gravitational_parameter_m3_s2)
            && nonnegative(self.convergence_threshold)
            && nonnegative(self.qr_threshold)
            && nonnegative(self.covariance_threshold)
            && self.max_iterations > 0
            && self.max_evaluations > 0;
        if !valid {
            return Err(refused());
        }
        match self.integrator {
            BatchIntegrator::DormandPrince853 {
                position_tolerance_m,
                ..
            } => {
                if !positive(position_tolerance_m) {
                    return Err(refused());
                }
            }
            BatchIntegrator::DormandPrince54(integrator_options) => {
                validate_adaptive_integrator_options(&integrator_options)?;
                let si_options = si_dp54_options(integrator_options)?;
                validate_adaptive_integrator_options(&si_options)?;
            }
            BatchIntegrator::RungeKutta4(integrator_options) => {
                validate_integrator_options(&integrator_options)?;
            }
        }
        Ok(())
    }

    /// Most evaluations a fit makes. Convergence compares two of them.
    pub(super) fn evaluation_limit(&self) -> usize {
        self.max_iterations
            .saturating_add(1)
            .min(self.max_evaluations)
    }
}

/// Estimated Cartesian state and force parameters with formal uncertainties.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub(super) struct BatchFit {
    /// Inertial position and velocity at the seed epoch in metres and m/s.
    pub initial_state: [f64; 6],
    /// Estimated force parameters in supplied driver order.
    pub force_parameters: Vec<f64>,
    /// Physical formal covariance and correlation in Cartesian state and then
    /// driver order, or `None` when the normal matrix is singular within
    /// `covariance_threshold`.
    pub covariance: Option<(DMatrix<ScaledF64>, DMatrix<f64>)>,
    /// Initial weighted residual RMS in metres per three-dimensional position.
    pub seed_rms_3d_m: f64,
    /// Condition number of the normal equations after column equilibration.
    pub condition_number: f64,
    /// Chi-square divided by the residual degrees of freedom, when positive.
    pub variance_factor: Option<f64>,
    /// Post-fit RTN residuals in metres, observed minus computed, using
    /// sequential propagation between measurements.
    pub rtn_residuals_m: Vec<[f64; 3]>,
    /// Number of measurement and Jacobian evaluations.
    pub evaluations: usize,
}

#[derive(Debug)]
pub(super) enum BatchError {
    Propagation(PropagationError),
    RankDeficient,
    DidNotConverge { iterations: usize },
}

impl From<PropagationError> for BatchError {
    fn from(error: PropagationError) -> Self {
        Self::Propagation(error)
    }
}

impl BatchError {
    pub(super) fn into_propagation_error(self) -> PropagationError {
        match self {
            Self::Propagation(error) => error,
            Self::RankDeficient => numerical_failure("rank-deficient measurement Jacobian"),
            Self::DidNotConverge { .. } => {
                numerical_failure("batch least squares did not converge")
            }
        }
    }
}

/// Fit SI Cartesian positions using Orekit's direct QR Gauss–Newton method.
///
/// Measurements start at the seed epoch and have strictly increasing epochs. Parameters follow the supplied driver
/// order. Supply drivers in the estimator's order to reproduce its arithmetic.
///
/// The force function receives a split TT epoch, the Cartesian state in SI
/// units, and the physical force parameter values. It returns the acceleration
/// and its three-by-six Cartesian Jacobian and fills one Cartesian acceleration
/// partial per driver. The function is responsible for frame, force summation,
/// and epoch evaluation. Buffered probes cannot read frame or weather data
/// outside the measurement interval.
pub(super) fn fit_positions(
    measurements: &[PositionMeasurement],
    seed: [f64; 6],
    drivers: &[ParameterDriver],
    options: &BatchOptions,
    mut force: impl FnMut(Offset, &[f64; 6], &[f64], &mut [[f64; 3]]) -> ForceResult,
    mut eclipses: Eclipses<'_>,
    observe_optimum: impl FnOnce(&[f64], f64, &DMatrix<f64>, &[ParameterDriver]),
) -> Result<BatchFit, BatchError> {
    validate(measurements, &seed, drivers, options)?;
    let velocity_scale = velocity_error(
        seed,
        options.position_scale_m,
        options.gravitational_parameter_m3_s2,
    );
    let drivers: Vec<_> = seed
        .into_iter()
        .enumerate()
        .map(|(i, value)| ParameterDriver {
            initial_value: value,
            reference_value: value,
            scale: if i < 3 {
                options.position_scale_m
            } else {
                velocity_scale
            },
            minimum: f64::NEG_INFINITY,
            maximum: f64::INFINITY,
        })
        .chain(drivers.iter().copied())
        .collect();

    let mut normalized: Vec<_> = drivers
        .iter()
        .map(|&d| d.normalized(d.initial_value))
        .collect();
    let mut previous: Option<Vec<f64>> = None;
    let mut seed_rms_3d_m = 0.0;
    let limit = options.evaluation_limit();
    #[cfg(all(test, sidereon_repo_tests))]
    super::coverage_tests::set_phase(super::coverage_tests::Phase::Iteration);
    for evaluations in 1..=limit {
        for (value, &driver) in normalized.iter_mut().zip(&drivers) {
            *value = driver.normalized(driver.physical(*value));
        }
        let physical: Vec<_> = drivers
            .iter()
            .zip(&normalized)
            .map(|(&d, &v)| d.physical(v))
            .collect();
        let (residuals, jacobian) =
            eclipses.with_coverage(measurements, &mut force, |events, force| {
                evaluate(&physical, &drivers, measurements, options, force, events)
            })?;
        if evaluations == 1 {
            seed_rms_3d_m = (sum_squares(&residuals) / measurements.len() as f64).sqrt()
                * measurements[0].sigma_m[0]
                / measurements[0].base_weight[0];
        }
        if previous.as_ref().is_some_and(|previous| {
            normalized
                .iter()
                .zip(previous)
                .all(|(&a, &b)| (a - b).abs() <= options.convergence_threshold)
        }) {
            let n = drivers.len();
            let covariance = formal_covariance(&jacobian, &drivers, options.covariance_threshold);
            let chi_square = sum_squares(&residuals);
            let mut design = jacobian.clone();
            for mut column in design.column_iter_mut() {
                let norm = column.norm();
                if norm.is_finite() && norm != 0.0 {
                    column /= norm;
                } else {
                    let scale = column.amax();
                    if scale > 0.0 && scale.is_finite() {
                        column /= scale;
                        let norm = column.norm();
                        column /= norm;
                    }
                }
            }
            let singular = portable::svd(&design, false, false).singular_values;
            let condition_number = crate::astro::math::powi(singular.max().0 / singular.min().0, 2);
            #[cfg(all(test, sidereon_repo_tests))]
            super::coverage_tests::set_phase(super::coverage_tests::Phase::Residual);
            let rtn_residuals_m =
                eclipses.with_coverage(measurements, &mut force, |events, force| {
                    post_fit_residuals(&physical, measurements, options, force, events)
                })?;
            observe_optimum(
                &residuals,
                (chi_square / residuals.len() as f64).sqrt(),
                &jacobian,
                &drivers,
            );
            let variance_factor =
                (residuals.len() > n).then(|| chi_square / (residuals.len() - n) as f64);
            return Ok(BatchFit {
                initial_state: cartesian(&physical),
                force_parameters: physical[6..].to_vec(),
                covariance,
                seed_rms_3d_m,
                condition_number,
                variance_factor,
                rtn_residuals_m,
                evaluations,
            });
        }
        if evaluations == limit {
            break;
        }
        let step = Qr::decompose(jacobian.clone(), options.qr_threshold)
            .map(|qr| qr.solve(residuals.clone()))
            .filter(|step| step.iter().all(|entry| entry.is_finite()))
            .or_else(|| {
                let qr = Qr::decompose(jacobian.map(ScaledF64::from_f64), options.qr_threshold)?;
                let rhs = residuals.into_iter().map(ScaledF64::from_f64).collect();
                Some(qr.solve(rhs).into_iter().map(ScaledF64::to_f64).collect())
            })
            .ok_or(BatchError::RankDeficient)?;
        previous = Some(normalized.clone());
        for (value, step) in normalized.iter_mut().zip(step) {
            *value += step;
        }
    }
    Err(BatchError::DidNotConverge {
        iterations: limit.saturating_sub(1),
    })
}

fn formal_covariance(
    jacobian: &DMatrix<f64>,
    drivers: &[ParameterDriver],
    threshold: f64,
) -> Option<(DMatrix<ScaledF64>, DMatrix<f64>)> {
    let formal = Qr::decompose(normal_matrix(jacobian), threshold)
        .map(|qr| qr.inverse())
        .filter(|matrix| matrix.iter().all(|entry| entry.is_finite()))
        .map(|matrix| matrix.map(ScaledF64::from_f64))
        .or_else(|| {
            let design = jacobian.map(ScaledF64::from_f64);
            Some(Qr::decompose(normal_matrix(&design), threshold)?.inverse())
        })?;
    let n = drivers.len();
    let covariance = DMatrix::from_fn(n, n, |i, j| {
        let left = drivers[i].scale;
        let right = drivers[j].scale;
        let cofactor = formal[(i, j)];
        let scale = left * right;
        let si = scale * cofactor.to_f64();
        if scale.is_finite()
            && scale != 0.0
            && si.is_finite()
            && (si != 0.0 || cofactor.is_zero())
            && (-1022..=1023).contains(&cofactor.e)
        {
            ScaledF64::from_f64(si)
        } else {
            ScaledF64::from_f64(left)
                .mul(ScaledF64::from_f64(right))
                .mul(cofactor)
        }
    });
    let mut correlation = DMatrix::identity(n, n);
    for i in 0..n {
        let sigma = covariance[(i, i)].sqrt();
        for j in 0..i {
            let sigma_j = covariance[(j, j)].sqrt();
            let entry = covariance[(i, j)];
            let si_denominator =
                covariance[(i, i)].to_f64().sqrt() * covariance[(j, j)].to_f64().sqrt();
            let si_entry = entry.to_f64();
            let value = if si_entry.is_finite()
                && (si_entry != 0.0 || entry.is_zero())
                && si_denominator.is_finite()
                && si_denominator > 0.0
            {
                si_entry / si_denominator
            } else {
                entry.div(sigma.mul(sigma_j)).to_f64()
            };
            correlation[(i, j)] = value;
            correlation[(j, i)] = value;
        }
    }
    correlation
        .iter()
        .all(|value| value.is_finite())
        .then_some((covariance, correlation))
}

#[derive(Clone, Copy)]
pub(super) struct Eclipses<'a> {
    pub occultors: &'a [(EarthShadowModel, bool)],
    pub context: &'a PropagationContext,
    pub limit_to_arc: bool,
}

impl<'a> Eclipses<'a> {
    fn with_coverage<T>(
        &mut self,
        measurements: &[PositionMeasurement],
        force: &mut BatchForce<'_>,
        mut pass: impl FnMut(Self, &mut BatchForce<'_>) -> Result<T, PropagationError>,
    ) -> Result<T, PropagationError> {
        if self.limit_to_arc {
            return pass(*self, force);
        }
        let arc = measurements[0].tt..=measurements[measurements.len() - 1].tt;
        let mut failed_outside = false;
        let result = pass(*self, &mut |tt, state, parameters, partials| {
            let result = force(tt, state, parameters, partials);
            if matches!(
                result,
                Err(PropagationError::ForceModelFailure(_)
                    | PropagationError::Ut1OutsideCoverage(_))
            ) {
                failed_outside = !arc.contains(&tt);
            }
            result
        });
        if failed_outside {
            self.limit_to_arc = true;
            pass(*self, force)
        } else {
            result
        }
    }

    fn count(self) -> usize {
        self.occultors.len() * 2
    }

    fn g(self, index: usize, tt: Offset, state: &[f64; 6]) -> Result<f64, PropagationError> {
        let (earth, moon) = self.occultors[index / 2];
        let bodies = Evaluation::new(tt, state, self.context).bodies()?;
        eclipse_detector_g(
            xyz(state),
            xyz(&bodies.sun),
            moon.then(|| xyz(&bodies.moon)),
            earth,
            index.is_multiple_of(2),
        )
        .map_err(eclipse_failure)
    }

    fn g_at(
        self,
        origin: Offset,
        bounds: Option<[Offset; 2]>,
    ) -> impl FnMut(usize, f64, &[f64]) -> Result<f64, PropagationError> + 'a {
        move |index, elapsed, state| {
            self.g(
                index,
                stage_epoch(origin, elapsed, bounds)?,
                &cartesian(state),
            )
        }
    }

    // Buffers stop at the contiguous records around the arc, which can end
    // before the coverage a file declares.
    fn coverage(self, measurements: &[PositionMeasurement]) -> Option<[Offset; 2]> {
        let start = measurements.first()?.tt;
        let end = measurements.last()?.tt;
        if self.limit_to_arc {
            return Some([start, end]);
        }
        self.context
            .de_ephemeris()?
            .contiguous_coverage_tt(start, end)
    }

    // Orekit's SwitchEventHandler matches the switching function to a field
    // detector, then applies its discontinuity update to every Jacobian column.
    #[allow(clippy::too_many_arguments)]
    fn reset_jacobians(
        self,
        index: usize,
        tt: Offset,
        state: &mut [f64],
        interpolated_acceleration: [f64; 3],
        central_mu: f64,
        forward: bool,
        parameters: &[f64],
        bounds: Option<[Offset; 2]>,
        force: &mut BatchForce<'_>,
    ) -> Result<bool, PropagationError> {
        let cartesian = cartesian(state);
        let g = self.g(index, tt, &cartesian)?;
        let (position, velocity) = cartesian.split_at(3);
        let (match_sun, match_moon) = self.field_bodies::<8>(tt, Grad::ZERO)?;
        let Some((earth, lunar, umbra)) = self.matching_field_detector(
            g,
            FieldVec3::<8>::constant(xyz(position)),
            match_sun,
            match_moon,
        )?
        else {
            return Ok(false);
        };

        let sign = if forward { 1.0 } else { -1.0 };
        let dt = -sign * (2.0 * ECLIPSE_THRESHOLD);
        let mut acceleration = |dt| {
            let mut shifted = cartesian;
            for axis in 0..3 {
                shifted[axis] += shifted[axis + 3] * dt;
            }
            let mut partials = vec![[0.0; 3]; parameters.len()];
            force(
                stage_epoch(tt, dt, bounds)?,
                &shifted,
                parameters,
                &mut partials,
            )
            .map(|(acceleration, _)| acceleration)
        };
        let before = acceleration(dt)?;
        let after = acceleration(-dt)?;

        let mut time = Grad::<8>::variable(7, 0.0);
        if !forward {
            time = time.negate();
        }
        let shifted_position = shift::shift_pv_position(
            [position[0], position[1], position[2]],
            [velocity[0], velocity[1], velocity[2]],
            interpolated_acceleration,
            central_mu,
            time,
        )
        .ok_or_else(|| numerical_failure("degenerate orbit at eclipse switch"))?;
        let (field_sun, field_moon) = self.field_bodies::<8>(tt, time)?;
        let field_g = eclipse_detector_g_field(
            shifted_position,
            field_sun,
            lunar.then_some(field_moon),
            earth,
            umbra,
        )
        .map_err(eclipse_failure)?;
        let g_dot = if forward {
            field_g.grad[7]
        } else {
            -field_g.grad[7]
        };
        let inverse = 1.0 / g_dot;
        if !inverse.is_finite() {
            return Err(numerical_failure("singular eclipse switching function"));
        }
        let normal: [f64; PRIMARY] = std::array::from_fn(|i| field_g.grad[i] * inverse);
        let mut jump = [0.0; PRIMARY];
        for axis in 0..3 {
            jump[axis + 3] = after[axis] - before[axis];
        }
        update_switch_columns(state, normal, jump, parameters.len());
        Ok(true)
    }

    fn field_bodies<const N: usize>(
        self,
        tt: Offset,
        time: Grad<N>,
    ) -> Result<(FieldVec3<N>, FieldVec3<N>), PropagationError> {
        if let Some(de) = self.context.de_ephemeris() {
            de.sun_moon_positions_at_tt_field(tt, time)
                .map_err(|error| PropagationError::ForceModelFailure(error.to_string()))
        } else {
            sun_moon_gcrs_field(time.add_f64(tt.as_seconds()))
                .map_err(|error| PropagationError::ForceModelFailure(error.to_string()))
        }
    }

    fn matching_field_detector(
        self,
        g: f64,
        position: FieldVec3<8>,
        sun: FieldVec3<8>,
        moon: FieldVec3<8>,
    ) -> Result<Option<(EarthShadowModel, bool, bool)>, PropagationError> {
        for &(earth, lunar) in self.occultors {
            for umbra in [true, false] {
                let field_g =
                    eclipse_detector_g_field(position, sun, lunar.then_some(moon), earth, umbra)
                        .map_err(eclipse_failure)?;
                if (field_g.value - g).abs() < 1.0e-11 {
                    return Ok(Some((earth, lunar, umbra)));
                }
            }
        }
        Ok(None)
    }
}

fn update_switch_columns(
    state: &mut [f64],
    normal: [f64; PRIMARY],
    jump: [f64; PRIMARY],
    parameters: usize,
) {
    for column in 0..PRIMARY + parameters {
        let previous: [f64; PRIMARY] =
            std::array::from_fn(|row| state[derivative_index(row, column)]);
        for (row, jump) in jump.into_iter().enumerate() {
            let mut correction = 0.0;
            for (normal, previous) in normal.into_iter().zip(previous) {
                correction += (jump * normal) * previous;
            }
            state[derivative_index(row, column)] = correction + previous[row];
        }
    }
}

fn eclipse_failure(error: EclipseError) -> PropagationError {
    PropagationError::ForceModelFailure(error.to_string())
}

type ForceResult = Result<([f64; 3], [[f64; 6]; 3]), PropagationError>;
type BatchForce<'a> = dyn FnMut(Offset, &[f64; 6], &[f64], &mut [[f64; 3]]) -> ForceResult + 'a;

const PRIMARY: usize = 7;
const STM: usize = PRIMARY * PRIMARY;

fn derivative_index(row: usize, column: usize) -> usize {
    if column < PRIMARY {
        PRIMARY + row * PRIMARY + column
    } else {
        PRIMARY + STM + (column - PRIMARY) * PRIMARY + row
    }
}

fn evaluate(
    physical: &[f64],
    drivers: &[ParameterDriver],
    measurements: &[PositionMeasurement],
    options: &BatchOptions,
    force: &mut BatchForce<'_>,
    eclipses: Eclipses<'_>,
) -> Result<(Vec<f64>, DMatrix<f64>), PropagationError> {
    let (integrator, position_tolerance_m) = match options.integrator {
        BatchIntegrator::DormandPrince853 {
            integrator,
            position_tolerance_m,
        } => (integrator, position_tolerance_m),
        BatchIntegrator::DormandPrince54(_) | BatchIntegrator::RungeKutta4(_) => {
            return evaluate_augmented(physical, drivers, measurements, options.integrator, force);
        }
    };
    // The row-major STM follows the primary state, then each force Jacobian
    // in its own column.
    let n = drivers.len();
    let mut initial = vec![0.0; PRIMARY + STM + PRIMARY * (n - 6)];
    initial[..6].copy_from_slice(&physical[..6]);
    initial[6] = 1.0;
    for i in 0..PRIMARY {
        initial[derivative_index(i, i)] = 1.0;
    }
    let (absolute, relative) = tolerances(
        physical,
        position_tolerance_m,
        options.gravitational_parameter_m3_s2,
    );
    let mut partials = vec![[0.0; 3]; n - 6];
    let force = RefCell::new(force);
    let mut derivative = |epoch, state: &[f64], rate: &mut [f64]| {
        let (acceleration, factor) =
            (*force.borrow_mut())(epoch, &cartesian(state), &physical[6..], &mut partials)?;
        fill_primary(state, rate, acceleration);
        for column in 0..n + 1 {
            let index = |row| derivative_index(row, column);
            for axis in 0..3 {
                rate[index(axis)] = state[index(axis + 3)];
            }
            for axis in 0..3 {
                let row = factor[axis];
                let product = row[0] * state[index(0)]
                    + row[1] * state[index(1)]
                    + row[2] * state[index(2)]
                    + row[3] * state[index(3)]
                    + row[4] * state[index(4)]
                    + row[5] * state[index(5)]
                    + 0.0 * state[index(6)];
                rate[index(axis + 3)] = if column < PRIMARY {
                    product
                } else {
                    product + (0.0 + partials[column - PRIMARY][axis])
                };
            }
            rate[index(6)] = 0.0;
        }
        Ok(())
    };

    // The measurement handler covers an interval buffered by one second
    // on each side. The forward pass has its own time origin.
    let bounds = eclipses.coverage(measurements);
    let reset_at = |origin| {
        let force = &force;
        move |index, elapsed, state: &mut [f64], acceleration, forward| {
            let tt = stage_epoch(origin, elapsed, bounds)?;
            let reset = eclipses.reset_jacobians(
                index,
                tt,
                state,
                acceleration,
                options.gravitational_parameter_m3_s2,
                forward,
                &physical[6..],
                bounds.filter(|_| eclipses.limit_to_arc),
                &mut **force.borrow_mut(),
            )?;
            Ok(if reset {
                tt.minus(origin).as_seconds()
            } else {
                elapsed
            })
        }
    };
    let origin = measurements[0].tt;
    let start_bound = bounds.map(|[start, _]| start.minus(origin).as_seconds());
    let buffered_start = start_bound.map_or(-1.0, |start| (-1.0_f64).max(start));
    let backward = integrator.integrate_with_eclipses(
        &initial,
        &[buffered_start],
        &absolute,
        &relative,
        start_bound,
        |elapsed, state, rate| derivative(stage_epoch(origin, elapsed, bounds)?, state, rate),
        eclipses.count(),
        eclipses.g_at(origin, bounds),
        reset_at(origin),
    )?;
    let forward_origin = stage_epoch(origin, backward.time, bounds)?;
    let mut forward_times: Vec<_> = measurements
        .iter()
        .map(|m| m.tt.minus(forward_origin).as_seconds())
        .collect();
    let end_bound = bounds.map(|[_, end]| end.minus(forward_origin).as_seconds());
    let buffered_end = measurements[measurements.len() - 1]
        .tt
        .plus(Offset::seconds(1))
        .minus(forward_origin)
        .as_seconds();
    forward_times.push(end_bound.map_or(buffered_end, |end| buffered_end.min(end)));
    let forward = integrator.integrate_with_eclipses(
        &backward.state,
        &forward_times,
        &absolute,
        &relative,
        end_bound,
        |elapsed_seconds, state, rate| {
            let epoch = match forward_times[..measurements.len()]
                .binary_search_by(|time| time.total_cmp(&elapsed_seconds))
            {
                Ok(index) => measurements[index].tt,
                Err(_) => stage_epoch(forward_origin, elapsed_seconds, bounds)?,
            };
            derivative(epoch, state, rate)
        },
        eclipses.count(),
        eclipses.g_at(forward_origin, bounds),
        reset_at(forward_origin),
    )?;

    let mut jacobian = DMatrix::zeros(3 * measurements.len(), n);
    let mut residuals = Vec::with_capacity(jacobian.nrows());
    for (index, (measurement, state)) in measurements.iter().zip(&forward.samples).enumerate() {
        for axis in 0..3 {
            let weight = measurement.base_weight[axis];
            let sigma = measurement.sigma_m[axis];
            let error = weight * (state[axis] - measurement.position_m[axis]) / sigma;
            residuals.push(0.0 - error);
            for column in 0..n {
                let mut partial = 0.0;
                let propagated_column = column + usize::from(column >= 6);
                for row in 0..6 {
                    partial +=
                        f64::from(row == axis) * state[derivative_index(row, propagated_column)];
                }
                let weighted = weight * partial / sigma * drivers[column].scale;
                jacobian[(3 * index + axis, column)] =
                    if column < 6 { weighted } else { 0.0 + weighted };
            }
        }
    }
    Ok((residuals, jacobian))
}

fn evaluate_augmented(
    physical: &[f64],
    drivers: &[ParameterDriver],
    measurements: &[PositionMeasurement],
    integrator: BatchIntegrator,
    force: &mut BatchForce<'_>,
) -> Result<(Vec<f64>, DMatrix<f64>), PropagationError> {
    let n = drivers.len();
    let mut current = Augmented::from_components(
        Vector3::new(physical[0], physical[1], physical[2]),
        Vector3::new(physical[3], physical[4], physical[5]),
        n,
    );
    let mut partials = vec![[0.0; 3]; n - 6];
    let mut jacobian = DMatrix::zeros(3 * measurements.len(), n);
    let mut residuals = Vec::with_capacity(jacobian.nrows());
    let mut start = measurements[0].tt;
    for (index, measurement) in measurements.iter().enumerate() {
        if measurement.tt != start {
            current = integrate_augmented_segment(
                integrator,
                current,
                start,
                measurement.tt,
                &physical[6..],
                &mut partials,
                force,
            )?;
            start = measurement.tt;
        }
        for axis in 0..3 {
            let weight = measurement.base_weight[axis];
            let sigma = measurement.sigma_m[axis];
            let error = weight * (current.position[axis] - measurement.position_m[axis]) / sigma;
            residuals.push(0.0 - error);
            for column in 0..n {
                let partial = current.columns[column][axis];
                let weighted = weight * partial / sigma * drivers[column].scale;
                jacobian[(3 * index + axis, column)] = weighted;
            }
        }
    }
    Ok((residuals, jacobian))
}

fn augmented_rate(
    epoch: Offset,
    y: &Augmented,
    parameters: &[f64],
    partials: &mut [[f64; 3]],
    force: &mut BatchForce<'_>,
) -> Result<Rate, PropagationError> {
    if !y.trajectory_finite() {
        return Err(numerical_failure("state not finite within a step"));
    }
    let state = [
        y.position.x,
        y.position.y,
        y.position.z,
        y.velocity.x,
        y.velocity.y,
        y.velocity.z,
    ];
    let (acceleration, factor) = force(epoch, &state, parameters, partials)?;
    let acceleration = Vector3::from(acceleration);
    if y.columns.is_empty() {
        return Ok(Rate {
            position: y.velocity,
            velocity: acceleration,
            columns: Vec::new(),
        });
    }
    let mut columns = Vec::with_capacity(y.columns.len());
    for (column_index, column) in y.columns.iter().enumerate() {
        let mut d_acceleration = [0.0; 3];
        for axis in 0..3 {
            let row = factor[axis];
            let product = row[0] * column[0]
                + row[1] * column[1]
                + row[2] * column[2]
                + row[3] * column[3]
                + row[4] * column[4]
                + row[5] * column[5];
            d_acceleration[axis] = if column_index < 6 {
                product
            } else {
                product + partials[column_index - 6][axis]
            };
        }
        columns.push([
            column[3],
            column[4],
            column[5],
            d_acceleration[0],
            d_acceleration[1],
            d_acceleration[2],
        ]);
    }
    Ok(Rate {
        position: y.velocity,
        velocity: acceleration,
        columns,
    })
}

fn integrate_augmented_segment(
    integrator: BatchIntegrator,
    initial: Augmented,
    start: Offset,
    target: Offset,
    parameters: &[f64],
    partials: &mut [[f64; 3]],
    force: &mut BatchForce<'_>,
) -> Result<Augmented, PropagationError> {
    let duration = target.minus(start).as_seconds();
    if duration == 0.0 {
        return Ok(initial);
    }
    let mut rate = |elapsed: f64, y: &Augmented| {
        let epoch = if elapsed == duration {
            target
        } else {
            shift(start, elapsed)?
        };
        augmented_rate(epoch, y, parameters, partials, force)
    };
    let end = match integrator {
        BatchIntegrator::DormandPrince54(opts) => {
            let si_opts = si_dp54_options(opts)?;
            integrate_dp54_augmented(initial, 0.0, duration, &si_opts, &mut rate)?
        }
        BatchIntegrator::RungeKutta4(opts) => {
            integrate_rk4_augmented(initial, 0.0, duration, &opts, &mut rate)?
        }
        BatchIntegrator::DormandPrince853 { .. } => {
            unreachable!("DP853 uses integrate_with_eclipses")
        }
    };
    if !end.trajectory_finite() || !end.columns.iter().flatten().all(|value| value.is_finite()) {
        return Err(numerical_failure("variational state not finite"));
    }
    Ok(end)
}

fn si_dp54_options(options: IntegratorOptions) -> Result<IntegratorOptions, PropagationError> {
    let abs_tol_m = options.abs_tol * M_PER_KM;
    if !(abs_tol_m.is_finite() && abs_tol_m > 0.0) {
        return Err(PropagationError::InvalidInput("abs_tol not finite".into()));
    }
    Ok(IntegratorOptions {
        abs_tol: abs_tol_m,
        ..options
    })
}

fn post_fit_residuals(
    physical: &[f64],
    measurements: &[PositionMeasurement],
    options: &BatchOptions,
    force: &mut BatchForce<'_>,
    eclipses: Eclipses<'_>,
) -> Result<Vec<[f64; 3]>, PropagationError> {
    match options.integrator {
        BatchIntegrator::DormandPrince853 {
            integrator,
            position_tolerance_m,
        } => {
            let bounds = eclipses.coverage(measurements);
            let (absolute, relative) = tolerances(
                physical,
                position_tolerance_m,
                options.gravitational_parameter_m3_s2,
            );
            let mut current = physical[..6].to_vec();
            current.push(1.0);
            let mut start = measurements[0].tt;
            let mut residuals = Vec::with_capacity(measurements.len());
            let mut partials = vec![[0.0; 3]; physical.len() - 6];
            for measurement in measurements {
                let target = measurement.tt;
                if target != start {
                    let duration = target.minus(start).as_seconds();
                    let segment = integrator.integrate_with_eclipses(
                        &current,
                        &[duration],
                        &absolute,
                        &relative,
                        bounds.map(|[_, end]| end.minus(start).as_seconds()),
                        |elapsed, state, rate| {
                            let epoch = if elapsed == duration {
                                target
                            } else {
                                stage_epoch(start, elapsed, bounds)?
                            };
                            let (acceleration, _) =
                                force(epoch, &cartesian(state), &physical[6..], &mut partials)?;
                            fill_primary(state, rate, acceleration);
                            Ok(())
                        },
                        eclipses.count(),
                        eclipses.g_at(start, bounds),
                        |_, elapsed, _, _, _| Ok(elapsed),
                    )?;
                    current = segment.state;
                    start = if segment.time == duration {
                        target
                    } else {
                        stage_epoch(start, segment.time, bounds)?
                    };
                }
                residuals.push(rtn_residual(
                    xyz(&current),
                    xyz(&current[3..]),
                    measurement.position_m,
                )?);
            }
            Ok(residuals)
        }
        BatchIntegrator::DormandPrince54(_) | BatchIntegrator::RungeKutta4(_) => {
            let mut current = Augmented::from_components(
                Vector3::new(physical[0], physical[1], physical[2]),
                Vector3::new(physical[3], physical[4], physical[5]),
                0,
            );
            let mut start = measurements[0].tt;
            let mut residuals = Vec::with_capacity(measurements.len());
            let mut partials = vec![[0.0; 3]; physical.len() - 6];
            for measurement in measurements {
                if measurement.tt != start {
                    current = integrate_augmented_segment(
                        options.integrator,
                        current,
                        start,
                        measurement.tt,
                        &physical[6..],
                        &mut partials,
                        force,
                    )?;
                    start = measurement.tt;
                }
                let position =
                    Vec3::new(current.position.x, current.position.y, current.position.z);
                let velocity =
                    Vec3::new(current.velocity.x, current.velocity.y, current.velocity.z);
                residuals.push(rtn_residual(position, velocity, measurement.position_m)?);
            }
            Ok(residuals)
        }
    }
}

fn rtn_residual(
    position: Vec3,
    velocity: Vec3,
    observed_m: [f64; 3],
) -> Result<[f64; 3], PropagationError> {
    let radial = position
        .normalize()
        .ok_or_else(|| numerical_failure("RTN radial direction"))?;
    let cross = position
        .cross(velocity)
        .normalize()
        .ok_or_else(|| numerical_failure("RTN cross-track direction"))?;
    let along = cross.cross(radial);
    let difference = xyz(&observed_m).sub(position);
    Ok([
        difference.dot(radial),
        difference.dot(along),
        difference.dot(cross),
    ])
}

fn fill_primary(state: &[f64], rate: &mut [f64], acceleration: [f64; 3]) {
    for i in 0..3 {
        rate[i] = 0.0 + state[i + 3];
        rate[i + 3] = acceleration[i];
    }
    rate[6] = 0.0;
}

fn velocity_error(state: [f64; 6], position_error: f64, mu: f64) -> f64 {
    cartesian_velocity_tolerance(&state, position_error, mu)
}

fn tolerances(
    physical: &[f64],
    position_tolerance_m: f64,
    gravitational_parameter_m3_s2: f64,
) -> ([f64; 7], [f64; 7]) {
    cartesian_tolerances(
        physical,
        position_tolerance_m,
        gravitational_parameter_m3_s2,
    )
}

fn cartesian(state: &[f64]) -> [f64; 6] {
    [state[0], state[1], state[2], state[3], state[4], state[5]]
}

fn xyz(values: &[f64]) -> Vec3 {
    Vec3::new(values[0], values[1], values[2])
}

fn validate(
    measurements: &[PositionMeasurement],
    seed: &[f64; 6],
    drivers: &[ParameterDriver],
    options: &BatchOptions,
) -> Result<(), PropagationError> {
    let positive = |x: f64| x.is_finite() && x > 0.0;
    let nonnegative = |x: f64| x.is_finite() && x >= 0.0;
    let valid = !measurements.is_empty()
        && measurements.windows(2).all(|pair| pair[0].tt < pair[1].tt)
        && measurements.iter().all(|m| {
            m.position_m.iter().all(|p| p.is_finite())
                && m.sigma_m.into_iter().all(positive)
                && m.base_weight.into_iter().all(nonnegative)
        })
        && measurements.len() * 3 >= 6 + drivers.len()
        && seed.iter().all(|x| x.is_finite())
        && xyz(seed).norm() > 0.0
        && xyz(&seed[3..]).norm() > 0.0
        && drivers.iter().all(|d| {
            d.initial_value.is_finite()
                && d.reference_value.is_finite()
                && positive(d.scale)
                && d.minimum <= d.initial_value
                && d.initial_value <= d.maximum
        });
    if !valid {
        return Err(PropagationError::InvalidInput(
            "Cartesian batch fit parameters or measurements".into(),
        ));
    }
    options.validate()
}

fn sum_squares(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |sum, value| sum + value * value)
}

fn shift(origin: Offset, elapsed: f64) -> Result<Offset, PropagationError> {
    Offset::from_seconds(elapsed)
        .map(|offset| origin.plus(offset))
        .ok_or_else(|| numerical_failure("non-finite elapsed time"))
}

fn stage_epoch(
    origin: Offset,
    elapsed: f64,
    bounds: Option<[Offset; 2]>,
) -> Result<Offset, PropagationError> {
    let epoch = shift(origin, elapsed)?;
    Ok(bounds.map_or(epoch, |[start, end]| epoch.clamp(start, end)))
}

fn numerical_failure(message: &str) -> PropagationError {
    PropagationError::NumericalFailure(message.into())
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;
    use crate::astro::de::DeEphemeris;
    use serde_json::Value;

    #[test]
    fn switch_evaluate_g_de440_matches_orekit() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/orbit_determination/orbit_parameter_fit_orekit.json"
        ))
        .unwrap();
        let sw = &fixture["switch_evaluate_g_de440"];
        let f = |v: &Value| f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap());
        let vec3 = |v: &Value| [f(&v[0]), f(&v[1]), f(&v[2])];
        let tt = Offset::from_parts(
            sw["tt_seconds"].as_i64().unwrap(),
            sw["tt_attoseconds"].as_u64().unwrap(),
        )
        .unwrap();
        let position = vec3(&sw["position_m"]);
        let velocity = vec3(&sw["velocity_m_s"]);
        let acceleration = vec3(&sw["acceleration_m_s2"]);
        let mu = crate::astro::constants::MU_EARTH * 1.0e9;
        let de = DeEphemeris::from_bytes(include_bytes!(
            "../../tests/fixtures/bodies/de440/lnxp1990.440"
        ))
        .unwrap();

        for eval in sw["evaluations"].as_array().unwrap() {
            let forward = eval["forward"].as_bool().unwrap();
            let mut time = Grad::<8>::variable(7, 0.0);
            if !forward {
                time = time.negate();
            }
            let shifted =
                shift::shift_pv_position(position, velocity, acceleration, mu, time).unwrap();
            let (sun, _moon) = de.sun_moon_positions_at_tt_field(tt, time).unwrap();
            let expected_sun_grad7 = vec3(&eval["sun_grad7"]);
            let expected_shifted = vec3(&eval["shifted_pos_value"]);
            let sun_arr = [sun.x, sun.y, sun.z];
            let shifted_arr = [shifted.x, shifted.y, shifted.z];
            for axis in 0..3 {
                assert_eq!(
                    sun_arr[axis].grad[7].to_bits(),
                    expected_sun_grad7[axis].to_bits(),
                    "forward={forward} sun_grad7[{axis}]"
                );
                assert_eq!(
                    shifted_arr[axis].value.to_bits(),
                    expected_shifted[axis].to_bits(),
                    "forward={forward} shifted_pos_value[{axis}]"
                );
            }
            for (umbra, value_key, grad_key) in [
                (true, "umbra_value", "umbra_grad"),
                (false, "penumbra_value", "penumbra_grad"),
            ] {
                let g = eclipse_detector_g_field(
                    shifted,
                    sun,
                    None,
                    EarthShadowModel::Spherical,
                    umbra,
                )
                .unwrap();
                assert_eq!(
                    g.value.to_bits(),
                    f(&eval[value_key]).to_bits(),
                    "forward={forward} {value_key}"
                );
                for i in 0..8 {
                    assert_eq!(
                        g.grad[i].to_bits(),
                        f(&eval[grad_key][i]).to_bits(),
                        "forward={forward} {grad_key}[{i}]"
                    );
                }
            }
        }
    }
}
