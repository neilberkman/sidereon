mod dp853;
pub(crate) mod dp853_events;
mod dp853_tableau;

/// Adaptive Dormand-Prince 5(4) integrator implementation ([`DP54`]) using a
/// 7-stage DOPRI5 tableau, PI step-size controller, and dense-output generation.
pub mod dp54;
/// Fixed-step fourth-order Runge-Kutta integrator implementation ([`RK4`])
/// advancing Cartesian states with four derivative stages per step.
pub mod rk4;
/// Butcher tableau structures for Runge-Kutta integrators, including the
/// DOPRI5 coefficients used by [`DP54`].
pub mod tableau;

pub use dp54::DP54;
pub use dp853::DormandPrince853;
pub(crate) use dp853::Probe;
pub use rk4::RK4;

use crate::astro::error::PropagationError;
use crate::astro::math::wide::Wide;
use crate::astro::propagator::api::{IntegratorOptions, PropagationContext};
use crate::astro::propagator::result::PropagationResult;
use crate::astro::state::{CartesianState, StateDerivative};
use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Sum coefficient/rate products in their tableau order.
pub(crate) fn wide_weighted_sum(terms: impl IntoIterator<Item = (f64, f64)>) -> Wide {
    terms
        .into_iter()
        .fold(Wide::from(0.0), |sum, (weight, rate)| {
            sum + Wide::from(weight) * Wide::from(rate)
        })
}

/// Retry an overflowing stage through the state update, including the base.
pub(crate) fn recover_step_component(
    value: f64,
    base: f64,
    h: f64,
    terms: impl IntoIterator<Item = (f64, f64)>,
) -> f64 {
    recover_scaled_step_component(value, base, h, 1.0, terms)
}

pub(crate) fn recover_weighted_step_component(
    base: f64,
    h: f64,
    divisor: f64,
    sum: f64,
    terms: impl Iterator<Item = (f64, f64)> + Clone,
) -> f64 {
    let native = base + sum * (h / divisor);
    if divisor == 1.0
        && h.abs() > 1.0
        && sum.abs() < f64::MIN_POSITIVE
        && terms.clone().any(|(w, rate)| {
            w != 0.0 && w.abs() != 1.0 && rate != 0.0 && (w * rate).abs() < f64::MIN_POSITIVE
        })
    {
        // The step can magnify discarded bits in subnormal weighted rates.
        exact_step_component(base, h, 1.0, terms)
    } else {
        recover_scaled_step_component(native, base, h, divisor, terms)
    }
}

/// RK4 divides the step by two or six before multiplying the stage sum.
/// A subnormal quotient can lose significant bits or vanish entirely.
pub(crate) fn recover_scaled_step_component(
    value: f64,
    base: f64,
    h: f64,
    divisor: f64,
    terms: impl IntoIterator<Item = (f64, f64)>,
) -> f64 {
    if value.is_finite() && (divisor == 1.0 || (h / divisor).is_normal()) {
        value
    } else {
        exact_step_component(base, h, divisor, terms)
    }
}

fn exact_step_component(
    base: f64,
    h: f64,
    divisor: f64,
    terms: impl IntoIterator<Item = (f64, f64)>,
) -> f64 {
    // An intermediate may exceed the final value by many orders of
    // magnitude. Preserve every bit through cancellation and division.
    let exact = || {
        let mut sum = BigRational::from_float(0.0)?;
        for (weight, rate) in terms {
            sum += BigRational::from_float(weight)? * BigRational::from_float(rate)?;
        }
        let step = BigRational::from_float(h)? / BigRational::from_float(divisor)?;
        (BigRational::from_float(base)? + step * sum).to_f64()
    };
    exact().unwrap_or(f64::NAN)
}

pub(crate) enum StepFailure {
    StateRange,
    Derivative(PropagationError),
}

impl From<PropagationError> for StepFailure {
    fn from(error: PropagationError) -> Self {
        Self::Derivative(error)
    }
}

impl From<StepFailure> for PropagationError {
    fn from(error: StepFailure) -> Self {
        match error {
            StepFailure::StateRange => {
                Self::NumericalFailure("Runge-Kutta stage state not finite".into())
            }
            StepFailure::Derivative(error) => error,
        }
    }
}

fn check_stage_state(state: &CartesianState) -> Result<(), StepFailure> {
    if !state.epoch_tdb_seconds.is_finite()
        || state
            .position_km
            .iter()
            .chain(state.velocity_km_s.iter())
            .any(|x| !x.is_finite())
    {
        return Err(StepFailure::StateRange);
    }
    Ok(())
}

fn checked_derivative(
    rhs: &dyn DynamicsModel,
    state: &CartesianState,
    ctx: &PropagationContext,
    evaluations: &mut u32,
) -> Result<StateDerivative, StepFailure> {
    check_stage_state(state)?;
    *evaluations += 1;
    let rate = rhs.derivative(state, ctx)?;
    if !rate
        .dpos_km_s
        .iter()
        .chain(rate.dvel_km_s2.iter())
        .all(|x| x.is_finite())
    {
        return Err(PropagationError::NumericalFailure(
            "Runge-Kutta stage derivative not finite".into(),
        )
        .into());
    }
    Ok(rate)
}

/// Right-hand-side equations of motion `d/dt [r; v] = f(t, [r, v])` for
/// numerical orbit integration.
///
/// Implementations provide state derivatives for a given [`CartesianState`] and
/// [`PropagationContext`], such as
/// [`OrbitalDynamics`](crate::astro::propagator::dynamics::OrbitalDynamics)
/// querying configured force models.
pub trait DynamicsModel: Send + Sync {
    /// Evaluates the state derivative for a given [`CartesianState`] and
    /// [`PropagationContext`].
    ///
    /// Assigns position derivative `dpos_km_s` from velocity in km/s and
    /// velocity derivative `dvel_km_s2` from force model acceleration in km/s²,
    /// returning [`PropagationError`] on force evaluation failure.
    fn derivative(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<StateDerivative, PropagationError>;
}

/// Numerical integrator interface for advancing Cartesian orbital states across
/// time intervals in TDB seconds.
///
/// Implementations such as [`RK4`] and [`DP54`] advance an initial state to a
/// target epoch using equations of motion specified by a [`DynamicsModel`].
pub trait Integrator: Send + Sync {
    /// Integrates equations of motion `rhs` from `initial.epoch_tdb_seconds` to
    /// `t_end_seconds` in TDB.
    ///
    /// Supports forward and backward integration, validates finite epochs and
    /// step options, and returns [`PropagationError::MaxStepsExceeded`] if the
    /// step count reaches `opts.max_steps`.
    fn propagate(
        &self,
        initial: CartesianState,
        t_end_seconds: f64,
        rhs: &dyn DynamicsModel,
        ctx: &PropagationContext,
        opts: &IntegratorOptions,
    ) -> Result<PropagationResult, PropagationError>;
}

/// Run one integration with its own UT1 departure record: the result's
/// [`PropagationResult::ut1_degraded`] is the first departure a force model
/// recorded during it, and the departure is passed back to `ctx` whether the
/// integration succeeds or fails.
pub(crate) fn with_ut1_departure_record(
    ctx: &PropagationContext,
    integrate: impl FnOnce(&PropagationContext) -> Result<PropagationResult, PropagationError>,
) -> Result<PropagationResult, PropagationError> {
    let run_ctx = ctx.with_fresh_departure_record();
    let result = integrate(&run_ctx);
    let departure = run_ctx.ut1_departure();
    ctx.merge_departure(departure);
    result.map(|mut result| {
        result.ut1_degraded = departure;
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::propagator::IntegrationMethod;

    struct UnusedDynamics;

    impl DynamicsModel for UnusedDynamics {
        fn derivative(
            &self,
            _: &CartesianState,
            _: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            unreachable!("method validation precedes integration");
        }
    }

    #[test]
    fn direct_integrators_validate_explicit_method() {
        let state = CartesianState::new(0.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let context = PropagationContext::new();
        let methods: [(&dyn Integrator, IntegrationMethod); 2] = [
            (&RK4, IntegrationMethod::RungeKutta4),
            (&DP54, IntegrationMethod::DormandPrince54),
        ];
        for (integrator, method) in methods {
            let mut options = IntegratorOptions {
                method: Some(method),
                ..Default::default()
            };
            assert!(integrator
                .propagate(state, 0.0, &UnusedDynamics, &context, &options)
                .is_ok());
            options.method = Some(IntegrationMethod::DormandPrince853);
            assert!(matches!(
                integrator.propagate(state, 0.0, &UnusedDynamics, &context, &options),
                Err(PropagationError::InvalidInput(_))
            ));
        }
    }
}
