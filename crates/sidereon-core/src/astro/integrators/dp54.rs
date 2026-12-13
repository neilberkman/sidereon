use crate::astro::error::PropagationError;
use crate::astro::integrators::tableau::DP54Tableau;
use crate::astro::integrators::{
    checked_derivative, recover_weighted_step_component, wide_weighted_sum,
    with_ut1_departure_record, DynamicsModel, Integrator, StepFailure,
};
use crate::astro::math::wide::{norm_sq, Real, Wide};
use crate::astro::propagator::api::{
    validate_adaptive_integrator_options, validate_integrator_epoch, IntegratorOptions,
    PropagationContext,
};
use crate::astro::propagator::controller::PIController;
use crate::astro::propagator::dense_output::{DenseOutput, DenseSegment};
use crate::astro::propagator::result::{
    validate_propagation_result, PropagationPoint, PropagationResult, PropagationStats,
};
use crate::astro::state::{CartesianState, StateDerivative};
use nalgebra::Vector3;

/// Adaptive Dormand-Prince 5(4) integrator for Cartesian-state propagation.
///
/// [`Integrator::propagate`] uses the embedded [`DP54Tableau`] pair to compute
/// fifth-order position and velocity updates with a fourth-order error
/// estimate, reuses the endpoint derivative through FSAL, and adjusts signed
/// steps with a PI controller configured for order 5. It validates adaptive
/// tolerances and finite TDB epochs, supports forward and backward spans, and
/// can return [`DenseOutput`] segments for accepted steps when requested.
pub struct DP54;

impl Integrator for DP54 {
    fn propagate(
        &self,
        initial: CartesianState,
        t_end_seconds: f64,
        rhs: &dyn DynamicsModel,
        ctx: &PropagationContext,
        opts: &IntegratorOptions,
    ) -> Result<PropagationResult, PropagationError> {
        use crate::astro::propagator::IntegrationMethod;
        if !matches!(
            opts.method,
            None | Some(IntegrationMethod::Automatic | IntegrationMethod::DormandPrince54)
        ) {
            return Err(PropagationError::InvalidInput(
                "integrator_options.method does not select DP54".into(),
            ));
        }
        with_ut1_departure_record(ctx, |ctx| {
            self.integrate(initial, t_end_seconds, rhs, ctx, opts)
        })
    }
}

impl DP54 {
    fn integrate(
        &self,
        initial: CartesianState,
        t_end_seconds: f64,
        rhs: &dyn DynamicsModel,
        ctx: &PropagationContext,
        opts: &IntegratorOptions,
    ) -> Result<PropagationResult, PropagationError> {
        validate_adaptive_integrator_options(opts)?;
        validate_integrator_epoch(initial.epoch_tdb_seconds, "initial.epoch_tdb_seconds")?;
        validate_integrator_epoch(t_end_seconds, "t_end_seconds")?;

        let dt_target = t_end_seconds - initial.epoch_tdb_seconds;
        let target_abs = dt_target.abs();
        if target_abs == 0.0 {
            let point = PropagationPoint {
                epoch_tdb_seconds: initial.epoch_tdb_seconds,
                position_km: initial.position_array(),
                velocity_km_s: initial.velocity_array(),
            };
            let mut points = vec![point.clone()];
            if !opts.dense_output {
                points.push(point);
            }
            let dense = if opts.dense_output {
                Some(DenseOutput {
                    segments: Vec::new(),
                })
            } else {
                None
            };

            return validate_propagation_result(PropagationResult {
                final_state: initial,
                points,
                events: Vec::new(),
                stats: PropagationStats {
                    accepted_steps: 0,
                    rejected_steps: 0,
                    evaluations: 0,
                },
                dense,
                ut1_degraded: None,
            });
        }

        let tableau = DP54Tableau::default();
        let controller = PIController {
            order: 5.0,
            ..PIController::default()
        };

        let mut state = initial;
        let mut t = initial.epoch_tdb_seconds;
        let sign = dt_target.signum();

        let mut h = crate::validate::clamp_magnitude(
            opts.initial_step.min(target_abs) * sign,
            opts.max_step,
        );
        let mut steps_accepted = 0;
        let mut steps_rejected = 0;
        let mut evals = 0;
        let mut points = Vec::new();
        let mut dense_segments = Vec::new();

        points.push(PropagationPoint {
            epoch_tdb_seconds: t,
            position_km: state.position_array(),
            velocity_km_s: state.velocity_array(),
        });

        // FSAL: k1
        let mut k1 = checked_derivative(rhs, &state, ctx, &mut evals)?;

        while (t - initial.epoch_tdb_seconds).abs() < target_abs {
            if steps_accepted + steps_rejected >= opts.max_steps {
                return Err(PropagationError::MaxStepsExceeded);
            }

            let mut h_step = h;
            if (t + h_step - initial.epoch_tdb_seconds).abs() > target_abs {
                h_step = t_end_seconds - t;
            }

            // Step using DP54
            let step_ctx = DP54StepContext {
                rhs,
                ctx,
                tableau: &tableau,
                options: opts,
                capture_stages: opts.dense_output,
            };
            let step_res = match self.step(state, h_step, k1, &step_ctx, &mut evals) {
                Ok(step) => step,
                Err(StepFailure::StateRange) => {
                    h = controller.next_step(h_step, f64::MAX);
                    if h.abs() < opts.min_step || t + h == t {
                        return Err(StepFailure::StateRange.into());
                    }
                    steps_rejected += 1;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            let err = step_res.error;

            if err <= 1.0 {
                // Accepted
                if opts.dense_output {
                    if let Some(stages) = step_res.stages {
                        let ks_array: [StateDerivative; 7] = stages.try_into().map_err(|_| {
                            PropagationError::NumericalFailure(
                                "Failed to capture RK stages".to_string(),
                            )
                        })?;
                        dense_segments.push(DenseSegment::from_dp54_stages(
                            t,
                            h_step,
                            state,
                            step_res.next_state,
                            &ks_array,
                        ));
                    }
                }

                state = step_res.next_state;
                t += h_step;
                k1 = step_res.k_fsal; // FSAL
                steps_accepted += 1;

                if opts.dense_output {
                    points.push(PropagationPoint {
                        epoch_tdb_seconds: t,
                        position_km: state.position_array(),
                        velocity_km_s: state.velocity_array(),
                    });
                }

                h = crate::validate::clamp_magnitude(
                    controller.next_step(h_step, err),
                    opts.max_step,
                );
            } else {
                steps_rejected += 1;
                h = crate::validate::clamp_magnitude(
                    controller.next_step(h_step, err),
                    opts.max_step,
                );

                if h.abs() < opts.min_step {
                    return Err(PropagationError::NumericalFailure(
                        "Step size too small".to_string(),
                    ));
                }
            }
        }

        if !opts.dense_output {
            points.push(PropagationPoint {
                epoch_tdb_seconds: t,
                position_km: state.position_array(),
                velocity_km_s: state.velocity_array(),
            });
        }

        let dense = if opts.dense_output {
            Some(DenseOutput {
                segments: dense_segments,
            })
        } else {
            None
        };

        validate_propagation_result(PropagationResult {
            final_state: state,
            points,
            events: Vec::new(),
            stats: PropagationStats {
                accepted_steps: steps_accepted,
                rejected_steps: steps_rejected,
                evaluations: evals,
            },
            dense,
            ut1_degraded: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingDynamics<'a> {
        calls: &'a AtomicUsize,
    }

    impl DynamicsModel for CountingDynamics<'_> {
        fn derivative(
            &self,
            state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(StateDerivative {
                dpos_km_s: state.velocity_km_s,
                dvel_km_s2: Vector3::zeros(),
            })
        }
    }

    struct CountingOscillator<'a> {
        calls: &'a AtomicUsize,
    }

    impl DynamicsModel for CountingOscillator<'_> {
        fn derivative(
            &self,
            state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(StateDerivative {
                dpos_km_s: state.velocity_km_s,
                dvel_km_s2: -state.position_km,
            })
        }
    }

    fn initial_state() -> CartesianState {
        CartesianState {
            epoch_tdb_seconds: 0.0,
            position_km: Vector3::new(7000.0, 0.0, 0.0),
            velocity_km_s: Vector3::new(0.0, 7.5, 0.0),
        }
    }

    #[test]
    fn rejects_invalid_tolerances_before_derivative_evaluation() {
        let cases = [
            ("abs_tol", "not positive", -1.0, 1.0e-12),
            ("abs_tol", "not positive", 0.0, 1.0e-12),
            ("abs_tol", "not finite", f64::NAN, 1.0e-12),
            ("rel_tol", "not positive", 1.0e-9, -1.0),
            ("rel_tol", "not positive", 1.0e-9, 0.0),
            ("rel_tol", "not finite", 1.0e-9, f64::NAN),
        ];

        for (field, reason, abs_tol, rel_tol) in cases {
            let calls = AtomicUsize::new(0);
            let dynamics = CountingDynamics { calls: &calls };
            let ctx = PropagationContext::default();
            let opts = IntegratorOptions {
                abs_tol,
                rel_tol,
                ..IntegratorOptions::default()
            };

            let error = DP54
                .propagate(initial_state(), 60.0, &dynamics, &ctx, &opts)
                .expect_err("invalid DP54 tolerance must fail validation");

            assert_invalid_input(error, field, reason);
            assert_eq!(
                calls.load(Ordering::SeqCst),
                0,
                "invalid {field} must be rejected before integration starts"
            );
        }
    }

    #[test]
    fn rejects_non_finite_epochs_before_derivative_evaluation() {
        let base = initial_state();
        let mut nan_initial = base;
        nan_initial.epoch_tdb_seconds = f64::NAN;
        let mut infinite_initial = base;
        infinite_initial.epoch_tdb_seconds = f64::INFINITY;
        let cases = [
            (nan_initial, 60.0, "initial.epoch_tdb_seconds"),
            (infinite_initial, 60.0, "initial.epoch_tdb_seconds"),
            (base, f64::NAN, "t_end_seconds"),
            (base, f64::INFINITY, "t_end_seconds"),
        ];

        for (initial, t_end_seconds, field) in cases {
            let calls = AtomicUsize::new(0);
            let dynamics = CountingDynamics { calls: &calls };
            let ctx = PropagationContext::default();
            let opts = IntegratorOptions::default();

            let error = DP54
                .propagate(initial, t_end_seconds, &dynamics, &ctx, &opts)
                .expect_err("non-finite DP54 epoch must fail validation");

            assert_invalid_input(error, field, "not finite");
            assert_eq!(
                calls.load(Ordering::SeqCst),
                0,
                "non-finite {field} must be rejected before integration starts"
            );
        }
    }

    #[test]
    fn accepts_positive_tolerances() {
        let calls = AtomicUsize::new(0);
        let dynamics = CountingDynamics { calls: &calls };
        let ctx = PropagationContext::default();
        let opts = IntegratorOptions {
            abs_tol: 1.0e-9,
            rel_tol: 1.0e-12,
            initial_step: 10.0,
            ..IntegratorOptions::default()
        };

        let result = DP54
            .propagate(initial_state(), 60.0, &dynamics, &ctx, &opts)
            .expect("positive DP54 tolerances must remain valid");

        assert_eq!(result.final_state.epoch_tdb_seconds, 60.0);
        assert!(calls.load(Ordering::SeqCst) > 0);
    }

    #[test]
    fn zero_duration_returns_initial_state_without_derivative_evaluation() {
        let calls = AtomicUsize::new(0);
        let dynamics = CountingDynamics { calls: &calls };
        let ctx = PropagationContext::default();
        let opts = IntegratorOptions::default();
        let initial = initial_state();

        let result = DP54
            .propagate(initial, initial.epoch_tdb_seconds, &dynamics, &ctx, &opts)
            .expect("zero-duration propagation should return the initial state");

        assert_eq!(result.final_state, initial);
        assert_eq!(result.stats.accepted_steps, 0);
        assert_eq!(result.stats.rejected_steps, 0);
        assert_eq!(result.stats.evaluations, 0);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn zero_duration_rejects_non_finite_initial_state_output() {
        let calls = AtomicUsize::new(0);
        let dynamics = CountingDynamics { calls: &calls };
        let ctx = PropagationContext::default();
        let opts = IntegratorOptions::default();
        let mut initial = initial_state();
        initial.position_km.x = f64::INFINITY;

        let error = DP54
            .propagate(initial, initial.epoch_tdb_seconds, &dynamics, &ctx, &opts)
            .expect_err("zero-duration non-finite output must be rejected");

        assert_numerical_failure(error, "final_state.position_km", "not finite");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn rejected_steps_count_every_derivative_evaluation() {
        let calls = AtomicUsize::new(0);
        let dynamics = CountingOscillator { calls: &calls };
        let ctx = PropagationContext::default();
        let opts = IntegratorOptions {
            abs_tol: 1.0e-12,
            rel_tol: 1.0e-12,
            initial_step: 1.0,
            max_step: 1.0,
            min_step: 1.0e-15,
            ..IntegratorOptions::default()
        };
        let initial = CartesianState {
            epoch_tdb_seconds: 0.0,
            position_km: Vector3::new(1.0, 0.0, 0.0),
            velocity_km_s: Vector3::new(0.0, 1.0, 0.0),
        };

        let result = DP54
            .propagate(initial, 1.0, &dynamics, &ctx, &opts)
            .expect("tight oscillator propagation should recover after rejected steps");

        assert!(
            result.stats.rejected_steps > 0,
            "test setup must force at least one rejected step"
        );
        assert_eq!(
            result.stats.evaluations,
            calls.load(Ordering::SeqCst) as u32
        );
        assert_eq!(
            result.stats.evaluations,
            1 + 6 * (result.stats.accepted_steps + result.stats.rejected_steps)
        );
    }

    fn assert_invalid_input(error: PropagationError, field: &str, reason: &str) {
        match error {
            PropagationError::InvalidInput(message) => {
                assert!(message.contains(field), "{message}");
                assert!(message.contains(reason), "{message}");
            }
            other => panic!("expected invalid propagation input for {field}, got {other:?}"),
        }
    }

    fn assert_numerical_failure(error: PropagationError, field: &str, reason: &str) {
        match error {
            PropagationError::NumericalFailure(message) => {
                assert!(message.contains(field), "{message}");
                assert!(message.contains(reason), "{message}");
            }
            other => panic!("expected numerical failure for {field}, got {other:?}"),
        }
    }
}

struct DP54Step {
    next_state: CartesianState,
    k_fsal: StateDerivative,
    error: f64,
    stages: Option<Vec<StateDerivative>>,
}

/// Per-step invariants shared across every Dormand-Prince stage evaluation:
/// the dynamics model, propagation context, Butcher tableau, and whether to
/// retain the intermediate stages for dense output.
#[derive(Clone, Copy)]
struct DP54StepContext<'a> {
    rhs: &'a dyn DynamicsModel,
    ctx: &'a PropagationContext,
    tableau: &'a DP54Tableau,
    options: &'a IntegratorOptions,
    capture_stages: bool,
}

impl DP54 {
    fn step(
        &self,
        state: CartesianState,
        h: f64,
        k1: StateDerivative,
        step_ctx: &DP54StepContext,
        evaluations: &mut u32,
    ) -> Result<DP54Step, StepFailure> {
        let DP54StepContext {
            rhs,
            ctx,
            tableau,
            options,
            capture_stages,
        } = *step_ctx;
        let mut ks = Vec::with_capacity(7);
        ks.push(k1);

        for i in 1..6 {
            let weights = &tableau.a[i][..i];
            let stage_state = advance(
                state,
                state.epoch_tdb_seconds + h * tableau.c[i],
                h,
                &ks,
                weights,
                weighted_derivative(&ks, weights),
            );
            ks.push(checked_derivative(rhs, &stage_state, ctx, evaluations)?);
        }

        let fifth = weighted_derivative(&ks, &tableau.b5);
        let next_state = advance(
            state,
            state.epoch_tdb_seconds + h,
            h,
            &ks,
            &tableau.b5,
            fifth,
        );

        let k_fsal = checked_derivative(rhs, &next_state, ctx, evaluations)?;
        ks.push(k_fsal);

        let fourth = weighted_derivative(&ks, &tableau.b4);
        let error_ratio =
            |fifth, fourth, initial, next, rate: fn(&StateDerivative, usize) -> f64| {
                dp54_error_ratio((fifth - fourth) * h, initial, next, options, || {
                    std::array::from_fn(|axis| {
                        let weighted = |weights: &[f64]| {
                            wide_weighted_sum(
                                weights.iter().zip(&ks).map(|(&w, k)| (w, rate(k, axis))),
                            )
                        };
                        (weighted(&tableau.b5) - weighted(&tableau.b4)) * Wide::from(h)
                    })
                })
            };
        let r_error = error_ratio(
            fifth.dpos_km_s,
            fourth.dpos_km_s,
            state.position_km,
            next_state.position_km,
            |k, axis| k.dpos_km_s[axis],
        )?;
        let v_error = error_ratio(
            fifth.dvel_km_s2,
            fourth.dvel_km_s2,
            state.velocity_km_s,
            next_state.velocity_km_s,
            |k, axis| k.dvel_km_s2[axis],
        )?;

        let stages = if capture_stages { Some(ks) } else { None };

        Ok(DP54Step {
            next_state,
            k_fsal,
            error: r_error.max(v_error),
            stages,
        })
    }
}

fn weighted_derivative(stages: &[StateDerivative], weights: &[f64]) -> StateDerivative {
    let mut position = Vector3::zeros();
    let mut velocity = Vector3::zeros();
    for (stage, &weight) in stages.iter().zip(weights) {
        position += stage.dpos_km_s * weight;
        velocity += stage.dvel_km_s2 * weight;
    }
    StateDerivative {
        dpos_km_s: position,
        dvel_km_s2: velocity,
    }
}

fn advance(
    state: CartesianState,
    epoch: f64,
    h: f64,
    stages: &[StateDerivative],
    weights: &[f64],
    sum: StateDerivative,
) -> CartesianState {
    let advance =
        |base: Vector3<f64>, rate_sum: Vector3<f64>, rate: fn(&StateDerivative, usize) -> f64| {
            Vector3::from(std::array::from_fn(|axis| {
                let terms = weights.iter().zip(stages).map(|(&w, k)| (w, rate(k, axis)));
                recover_weighted_step_component(base[axis], h, 1.0, rate_sum[axis], terms)
            }))
        };
    CartesianState {
        epoch_tdb_seconds: epoch,
        position_km: advance(state.position_km, sum.dpos_km_s, |k, axis| {
            k.dpos_km_s[axis]
        }),
        velocity_km_s: advance(state.velocity_km_s, sum.dvel_km_s2, |k, axis| {
            k.dvel_km_s2[axis]
        }),
    }
}

pub(crate) fn dp54_error_ratio(
    error: Vector3<f64>,
    initial: Vector3<f64>,
    next: Vector3<f64>,
    opts: &IntegratorOptions,
    wide_error: impl FnOnce() -> [Wide; 3],
) -> Result<f64, PropagationError> {
    let norm = error.norm();
    let scale = opts.abs_tol + initial.norm().max(next.norm()) * opts.rel_tol;
    let squared_error_underflows = norm < f64::MIN_POSITIVE.sqrt() && error != Vector3::zeros();
    let ratio = if norm.is_finite() && scale.is_finite() && !squared_error_underflows {
        norm / scale
    } else {
        let start = norm_sq(<[f64; 3]>::from(initial).map(Wide::from)).sqrt();
        let end = norm_sq(<[f64; 3]>::from(next).map(Wide::from)).sqrt();
        let largest = if end.is_zero() || (start / end).to_f64() > 1.0 {
            start
        } else {
            end
        };
        let scale = Wide::from(opts.abs_tol) + largest * Wide::from(opts.rel_tol);
        (norm_sq(wide_error()).sqrt() / scale).to_f64()
    };
    // Finite rates and a positive tolerance can still produce a ratio
    // above MAX. Both values select the controller's minimum step factor.
    if ratio == f64::INFINITY {
        Ok(f64::MAX)
    } else if ratio.is_finite() {
        Ok(ratio)
    } else {
        Err(PropagationError::NumericalFailure(
            "integration step error not finite".into(),
        ))
    }
}
