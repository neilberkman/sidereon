//! State transition and sensitivity matrices by variational equations.
//!
//! With the state `y = [r, v]` and force-model parameters `p`, the state
//! transition matrix `Phi(t) = d y(t) / d y(t0)` and the sensitivity matrix
//! `S(t) = d y(t) / d p` obey (Montenbruck & Gill, "Satellite Orbits",
//! section 7.2)
//!
//! ```text
//! d Phi / dt = A Phi,        Phi(t0) = I
//! d S / dt   = A S + B,      S(t0)   = 0
//!
//!     | 0        I       |        | 0       |
//! A = | da/dr    da/dv   |    B = | da/dp   |
//! ```
//!
//! where `a` is the acceleration. [`propagate_variational`] integrates these
//! equations together with the trajectory. DP54 and RK4 take `da/dr` and
//! `da/dv` from [`ForceModel::acceleration_partials`] and `da/dp` from
//! [`ForceModel::parameter_partials`]; Dormand–Prince 8(5,3) takes them from
//! the force models' SI evaluation. No perturbed trajectory is propagated.
//!
//! # Integration
//!
//! The trajectory and the matrices advance with the same Runge-Kutta stages
//! and the same step. Adaptive step control uses the Cartesian trajectory
//! and advances the matrices as secondary equations. DP853 interpolates both
//! on the same accepted steps.
//!
//! # Time argument
//!
//! The equations of motion of an Earth satellite are integrated with
//! Terrestrial Time as the time argument (IERS Conventions 2010, chapter 10).
//! Each requested [`VariationalEpoch`] gives the TT elapsed since the initial
//! epoch, and the integration covers exactly that many SI seconds, carried as
//! seconds elapsed so the length of every step is exact. The force models
//! receive TDB, as [`ForceModel::acceleration`] specifies: at a requested
//! epoch its own TDB, and between two requested epochs the earlier one's TDB
//! advanced by the elapsed TT and by the change of TDB - TT
//! ([`tdb_minus_tt_seconds`](crate::astro::time::scales::tdb_minus_tt_seconds)), kept within the two epochs' TDB. Dormand–Prince
//! 8(5,3) evaluates its SI forces at split TT and maps TDB the same way
//! across each arc, from its first to its last epoch. Its initial step
//! selection, as in Hipparchus, probes the derivative one trial step ahead,
//! possibly past the arc's last epoch, at that instant's own TDB. If the
//! force models fail there, for example outside the coverage of an
//! Earth-orientation provider or an ephemeris, the probe is taken at the last
//! epoch, so an arc inside the coverage can still be propagated.

use crate::astro::constants::MU_EARTH;
use crate::astro::error::PropagationError;
use crate::astro::forces::si::{
    cartesian_tolerances, EclipseDetectors, Evaluation, ParameterUnits,
};
use crate::astro::forces::ForceModel;
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::integrators::dp54::dp54_error_ratio;
use crate::astro::integrators::dp853_events::EclipseEvents;
use crate::astro::integrators::tableau::DP54Tableau;
use crate::astro::integrators::{
    recover_step_component, recover_weighted_step_component, wide_weighted_sum,
    with_ut1_departure_record, Probe, StepFailure,
};
use crate::astro::math::wide::Wide;
use crate::astro::propagator::api::{
    check_method_options, validate_integrator_epoch, IntegrationMethod, IntegratorOptions,
    PropagationContext,
};
use crate::astro::propagator::controller::PIController;
use crate::astro::propagator::dense_output::{DenseOutput, DenseSegment};
use crate::astro::propagator::numerical::IntegratorKind;
use crate::astro::propagator::result::{
    validate_propagation_result, PropagationPoint, PropagationResult, PropagationStats,
};
use crate::astro::propagator::tt::{TtAnchor, TtEpochMap, TtSegment};
use crate::astro::state::{CartesianState, StateDerivative};
use crate::constants::M_PER_KM;
use nalgebra::{Matrix6, Matrix6xX, Vector3};

/// Largest accepted difference, s, between a [`VariationalEpoch`]'s TDB
/// advance from the initial epoch and its elapsed TT once the change of
/// TDB - TT is removed, beyond the rounding of the TDB seconds. Epochs taken
/// from one instant on both scales differ by the rounding alone; TDB from
/// another realisation of TDB - TT differs by microseconds. A larger
/// difference means the two do not name the same instant.
const EPOCH_CONSISTENCY_S: f64 = 1.0e-3;

/// The failure of a Dormand–Prince 8(5,3) evaluation whose state, force
/// terms or their sum leave the binary64 range in metres where the kilometre
/// evaluation stays finite. `System::dp853` restarts its arc on the
/// kilometre Dormand–Prince 5(4) path on it.
const SI_SCALING_OVERFLOW: &str = "SI scaling leaves the binary64 range";

/// A force model with the parameter values to evaluate it at and the
/// parameters whose sensitivity is integrated.
#[derive(Clone, Copy)]
pub struct VariationalEquations<'a> {
    /// Force model supplying the acceleration and its partial derivatives.
    pub force: &'a dyn ForceModel,
    /// One value per entry of [`ForceModel::parameters`] of `force`, in the
    /// same order.
    pub parameters: &'a [f64],
    /// Indices into `parameters` of the parameters whose columns form
    /// [`VariationalState::sensitivity`], in column order.
    pub sensitivity_parameters: &'a [usize],
}

/// A requested epoch of [`propagate_variational`], on both time scales the
/// propagation uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariationalEpoch {
    /// TDB seconds past J2000: the epoch of the returned state, and the
    /// epoch the force models receive there.
    pub tdb_j2000_s: f64,
    /// TT seconds elapsed since the initial epoch: how far the equations of
    /// motion are integrated.
    pub elapsed_tt_s: f64,
}

impl VariationalEpoch {
    /// The TDB epoch `tdb_j2000_s` of a propagation from
    /// `initial_tdb_j2000_s`, with the elapsed TT formed as
    /// `(tdb_j2000_s - initial_tdb_j2000_s) - (tdb_minus_tt(tt_target) - tdb_minus_tt(tt_initial))`
    /// so no rounded absolute TT values are subtracted.
    pub fn from_tdb_seconds(initial_tdb_j2000_s: f64, tdb_j2000_s: f64) -> Self {
        let (epoch_map, _) = TtEpochMap::from_initial_tdb(initial_tdb_j2000_s);
        let anchor = epoch_map.anchor_for_tdb(tdb_j2000_s);
        Self {
            tdb_j2000_s: anchor.tdb,
            elapsed_tt_s: anchor.elapsed,
        }
    }
}

/// A propagated state with its partial derivatives.
#[derive(Debug, Clone, PartialEq)]
pub struct VariationalState {
    /// The propagated state, at the requested TDB epoch.
    pub state: CartesianState,
    /// `d [r, v](t) / d [r, v](t0)`: rows and columns in the order
    /// `[r_x, r_y, r_z, v_x, v_y, v_z]`, km and km/s.
    pub state_transition: Matrix6<f64>,
    /// `d [r, v](t) / d p`: one column per entry of
    /// [`VariationalEquations::sensitivity_parameters`], km and km/s per unit
    /// of the parameter.
    pub sensitivity: Matrix6xX<f64>,
}

/// Propagate a state, its state transition matrix and its parameter
/// sensitivities to each of `epochs`.
///
/// `initial.epoch_tdb_seconds` is the initial epoch in TDB. The state is
/// integrated for each epoch's [`VariationalEpoch::elapsed_tt_s`] (see the
/// module documentation, "Time argument") and returned at its
/// [`VariationalEpoch::tdb_j2000_s`]. The epochs are sampled as
/// [`StatePropagator::ephemeris_with_context`](crate::astro::propagator::StatePropagator::ephemeris_with_context)
/// samples them: Dormand–Prince 8(5,3) integrates each run of epochs in one
/// direction as one arc and interpolates within its steps, while DP54 and
/// RK4 step from one requested epoch to the next. The matrices are
/// accumulated from the initial epoch throughout: every returned matrix is
/// relative to `initial`. An epoch at the current elapsed time returns the
/// current values.
///
/// Force models that read Earth orientation record a departure from the UT1
/// table in `ctx`, as in any propagation.
///
/// # Errors
///
/// [`PropagationError::InvalidInput`] for a non-finite initial state, epoch
/// or parameter value, an epoch whose TDB and elapsed TT name different
/// instants, invalid integrator options, a parameter slice of the wrong
/// length or a sensitivity index outside it; the force model's own errors;
/// and [`PropagationError::NumericalFailure`] when a state, an intermediate
/// state of a step or a partial derivative is not finite.
pub fn propagate_variational(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
) -> Result<Vec<VariationalState>, PropagationError> {
    propagate_variational_impl(initial, epochs, equations, integrator, options, ctx, true)
}

pub(super) fn propagate_anchored_variational(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
) -> Result<Vec<VariationalState>, PropagationError> {
    propagate_variational_impl(initial, epochs, equations, integrator, options, ctx, false)
}

fn propagate_variational_impl(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
    check_epoch_consistency: bool,
) -> Result<Vec<VariationalState>, PropagationError> {
    let columns = 6 + equations.sensitivity_parameters.len();
    let mut states = Vec::with_capacity(epochs.len());
    propagate(
        initial,
        epochs,
        equations,
        integrator,
        options,
        ctx,
        columns,
        check_epoch_consistency,
        |augmented, epoch| {
            states.push(augmented.to_variational_state(epoch)?);
            Ok(())
        },
    )?;
    Ok(states)
}

/// The trajectory of [`propagate_variational`] without its matrices: the
/// same steps and the same states, at the cost of the trajectory alone.
pub(crate) fn propagate_trajectory(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
) -> Result<Vec<CartesianState>, PropagationError> {
    propagate_trajectory_impl(initial, epochs, equations, integrator, options, ctx, true)
}

pub(super) fn propagate_anchored_trajectory(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
) -> Result<Vec<CartesianState>, PropagationError> {
    propagate_trajectory_impl(initial, epochs, equations, integrator, options, ctx, false)
}

fn propagate_trajectory_impl(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
    check_epoch_consistency: bool,
) -> Result<Vec<CartesianState>, PropagationError> {
    let mut states = Vec::with_capacity(epochs.len());
    propagate(
        initial,
        epochs,
        equations,
        integrator,
        options,
        ctx,
        0,
        check_epoch_consistency,
        |augmented, epoch| {
            states.push(augmented.to_state(epoch)?);
            Ok(())
        },
    )?;
    Ok(states)
}

pub(super) fn integration_method(
    kind: IntegratorKind,
    options: &IntegratorOptions,
) -> IntegrationMethod {
    match (options.method, kind) {
        (None | Some(IntegrationMethod::Automatic), IntegratorKind::Rk4) => {
            IntegrationMethod::RungeKutta4
        }
        (None, IntegratorKind::Dp54) => IntegrationMethod::DormandPrince54,
        (Some(IntegrationMethod::Automatic), IntegratorKind::Dp54) => {
            IntegrationMethod::DormandPrince853
        }
        (Some(method), _) => method,
    }
}

/// The method `kind` and `options` select, once its option checks pass.
pub(crate) fn checked_integration_method(
    kind: IntegratorKind,
    options: &IntegratorOptions,
) -> Result<IntegrationMethod, PropagationError> {
    let method = integration_method(kind, options);
    check_method_options(method, options)?;
    Ok(method)
}

/// Validate the inputs, then step through `epochs` with `columns` matrix
/// columns (zero for the trajectory alone), handing each requested state to
/// `emit`.
#[allow(clippy::too_many_arguments)]
fn propagate(
    initial: CartesianState,
    epochs: &[VariationalEpoch],
    equations: &VariationalEquations<'_>,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
    columns: usize,
    check_epoch_consistency: bool,
    mut emit: impl FnMut(&Augmented, f64) -> Result<(), PropagationError>,
) -> Result<(), PropagationError> {
    let integrator = checked_integration_method(integrator, options)?;
    validate_integrator_epoch(initial.epoch_tdb_seconds, "initial.epoch_tdb_seconds")?;
    for value in initial
        .position_km
        .iter()
        .chain(initial.velocity_km_s.iter())
    {
        if !value.is_finite() {
            return Err(PropagationError::InvalidInput(
                "initial state not finite".to_string(),
            ));
        }
    }
    let parameter_count = equations.force.parameter_count();
    if equations.parameters.len() != parameter_count {
        return Err(PropagationError::InvalidInput(format!(
            "force model takes {parameter_count} parameter values, got {}",
            equations.parameters.len()
        )));
    }
    if !equations.parameters.iter().all(|value| value.is_finite()) {
        return Err(PropagationError::InvalidInput(
            "force-model parameter values must be finite".to_string(),
        ));
    }
    if let Some(&index) = equations
        .sensitivity_parameters
        .iter()
        .find(|&&index| index >= parameter_count)
    {
        return Err(PropagationError::InvalidInput(format!(
            "sensitivity parameter index {index} is outside the {parameter_count} parameters"
        )));
    }
    let (epoch_map, start) = TtEpochMap::from_initial_tdb(initial.epoch_tdb_seconds);
    for epoch in epochs {
        validate_integrator_epoch(epoch.tdb_j2000_s, "epochs.tdb_j2000_s")?;
        validate_integrator_epoch(epoch.elapsed_tt_s, "epochs.elapsed_tt_s")?;
        if check_epoch_consistency {
            let anchor = TtAnchor {
                tdb: epoch.tdb_j2000_s,
                elapsed: epoch.elapsed_tt_s,
            };
            let advance = epoch.tdb_j2000_s - initial.epoch_tdb_seconds;
            let mismatch = advance
                - epoch.elapsed_tt_s
                - epoch_map.tdb_minus_tt_change(start.elapsed, anchor.elapsed);
            let rounding =
                4.0 * f64::EPSILON * initial.epoch_tdb_seconds.abs().max(epoch.tdb_j2000_s.abs());
            if !mismatch.is_finite() || mismatch.abs() > EPOCH_CONSISTENCY_S + rounding {
                return Err(PropagationError::InvalidInput(format!(
                    "epoch at TDB {} s and elapsed TT {} s do not name one instant",
                    epoch.tdb_j2000_s, epoch.elapsed_tt_s
                )));
            }
        }
    }

    let system = System {
        force: ForceEval::Variational(equations),
        epoch_map,
        ctx,
    };
    let mut current = Augmented::initial(&initial, columns);
    let mut from = start;
    if integrator == IntegrationMethod::DormandPrince853 {
        let anchors = epochs
            .iter()
            .map(|epoch| TtAnchor {
                tdb: epoch.tdb_j2000_s,
                elapsed: epoch.elapsed_tt_s,
            })
            .collect::<Vec<_>>();
        return system.dp853_samples(current, start, &anchors, options, emit);
    }
    for epoch in epochs {
        let to = TtAnchor {
            tdb: epoch.tdb_j2000_s,
            elapsed: epoch.elapsed_tt_s,
        };
        if to.elapsed != from.elapsed {
            let segment = TtSegment { from, to };
            current = match integrator {
                IntegrationMethod::RungeKutta4 => system.rk4(current, &segment, options, None)?,
                IntegrationMethod::DormandPrince54 => {
                    system.dp54(current, &segment, options, None)?
                }
                IntegrationMethod::DormandPrince853 | IntegrationMethod::Automatic => {
                    unreachable!()
                }
            };
        }
        emit(&current, epoch.tdb_j2000_s)?;
        from = to;
    }
    Ok(())
}

/// Integrate one TT-anchored segment for [`crate::astro::propagator::StatePropagator`],
/// returning a full [`PropagationResult`] with UT1 departure tracking, step
/// statistics, points and optional DP54 dense output.
///
/// Shares the TT/TDB epoch mapping and step equations with
/// [`propagate_variational`], so trajectories propagated with the same forces,
/// integrator, options, and TT grid are bit-for-bit identical.
pub(crate) fn propagate_segment_result(
    initial: CartesianState,
    epoch_map: TtEpochMap,
    segment: TtSegment,
    force: &dyn ForceModel,
    integrator: IntegratorKind,
    options: &IntegratorOptions,
    ctx: &PropagationContext,
) -> Result<PropagationResult, PropagationError> {
    let integrator = integration_method(integrator, options);
    with_ut1_departure_record(ctx, |run_ctx| {
        check_method_options(integrator, options)?;
        validate_integrator_epoch(segment.from.tdb, "initial.epoch_tdb_seconds")?;
        validate_integrator_epoch(segment.to.tdb, "t_end_tdb_seconds")?;
        validate_integrator_epoch(segment.from.elapsed, "segment.from.elapsed")?;
        validate_integrator_epoch(segment.to.elapsed, "segment.to.elapsed")?;

        let start_point = PropagationPoint {
            epoch_tdb_seconds: segment.from.tdb,
            position_km: initial.position_array(),
            velocity_km_s: initial.velocity_array(),
        };

        if segment.from.elapsed == segment.to.elapsed {
            let final_state = CartesianState {
                epoch_tdb_seconds: segment.to.tdb,
                position_km: initial.position_km,
                velocity_km_s: initial.velocity_km_s,
            };
            let mut points = vec![start_point];
            if !options.dense_output {
                points.push(PropagationPoint {
                    epoch_tdb_seconds: segment.to.tdb,
                    position_km: final_state.position_array(),
                    velocity_km_s: final_state.velocity_array(),
                });
            }
            let dense = if options.dense_output && integrator == IntegrationMethod::DormandPrince54
            {
                Some(DenseOutput {
                    segments: Vec::new(),
                })
            } else {
                None
            };
            return validate_propagation_result(PropagationResult {
                final_state,
                points,
                events: Vec::new(),
                stats: PropagationStats::default(),
                dense,
                ut1_degraded: None,
            });
        }

        let mut collector = ResultCollector {
            dense_output: options.dense_output,
            points: vec![start_point],
            dense_segments: Vec::new(),
            accepted_steps: 0,
            rejected_steps: 0,
            evaluations: 0,
        };
        let system = System {
            force: ForceEval::Direct(force),
            epoch_map,
            ctx: run_ctx,
        };
        let y0 = Augmented::initial(&initial, 0);
        let y_end = match integrator {
            IntegrationMethod::RungeKutta4 => {
                system.rk4(y0, &segment, options, Some(&mut collector))?
            }
            IntegrationMethod::DormandPrince54 => {
                system.dp54(y0, &segment, options, Some(&mut collector))?
            }
            IntegrationMethod::DormandPrince853 => system
                .dp853(
                    y0,
                    segment.from,
                    &[segment.to],
                    options,
                    Some(&mut collector),
                )?
                .pop()
                .expect("one sample"),
            IntegrationMethod::Automatic => unreachable!(),
        };
        let final_state = CartesianState {
            epoch_tdb_seconds: segment.to.tdb,
            position_km: y_end.position,
            velocity_km_s: y_end.velocity,
        };
        if !options.dense_output {
            collector.points.push(PropagationPoint {
                epoch_tdb_seconds: segment.to.tdb,
                position_km: final_state.position_array(),
                velocity_km_s: final_state.velocity_array(),
            });
        }
        let dense = if options.dense_output && integrator == IntegrationMethod::DormandPrince54 {
            Some(DenseOutput {
                segments: collector.dense_segments,
            })
        } else {
            None
        };
        validate_propagation_result(PropagationResult {
            final_state,
            points: collector.points,
            events: Vec::new(),
            stats: PropagationStats {
                accepted_steps: collector.accepted_steps,
                rejected_steps: collector.rejected_steps,
                evaluations: collector.evaluations,
            },
            dense,
            ut1_degraded: None,
        })
    })
}

/// Optional collector for [`PropagationResult`] outputs during TT integration.
struct ResultCollector {
    dense_output: bool,
    points: Vec<PropagationPoint>,
    dense_segments: Vec<DenseSegment>,
    accepted_steps: u32,
    rejected_steps: u32,
    evaluations: u32,
}

/// Force evaluation mode: direct [`ForceModel::acceleration`] for trajectory
/// propagation, or parameter-aware variational evaluation.
#[derive(Clone, Copy)]
enum ForceEval<'a> {
    Direct(&'a dyn ForceModel),
    Variational(&'a VariationalEquations<'a>),
}

/// The trajectory with the columns of `[Phi | S]`.
#[derive(Clone)]
pub(crate) struct Augmented {
    pub(crate) position: Vector3<f64>,
    pub(crate) velocity: Vector3<f64>,
    /// Six columns of `Phi` followed by the columns of `S`, each
    /// `[d r, d v]`; none for the trajectory alone.
    pub(crate) columns: Vec<[f64; 6]>,
}

/// Time derivative of an [`Augmented`].
pub(crate) struct Rate {
    pub(crate) position: Vector3<f64>,
    pub(crate) velocity: Vector3<f64>,
    pub(crate) columns: Vec<[f64; 6]>,
}

impl Rate {
    fn checked(self) -> Result<Self, PropagationError> {
        if self
            .position
            .iter()
            .chain(self.velocity.iter())
            .chain(self.columns.iter().flatten())
            .all(|x| x.is_finite())
        {
            Ok(self)
        } else {
            Err(PropagationError::NumericalFailure(
                "Runge-Kutta stage derivative not finite".into(),
            ))
        }
    }
}

impl Augmented {
    pub(crate) fn from_components(
        position: Vector3<f64>,
        velocity: Vector3<f64>,
        columns: usize,
    ) -> Self {
        let mut matrix = vec![[0.0; 6]; columns];
        for (index, column) in matrix.iter_mut().take(6).enumerate() {
            column[index] = 1.0;
        }
        Self {
            position,
            velocity,
            columns: matrix,
        }
    }

    fn initial(state: &CartesianState, columns: usize) -> Self {
        Self::from_components(state.position_km, state.velocity_km_s, columns)
    }

    /// `self + (h / divisor) * sum(weight_i * rate_i)`, summed in the order given.
    fn advanced(&self, rates: &[(&Rate, f64)], h: f64, divisor: f64) -> Result<Self, StepFailure> {
        let mut position = Vector3::zeros();
        let mut velocity = Vector3::zeros();
        let mut columns = vec![[0.0; 6]; self.columns.len()];
        for &(rate, weight) in rates {
            position += rate.position * weight;
            velocity += rate.velocity * weight;
            for (sum, column) in columns.iter_mut().zip(&rate.columns) {
                for (sum, value) in sum.iter_mut().zip(column) {
                    *sum += value * weight;
                }
            }
        }
        for (column, (sum, base)) in columns.iter_mut().zip(&self.columns).enumerate() {
            for (row, (sum, &base)) in sum.iter_mut().zip(base).enumerate() {
                let terms = rates
                    .iter()
                    .map(|&(rate, weight)| (weight, rate.columns[column][row]));
                *sum = recover_weighted_step_component(base, h, divisor, *sum, terms);
            }
        }
        let advance =
            |base: Vector3<f64>, sum: Vector3<f64>, component: fn(&Rate, usize) -> f64| {
                Vector3::from(std::array::from_fn(|axis| {
                    let terms = rates
                        .iter()
                        .map(|&(rate, weight)| (weight, component(rate, axis)));
                    recover_weighted_step_component(base[axis], h, divisor, sum[axis], terms)
                }))
            };
        let result = Self {
            position: advance(self.position, position, |rate, axis| rate.position[axis]),
            velocity: advance(self.velocity, velocity, |rate, axis| rate.velocity[axis]),
            columns,
        };
        if result.finite() {
            Ok(result)
        } else {
            Err(StepFailure::StateRange)
        }
    }

    pub(crate) fn trajectory_finite(&self) -> bool {
        self.position
            .iter()
            .chain(self.velocity.iter())
            .all(|value| value.is_finite())
    }

    fn finite(&self) -> bool {
        self.trajectory_finite() && self.columns.iter().flatten().all(|value| value.is_finite())
    }

    fn to_state(&self, epoch: f64) -> Result<CartesianState, PropagationError> {
        if !self.trajectory_finite() {
            return Err(PropagationError::NumericalFailure(
                "propagated state not finite".to_string(),
            ));
        }
        Ok(CartesianState {
            epoch_tdb_seconds: epoch,
            position_km: self.position,
            velocity_km_s: self.velocity,
        })
    }

    fn to_variational_state(&self, epoch: f64) -> Result<VariationalState, PropagationError> {
        if !self.finite() {
            return Err(PropagationError::NumericalFailure(
                "variational state not finite".to_string(),
            ));
        }
        let state_transition = Matrix6::from_fn(|row, column| self.columns[column][row]);
        let sensitivity = Matrix6xX::from_fn(self.columns.len() - 6, |row, column| {
            self.columns[6 + column][row]
        });
        Ok(VariationalState {
            state: CartesianState {
                epoch_tdb_seconds: epoch,
                position_km: self.position,
                velocity_km_s: self.velocity,
            },
            state_transition,
            sensitivity,
        })
    }
}

struct System<'a> {
    force: ForceEval<'a>,
    epoch_map: TtEpochMap,
    ctx: &'a PropagationContext,
}

impl System<'_> {
    fn rate(
        &self,
        segment: &TtSegment,
        elapsed: f64,
        y: &Augmented,
    ) -> Result<Rate, PropagationError> {
        self.rate_at(self.epoch_map.tdb_at(segment, elapsed), y, self.ctx)
    }

    /// The kilometre derivative at TDB `epoch_tdb_seconds`, with the force
    /// models evaluated through `ctx`.
    fn rate_at(
        &self,
        epoch_tdb_seconds: f64,
        y: &Augmented,
        ctx: &PropagationContext,
    ) -> Result<Rate, PropagationError> {
        if !y.trajectory_finite() {
            return Err(PropagationError::NumericalFailure(
                "state not finite within a step".to_string(),
            ));
        }
        let state = CartesianState {
            epoch_tdb_seconds,
            position_km: y.position,
            velocity_km_s: y.velocity,
        };
        let equations = match self.force {
            ForceEval::Direct(force) => {
                let acceleration = force.acceleration(&state, ctx)?;
                return Ok(Rate {
                    position: y.velocity,
                    velocity: acceleration,
                    columns: Vec::new(),
                });
            }
            ForceEval::Variational(equations) => equations,
        };
        let VariationalEquations {
            force,
            parameters,
            sensitivity_parameters,
        } = *equations;
        let acceleration = force.acceleration_with_parameters(parameters, &state, ctx)?;
        if y.columns.is_empty() {
            return Ok(Rate {
                position: y.velocity,
                velocity: acceleration,
                columns: Vec::new(),
            });
        }
        let partials = force.acceleration_partials(parameters, &state, ctx)?;
        let parameter_partials = if sensitivity_parameters.is_empty() {
            Vec::new()
        } else {
            let all = force.parameter_partials(parameters, &state, ctx)?;
            if all.len() != parameters.len() {
                return Err(PropagationError::InvalidInput(format!(
                    "force model returned {} parameter partials for {} parameters",
                    all.len(),
                    parameters.len()
                )));
            }
            sensitivity_parameters
                .iter()
                .map(|&index| all[index])
                .collect()
        };

        let mut columns = Vec::with_capacity(y.columns.len());
        for (index, column) in y.columns.iter().enumerate() {
            let d_position = Vector3::new(column[0], column[1], column[2]);
            let d_velocity = Vector3::new(column[3], column[4], column[5]);
            let mut d_acceleration =
                partials.wrt_position * d_position + partials.wrt_velocity * d_velocity;
            if index >= 6 {
                d_acceleration += parameter_partials[index - 6];
            }
            for (row, value) in d_acceleration.iter_mut().enumerate() {
                if !value.is_finite() {
                    // Evaluate the entire row of A S + B together. Even
                    // two individually overflowing products can cancel.
                    let base = if index >= 6 {
                        parameter_partials[index - 6][row]
                    } else {
                        0.0
                    };
                    let terms = (0..3)
                        .map(|j| (partials.wrt_position[(row, j)], d_position[j]))
                        .chain((0..3).map(|j| (partials.wrt_velocity[(row, j)], d_velocity[j])));
                    *value = recover_step_component(*value, base, 1.0, terms);
                }
            }
            columns.push([
                d_velocity.x,
                d_velocity.y,
                d_velocity.z,
                d_acceleration.x,
                d_acceleration.y,
                d_acceleration.z,
            ]);
        }
        Ok(Rate {
            position: y.velocity,
            velocity: acceleration,
            columns,
        })
    }

    /// Whether the kilometre derivative at `state`, a Dormand–Prince 8(5,3)
    /// state in metres, is finite at TDB `epoch_tdb_seconds`. Where it is,
    /// a failed or non-finite SI evaluation at the same state comes from the
    /// metre scaling alone. A UT1 departure found here is not recorded.
    fn kilometre_rate_finite(&self, epoch_tdb_seconds: f64, state: &[f64]) -> bool {
        let ctx = self.ctx.with_fresh_departure_record();
        self.rate_at(epoch_tdb_seconds, &from_metres(state), &ctx)
            .is_ok_and(|rate| {
                rate.position
                    .iter()
                    .chain(rate.velocity.iter())
                    .chain(rate.columns.iter().flatten())
                    .all(|value| value.is_finite())
            })
    }

    /// Classical fourth-order Runge-Kutta across `segment`, in steps of
    /// [`IntegratorOptions::initial_step`].
    fn rk4(
        &self,
        y: Augmented,
        segment: &TtSegment,
        options: &IntegratorOptions,
        collector: Option<&mut ResultCollector>,
    ) -> Result<Augmented, PropagationError> {
        integrate_rk4_segment(
            y,
            segment.start(),
            segment.target(),
            options,
            |elapsed, state| self.rate(segment, elapsed, state),
            collector,
            |elapsed| self.epoch_map.tdb_at(segment, elapsed),
        )
    }

    fn dp853(
        &self,
        y: Augmented,
        from: TtAnchor,
        anchors: &[TtAnchor],
        options: &IntegratorOptions,
        mut collector: Option<&mut ResultCollector>,
    ) -> Result<Vec<Augmented>, PropagationError> {
        let to = *anchors.last().expect("nonempty propagation arc");
        let segment = TtSegment { from, to };
        let start = from.elapsed;
        let end = to.elapsed - start;
        let segment_elapsed = |elapsed| {
            if elapsed == end {
                to.elapsed
            } else {
                start + elapsed
            }
        };
        let mut initial = Vec::with_capacity(7 + 6 * y.columns.len());
        initial.extend(
            y.position
                .iter()
                .chain(y.velocity.iter())
                .map(|x| x * M_PER_KM),
        );
        initial.push(1.0);
        initial.extend(y.columns.iter().flatten().copied());
        if end == 0.0 {
            return Ok(vec![y; anchors.len()]);
        }
        let (force, supplied, selected) = match self.force {
            ForceEval::Direct(force) => (force, None, &[][..]),
            ForceEval::Variational(equations) => (
                equations.force,
                Some(equations.parameters),
                equations.sensitivity_parameters,
            ),
        };
        let mut units = Vec::new();
        force.append_si_parameter_units(&mut ParameterUnits::new(&mut units));
        let held;
        let parameters = match supplied {
            Some(parameters) => parameters,
            None => {
                held = force
                    .parameters()
                    .into_iter()
                    .map(|p| p.value)
                    .collect::<Vec<_>>();
                &held
            }
        };
        let parameters = parameters
            .iter()
            .zip(&units)
            .map(|(value, unit)| value * unit)
            .collect::<Vec<_>>();
        let position_error = options.abs_tol * M_PER_KM;
        let origin = dp853_offset_origin(&self.epoch_map, start, end);
        if initial[..6].iter().any(|x| !x.is_finite())
            || !position_error.is_finite()
            || origin.is_none()
            || parameters.iter().any(|x| !x.is_finite())
        {
            return self.dp54_samples(y, from, anchors, options, collector);
        }
        let origin = origin.expect("validated DP853 epoch origin");
        let seed_epochs = self.ctx.orbit_seed_epochs();
        let tt_at = |elapsed| {
            if let Some([(_, from), (_, to)]) = seed_epochs {
                if elapsed == 0.0 {
                    return Ok(from);
                }
                if elapsed == end {
                    return Ok(to);
                }
            }
            Offset::from_seconds(elapsed)
                .and_then(|offset| origin.checked_plus(offset))
                .map(|tt| match seed_epochs {
                    Some([(_, from), (_, to)]) if (end..=0.0).contains(&elapsed) => {
                        tt.clamp(to, from)
                    }
                    _ => tt,
                })
                .ok_or_else(|| {
                    PropagationError::InvalidInput("invalid Cartesian force epoch".into())
                })
        };
        let mu = force.central_mu_km3_s2().unwrap_or(MU_EARTH) * 1.0e9;
        let (absolute, relative) = dp853_cartesian_tolerances(&initial, position_error, mu);
        let mut partials = vec![[0.0; 3]; parameters.len()];
        let linearized = !y.columns.is_empty();
        let times = anchors
            .iter()
            .map(|to| to.elapsed - start)
            .collect::<Vec<_>>();
        let mut evaluations = 0_u32;
        // This attempt records its UT1 departures and step counts apart from
        // the caller's. Where its metre scaling leaves the binary64 range, the
        // arc restarts on the kilometre Dormand–Prince 5(4) path and they are
        // dropped; otherwise they are passed on.
        let attempt = self.ctx.with_fresh_departure_record();
        let recorded = collector
            .as_deref()
            .map(|c| (c.accepted_steps, c.rejected_steps, c.points.len()));
        let mut occultors = Vec::new();
        force.append_eclipse_detectors(&mut EclipseDetectors::new(&mut occultors));
        let mut eclipse = |index: usize, elapsed, state: &[f64]| {
            let (earth, moon) = occultors[index / 2];
            let tt = tt_at(elapsed)?;
            let primary = state[..6].try_into().expect("Cartesian state");
            Evaluation::new(tt, primary, &attempt).eclipse_g(earth, moon, index.is_multiple_of(2))
        };
        let mut reset = |_index, elapsed, _state: &mut [f64], _acceleration, _forward| Ok(elapsed);
        let events = (!occultors.is_empty())
            .then(|| EclipseEvents::new(occultors.len() * 2, &mut eclipse, &mut reset));
        let integrated = crate::astro::integrators::DormandPrince853::new(
            options.min_step,
            options.max_step,
            options.max_steps as usize,
        )
        .integrate_impl(
            0.0,
            &initial,
            &times,
            &absolute,
            &relative,
            |elapsed, state, output| {
                if state.iter().any(|value| !value.is_finite()) {
                    // Every rate combined into the state was finite, so a
                    // position or velocity left the binary64 range in metres.
                    let detail = if state[..6].iter().any(|value| !value.is_finite()) {
                        SI_SCALING_OVERFLOW
                    } else {
                        "state not finite within a step"
                    };
                    return Err(PropagationError::NumericalFailure(detail.into()));
                }
                let tt = tt_at(elapsed)?;
                // Only the initial step's probe evaluates past the requested
                // epoch, at its own TDB. Keep its UT1 departure isolated until
                // the probe succeeds so a discarded fallback probe does not
                // record a departure.
                let beyond = (end > 0.0 && elapsed > end) || (end < 0.0 && elapsed < end);
                let tdb = if beyond {
                    self.epoch_map.tdb_beyond(&segment, start + elapsed)
                } else {
                    self.epoch_map.tdb_at(&segment, segment_elapsed(elapsed))
                };
                let probe_ctx = beyond.then(|| {
                    if seed_epochs.is_some() {
                        attempt.for_outside_orbit_arc()
                    } else {
                        attempt.with_fresh_departure_record()
                    }
                });
                let eval_ctx = probe_ctx.as_ref().unwrap_or(&attempt);
                let primary: &[f64; 6] = state[..6].try_into().expect("Cartesian state");
                let mut evaluation =
                    Evaluation::at_epoch(tt, tdb, primary, eval_ctx).with_tdb(tdb, linearized);
                let result = force.accumulate_si(&mut evaluation, &parameters, &mut partials);
                eval_ctx.check_orbit_probe()?;
                match result {
                    Err(PropagationError::NumericalFailure(_))
                        if self.kilometre_rate_finite(tdb, state) =>
                    {
                        return Err(PropagationError::NumericalFailure(
                            SI_SCALING_OVERFLOW.into(),
                        ));
                    }
                    result => result?,
                }
                let (acceleration, jacobian) = evaluation.finish();
                for axis in 0..3 {
                    output[axis] = 0.0 + state[axis + 3];
                    output[axis + 3] = acceleration[axis];
                }
                output[6] = 0.0;
                for (column, (rate, values)) in output[7..]
                    .as_chunks_mut::<6>()
                    .0
                    .iter_mut()
                    .zip(state[7..].as_chunks::<6>().0)
                    .enumerate()
                {
                    rate[..3].copy_from_slice(&values[3..]);
                    for (axis, row) in jacobian.iter().enumerate() {
                        let product = row[0] * values[0]
                            + row[1] * values[1]
                            + row[2] * values[2]
                            + row[3] * values[3]
                            + row[4] * values[4]
                            + row[5] * values[5];
                        let (native, partial) = if column < 6 {
                            (product, 0.0)
                        } else {
                            let parameter = selected[column - 6];
                            let unit = units[parameter];
                            let partial = if unit == M_PER_KM {
                                partials[parameter][axis]
                            } else {
                                partials[parameter][axis] * unit / M_PER_KM
                            };
                            (product + partial, partial)
                        };
                        rate[axis + 3] = recover_step_component(
                            native,
                            partial,
                            1.0,
                            row.iter().copied().zip(values.iter().copied()),
                        );
                    }
                }
                evaluations = evaluations.saturating_add(1);
                if output.iter().any(|value| !value.is_finite()) {
                    // Finite force terms can sum past the binary64 range in
                    // m/s² and stay inside it in km/s².
                    let detail = if output[3..6].iter().any(|value| !value.is_finite())
                        && self.kilometre_rate_finite(tdb, state)
                    {
                        SI_SCALING_OVERFLOW
                    } else {
                        "derivative not finite within a step"
                    };
                    return Err(PropagationError::NumericalFailure(detail.into()));
                }
                if let Some(probe_ctx) = probe_ctx {
                    attempt.merge_departure(probe_ctx.ut1_departure());
                }
                Ok(())
            },
            |elapsed, state| {
                if let Some(c) = collector.as_deref_mut() {
                    if let Some(state) = state {
                        c.accepted_steps += 1;
                        if c.dense_output {
                            c.points.push(PropagationPoint {
                                epoch_tdb_seconds: self
                                    .epoch_map
                                    .tdb_at(&segment, segment_elapsed(elapsed)),
                                position_km: [state[0], state[1], state[2]].map(|x| x / M_PER_KM),
                                velocity_km_s: [state[3], state[4], state[5]].map(|x| x / M_PER_KM),
                            });
                        }
                    } else {
                        c.rejected_steps += 1;
                    }
                }
            },
            events,
            // Hipparchus evaluates the initial step's Euler probe even past
            // the requested epoch. Where that probe leaves the coverage of an
            // Earth-orientation provider or an ephemeris, it is taken at the
            // requested epoch instead.
            Probe::FinalOnFailure,
        );
        let results = integrated.and_then(|integrated| {
            let mut results = Vec::with_capacity(integrated.samples.len());
            for (sample, anchor) in integrated.samples.iter().zip(anchors) {
                let state = if anchor.elapsed == from.elapsed {
                    y.clone()
                } else if anchor.elapsed == to.elapsed {
                    from_metres(&integrated.state)
                } else {
                    from_metres(sample)
                };
                // Interpolated between finite steps, a sample can leave the
                // binary64 range in metres only.
                if !state.trajectory_finite() {
                    return Err(PropagationError::NumericalFailure(
                        SI_SCALING_OVERFLOW.into(),
                    ));
                }
                results.push(state);
            }
            Ok(results)
        });
        if matches!(
            &results,
            Err(error) if matches!(error, PropagationError::NumericalFailure(detail) if detail == SI_SCALING_OVERFLOW)
                || crate::astro::integrators::DormandPrince853::is_primary_state_range_error(error)
        ) {
            if let (Some(c), Some((accepted, rejected, points))) =
                (collector.as_deref_mut(), recorded)
            {
                c.accepted_steps = accepted;
                c.rejected_steps = rejected;
                c.points.truncate(points);
            }
            return self.dp54_samples(y, from, anchors, options, collector);
        }
        self.ctx.merge_departure(attempt.ut1_departure());
        if let (Ok(_), Some(c)) = (&results, collector) {
            c.evaluations = evaluations;
        }
        results
    }

    fn dp54_samples(
        &self,
        mut current: Augmented,
        mut from: TtAnchor,
        anchors: &[TtAnchor],
        options: &IntegratorOptions,
        mut collector: Option<&mut ResultCollector>,
    ) -> Result<Vec<Augmented>, PropagationError> {
        let mut samples = Vec::with_capacity(anchors.len());
        for &to in anchors {
            if from.elapsed != to.elapsed {
                current = self.dp54(
                    current,
                    &TtSegment { from, to },
                    options,
                    collector.as_deref_mut(),
                )?;
            }
            samples.push(current.clone());
            from = to;
        }
        Ok(samples)
    }

    fn dp853_samples(
        &self,
        mut current: Augmented,
        mut from: TtAnchor,
        mut anchors: &[TtAnchor],
        options: &IntegratorOptions,
        mut emit: impl FnMut(&Augmented, f64) -> Result<(), PropagationError>,
    ) -> Result<(), PropagationError> {
        while !anchors.is_empty() {
            let first_distinct = anchors.iter().position(|to| to.elapsed != from.elapsed);
            let count = first_distinct.map_or(anchors.len(), |first| {
                let forward = anchors[first].elapsed > from.elapsed;
                anchors
                    .windows(2)
                    .position(|pair| {
                        let delta = pair[1].elapsed - pair[0].elapsed;
                        delta != 0.0 && (delta > 0.0) != forward
                    })
                    .map_or(anchors.len(), |reversal| reversal + 1)
            });
            let (arc, remaining) = anchors.split_at(count);
            let states = self.dp853(current, from, arc, options, None)?;
            for (state, anchor) in states.iter().zip(arc) {
                emit(state, anchor.tdb)?;
            }
            current = states.into_iter().last().expect("nonempty propagation arc");
            from = arc[count - 1];
            anchors = remaining;
        }
        Ok(())
    }

    /// Dormand-Prince 5(4) across `segment`, with the step controlled by the
    /// position and velocity error estimates.
    fn dp54(
        &self,
        y: Augmented,
        segment: &TtSegment,
        options: &IntegratorOptions,
        collector: Option<&mut ResultCollector>,
    ) -> Result<Augmented, PropagationError> {
        integrate_dp54_segment(
            y,
            segment.start(),
            segment.target(),
            segment.from.tdb,
            options,
            |elapsed, state| self.rate(segment, elapsed, state),
            collector,
            |elapsed| self.epoch_map.tdb_at(segment, elapsed),
        )
    }
}

/// Classical fourth-order Runge-Kutta over `[start, target]` for an augmented
/// state and variational columns.
pub(crate) fn integrate_rk4_augmented(
    initial: Augmented,
    start: f64,
    target: f64,
    options: &IntegratorOptions,
    rate: impl FnMut(f64, &Augmented) -> Result<Rate, PropagationError>,
) -> Result<Augmented, PropagationError> {
    integrate_rk4_segment(initial, start, target, options, rate, None, |t| t)
}

/// Adaptive Dormand-Prince 5(4) over `[start, target]` for an augmented state
/// and variational columns, controlling steps on position and velocity alone.
pub(crate) fn integrate_dp54_augmented(
    initial: Augmented,
    start: f64,
    target: f64,
    options: &IntegratorOptions,
    rate: impl FnMut(f64, &Augmented) -> Result<Rate, PropagationError>,
) -> Result<Augmented, PropagationError> {
    integrate_dp54_segment(initial, start, target, start, options, rate, None, |t| t)
}

#[allow(clippy::too_many_arguments)]
fn integrate_rk4_segment(
    mut y: Augmented,
    start: f64,
    target: f64,
    options: &IntegratorOptions,
    mut rate: impl FnMut(f64, &Augmented) -> Result<Rate, PropagationError>,
    mut collector: Option<&mut ResultCollector>,
    tdb_at: impl Fn(f64) -> f64,
) -> Result<Augmented, PropagationError> {
    let span = target - start;
    let span_abs = span.abs();
    let mut elapsed = start;
    let mut h = options.initial_step.min(span_abs) * span.signum();
    let mut steps = 0_u32;
    while (elapsed - start).abs() < span_abs {
        if steps >= options.max_steps {
            return Err(PropagationError::MaxStepsExceeded);
        }
        let last = (elapsed + h - start).abs() >= span_abs;
        if last {
            h = target - elapsed;
        }
        let next_elapsed = if last { target } else { elapsed + h };
        let mut evaluations = 0;
        let mut evaluate = |t, state: &Augmented| {
            evaluations += 1;
            rate(t, state)?.checked()
        };
        let trial = (|| {
            let k1 = evaluate(elapsed, &y)?;
            let k2 = evaluate(elapsed + h / 2.0, &y.advanced(&[(&k1, 1.0)], h, 2.0)?)?;
            let k3 = evaluate(elapsed + h / 2.0, &y.advanced(&[(&k2, 1.0)], h, 2.0)?)?;
            let k4 = evaluate(next_elapsed, &y.advanced(&[(&k3, 1.0)], h, 1.0)?)?;
            y.advanced(&[(&k1, 1.0), (&k2, 2.0), (&k3, 2.0), (&k4, 1.0)], h, 6.0)
        })();
        if let Some(c) = collector.as_deref_mut() {
            c.evaluations += evaluations;
        }
        y = match trial {
            Ok(next) => next,
            Err(StepFailure::StateRange) => {
                h *= 0.5;
                if elapsed + h == elapsed {
                    return Err(StepFailure::StateRange.into());
                }
                if let Some(c) = collector.as_deref_mut() {
                    c.rejected_steps += 1;
                }
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        elapsed = next_elapsed;
        steps += 1;
        if let Some(c) = collector.as_deref_mut() {
            c.accepted_steps += 1;
            if c.dense_output {
                c.points.push(PropagationPoint {
                    epoch_tdb_seconds: tdb_at(elapsed),
                    position_km: [y.position.x, y.position.y, y.position.z],
                    velocity_km_s: [y.velocity.x, y.velocity.y, y.velocity.z],
                });
            }
        }
    }
    Ok(y)
}

#[allow(clippy::too_many_arguments)]
fn integrate_dp54_segment(
    mut y: Augmented,
    start: f64,
    target: f64,
    start_tdb: f64,
    options: &IntegratorOptions,
    mut rate: impl FnMut(f64, &Augmented) -> Result<Rate, PropagationError>,
    mut collector: Option<&mut ResultCollector>,
    tdb_at: impl Fn(f64) -> f64,
) -> Result<Augmented, PropagationError> {
    let tableau = DP54Tableau::default();
    let controller = PIController {
        order: 5.0,
        ..PIController::default()
    };
    let span = target - start;
    let span_abs = span.abs();
    let mut elapsed = start;
    let mut h = crate::validate::clamp_magnitude(
        options.initial_step.min(span_abs) * span.signum(),
        options.max_step,
    );
    let mut steps = 0_u32;
    let mut pending_dense_start = if collector.as_deref().is_some_and(|c| c.dense_output) {
        Some(CartesianState {
            epoch_tdb_seconds: start_tdb,
            position_km: y.position,
            velocity_km_s: y.velocity,
        })
    } else {
        None
    };
    // First-same-as-last: the rate at the end of an accepted step opens
    // the next one.
    let mut k1 = rate(elapsed, &y)?.checked()?;
    if let Some(c) = collector.as_deref_mut() {
        c.evaluations += 1;
    }

    while (elapsed - start).abs() < span_abs {
        if steps >= options.max_steps {
            return Err(PropagationError::MaxStepsExceeded);
        }
        let last = (elapsed + h - start).abs() >= span_abs;
        let h_step = if last { target - elapsed } else { h };

        let mut stages: Vec<Rate> = Vec::with_capacity(7);
        stages.push(k1);
        let trial = (|| {
            for stage in 1..6 {
                let weighted: Vec<(&Rate, f64)> = stages
                    .iter()
                    .zip(&tableau.a[stage])
                    .map(|(rate, &weight)| (rate, weight))
                    .collect();
                let stage_state = y.advanced(&weighted, h_step, 1.0)?;
                let stage_rate =
                    rate(elapsed + h_step * tableau.c[stage], &stage_state)?.checked()?;
                stages.push(stage_rate);
            }
            let fifth: Vec<(&Rate, f64)> = stages
                .iter()
                .zip(&tableau.b5)
                .map(|(rate, &weight)| (rate, weight))
                .collect();
            y.advanced(&fifth, h_step, 1.0)
        })();
        let next = match trial {
            Ok(next) => next,
            Err(StepFailure::StateRange) => {
                h = controller.next_step(h_step, f64::MAX);
                if h.abs() < options.min_step || elapsed + h == elapsed {
                    return Err(StepFailure::StateRange.into());
                }
                if let Some(c) = collector.as_deref_mut() {
                    c.rejected_steps += 1;
                    c.evaluations += stages.len() as u32 - 1;
                }
                steps += 1;
                k1 = stages.swap_remove(0);
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let next_elapsed = if last { target } else { elapsed + h_step };
        let k_next = rate(next_elapsed, &next)?.checked()?;
        stages.push(k_next);
        if let Some(c) = collector.as_deref_mut() {
            c.evaluations += 6;
        }

        // Embedded fourth-order solution, for the position and velocity
        // error estimate only.
        let mut position_error = Vector3::zeros();
        let mut velocity_error = Vector3::zeros();
        let weights = std::array::from_fn::<_, 7, _>(|index| {
            tableau.b5.get(index).copied().unwrap_or(0.0) - tableau.b4[index]
        });
        for (stage_rate, weight) in stages.iter().zip(weights) {
            position_error += stage_rate.position * weight;
            velocity_error += stage_rate.velocity * weight;
        }
        let wide_error = |component: fn(&Rate, usize) -> f64| {
            std::array::from_fn(|axis| {
                let terms = stages
                    .iter()
                    .zip(weights)
                    .map(|(rate, weight)| (weight, component(rate, axis)));
                wide_weighted_sum(terms) * Wide::from(h_step)
            })
        };
        let position_ratio = dp54_error_ratio(
            position_error * h_step,
            y.position,
            next.position,
            options,
            || wide_error(|rate, axis| rate.position[axis]),
        )?;
        let velocity_ratio = dp54_error_ratio(
            velocity_error * h_step,
            y.velocity,
            next.velocity,
            options,
            || wide_error(|rate, axis| rate.velocity[axis]),
        )?;
        let error = position_ratio.max(velocity_ratio);

        steps += 1;
        h = crate::validate::clamp_magnitude(controller.next_step(h_step, error), options.max_step);
        if error <= 1.0 {
            if let Some(c) = collector.as_deref_mut() {
                c.accepted_steps += 1;
                if c.dense_output {
                    let tdb_start = tdb_at(elapsed);
                    let tdb_end = tdb_at(next_elapsed);
                    let h_tdb = tdb_end - tdb_start;
                    let y_end_state = CartesianState {
                        epoch_tdb_seconds: tdb_end,
                        position_km: next.position,
                        velocity_km_s: next.velocity,
                    };
                    if h_tdb == 0.0 {
                        // A step shorter than half a TDB ULP collapses to a
                        // single representable TDB epoch: fold its post-step
                        // state into the preceding segment so no zero-length
                        // segment exists and the epoch holds the post-step
                        // state.
                        if let Some(last_seg) = c.dense_segments.last_mut() {
                            last_seg.y_end = y_end_state;
                            if let Some(last_point) = c.points.last_mut() {
                                last_point.epoch_tdb_seconds = tdb_end;
                                last_point.position_km = y_end_state.position_array();
                                last_point.velocity_km_s = y_end_state.velocity_array();
                            }
                        }
                    } else {
                        let scale = h_step / h_tdb;
                        let ks_vec: Vec<StateDerivative> = stages
                            .iter()
                            .map(|stage| StateDerivative {
                                dpos_km_s: stage.position * scale,
                                dvel_km_s2: stage.velocity * scale,
                            })
                            .collect();
                        let ks_array: [StateDerivative; 7] = ks_vec.try_into().map_err(|_| {
                            PropagationError::NumericalFailure(
                                "Failed to capture RK stages".to_string(),
                            )
                        })?;
                        let y_start_state = pending_dense_start.take().unwrap_or(CartesianState {
                            epoch_tdb_seconds: tdb_start,
                            position_km: y.position,
                            velocity_km_s: y.velocity,
                        });
                        c.dense_segments.push(DenseSegment::from_dp54_stages(
                            tdb_start,
                            h_tdb,
                            y_start_state,
                            y_end_state,
                            &ks_array,
                        ));
                        c.points.push(PropagationPoint {
                            epoch_tdb_seconds: tdb_end,
                            position_km: y_end_state.position_array(),
                            velocity_km_s: y_end_state.velocity_array(),
                        });
                    }
                }
            }
            y = next;
            elapsed = next_elapsed;
            k1 = stages.into_iter().next_back().ok_or_else(missing_stage)?;
        } else {
            if let Some(c) = collector.as_deref_mut() {
                c.rejected_steps += 1;
            }
            if h.abs() < options.min_step {
                return Err(PropagationError::NumericalFailure(
                    "Step size too small".to_string(),
                ));
            }
            k1 = stages.into_iter().next().ok_or_else(missing_stage)?;
        }
    }
    Ok(y)
}

fn missing_stage() -> PropagationError {
    PropagationError::NumericalFailure("Runge-Kutta stage missing".to_string())
}

/// A Dormand–Prince 8(5,3) state, position and velocity in metres, in
/// kilometres.
fn from_metres(state: &[f64]) -> Augmented {
    Augmented {
        position: Vector3::from_column_slice(&state[..3]) / M_PER_KM,
        velocity: Vector3::from_column_slice(&state[3..6]) / M_PER_KM,
        columns: state[7..].as_chunks::<6>().0.to_vec(),
    }
}

fn dp853_offset_origin(epoch_map: &TtEpochMap, start: f64, end: f64) -> Option<Offset> {
    let end_bound = if end > 0.0 {
        end.next_up()
    } else {
        end.next_down()
    };
    let origin = epoch_map.tt_at(start).ok()?;
    let span = Offset::from_seconds(end_bound)?;
    origin.checked_plus(span)?;
    Some(origin)
}

fn dp853_cartesian_tolerances(
    initial: &[f64],
    position_error: f64,
    mu: f64,
) -> ([f64; 7], [f64; 7]) {
    let position_sq = initial[0] * initial[0] + initial[1] * initial[1] + initial[2] * initial[2];
    let zero_velocity = initial[3] == 0.0 && initial[4] == 0.0 && initial[5] == 0.0;
    let valid_geometry = position_sq > 0.0 && position_sq.is_finite();
    let valid_mu = mu > 0.0 && mu.is_finite();
    // Orekit's velocity tolerance is infinite at zero velocity when radius
    // squared and mu are finite and positive, which leaves velocity out of
    // step control. Zero or overflowing radius squared, non-finite or
    // non-positive mu, or an undefined, non-positive, or infinite velocity
    // tolerance for nonzero velocity fall back to bounding velocity by
    // position_error.
    let (mut absolute, mut relative) = cartesian_tolerances(initial, position_error, mu);
    if !relative[0].is_finite() {
        relative.fill(0.0);
    }
    let allow_infinite_velocity = zero_velocity && valid_geometry && valid_mu;
    if !valid_geometry
        || !valid_mu
        || absolute[3].is_nan()
        || absolute[3] <= 0.0
        || (!allow_infinite_velocity && !absolute[3].is_finite())
    {
        absolute[3..6].fill(position_error);
    }
    (absolute, relative)
}

#[cfg(test)]
mod tests {
    //! The state transition and sensitivity matrices are checked against
    //! central finite differences of trajectories propagated by the plain
    //! [`StatePropagator`], which shares no partial-derivative code with the
    //! variational equations.

    use super::*;
    use crate::astro::constants::MU_EARTH;
    use crate::astro::forces::{
        CompositeForceModel, EmpiricalHarmonic, EmpiricalRtnAcceleration, RtnAxis,
        SolarRadiationPressure, TwoBodyGravity,
    };
    use crate::astro::propagator::numerical::{
        ForceModelComponents, ForceModelKind, StatePropagator,
    };

    /// 2026-05-13 00:00 TDB, in seconds past J2000.
    const EPOCH: f64 = 831_902_400.0;

    /// TDB epochs as propagation epochs from [`EPOCH`].
    fn from_epoch(epochs: &[f64]) -> Vec<VariationalEpoch> {
        epochs
            .iter()
            .map(|&epoch| VariationalEpoch::from_tdb_seconds(EPOCH, epoch))
            .collect()
    }

    fn tight_options() -> IntegratorOptions {
        IntegratorOptions {
            method: Some(IntegrationMethod::DormandPrince54),
            abs_tol: 1.0e-13,
            rel_tol: 1.0e-13,
            initial_step: 30.0,
            max_step: 120.0,
            ..IntegratorOptions::default()
        }
    }

    /// A GPS-like state: 26560 km, 55 degrees inclination, slightly eccentric.
    fn gnss_state() -> CartesianState {
        let radius = 26_560.0_f64;
        let speed = (MU_EARTH / radius).sqrt() * 1.003;
        let (sin_i, cos_i) = libm::sincos(55.0_f64.to_radians());
        CartesianState::new(
            EPOCH,
            [radius * 0.6, radius * 0.8, 0.0],
            [
                -speed * 0.8 * cos_i + 0.01,
                speed * 0.6 * cos_i,
                speed * sin_i,
            ],
        )
    }

    fn empirical_model() -> EmpiricalRtnAcceleration {
        let mut model = EmpiricalRtnAcceleration::new();
        let mut value = 2.0e-12;
        for axis in RtnAxis::ALL {
            for harmonic in EmpiricalHarmonic::ALL {
                model = model.with_term(axis, harmonic, value).expect("finite");
                value *= -1.3;
            }
        }
        model
    }

    /// The Phase A force set with solar radiation pressure, built by the
    /// plain propagator, plus the empirical accelerations.
    fn force(cr: f64, empirical: EmpiricalRtnAcceleration) -> CompositeForceModel {
        let srp = SolarRadiationPressure::new(cr, 0.02).expect("valid SRP");
        let base = StatePropagator {
            initial: gnss_state(),
            force_model: ForceModelKind::composite(ForceModelComponents::earth_phase_a(Some(srp))),
            integrator: IntegratorKind::Dp54,
            options: tight_options(),
            drag: None,
            space_weather: None,
        }
        .force_model_with_drag()
        .expect("force");
        let mut composite = CompositeForceModel::new();
        composite.add(base);
        composite.add(Box::new(empirical));
        composite
    }

    /// The position and velocity at `epoch`, propagated without variational
    /// equations, for a perturbed initial state or parameter vector.
    fn plain_final(
        initial: CartesianState,
        force: &CompositeForceModel,
        parameters: &[f64],
        epoch: f64,
    ) -> [f64; 6] {
        let equations = VariationalEquations {
            force,
            parameters,
            sensitivity_parameters: &[],
        };
        // Only the trajectory is read; the state transition matrix that comes
        // with it is not.
        let state = propagate_variational(
            initial,
            &from_epoch(&[epoch]),
            &equations,
            IntegratorKind::Dp54,
            &tight_options(),
            &PropagationContext::default(),
        )
        .expect("propagation")[0]
            .state;
        [
            state.position_km.x,
            state.position_km.y,
            state.position_km.z,
            state.velocity_km_s.x,
            state.velocity_km_s.y,
            state.velocity_km_s.z,
        ]
    }

    fn perturbed(state: CartesianState, component: usize, delta: f64) -> CartesianState {
        let mut state = state;
        if component < 3 {
            state.position_km[component] += delta;
        } else {
            state.velocity_km_s[component - 3] += delta;
        }
        state
    }

    #[test]
    fn rk4_preserves_subnormal_step_columns() {
        let h = f64::from_bits(2);
        let result = integrate_rk4_augmented(
            Augmented::from_components(Vector3::zeros(), Vector3::zeros(), 7),
            0.0,
            h,
            &IntegratorOptions::default(),
            |_, _| {
                Ok(Rate {
                    position: Vector3::repeat(1e308),
                    velocity: Vector3::zeros(),
                    columns: vec![[1e308; 6]; 7],
                })
            },
        )
        .unwrap();
        let expected = (1e308 * h).to_bits();
        assert_eq!(result.position.x.to_bits(), expected);
        assert_eq!(result.columns[6].map(f64::to_bits), [expected; 6]);
    }

    #[test]
    fn trajectory_matches_the_plain_propagator() {
        let srp = SolarRadiationPressure::new(1.3, 0.02).expect("valid SRP");
        let kind = ForceModelKind::composite(ForceModelComponents::earth_phase_a(Some(srp)));
        let initial = gnss_state();
        let tdb: Vec<f64> = (0..=8)
            .map(|step| EPOCH + 900.0 * f64::from(step))
            .collect();
        let epochs = from_epoch(&tdb);
        let rk4_options = IntegratorOptions {
            initial_step: 30.0,
            ..IntegratorOptions::default()
        };
        for (integrator, options) in [
            (IntegratorKind::Dp54, tight_options()),
            (IntegratorKind::Rk4, rk4_options),
        ] {
            let plain = StatePropagator {
                initial,
                force_model: kind,
                integrator,
                options,
                drag: None,
                space_weather: None,
            };
            let expected = plain.ephemeris(&tdb).expect("plain ephemeris");
            let force = plain.force_model_with_drag().expect("force");
            let parameters: Vec<f64> = force.parameters().iter().map(|p| p.value).collect();
            let equations = VariationalEquations {
                force: force.as_ref(),
                parameters: &parameters,
                sensitivity_parameters: &[],
            };
            let states = propagate_variational(
                initial,
                &epochs,
                &equations,
                integrator,
                &options,
                &PropagationContext::default(),
            )
            .expect("variational propagation");
            assert_eq!(states[0].state, initial);
            assert_eq!(states[0].state_transition, Matrix6::identity());
            for ((state, expected), epoch) in states.iter().zip(&expected).zip(&tdb) {
                assert_eq!(state.state.epoch_tdb_seconds.to_bits(), epoch.to_bits());
                assert_eq!(
                    state.state.epoch_tdb_seconds.to_bits(),
                    expected.epoch_tdb_seconds.to_bits()
                );
                for axis in 0..3 {
                    assert_eq!(
                        state.state.position_km[axis].to_bits(),
                        expected.position_km[axis].to_bits(),
                        "{integrator:?} position axis {axis} at {epoch}"
                    );
                    assert_eq!(
                        state.state.velocity_km_s[axis].to_bits(),
                        expected.velocity_km_s[axis].to_bits(),
                        "{integrator:?} velocity axis {axis} at {epoch}"
                    );
                }
            }
        }
    }

    #[test]
    fn state_transition_matrix_matches_central_differences() {
        let force = force(1.3, empirical_model());
        let parameters: Vec<f64> = force.parameters().iter().map(|p| p.value).collect();
        let initial = gnss_state();
        // Half a revolution.
        let epoch = EPOCH + 21_600.0;
        let equations = VariationalEquations {
            force: &force,
            parameters: &parameters,
            sensitivity_parameters: &[],
        };
        let result = propagate_variational(
            initial,
            &from_epoch(&[epoch]),
            &equations,
            IntegratorKind::Dp54,
            &tight_options(),
            &PropagationContext::default(),
        )
        .expect("variational propagation");
        let stm = result[0].state_transition;

        for column in 0..6 {
            // 1 km and 1e-4 km/s: the second-order term of a central
            // difference is of relative size (delta / scale)^2 = 1.4e-9 for
            // position and 6.6e-10 for velocity.
            let delta = if column < 3 { 1.0 } else { 1.0e-4 };
            let plus = plain_final(
                perturbed(initial, column, delta),
                &force,
                &parameters,
                epoch,
            );
            let minus = plain_final(
                perturbed(initial, column, -delta),
                &force,
                &parameters,
                epoch,
            );
            let scale = (0..6)
                .map(|row| stm[(row, column)].abs())
                .fold(0.0_f64, f64::max);
            for row in 0..6 {
                let numeric = (plus[row] - minus[row]) / (2.0 * delta);
                // Truncation of the difference quotient as above, plus the
                // integration error of the two perturbed trajectories
                // (tolerance 1e-13 relative per step, a few hundred steps)
                // divided by the perturbation; 2e-7 of the column's largest
                // entry covers both with the propagated rounding error.
                assert!(
                    (stm[(row, column)] - numeric).abs() <= 2.0e-7 * scale,
                    "Phi[{row}][{column}] = {} vs {numeric}",
                    stm[(row, column)]
                );
            }
        }
    }

    #[test]
    fn sensitivity_matrix_matches_central_differences() {
        let force = force(1.3, empirical_model());
        let listed = force.parameters();
        let parameters: Vec<f64> = listed.iter().map(|p| p.value).collect();
        assert_eq!(listed.len(), 10);
        assert_eq!(listed[0].name, SolarRadiationPressure::CR_PARAMETER);
        let initial = gnss_state();
        let epoch = EPOCH + 21_600.0;
        let all: Vec<usize> = (0..parameters.len()).collect();
        let equations = VariationalEquations {
            force: &force,
            parameters: &parameters,
            sensitivity_parameters: &all,
        };
        let result = propagate_variational(
            initial,
            &from_epoch(&[epoch]),
            &equations,
            IntegratorKind::Dp54,
            &tight_options(),
            &PropagationContext::default(),
        )
        .expect("variational propagation");
        let sensitivity = &result[0].sensitivity;
        assert_eq!(sensitivity.ncols(), parameters.len());

        for (column, name) in listed.iter().map(|p| &p.name).enumerate() {
            // At 1e-10 km/s^2, trajectory integration and rounding errors can
            // move an empirical-harmonic quotient by 2.63e-6 of its column's
            // largest entry. At 1e-9 km/s^2 the largest error is 3.6e-8.
            let delta = if column == 0 { 0.1 } else { 1.0e-9 };
            let mut plus = parameters.clone();
            let mut minus = parameters.clone();
            plus[column] += delta;
            minus[column] -= delta;
            let plus = plain_final(initial, &force, &plus, epoch);
            let minus = plain_final(initial, &force, &minus, epoch);
            let scale = (0..6)
                .map(|row| sensitivity[(row, column)].abs())
                .fold(0.0_f64, f64::max);
            assert!(scale > 0.0, "{name} has no effect");
            for row in 0..6 {
                let numeric = (plus[row] - minus[row]) / (2.0 * delta);
                // The central difference includes integration and rounding
                // errors from both trajectories. Use the largest absolute
                // entry in each column to set its error bound.
                assert!(
                    (sensitivity[(row, column)] - numeric).abs() <= 2.0e-6 * scale,
                    "S[{row}][{name}] = {} vs {numeric}",
                    sensitivity[(row, column)]
                );
            }
        }
    }

    #[test]
    fn two_body_state_transition_is_symplectic_and_rk4_agrees() {
        let force = TwoBodyGravity::default();
        let initial = gnss_state();
        let equations = VariationalEquations {
            force: &force,
            parameters: &[],
            sensitivity_parameters: &[],
        };
        let epoch = EPOCH + 7_200.0;
        let ctx = PropagationContext::default();
        let dp54 = propagate_variational(
            initial,
            &from_epoch(&[epoch]),
            &equations,
            IntegratorKind::Dp54,
            &tight_options(),
            &ctx,
        )
        .expect("DP54")[0]
            .clone();
        let rk4_options = IntegratorOptions {
            initial_step: 10.0,
            ..IntegratorOptions::default()
        };
        let rk4 = propagate_variational(
            initial,
            &from_epoch(&[epoch]),
            &equations,
            IntegratorKind::Rk4,
            &rk4_options,
            &ctx,
        )
        .expect("RK4")[0]
            .clone();

        // A conservative force has a symplectic state transition matrix, so
        // its determinant is 1 (Liouville's theorem). The
        // entries reach 1e4, so the determinant's rounding error is far below
        // the 1e-6 allowed here.
        let stm = dp54.state_transition;
        let determinant = crate::astro::math::portable::matrix_from_f64(
            &nalgebra::DMatrix::from_fn(6, 6, |row, column| stm[(row, column)]),
        )
        .determinant()
        .0;
        assert!(
            (determinant - 1.0).abs() <= 1.0e-6,
            "determinant {determinant}"
        );

        // RK4 at a 10 s step has a local error of about (n h)^5 = 1e-15 per
        // step for the mean motion n = 1.5e-4 rad/s and takes 720 steps; the
        // two integrators agree to 1e-9 of the largest entry.
        let scale = stm.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!((rk4.state_transition - stm)
            .iter()
            .all(|d| d.abs() <= 1.0e-9 * scale));
        assert!((rk4.state.position_km - dp54.state.position_km).norm() <= 1.0e-7);
    }

    #[test]
    fn invalid_input_is_a_typed_error() {
        let force = force(1.3, EmpiricalRtnAcceleration::new());
        let parameters = [1.3];
        let ctx = PropagationContext::default();
        let run = |initial: CartesianState,
                   epochs: &[f64],
                   parameters: &[f64],
                   selected: &[usize],
                   options: &IntegratorOptions| {
            propagate_variational(
                initial,
                &from_epoch(epochs),
                &VariationalEquations {
                    force: &force,
                    parameters,
                    sensitivity_parameters: selected,
                },
                IntegratorKind::Dp54,
                options,
                &ctx,
            )
        };
        let initial = gnss_state();
        let options = tight_options();
        let invalid = |result: Result<Vec<VariationalState>, PropagationError>| {
            matches!(result, Err(PropagationError::InvalidInput(_)))
        };
        assert!(invalid(run(initial, &[EPOCH + 60.0], &[], &[], &options)));
        assert!(invalid(run(
            initial,
            &[EPOCH + 60.0],
            &parameters,
            &[1],
            &options
        )));
        assert!(invalid(run(
            initial,
            &[f64::NAN],
            &parameters,
            &[],
            &options
        )));
        let mut bad = initial;
        bad.position_km.x = f64::INFINITY;
        assert!(invalid(run(
            bad,
            &[EPOCH + 60.0],
            &parameters,
            &[],
            &options
        )));
        let bad_options = IntegratorOptions {
            rel_tol: 0.0,
            ..tight_options()
        };
        assert!(invalid(run(
            initial,
            &[EPOCH + 60.0],
            &parameters,
            &[],
            &bad_options
        )));
        assert!(invalid(run(
            initial,
            &[EPOCH + 60.0],
            &[f64::NAN],
            &[],
            &options
        )));
        let few_steps = IntegratorOptions {
            max_steps: 2,
            ..tight_options()
        };
        assert!(matches!(
            run(initial, &[EPOCH + 86_400.0], &parameters, &[0], &few_steps),
            Err(PropagationError::MaxStepsExceeded)
        ));
        // No epochs: nothing to do.
        assert!(run(initial, &[], &parameters, &[0], &options)
            .expect("empty")
            .is_empty());
        // A TDB epoch and an elapsed TT that are a second apart.
        let mismatched = VariationalEpoch {
            tdb_j2000_s: EPOCH + 60.0,
            elapsed_tt_s: 61.0,
        };
        assert!(invalid(propagate_variational(
            initial,
            &[mismatched],
            &VariationalEquations {
                force: &force,
                parameters: &parameters,
                sensitivity_parameters: &[],
            },
            IntegratorKind::Dp54,
            &options,
            &ctx,
        )));
        let non_finite = VariationalEpoch {
            tdb_j2000_s: EPOCH + 60.0,
            elapsed_tt_s: f64::NAN,
        };
        assert!(invalid(propagate_variational(
            initial,
            &[non_finite],
            &VariationalEquations {
                force: &force,
                parameters: &parameters,
                sensitivity_parameters: &[],
            },
            IntegratorKind::Dp54,
            &options,
            &ctx,
        )));
    }

    #[test]
    fn non_finite_parameters_are_refused_without_a_step() {
        let force = force(1.3, EmpiricalRtnAcceleration::new());
        let ctx = PropagationContext::default();
        for epochs in [[EPOCH].as_slice(), &[]] {
            let result = propagate_variational(
                gnss_state(),
                &from_epoch(epochs),
                &VariationalEquations {
                    force: &force,
                    parameters: &[f64::NAN],
                    sensitivity_parameters: &[],
                },
                IntegratorKind::Dp54,
                &tight_options(),
                &ctx,
            );
            assert!(
                matches!(result, Err(PropagationError::InvalidInput(_))),
                "{result:?}"
            );
        }
    }

    #[test]
    fn a_state_that_overflows_within_a_step_is_a_numerical_failure() {
        // A finite initial state whose first half step reaches 5e309 km.
        let force = TwoBodyGravity::default();
        let initial = CartesianState::new(EPOCH, [1.0e100, 0.0, 0.0], [1.0e305, 0.0, 0.0]);
        let options = IntegratorOptions {
            initial_step: 1.0e5,
            ..IntegratorOptions::default()
        };
        let result = propagate_variational(
            initial,
            &from_epoch(&[EPOCH + 1.0e5]),
            &VariationalEquations {
                force: &force,
                parameters: &[],
                sensitivity_parameters: &[],
            },
            IntegratorKind::Rk4,
            &options,
            &PropagationContext::default(),
        );
        assert!(
            matches!(result, Err(PropagationError::NumericalFailure(_))),
            "{result:?}"
        );
    }

    fn dense_collector() -> ResultCollector {
        ResultCollector {
            dense_output: true,
            points: Vec::new(),
            dense_segments: Vec::new(),
            accepted_steps: 0,
            rejected_steps: 0,
            evaluations: 0,
        }
    }

    fn augmented_bits(state: &Augmented) -> Vec<u64> {
        state
            .position
            .iter()
            .chain(state.velocity.iter())
            .chain(state.columns.iter().flatten())
            .map(|value| value.to_bits())
            .collect()
    }

    fn collector_bits(collector: &ResultCollector) -> (u32, u32, u32, usize, Vec<u64>) {
        (
            collector.accepted_steps,
            collector.rejected_steps,
            collector.evaluations,
            collector.dense_segments.len(),
            collector
                .points
                .iter()
                .flat_map(|point| {
                    std::iter::once(point.epoch_tdb_seconds)
                        .chain(point.position_km)
                        .chain(point.velocity_km_s)
                })
                .map(f64::to_bits)
                .collect(),
        )
    }

    /// A force that records a UT1 departure in its SI evaluation and then
    /// fails there, while its kilometre acceleration is zero.
    struct SiFailureAfterDeparture(crate::astro::frames::EarthOrientation);

    impl ForceModel for SiFailureAfterDeparture {
        fn acceleration(
            &self,
            _state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<Vector3<f64>, PropagationError> {
            Ok(Vector3::zeros())
        }

        fn acceleration_partials(
            &self,
            _parameters: &[f64],
            _state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<crate::astro::forces::AccelerationPartials, PropagationError> {
            Ok(crate::astro::forces::AccelerationPartials::zeros())
        }

        fn accumulate_si(
            &self,
            evaluation: &mut Evaluation<'_>,
            _parameters: &[f64],
            _partials: &mut [[f64; 3]],
        ) -> Result<(), PropagationError> {
            evaluation.context.record_orientation(self.0);
            Err(PropagationError::NumericalFailure(
                "SI acceleration overflow".into(),
            ))
        }
    }

    #[test]
    fn dp853_restarts_the_arc_on_dp54_where_si_scaling_overflows() {
        // Each force is finite in km/s² and leaves the binary64 range in
        // m/s²: alone (two-body gravity at 1e-150 km, mu = 5e305 km³/s²),
        // summed (two 1e305 km/s² empirical terms), or through a parameter
        // partial (SRP with an area-to-mass ratio of 1e315 m²/kg). The last
        // arc is force-free and leaves the binary64 range in metres after
        // accepted steps, at 1.8e305 km, while staying below 1.1e306 km.
        let tiny = |step: f64| IntegratorOptions {
            initial_step: step,
            max_step: step,
            min_step: 1.0e-308,
            ..IntegratorOptions::default()
        };
        let empirical = || {
            EmpiricalRtnAcceleration::new()
                .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, 1.0e305)
                .expect("empirical term")
        };
        let mut summed = CompositeForceModel::new();
        summed.add(Box::new(empirical()));
        summed.add(Box::new(empirical()));
        let summed_parameters = summed
            .parameters()
            .into_iter()
            .map(|p| p.value)
            .collect::<Vec<_>>();
        let srp = SolarRadiationPressure::with_pressure_and_spacecraft(
            1.0,
            1.0e305,
            1.0e-10,
            4.56e-6,
            1.495_978_707e11,
        )
        .expect("SRP");
        let earth = TwoBodyGravity::default();
        let heavy = TwoBodyGravity { mu: 5.0e305 };
        let free = TwoBodyGravity { mu: 0.0 };
        // Equations, initial position and velocity, span, options, and the
        // numbers of matrix columns to run with. Each case runs with the
        // trajectory alone and with the matrix columns, except SRP, whose
        // overflow is in its parameter partial.
        type Case<'a> = (
            VariationalEquations<'a>,
            [f64; 3],
            [f64; 3],
            f64,
            IntegratorOptions,
            &'a [usize],
        );
        let cases: [Case<'_>; 5] = [
            (
                VariationalEquations {
                    force: &earth,
                    parameters: &[],
                    sensitivity_parameters: &[],
                },
                [1.0e-150, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0e-306,
                tiny(1.0e-306),
                &[0, 6],
            ),
            (
                VariationalEquations {
                    force: &heavy,
                    parameters: &[],
                    sensitivity_parameters: &[],
                },
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                1.0e-305,
                tiny(1.0e-305),
                &[0, 6],
            ),
            (
                VariationalEquations {
                    force: &summed,
                    parameters: &summed_parameters,
                    sensitivity_parameters: &[],
                },
                [7_000.0, 0.0, 0.0],
                [0.0, 7.0, 0.0],
                1.0e-305,
                tiny(1.0e-305),
                &[0, 6],
            ),
            (
                VariationalEquations {
                    force: &srp,
                    parameters: &[0.0],
                    sensitivity_parameters: &[0],
                },
                [26_560.0, 0.0, 0.0],
                [0.0, 3.874, 0.0],
                1.0e-305,
                tiny(1.0e-305),
                &[7],
            ),
            (
                VariationalEquations {
                    force: &free,
                    parameters: &[],
                    sensitivity_parameters: &[],
                },
                [1.0e304, 0.0, 0.0],
                [1.0e303, 0.0, 0.0],
                1_000.0,
                IntegratorOptions::default(),
                &[0, 6],
            ),
        ];
        let ctx = PropagationContext::default();
        for (index, (equations, r0, v0, span, options, column_counts)) in cases.iter().enumerate() {
            // From J2000, where the shortest spans are representable.
            let (epoch_map, from) = TtEpochMap::from_initial_tdb(0.0);
            let to = epoch_map.dp853_anchor_for_tdb(*span);
            assert!(to.elapsed > 0.0);
            let system = System {
                force: ForceEval::Variational(equations),
                epoch_map,
                ctx: &ctx,
            };
            for &columns in *column_counts {
                let y = Augmented::from_components(Vector3::from(*r0), Vector3::from(*v0), columns);
                let mut restarted = dense_collector();
                let mut direct = dense_collector();
                let result = system.dp853(y.clone(), from, &[to], options, Some(&mut restarted));
                let expected = system.dp54_samples(y, from, &[to], options, Some(&mut direct));
                if index == 0 && columns != 0 {
                    // The kilometre position partials, 2 mu / r^3, overflow
                    // too: the SI failure stands.
                    assert!(
                        matches!(
                            &result,
                            Err(PropagationError::NumericalFailure(detail))
                                if detail != SI_SCALING_OVERFLOW
                        ),
                        "{:?}",
                        result.err()
                    );
                    assert!(expected.is_err());
                    continue;
                }
                let samples = result
                    .unwrap_or_else(|error| panic!("case {index}, {columns} columns: {error:?}"));
                let expected = expected.expect("kilometre DP54");
                assert_eq!(samples.len(), 1);
                assert_eq!(
                    augmented_bits(&samples[0]),
                    augmented_bits(&expected[0]),
                    "case {index}, {columns} columns"
                );
                assert_eq!(
                    collector_bits(&restarted),
                    collector_bits(&direct),
                    "case {index}, {columns} columns"
                );
            }
        }

        // A UT1 departure found by the discarded attempt is not reported.
        let provider = crate::astro::frames::Iers2010EarthOrientationProvider::new(
            [51_544, 51_545]
                .map(|mjd_utc| crate::astro::frames::Iers2010EopSample {
                    mjd_utc,
                    xp_arcsec: 0.043,
                    yp_arcsec: 0.377,
                    ut1_minus_utc_s: 0.355,
                    lod_s: 0.0,
                    dx_arcsec: 0.0,
                    dy_arcsec: 0.0,
                    pole_rates_rad_s: None,
                })
                .to_vec(),
        )
        .expect("EOP table")
        .with_validity(crate::astro::time::ValidityMode::Permissive);
        let degraded = crate::astro::frames::EarthOrientationProvider::orientation_at_tdb_seconds(
            &provider, EPOCH,
        )
        .expect("permissive orientation");
        assert!(degraded.ut1_degraded().is_some());
        let force = SiFailureAfterDeparture(degraded);
        let equations = VariationalEquations {
            force: &force,
            parameters: &[],
            sensitivity_parameters: &[],
        };
        let (epoch_map, from) = TtEpochMap::from_initial_tdb(EPOCH);
        let to = epoch_map.dp853_anchor_for_tdb(EPOCH + 60.0);
        let ctx = PropagationContext::default();
        let system = System {
            force: ForceEval::Variational(&equations),
            epoch_map,
            ctx: &ctx,
        };
        let y = Augmented::from_components(
            Vector3::new(7_000.0, 0.0, 0.0),
            Vector3::new(0.0, 7.5, 0.0),
            0,
        );
        let samples = system
            .dp853(y, from, &[to], &IntegratorOptions::default(), None)
            .expect("kilometre DP54 restart");
        assert_eq!(
            samples[0].velocity.map(f64::to_bits),
            Vector3::new(0.0, 7.5, 0.0).map(f64::to_bits)
        );
        assert_eq!(ctx.ut1_departure(), None);
        // The same evaluation kept records its departure.
        let mut evaluation = Evaluation::new(
            epoch_map.tt_at(0.0).expect("origin"),
            &[7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0],
            &ctx,
        );
        assert!(force.accumulate_si(&mut evaluation, &[], &mut []).is_err());
        assert_eq!(ctx.ut1_departure(), degraded.ut1_degraded());
    }

    /// A force without effect that records the epoch of every evaluation.
    #[derive(Default)]
    struct EpochRecorder(std::sync::Mutex<Vec<f64>>);

    impl ForceModel for EpochRecorder {
        fn acceleration(
            &self,
            state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<Vector3<f64>, PropagationError> {
            self.0
                .lock()
                .expect("recorder")
                .push(state.epoch_tdb_seconds);
            Ok(Vector3::zeros())
        }

        fn acceleration_partials(
            &self,
            _parameters: &[f64],
            _state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<crate::astro::forces::AccelerationPartials, PropagationError> {
            Ok(crate::astro::forces::AccelerationPartials::zeros())
        }
    }

    #[test]
    fn the_force_models_receive_each_requested_tdb_and_nothing_outside_the_span() {
        let recorder = std::sync::Arc::new(EpochRecorder::default());
        let mut composite = CompositeForceModel::new();
        composite.add(Box::new(TwoBodyGravity::default()));
        composite.add(Box::new(std::sync::Arc::clone(&recorder)));
        let tdb: Vec<f64> = (1..=6)
            .map(|step| EPOCH + 600.0 * f64::from(step))
            .collect();
        let mut epochs = from_epoch(&tdb);
        // A label one unit in the last place off the series is used as given.
        epochs[2].tdb_j2000_s = epochs[2].tdb_j2000_s.next_up();
        propagate_variational(
            gnss_state(),
            &epochs,
            &VariationalEquations {
                force: &composite,
                parameters: &[],
                sensitivity_parameters: &[],
            },
            IntegratorKind::Dp54,
            &tight_options(),
            &PropagationContext::default(),
        )
        .expect("propagation");
        let recorded = recorder.0.lock().expect("recorder");
        for epoch in &epochs {
            assert!(recorded.contains(&epoch.tdb_j2000_s), "{epoch:?}");
        }
        let last = epochs[epochs.len() - 1].tdb_j2000_s;
        assert!(recorded
            .iter()
            .all(|&epoch| (EPOCH..=last).contains(&epoch)));
        assert!(recorded.contains(&EPOCH));
    }

    #[test]
    fn dp853_cartesian_tolerances_bounds_singular_and_nonpositive_mu_cases() {
        let position_error = 1.0e-6;
        let mu = MU_EARTH * 1.0e9;

        // Zero and underflowing initial radius with nonzero velocity must bound velocity
        // by position_error rather than leaving +inf in absolute[3..6].
        for initial in [
            [0.0, 0.0, 0.0, 1_000.0, 0.0, 0.0, 1.0],
            [1.0e-200, 0.0, 0.0, 1_000.0, 0.0, 0.0, 1.0],
        ] {
            let (absolute, relative) = dp853_cartesian_tolerances(&initial, position_error, mu);
            assert_eq!(absolute[3..6], [position_error; 3]);
            assert_eq!(relative, [0.0; 7]);
        }

        // Non-positive and overflowing mu bound velocity by position_error instead of
        // leaving negative or +inf tolerances.
        let leo = [7_000_000.0, 0.0, 0.0, 0.0, 7_500.0, 0.0, 1.0];
        for bad_mu in [-1.0e9, 0.0, f64::INFINITY] {
            let (absolute, relative) = dp853_cartesian_tolerances(&leo, position_error, bad_mu);
            assert_eq!(absolute[3..6], [position_error; 3]);
            assert!(relative[0] > 0.0 && relative[0].is_finite());
        }

        // Underflowing velocity tolerance (either tiny mu or overflowing |v| * r^2)
        // bounds velocity by position_error instead of leaving 0.0 in absolute[3..6].
        for (state, test_mu) in [
            ([1.0e18, 0.0, 0.0, 0.0, 7_500.0, 0.0, 1.0], 1.0e-291),
            ([1.0e153, 0.0, 0.0, 0.0, 1.0e10, 0.0, 1.0], mu),
        ] {
            let (absolute, relative) = dp853_cartesian_tolerances(&state, position_error, test_mu);
            assert_eq!(absolute[3..6], [position_error; 3]);
            assert!(relative[0] > 0.0 && relative[0].is_finite());
        }

        // Orekit's zero-velocity case with finite positive r^2 and mu keeps +inf velocity
        // tolerance, and a nominal orbit preserves Orekit's tolerances bit for bit.
        let zero_v = [7_000_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let (absolute, relative) = dp853_cartesian_tolerances(&zero_v, position_error, mu);
        assert!(absolute[3..6].iter().all(|v| v.is_infinite() && *v > 0.0));
        assert!(relative[0] > 0.0 && relative[0].is_finite());

        let (actual_abs, actual_rel) = dp853_cartesian_tolerances(&leo, position_error, mu);
        let (expected_abs, expected_rel) = cartesian_tolerances(&leo, position_error, mu);
        assert_eq!(actual_abs.map(f64::to_bits), expected_abs.map(f64::to_bits));
        assert_eq!(actual_rel.map(f64::to_bits), expected_rel.map(f64::to_bits));
    }

    #[test]
    fn dp853_offset_origin_checks_start_end_and_span_limits() {
        let (nominal_map, _) = TtEpochMap::from_initial_tdb(EPOCH);
        let expected = nominal_map.tt_at(0.0).expect("nominal origin");
        assert_eq!(
            dp853_offset_origin(&nominal_map, 0.0, 3_600.0),
            Some(expected)
        );
        assert_eq!(
            dp853_offset_origin(&nominal_map, 0.0, -3_600.0),
            Some(expected)
        );

        // Start outside Offset range.
        let (past_max_map, _) = TtEpochMap::from_initial_tdb(1.71e20);
        assert_eq!(dp853_offset_origin(&past_max_map, 0.0, -1.0e18), None);

        // Start inside Offset range, end outside Offset range (forward and backward).
        let (near_pos_map, _) = TtEpochMap::from_initial_tdb(1.70e20);
        assert!(near_pos_map.tt_at(0.0).is_ok());
        assert_eq!(dp853_offset_origin(&near_pos_map, 0.0, 1.0e18), None);

        let (near_neg_map, _) = TtEpochMap::from_initial_tdb(-1.70e20);
        assert!(near_neg_map.tt_at(0.0).is_ok());
        assert_eq!(dp853_offset_origin(&near_neg_map, 0.0, -1.0e18), None);

        let (zero_map, _) = TtEpochMap::from_initial_tdb(0.0);
        assert_eq!(dp853_offset_origin(&zero_map, 0.0, 1.0e21), None);
        assert_eq!(dp853_offset_origin(&zero_map, 0.0, -1.0e21), None);

        // Both endpoints inside Offset range, but span exceeds Offset range.
        let (neg_span_map, _) = TtEpochMap::from_initial_tdb(-1.0e20);
        assert!(neg_span_map.tt_at(0.0).is_ok());
        assert_eq!(dp853_offset_origin(&neg_span_map, 0.0, 2.0e20), None);

        let (pos_span_map, _) = TtEpochMap::from_initial_tdb(1.0e20);
        assert!(pos_span_map.tt_at(0.0).is_ok());
        assert_eq!(dp853_offset_origin(&pos_span_map, 0.0, -2.0e20), None);

        // Largest f64 representable as an Offset leaves no one-ULP headroom.
        let max_offset_f64 = 5_192_296_858_534_827.0 * 32_768.0;
        assert!(Offset::from_seconds(max_offset_f64).is_some());
        assert!(Offset::from_seconds(max_offset_f64.next_up()).is_none());
        assert_eq!(dp853_offset_origin(&zero_map, 0.0, max_offset_f64), None);

        // Non-finite spans fall back cleanly.
        for bad_end in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(dp853_offset_origin(&zero_map, 0.0, bad_end), None);
        }
    }
}

#[cfg(test)]
mod unread_field_tests {
    use super::super::api::{stated_unread_field, without_unread_fields};
    use super::super::{ForceModelKind, StatePropagator};
    use super::*;

    const FIELDS: [&str; 6] = [
        "abs_tol",
        "rel_tol",
        "min_step",
        "max_step",
        "initial_step",
        "max_steps",
    ];

    /// The default options with one field at another valid value, under which
    /// a method that reads the field gives another result for [`run`].
    fn with_one_changed(field: &str) -> IntegratorOptions {
        let mut options = IntegratorOptions::default();
        // A new field needs a value here and a row in `FIELDS`.
        let IntegratorOptions {
            method: _,
            abs_tol,
            rel_tol,
            min_step,
            max_step,
            initial_step,
            max_steps,
            dense_output: _,
        } = &mut options;
        match field {
            "abs_tol" => *abs_tol = 1.0e-6,
            "rel_tol" => *rel_tol = 1.0e-9,
            "min_step" => *min_step = 1_800.0,
            "max_step" => *max_step = 20.0,
            "initial_step" => *initial_step = 7.0,
            "max_steps" => *max_steps = 3,
            _ => unreachable!("{field}"),
        }
        options
    }

    fn run(kind: IntegratorKind, options: IntegratorOptions) -> Result<[u64; 6], PropagationError> {
        let result = StatePropagator::new(
            0.0,
            [7_000.0, 0.0, 0.0],
            [0.0, 6.5, 4.5],
            ForceModelKind::two_body_j2(),
            kind,
        )
        .with_options(options)
        .propagate_to(5_400.0)?;
        let [x, y, z] = result.final_state.position_array();
        let [vx, vy, vz] = result.final_state.velocity_array();
        Ok([x, y, z, vx, vy, vz].map(f64::to_bits))
    }

    #[test]
    fn every_field_is_refused_or_changes_the_result() {
        let mut refused = Vec::new();
        for kind in [IntegratorKind::Rk4, IntegratorKind::Dp54] {
            for method in [
                None,
                Some(IntegrationMethod::Automatic),
                Some(IntegrationMethod::RungeKutta4),
                Some(IntegrationMethod::DormandPrince54),
                Some(IntegrationMethod::DormandPrince853),
            ] {
                let base = IntegratorOptions::default().with_method(method);
                let runs = integration_method(kind, &base);
                let name = match runs {
                    IntegrationMethod::RungeKutta4 => "Runge-Kutta 4 runs",
                    IntegrationMethod::DormandPrince853 => "Dormand-Prince 8(5,3) runs",
                    _ => "",
                };
                let expected = run(kind, base).expect("default options");
                for field in FIELDS {
                    let options = with_one_changed(field).with_method(method);
                    let result = run(kind, options);
                    let context = format!("{kind:?} {method:?} {field}: {result:?}");
                    let unread =
                        stated_unread_field(runs, options, &[IntegratorOptions::default()]);
                    if let Some(unread) = unread {
                        assert_eq!(unread.name, field);
                        let Err(PropagationError::InvalidInput(text)) = &result else {
                            panic!("{context}");
                        };
                        assert!(text.starts_with(&format!("{field}: {name}")), "{context}");
                        refused.push((runs, field));
                        // The field has no effect: without it the result has
                        // the bits of the default options.
                        let reset = without_unread_fields(runs, options);
                        assert_eq!(run(kind, reset).as_ref(), Ok(&expected), "{context}");
                    } else {
                        assert_ne!(result.as_ref(), Ok(&expected), "{context}");
                        assert!(
                            !matches!(result, Err(PropagationError::InvalidInput(_))),
                            "{context}"
                        );
                    }
                }
            }
        }
        // RK4 runs in 4 of the 10 combinations, 8(5,3) in 3.
        assert_eq!(refused.len(), 4 * 4 + 3 * 2);
    }

    #[test]
    fn a_stated_default_counts_as_not_stated() {
        let default = IntegratorOptions::default();
        for kind in [IntegratorKind::Rk4, IntegratorKind::Dp54] {
            let stated = default
                .with_abs_tol(1.0e-9)
                .with_rel_tol(1.0e-12)
                .with_min_step(1.0e-6)
                .with_max_step(3_600.0)
                .with_initial_step(60.0);
            assert_eq!(run(kind, stated), run(kind, default));
        }
    }
}
