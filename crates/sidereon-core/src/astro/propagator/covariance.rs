//! Covariance transport along numerical trajectories.

use crate::astro::covariance::{
    finite6, kinematic_covariance6, rtn_frame_rotation, symmetrize6, Covariance6, RtnFrameError,
};
use crate::astro::error::PropagationError;
use crate::astro::forces::ForceModel;
use crate::astro::math::portable::solve_lu6;
use crate::astro::propagator::api::PropagationContext;
use crate::astro::propagator::dynamics::OrbitalDynamics;
use crate::astro::propagator::numerical::{
    covariance_difference_step, map_covariance6_error, perturb_state, state_vector, StatePropagator,
};
use crate::astro::propagator::tt::{TtEpochMap, TtSegment};
use crate::astro::propagator::variational::{
    propagate_anchored_trajectory, propagate_anchored_variational,
};
use crate::astro::propagator::{
    StateTransitionMatrix, VariationalEpoch, VariationalEquations, VariationalState,
};
use crate::astro::state::CartesianState;
use nalgebra::{Matrix6, Matrix6xX};

/// Frame a 6x6 state covariance is expressed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceFrame {
    /// The propagator's inertial frame.
    Inertial,
    /// Satellite-relative radial, transverse, normal axes.
    Rtn,
}

/// A covariance plus the frame label it is expressed in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabeledCovariance6 {
    /// Initial 6x6 state covariance passed to
    /// [`StatePropagator::propagate_covariance`]. If `frame` is
    /// [`CovarianceFrame::Rtn`], the propagator rotates it to inertial axes at
    /// the initial state before transport.
    pub covariance: Covariance6,
    /// Frame in which `covariance` is supplied. [`CovarianceFrame::Inertial`]
    /// selects direct transport, while [`CovarianceFrame::Rtn`] selects the
    /// initial RTN-to-ECI covariance transform.
    pub frame: CovarianceFrame,
}

/// Process-noise model for covariance transport.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ProcessNoise {
    /// Pure Phi P Phi^T transport.
    #[default]
    None,
    /// Per-axis white acceleration PSD in RTN, km^2/s^3.
    RtnAccelerationPsd {
        /// Radial component of the RTN white-acceleration PSD, in km^2/s^3.
        /// Validation rejects non-finite or negative values; transport uses
        /// this component in the radial position/velocity covariance terms
        /// with `|dt|^3 / 3`, `|dt|^2 / 2`, and `|dt|` factors.
        q_radial_km2_s3: f64,
        /// Transverse component of the RTN white-acceleration PSD, in
        /// km^2/s^3. Validation rejects non-finite or negative values;
        /// transport uses this component in the transverse position/velocity
        /// covariance terms with `|dt|^3 / 3`, `|dt|^2 / 2`, and `|dt|` factors.
        q_transverse_km2_s3: f64,
        /// Normal component of the RTN white-acceleration PSD, in km^2/s^3.
        /// Validation rejects non-finite or negative values; transport uses
        /// this component in the normal position/velocity covariance terms
        /// with `|dt|^3 / 3`, `|dt|^2 / 2`, and `|dt|` factors.
        q_normal_km2_s3: f64,
    },
}

/// Options for a covariance propagation run.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CovariancePropagationOptions {
    /// Process-noise model validated and applied by
    /// [`StatePropagator::propagate_covariance`] and
    /// [`transport_covariance`]. The default is [`ProcessNoise::None`]; RTN
    /// PSD noise is evaluated using each segment's midpoint state, rotated
    /// into inertial axes, and added after `Phi * P * Phi^T` transport.
    pub process_noise: ProcessNoise,
    /// Frame used for each returned [`CovarianceNode`] covariance. The default
    /// is [`CovarianceFrame::Inertial`]; [`CovarianceFrame::Rtn`] applies the
    /// ECI-to-RTN transform at each node, so
    /// [`CovarianceEphemeris::covariance_at`] rejects that ephemeris.
    pub output_frame: CovarianceFrame,
}

impl Default for CovariancePropagationOptions {
    fn default() -> Self {
        Self {
            process_noise: ProcessNoise::None,
            output_frame: CovarianceFrame::Inertial,
        }
    }
}

/// State plus covariance at one requested epoch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovarianceNode {
    /// The propagated Cartesian state, always in the inertial frame.
    pub state: CartesianState,
    /// The covariance expressed in `frame`.
    pub covariance: Covariance6,
    /// Frame used by `covariance`.
    pub frame: CovarianceFrame,
}

/// Ordered result of a covariance propagation run.
#[derive(Debug, Clone, PartialEq)]
pub struct CovarianceEphemeris {
    nodes: Vec<CovarianceNode>,
}

impl CovarianceEphemeris {
    /// Borrow the propagated nodes in request order.
    pub fn nodes(&self) -> &[CovarianceNode] {
        &self.nodes
    }

    /// Number of propagated nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether this result contains no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Interpolate an inertial covariance inside the node span.
    ///
    /// Exact node hits return the stored covariance without a factorization
    /// round trip. RTN ephemerides are rejected because the RTN frame at a query
    /// epoch is undefined unless that epoch is propagated as a node.
    pub fn covariance_at(&self, epoch_tdb_seconds: f64) -> Result<Covariance6, PropagationError> {
        crate::validate::finite(epoch_tdb_seconds, "epoch_tdb_seconds").map_err(|error| {
            PropagationError::InvalidInput(format!("{} {}", error.field(), error.reason()))
        })?;
        if self.nodes.is_empty() {
            return Err(PropagationError::InvalidInput(
                "covariance ephemeris is empty".to_string(),
            ));
        }
        if self
            .nodes
            .iter()
            .any(|node| node.frame != CovarianceFrame::Inertial)
        {
            return Err(PropagationError::InvalidInput(
                "covariance_at requires inertial covariance nodes; request the epoch as a propagation node for RTN output".to_string(),
            ));
        }

        for node in &self.nodes {
            if node.state.epoch_tdb_seconds == epoch_tdb_seconds {
                return Ok(node.covariance);
            }
        }

        for pair in self.nodes.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let ta = a.state.epoch_tdb_seconds;
            let tb = b.state.epoch_tdb_seconds;
            if ta == tb {
                continue;
            }
            let inside = (ta <= epoch_tdb_seconds && epoch_tdb_seconds <= tb)
                || (tb <= epoch_tdb_seconds && epoch_tdb_seconds <= ta);
            if inside {
                let u = (epoch_tdb_seconds - ta) / (tb - ta);
                return crate::astro::covariance::interpolate_covariance_psd(
                    &a.covariance,
                    &b.covariance,
                    u,
                )
                .map_err(map_covariance6_error);
            }
        }

        Err(PropagationError::InvalidInput(
            "epoch_tdb_seconds outside covariance ephemeris span".to_string(),
        ))
    }
}

/// One caller-supplied covariance transport segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovarianceSegment {
    /// Segment state-transition matrix.
    pub stm: StateTransitionMatrix,
    /// Segment duration in seconds. Process noise uses the absolute value.
    pub dt_seconds: f64,
    /// State whose RTN axes rotate segment process noise into inertial axes.
    pub q_rotation_state: CartesianState,
}

impl StatePropagator {
    /// Propagate the initial state and covariance to each requested epoch.
    ///
    /// A RTN-labeled input is first rotated to inertial axes at the initial
    /// state. Epochs must be monotonic from the initial epoch, with repeated
    /// epochs allowed. The output covariance is expressed in the requested
    /// frame at each node.
    pub fn propagate_covariance(
        &self,
        initial: LabeledCovariance6,
        epochs_tdb_seconds: &[f64],
        options: &CovariancePropagationOptions,
    ) -> Result<CovarianceEphemeris, PropagationError> {
        let ctx = PropagationContext::default();
        self.propagate_covariance_with_context(initial, epochs_tdb_seconds, options, &ctx)
    }

    /// Propagate the initial state and covariance to each requested epoch with
    /// an explicit propagation context.
    ///
    /// Passing [`PropagationContext::default`] is equivalent to
    /// [`Self::propagate_covariance`]. Node states match
    /// [`Self::ephemeris_with_context`] bit for bit. With Dormand–Prince
    /// 8(5,3), the states and transition matrices sample the same continuous
    /// arc. Where its variational equations fail with
    /// [`PropagationError::NumericalFailure`] and the trajectory does not,
    /// the matrices are central differences of trajectories from perturbed
    /// initial states over the same epochs. Without process noise, each
    /// matrix transports the initial covariance directly.
    pub fn propagate_covariance_with_context(
        &self,
        initial: LabeledCovariance6,
        epochs_tdb_seconds: &[f64],
        options: &CovariancePropagationOptions,
        ctx: &PropagationContext,
    ) -> Result<CovarianceEphemeris, PropagationError> {
        validate_initial_state(self.initial)?;
        validate_epochs_monotonic(self.initial.epoch_tdb_seconds, epochs_tdb_seconds)?;
        validate_process_noise(options.process_noise)?;

        let force = self.force_model_with_drag()?;
        let covariance0 = match initial.frame {
            CovarianceFrame::Inertial => initial.covariance,
            CovarianceFrame::Rtn => {
                covariance_rtn_to_eci_for_propagation(&initial.covariance, &self.initial)?
            }
        };
        if self.uses_dp853() {
            return self.dp853_covariance(
                covariance0,
                epochs_tdb_seconds,
                options,
                force.as_ref(),
                ctx,
            );
        }

        let dynamics = OrbitalDynamics {
            force_model: force.as_ref(),
        };
        let (epoch_map, mut from) = TtEpochMap::from_initial_tdb(self.initial.epoch_tdb_seconds);
        let mut current_state = self.initial;
        let mut current_covariance = covariance0;
        let mut nodes = Vec::with_capacity(epochs_tdb_seconds.len());

        for &epoch in epochs_tdb_seconds {
            let to = epoch_map.anchor_for_tdb(epoch);
            if to.elapsed != from.elapsed {
                let segment = TtSegment { from, to };
                let dt = to.elapsed - from.elapsed;
                let q_rotation_state = segment_q_rotation_state(
                    self,
                    current_state,
                    epoch_map,
                    segment,
                    options,
                    &dynamics,
                    ctx,
                )?;
                let stm = self.state_transition_matrix_between_segment(
                    current_state,
                    epoch_map,
                    segment,
                    &dynamics,
                    ctx,
                )?;
                let final_state = self
                    .run_segment(current_state, epoch_map, segment, &dynamics, ctx)?
                    .final_state;
                let segments = [CovarianceSegment {
                    stm,
                    dt_seconds: dt,
                    q_rotation_state,
                }];
                let transported =
                    transport_covariance(current_covariance, &segments, options.process_noise)?;
                current_covariance = transported[1];
                current_state = final_state;
            } else if epoch != current_state.epoch_tdb_seconds {
                current_state.epoch_tdb_seconds = epoch;
            }
            from = to;

            nodes.push(CovarianceNode {
                state: current_state,
                covariance: express_output_covariance(
                    current_covariance,
                    current_state,
                    options.output_frame,
                )?,
                frame: options.output_frame,
            });
        }

        Ok(CovarianceEphemeris { nodes })
    }

    fn dp853_covariance(
        &self,
        covariance0: Covariance6,
        epochs: &[f64],
        options: &CovariancePropagationOptions,
        force: &dyn ForceModel,
        ctx: &PropagationContext,
    ) -> Result<CovarianceEphemeris, PropagationError> {
        let noisy = match options.process_noise {
            ProcessNoise::None => false,
            ProcessNoise::RtnAccelerationPsd {
                q_radial_km2_s3,
                q_transverse_km2_s3,
                q_normal_km2_s3,
            } => [q_radial_km2_s3, q_transverse_km2_s3, q_normal_km2_s3]
                .iter()
                .any(|&q| q > 0.0),
        };
        let origin = self.initial.epoch_tdb_seconds;
        let (epoch_map, initial_anchor) = TtEpochMap::from_initial_tdb(origin);
        let mut from = initial_anchor;
        let mut grid = Vec::with_capacity(epochs.len());
        let mut outputs = Vec::with_capacity(epochs.len());
        for &epoch in epochs {
            let to = epoch_map.dp853_anchor_for_tdb(epoch);
            let midpoint = if noisy && to.elapsed != from.elapsed {
                let midpoint = from.tdb + 0.5 * (to.tdb - from.tdb);
                let mid = epoch_map.dp853_anchor_for_tdb(midpoint);
                let index = grid.len();
                grid.push(VariationalEpoch {
                    tdb_j2000_s: mid.tdb,
                    elapsed_tt_s: mid.elapsed,
                });
                Some(index)
            } else {
                None
            };
            outputs.push((grid.len(), midpoint, to.elapsed - from.elapsed));
            grid.push(VariationalEpoch {
                tdb_j2000_s: epoch,
                elapsed_tt_s: to.elapsed,
            });
            from = to;
        }

        let parameters = force
            .parameters()
            .into_iter()
            .map(|p| p.value)
            .collect::<Vec<_>>();
        let equations = VariationalEquations {
            force,
            parameters: &parameters,
            sensitivity_parameters: &[],
        };
        // The variational equations can leave the binary64 range where the
        // trajectory does not, such as partials of 2 mu / r³ beyond 1.8e308
        // s⁻² over an arc short enough that the transition matrix stays
        // finite. The matrices then come from central differences of the
        // trajectory. Each attempt keeps its UT1 departure apart, and only
        // the one whose result or error is returned reports it.
        let attempt = ctx.with_fresh_departure_record();
        let arc = match propagate_anchored_variational(
            self.initial,
            &grid,
            &equations,
            self.integrator,
            &self.options,
            &attempt,
        ) {
            Err(PropagationError::NumericalFailure(detail)) => {
                let differences = ctx.with_fresh_departure_record();
                match self.difference_arc(&grid, &equations, &differences) {
                    Some(arc) => {
                        ctx.merge_departure(differences.ut1_departure());
                        arc
                    }
                    None => {
                        ctx.merge_departure(attempt.ut1_departure());
                        return Err(PropagationError::NumericalFailure(detail));
                    }
                }
            }
            result => {
                ctx.merge_departure(attempt.ut1_departure());
                result?
            }
        };
        let mut covariance = covariance0;
        let mut previous_stm = Matrix6::identity();
        let mut nodes = Vec::with_capacity(epochs.len());
        for (index, midpoint, dt_seconds) in outputs {
            let sample = &arc[index];
            if let Some(midpoint) = midpoint {
                // Solve Phi_segment * Phi_previous = Phi_current.
                let relative = solve_lu6(
                    &previous_stm.transpose(),
                    &sample.state_transition.transpose(),
                )
                .ok_or_else(|| {
                    PropagationError::NumericalFailure(
                        "singular state-transition matrix in covariance transport".into(),
                    )
                })?
                .transpose();
                let segment = CovarianceSegment {
                    stm: std::array::from_fn(|i| std::array::from_fn(|j| relative[(i, j)])),
                    dt_seconds,
                    q_rotation_state: arc[midpoint].state,
                };
                covariance =
                    transport_covariance(covariance, &[segment], options.process_noise)?[1];
                previous_stm = sample.state_transition;
            } else if dt_seconds != 0.0 {
                let stm = std::array::from_fn(|i| {
                    std::array::from_fn(|j| sample.state_transition[(i, j)])
                });
                covariance = covariance0
                    .propagate_with_stm(&stm)
                    .map_err(map_covariance6_error)?;
            }
            nodes.push(CovarianceNode {
                state: sample.state,
                covariance: express_output_covariance(
                    covariance,
                    sample.state,
                    options.output_frame,
                )?,
                frame: options.output_frame,
            });
        }
        Ok(CovarianceEphemeris { nodes })
    }

    /// The trajectory over `grid`, sampled as [`Self::ephemeris_with_context`]
    /// samples it, with transition matrices from the initial state formed by
    /// central differences of twelve perturbed trajectories over the same
    /// grid, with the perturbations of [`covariance_difference_step`]. `None`
    /// where a trajectory fails or a matrix is not finite.
    fn difference_arc(
        &self,
        grid: &[VariationalEpoch],
        equations: &VariationalEquations<'_>,
        ctx: &PropagationContext,
    ) -> Option<Vec<VariationalState>> {
        let trajectory = |initial| {
            propagate_anchored_trajectory(
                initial,
                grid,
                equations,
                self.integrator,
                &self.options,
                ctx,
            )
            .ok()
        };
        let nominal = trajectory(self.initial)?;
        let initial = state_vector(&self.initial);
        let mut matrices = vec![Matrix6::<f64>::zeros(); grid.len()];
        for column in 0..6 {
            let delta = covariance_difference_step(&initial, column);
            let plus = trajectory(perturb_state(self.initial, column, delta))?;
            let minus = trajectory(perturb_state(self.initial, column, -delta))?;
            let denom = 2.0 * delta;
            for (matrix, (plus, minus)) in matrices.iter_mut().zip(plus.iter().zip(&minus)) {
                let (plus, minus) = (state_vector(plus), state_vector(minus));
                for row in 0..6 {
                    matrix[(row, column)] = (plus[row] - minus[row]) / denom;
                }
            }
        }
        if matrices.iter().flatten().any(|value| !value.is_finite()) {
            return None;
        }
        Some(
            nominal
                .into_iter()
                .zip(matrices)
                .map(|(state, state_transition)| VariationalState {
                    state,
                    state_transition,
                    sensitivity: Matrix6xX::zeros(0),
                })
                .collect(),
        )
    }
}

/// Apply covariance transport over caller-supplied segments.
///
/// The returned vector contains the initial covariance followed by one
/// covariance per segment.
pub fn transport_covariance(
    covariance0: Covariance6,
    segments: &[CovarianceSegment],
    process_noise: ProcessNoise,
) -> Result<Vec<Covariance6>, PropagationError> {
    validate_process_noise(process_noise)?;
    let mut covariances = Vec::with_capacity(segments.len() + 1);
    let mut current = covariance0;
    covariances.push(current);

    for segment in segments {
        if !finite6(&segment.stm) {
            return Err(PropagationError::NumericalFailure(
                "state_transition_matrix not finite".to_string(),
            ));
        }
        crate::validate::finite(segment.dt_seconds, "dt_seconds").map_err(|error| {
            PropagationError::InvalidInput(format!("{} {}", error.field(), error.reason()))
        })?;

        let propagated = current
            .propagate_with_stm(&segment.stm)
            .map_err(map_covariance6_error)?;
        current = if let Some(q) = process_noise_increment(segment, process_noise)? {
            let mut matrix = propagated.into_matrix();
            let q_matrix = q.as_matrix();
            for (i, row) in matrix.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    *cell += q_matrix[i][j];
                }
            }
            symmetrize6(&mut matrix);
            Covariance6::try_from_matrix(matrix).map_err(map_covariance6_error)?
        } else {
            propagated
        };
        covariances.push(current);
    }

    Ok(covariances)
}

fn segment_q_rotation_state(
    propagator: &StatePropagator,
    current_state: CartesianState,
    epoch_map: TtEpochMap,
    segment: TtSegment,
    options: &CovariancePropagationOptions,
    dynamics: &OrbitalDynamics,
    ctx: &PropagationContext,
) -> Result<CartesianState, PropagationError> {
    if matches!(options.process_noise, ProcessNoise::None) {
        return Ok(current_state);
    }
    let midpoint = segment.from.tdb + 0.5 * (segment.to.tdb - segment.from.tdb);
    let mid = epoch_map.anchor_for_tdb(midpoint);
    if mid.elapsed == segment.from.elapsed {
        Ok(current_state)
    } else {
        Ok(propagator
            .run_segment(
                current_state,
                epoch_map,
                TtSegment {
                    from: segment.from,
                    to: mid,
                },
                dynamics,
                ctx,
            )?
            .final_state)
    }
}

fn express_output_covariance(
    covariance: Covariance6,
    state: CartesianState,
    frame: CovarianceFrame,
) -> Result<Covariance6, PropagationError> {
    match frame {
        CovarianceFrame::Inertial => Ok(covariance),
        CovarianceFrame::Rtn => covariance_eci_to_rtn_for_propagation(&covariance, &state),
    }
}

fn process_noise_increment(
    segment: &CovarianceSegment,
    process_noise: ProcessNoise,
) -> Result<Option<Covariance6>, PropagationError> {
    let ProcessNoise::RtnAccelerationPsd {
        q_radial_km2_s3,
        q_transverse_km2_s3,
        q_normal_km2_s3,
    } = process_noise
    else {
        return Ok(None);
    };

    let dt = segment.dt_seconds.abs();
    if q_radial_km2_s3 == 0.0 && q_transverse_km2_s3 == 0.0 && q_normal_km2_s3 == 0.0 {
        return Ok(None);
    }
    let dt2 = dt * dt;
    let dt3 = dt2 * dt;
    let qs = [q_radial_km2_s3, q_transverse_km2_s3, q_normal_km2_s3];
    let mut matrix = [[0.0_f64; 6]; 6];
    for axis in 0..3 {
        matrix[axis][axis] = qs[axis] * dt3 / 3.0;
        matrix[axis][axis + 3] = qs[axis] * dt2 / 2.0;
        matrix[axis + 3][axis] = qs[axis] * dt2 / 2.0;
        matrix[axis + 3][axis + 3] = qs[axis] * dt;
    }
    let q_rtn = Covariance6::try_from_matrix(matrix).map_err(map_covariance6_error)?;
    covariance_rtn_to_eci_for_propagation(&q_rtn, &segment.q_rotation_state).map(Some)
}

fn validate_epochs_monotonic(
    initial_epoch: f64,
    epochs_tdb_seconds: &[f64],
) -> Result<(), PropagationError> {
    crate::validate::finite(initial_epoch, "initial.epoch_tdb_seconds").map_err(|error| {
        PropagationError::InvalidInput(format!("{} {}", error.field(), error.reason()))
    })?;
    let mut current = initial_epoch;
    let mut direction = 0.0_f64;
    for &epoch in epochs_tdb_seconds {
        crate::validate::finite(epoch, "epochs_tdb_seconds").map_err(|error| {
            PropagationError::InvalidInput(format!("{} {}", error.field(), error.reason()))
        })?;
        let dt = epoch - current;
        if dt != 0.0 {
            let sign = dt.signum();
            if direction == 0.0 {
                direction = sign;
            } else if sign != direction {
                return Err(PropagationError::InvalidInput(
                    "epochs_tdb_seconds direction reversal".to_string(),
                ));
            }
        }
        current = epoch;
    }
    Ok(())
}

fn validate_initial_state(initial: CartesianState) -> Result<(), PropagationError> {
    validate_state_vector(initial.position_array(), "initial.position_km")?;
    validate_state_vector(initial.velocity_array(), "initial.velocity_km_s")
}

fn validate_state_vector(values: [f64; 3], field: &'static str) -> Result<(), PropagationError> {
    crate::validate::finite_slice(&values, field).map_err(|error| {
        PropagationError::InvalidInput(format!("{} {}", error.field(), error.reason()))
    })
}

fn validate_process_noise(process_noise: ProcessNoise) -> Result<(), PropagationError> {
    let ProcessNoise::RtnAccelerationPsd {
        q_radial_km2_s3,
        q_transverse_km2_s3,
        q_normal_km2_s3,
    } = process_noise
    else {
        return Ok(());
    };

    validate_q("q_radial_km2_s3", q_radial_km2_s3)?;
    validate_q("q_transverse_km2_s3", q_transverse_km2_s3)?;
    validate_q("q_normal_km2_s3", q_normal_km2_s3)
}

fn validate_q(field: &'static str, value: f64) -> Result<(), PropagationError> {
    if !value.is_finite() {
        return Err(PropagationError::InvalidInput(format!(
            "{field} not finite"
        )));
    }
    if value < 0.0 {
        return Err(PropagationError::InvalidInput(format!("{field} negative")));
    }
    Ok(())
}

fn map_rtn_frame_error(error: RtnFrameError) -> PropagationError {
    PropagationError::InvalidInput(format!("covariance frame {}", error.message()))
}

fn covariance_rtn_to_eci_for_propagation(
    covariance: &Covariance6,
    state: &CartesianState,
) -> Result<Covariance6, PropagationError> {
    let rotation = rtn_frame_rotation(state).map_err(map_rtn_frame_error)?;
    kinematic_covariance6(covariance, rotation, true).map_err(map_covariance6_error)
}

fn covariance_eci_to_rtn_for_propagation(
    covariance: &Covariance6,
    state: &CartesianState,
) -> Result<Covariance6, PropagationError> {
    let rotation = rtn_frame_rotation(state).map_err(map_rtn_frame_error)?;
    kinematic_covariance6(covariance, rotation, false).map_err(map_covariance6_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::constants::MU_EARTH;
    use crate::astro::covariance::{
        covariance_congruence6_checked, eci_to_rtn_covariance6, interpolate_covariance_psd,
        rtn_to_eci_covariance6, rtn_to_eci_rotation, Mat6,
    };
    use crate::astro::forces::{DragForce, DragParameters, SpaceWeather};
    use crate::astro::math::mat3::{self, Mat3};
    use crate::astro::propagator::{
        propagate_variational, ForceModelKind, IntegrationMethod, IntegratorKind, IntegratorOptions,
    };
    use crate::astro::relative::cw_stm;
    use nalgebra::SMatrix;
    use std::f64::consts::PI;

    fn circular_propagator() -> StatePropagator {
        let r: f64 = 7000.0;
        let v = (MU_EARTH / r).sqrt();
        StatePropagator::new(
            0.0,
            [r, 0.0, 0.0],
            [0.0, v, 0.0],
            ForceModelKind::two_body(),
            IntegratorKind::Rk4,
        )
        .with_options(IntegratorOptions {
            initial_step: 2.0,
            ..IntegratorOptions::default()
        })
    }

    fn test_covariance() -> Covariance6 {
        Covariance6::from_diagonal([1.0e-4, 2.0e-4, 3.0e-4, 1.0e-8, 2.0e-8, 3.0e-8]).unwrap()
    }

    fn coupled_covariance() -> Covariance6 {
        covariance_from_lower([
            [0.4, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.02, 0.5, 0.0, 0.0, 0.0, 0.0],
            [-0.01, 0.03, 0.3, 0.0, 0.0, 0.0],
            [1.0e-5, 2.0e-5, 0.0, 4.0e-4, 0.0, 0.0],
            [0.0, -2.0e-5, 3.0e-5, 1.0e-5, 5.0e-4, 0.0],
            [1.0e-5, 0.0, -1.0e-5, 0.0, 2.0e-5, 3.0e-4],
        ])
    }

    #[test]
    fn multi_epoch_no_noise_matches_segment_chaining() {
        let propagator = circular_propagator();
        let covariance0 = test_covariance();
        let epochs = [0.0, 60.0, 120.0];

        let ephemeris = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions::default(),
            )
            .expect("covariance ephemeris");

        assert_eq!(ephemeris.len(), 3);
        assert_eq!(ephemeris.nodes()[0].covariance, covariance0);
        assert_eq!(ephemeris.nodes()[2].state.epoch_tdb_seconds, 120.0);
        assert!(ephemeris.nodes()[2].covariance.is_positive_semidefinite());

        let (_, single_segment) = propagator
            .propagate_state_with_covariance(covariance0, 60.0)
            .expect("single segment covariance");
        assert_eq!(ephemeris.nodes()[1].covariance, single_segment);
    }

    #[test]
    fn zero_span_and_repeated_epochs_reuse_current_node() {
        let propagator = circular_propagator();
        let covariance0 = coupled_covariance();
        let ephemeris = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &[0.0, 60.0, 60.0],
                &CovariancePropagationOptions::default(),
            )
            .expect("covariance ephemeris");

        assert_eq!(ephemeris.nodes()[0].state, propagator.initial);
        assert_eq!(ephemeris.nodes()[0].covariance, covariance0);
        assert_eq!(ephemeris.nodes()[1], ephemeris.nodes()[2]);
    }

    #[test]
    fn rtn_output_is_labeled_and_round_trips_to_inertial() {
        let propagator = circular_propagator();
        let covariance0 = test_covariance();
        let epochs = [120.0];

        let inertial = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions::default(),
            )
            .expect("inertial covariance ephemeris");
        let rtn = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions {
                    output_frame: CovarianceFrame::Rtn,
                    ..CovariancePropagationOptions::default()
                },
            )
            .expect("RTN covariance ephemeris");

        assert_eq!(rtn.nodes()[0].frame, CovarianceFrame::Rtn);
        let round_trip =
            rtn_to_eci_covariance6(&rtn.nodes()[0].covariance, &rtn.nodes()[0].state).unwrap();
        for i in 0..6 {
            for j in 0..6 {
                let expected = inertial.nodes()[0].covariance.as_matrix()[i][j];
                let actual = round_trip.as_matrix()[i][j];
                assert!((actual - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
            }
        }
    }

    #[test]
    fn process_noise_increases_velocity_variance() {
        let propagator = circular_propagator();
        let covariance0 = test_covariance();
        let epochs = [60.0, 120.0];
        let options = CovariancePropagationOptions {
            process_noise: ProcessNoise::RtnAccelerationPsd {
                q_radial_km2_s3: 1.0e-12,
                q_transverse_km2_s3: 2.0e-12,
                q_normal_km2_s3: 3.0e-12,
            },
            output_frame: CovarianceFrame::Inertial,
        };

        let no_noise = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions::default(),
            )
            .expect("no-noise covariance ephemeris");
        let with_noise = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &options,
            )
            .expect("noise covariance ephemeris");

        let no_noise_trace = velocity_trace(no_noise.nodes()[1].covariance);
        let with_noise_trace = velocity_trace(with_noise.nodes()[1].covariance);
        assert!(with_noise_trace > no_noise_trace);
        assert!(with_noise.nodes()[1].covariance.is_positive_semidefinite());
    }

    #[test]
    fn zero_process_noise_matches_none_bit_for_bit() {
        let state = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 0.0]);
        let segment = CovarianceSegment {
            stm: identity6(),
            dt_seconds: 120.0,
            q_rotation_state: state,
        };
        let covariance0 = coupled_covariance();

        let none = transport_covariance(covariance0, &[segment], ProcessNoise::None)
            .expect("no-noise transport");
        let zero = transport_covariance(
            covariance0,
            &[segment],
            ProcessNoise::RtnAccelerationPsd {
                q_radial_km2_s3: 0.0,
                q_transverse_km2_s3: 0.0,
                q_normal_km2_s3: 0.0,
            },
        )
        .expect("zero-noise transport");

        assert_eq!(zero, none);
    }

    #[test]
    fn backward_process_noise_regression_lock() {
        let state = CartesianState::new(0.0, [7000.0, 0.0, 0.0], [0.0, 7.5, 0.0]);
        let segment = CovarianceSegment {
            stm: identity6(),
            dt_seconds: -6.0,
            q_rotation_state: state,
        };
        let covariance0 = Covariance6::from_diagonal([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).unwrap();

        let covariances = transport_covariance(
            covariance0,
            &[segment],
            ProcessNoise::RtnAccelerationPsd {
                q_radial_km2_s3: 0.125,
                q_transverse_km2_s3: 0.0,
                q_normal_km2_s3: 0.0,
            },
        )
        .expect("backward process noise");

        // Regression lock for the crate's white-acceleration model. The RTN
        // axes are inertial here. With t = |-6|, the radial increment is
        // (q t³ / 3, q t² / 2, q t) = (9, 2.25, 0.75).
        let mut expected = identity6();
        expected[0][0] = 10.0;
        expected[0][3] = 2.25;
        expected[3][0] = 2.25;
        expected[3][3] = 1.75;
        assert_eq!(
            covariances[1]
                .into_matrix()
                .map(|row| row.map(f64::to_bits)),
            expected.map(|row| row.map(f64::to_bits))
        );
    }

    #[test]
    fn rtn_labeled_input_matches_manual_pre_rotation() {
        let propagator = circular_propagator();
        let inertial0 = coupled_covariance();
        let rtn0 = eci_to_rtn_covariance6(&inertial0, &propagator.initial).expect("initial RTN");
        let manually_inertial =
            rtn_to_eci_covariance6(&rtn0, &propagator.initial).expect("manual RTN to ECI");
        let epochs = [240.0];

        let from_rtn = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: rtn0,
                    frame: CovarianceFrame::Rtn,
                },
                &epochs,
                &CovariancePropagationOptions::default(),
            )
            .expect("RTN-labeled propagation");
        let from_manual = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: manually_inertial,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions::default(),
            )
            .expect("manual inertial propagation");

        assert_eq!(
            from_rtn.nodes()[0].covariance,
            from_manual.nodes()[0].covariance
        );
    }

    /// An RTN covariance whose only off-diagonal entry is `9e-13` is within the
    /// symmetry tolerance of its unit diagonal entry. At a radial direction of
    /// `(1, 1, 0) / sqrt(2)` the rotation halves the diagonal entries and keeps
    /// the pair difference, and the propagation takes that rotation as it is in
    /// both directions.
    #[test]
    fn rtn_input_at_the_symmetry_tolerance_propagates() {
        let propagator = StatePropagator::new(
            0.0,
            [5000.0, 5000.0, 0.0],
            [-5.0, 5.0, 0.0],
            ForceModelKind::two_body(),
            IntegratorKind::Rk4,
        )
        .with_options(IntegratorOptions {
            initial_step: 2.0,
            ..IntegratorOptions::default()
        });
        let mut matrix = [[0.0_f64; 6]; 6];
        matrix[0][0] = 1.0;
        matrix[0][1] = 9.0e-13;
        let rtn0 = Covariance6::try_from_matrix(matrix).expect("within the symmetry tolerance");
        let inertial0 =
            rtn_to_eci_covariance6(&rtn0, &propagator.initial).expect("RTN to ECI covariance");
        assert!(!inertial0.is_symmetric());
        let epochs = [240.0];

        for output_frame in [CovarianceFrame::Inertial, CovarianceFrame::Rtn] {
            let options = CovariancePropagationOptions {
                output_frame,
                ..CovariancePropagationOptions::default()
            };
            let from_rtn = propagator
                .propagate_covariance(
                    LabeledCovariance6 {
                        covariance: rtn0,
                        frame: CovarianceFrame::Rtn,
                    },
                    &epochs,
                    &options,
                )
                .expect("RTN-labeled propagation");
            let from_inertial = propagator
                .propagate_covariance(
                    LabeledCovariance6 {
                        covariance: inertial0,
                        frame: CovarianceFrame::Inertial,
                    },
                    &epochs,
                    &options,
                )
                .expect("inertial propagation");
            assert_eq!(
                from_rtn.nodes()[0].covariance,
                from_inertial.nodes()[0].covariance
            );
        }
    }

    #[test]
    fn transport_covariance_matches_orchestrated_single_segment() {
        let propagator = circular_propagator();
        let covariance0 = coupled_covariance();
        let epoch = 180.0;
        let stm = propagator
            .state_transition_matrix_to(epoch)
            .expect("single-segment STM");
        let direct = transport_covariance(
            covariance0,
            &[CovarianceSegment {
                stm,
                dt_seconds: epoch,
                q_rotation_state: propagator.initial,
            }],
            ProcessNoise::None,
        )
        .expect("direct transport");
        let ephemeris = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &[epoch],
                &CovariancePropagationOptions::default(),
            )
            .expect("orchestrated transport");

        assert_eq!(direct[1], ephemeris.nodes()[0].covariance);
    }

    #[test]
    fn covariance_ephemeris_interpolates_inertial_nodes_only() {
        let propagator = circular_propagator();
        let covariance0 = coupled_covariance();
        let inertial = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &[0.0, 120.0, 240.0],
                &CovariancePropagationOptions::default(),
            )
            .expect("inertial covariance ephemeris");
        let exact = inertial
            .covariance_at(120.0)
            .expect("exact covariance node");
        assert_eq!(exact, inertial.nodes()[1].covariance);

        let interpolated = inertial
            .covariance_at(60.0)
            .expect("interpolated covariance");
        assert!(interpolated.is_symmetric());
        assert!(interpolated.is_positive_semidefinite());

        let rtn = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &[0.0, 120.0],
                &CovariancePropagationOptions {
                    output_frame: CovarianceFrame::Rtn,
                    ..CovariancePropagationOptions::default()
                },
            )
            .expect("RTN covariance ephemeris");
        assert!(matches!(
            rtn.covariance_at(60.0),
            Err(PropagationError::InvalidInput(message)) if message.contains("inertial")
        ));
    }

    #[test]
    fn cw_analytic_oracle_matches_two_body_transport() {
        let propagator = circular_propagator();
        let covariance0 = coupled_covariance();
        let radius = propagator.initial.position_km.norm();
        #[allow(clippy::disallowed_methods)] // literal exponent
        let mean_motion = (MU_EARTH / radius.powi(3)).sqrt();
        let dt = 0.25 * 2.0 * PI / mean_motion;

        let ephemeris = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &[dt],
                &CovariancePropagationOptions::default(),
            )
            .expect("finite-difference covariance propagation");
        let actual = ephemeris.nodes()[0].covariance;
        let final_state = ephemeris.nodes()[0].state;

        let j0 = hill_jacobian(&propagator.initial, mean_motion);
        let hill0 = covariance_through_jacobian(covariance0, &j0);
        let cw = cw_stm(mean_motion, dt).expect("CW STM");
        let hill_f = covariance_through_jacobian(hill0, &cw);
        let inertial_j = hill_inverse_jacobian(&final_state, mean_motion);
        let expected = covariance_through_jacobian(hill_f, &inertial_j);

        assert!(
            relative_frobenius(actual.as_matrix(), expected.as_matrix()) <= 1.0e-4,
            "CW oracle mismatch"
        );
    }

    #[test]
    fn two_body_logdet_anchors_hold_without_and_with_process_noise() {
        let propagator = circular_propagator();
        let covariance0 = coupled_covariance();
        let radius = propagator.initial.position_km.norm();
        #[allow(clippy::disallowed_methods)] // literal exponent
        let period = 2.0 * PI * (radius.powi(3) / MU_EARTH).sqrt();
        let epochs: Vec<f64> = (1..=10).map(|idx| period * f64::from(idx) / 10.0).collect();
        let initial_logdet = logdet(covariance0);

        let no_noise = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions::default(),
            )
            .expect("Q-free covariance ephemeris");
        let final_logdet = logdet(no_noise.nodes().last().unwrap().covariance);
        assert!((final_logdet - initial_logdet).abs() <= 1.0e-5);

        let noisy = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions {
                    process_noise: ProcessNoise::RtnAccelerationPsd {
                        q_radial_km2_s3: 1.0e-13,
                        q_transverse_km2_s3: 1.0e-13,
                        q_normal_km2_s3: 1.0e-13,
                    },
                    output_frame: CovarianceFrame::Inertial,
                },
            )
            .expect("Q covariance ephemeris");
        let mut previous = initial_logdet;
        for node in noisy.nodes() {
            let current = logdet(node.covariance);
            assert!(current + 1.0e-6 >= previous);
            previous = current;
        }
    }

    #[test]
    fn seeded_psd_property_suite_preserves_psd_and_interpolation_bounds() {
        let mut rng = SplitMix64::new(0x9876_5432_10fe_dcba);
        for _ in 0..1000 {
            let initial_state = random_leo_state(&mut rng);
            let covariance0 = random_spd_covariance(&mut rng);
            let span = rng.range_f64(1.0, 3600.0);
            let process_noise = ProcessNoise::RtnAccelerationPsd {
                q_radial_km2_s3: rng.range_f64(0.0, 1.0e-12),
                q_transverse_km2_s3: rng.range_f64(0.0, 1.0e-12),
                q_normal_km2_s3: rng.range_f64(0.0, 1.0e-12),
            };
            let propagator = StatePropagator {
                initial: initial_state,
                force_model: ForceModelKind::two_body(),
                integrator: IntegratorKind::Rk4,
                options: IntegratorOptions {
                    initial_step: 900.0,
                    ..IntegratorOptions::default()
                },
                drag: None,
                space_weather: None,
            };
            for output_frame in [CovarianceFrame::Inertial, CovarianceFrame::Rtn] {
                let ephemeris = propagator
                    .propagate_covariance(
                        LabeledCovariance6 {
                            covariance: covariance0,
                            frame: CovarianceFrame::Inertial,
                        },
                        &[initial_state.epoch_tdb_seconds + span],
                        &CovariancePropagationOptions {
                            process_noise,
                            output_frame,
                        },
                    )
                    .expect("random covariance propagation");
                assert!(ephemeris.nodes()[0].covariance.is_symmetric());
                assert!(ephemeris.nodes()[0].covariance.is_positive_semidefinite());
            }

            let b = random_spd_covariance(&mut rng);
            let u = rng.range_f64(0.0, 1.0);
            let interpolated =
                interpolate_covariance_psd(&covariance0, &b, u).expect("random interpolation");
            assert!(interpolated.is_symmetric());
            assert!(interpolated.is_positive_semidefinite());
            assert_eq!(
                interpolate_covariance_psd(&covariance0, &b, 0.0).unwrap(),
                covariance0
            );
            assert_eq!(
                interpolate_covariance_psd(&covariance0, &b, 1.0).unwrap(),
                b
            );
        }

        let (a, b) = rotated_anisotropic_pair();
        let geodesic = interpolate_covariance_psd(&a, &b, 0.5).expect("geodesic midpoint");
        let linear = linear_covariance_midpoint(&a, &b);
        assert!(logdet(geodesic) < logdet(linear));
    }

    #[test]
    fn long_arc_j2_drag_covariance_stays_symmetric_psd_and_bounded() {
        let radius = 6878.137_f64;
        let velocity = (MU_EARTH / radius).sqrt();
        #[allow(clippy::disallowed_methods)] // literal exponent
        let period = 2.0 * PI * (radius.powi(3) / MU_EARTH).sqrt();
        let drag = DragParameters::from_bc_factor_m2_kg(
            0.02,
            SpaceWeather::default(),
            DragForce::DEFAULT_REENTRY_ALTITUDE_KM,
        )
        .expect("valid drag parameters");
        let propagator = StatePropagator::new(
            0.0,
            [radius, 0.0, 0.0],
            [0.0, velocity, 0.0],
            ForceModelKind::two_body_j2(),
            IntegratorKind::Rk4,
        )
        .with_options(IntegratorOptions {
            initial_step: 120.0,
            ..IntegratorOptions::default()
        })
        .with_drag(drag);
        let epochs: Vec<f64> = (0..=100)
            .map(|idx| 10.0 * period * f64::from(idx) / 100.0)
            .collect();
        let ephemeris = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: test_covariance(),
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &CovariancePropagationOptions {
                    process_noise: ProcessNoise::RtnAccelerationPsd {
                        q_radial_km2_s3: 1.0e-13,
                        q_transverse_km2_s3: 1.0e-13,
                        q_normal_km2_s3: 1.0e-13,
                    },
                    output_frame: CovarianceFrame::Rtn,
                },
            )
            .expect("long-arc covariance propagation");

        for node in ephemeris.nodes() {
            let matrix = node.covariance.as_matrix();
            assert!(finite6(matrix));
            assert!(node.covariance.is_positive_semidefinite());
            // The RTN output is Orekit's `J (C J^T)`, which is not symmetrized,
            // so mirrored entries agree to rounding rather than bit for bit.
            // Each row of `J` has three entries of magnitude at most one, and
            // `|C_kl|` is at most the trace `s` of the inertial covariance,
            // which the rotation keeps, so each entry has a rounding error of
            // at most `2 * 6 * 2^-53 * 3 s = 18 eps s`.
            assert!(node.covariance.is_symmetric());
            let scale = (0..6).map(|i| matrix[i][i]).sum::<f64>();
            for i in 0..6 {
                for j in (i + 1)..6 {
                    assert!((matrix[i][j] - matrix[j][i]).abs() <= 36.0 * f64::EPSILON * scale);
                }
            }
            for &idx in &[0_usize, 1, 2] {
                assert!(matrix[idx][idx] >= 0.0);
                assert!(matrix[idx][idx].sqrt() < 100.0);
            }
            for &idx in &[3_usize, 4, 5] {
                assert!(matrix[idx][idx] >= 0.0);
                assert!(matrix[idx][idx].sqrt() < 1.0);
            }
        }
    }

    #[test]
    fn rejects_direction_reversal_and_bad_noise() {
        let propagator = circular_propagator();
        let covariance0 = test_covariance();
        let initial = LabeledCovariance6 {
            covariance: covariance0,
            frame: CovarianceFrame::Inertial,
        };

        let err = propagator
            .propagate_covariance(
                initial,
                &[60.0, 30.0],
                &CovariancePropagationOptions::default(),
            )
            .unwrap_err();
        assert!(
            matches!(err, PropagationError::InvalidInput(message) if message.contains("epochs_tdb_seconds"))
        );

        let err = propagator
            .propagate_covariance(
                initial,
                &[60.0],
                &CovariancePropagationOptions {
                    process_noise: ProcessNoise::RtnAccelerationPsd {
                        q_radial_km2_s3: -1.0,
                        q_transverse_km2_s3: 0.0,
                        q_normal_km2_s3: 0.0,
                    },
                    output_frame: CovarianceFrame::Inertial,
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, PropagationError::InvalidInput(message) if message.contains("q_radial_km2_s3"))
        );
    }

    fn velocity_trace(covariance: Covariance6) -> f64 {
        covariance.as_matrix()[3][3] + covariance.as_matrix()[4][4] + covariance.as_matrix()[5][5]
    }

    fn identity6() -> StateTransitionMatrix {
        let mut matrix = [[0.0_f64; 6]; 6];
        for (idx, row) in matrix.iter_mut().enumerate() {
            row[idx] = 1.0;
        }
        matrix
    }

    fn covariance_from_lower(lower: Mat6) -> Covariance6 {
        let mut matrix = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                let mut value = 0.0_f64;
                for k in 0..=j {
                    value += lower[i][k] * lower[j][k];
                }
                matrix[i][j] = value;
                matrix[j][i] = value;
            }
        }
        Covariance6::try_from_matrix(matrix).expect("test covariance is SPD")
    }

    fn cross_matrix(v: [f64; 3]) -> Mat3 {
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
    }

    fn hill_jacobian(state: &CartesianState, mean_motion: f64) -> Mat6 {
        let rot = rtn_to_eci_rotation(state.position_array(), state.velocity_array())
            .expect("non-degenerate circular state");
        let rot_t = mat3::inline_tr(&rot);
        let omega_cross = cross_matrix([0.0, 0.0, mean_motion]);
        let mut neg_omega_cross = omega_cross;
        for row in &mut neg_omega_cross {
            for value in row {
                *value = -*value;
            }
        }
        let bottom_left = mat3::inline_rxr(&neg_omega_cross, &rot_t);
        let mut jacobian = [[0.0_f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                jacobian[i][j] = rot_t[i][j];
                jacobian[i + 3][j] = bottom_left[i][j];
                jacobian[i + 3][j + 3] = rot_t[i][j];
            }
        }
        jacobian
    }

    fn hill_inverse_jacobian(state: &CartesianState, mean_motion: f64) -> Mat6 {
        let rot = rtn_to_eci_rotation(state.position_array(), state.velocity_array())
            .expect("non-degenerate circular state");
        let omega_cross = cross_matrix([0.0, 0.0, mean_motion]);
        let bottom_left = mat3::inline_rxr(&rot, &omega_cross);
        let mut jacobian = [[0.0_f64; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                jacobian[i][j] = rot[i][j];
                jacobian[i + 3][j] = bottom_left[i][j];
                jacobian[i + 3][j + 3] = rot[i][j];
            }
        }
        jacobian
    }

    fn covariance_through_jacobian(covariance: Covariance6, jacobian: &Mat6) -> Covariance6 {
        let mut temp = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                for k in 0..6 {
                    temp[i][j] += jacobian[i][k] * covariance.as_matrix()[k][j];
                }
            }
        }
        let mut out = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                for k in 0..6 {
                    out[i][j] += temp[i][k] * jacobian[j][k];
                }
            }
        }
        symmetrize6(&mut out);
        Covariance6::try_from_matrix(out).expect("jacobian congruence remains PSD")
    }

    #[allow(clippy::disallowed_methods)] // literal exponents
    fn relative_frobenius(actual: &Mat6, expected: &Mat6) -> f64 {
        let mut numerator = 0.0_f64;
        let mut denominator = 0.0_f64;
        for i in 0..6 {
            for j in 0..6 {
                numerator += (actual[i][j] - expected[i][j]).powi(2);
                denominator += expected[i][j].powi(2);
            }
        }
        numerator.sqrt() / denominator.sqrt().max(1.0)
    }

    fn logdet(covariance: Covariance6) -> f64 {
        let matrix = SMatrix::<f64, 6, 6>::from_fn(|i, j| covariance.as_matrix()[i][j]);
        let cholesky = matrix.cholesky().expect("test covariance is SPD");
        2.0 * (0..6)
            .map(|idx| libm::log(cholesky.l()[(idx, idx)]))
            .sum::<f64>()
    }

    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn unit_f64(&mut self) -> f64 {
            let bits = 0x3ff0_0000_0000_0000 | (self.next_u64() >> 12);
            f64::from_bits(bits) - 1.0
        }

        fn range_f64(&mut self, min: f64, max: f64) -> f64 {
            min + (max - min) * self.unit_f64()
        }
    }

    fn random_leo_state(rng: &mut SplitMix64) -> CartesianState {
        let radius = rng.range_f64(6800.0, 7600.0);
        let theta = rng.range_f64(0.0, 2.0 * PI);
        let z = rng.range_f64(-50.0, 50.0);
        let xy_radius = (radius * radius - z * z).sqrt();
        let position = [
            xy_radius * libm::cos(theta),
            xy_radius * libm::sin(theta),
            z,
        ];
        let speed = (MU_EARTH / radius).sqrt();
        let velocity = [
            -speed * libm::sin(theta),
            speed * libm::cos(theta),
            rng.range_f64(-0.02, 0.02),
        ];
        CartesianState::new(rng.range_f64(-100.0, 100.0), position, velocity)
    }

    fn random_spd_covariance(rng: &mut SplitMix64) -> Covariance6 {
        let mut lower = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                lower[i][j] = rng.range_f64(-1.0, 1.0);
            }
            lower[i][i] += if i < 3 { 1.0 } else { 1.0e-3 };
        }
        let mut covariance = covariance_from_lower(lower).into_matrix();
        for (idx, row) in covariance.iter_mut().enumerate() {
            row[idx] += 1.0e-9;
        }
        Covariance6::try_from_matrix(covariance).expect("random SPD covariance")
    }

    fn rotated_anisotropic_pair() -> (Covariance6, Covariance6) {
        let a = Covariance6::from_diagonal([100.0, 1.0, 4.0, 1.0e-6, 2.0e-6, 3.0e-6]).unwrap();
        let rot = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let b = covariance_congruence6_checked(&a, &rot).expect("rotated covariance");
        (a, b)
    }

    fn linear_covariance_midpoint(a: &Covariance6, b: &Covariance6) -> Covariance6 {
        let mut matrix = [[0.0_f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                matrix[i][j] = 0.5 * (a.as_matrix()[i][j] + b.as_matrix()[i][j]);
            }
        }
        Covariance6::try_from_matrix(matrix).expect("linear midpoint remains PSD")
    }

    #[test]
    fn dp54_multi_segment_covariance_shares_initial_tt_anchor() {
        let epoch0 = 600_019_700.0;
        let r: f64 = 7000.0;
        let v = (MU_EARTH / r).sqrt();
        let propagator = StatePropagator::new(
            epoch0,
            [r, 0.0, 0.0],
            [0.0, v, 0.0],
            ForceModelKind::two_body_j2(),
            IntegratorKind::Dp54,
        )
        .with_options(IntegratorOptions {
            method: Some(IntegrationMethod::DormandPrince54),
            abs_tol: 1.0e-12,
            rel_tol: 1.0e-12,
            ..IntegratorOptions::default()
        });
        let epochs = [600_021_500.0, 600_023_300.0];
        let process_noise = ProcessNoise::RtnAccelerationPsd {
            q_radial_km2_s3: 1.0e-12,
            q_transverse_km2_s3: 2.0e-12,
            q_normal_km2_s3: 3.0e-12,
        };
        let options = CovariancePropagationOptions {
            process_noise,
            output_frame: CovarianceFrame::Inertial,
        };
        let covariance0 = coupled_covariance();

        let cov_eph = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &epochs,
                &options,
            )
            .expect("covariance ephemeris");
        let states = propagator.ephemeris(&epochs).expect("plain ephemeris");

        assert_eq!(cov_eph.len(), states.len());
        for (node, expected) in cov_eph.nodes().iter().zip(&states) {
            assert_eq!(
                node.state.epoch_tdb_seconds.to_bits(),
                expected.epoch_tdb_seconds.to_bits()
            );
            for axis in 0..3 {
                assert_eq!(
                    node.state.position_km[axis].to_bits(),
                    expected.position_km[axis].to_bits(),
                    "position axis {axis} at {}",
                    expected.epoch_tdb_seconds
                );
                assert_eq!(
                    node.state.velocity_km_s[axis].to_bits(),
                    expected.velocity_km_s[axis].to_bits(),
                    "velocity axis {axis} at {}",
                    expected.epoch_tdb_seconds
                );
            }
        }

        // Verify segment dt comes from the single initial-anchored TtEpochMap
        // and matches manual transport_covariance bit for bit.
        let force = propagator.force_model_with_drag().expect("force");
        let dynamics = OrbitalDynamics {
            force_model: force.as_ref(),
        };
        let ctx = PropagationContext::default();
        let (epoch_map, mut from) = TtEpochMap::from_initial_tdb(epoch0);
        let mut current = propagator.initial;
        let mut manual_segments = Vec::new();
        for (&epoch, &state) in epochs.iter().zip(&states) {
            let to = epoch_map.anchor_for_tdb(epoch);
            let segment = TtSegment { from, to };
            let midpoint = from.tdb + 0.5 * (to.tdb - from.tdb);
            let mid = epoch_map.anchor_for_tdb(midpoint);
            let q_rotation_state = propagator
                .run_segment(
                    current,
                    epoch_map,
                    TtSegment { from, to: mid },
                    &dynamics,
                    &ctx,
                )
                .expect("midpoint")
                .final_state;
            let stm = propagator
                .state_transition_matrix_between_segment(
                    current, epoch_map, segment, &dynamics, &ctx,
                )
                .expect("segment stm");
            current = state;
            manual_segments.push(CovarianceSegment {
                stm,
                dt_seconds: to.elapsed - from.elapsed,
                q_rotation_state,
            });
            from = to;
        }
        let manual = transport_covariance(covariance0, &manual_segments, process_noise)
            .expect("manual transport");
        for (node, expected_cov) in cov_eph.nodes().iter().zip(&manual[1..]) {
            assert_eq!(node.covariance, *expected_cov);
        }
    }

    #[test]
    fn dp853_process_noise_uses_the_sampled_arc() {
        let propagator = StatePropagator {
            integrator: IntegratorKind::Dp54,
            options: IntegratorOptions::default(),
            ..circular_propagator()
        };
        let [midpoint, end] = [900.0, 1800.0];
        let covariance0 = coupled_covariance();
        let process_noise = ProcessNoise::RtnAccelerationPsd {
            q_radial_km2_s3: 1.0e-12,
            q_transverse_km2_s3: 2.0e-12,
            q_normal_km2_s3: 3.0e-12,
        };
        let nodes = propagator
            .propagate_covariance(
                LabeledCovariance6 {
                    covariance: covariance0,
                    frame: CovarianceFrame::Inertial,
                },
                &[end],
                &CovariancePropagationOptions {
                    process_noise,
                    ..CovariancePropagationOptions::default()
                },
            )
            .unwrap();
        let states = propagator.ephemeris(&[midpoint, end]).unwrap();
        let (epoch_map, _) = TtEpochMap::from_initial_tdb(propagator.initial.epoch_tdb_seconds);
        let anchor = epoch_map.dp853_anchor_for_tdb(end);
        let epoch = VariationalEpoch {
            tdb_j2000_s: anchor.tdb,
            elapsed_tt_s: anchor.elapsed,
        };
        let force = propagator.force_model_with_drag().unwrap();
        let variational = propagate_variational(
            propagator.initial,
            &[epoch],
            &VariationalEquations {
                force: force.as_ref(),
                parameters: &[],
                sensitivity_parameters: &[],
            },
            propagator.integrator,
            &propagator.options,
            &PropagationContext::default(),
        )
        .unwrap();
        let phi = variational[0].state_transition;
        let segment = CovarianceSegment {
            stm: std::array::from_fn(|i| std::array::from_fn(|j| phi[(i, j)])),
            dt_seconds: epoch.elapsed_tt_s,
            q_rotation_state: states[0],
        };
        let expected = transport_covariance(covariance0, &[segment], process_noise).unwrap();
        let covariance_bits =
            |covariance: &Covariance6| covariance.as_matrix().map(|row| row.map(f64::to_bits));
        assert_eq!(nodes.nodes()[0].state, states[1]);
        assert_eq!(
            covariance_bits(&nodes.nodes()[0].covariance),
            covariance_bits(&expected[1])
        );
    }

    #[test]
    fn covariance_with_context_honors_default_permissive_and_strict_provider_for_drag() {
        use crate::astro::frames::TdbEarthOrientationProvider;
        use crate::astro::propagator::DragParameters;
        use crate::astro::time::DegradeReason;
        use std::sync::Arc;

        // 2028-01-01 00:00:00 TDB (after embedded UT1 table coverage).
        let epoch0 = 883_569_600.0;
        let drag = DragParameters::from_bc_factor_m2_kg(
            0.02,
            SpaceWeather::default(),
            DragForce::DEFAULT_REENTRY_ALTITUDE_KM,
        )
        .expect("valid drag");
        let propagator = StatePropagator::new(
            epoch0,
            [6778.137, 0.0, 0.0],
            [0.0, 7.668_558_175_407_055, 0.0],
            ForceModelKind::two_body(),
            IntegratorKind::Dp54,
        )
        .with_drag(drag);
        let covariance0 = test_covariance();
        let labeled = LabeledCovariance6 {
            covariance: covariance0,
            frame: CovarianceFrame::Inertial,
        };
        let options = CovariancePropagationOptions::default();

        let default_ctx = PropagationContext::default();
        let cov_eph = propagator
            .propagate_covariance_with_context(labeled, &[epoch0 + 60.0], &options, &default_ctx)
            .expect("default context drag covariance succeeds");
        assert_eq!(cov_eph.len(), 1);
        assert_eq!(
            default_ctx.ut1_departure(),
            Some(DegradeReason::AfterCoverage)
        );

        let single_ctx = PropagationContext::default();
        let (state_single, cov_single) = propagator
            .propagate_state_with_covariance_with_context(covariance0, 60.0, &single_ctx)
            .expect("default context single-segment drag covariance succeeds");
        assert_eq!(state_single, cov_eph.nodes()[0].state);
        assert_eq!(cov_single, cov_eph.nodes()[0].covariance);
        assert_eq!(
            single_ctx.ut1_departure(),
            Some(DegradeReason::AfterCoverage)
        );

        let strict_ctx = PropagationContext::new()
            .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
        assert!(matches!(
            propagator.propagate_covariance_with_context(
                labeled,
                &[epoch0 + 60.0],
                &options,
                &strict_ctx
            ),
            Err(PropagationError::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage
            ))
        ));
        assert!(matches!(
            propagator.propagate_state_with_covariance_with_context(covariance0, 60.0, &strict_ctx),
            Err(PropagationError::Ut1OutsideCoverage(
                DegradeReason::AfterCoverage
            ))
        ));
    }

    /// A force without acceleration whose partials record a UT1 departure
    /// and leave the binary64 range.
    struct PartialsOverflowAfterDeparture(crate::astro::frames::EarthOrientation);

    impl ForceModel for PartialsOverflowAfterDeparture {
        fn acceleration(
            &self,
            _state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<nalgebra::Vector3<f64>, PropagationError> {
            Ok(nalgebra::Vector3::zeros())
        }

        fn acceleration_partials(
            &self,
            _parameters: &[f64],
            _state: &CartesianState,
            ctx: &PropagationContext,
        ) -> Result<crate::astro::forces::AccelerationPartials, PropagationError> {
            ctx.record_orientation(self.0);
            Ok(crate::astro::forces::AccelerationPartials {
                wrt_position: nalgebra::Matrix3::from_element(f64::INFINITY),
                wrt_velocity: nalgebra::Matrix3::zeros(),
            })
        }
    }

    #[test]
    fn dp853_covariance_differences_the_trajectory_where_variational_columns_fail() {
        use crate::astro::frames::{EarthOrientationProvider, TdbEarthOrientationProvider};
        use crate::astro::time::{DegradeReason, ValidityMode};

        // 2028-01-01 00:00:00 TDB, after the embedded UT1 table.
        let degraded = TdbEarthOrientationProvider::new()
            .with_validity(ValidityMode::Permissive)
            .orientation_at_tdb_seconds(883_569_600.0)
            .expect("permissive orientation");
        assert_eq!(degraded.ut1_degraded(), Some(DegradeReason::AfterCoverage));
        let force = PartialsOverflowAfterDeparture(degraded);
        let propagator = StatePropagator::new(
            0.0,
            [7_000.0, 0.0, 0.0],
            [0.0, 7.5, 0.0],
            ForceModelKind::two_body(),
            IntegratorKind::Dp54,
        );
        let (epoch_map, _) = TtEpochMap::from_initial_tdb(0.0);
        let anchor = epoch_map.dp853_anchor_for_tdb(60.0);
        let grid = [VariationalEpoch {
            tdb_j2000_s: anchor.tdb,
            elapsed_tt_s: anchor.elapsed,
        }];

        // The variational equations fail, after recording the departure.
        let attempt = PropagationContext::default();
        assert!(matches!(
            propagate_anchored_variational(
                propagator.initial,
                &grid,
                &VariationalEquations {
                    force: &force,
                    parameters: &[],
                    sensitivity_parameters: &[],
                },
                propagator.integrator,
                &propagator.options,
                &attempt,
            ),
            Err(PropagationError::NumericalFailure(_))
        ));
        assert_eq!(attempt.ut1_departure(), Some(DegradeReason::AfterCoverage));

        // The trajectory has no acceleration: x = x0 + v0 t, so with P0 = I,
        // P = [[(1 + t²) I, t I], [t I, I]] at elapsed TT t. Its error
        // estimate is zero, so each step grows tenfold from at least the
        // 1e-6 s minimum and fewer than 100 steps cover 60 s. A velocity
        // difference of 2e-6 km/s moves the position by 1.2e-4 km over the
        // arc, and each step adds at most 4.6e-13 km of rounding to a
        // position below 8192 km in each leg, so the entries are within
        // 1e-5 relative.
        let ctx = PropagationContext::default();
        let ephemeris = propagator
            .dp853_covariance(
                Covariance6::from_diagonal([1.0; 6]).unwrap(),
                &[60.0],
                &CovariancePropagationOptions::default(),
                &force,
                &ctx,
            )
            .expect("central-difference covariance");
        let node = ephemeris.nodes()[0];
        let states = propagator
            .dp853_ephemeris(&[60.0], &force, &PropagationContext::default())
            .unwrap();
        assert_eq!(node.state, states[0]);
        let p = node.covariance.into_matrix();
        let t = anchor.elapsed;
        for (value, expected) in [
            (p[0][0], 1.0 + t * t),
            (p[1][1], 1.0 + t * t),
            (p[1][4], t),
            (p[4][4], 1.0),
            (p[0][3], t),
        ] {
            assert!(
                (value - expected).abs() <= 1.0e-5 * expected,
                "{value} against {expected}"
            );
        }
        // Only the attempt whose result is returned reports its departure.
        assert_eq!(ctx.ut1_departure(), None);

        // A subnormal position below 1e-317 km keeps a positive perturbation
        // step rather than underflowing 2 * delta to zero.
        let subnormal = StatePropagator::new(
            0.0,
            [1.0e-319, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            ForceModelKind::two_body(),
            IntegratorKind::Dp54,
        );
        let subnormal_ctx = PropagationContext::default();
        let subnormal_ephemeris = subnormal
            .dp853_covariance(
                Covariance6::from_diagonal([1.0; 6]).unwrap(),
                &[60.0],
                &CovariancePropagationOptions::default(),
                &force,
                &subnormal_ctx,
            )
            .expect("subnormal central-difference covariance");
        let sp = subnormal_ephemeris.nodes()[0].covariance.into_matrix();
        assert!((sp[0][0] - (1.0 + t * t)).abs() <= 1.0e-5 * (1.0 + t * t));
        assert!((sp[0][3] - t).abs() <= 1.0e-5 * t);
        assert_eq!(subnormal_ctx.ut1_departure(), None);
    }
}
