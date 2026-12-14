use std::cell::Cell;

use super::ForceModel;
use crate::astro::bodies::sun_moon::{sun_moon_gcrs_at_tt_seconds, SunMoon};
use crate::astro::error::PropagationError;
use crate::astro::events::eclipse::{orekit::eclipse_detector_g, EarthShadowModel};
use crate::astro::frames::iers2010::date::Offset;
use crate::astro::math::ad::Vec3;
use crate::astro::propagator::PropagationContext;
use crate::astro::state::CartesianState;
use crate::astro::time::{tdb_from_tt_j2000_seconds, tt_from_tdb_j2000_seconds};
use crate::constants::M_PER_KM;

type EvaluatedModel = (Force, Vec<nalgebra::Vector3<f64>>);

pub(crate) type Force = ([f64; 3], [[f64; 6]; 3]);

pub(crate) fn position_only((acceleration, partials): ([f64; 3], [[f64; 3]; 3])) -> Force {
    (
        acceleration,
        partials.map(|[x, y, z]| [x, y, z, 0.0, 0.0, 0.0]),
    )
}

#[allow(clippy::type_complexity)]
pub(super) fn position_only_km_fallback(
    model: &dyn ForceModel,
    evaluation: &Evaluation<'_>,
) -> Result<([f64; 3], [[f64; 3]; 3]), PropagationError> {
    let state = evaluation.state_km();
    let context = evaluation.fallback_context();
    let acceleration: [f64; 3] = (model.acceleration(&state, &context)? * M_PER_KM).into();
    if !acceleration.iter().all(|x| x.is_finite()) {
        return Err(PropagationError::NumericalFailure(
            "SI acceleration overflow".into(),
        ));
    }
    let jacobian = if evaluation.linearized {
        let partials = model
            .acceleration_partials(&[], &state, &context)?
            .wrt_position;
        std::array::from_fn(|i| std::array::from_fn(|j| partials[(i, j)]))
    } else {
        [[0.0; 3]; 3]
    };
    Ok((acceleration, jacobian))
}

pub(super) fn state_km_fallback(
    model: &dyn ForceModel,
    evaluation: &Evaluation<'_>,
) -> Result<Force, PropagationError> {
    let state = evaluation.state_km();
    let context = evaluation.fallback_context();
    let acceleration: [f64; 3] = (model.acceleration(&state, &context)? * M_PER_KM).into();
    if !acceleration.iter().all(|x| x.is_finite()) {
        return Err(PropagationError::NumericalFailure(
            "SI acceleration overflow".into(),
        ));
    }
    let jacobian = if evaluation.linearized {
        let partials = model.acceleration_partials(&[], &state, &context)?;
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if j < 3 {
                    partials.wrt_position[(i, j)]
                } else {
                    partials.wrt_velocity[(i, j - 3)]
                }
            })
        })
    } else {
        [[0.0; 6]; 3]
    };
    Ok((acceleration, jacobian))
}

/// Collector for SI parameter unit conversions.
pub struct ParameterUnits<'a>(pub(crate) &'a mut Vec<f64>);

impl<'a> ParameterUnits<'a> {
    pub(crate) fn new(units: &'a mut Vec<f64>) -> Self {
        Self(units)
    }

    pub(crate) fn extend_constant(&mut self, count: usize, unit: f64) {
        self.0.resize(self.0.len() + count, unit);
    }
}

/// Collector for apparent-disc eclipse detectors.
pub struct EclipseDetectors<'a>(
    pub(crate) &'a mut Vec<(crate::astro::events::eclipse::EarthShadowModel, bool)>,
);

impl<'a> EclipseDetectors<'a> {
    pub(crate) fn new(
        detectors: &'a mut Vec<(crate::astro::events::eclipse::EarthShadowModel, bool)>,
    ) -> Self {
        Self(detectors)
    }

    pub(crate) fn push(
        &mut self,
        earth: crate::astro::events::eclipse::EarthShadowModel,
        moon: bool,
    ) {
        self.0.push((earth, moon));
    }
}

/// Shared inputs and accumulator for one Cartesian force evaluation.
pub struct Evaluation<'a> {
    pub(crate) position: [f64; 3],
    pub(crate) velocity: [f64; 3],
    pub(crate) context: &'a PropagationContext,
    tt: Offset,
    tdb: f64,
    bodies: Cell<Option<SunMoon>>,
    pub(crate) linearized: bool,
    total: Force,
    central: Vec<Force>,
}

impl<'a> Evaluation<'a> {
    pub(crate) fn new(tt: Offset, state: &[f64; 6], context: &'a PropagationContext) -> Self {
        Self::at_epoch(
            tt,
            tdb_from_tt_j2000_seconds(tt.as_seconds()),
            state,
            context,
        )
    }

    pub(crate) fn at_epoch(
        tt: Offset,
        tdb: f64,
        state: &[f64; 6],
        context: &'a PropagationContext,
    ) -> Self {
        let &[x, y, z, vx, vy, vz] = state;
        Self {
            position: [x, y, z],
            velocity: [vx, vy, vz],
            context,
            tt,
            tdb,
            bodies: Cell::new(None),
            linearized: true,
            total: ([0.0; 3], [[0.0; 6]; 3]),
            central: Vec::new(),
        }
    }

    pub(crate) fn with_tdb(mut self, tdb: f64, linearized: bool) -> Self {
        self.tdb = tdb;
        self.linearized = linearized;
        self
    }

    pub(crate) fn state_km(&self) -> CartesianState {
        CartesianState::new(
            self.tdb,
            self.position.map(|x| x / M_PER_KM),
            self.velocity.map(|x| x / M_PER_KM),
        )
    }

    pub(crate) fn fallback_context(&self) -> PropagationContext {
        self.context
            .without_cartesian_si()
            .with_orbit_force_epoch(self.tdb, self.tt)
    }

    pub(crate) fn tt_seconds(&self) -> f64 {
        self.tt.as_seconds()
    }

    pub(crate) fn tdb_seconds(&self) -> f64 {
        self.tdb
    }

    pub(crate) fn tt_offset(&self) -> Offset {
        self.tt
    }

    pub(crate) fn bodies(&self) -> Result<SunMoon, PropagationError> {
        if let Some(bodies) = self.bodies.get() {
            return Ok(bodies);
        }
        let bodies = if let Some(ephemeris) = self.context.de_ephemeris() {
            ephemeris
                .sun_moon_positions_at_tt_offset(self.tt)
                .map_err(|error| PropagationError::ForceModelFailure(error.to_string()))?
        } else {
            sun_moon_gcrs_at_tt_seconds(self.tt.as_seconds())
                .map_err(|error| PropagationError::ForceModelFailure(error.to_string()))?
        };
        self.bodies.set(Some(bodies));
        Ok(bodies)
    }

    pub(crate) fn eclipse_g(
        &self,
        earth: EarthShadowModel,
        moon: bool,
        umbra: bool,
    ) -> Result<f64, PropagationError> {
        let [x, y, z] = self.position;
        let bodies = self.bodies()?;
        let vector = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
        eclipse_detector_g(
            Vec3::new(x, y, z),
            vector(bodies.sun),
            moon.then(|| vector(bodies.moon)),
            earth,
            umbra,
        )
        .map_err(|error| PropagationError::InvalidInput(format!("eclipse: {error}")))
    }

    pub(crate) fn add(&mut self, force: Force) {
        add(&mut self.total, force);
    }

    pub(crate) fn add_central(&mut self, force: Force) {
        self.central.push(force);
    }

    pub(crate) fn finish(mut self) -> Force {
        for force in self.central {
            add(&mut self.total, force);
        }
        self.total
    }
}

/// Orekit 13.1.10's Cartesian velocity tolerance, `mu dP / (|v| |r|^2)`.
pub(crate) fn cartesian_velocity_tolerance(state: &[f64], position_error: f64, mu: f64) -> f64 {
    let position = Vec3::new(state[0], state[1], state[2]);
    let velocity = Vec3::new(state[3], state[4], state[5]);
    mu * position_error / (velocity.norm() * position.norm_sq())
}

/// Orekit 13.1.10's Cartesian tolerances for position, velocity and mass:
/// absolute `dP`, the velocity tolerance and `1e-6`, each with relative
/// tolerance `dP / |r|`.
pub(crate) fn cartesian_tolerances(
    state: &[f64],
    position_error: f64,
    mu: f64,
) -> ([f64; 7], [f64; 7]) {
    let relative = position_error / Vec3::new(state[0], state[1], state[2]).norm();
    let velocity_error = cartesian_velocity_tolerance(state, position_error, mu);
    (
        [
            position_error,
            position_error,
            position_error,
            velocity_error,
            velocity_error,
            velocity_error,
            1.0e-6,
        ],
        [relative; 7],
    )
}

fn add(total: &mut Force, (acceleration, jacobian): Force) {
    for i in 0..3 {
        total.0[i] += acceleration[i];
        for j in 0..6 {
            total.1[i][j] += jacobian[i][j];
        }
    }
}

fn evaluate_model(
    model: &dyn ForceModel,
    parameters: Option<&[f64]>,
    state: &CartesianState,
    context: &PropagationContext,
) -> Option<Result<EvaluatedModel, PropagationError>> {
    if !context.cartesian_si() {
        return None;
    }
    Some((|| {
        use super::r#trait::expect_parameter_count;

        let tt = Offset::from_seconds(tt_from_tdb_j2000_seconds(state.epoch_tdb_seconds))
            .ok_or_else(|| {
                PropagationError::InvalidInput("invalid Cartesian force epoch".into())
            })?;
        let [x, y, z] = state.position_array();
        let [vx, vy, vz] = state.velocity_array();
        let si = [x, y, z, vx, vy, vz].map(|value| value * M_PER_KM);
        let mut evaluation = Evaluation::new(tt, &si, context);
        let mut units = Vec::new();
        model.append_si_parameter_units(&mut ParameterUnits::new(&mut units));
        let held;
        let parameters = if let Some(parameters) = parameters {
            expect_parameter_count(parameters, units.len())?;
            if parameters.iter().any(|value| !value.is_finite()) {
                return Err(PropagationError::InvalidInput(
                    "non-finite force parameter".into(),
                ));
            }
            parameters
        } else {
            held = model
                .parameters()
                .into_iter()
                .map(|p| p.value)
                .collect::<Vec<_>>();
            &held
        };
        let parameters: Vec<_> = parameters
            .iter()
            .zip(&units)
            .map(|(value, unit)| value * unit)
            .collect();
        let mut partials = vec![[0.0; 3]; parameters.len()];
        model.accumulate_si(&mut evaluation, &parameters, &mut partials)?;
        let partials = partials
            .into_iter()
            .zip(units)
            .map(|(partial, unit)| {
                partial
                    .map(|x| {
                        if unit == M_PER_KM {
                            x
                        } else {
                            x * unit / M_PER_KM
                        }
                    })
                    .into()
            })
            .collect();
        Ok((evaluation.finish(), partials))
    })())
}

pub(crate) fn acceleration(
    model: &dyn ForceModel,
    parameters: Option<&[f64]>,
    state: &CartesianState,
    context: &PropagationContext,
) -> Option<Result<nalgebra::Vector3<f64>, PropagationError>> {
    let evaluated = evaluate_model(model, parameters, state, context)?;
    Some(evaluated.and_then(|((acceleration, _), _)| {
        super::r#trait::finite_acceleration(acceleration.map(|x| x / M_PER_KM).into())
    }))
}

pub(crate) fn acceleration_partials(
    model: &dyn ForceModel,
    parameters: &[f64],
    state: &CartesianState,
    context: &PropagationContext,
) -> Option<Result<super::AccelerationPartials, PropagationError>> {
    let evaluated = evaluate_model(model, Some(parameters), state, context)?;
    Some(evaluated.and_then(|((_, jacobian), _)| {
        super::r#trait::finite_partials(super::AccelerationPartials {
            wrt_position: nalgebra::Matrix3::from_fn(|i, j| jacobian[i][j]),
            wrt_velocity: nalgebra::Matrix3::from_fn(|i, j| jacobian[i][j + 3]),
        })
    }))
}

pub(crate) fn parameter_partials(
    model: &dyn ForceModel,
    parameters: &[f64],
    state: &CartesianState,
    context: &PropagationContext,
) -> Option<Result<Vec<nalgebra::Vector3<f64>>, PropagationError>> {
    let evaluated = evaluate_model(model, Some(parameters), state, context)?;
    Some(evaluated.and_then(|(_, partials)| super::r#trait::finite_parameter_partials(partials)))
}

pub(crate) fn lighting(
    position: [f64; 3],
    bodies: SunMoon,
    function: super::ShadowFunction,
    earth: crate::astro::events::eclipse::EarthShadowModel,
    moon: bool,
    linearized: bool,
) -> Result<(f64, crate::astro::math::ad::Grad), PropagationError> {
    use crate::astro::events::eclipse::orekit::{
        earth_lighting_ratio_m_double, earth_lighting_ratio_m_field,
        earth_moon_lighting_ratio_m_double, earth_moon_lighting_ratio_m_field,
    };
    use crate::astro::events::eclipse::{
        conical_lighting_ratio_double_scaled, conical_lighting_ratio_field_scaled,
    };
    use crate::astro::math::ad::{Grad, Vec3};

    let map = |error| PropagationError::InvalidInput(format!("eclipse: {error}"));
    let vector = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    let (sat, sun) = (vector(position), vector(bodies.sun));
    match (function, moon) {
        (super::ShadowFunction::ApparentDisc, true) => {
            let moon = vector(bodies.moon);
            let ratio = earth_moon_lighting_ratio_m_double(sat, sun, moon, earth).map_err(map)?;
            let field = if linearized {
                earth_moon_lighting_ratio_m_field(sat, sun, moon, earth).map_err(map)?
            } else {
                Grad::constant(ratio)
            };
            Ok((ratio, field))
        }
        (super::ShadowFunction::ApparentDisc, false) => {
            let ratio = earth_lighting_ratio_m_double(sat, sun, earth).map_err(map)?;
            let field = if linearized {
                earth_lighting_ratio_m_field(sat, sun, earth).map_err(map)?
            } else {
                Grad::constant(ratio)
            };
            Ok((ratio, field))
        }
        (super::ShadowFunction::Conical, _) => {
            let km = |values: [f64; 3]| values.map(|x| x / M_PER_KM);
            let (sat, sun) = (km(position), km(bodies.sun));
            let (ratio, _) = conical_lighting_ratio_double_scaled(sat, sun, earth).map_err(map)?;
            if !linearized {
                return Ok((ratio.to_f64(), Grad::constant(ratio.to_f64())));
            }
            let (field, _) = conical_lighting_ratio_field_scaled(sat, sun, earth).map_err(map)?;
            Ok((
                ratio.to_f64(),
                Grad {
                    value: field.val.to_f64(),
                    grad: field.grad.map(|x| x.to_f64() / M_PER_KM),
                },
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::astro::constants::{physics::SPEED_OF_LIGHT_KM_S, MU_EARTH};
    use crate::astro::forces::{
        EmpiricalHarmonic, EmpiricalRtnAcceleration, J2Gravity, RtnAxis, SchwarzschildRelativity,
    };

    struct ConstantKmForce([f64; 3]);

    impl ForceModel for ConstantKmForce {
        fn acceleration(
            &self,
            _state: &CartesianState,
            _ctx: &PropagationContext,
        ) -> Result<nalgebra::Vector3<f64>, PropagationError> {
            Ok(nalgebra::Vector3::from(self.0))
        }
    }

    #[test]
    fn empirical_and_user_forces_precede_later_j2_and_relativity() {
        let state = [6_878_137.0, 0.0, 0.0, 500.0, 7600.0, 0.0];
        let ctx = PropagationContext::default();
        let evaluation = || Evaluation::new(Offset::seconds(0), &state, &ctx);
        let j2 = J2Gravity::default();
        let relativity = SchwarzschildRelativity::new(MU_EARTH, SPEED_OF_LIGHT_KM_S * 1.0e9);

        let mut isolated = evaluation();
        j2.accumulate_si(&mut isolated, &[], &mut []).unwrap();
        let j2_x = isolated.finish().0[0];
        let mut isolated = evaluation();
        relativity
            .accumulate_si(&mut isolated, &[], &mut [])
            .unwrap();
        let relativity_x = isolated.finish().0[0];
        assert_ne!(relativity_x, 0.0);
        // Under 4.3.0's deferred additional bucket, j2 + relativity rounded off
        // relativity_x before adding empirical or user forces, yielding 0.0.
        assert_eq!((j2_x + relativity_x).to_bits(), j2_x.to_bits());

        let empirical = EmpiricalRtnAcceleration::new()
            .with_term(
                RtnAxis::Radial,
                EmpiricalHarmonic::Constant,
                -j2_x / M_PER_KM,
            )
            .unwrap();
        let mut ordered = evaluation();
        let empirical_params = [-j2_x];
        let mut partials = [[0.0; 3]; 1];
        empirical
            .accumulate_si(&mut ordered, &empirical_params, &mut partials)
            .unwrap();
        j2.accumulate_si(&mut ordered, &[], &mut []).unwrap();
        relativity
            .accumulate_si(&mut ordered, &[], &mut [])
            .unwrap();
        assert_eq!(ordered.finish().0[0].to_bits(), relativity_x.to_bits());

        let user = ConstantKmForce([-j2_x / M_PER_KM, 0.0, 0.0]);
        let mut ordered = evaluation();
        user.accumulate_si(&mut ordered, &[], &mut []).unwrap();
        j2.accumulate_si(&mut ordered, &[], &mut []).unwrap();
        relativity
            .accumulate_si(&mut ordered, &[], &mut [])
            .unwrap();
        assert_eq!(ordered.finish().0[0].to_bits(), relativity_x.to_bits());
    }

    #[test]
    fn relativity_precedes_later_j2_and_perturbation() {
        let state = [6_878_137.0, 0.0, 0.0, 500.0, 7600.0, 0.0];
        let ctx = PropagationContext::default();
        let evaluation = || Evaluation::new(Offset::seconds(0), &state, &ctx);
        let j2 = J2Gravity::default();

        let mut isolated = evaluation();
        j2.accumulate_si(&mut isolated, &[], &mut []).unwrap();
        let j2_x = isolated.finish().0[0];
        let unit_rel = SchwarzschildRelativity::new(MU_EARTH, 1.0);
        let mut isolated = evaluation();
        unit_rel.accumulate_si(&mut isolated, &[], &mut []).unwrap();
        let unit_rel_x = isolated.finish().0[0];
        // Scale light speed so relativity cancels J2 along x.
        let c = (-unit_rel_x / j2_x).sqrt();
        let relativity = SchwarzschildRelativity::new(MU_EARTH, c);
        let mut isolated = evaluation();
        relativity
            .accumulate_si(&mut isolated, &[], &mut [])
            .unwrap();
        let rel_x = isolated.finish().0[0];
        let tiny = 1.0e-22;
        assert_eq!((j2_x + tiny).to_bits(), j2_x.to_bits());
        assert_ne!(((rel_x + j2_x) + tiny).to_bits(), (rel_x + j2_x).to_bits());

        // Registration order: (relativity + j2) + tiny preserves tiny.
        // 4.3.0's deferred relativity bucket computed (j2 + tiny) + relativity,
        // absorbing tiny into j2_x.
        let mut ordered = evaluation();
        relativity
            .accumulate_si(&mut ordered, &[], &mut [])
            .unwrap();
        j2.accumulate_si(&mut ordered, &[], &mut []).unwrap();
        ordered.add(([tiny, 0.0, 0.0], [[0.0; 6]; 3]));
        assert_eq!(
            ordered.finish().0[0].to_bits(),
            ((rel_x + j2_x) + tiny).to_bits()
        );
    }
}
