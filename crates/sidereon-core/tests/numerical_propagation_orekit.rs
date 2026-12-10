#![cfg(sidereon_repo_tests)]

use std::sync::Arc;

use nalgebra::Matrix6;
use serde_json::Value;
use sidereon_core::astro::covariance::{Covariance6, Mat6};
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::forces::{
    CompositeForceModel, EmpiricalHarmonic, EmpiricalRtnAcceleration, ForceModel, RtnAxis,
    SchwarzschildRelativity, SolarRadiationPressure, SpaceWeather, SphericalHarmonicGravityConfig,
    ThirdBodyGravity, TwoBodyGravity, ZonalGravity,
};
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::propagator::{
    propagate_states, propagate_variational, transport_covariance, CovarianceFrame,
    CovariancePropagationOptions, CovarianceSegment, DragParameters, ForceModelComponents,
    ForceModelKind, IntegratorKind, LabeledCovariance6, ProcessNoise, PropagationConfig,
    PropagationContext, StatePropagator, VariationalEpoch, VariationalEquations,
};
use sidereon_core::astro::state::CartesianState;

fn float(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
}

fn xyz(value: &Value) -> [f64; 3] {
    std::array::from_fn(|axis| float(&value[axis]))
}

#[test]
fn cartesian_arcs_match_orekit() {
    let oracle: Value =
        serde_json::from_str(include_str!("fixtures/numerical/orekit_numerical.json")).unwrap();
    assert_eq!(oracle["orekit"], "13.1.10");
    assert_eq!(oracle["hipparchus"], "4.0.3");
    let de = Arc::new(
        DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440")).unwrap(),
    );
    let context = PropagationContext::default().with_de_ephemeris(de);

    for case in oracle["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut ctx = context.clone();
        if let Some(eop) = case["eop"].as_array() {
            let samples = eop
                .iter()
                .map(|row| Iers2010EopSample {
                    mjd_utc: row[0].as_i64().unwrap().try_into().unwrap(),
                    xp_arcsec: float(&row[1]),
                    yp_arcsec: float(&row[2]),
                    ut1_minus_utc_s: float(&row[3]),
                    lod_s: float(&row[4]),
                    dx_arcsec: float(&row[5]),
                    dy_arcsec: float(&row[6]),
                    pole_rates_rad_s: Some([float(&row[7]), float(&row[8])]),
                })
                .collect();
            ctx = ctx.with_body_fixed_frame_provider(Arc::new(
                Iers2010EarthOrientationProvider::new(samples).unwrap(),
            ));
        }
        let mut additional: Vec<Arc<dyn ForceModel>> = Vec::new();
        let force_model = match name {
            "two_body"
            | "two_body_short"
            | "two_body_short_backward"
            | "two_body_millisecond"
            | "two_body_millisecond_backward"
            | "two_body_slow_short"
            | "two_body_radial"
            | "drag" => ForceModelKind::two_body(),
            "j2" | "j2_backward" => ForceModelKind::two_body_j2(),
            "full_earth" | "full_earth_drag" => ForceModelKind::earth_phase_a(None),
            "srp" => ForceModelKind::composite(
                ForceModelComponents::earth_two_body()
                    .with_solar_radiation_pressure(SolarRadiationPressure::new(1.3, 0.02).unwrap()),
            ),
            "third_bodies" => ForceModelKind::composite(
                ForceModelComponents::earth_two_body().with_third_body(ThirdBodyGravity::default()),
            ),
            "egm96" => ForceModelKind::composite(
                ForceModelComponents::earth_two_body()
                    .with_spherical_harmonic(SphericalHarmonicGravityConfig::earth(6, 6).unwrap()),
            ),
            "egm96_phase_b" => ForceModelKind::earth_phase_b(6, 6, None).unwrap(),
            "empirical_relativity_zonal" => {
                additional.push(Arc::new(
                    EmpiricalRtnAcceleration::new()
                        .with_term(
                            RtnAxis::AlongTrack,
                            EmpiricalHarmonic::Constant,
                            1.0 / (1_u64 << 20) as f64,
                        )
                        .unwrap(),
                ));
                additional.push(Arc::new(SchwarzschildRelativity::default()));
                additional.push(Arc::new(ZonalGravity::earth_j2_through_j6()));
                additional.push(Arc::new(ThirdBodyGravity::default()));
                ForceModelKind::two_body()
            }
            _ => panic!("unknown force case {name}"),
        };
        let samples = case["samples"].as_array().unwrap();
        let epochs = samples
            .iter()
            .map(|sample| float(&sample["tdb_s"]))
            .collect::<Vec<_>>();
        let grid = samples
            .iter()
            .map(|sample| VariationalEpoch {
                tdb_j2000_s: float(&sample["tdb_s"]),
                elapsed_tt_s: float(&sample["elapsed_tt_s"]),
            })
            .collect::<Vec<_>>();
        let position = xyz(&case["position_km"]);
        let velocity = xyz(&case["velocity_km_s"]);
        let mut propagator = StatePropagator::new(
            epochs[0],
            position,
            velocity,
            force_model,
            IntegratorKind::Dp54,
        );
        if matches!(name, "drag" | "full_earth_drag") {
            propagator = propagator.with_drag(
                DragParameters::from_bc_factor_m2_kg(0.02, SpaceWeather::default(), 100.0).unwrap(),
            );
        }
        let states = if additional.is_empty() {
            propagator.ephemeris_with_context(&epochs, &ctx).unwrap()
        } else {
            propagator
                .ephemeris_with_additional_forces(&epochs, &additional, &ctx)
                .unwrap()
        };
        assert_eq!(states.len(), samples.len());
        for (state, sample) in states.iter().zip(samples) {
            assert_state(name, state, sample);
        }
        let endpoint = if additional.is_empty() {
            propagator
                .propagate_to_with_context(*epochs.last().unwrap(), &ctx)
                .unwrap()
        } else {
            propagator
                .propagate_to_with_additional_forces(*epochs.last().unwrap(), &additional, &ctx)
                .unwrap()
        };
        assert_state(name, &endpoint.final_state, samples.last().unwrap());
        assert_eq!(
            u64::from(endpoint.stats.accepted_steps),
            case["accepted_steps"].as_u64().unwrap(),
            "{name} accepted steps"
        );
        assert_eq!(
            u64::from(endpoint.stats.evaluations),
            case["evaluations"].as_u64().unwrap(),
            "{name} evaluations"
        );

        // The transition matrices advance as secondary equations and leave
        // the trajectory unchanged.
        let force: Box<dyn ForceModel> = if additional.is_empty() {
            propagator.force_model_with_drag().unwrap()
        } else {
            let mut composite = CompositeForceModel::new();
            composite.add(Box::new(TwoBodyGravity::default()));
            composite.add(Box::new(
                EmpiricalRtnAcceleration::new()
                    .with_term(
                        RtnAxis::AlongTrack,
                        EmpiricalHarmonic::Constant,
                        1.0 / (1_u64 << 20) as f64,
                    )
                    .unwrap(),
            ));
            composite.add(Box::new(SchwarzschildRelativity::default()));
            composite.add(Box::new(ZonalGravity::earth_j2_through_j6()));
            composite.add(Box::new(ThirdBodyGravity::default()));
            Box::new(composite)
        };
        let parameters = force
            .parameters()
            .into_iter()
            .map(|parameter| parameter.value)
            .collect::<Vec<_>>();
        let equations = VariationalEquations {
            force: force.as_ref(),
            parameters: &parameters,
            sensitivity_parameters: &[],
        };
        let linearized = propagate_variational(
            propagator.initial,
            &grid,
            &equations,
            propagator.integrator,
            &propagator.options,
            &ctx,
        )
        .unwrap();
        for (index, (state, sample)) in linearized.iter().zip(samples).enumerate() {
            assert_state(name, &state.state, sample);
            let expected = if index == 0 {
                Some(Matrix6::identity())
            } else if name == "egm96" {
                // The crate's spherical-harmonic partials are difference
                // quotients, so its EGM96 transition matrices are not Orekit's.
                None
            } else {
                sample
                    .get("state_transition")
                    .map(|rows| Matrix6::from_fn(|row, column| float(&rows[row][column])))
            };
            if let Some(expected) = expected {
                assert_eq!(
                    state.state_transition.map(f64::to_bits),
                    expected.map(f64::to_bits),
                    "{name} state transition at {}",
                    state.state.epoch_tdb_seconds
                );
            }
        }
        if let Some(boundary) = case.get("step_boundary") {
            let elapsed = float(&boundary["elapsed_tt_s"]);
            let index = grid.partition_point(|epoch| epoch.elapsed_tt_s < elapsed);
            let mut boundary_grid = grid.clone();
            boundary_grid.insert(
                index,
                VariationalEpoch {
                    tdb_j2000_s: epochs[0] + elapsed,
                    elapsed_tt_s: elapsed,
                },
            );
            let states = propagate_variational(
                propagator.initial,
                &boundary_grid,
                &equations,
                propagator.integrator,
                &propagator.options,
                &ctx,
            )
            .unwrap();
            let state = states[index].state;
            assert_eq!(
                state.position_array().map(f64::to_bits),
                xyz(&boundary["position_km"]).map(f64::to_bits),
                "{name} position at a step boundary"
            );
            assert_eq!(
                state.velocity_array().map(f64::to_bits),
                xyz(&boundary["velocity_km_s"]).map(f64::to_bits),
                "{name} velocity at a step boundary"
            );
        }
        if name == "two_body" {
            let config = PropagationConfig::new(epochs[0], position, velocity);
            for (state, sample) in propagate_states(&config, &epochs)
                .unwrap()
                .iter()
                .zip(samples)
            {
                assert_state(name, state, sample);
            }
        }
        if matches!(
            name,
            "two_body"
                | "two_body_short"
                | "two_body_short_backward"
                | "two_body_millisecond"
                | "two_body_millisecond_backward"
                | "two_body_slow_short"
                | "full_earth"
                | "egm96"
        ) {
            let covariance0 = Covariance6::from_diagonal([1e-6; 6]).unwrap();
            for (state, sample) in states.iter().zip(samples).skip(1) {
                let segment = CovarianceSegment {
                    stm: mat6(&sample["state_transition"]),
                    dt_seconds: float(&sample["elapsed_tt_s"]),
                    q_rotation_state: propagator.initial,
                };
                let transported =
                    transport_covariance(covariance0, &[segment], ProcessNoise::None).unwrap();
                assert_covariance(name, state, transported[1], sample);
            }

            // The crate's EGM96 transition matrices are not Orekit's, so that
            // arc pins the transport of Orekit's matrices above.
            if name == "egm96" {
                continue;
            }

            let covariances = propagator
                .propagate_covariance_with_context(
                    LabeledCovariance6 {
                        covariance: covariance0,
                        frame: CovarianceFrame::Inertial,
                    },
                    &epochs,
                    &CovariancePropagationOptions::default(),
                    &ctx,
                )
                .unwrap();
            assert_eq!(covariances.len(), samples.len());
            for (node, sample) in covariances.nodes().iter().zip(samples) {
                assert_state(name, &node.state, sample);
                assert_covariance(name, &node.state, node.covariance, sample);
            }
            let (terminal_state, terminal) = propagator
                .propagate_state_with_covariance_with_context(
                    covariance0,
                    *epochs.last().unwrap() - epochs[0],
                    &ctx,
                )
                .unwrap();
            let terminal_sample = samples.last().unwrap();
            assert_state(name, &terminal_state, terminal_sample);
            assert_covariance(name, &terminal_state, terminal, terminal_sample);
        }
    }
}

fn mat6(value: &Value) -> Mat6 {
    std::array::from_fn(|row| std::array::from_fn(|column| float(&value[row][column])))
}

fn assert_covariance(name: &str, state: &CartesianState, covariance: Covariance6, sample: &Value) {
    let expected = mat6(&sample["covariance"]);
    for (row, (actual, expected)) in covariance.as_matrix().iter().zip(expected).enumerate() {
        for (column, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{name} covariance [{row}, {column}] at {}",
                state.epoch_tdb_seconds
            );
        }
    }
}

fn assert_state(name: &str, state: &CartesianState, sample: &Value) {
    let epoch = float(&sample["tdb_s"]);
    assert_eq!(
        state.epoch_tdb_seconds.to_bits(),
        epoch.to_bits(),
        "{name} epoch"
    );
    assert_eq!(
        state.position_array().map(f64::to_bits),
        xyz(&sample["position_km"]).map(f64::to_bits),
        "{name} position at {epoch}"
    );
    assert_eq!(
        state.velocity_array().map(f64::to_bits),
        xyz(&sample["velocity_km_s"]).map(f64::to_bits),
        "{name} velocity at {epoch}"
    );
}
