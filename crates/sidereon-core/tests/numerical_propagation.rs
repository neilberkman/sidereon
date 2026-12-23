#![cfg(sidereon_repo_tests)]
//! Numerical integration controls, invariants, and release regression locks.
//!
//! The DP54 two-body arc is also checked against the closed-form Kepler
//! solution, computed with the universal-variable f and g functions (Vallado,
//! "Fundamentals of Astrodynamics and Applications", Algorithm 8). That
//! solution shares no code with the integrators.

use std::path::PathBuf;
use std::sync::Arc;

use nalgebra::Vector3;
use sidereon_core::astro::constants::{astro::AU_KM, MU_EARTH};
use sidereon_core::astro::covariance::Covariance6;
use sidereon_core::astro::de::DeEphemeris;
use sidereon_core::astro::error::PropagationError;
use sidereon_core::astro::forces::{
    AccelerationPartials, CompositeForceModel, Ecom2SolarRadiationPressure, EmpiricalHarmonic,
    EmpiricalRtnAcceleration, ForceModel, RtnAxis, SchwarzschildRelativity, ShadowFunction,
    SolarRadiationPressure, SourcedDragForce, SpaceWeather, SpaceWeatherSource,
    SphericalHarmonicGravityConfig, ThirdBodyGravity, TwoBodyGravity,
};
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::integrators::{DynamicsModel, Integrator, DP54};
use sidereon_core::astro::propagator::api::{IntegratorOptions, PropagationContext};
use sidereon_core::astro::propagator::{
    propagate_states, propagate_variational, CovarianceFrame, CovariancePropagationOptions,
    DragParameters, ForceModelComponents, ForceModelKind, IntegrationMethod, IntegratorKind,
    LabeledCovariance6, OrbitalDynamics, ProcessNoise, PropagationConfig, StatePropagator,
    VariationalEpoch, VariationalEquations, VariationalState,
};
use sidereon_core::astro::state::{CartesianState, StateDerivative};
use sidereon_core::astro::time::scales::tdb_from_tt_j2000_seconds;
use sidereon_core::astro::time::{tt_from_tdb_j2000_seconds, ValidityMode};
use sidereon_core::constants::SECONDS_PER_HOUR;

/// Stumpff functions c2(psi), c3(psi) for the universal-variable Kepler solve.
fn stumpff(psi: f64) -> (f64, f64) {
    if psi > 1.0e-6 {
        let s = psi.sqrt();
        let c2 = (1.0 - libm::cos(s)) / psi;
        let c3 = (s - libm::sin(s)) / (psi * s);
        (c2, c3)
    } else if psi < -1.0e-6 {
        let s = (-psi).sqrt();
        let c2 = (libm::cosh(s) - 1.0) / (-psi);
        let c3 = (libm::sinh(s) - s) / ((-psi) * s);
        (c2, c3)
    } else {
        // Series expansion near psi = 0.
        let c2 = 0.5 - psi / 24.0 + psi * psi / 720.0;
        let c3 = 1.0 / 6.0 - psi / 120.0 + psi * psi / 5040.0;
        (c2, c3)
    }
}

/// Analytic two-body propagation via the universal-variable f/g functions.
/// Returns (position_km, velocity_km_s) at `dt` seconds after the given state.
fn kepler_universal(
    r0: Vector3<f64>,
    v0: Vector3<f64>,
    dt: f64,
    mu: f64,
) -> (Vector3<f64>, Vector3<f64>) {
    let sqrt_mu = mu.sqrt();
    let r0n = r0.norm();
    let v0n = v0.norm();
    let rdotv = r0.dot(&v0);
    let alpha = -v0n * v0n / mu + 2.0 / r0n; // 1/a

    // Initial guess for the universal anomaly chi (elliptic / hyperbolic).
    let mut chi = if alpha > 1.0e-9 {
        sqrt_mu * dt * alpha
    } else {
        // Hyperbolic guess (Vallado). Not exercised by the elliptic test cases,
        // but kept so the oracle is general.
        let a = 1.0 / alpha;
        dt.signum()
            * (-a).sqrt()
            * libm::log(
                (-2.0 * mu * alpha * dt)
                    / (rdotv + dt.signum() * (-mu * a).sqrt() * (1.0 - r0n * alpha)),
            )
    };

    let mut psi;
    let mut c2;
    let mut c3;
    let mut r;
    for _ in 0..200 {
        psi = chi * chi * alpha;
        let (cc2, cc3) = stumpff(psi);
        c2 = cc2;
        c3 = cc3;
        r = chi * chi * c2 + rdotv / sqrt_mu * chi * (1.0 - psi * c3) + r0n * (1.0 - psi * c2);
        let chi_next = chi
            + (sqrt_mu * dt
                - chi * chi * chi * c3
                - rdotv / sqrt_mu * chi * chi * c2
                - r0n * chi * (1.0 - psi * c3))
                / r;
        if (chi_next - chi).abs() < 1.0e-12 {
            chi = chi_next;
            break;
        }
        chi = chi_next;
    }

    psi = chi * chi * alpha;
    let (cc2, cc3) = stumpff(psi);
    c2 = cc2;
    c3 = cc3;
    r = chi * chi * c2 + rdotv / sqrt_mu * chi * (1.0 - psi * c3) + r0n * (1.0 - psi * c2);

    let f = 1.0 - chi * chi / r0n * c2;
    let g = dt - chi * chi * chi / sqrt_mu * c3;
    let r_vec = r0 * f + v0 * g;

    let fdot = sqrt_mu / (r * r0n) * chi * (psi * c3 - 1.0);
    let gdot = 1.0 - chi * chi / r * c2;
    let v_vec = r0 * fdot + v0 * gdot;

    (r_vec, v_vec)
}

/// An eccentric LEO start state used across the oracle checks.
fn elliptic_start() -> ([f64; 3], [f64; 3]) {
    // r = 7000 km on +x, slightly above circular speed in +y plus a small +z
    // out-of-plane component -> an inclined eccentric orbit.
    ([7000.0, 0.0, 0.0], [0.5, 8.2, 1.1])
}

struct ConstantVelocityDynamics;

impl DynamicsModel for ConstantVelocityDynamics {
    fn derivative(
        &self,
        state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<StateDerivative, PropagationError> {
        Ok(StateDerivative::new(state.velocity_km_s, Vector3::zeros()))
    }
}

fn constant_velocity_state() -> CartesianState {
    CartesianState::new(0.0, [1000.0, -20.0, 7.0], [1.0, 0.25, -0.5])
}

#[test]
fn short_arcs_reach_both_ends_of_strict_eop_coverage() {
    let mjds = [59_024, 59_025, 59_026, 59_027];
    let provider = Iers2010EarthOrientationProvider::new(
        mjds.map(|mjd_utc| Iers2010EopSample {
            mjd_utc,
            xp_arcsec: 0.12,
            yp_arcsec: 0.38,
            ut1_minus_utc_s: -0.22,
            lod_s: 0.0,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        })
        .to_vec(),
    )
    .unwrap();
    let context = PropagationContext::default().with_body_fixed_frame_provider(Arc::new(provider));
    let forces = ForceModelKind::composite(
        ForceModelComponents::earth_two_body()
            .with_spherical_harmonic(SphericalHarmonicGravityConfig::earth(6, 6).unwrap()),
    );
    let drag = DragParameters::from_bc_factor_m2_kg(0.02, SpaceWeather::default(), 100.0).unwrap();
    for (mjd, direction) in [(mjds[0], -1.0), (mjds[3], 1.0)] {
        let tt = f64::from(mjd - 51_544) * 86_400.0 - 43_200.0 + 69.184;
        let end = tdb_from_tt_j2000_seconds(tt);
        let start = end - direction * 0.001;
        let propagator = StatePropagator::new(
            start,
            [6878.0, 0.0, 0.0],
            [0.0, 7.6, 0.0],
            forces,
            IntegratorKind::Dp54,
        )
        .with_drag(drag);
        let state = propagator
            .propagate_to_with_context(end, &context)
            .unwrap()
            .final_state;
        assert_eq!(state.epoch_tdb_seconds.to_bits(), end.to_bits());
        assert_eq!(state.position_km.y.signum(), direction);
        assert!(matches!(
            propagator.propagate_to_with_context(end + direction * 0.001, &context),
            Err(PropagationError::Ut1OutsideCoverage(_))
        ));
    }
}

#[test]
fn short_arcs_near_de_ephemeris_coverage_edges_succeed_in_both_directions() {
    let de = Arc::new(
        DeEphemeris::from_bytes(include_bytes!("fixtures/bodies/de440/lnxp1990.440")).unwrap(),
    );
    let (cov_start, cov_end) = de.coverage_tdb_seconds();
    let context = PropagationContext::default().with_de_ephemeris(de);
    let forces = ForceModelKind::composite(
        ForceModelComponents::earth_two_body().with_third_body(ThirdBodyGravity::default()),
    );
    // For a 1 s arc ending 1 s inside DE coverage, DP853's initial Euler probe
    // (~9 s) steps past coverage and falls back to the arc end.
    for (edge, direction) in [(cov_start, -1.0), (cov_end, 1.0)] {
        let end = edge - direction * 1.0;
        let start = end - direction * 1.0;
        let propagator = StatePropagator::new(
            start,
            [6878.0, 0.0, 0.0],
            [0.0, 7.6, 0.0],
            forces,
            IntegratorKind::Dp54,
        );
        let state = propagator
            .propagate_to_with_context(end, &context)
            .unwrap()
            .final_state;
        assert_eq!(state.epoch_tdb_seconds.to_bits(), end.to_bits());
        assert_eq!(state.position_km.y.signum(), direction);
        assert!(matches!(
            propagator.propagate_to_with_context(edge + direction * 1.0, &context),
            Err(PropagationError::ForceModelFailure(_))
        ));
    }
}

#[test]
fn dp853_propagates_large_finite_force_free_motion() {
    let origin = CartesianState::new(0.0, [1e155, -1e155, 1e155], [1e155, -1e155, 1e155]);
    let force = CompositeForceModel::new();
    let state = propagate_variational(
        origin,
        &[VariationalEpoch {
            tdb_j2000_s: tdb_from_tt_j2000_seconds(1.0),
            elapsed_tt_s: 1.0,
        }],
        &VariationalEquations {
            force: &force,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &IntegratorOptions::default(),
        &PropagationContext::default(),
    )
    .unwrap()[0]
        .state;
    assert_eq!(
        state.velocity_array().map(f64::to_bits),
        origin.velocity_array().map(f64::to_bits)
    );
    // Hipparchus overflows its initial squared norms on this input, so no
    // reference value exists. Regression lock: each component lies 3 ULP
    // inside r + v t = 2e155 km after the kilometre to metre conversions
    // and the stage sums.
    assert_eq!(
        state.position_array().map(f64::to_bits),
        [
            0x602d_d557_45cb_b7ea,
            0xe02d_d557_45cb_b7ea,
            0x602d_d557_45cb_b7ea
        ]
    );
}

fn dense_step_seconds(
    states: &[sidereon_core::astro::propagator::result::PropagationPoint],
) -> Vec<f64> {
    states
        .windows(2)
        .map(|window| window[1].epoch_tdb_seconds - window[0].epoch_tdb_seconds)
        .collect()
}

#[test]
fn dp54_max_step_limits_controller_growth_and_initial_step() {
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.initial_step = 5.0;
    opts.max_step = 2.0;
    opts.dense_output = true;

    let result = DP54
        .propagate(
            constant_velocity_state(),
            10.0,
            &ConstantVelocityDynamics,
            &ctx,
            &opts,
        )
        .expect("propagate");

    let steps = dense_step_seconds(&result.points);
    assert_eq!(steps.len() as u32, result.stats.accepted_steps);
    assert_eq!(result.stats.accepted_steps, 5);
    assert!(
        steps.iter().all(|step| step.abs() <= opts.max_step),
        "accepted steps exceeded max_step: {steps:?}"
    );
    assert!(steps.iter().all(|step| step.is_sign_positive()));
}

#[test]
fn dp54_max_step_preserves_backward_step_sign() {
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.initial_step = 5.0;
    opts.max_step = 2.0;
    opts.dense_output = true;

    let result = DP54
        .propagate(
            constant_velocity_state(),
            -10.0,
            &ConstantVelocityDynamics,
            &ctx,
            &opts,
        )
        .expect("propagate");

    let steps = dense_step_seconds(&result.points);
    assert_eq!(steps.len() as u32, result.stats.accepted_steps);
    assert_eq!(result.stats.accepted_steps, 5);
    assert!(
        steps.iter().all(|step| step.abs() <= opts.max_step),
        "accepted steps exceeded max_step: {steps:?}"
    );
    assert!(steps.iter().all(|step| step.is_sign_negative()));
}

#[test]
fn dp54_unbound_max_step_keeps_controller_growth() {
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.initial_step = 1.0;
    opts.max_step = 60.0;
    opts.dense_output = true;

    let result = DP54
        .propagate(
            constant_velocity_state(),
            10.0,
            &ConstantVelocityDynamics,
            &ctx,
            &opts,
        )
        .expect("propagate");

    let steps = dense_step_seconds(&result.points);
    assert_eq!(steps, vec![1.0, 6.0, 3.0]);
    assert_eq!(result.stats.accepted_steps, 3);
}

#[test]
fn two_body_matches_analytic_kepler_to_tight_bound() {
    let (pos, vel) = elliptic_start();
    let r0 = Vector3::from_column_slice(&pos);
    let v0 = Vector3::from_column_slice(&vel);

    let propagator = StatePropagator::new(
        0.0,
        pos,
        vel,
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options({
        let mut options = IntegratorOptions::default();
        options.method = None;
        options.abs_tol = 1.0e-13;
        options.rel_tol = 1.0e-13;
        options
    });

    // Sample across roughly one orbital period.
    let a = 1.0 / (-v0.norm_squared() / MU_EARTH + 2.0 / r0.norm());
    #[allow(clippy::disallowed_methods)] // literal exponent
    let period = 2.0 * std::f64::consts::PI * (a.powi(3) / MU_EARTH).sqrt();
    let sample_dts: Vec<f64> = (1..=8).map(|i| period * i as f64 / 8.0).collect();
    let states = propagator.ephemeris(&sample_dts).expect("ephemeris");

    let tt0 = tt_from_tdb_j2000_seconds(0.0);
    let mut worst_pos = 0.0_f64;
    let mut worst_vel = 0.0_f64;
    for (state, &dt) in states.iter().zip(sample_dts.iter()) {
        let dt_tt = tt_from_tdb_j2000_seconds(dt) - tt0;
        let (r_ref, v_ref) = kepler_universal(r0, v0, dt_tt, MU_EARTH);
        let dpos = (state.position_km - r_ref).norm();
        let dvel = (state.velocity_km_s - v_ref).norm();
        worst_pos = worst_pos.max(dpos);
        worst_vel = worst_vel.max(dvel);
    }

    // Numerical DP54 (1e-13 tolerances) vs the closed-form solution over a full
    // period. The bound is a tight physical agreement, not a loose sanity check.
    assert!(
        worst_pos < 1.0e-6,
        "worst position error vs analytic Kepler: {worst_pos} km"
    );
    assert!(
        worst_vel < 1.0e-9,
        "worst velocity error vs analytic Kepler: {worst_vel} km/s"
    );
}

#[test]
fn two_body_conserves_energy_and_angular_momentum() {
    let (pos, vel) = elliptic_start();
    let r0 = Vector3::from_column_slice(&pos);
    let v0 = Vector3::from_column_slice(&vel);
    let e0 = v0.norm_squared() / 2.0 - MU_EARTH / r0.norm();
    let h0 = r0.cross(&v0);

    let propagator = StatePropagator::new(
        0.0,
        pos,
        vel,
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options({
        let mut options = IntegratorOptions::default();
        options.method = None;
        options.abs_tol = 1.0e-13;
        options.rel_tol = 1.0e-13;
        options
    });

    let final_state = propagator
        .propagate_to(20_000.0)
        .expect("propagate")
        .final_state;
    let r = final_state.position_km;
    let v = final_state.velocity_km_s;
    let e = v.norm_squared() / 2.0 - MU_EARTH / r.norm();
    let h = r.cross(&v);

    assert!((e - e0).abs() < 1.0e-9, "energy drift: {}", (e - e0).abs());
    assert!(
        (h - h0).norm() < 1.0e-7,
        "angular-momentum drift: {}",
        (h - h0).norm()
    );
}

#[test]
fn forward_then_back_round_trips_to_start() {
    let (pos, vel) = elliptic_start();

    let forward = StatePropagator::new(
        0.0,
        pos,
        vel,
        ForceModelKind::two_body_j2(),
        IntegratorKind::Dp54,
    )
    .with_options({
        let mut options = IntegratorOptions::default();
        options.method = None;
        options.abs_tol = 1.0e-13;
        options.rel_tol = 1.0e-13;
        options
    });

    let mid = forward.propagate_to(5400.0).expect("forward").final_state;

    let back = StatePropagator {
        initial: mid,
        force_model: ForceModelKind::two_body_j2(),
        integrator: IntegratorKind::Dp54,
        options: {
            let mut options = IntegratorOptions::default();
            options.method = Some(IntegrationMethod::DormandPrince54);
            options.abs_tol = 1.0e-13;
            options.rel_tol = 1.0e-13;
            options
        },
        drag: None,
        space_weather: None,
    };
    let home = back.propagate_to(0.0).expect("backward").final_state;

    let dpos = (home.position_km - Vector3::from_column_slice(&pos)).norm();
    let dvel = (home.velocity_km_s - Vector3::from_column_slice(&vel)).norm();
    assert!(dpos < 1.0e-6, "round-trip position error: {dpos} km");
    assert!(dvel < 1.0e-9, "round-trip velocity error: {dvel} km/s");
}

/// Reference parameters for the Python-binding cross-check fixture: a two-body +
/// J2 DP54 propagation of an inclined eccentric LEO, sampled every 600 s.
const DUMP_EPOCH_S: f64 = 0.0;
const DUMP_POS_KM: [f64; 3] = [7000.0, 0.0, 0.0];
const DUMP_VEL_KM_S: [f64; 3] = [0.5, 8.2, 1.1];
const DUMP_ABS_TOL: f64 = 1.0e-12;
const DUMP_REL_TOL: f64 = 1.0e-12;
const DUMP_INITIAL_STEP_S: f64 = 60.0;
const DUMP_MIN_STEP_S: f64 = 1.0e-6;
const DUMP_MAX_STEP_S: f64 = SECONDS_PER_HOUR;
const DUMP_MAX_STEPS: u32 = 1_000_000;

fn dump_propagator() -> StatePropagator {
    StatePropagator {
        initial: CartesianState::new(DUMP_EPOCH_S, DUMP_POS_KM, DUMP_VEL_KM_S),
        force_model: ForceModelKind::two_body_j2(),
        integrator: IntegratorKind::Dp54,
        options: {
            let mut options = IntegratorOptions::default();
            options.method = None;
            options.abs_tol = DUMP_ABS_TOL;
            options.rel_tol = DUMP_REL_TOL;
            options.initial_step = DUMP_INITIAL_STEP_S;
            options.min_step = DUMP_MIN_STEP_S;
            options.max_step = DUMP_MAX_STEP_S;
            options.max_steps = DUMP_MAX_STEPS;
            options.dense_output = false;
            options
        },
        drag: None,
        space_weather: None,
    }
}

fn dump_times() -> Vec<f64> {
    (0..10).map(|i| (i as f64) * 600.0).collect()
}

#[test]
fn reference_arc_is_deterministic_and_frozen() {
    let propagator = dump_propagator();
    let times = dump_times();
    let states = propagator.ephemeris(&times).expect("ephemeris");
    assert_eq!(states.len(), 10);

    // Determinism: a second run is bit-for-bit identical.
    let again = dump_propagator().ephemeris(&times).expect("ephemeris");
    for (a, b) in states.iter().zip(again.iter()) {
        for axis in 0..3 {
            assert_eq!(a.position_km[axis].to_bits(), b.position_km[axis].to_bits());
            assert_eq!(
                a.velocity_km_s[axis].to_bits(),
                b.velocity_km_s[axis].to_bits()
            );
        }
    }

    if std::env::var("SIDEREON_DUMP_FIXTURES").is_ok() {
        dump_fixture(&times, &states);
    }

    // Endpoint for the DP54 arc with Orekit's J2 arithmetic order.
    let last = states.last().unwrap();
    assert_eq!(last.position_km.x.to_bits(), 0xc0c0_c53c_41a3_0dfa);
    assert_eq!(last.position_km.y.to_bits(), 0xc0b2_3e93_8f81_4794);
    assert_eq!(last.position_km.z.to_bits(), 0xc083_abd6_a7a2_99bb);
    assert_eq!(last.velocity_km_s.x.to_bits(), 0x400e_7a9b_316e_90ef);
    assert_eq!(last.velocity_km_s.y.to_bits(), 0xc012_7346_7de6_54d6);
    assert_eq!(last.velocity_km_s.z.to_bits(), 0xbfe3_beff_5792_7b45);
}

/// Env-gated emitter (`SIDEREON_DUMP_FIXTURES=1`) that serializes the reference
/// initial state, options, output epochs, and the engine's ephemeris (raw f64
/// plus IEEE-754 hex bits) to the JSON fixture consumed by the Python binding's
/// pytest. Never runs in a normal `cargo test`.
fn dump_fixture(times: &[f64], states: &[CartesianState]) {
    use serde_json::{json, Value};

    let hex = |v: f64| -> String { format!("0x{:016x}", v.to_bits()) };
    let hex3 = |v: [f64; 3]| -> Vec<String> { v.iter().map(|&x| hex(x)).collect() };

    let samples: Vec<Value> = times
        .iter()
        .zip(states.iter())
        .map(|(&t, s)| {
            json!({
                "time_s": t,
                "time_s_hex": hex(t),
                "position_km_hex": hex3(s.position_array()),
                "velocity_km_s_hex": hex3(s.velocity_array()),
            })
        })
        .collect();

    let doc = json!({
        "source": "reference_arc_is_deterministic_and_frozen",
        "force_model": "two_body_j2",
        "integrator": "dp54",
        "options": {
            "abs_tol": DUMP_ABS_TOL,
            "rel_tol": DUMP_REL_TOL,
            "initial_step_s": DUMP_INITIAL_STEP_S,
            "min_step_s": DUMP_MIN_STEP_S,
            "max_step_s": DUMP_MAX_STEP_S,
            "max_steps": DUMP_MAX_STEPS,
        },
        "epoch_s_hex": hex(DUMP_EPOCH_S),
        "position_km_hex": hex3(DUMP_POS_KM),
        "velocity_km_s_hex": hex3(DUMP_VEL_KM_S),
        "samples": samples,
    });

    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../bindings/python/tests/fixtures/numerical_propagation.json");
    std::fs::create_dir_all(out.parent().unwrap()).expect("dump: create fixture dir");
    std::fs::write(&out, serde_json::to_string_pretty(&doc).unwrap()).expect("dump: write fixture");
    eprintln!("dumped numerical propagation fixture to {out:?}");
}

#[test]
fn entry_point_matches_variational_propagator_bit_for_bit_on_tt_grid() {
    let (pos, vel) = elliptic_start();
    let initial = CartesianState::new(0.0, pos, vel);
    let dp54_opts = {
        let mut options = IntegratorOptions::default();
        options.method = None;
        options.abs_tol = 1.0e-12;
        options.rel_tol = 1.0e-12;
        options
    };
    let rk4_opts = {
        let mut options = IntegratorOptions::default();
        options.initial_step = 10.0;
        options
    };
    let force = TwoBodyGravity::default();
    let ctx = PropagationContext::default();
    let equations = VariationalEquations {
        force: &force,
        parameters: &[],
        sensitivity_parameters: &[],
    };
    let t_end = 4000.0;
    let epochs = [VariationalEpoch::from_tdb_seconds(0.0, t_end)];

    for (integrator, opts) in [
        (IntegratorKind::Dp54, IntegratorOptions::default()),
        (IntegratorKind::Dp54, dp54_opts),
        (IntegratorKind::Rk4, rk4_opts),
    ] {
        let via_entry = StatePropagator::new(0.0, pos, vel, ForceModelKind::two_body(), integrator)
            .with_options(opts)
            .propagate_to(t_end)
            .expect("entry")
            .final_state;

        let via_variational =
            propagate_variational(initial, &epochs, &equations, integrator, &opts, &ctx)
                .expect("variational")[0]
                .state;

        assert_eq!(
            via_entry.epoch_tdb_seconds.to_bits(),
            via_variational.epoch_tdb_seconds.to_bits()
        );
        for axis in 0..3 {
            assert_eq!(
                via_entry.position_km[axis].to_bits(),
                via_variational.position_km[axis].to_bits()
            );
            assert_eq!(
                via_entry.velocity_km_s[axis].to_bits(),
                via_variational.velocity_km_s[axis].to_bits()
            );
        }
    }

    // Against direct TDB-clock DP54 over the same nominal 4000 s interval,
    // TT elapsed time differs by |d(TDB - TT)/dt| <= 3.4e-10 of the span.
    let via_entry = StatePropagator::new(
        0.0,
        pos,
        vel,
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options(dp54_opts)
    .propagate_to(t_end)
    .expect("entry")
    .final_state;
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let via_tdb_direct = DP54
        .propagate(initial, t_end, &dynamics, &ctx, &dp54_opts)
        .expect("direct")
        .final_state;
    let pos_diff = (via_entry.position_km - via_tdb_direct.position_km).norm();
    let expected_shift = (t_end - epochs[0].elapsed_tt_s).abs() * via_entry.velocity_km_s.norm();
    assert!(
        (pos_diff - expected_shift).abs() < 1.0e-8,
        "pos_diff {pos_diff:e} vs expected_shift {expected_shift:e}"
    );
}

#[test]
fn default_propagation_recovers_si_overflow_and_radial_constant_geometry() {
    let ctx = PropagationContext::default();
    let opts = IntegratorOptions::default();
    let epoch_1s = [VariationalEpoch {
        tdb_j2000_s: tdb_from_tt_j2000_seconds(1.0),
        elapsed_tt_s: 1.0,
    }];

    // DragForce and SourcedDragForce at large radii return zero drag instead of overflowing.
    let drag = DragParameters::from_bc_factor_m2_kg(0.02, SpaceWeather::default(), 100.0).unwrap();
    let sourced = SourcedDragForce::new(drag, SpaceWeatherSource::Fixed(SpaceWeather::default()));
    for (pos, vel) in [
        ([1.0e170, 0.0, 0.0], [0.0, 7.5, 0.0]),
        ([1.5e305, 1.5e305, 1.5e305], [0.0, 0.0, 0.0]),
    ] {
        let state = StatePropagator::new(
            0.0,
            pos,
            vel,
            ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
            IntegratorKind::Dp54,
        )
        .with_drag(drag)
        .propagate_to(1.0)
        .expect("drag at large radius")
        .final_state;
        assert_eq!(
            state.velocity_array().map(f64::to_bits),
            vel.map(f64::to_bits)
        );

        let origin = CartesianState::new(0.0, pos, vel);
        let var = propagate_variational(
            origin,
            &epoch_1s,
            &VariationalEquations {
                force: &sourced,
                parameters: &[],
                sensitivity_parameters: &[],
            },
            IntegratorKind::Dp54,
            &opts,
            &ctx,
        )
        .expect("sourced drag variational at large radius");
        assert_eq!(
            var[0].state.velocity_array().map(f64::to_bits),
            vel.map(f64::to_bits)
        );
        assert!(var[0].state_transition.iter().all(|v| v.is_finite()));
    }

    // ForceModelKind::earth_phase_a(None) and standalone SchwarzschildRelativity under overflow.
    let phase_a_large = StatePropagator::new(
        0.0,
        [1.0e155, 0.0, 0.0],
        [0.0, 7.5, 0.0],
        ForceModelKind::earth_phase_a(None),
        IntegratorKind::Dp54,
    )
    .propagate_to(1.0)
    .expect("earth_phase_a at 1e155 km")
    .final_state;
    assert!(phase_a_large.position_km.iter().all(|v| v.is_finite()));
    assert!(phase_a_large.velocity_km_s.iter().all(|v| v.is_finite()));

    let rel_large_c = SchwarzschildRelativity::new(MU_EARTH, 1.0e152);
    let leo = CartesianState::new(0.0, [7_000.0, 0.0, 0.0], [0.0, 7.5, 0.0]);
    let expected_rel_acc = rel_large_c.acceleration(&leo, &ctx).unwrap();
    assert!(expected_rel_acc.x > 0.0);
    let rel_var = propagate_variational(
        leo,
        &epoch_1s,
        &VariationalEquations {
            force: &rel_large_c,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &opts,
        &ctx,
    )
    .expect("relativity with c = 1e152 km/s");
    assert!(
        ((rel_var[0].state.velocity_km_s.x - expected_rel_acc.x) / expected_rel_acc.x).abs()
            < 1.0e-5
    );
    assert_eq!(
        rel_var[0].state.velocity_km_s.y.to_bits(),
        leo.velocity_km_s.y.to_bits()
    );

    // ThirdBodyGravity at 1e155 km keeps finite indirect Sun/Moon gravity.
    let large = CartesianState::new(0.0, [1.0e155, 0.0, 0.0], [0.0, 7.5, 0.0]);
    let third = ThirdBodyGravity::default();
    let expected_indirect = third.acceleration(&large, &ctx).unwrap();
    assert!(expected_indirect.norm() > 1.0e-7);
    let third_var = propagate_variational(
        large,
        &epoch_1s,
        &VariationalEquations {
            force: &third,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &opts,
        &ctx,
    )
    .expect("third-body at 1e155 km");
    let dv = third_var[0].state.velocity_km_s - large.velocity_km_s;
    assert!((dv - expected_indirect).norm() <= 1.0e-6 * expected_indirect.norm());

    // SolarRadiationPressure: Conical at 1e153 km (1e156 m overflows r^2 in SI)
    // and ApparentDisc with k_ref overflow.
    let srp_overflow = CartesianState::new(0.0, [1.0e153, 0.0, 0.0], [0.0, 7.5, 0.0]);
    let srp_conical = SolarRadiationPressure::new(1.3, 0.02)
        .unwrap()
        .with_shadow_function(ShadowFunction::Conical);
    let expected_srp_acc = srp_conical.acceleration(&srp_overflow, &ctx).unwrap();
    let expected_srp_cr = srp_conical
        .parameter_partials(&[1.3], &srp_overflow, &ctx)
        .unwrap()[0];
    assert!(expected_srp_acc.x > 0.0);
    let srp_var = propagate_variational(
        srp_overflow,
        &epoch_1s,
        &VariationalEquations {
            force: &srp_conical,
            parameters: &[1.3],
            sensitivity_parameters: &[0],
        },
        IntegratorKind::Dp54,
        &opts,
        &ctx,
    )
    .expect("conical SRP at 1e153 km");
    assert!(
        ((srp_var[0].state.velocity_km_s.x - expected_srp_acc.x) / expected_srp_acc.x).abs()
            < 1.0e-12
    );
    assert_eq!(
        srp_var[0].state.velocity_km_s.y.to_bits(),
        srp_overflow.velocity_km_s.y.to_bits()
    );
    assert!(
        ((srp_var[0].sensitivity[(3, 0)] - expected_srp_cr.x) / expected_srp_cr.x).abs() < 1.0e-12
    );

    // At 1e154 km (the largest decade accepted by conical eclipse validation,
    // whose metre norm^2 overflows), zero SRP recovers cleanly under default DP853.
    let srp_zero_state = CartesianState::new(0.0, [1.0e154, 0.0, 0.0], [0.0, 7.5, 0.0]);
    let srp_tiny = SolarRadiationPressure::new(1.0, 1.0e-30)
        .unwrap()
        .with_shadow_function(ShadowFunction::Conical);
    let srp_zero_var = propagate_variational(
        srp_zero_state,
        &epoch_1s,
        &VariationalEquations {
            force: &srp_tiny,
            parameters: &[1.0],
            sensitivity_parameters: &[0],
        },
        IntegratorKind::Dp54,
        &opts,
        &ctx,
    )
    .expect("conical SRP at 1e154 km");
    assert_eq!(
        srp_zero_var[0].state.velocity_array().map(f64::to_bits),
        srp_zero_state.velocity_array().map(f64::to_bits)
    );
    assert!(srp_zero_var[0].sensitivity.iter().all(|v| v.is_finite()));

    let srp_large_k = SolarRadiationPressure::with_pressure(1.0, 1.0e-300, 1.0e290, AU_KM).unwrap();
    let srp_k_state = StatePropagator::new(
        0.0,
        leo.position_array(),
        leo.velocity_array(),
        ForceModelKind::composite(
            ForceModelComponents::earth_two_body().with_solar_radiation_pressure(srp_large_k),
        ),
        IntegratorKind::Dp54,
    )
    .propagate_to(1.0)
    .expect("SRP with overflowing k_ref")
    .final_state;
    let mut dp54_default_opts = IntegratorOptions::default();
    dp54_default_opts.method = Some(IntegrationMethod::DormandPrince54);
    let srp_k_dp54 = StatePropagator::new(
        0.0,
        leo.position_array(),
        leo.velocity_array(),
        ForceModelKind::composite(
            ForceModelComponents::earth_two_body().with_solar_radiation_pressure(srp_large_k),
        ),
        IntegratorKind::Dp54,
    )
    .with_options(dp54_default_opts)
    .propagate_to(1.0)
    .expect("DP54 reference")
    .final_state;
    assert!((srp_k_state.position_km - srp_k_dp54.position_km).norm() < 1.0e-9);
    assert!((srp_k_state.velocity_km_s - srp_k_dp54.velocity_km_s).norm() < 1.0e-11);

    // Ecom2SolarRadiationPressure under position and velocity norm overflow.
    let ecom_conical = Ecom2SolarRadiationPressure::new(1, 0, vec![0.0, 1.0e-8, 0.0, 1.0e-9, 0.0])
        .unwrap()
        .with_shadow_function(ShadowFunction::Conical);
    let ecom_params: Vec<f64> = ecom_conical.parameters().iter().map(|p| p.value).collect();
    let ecom_var = propagate_variational(
        srp_overflow,
        &epoch_1s,
        &VariationalEquations {
            force: &ecom_conical,
            parameters: &ecom_params,
            sensitivity_parameters: &[1],
        },
        IntegratorKind::Dp54,
        &opts,
        &ctx,
    )
    .expect("ECOM2 at 1e153 km");
    assert!(ecom_var[0]
        .state
        .velocity_km_s
        .iter()
        .all(|v| v.is_finite()));
    assert!(ecom_var[0].sensitivity.iter().all(|v| v.is_finite()));

    // EmpiricalRtnAcceleration: constant radial with zero/collinear velocity, and overflowing norms.
    let radial_accel = 1.0e-3;
    let radial = EmpiricalRtnAcceleration::new()
        .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, radial_accel)
        .unwrap();
    let epoch_10s = [VariationalEpoch {
        tdb_j2000_s: tdb_from_tt_j2000_seconds(10.0),
        elapsed_tt_s: 10.0,
    }];
    for v0 in [0.0, 1.0] {
        let initial = CartesianState::new(0.0, [7_000.0, 0.0, 0.0], [v0, 0.0, 0.0]);
        let result = propagate_variational(
            initial,
            &epoch_10s,
            &VariationalEquations {
                force: &radial,
                parameters: &[radial_accel],
                sensitivity_parameters: &[0],
            },
            IntegratorKind::Dp54,
            &opts,
            &ctx,
        )
        .expect("radial constant empirical with collinear velocity");
        let expected_x = 7_000.0 + v0 * 10.0 + 0.5 * radial_accel * 100.0;
        let expected_vx = v0 + radial_accel * 10.0;
        assert!((result[0].state.position_km.x - expected_x).abs() < 1.0e-11);
        assert!((result[0].state.velocity_km_s.x - expected_vx).abs() < 1.0e-12);
        assert!((result[0].sensitivity[(0, 0)] - 50.0).abs() < 1.0e-11);
        assert!((result[0].sensitivity[(3, 0)] - 10.0).abs() < 1.0e-12);
    }
    let rtn = EmpiricalRtnAcceleration::new()
        .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, 1.0e-5)
        .unwrap()
        .with_term(RtnAxis::AlongTrack, EmpiricalHarmonic::Constant, 2.0e-5)
        .unwrap()
        .with_term(RtnAxis::CrossTrack, EmpiricalHarmonic::Constant, 3.0e-5)
        .unwrap();
    let big = f64::from_bits((1023_u64 + 600) << 52);
    let big_state = CartesianState::new(0.0, [big, 0.0, 0.0], [0.0, big, 0.0]);
    let big_res = propagate_variational(
        big_state,
        &epoch_1s,
        &VariationalEquations {
            force: &rtn,
            parameters: &[1.0e-5, 2.0e-5, 3.0e-5],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &opts,
        &ctx,
    )
    .expect("empirical RTN at overflowing norms");
    assert!(big_res[0].state.position_km.iter().all(|v| v.is_finite()));
    assert!(big_res[0].state.velocity_km_s.iter().all(|v| v.is_finite()));
}

/// Smooth velocity-rotating force `a = [-omega * v_y, omega * v_x, 0]`, non-singular
/// at the origin, with exact solution `v(t) = v0 [cos(omega t), sin(omega t), 0]`.
struct VelocityRotationForce(f64);

impl ForceModel for VelocityRotationForce {
    fn acceleration(
        &self,
        state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(Vector3::new(
            -self.0 * state.velocity_km_s.y,
            self.0 * state.velocity_km_s.x,
            0.0,
        ))
    }

    fn acceleration_partials(
        &self,
        _parameters: &[f64],
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        Ok(AccelerationPartials {
            wrt_position: nalgebra::Matrix3::zeros(),
            wrt_velocity: nalgebra::Matrix3::new(
                0.0, -self.0, 0.0, self.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ),
        })
    }
}

#[test]
fn default_propagation_controls_velocity_from_zero_or_underflowing_radius() {
    let omega = 10_000.0;
    let force = VelocityRotationForce(omega);
    let v0 = 1.0;
    let dt = 5.0e-4;
    let mut options = IntegratorOptions::default();
    options.abs_tol = 1.0e-2;
    options.max_step = 1.0;
    let epochs = [VariationalEpoch {
        tdb_j2000_s: tdb_from_tt_j2000_seconds(dt),
        elapsed_tt_s: dt,
    }];
    let expected_v = Vector3::new(v0 * libm::cos(omega * dt), v0 * libm::sin(omega * dt), 0.0);

    // Position amplitude is v0 / omega = 1e-4 km << abs_tol = 1e-2 km, while
    // velocity amplitude is 1.0 km/s >> abs_tol = 1e-2 km/s, so velocity must
    // stay under error control to track the 5 rad velocity rotation within abs_tol.
    for r0 in [[0.0, 0.0, 0.0], [1.0e-200, 0.0, 0.0]] {
        let initial = CartesianState::new(0.0, r0, [v0, 0.0, 0.0]);
        let out = propagate_variational(
            initial,
            &epochs,
            &VariationalEquations {
                force: &force,
                parameters: &[],
                sensitivity_parameters: &[],
            },
            IntegratorKind::Dp54,
            &options,
            &PropagationContext::default(),
        )
        .expect("default propagation from singular radius");
        let velocity_err = (out[0].state.velocity_km_s - expected_v).norm();
        assert!(
            velocity_err < options.abs_tol,
            "r0={r0:?}: velocity error {velocity_err:e} exceeds controlled bound"
        );
    }
}

#[test]
fn default_propagation_accepts_negative_finite_mu() {
    let mu = -1.0;
    let r0 = [7_000.0, 0.0, 0.0];
    let v0 = [0.0, 7.5, 0.0];
    let duration = 600.0;

    let default_state = StatePropagator::new(
        0.0,
        r0,
        v0,
        ForceModelKind::TwoBody { mu_km3_s2: mu },
        IntegratorKind::Dp54,
    )
    .propagate_to(duration)
    .expect("default propagation with negative finite mu")
    .final_state;

    let mut dp54_opts = IntegratorOptions::default();
    dp54_opts.method = Some(IntegrationMethod::DormandPrince54);
    dp54_opts.abs_tol = 1.0e-12;
    dp54_opts.rel_tol = 1.0e-12;
    let dp54_state = StatePropagator::new(
        0.0,
        r0,
        v0,
        ForceModelKind::TwoBody { mu_km3_s2: mu },
        IntegratorKind::Dp54,
    )
    .with_options(dp54_opts)
    .propagate_to(duration)
    .expect("DP54 propagation with negative finite mu")
    .final_state;

    // Specific mechanical energy `v^2 / 2 - mu / r` and angular momentum `r x v`
    // are exact invariants of the repulsive inverse-square force `a = -mu r / r^3`.
    let energy =
        |s: &CartesianState| 0.5 * s.velocity_km_s.norm_squared() - mu / s.position_km.norm();
    let initial = CartesianState::new(0.0, r0, v0);
    let e0 = energy(&initial);
    let h0 = initial.position_km.cross(&initial.velocity_km_s);
    assert!(((energy(&default_state) - e0) / e0).abs() < 1.0e-12);
    assert!(
        (default_state
            .position_km
            .cross(&default_state.velocity_km_s)
            - h0)
            .norm()
            < 1.0e-10
    );
    assert!((default_state.position_km - dp54_state.position_km).norm() < 1.0e-9);
    assert!((default_state.velocity_km_s - dp54_state.velocity_km_s).norm() < 1.0e-12);

    // Variational propagation with TwoBodyGravity { mu: -1.0 } also succeeds under default options.
    let force = TwoBodyGravity { mu };
    let var = propagate_variational(
        initial,
        &[VariationalEpoch::from_tdb_seconds(0.0, duration)],
        &VariationalEquations {
            force: &force,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &IntegratorOptions::default(),
        &PropagationContext::default(),
    )
    .expect("variational propagation with negative finite mu");
    assert!((var[0].state.position_km - dp54_state.position_km).norm() < 1.0e-9);
    assert!(var[0].state_transition.iter().all(|v| v.is_finite()));

    // Underflowing velocity tolerance with a zero velocity component (either
    // tiny mu or overflowing |v| * r^2 with standard Earth mu) must not leave
    // zero absolute velocity tolerance (which would divide 0/0 in step scaling).
    let elapsed_tt_10s = VariationalEpoch::from_tdb_seconds(0.0, 10.0).elapsed_tt_s;
    for (r0_underflow, v0_underflow, mu_km3_s2, force_kind) in [
        (
            [1.0e15, 0.0, 0.0],
            [0.0, 7.5, 0.0],
            1.0e-300,
            ForceModelKind::TwoBody {
                mu_km3_s2: 1.0e-300,
            },
        ),
        (
            [1.0e150, 0.0, 0.0],
            [0.0, 1.0e7, 0.0],
            MU_EARTH,
            ForceModelKind::two_body(),
        ),
    ] {
        let underflow_state = StatePropagator::new(
            0.0,
            r0_underflow,
            v0_underflow,
            force_kind,
            IntegratorKind::Dp54,
        )
        .propagate_to(10.0)
        .expect("default propagation with underflowing velocity tolerance")
        .final_state;
        let expected_vx = -(mu_km3_s2 / (r0_underflow[0] * r0_underflow[0])) * elapsed_tt_10s;
        assert!(
            (underflow_state.velocity_km_s.x - expected_vx).abs() <= 1.0e-12 * expected_vx.abs(),
            "vx={}, expected {expected_vx}",
            underflow_state.velocity_km_s.x
        );
        assert_eq!(
            underflow_state.velocity_km_s.y.to_bits(),
            v0_underflow[1].to_bits()
        );
        assert_eq!(underflow_state.velocity_km_s.z.to_bits(), 0.0_f64.to_bits());
        let expected_y = v0_underflow[1] * elapsed_tt_10s;
        assert!(
            (underflow_state.position_km.y - expected_y).abs() <= 1.0e-12 * expected_y,
            "got {}, expected {expected_y}",
            underflow_state.position_km.y
        );
    }
}

#[test]
fn default_propagation_falls_back_when_arc_exceeds_offset_range() {
    let r0 = [7_000.0, 0.0, 0.0];
    let v0 = [0.0, 1.0e-12, 0.0];
    let cov0 = Covariance6::from_diagonal([1.0, 1.0, 1.0, 1.0e-24, 1.0e-24, 1.0e-24])
        .expect("diagonal initial covariance");
    let labeled_cov0 = LabeledCovariance6 {
        covariance: cov0,
        frame: CovarianceFrame::Inertial,
    };
    let max_offset_f64 = 5_192_296_858_534_827.0 * 32_768.0;

    // Boundary-crossing arcs (start inside Offset, end outside), reverse arcs,
    // exact Offset boundary arcs, and span-overflowing arcs (both endpoints
    // inside Offset, span exceeding Offset).
    let cases = [
        (1.70e20, 1.71e20, 1.0e18),
        (1.71e20, 1.70e20, 1.0e18),
        (-1.70e20, -1.71e20, 1.0e18),
        (0.0, 1.0e21, 1.0e21),
        (1.0e21, 0.0, 1.0e21),
        (0.0, -1.0e21, 1.0e21),
        (-1.0e20, 1.0e20, 2.0e20),
        (1.0e20, -1.0e20, 2.0e20),
        (0.0, max_offset_f64, max_offset_f64),
    ];

    for (initial_tdb, t_end, step) in cases {
        let mut options = IntegratorOptions::default();
        options.max_step = step;
        let span = t_end - initial_tdb;

        let prop = StatePropagator::new(
            initial_tdb,
            r0,
            v0,
            ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
            IntegratorKind::Dp54,
        )
        .with_options(options);

        let propagated = prop
            .propagate_to(t_end)
            .unwrap_or_else(|e| panic!("propagate_to {initial_tdb:e} -> {t_end:e}: {e:?}"))
            .final_state;
        assert_eq!(propagated.velocity_km_s.x.to_bits(), v0[0].to_bits());
        assert_eq!(propagated.velocity_km_s.y.to_bits(), v0[1].to_bits());
        assert_eq!(propagated.velocity_km_s.z.to_bits(), v0[2].to_bits());
        let expected_y = v0[1] * span;
        assert!(
            (propagated.position_km.y - expected_y).abs() <= 1.0e-10 * expected_y.abs(),
            "{initial_tdb:e} -> {t_end:e}: y={}, expected {expected_y}",
            propagated.position_km.y
        );

        let eph = prop
            .ephemeris(&[initial_tdb, t_end])
            .unwrap_or_else(|e| panic!("ephemeris {initial_tdb:e} -> {t_end:e}: {e:?}"));
        assert_eq!(eph.len(), 2);
        assert_eq!(
            eph[1].position_array().map(f64::to_bits),
            propagated.position_array().map(f64::to_bits)
        );
        assert_eq!(
            eph[1].velocity_array().map(f64::to_bits),
            propagated.velocity_array().map(f64::to_bits)
        );

        let mut config = PropagationConfig::new(initial_tdb, r0, v0);
        config.mu_km3_s2 = Some(0.0);
        config.options = options;
        let driven = propagate_states(&config, &[t_end])
            .unwrap_or_else(|e| panic!("propagate_states {initial_tdb:e} -> {t_end:e}: {e:?}"));
        assert_eq!(
            driven[0].position_array().map(f64::to_bits),
            propagated.position_array().map(f64::to_bits)
        );
        assert_eq!(
            driven[0].velocity_array().map(f64::to_bits),
            propagated.velocity_array().map(f64::to_bits)
        );

        let cov_eph = prop
            .propagate_covariance(
                labeled_cov0,
                &[t_end],
                &CovariancePropagationOptions::default(),
            )
            .unwrap_or_else(|e| panic!("propagate_covariance {initial_tdb:e} -> {t_end:e}: {e:?}"));
        let node = cov_eph.nodes()[0];
        assert_eq!(
            node.state.position_array().map(f64::to_bits),
            propagated.position_array().map(f64::to_bits)
        );
        let expected_var_r = 1.0 + span * span * 1.0e-24;
        let expected_cov_rv = span * 1.0e-24;
        let m = node.covariance.as_matrix();
        for axis in 0..3 {
            assert!(
                (m[axis][axis] - expected_var_r).abs() <= 1.0e-10 * expected_var_r,
                "{initial_tdb:e} -> {t_end:e}: var_r[{axis}]={}, expected {expected_var_r}",
                m[axis][axis]
            );
            assert!(
                (m[axis][axis + 3] - expected_cov_rv).abs() <= 1.0e-10 * expected_cov_rv.abs(),
                "{initial_tdb:e} -> {t_end:e}: cov_rv[{axis}]={}, expected {expected_cov_rv}",
                m[axis][axis + 3]
            );
            assert_eq!(m[axis + 3][axis + 3].to_bits(), 1.0e-24_f64.to_bits());
        }

        let (state_wc, cov_wc) = prop
            .propagate_state_with_covariance(cov0, span)
            .unwrap_or_else(|e| {
                panic!("propagate_state_with_covariance {initial_tdb:e} -> {t_end:e}: {e:?}")
            });
        assert_eq!(
            state_wc.position_array().map(f64::to_bits),
            propagated.position_array().map(f64::to_bits)
        );
        assert_eq!(
            cov_wc.as_matrix().map(|r| r.map(f64::to_bits)),
            m.map(|r| r.map(f64::to_bits))
        );

        let epoch = VariationalEpoch::from_tdb_seconds(initial_tdb, t_end);
        let zero_gravity = TwoBodyGravity { mu: 0.0 };
        let var = propagate_variational(
            CartesianState::new(initial_tdb, r0, v0),
            &[epoch],
            &VariationalEquations {
                force: &zero_gravity,
                parameters: &[],
                sensitivity_parameters: &[],
            },
            IntegratorKind::Dp54,
            &options,
            &PropagationContext::default(),
        )
        .unwrap_or_else(|e| panic!("propagate_variational {initial_tdb:e} -> {t_end:e}: {e:?}"));
        let dt = epoch.elapsed_tt_s;
        assert_eq!(var[0].state.velocity_km_s.y.to_bits(), v0[1].to_bits());
        assert!((var[0].state.position_km.y - v0[1] * dt).abs() <= 1.0e-12 * (v0[1] * dt).abs());
        for axis in 0..3 {
            assert_eq!(var[0].state_transition[(axis, axis)], 1.0);
            assert_eq!(var[0].state_transition[(axis + 3, axis + 3)], 1.0);
            assert!(
                (var[0].state_transition[(axis, axis + 3)] - dt).abs() <= 1.0e-12 * dt.abs(),
                "Phi[{axis},{}]={}",
                axis + 3,
                var[0].state_transition[(axis, axis + 3)]
            );
        }
    }

    // Multi-epoch monotonic arcs crossing the Offset boundary or exceeding its span.
    let mut wide_opts = IntegratorOptions::default();
    wide_opts.max_step = 2.0e21;
    let multi_prop = StatePropagator::new(
        0.0,
        r0,
        v0,
        ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
        IntegratorKind::Dp54,
    )
    .with_options(wide_opts);
    let multi = multi_prop
        .ephemeris(&[1.0e20, 1.0e21, 2.0e21])
        .expect("multi-epoch arc crossing Offset boundary and 2e21 TDB");
    assert_eq!(multi.len(), 3);
    for (state, epoch) in multi.iter().zip([1.0e20, 1.0e21, 2.0e21]) {
        for axis in 0..3 {
            assert_eq!(state.velocity_km_s[axis].to_bits(), v0[axis].to_bits());
            let expected = r0[axis] + v0[axis] * epoch;
            let position = state.position_km[axis];
            assert!(
                (position - expected).abs() <= 1.0e-10 * expected.abs(),
                "{epoch:e}: position[{axis}]={position}, expected {expected}"
            );
        }
    }
    // The same epoch in one arc: the DP54 restart grows its step in each arc.
    let far = multi_prop
        .ephemeris(&[2.0e21])
        .expect("one arc to 2e21 TDB");
    let far_cov = multi_prop
        .propagate_covariance(
            labeled_cov0,
            &[2.0e21],
            &CovariancePropagationOptions::default(),
        )
        .expect("covariance propagation at 2e21 TDB");
    assert_eq!(
        far_cov.nodes()[0].state.position_array().map(f64::to_bits),
        far[0].position_array().map(f64::to_bits)
    );

    // Nonzero two-body gravity at large radius across the Offset boundary matches explicit DP54.
    let mut tb_opts = IntegratorOptions::default();
    tb_opts.max_step = 1.0e18;
    let mut dp54_opts = tb_opts;
    dp54_opts.initial_step = 1.0e18;
    dp54_opts.method = Some(IntegrationMethod::DormandPrince54);
    let large_r = [1.0e15, 0.0, 0.0];
    let small_v = [0.0, 1.0e-6, 0.0];
    let default_tb = StatePropagator::new(
        1.70e20,
        large_r,
        small_v,
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options(tb_opts)
    .propagate_to(1.71e20)
    .expect("two-body propagation across Offset boundary")
    .final_state;
    let dp54_tb = StatePropagator::new(
        1.70e20,
        large_r,
        small_v,
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options(dp54_opts)
    .propagate_to(1.71e20)
    .expect("DP54 two-body propagation across Offset boundary")
    .final_state;
    assert!(
        (default_tb.position_km - dp54_tb.position_km).norm()
            <= 1.0e-10 * dp54_tb.position_km.norm()
    );
    assert!(
        (default_tb.velocity_km_s - dp54_tb.velocity_km_s).norm()
            <= 1.0e-10 * dp54_tb.velocity_km_s.norm()
    );

    // Finite-difference STM across the Offset boundary also succeeds under default options.
    let stm = StatePropagator::new(
        1.70e20,
        r0,
        [0.0, 1.0e-15, 0.0],
        ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
        IntegratorKind::Dp54,
    )
    .with_options(tb_opts)
    .state_transition_matrix_to(1.71e20)
    .expect("finite-difference STM across Offset boundary");
    for axis in 0..3 {
        assert!((stm[axis][axis] - 1.0).abs() <= 1.0e-6);
        assert!((stm[axis + 3][axis + 3] - 1.0).abs() <= 1.0e-12);
        assert!((stm[axis][axis + 3] - 1.0e18).abs() <= 1.0e-9 * 1.0e18);
    }
}

#[test]
fn default_backward_propagation_survives_eop_probe_near_offset_min() {
    let initial_tdb = -20_585.0;
    let t_end = -20_595.0;
    let r0 = [1.0e15, 0.0, 0.0];
    let v0 = [0.0, 2.0e-14, 0.0];

    let samples = [51_544, 51_545]
        .map(|mjd_utc| Iers2010EopSample {
            mjd_utc,
            xp_arcsec: 0.043,
            yp_arcsec: 0.377,
            ut1_minus_utc_s: 0.355,
            lod_s: 0.0,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        })
        .to_vec();
    let forces = ForceModelKind::composite(
        ForceModelComponents::earth_two_body()
            .with_spherical_harmonic(SphericalHarmonicGravityConfig::earth(2, 2).unwrap()),
    );
    let mut default_opts = IntegratorOptions::default();
    default_opts.max_step = 5_192_296_858_534_827.0 * 32_768.0;
    let mut dp54_opts = default_opts;
    dp54_opts.method = Some(IntegrationMethod::DormandPrince54);

    for validity in [ValidityMode::Strict, ValidityMode::Permissive] {
        let provider = Iers2010EarthOrientationProvider::new(samples.clone())
            .unwrap()
            .with_validity(validity);
        let ctx = PropagationContext::default().with_body_fixed_frame_provider(Arc::new(provider));

        let dp54 = StatePropagator::new(initial_tdb, r0, v0, forces, IntegratorKind::Dp54)
            .with_options(dp54_opts)
            .propagate_to_with_context(t_end, &ctx)
            .expect("explicit DP54 backward arc inside EOP coverage");

        let default = StatePropagator::new(initial_tdb, r0, v0, forces, IntegratorKind::Dp54)
            .with_options(default_opts)
            .propagate_to_with_context(t_end, &ctx)
            .expect("default backward arc whose initial probe nears Offset::MIN");

        assert_eq!(default.ut1_degraded, None);
        assert_eq!(
            default.final_state.epoch_tdb_seconds.to_bits(),
            t_end.to_bits()
        );
        assert!(default
            .final_state
            .position_km
            .iter()
            .chain(default.final_state.velocity_km_s.iter())
            .all(|v| v.is_finite()));
        assert!(
            (default.final_state.position_km - dp54.final_state.position_km).norm()
                <= 1.0e-12 * dp54.final_state.position_km.norm()
        );
        assert!(
            (default.final_state.velocity_km_s - dp54.final_state.velocity_km_s).norm() <= 1.0e-12
        );
    }
}

#[test]
fn default_propagation_falls_back_when_empirical_parameter_overflows_si() {
    let r0 = [7_000.0, 0.0, 0.0];
    let v0 = [0.0, 7.0, 0.0];
    let t_end = 1.0e-300;
    let mut default_opts = IntegratorOptions::default();
    default_opts.max_step = 1.0e-300;
    default_opts.min_step = 1.0e-305;
    let mut dp54_opts = default_opts;
    dp54_opts.method = Some(IntegrationMethod::DormandPrince54);

    let ctx = PropagationContext::default();
    for coeff in [1.0e306, -1.0e306] {
        let empirical = Arc::new(
            EmpiricalRtnAcceleration::new()
                .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, coeff)
                .unwrap(),
        );
        let additional: [Arc<dyn ForceModel>; 1] = [empirical.clone()];
        let make_prop = |options| {
            StatePropagator::new(
                0.0,
                r0,
                v0,
                ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
                IntegratorKind::Dp54,
            )
            .with_options(options)
        };
        let dp54 = make_prop(dp54_opts)
            .propagate_to_with_additional_forces(t_end, &additional, &ctx)
            .expect("explicit DP54 with large empirical parameter")
            .final_state;
        let default = make_prop(default_opts)
            .propagate_to_with_additional_forces(t_end, &additional, &ctx)
            .expect("default propagation with large empirical parameter")
            .final_state;

        assert_eq!(
            default.position_km.x.to_bits(),
            dp54.position_km.x.to_bits()
        );
        assert_eq!(
            default.position_km.z.to_bits(),
            dp54.position_km.z.to_bits()
        );
        assert!(
            (default.position_km.y - dp54.position_km.y).abs() <= 1.0e-9 * dp54.position_km.y.abs(),
            "y={:e}, dp54={:e}",
            default.position_km.y,
            dp54.position_km.y
        );
        let expected_vx = coeff * t_end;
        assert!(
            (default.velocity_km_s.x - expected_vx).abs() <= 1.0e-9 * expected_vx.abs(),
            "vx={}, expected {expected_vx}",
            default.velocity_km_s.x
        );
        assert!(
            (default.velocity_km_s.x - dp54.velocity_km_s.x).abs()
                <= 1.0e-9 * dp54.velocity_km_s.x.abs(),
            "vx={}, dp54={}",
            default.velocity_km_s.x,
            dp54.velocity_km_s.x
        );
        assert_eq!(default.velocity_km_s.y.to_bits(), v0[1].to_bits());
        assert_eq!(default.velocity_km_s.z.to_bits(), v0[2].to_bits());

        let eph = make_prop(default_opts)
            .ephemeris_with_additional_forces(&[t_end], &additional, &ctx)
            .expect("default ephemeris with large empirical parameter");
        assert_eq!(
            eph[0].position_array().map(f64::to_bits),
            default.position_array().map(f64::to_bits)
        );
        assert_eq!(
            eph[0].velocity_array().map(f64::to_bits),
            default.velocity_array().map(f64::to_bits)
        );

        let epoch = VariationalEpoch::from_tdb_seconds(0.0, t_end);
        let equations = VariationalEquations {
            force: empirical.as_ref(),
            parameters: &[coeff],
            sensitivity_parameters: &[0],
        };
        let var_dp54 = propagate_variational(
            CartesianState::new(0.0, r0, v0),
            &[epoch],
            &equations,
            IntegratorKind::Dp54,
            &dp54_opts,
            &ctx,
        )
        .expect("explicit DP54 variational propagation with large empirical parameter");
        let var = propagate_variational(
            CartesianState::new(0.0, r0, v0),
            &[epoch],
            &equations,
            IntegratorKind::Dp54,
            &default_opts,
            &ctx,
        )
        .expect("default variational propagation with large empirical parameter");
        assert_eq!(
            var[0].state.position_array().map(f64::to_bits),
            var_dp54[0].state.position_array().map(f64::to_bits)
        );
        assert_eq!(
            var[0].state.velocity_array().map(f64::to_bits),
            var_dp54[0].state.velocity_array().map(f64::to_bits)
        );
        assert_eq!(
            var[0].sensitivity[(3, 0)].to_bits(),
            var_dp54[0].sensitivity[(3, 0)].to_bits()
        );
        assert!(
            (var[0].sensitivity[(3, 0)] - t_end).abs() <= 1.0e-12 * t_end,
            "dv_x/da_r={}, expected {t_end:e}",
            var[0].sensitivity[(3, 0)]
        );
    }
}

/// A constant acceleration in km/s².
struct ConstantAcceleration([f64; 3]);

impl ForceModel for ConstantAcceleration {
    fn acceleration(
        &self,
        _state: &CartesianState,
        _ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(Vector3::from(self.0))
    }
}

fn state_bits(state: &CartesianState) -> [u64; 6] {
    let [x, y, z] = state.position_array();
    let [vx, vy, vz] = state.velocity_array();
    [x, y, z, vx, vy, vz].map(f64::to_bits)
}

fn variational_bits(states: &[VariationalState]) -> Vec<u64> {
    states
        .iter()
        .flat_map(|state| {
            state_bits(&state.state)
                .into_iter()
                .chain(state.state_transition.iter().map(|v| v.to_bits()))
                .chain(state.sensitivity.iter().map(|v| v.to_bits()))
        })
        .collect()
}

fn matrix_bits(matrix: [[f64; 6]; 6]) -> [[u64; 6]; 6] {
    matrix.map(|row| row.map(f64::to_bits))
}

fn with_steps(step: f64) -> IntegratorOptions {
    let mut options = IntegratorOptions::default();
    options.max_step = step;
    options.min_step = 1.0e-308;
    options
}

fn explicit_dp54(options: IntegratorOptions) -> IntegratorOptions {
    let mut options = options;
    options.method = Some(IntegrationMethod::DormandPrince54);
    options
}

/// `propagate_variational` from J2000 to TDB `span` under `options`,
/// checked bit for bit against explicit DP54 over the same epoch.
fn variational_matches_dp54(
    equations: &VariationalEquations<'_>,
    r0: [f64; 3],
    v0: [f64; 3],
    span: f64,
    options: IntegratorOptions,
) -> VariationalState {
    let epochs = [VariationalEpoch::from_tdb_seconds(0.0, span)];
    let run = |options: &IntegratorOptions| {
        propagate_variational(
            CartesianState::new(0.0, r0, v0),
            &epochs,
            equations,
            IntegratorKind::Dp54,
            options,
            &PropagationContext::default(),
        )
    };
    let default = run(&options).expect("default variational propagation");
    let dp54 = run(&explicit_dp54(options)).expect("explicit DP54 variational propagation");
    assert_eq!(variational_bits(&default), variational_bits(&dp54));
    default.into_iter().next().expect("one epoch")
}

#[test]
fn default_propagation_restarts_on_dp54_where_si_scaling_overflows() {
    // Each arc is finite in kilometres, while its acceleration, a sum of
    // force terms, a parameter partial or its state leaves the binary64
    // range once scaled to metres, where Orekit's SI arithmetic overflows.
    // The default restarts such an arc on the kilometre Dormand–Prince 5(4)
    // path: propagate_variational over a given epoch matches explicit DP54
    // bit for bit. The other entry points integrate to the elapsed TT of
    // Dormand–Prince 8(5,3), which keeps the 3.3e-10 s/s change of
    // TDB - TT that DP54's elapsed TT loses near J2000, so where the two
    // differ their bits are regression locks.
    let ctx = PropagationContext::default();
    let cov0 = Covariance6::from_diagonal([1.0; 6]).expect("identity covariance");
    let labeled = LabeledCovariance6 {
        covariance: cov0,
        frame: CovarianceFrame::Inertial,
    };
    let cov_options = CovariancePropagationOptions::default();

    // Earth's gravity at 1e-150 km: 3.986e305 km/s².
    let options = with_steps(1.0e-306);
    let make = |options| {
        StatePropagator::new(
            0.0,
            [1.0e-150, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            ForceModelKind::two_body(),
            IntegratorKind::Dp54,
        )
        .with_options(options)
    };
    let default = make(options).propagate_to(1.0e-306).expect("default");
    let dp54 = make(explicit_dp54(options))
        .propagate_to(1.0e-306)
        .expect("explicit DP54");
    assert_eq!(
        state_bits(&default.final_state),
        [
            0x20ca_2fe7_6a3f_9475,
            0x0066_789e_3730_d3e4,
            0,
            0xbfd9_82ab_6d48_7392,
            0x3ff0_0000_0000_0000,
            0,
        ]
    );
    assert_eq!(
        (
            default.stats.accepted_steps,
            default.stats.rejected_steps,
            default.stats.evaluations
        ),
        (
            dp54.stats.accepted_steps,
            dp54.stats.rejected_steps,
            dp54.stats.evaluations
        )
    );
    let eph = make(options).ephemeris(&[1.0e-306]).expect("ephemeris");
    assert_eq!(state_bits(&eph[0]), state_bits(&default.final_state));

    // mu = 5e305 km³/s² at 1 km, through every entry point.
    let options = with_steps(1.0e-305);
    let prop = StatePropagator::new(
        0.0,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        ForceModelKind::TwoBody { mu_km3_s2: 5.0e305 },
        IntegratorKind::Dp54,
    )
    .with_options(options);
    let state = prop
        .propagate_to(1.0e-305)
        .expect("propagate_to")
        .final_state;
    assert_eq!(
        state_bits(&state),
        [
            0x3ff0_0000_0000_0000,
            0x009c_16c5_c4fd_08dc,
            0,
            0xc013_ffff_ffe3_6520,
            0x3ff0_0000_0000_0000,
            0,
        ]
    );
    let eph = prop.ephemeris(&[1.0e-305]).expect("ephemeris");
    assert_eq!(state_bits(&eph[0]), state_bits(&state));
    let node = prop
        .propagate_covariance(labeled, &[1.0e-305], &cov_options)
        .expect("covariance")
        .nodes()[0];
    assert_eq!(state_bits(&node.state), state_bits(&state));
    let covariance = node.covariance.into_matrix();
    assert_eq!(
        [covariance[0][0], covariance[0][3], covariance[3][3]].map(f64::to_bits),
        [
            0x3ff0_0000_0000_0000,
            0x4023_ffff_ffe3_6520,
            0x4059_3fff_ffb8_7cd0
        ]
    );
    let (with_cov_state, with_cov) = prop
        .propagate_state_with_covariance(cov0, 1.0e-305)
        .expect("state with covariance");
    assert_eq!(state_bits(&with_cov_state), state_bits(&state));
    assert_eq!(matrix_bits(with_cov.into_matrix()), matrix_bits(covariance));
    let stm = prop.state_transition_matrix_to(1.0e-305).expect("STM");
    assert_eq!(
        [stm[0][0], stm[3][0], stm[4][1]].map(f64::to_bits),
        [
            0x3fef_ffff_fffc_52a0,
            0x4023_ffff_ffe5_dc20,
            0xc013_ffff_ffe2_ffb4
        ]
    );
    let heavy = TwoBodyGravity { mu: 5.0e305 };
    let equations = VariationalEquations {
        force: &heavy,
        parameters: &[],
        sensitivity_parameters: &[],
    };
    variational_matches_dp54(
        &equations,
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        1.0e-305,
        options,
    );

    // Two 1e305 km/s² empirical terms, which sum past the range in m/s², and
    // a custom force of 5e305 km/s².
    let empirical = || {
        EmpiricalRtnAcceleration::new()
            .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, 1.0e305)
            .expect("empirical term")
    };
    let summed: [Arc<dyn ForceModel>; 2] = [Arc::new(empirical()), Arc::new(empirical())];
    let custom: [Arc<dyn ForceModel>; 1] = [Arc::new(ConstantAcceleration([5.0e305, 0.0, 0.0]))];
    let prop = StatePropagator::new(
        0.0,
        [7_000.0, 0.0, 0.0],
        [0.0, 7.0, 0.0],
        ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
        IntegratorKind::Dp54,
    )
    .with_options(options);
    for (additional, expected_vx) in [
        (&summed[..], 0x3fff_ffff_ffd2_3b66_u64),
        (&custom[..], 0x4013_ffff_ffe3_6520),
    ] {
        let state = prop
            .propagate_to_with_additional_forces(1.0e-305, additional, &ctx)
            .expect("propagate_to")
            .final_state;
        assert_eq!(
            state_bits(&state),
            [
                0x40bb_5800_0000_0000,
                0x00c8_93ed_0c5d_67c1,
                0,
                expected_vx,
                0x401c_0000_0000_0000,
                0,
            ]
        );
        let eph = prop
            .ephemeris_with_additional_forces(&[1.0e-305], additional, &ctx)
            .expect("ephemeris");
        assert_eq!(state_bits(&eph[0]), state_bits(&state));
    }
    let mut composite = CompositeForceModel::new();
    composite.add(Box::new(empirical()));
    composite.add(Box::new(empirical()));
    let parameters = composite
        .parameters()
        .into_iter()
        .map(|p| p.value)
        .collect::<Vec<_>>();
    let equations = VariationalEquations {
        force: &composite,
        parameters: &parameters,
        sensitivity_parameters: &[],
    };
    variational_matches_dp54(
        &equations,
        [7_000.0, 0.0, 0.0],
        [0.0, 7.0, 0.0],
        1.0e-305,
        options,
    );
    let custom = ConstantAcceleration([5.0e305, 0.0, 0.0]);
    let equations = VariationalEquations {
        force: &custom,
        parameters: &[],
        sensitivity_parameters: &[],
    };
    variational_matches_dp54(
        &equations,
        [7_000.0, 0.0, 0.0],
        [0.0, 7.0, 0.0],
        1.0e-305,
        options,
    );

    // SRP with an area-to-mass ratio of 1e315 m²/kg at zero reflectivity:
    // its reflectivity partial leaves the range in m/s².
    let srp = SolarRadiationPressure::with_pressure_and_spacecraft(
        1.0,
        1.0e305,
        1.0e-10,
        4.56e-6,
        1.495_978_707e11,
    )
    .expect("SRP");
    let equations = VariationalEquations {
        force: &srp,
        parameters: &[0.0],
        sensitivity_parameters: &[0],
    };
    let state = variational_matches_dp54(
        &equations,
        [26_560.0, 0.0, 0.0],
        [0.0, 3.874, 0.0],
        1.0e-305,
        options,
    );
    assert_eq!(state.sensitivity[(3, 0)].to_bits(), 0xc020_f8e6_6b72_c4ec);

    // 1e305 km moving at 1e304 km/s: past 1.8e305 km the state leaves the
    // range in metres, and after 100 s it is 1.1e306 km.
    let earth = TwoBodyGravity::default();
    let free = TwoBodyGravity { mu: 0.0 };
    for (kind, force) in [
        (ForceModelKind::two_body(), &earth),
        (ForceModelKind::TwoBody { mu_km3_s2: 0.0 }, &free),
    ] {
        let make = |options| {
            StatePropagator::new(
                0.0,
                [1.0e305, 0.0, 0.0],
                [1.0e304, 0.0, 0.0],
                kind,
                IntegratorKind::Dp54,
            )
            .with_options(options)
        };
        let options = IntegratorOptions::default();
        let prop = make(options);
        let dp54 = make(explicit_dp54(options));
        let default = prop.propagate_to(100.0).expect("propagate_to");
        let explicit = dp54.propagate_to(100.0).expect("explicit DP54");
        // At 100 s from J2000 both elapsed TT are the same binary64 value.
        assert_eq!(
            state_bits(&default.final_state),
            state_bits(&explicit.final_state)
        );
        assert_eq!(
            state_bits(&default.final_state),
            [0x7f79_102f_f7d3_54e1, 0, 0, 0x7f0d_2a1b_e404_8f90, 0, 0]
        );
        assert_eq!(
            (
                default.stats.accepted_steps,
                default.stats.rejected_steps,
                default.stats.evaluations
            ),
            (
                explicit.stats.accepted_steps,
                explicit.stats.rejected_steps,
                explicit.stats.evaluations
            )
        );
        let eph = prop.ephemeris(&[100.0]).expect("ephemeris");
        assert_eq!(state_bits(&eph[0]), state_bits(&default.final_state));
        assert_eq!(
            matrix_bits(prop.state_transition_matrix_to(100.0).expect("STM")),
            matrix_bits(
                dp54.state_transition_matrix_to(100.0)
                    .expect("explicit DP54 STM")
            )
        );
        let node = prop
            .propagate_covariance(labeled, &[100.0], &cov_options)
            .expect("covariance")
            .nodes()[0];
        assert_eq!(state_bits(&node.state), state_bits(&default.final_state));
        // Force-free, Phi = [[I, t I], [0, I]], so P = Phi Phi^T has 1 + t^2,
        // t and 1 at these entries, with t the elapsed TT.
        let covariance = node.covariance.into_matrix();
        assert_eq!(
            [covariance[0][0], covariance[0][3], covariance[3][3]].map(f64::to_bits),
            [
                0x40c3_887f_ffc8_217f,
                0x4058_ffff_ffdc_3e66,
                0x3ff0_0000_0000_0000
            ]
        );
        let (with_cov_state, with_cov) = prop
            .propagate_state_with_covariance(cov0, 100.0)
            .expect("state with covariance");
        assert_eq!(
            state_bits(&with_cov_state),
            state_bits(&default.final_state)
        );
        assert_eq!(matrix_bits(with_cov.into_matrix()), matrix_bits(covariance));
        let equations = VariationalEquations {
            force,
            parameters: &[],
            sensitivity_parameters: &[],
        };
        variational_matches_dp54(
            &equations,
            [1.0e305, 0.0, 0.0],
            [1.0e304, 0.0, 0.0],
            100.0,
            options,
        );
    }
}

#[test]
fn default_propagation_advances_from_an_underflowing_first_guess_with_zero_min_step() {
    // A 1e300 km/s² radial term at 1e-100 km with 1e-100 km/s: scaled by
    // the tolerances, the first guess of the initial step is below the
    // binary64 range. With a zero minimum step the first step is the
    // smallest positive one.
    let empirical: [Arc<dyn ForceModel>; 1] = [Arc::new(
        EmpiricalRtnAcceleration::new()
            .with_term(RtnAxis::Radial, EmpiricalHarmonic::Constant, 1.0e300)
            .expect("empirical term"),
    )];
    let ctx = PropagationContext::default();
    let run = |method, min_step| {
        let mut options = IntegratorOptions::default();
        options.method = method;
        options.abs_tol = 1.0e-100;
        options.max_step = 1.0e-300;
        options.min_step = min_step;
        let prop = StatePropagator::new(
            0.0,
            [1.0e-100, 0.0, 0.0],
            [0.0, 1.0e-100, 0.0],
            ForceModelKind::TwoBody { mu_km3_s2: 0.0 },
            IntegratorKind::Dp54,
        )
        .with_options(options);
        let result = prop
            .propagate_to_with_additional_forces(1.0e-300, &empirical, &ctx)
            .unwrap_or_else(|error| panic!("{method:?}, min_step {min_step:e}: {error:?}"));
        let eph = prop
            .ephemeris_with_additional_forces(&[1.0e-300], &empirical, &ctx)
            .expect("ephemeris");
        assert_eq!(state_bits(&eph[0]), state_bits(&result.final_state));
        result
    };
    let position = [0x2b2b_ff2e_e48e_0530, 0, 0];
    let velocity_yz = [0x2b2b_ff2e_e48e_0530, 0];

    // DP54 integrates 1e300 km/s² over its 1e-300 s elapsed TT.
    let dp54 = run(Some(IntegrationMethod::DormandPrince54), 1.0e-305);
    assert_eq!(dp54.final_state.velocity_km_s.x, 1.0);

    // Regression locks: no reference evaluates a first guess below the
    // binary64 range. Dormand–Prince 8(5,3) integrates over the elapsed TT
    // 1e-300 (1 - 3.3e-10) s, and a positive minimum step is unchanged.
    for (min_step, vx, accepted) in [
        (1.0e-305, 0x3fef_ffff_ffd2_3b64_u64, 6),
        (0.0, 0x3fef_ffff_ffd2_3b65, 25),
    ] {
        for method in [
            Some(IntegrationMethod::Automatic),
            Some(IntegrationMethod::DormandPrince853),
        ] {
            let result = run(method, min_step);
            let bits = state_bits(&result.final_state);
            assert_eq!(bits[..3], position);
            assert_eq!(bits[3], vx, "{method:?}, min_step {min_step:e}");
            assert_eq!(bits[4..], velocity_yz);
            assert_eq!(result.stats.accepted_steps, accepted);
            assert_eq!(result.stats.rejected_steps, 0);
        }
    }
}

/// Default covariance transport from r0 = (x, 0, 0) km and v0 = (0, 1, 0)
/// km/s with P0 = I under two-body gravity `mu`, in steps of `step`,
/// checked at each epoch against the transition matrix of an arc too short
/// for the position to move.
///
/// Over these arcs the position moves by less than 1e-150 of x and
/// J t² < 1e-150, where J = mu diag(2, -1, -1) / x³ is the gravity gradient,
/// so to that order Phi_rr = I, Phi_rv = t I, Phi_vr = J t and Phi_vv = I at
/// elapsed TT t. Then P03 = 2 mu t / x³ + t, P33 = (2 mu t / x³)² + 1 and
/// P44 = (mu t / x³)² + 1, where t <= 1e-305 s.
///
/// The transition matrix comes from central differences of trajectories
/// started delta = 1e-6 x apart in each position component (x < 1 km). A
/// velocity-position entry phi, of a velocity component below v, then errs
/// by at most these fractions of itself:
/// - 1e-9: TDB - TT changes by less than 1e-9 s/s, so elapsed TT is within
///   1e-9 of the TDB span;
/// - 3 q², q = delta / x: the central difference of the inverse-square law
///   at step q x is within 3 q² of its derivative;
/// - u / q: each perturbed start carries one rounding of u x;
/// - 64 n u v / (delta |phi|): every trajectory leaves SI range and runs on
///   DP54, whose n steps each sum seven stage accelerations, with weights of
///   total magnitude 1.65, each within 16 roundings of the start's
///   acceleration, and add the sum to the velocity, so each leg's velocity
///   is within 64 n u v of the exact one-step values and the difference of
///   two legs over 2 delta within 64 n u v / delta;
/// - 8 u for forming the expected values.
///
/// P03 = Phi00 Phi30 + t Phi33 adds Phi00's error, at most u / q, and P33
/// and P44 square the entry, so they are checked at 2 and 3 times the bound.
fn assert_short_arc_covariance(
    force: ForceModelKind,
    mu: f64,
    x: f64,
    epochs: &[f64],
    steps: f64,
    step: f64,
) {
    let u = f64::EPSILON / 2.0;
    let delta = 1.0e-6 * x;
    let q = delta / x;
    let bound = |phi: f64, v: f64| {
        1.0e-9 + 3.0 * q * q + u / q + 64.0 * steps * u * v / (delta * phi.abs()) + 8.0 * u
    };
    let propagator = |method| {
        let mut options = with_steps(step);
        options.method = method;
        StatePropagator::new(
            0.0,
            [x, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            force,
            IntegratorKind::Dp54,
        )
        .with_options(options)
    };
    let identity = Covariance6::from_diagonal([1.0; 6]).expect("identity covariance");
    let labeled = LabeledCovariance6 {
        covariance: identity,
        frame: CovarianceFrame::Inertial,
    };
    let options = CovariancePropagationOptions::default();
    let default = propagator(Some(IntegrationMethod::Automatic));
    let nodes = default
        .propagate_covariance(labeled, epochs, &options)
        .unwrap_or_else(|error| panic!("mu {mu:e}, x {x:e}: {error:?}"));
    let states = default.ephemeris(epochs).expect("ephemeris");
    let explicit = propagator(Some(IntegrationMethod::DormandPrince853))
        .propagate_covariance(labeled, epochs, &options)
        .expect("explicit Dormand–Prince 8(5,3) covariance");
    for (index, &span) in epochs.iter().enumerate() {
        let node = nodes.nodes()[index];
        assert_eq!(state_bits(&node.state), state_bits(&states[index]));
        let p = node.covariance.into_matrix();
        assert_eq!(
            matrix_bits(explicit.nodes()[index].covariance.into_matrix()),
            matrix_bits(p)
        );
        let phi_x = 2.0 * mu * span / x / x / x;
        let phi_y = -mu * span / x / x / x;
        let bound_x = bound(phi_x, 1.01 * mu * span.abs() / x / x);
        let bound_y = bound(phi_y, 1.01);
        for (value, expected, limit) in [
            (p[0][3], phi_x, 2.0 * bound_x),
            (p[3][3], phi_x * phi_x + 1.0, 3.0 * bound_x),
            (p[4][4], phi_y * phi_y + 1.0, 3.0 * bound_y),
        ] {
            let error = ((value - expected) / expected).abs();
            assert!(
                error <= limit,
                "mu {mu:e}, x {x:e}, t {span:e}: {value:e} against {expected:e}, \
                 relative {error:e} above {limit:e}"
            );
        }
        if epochs.len() == 1 {
            let (state, covariance) = default
                .propagate_state_with_covariance(identity, span)
                .expect("state with covariance");
            assert_eq!(state_bits(&state), state_bits(&node.state));
            assert_eq!(matrix_bits(covariance.into_matrix()), matrix_bits(p));
        }
    }
}

#[test]
fn default_covariance_transport_survives_overflowing_variational_partials() {
    // mu = 1.2e305 km³/s² at 0.1 km: the acceleration 1.2e307 km/s² is
    // finite, the partial 2 mu / x³ = 2.4e308 s⁻² is not, and over 1e-306 s
    // Phi_vr,xx = 240 s⁻¹, so P03 = 240, P33 = 57601 and P44 = 14401.
    let heavy = ForceModelKind::TwoBody { mu_km3_s2: 1.2e305 };
    assert_short_arc_covariance(heavy, 1.2e305, 0.1, &[1.0e-306], 2.0, 1.0e-306);
    // Over 1e-305 s in ten steps P33 = 2400² + 1 = 5760001.
    assert_short_arc_covariance(heavy, 1.2e305, 0.1, &[1.0e-305], 12.0, 1.0e-306);
    // Two nodes on one arc, and a backward arc.
    assert_short_arc_covariance(heavy, 1.2e305, 0.1, &[5.0e-307, 1.0e-306], 3.0, 1.0e-306);
    assert_short_arc_covariance(heavy, 1.2e305, 0.1, &[-1.0e-306], 2.0, 1.0e-306);
    // Earth's gravity at 1e-150 km: the partial 2 mu / x³ = 8e455 s⁻² is
    // beyond the binary64 range and Phi_vr,xx = 7.97e149 s⁻¹ over 1e-306 s.
    // Differences of 1e-6 km, larger than the position, would give
    // -mu t / (1e-6 km)³ = -3.986e-283 s⁻¹ instead.
    assert_short_arc_covariance(
        ForceModelKind::two_body(),
        MU_EARTH,
        1.0e-150,
        &[1.0e-306],
        2.0,
        1.0e-306,
    );

    // Nonzero process noise across two nodes still recovers the finite
    // transition matrix through segment-relative solves. Over dt = 5e-307 s
    // with q = 1e-12 km²/s³, the process-noise terms q dt <= 5e-319 km²/s²
    // are below 1e-320 of P33 = 57601, so the two-node bound from above
    // applies to P33 (3 * bound_x <= 5e-8).
    let identity = Covariance6::from_diagonal([1.0; 6]).expect("identity covariance");
    let labeled = LabeledCovariance6 {
        covariance: identity,
        frame: CovarianceFrame::Inertial,
    };
    let mut noisy = CovariancePropagationOptions::default();
    noisy.process_noise = ProcessNoise::RtnAccelerationPsd {
        q_radial_km2_s3: 1.0e-12,
        q_transverse_km2_s3: 1.0e-12,
        q_normal_km2_s3: 1.0e-12,
    };
    let noisy_nodes = StatePropagator::new(
        0.0,
        [0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        heavy,
        IntegratorKind::Dp54,
    )
    .with_options(with_steps(1.0e-306))
    .propagate_covariance(labeled, &[5.0e-307, 1.0e-306], &noisy)
    .expect("noisy central-difference covariance");
    let p_noisy = noisy_nodes.nodes()[1].covariance.into_matrix();
    let noisy_bound = 3.0
        * (1.0e-9
            + 3.0e-12
            + (f64::EPSILON / 2.0) / 1.0e-6
            + 64.0 * 4.0 * (f64::EPSILON / 2.0) * 12.12 / (1.0e-7 * 240.0)
            + 4.0 * f64::EPSILON);
    assert!((p_noisy[3][3] - 57_601.0).abs() <= noisy_bound * 57_601.0);

    // Where the transition matrix itself overflows binary64 (Phi_vr,xx ≈
    // 8e315 over 1e-140 s at 1e-150 km) while the trajectory remains finite,
    // covariance transport still returns NumericalFailure.
    let overflowing_stm = StatePropagator::new(
        0.0,
        [1.0e-150, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        ForceModelKind::two_body(),
        IntegratorKind::Dp54,
    )
    .with_options(with_steps(1.0e-140))
    .propagate_covariance(
        labeled,
        &[1.0e-140],
        &CovariancePropagationOptions::default(),
    );
    assert!(matches!(
        overflowing_stm,
        Err(PropagationError::NumericalFailure(_))
    ));
}

struct ConstantLargeRate;

impl DynamicsModel for ConstantLargeRate {
    fn derivative(
        &self,
        state: &CartesianState,
        _: &PropagationContext,
    ) -> Result<StateDerivative, PropagationError> {
        if !state
            .position_km
            .iter()
            .chain(state.velocity_km_s.iter())
            .all(|x| x.is_finite())
        {
            return Err(PropagationError::InvalidInput("non-finite trial".into()));
        }
        Ok(StateDerivative {
            dpos_km_s: Vector3::new(1e308, 0.0, 0.0),
            dvel_km_s2: Vector3::zeros(),
        })
    }
}

#[test]
fn rk4_constant_rate_at_range_limit() {
    let mut options = IntegratorOptions::default();
    options.initial_step = f64::MAX;
    options.max_steps = 1;
    let result = sidereon_core::astro::integrators::RK4
        .propagate(
            CartesianState::new(0.0, [0.0; 3], [1.0, 0.0, 0.0]),
            f64::MAX,
            &ConstantVelocityDynamics,
            &PropagationContext::default(),
            &options,
        )
        .unwrap();
    assert_eq!(
        result.final_state.position_km.x.to_bits(),
        f64::MAX.to_bits()
    );
    assert_eq!(result.stats.accepted_steps, 1);
}

#[test]
fn dp54_constant_rate_at_range_limit() {
    let rate = f64::from_bits(f64::MAX.to_bits() - 12);
    let mut options = IntegratorOptions::default();
    options.initial_step = 1.0;
    options.max_step = 1.0;
    options.max_steps = 1;
    let result = DP54
        .propagate(
            CartesianState::new(0.0, [0.0; 3], [rate, 0.0, 0.0]),
            1.0,
            &ConstantVelocityDynamics,
            &PropagationContext::default(),
            &options,
        )
        .unwrap();
    // mpmath 1.4.1 on the represented b5 weights gives MAX - 12.125 ULP
    // to within 0.001 ULP. The nearest binary64 is the constant rate.
    assert_eq!(result.final_state.position_km.x.to_bits(), rate.to_bits());
    assert_eq!(result.stats.accepted_steps, 1);
}

#[test]
fn dp54_retains_subnormal_weighted_rates_on_a_long_step() {
    let h = libm::scalbn(1.0, 1023);
    let mut options = IntegratorOptions::default();
    options.initial_step = h;
    options.max_step = h;
    options.max_steps = 1;
    let result = DP54
        .propagate(
            CartesianState::new(0.0, [0.0; 3], [f64::from_bits(3), 0.0, 0.0]),
            h,
            &ConstantVelocityDynamics,
            &PropagationContext::default(),
            &options,
        )
        .unwrap();
    // The exact displacement is 2^1023 * 3 * 2^-1074 = 3 * 2^-51.
    // The represented endpoint weights sum within half an epsilon of 1.
    assert_eq!(
        result.final_state.position_km.x.to_bits(),
        (3.0 * libm::scalbn(1.0, -51)).to_bits()
    );
}

#[test]
fn dp54_rejects_a_trial_with_underflowing_squared_error() {
    struct TinyAcceleration;
    impl DynamicsModel for TinyAcceleration {
        fn derivative(
            &self,
            state: &CartesianState,
            _: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            #[allow(clippy::disallowed_methods)] // literal exponent
            let dvel = Vector3::new(1e-200 * state.epoch_tdb_seconds.powi(6), 0.0, 0.0);
            Ok(StateDerivative {
                dpos_km_s: state.velocity_km_s,
                dvel_km_s2: dvel,
            })
        }
    }

    let mut options = IntegratorOptions::default();
    options.initial_step = 1.0;
    options.abs_tol = 1e-212;
    options.rel_tol = 1e-12;
    let result = DP54
        .propagate(
            CartesianState::new(0.0, [0.0; 3], [0.0; 3]),
            1.0,
            &TinyAcceleration,
            &PropagationContext::default(),
            &options,
        )
        .unwrap();
    assert!(result.stats.rejected_steps > 0);
    // x(1) = 1e-200 / 56. The supplied local error budget is about
    // 1e-212 per component. Allow that budget per accepted step.
    let bound = 2e-212 * f64::from(result.stats.accepted_steps);
    assert!((result.final_state.position_km.x - 1e-200 / 56.0).abs() <= bound);
}

#[test]
fn dp54_retries_a_trial_with_unrepresentable_stage() {
    check_bounded_trajectory(&DP54, IntegrationMethod::DormandPrince54);
}

#[test]
fn rk4_retries_a_trial_with_unrepresentable_stage() {
    check_bounded_trajectory(
        &sidereon_core::astro::integrators::RK4,
        IntegrationMethod::RungeKutta4,
    );
}

fn check_bounded_trajectory(integrator: &dyn Integrator, method: IntegrationMethod) {
    struct TimeDependentAcceleration;
    impl DynamicsModel for TimeDependentAcceleration {
        fn derivative(
            &self,
            state: &CartesianState,
            _: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            assert!(state.position_km.x.is_finite());
            #[allow(clippy::disallowed_methods)] // literal exponent
            let dvel = Vector3::new(
                -9.6e306 * (1.0 - 2.0 * state.epoch_tdb_seconds).powi(2),
                0.0,
                0.0,
            );
            Ok(StateDerivative {
                dpos_km_s: state.velocity_km_s,
                dvel_km_s2: dvel,
            })
        }
    }
    impl ForceModel for TimeDependentAcceleration {
        fn acceleration(
            &self,
            state: &CartesianState,
            ctx: &PropagationContext,
        ) -> Result<Vector3<f64>, PropagationError> {
            Ok(self.derivative(state, ctx)?.dvel_km_s2)
        }

        fn acceleration_partials(
            &self,
            _: &[f64],
            _: &CartesianState,
            _: &PropagationContext,
        ) -> Result<AccelerationPartials, PropagationError> {
            Ok(AccelerationPartials::zeros())
        }
    }

    let initial = CartesianState::new(0.0, [1.795e308, 0.0, 0.0], [1.6e306, 0.0, 0.0]);
    let mut options = IntegratorOptions::default();
    options.initial_step = 1.0;
    let result = integrator
        .propagate(
            initial,
            1.0,
            &TimeDependentAcceleration,
            &PropagationContext::default(),
            &options,
        )
        .unwrap();
    // The exact displacement is v0 - 9.6e306 / 6 (within one ULP
    // of zero at the initial position). The peak is at t = 1/2.
    assert!(result.stats.rejected_steps > 0);
    assert!(
        result
            .final_state
            .position_km
            .x
            .to_bits()
            .abs_diff(initial.position_km.x.to_bits())
            <= u64::from(result.stats.accepted_steps) * 2
    );
    options.method = Some(method);
    let epoch = VariationalEpoch::from_tdb_seconds(0.0, 1.0);
    let samples = propagate_variational(
        initial,
        &[epoch],
        &VariationalEquations {
            force: &TimeDependentAcceleration,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Dp54,
        &options,
        &PropagationContext::default(),
    )
    .unwrap();
    // The arc uses elapsed TT, with the acceleration evaluated at TDB.
    // Their elapsed times differ here by < 1 ns, giving < 4e298 km
    // position error from the derivative bound of 4 * 9.6e306 km/s³.
    assert!((samples[0].state.position_km.x - initial.position_km.x).abs() <= 4e298);
}

#[test]
fn dp853_constant_rate_at_range_limit() {
    use sidereon_core::astro::integrators::DormandPrince853;
    let rate = f64::from_bits(f64::MAX.to_bits() - 12);
    let result = DormandPrince853::new(1.0, 1.0, 1)
        .integrate(0.0, &[0.0], &[1.0], &[1.0], &[1e-12], |_, _, rates| {
            rates[0] = rate;
            Ok(())
        })
        .unwrap();
    // mpmath 1.4.1 on the represented B weights gives MAX - 11.375 ULP
    // to within 0.001 ULP, hence one ULP above the rate.
    assert_eq!(result[0][0].to_bits(), rate.to_bits() + 1);
}

#[test]
fn rk4_preserves_subnormal_step_displacement() {
    use sidereon_core::astro::integrators::RK4;

    for h in [f64::from_bits(2), -f64::from_bits(2)] {
        let result = RK4
            .propagate(
                CartesianState::new(0.0, [0.0; 3], [1e308, 0.0, 0.0]),
                h,
                &ConstantLargeRate,
                &PropagationContext::default(),
                &IntegratorOptions::default(),
            )
            .unwrap();
        // Scaling by 2^-1073 is exact, although h / 6 vanishes in binary64.
        assert_eq!(
            result.final_state.position_km.x.to_bits(),
            (1e308 * h).to_bits()
        );
    }
}

#[test]
fn rk4_recovers_large_weighted_stage_sum() {
    check_large_weighted_stage_sum(&sidereon_core::astro::integrators::RK4);
}

#[test]
fn dp54_recovers_large_weighted_stage_sum() {
    check_large_weighted_stage_sum(&DP54);
}

fn check_large_weighted_stage_sum(method: &dyn Integrator) {
    let mut options = IntegratorOptions::default();
    options.initial_step = 0.01;
    options.max_steps = 1;
    let result = method
        .propagate(
            CartesianState::new(0.0, [0.0; 3], [0.0; 3]),
            0.01,
            &ConstantLargeRate,
            &PropagationContext::default(),
            &options,
        )
        .unwrap();
    // Constant rate gives r(t) = t * rate. The absolute weights sum to
    // less than 3 in DP54 and exactly 6 in RK4 before division by 6.
    // At most 16 binary64 operations contribute to either increment.
    assert!((result.final_state.position_km.x / 1e306 - 1.0).abs() <= 48.0 * f64::EPSILON);
    assert_eq!(result.stats.accepted_steps, 1);
}

#[test]
fn dp54_retries_oversized_error_ratio() {
    struct Threshold;
    impl DynamicsModel for Threshold {
        fn derivative(
            &self,
            state: &CartesianState,
            _: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            let ay = if state.position_km.x > 0.03345 {
                1e308
            } else {
                0.0
            };
            #[allow(clippy::disallowed_methods)] // literal exponent
            let dvel = Vector3::new(state.epoch_tdb_seconds.powi(4), ay, 0.0);
            Ok(StateDerivative {
                dpos_km_s: state.velocity_km_s,
                dvel_km_s2: dvel,
            })
        }
    }

    // The exact x = t^6/30 stays below the threshold. Only stage seven
    // of the full trial crosses it. The minimum controller factor is 0.33.
    let solve = |initial_step| {
        let mut options = IntegratorOptions::default();
        options.initial_step = initial_step;
        DP54.propagate(
            CartesianState::new(0.0, [0.0; 3], [0.0; 3]),
            1.0,
            &Threshold,
            &PropagationContext::default(),
            &options,
        )
        .unwrap()
    };
    let smaller = solve(0.33);
    let retry = solve(1.0);
    assert_eq!(retry.stats.rejected_steps, smaller.stats.rejected_steps + 1);
    assert_eq!(retry.stats.accepted_steps, smaller.stats.accepted_steps);
    assert_eq!(retry.final_state.position_km.y.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        retry.final_state.velocity_km_s.y.to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        retry.final_state.position_array().map(f64::to_bits),
        smaller.final_state.position_array().map(f64::to_bits)
    );
    assert_eq!(
        retry.final_state.velocity_array().map(f64::to_bits),
        smaller.final_state.velocity_array().map(f64::to_bits)
    );
}

#[test]
fn dp54_refuses_nan_in_fsal_with_or_without_dense_output() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SeventhEvaluation(AtomicUsize);
    impl DynamicsModel for SeventhEvaluation {
        fn derivative(
            &self,
            _: &CartesianState,
            _: &PropagationContext,
        ) -> Result<StateDerivative, PropagationError> {
            let call = self.0.fetch_add(1, Ordering::Relaxed) + 1;
            Ok(StateDerivative {
                dpos_km_s: Vector3::zeros(),
                dvel_km_s2: Vector3::new(if call == 7 { f64::NAN } else { 0.0 }, 0.0, 0.0),
            })
        }
    }

    for dense_output in [false, true] {
        let dynamics = SeventhEvaluation(AtomicUsize::new(0));
        let mut options = IntegratorOptions::default();
        options.initial_step = 1.0;
        options.max_step = 1.0;
        options.max_steps = 1;
        options.dense_output = dense_output;
        let result = DP54.propagate(
            CartesianState::new(0.0, [0.0; 3], [0.0; 3]),
            1.0,
            &dynamics,
            &PropagationContext::default(),
            &options,
        );
        assert!(matches!(result, Err(PropagationError::NumericalFailure(_))));
        assert_eq!(dynamics.0.load(Ordering::Relaxed), 7);
    }
}

#[test]
fn dp853_retries_overflowing_probe_rate() {
    use sidereon_core::astro::integrators::DormandPrince853;
    for end in [1e-9_f64, -1e-9] {
        let mut probes = Vec::new();
        let samples = DormandPrince853::new(0.0, 1.0, 1)
            .integrate(
                0.0,
                &[1.0, 0.0],
                &[end],
                &[1.0],
                &[0.0],
                |time, _, rates| {
                    probes.push(time);
                    rates.copy_from_slice(&[0.0, 1e308 * (time * 1e8)]);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(probes[1].to_bits(), (end.signum() * 1e-6).to_bits());
        assert_eq!(probes[2].to_bits(), end.to_bits());
        // Integral of 10^316 t is 5e297. The absolute weighted sum is
        // below 13 times the largest rate. Allow 32 operations per term,
        // relative to twice the mean rate.
        assert!((samples[0][1] / 5e297 - 1.0).abs() <= 2.0 * 13.0 * 32.0 * f64::EPSILON);
        let invalid = DormandPrince853::new(0.0, 1.0, 1).integrate(
            0.0,
            &[1.0, 0.0],
            &[end],
            &[1.0],
            &[0.0],
            |time, _, rates| {
                rates.copy_from_slice(&[0.0, if time == 0.0 { 0.0 } else { f64::INFINITY }]);
                Ok(())
            },
        );
        assert!(matches!(
            invalid,
            Err(PropagationError::NumericalFailure(_))
        ));
    }
}

#[test]
fn dp853_retries_out_of_range_euler_probe() {
    use sidereon_core::astro::integrators::DormandPrince853;

    for end in [1e-9_f64, -1e-9] {
        let mut probes = Vec::new();
        let result = DormandPrince853::new(0.0, 1.0, 1)
            .integrate(
                0.0,
                &[1.0, 1.797_693_13e308],
                &[end],
                &[1.0],
                &[0.0],
                |time, _, rates| {
                    probes.push(time);
                    rates.copy_from_slice(&[0.0, 1e306 * end.signum()]);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(probes[1].to_bits(), end.to_bits());
        assert_eq!(result[0][0].to_bits(), 1.0_f64.to_bits());
        // Constant-rate solution at the exact binary64 inputs, mpmath 1.4.1.
        assert_eq!(result[0][1].to_bits(), 0x7fef_ffff_fe8d_06af);
    }
}

#[test]
fn dp853_recovers_large_weighted_stage_sum() {
    use sidereon_core::astro::integrators::DormandPrince853;

    let result = DormandPrince853::new(0.01, 0.01, 1)
        .integrate(
            0.0,
            &[0.0],
            &[0.01],
            &[1e294],
            &[1e-12],
            |_, state, rates| {
                if !state[0].is_finite() {
                    return Err(PropagationError::InvalidInput("non-finite trial".into()));
                }
                rates[0] = 1e308;
                Ok(())
            },
        )
        .unwrap();
    // The absolute endpoint weights sum to less than 13. Their products and
    // sequential sum take fewer than 24 binary64 operations.
    assert!((result[0][0] / 1e306 - 1.0).abs() <= 312.0 * f64::EPSILON);
}

#[test]
fn dp853_dense_keeps_constant_state_on_a_huge_step() {
    use sidereon_core::astro::integrators::DormandPrince853;

    let result = DormandPrince853::new(1e308, 1e308, 1)
        .integrate(
            0.0,
            &[1.0],
            &[5e307, 1e308],
            &[1.0],
            &[0.0],
            |_, _, rates| {
                rates[0] = 0.0;
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(
        [result[0][0], result[1][0]].map(f64::to_bits),
        [1.0; 2].map(f64::to_bits)
    );
}

#[test]
fn dp853_dense_recovers_nonzero_rates_and_checks_secondary_samples() {
    use sidereon_core::astro::integrators::DormandPrince853;

    let solve = |last_rate| {
        DormandPrince853::new(1e308, 1e308, 1).integrate(
            0.0,
            &[1.0, 0.0],
            &[5e307, 1e308],
            &[1.0],
            &[0.0],
            |time, _, rates| {
                // Only the final interpolation stage is at 7/9 of the step.
                rates[0] = 0.0;
                rates[1] = if (7.7e307..7.8e307).contains(&time) {
                    last_rate
                } else {
                    1.0
                };
                Ok(())
            },
        )
    };
    let samples = solve(1.0).unwrap();
    // At 1/2, mpmath 1.4.1 gives sum D[j,i]/2^(j+1) = 0.49999999999999906
    // with absolute sum < 78. The factors are exact binary shifts, then
    // each term passes through at most 24 products and additions.
    assert!((samples[0][1] / 1e308 - 0.499_999_999_999_999_06).abs() <= 78.0 * 24.0 * f64::EPSILON);
    // The last stage has zero endpoint weight but midpoint weight
    // -0.14033733703752249 times h. This changes the sample by more than
    // 17 h, leaving both endpoints finite.
    assert!(matches!(
        solve(128.0),
        Err(PropagationError::NumericalFailure(_))
    ));
}

#[test]
fn dp853_dense_classifies_secondary_samples_at_overflow_midpoint() {
    use sidereon_core::astro::integrators::DormandPrince853;

    let solve = |h, last_rate| {
        DormandPrince853::new(h, h, 1).integrate(
            0.0,
            &[1.0, 0.0],
            &[h / 2.0, h],
            &[1.0],
            &[0.0],
            |t, _, rates| {
                rates[0] = 0.0;
                rates[1] = if (0.77..0.78).contains(&(t / h)) {
                    last_rate
                } else {
                    0.0
                };
                Ok(())
            },
        )
    };
    // The only nonzero rate has midpoint weight -316011589394177 h / 2^51.
    // Multiplying the exact inputs gives MAX - 1.621 ULP and MAX + 1.391 ULP.
    let samples = solve(1e308, -12.809_799_393_454_785).unwrap();
    assert_eq!(samples[0][1].to_bits(), f64::MAX.to_bits() - 2);
    assert_eq!(samples[1][1].to_bits(), 0.0_f64.to_bits());
    assert!(matches!(
        solve(1.7e308, -7.535_176_113_796_935),
        Err(PropagationError::NumericalFailure(_))
    ));
}

struct CoupledVelocityForce {
    coupling: f64,
    parameter_rate: f64,
}

impl ForceModel for CoupledVelocityForce {
    fn acceleration(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        self.acceleration_with_parameters(&[0.0], state, ctx)
    }

    fn parameter_count(&self) -> usize {
        1
    }

    fn acceleration_with_parameters(
        &self,
        parameters: &[f64],
        state: &CartesianState,
        _: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        let v = state.velocity_km_s;
        let a = self.coupling * (v.x - v.y) + self.parameter_rate * parameters[0];
        Ok(Vector3::new(a, a, 0.0))
    }

    fn acceleration_partials(
        &self,
        _: &[f64],
        _: &CartesianState,
        _: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        let mut partials = AccelerationPartials::zeros();
        for row in 0..2 {
            partials.wrt_velocity[(row, 0)] = self.coupling;
            partials.wrt_velocity[(row, 1)] = -self.coupling;
        }
        Ok(partials)
    }

    fn parameter_partials(
        &self,
        _: &[f64],
        _: &CartesianState,
        _: &PropagationContext,
    ) -> Result<Vec<Vector3<f64>>, PropagationError> {
        Ok(vec![Vector3::new(
            self.parameter_rate,
            self.parameter_rate,
            0.0,
        )])
    }
}

#[test]
fn rk4_cancels_variational_products() {
    check_coupled_sensitivities(IntegrationMethod::RungeKutta4);
}

#[test]
fn dp54_cancels_variational_products() {
    check_coupled_sensitivities(IntegrationMethod::DormandPrince54);
}

#[test]
fn automatic_cancels_variational_products() {
    let epoch = VariationalEpoch::from_tdb_seconds(0.0, 0.01);
    let force = CoupledVelocityForce {
        coupling: 1e7,
        parameter_rate: 1e304,
    };
    let states = propagate_variational(
        CartesianState::new(0.0, [7000.0, 0.0, 0.0], [1.0, 1.0, 0.0]),
        &[epoch],
        &VariationalEquations {
            force: &force,
            parameters: &[0.0],
            sensitivity_parameters: &[0],
        },
        IntegratorKind::Dp54,
        &IntegratorOptions::default(),
        &PropagationContext::default(),
    )
    .unwrap();
    // The equal sensitivities cancel the two velocity terms exactly.
    // DP853's absolute endpoint weights sum to < 13, and fewer than
    // 24 operations per sum across at most two steps give < 624 eps.
    let expected = force.parameter_rate * epoch.elapsed_tt_s;
    for row in [3, 4] {
        assert!((states[0].sensitivity[(row, 0)] / expected - 1.0).abs() <= 624.0 * f64::EPSILON);
    }
}

fn check_coupled_sensitivities(method: IntegrationMethod) {
    let epoch = VariationalEpoch::from_tdb_seconds(0.0, 0.01);
    let dt = epoch.elapsed_tt_s;
    let mut options = IntegratorOptions::default();
    options.method = Some(method);
    options.initial_step = 0.02;
    options.max_steps = 1;
    let states = propagate_variational(
        CartesianState::new(0.0, [0.0; 3], [0.0; 3]),
        &[epoch],
        &VariationalEquations {
            force: &CoupledVelocityForce {
                coupling: 1000.0,
                parameter_rate: 1e308,
            },
            parameters: &[0.0],
            sensitivity_parameters: &[0],
        },
        IntegratorKind::Dp54,
        &options,
        &PropagationContext::default(),
    )
    .unwrap();
    // Equal rows imply dvx/dp = dvy/dp = 1e308 t. With absolute
    // endpoint weights below 3 after scaling and at most 16 operations
    // per sum, 48 eps covers the constant derivative.
    for row in [3, 4] {
        assert!(
            (states[0].sensitivity[(row, 0)] / (1e308 * dt) - 1.0).abs() <= 48.0 * f64::EPSILON
        );
    }
}

struct ZeroForceWithLargePartial;

impl ForceModel for ZeroForceWithLargePartial {
    fn acceleration(
        &self,
        _: &CartesianState,
        _: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        Ok(Vector3::zeros())
    }

    fn parameter_count(&self) -> usize {
        1
    }

    fn acceleration_with_parameters(
        &self,
        _: &[f64],
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        assert!(state
            .position_km
            .iter()
            .chain(state.velocity_km_s.iter())
            .all(|x| x.is_finite()));
        self.acceleration(state, ctx)
    }

    fn acceleration_partials(
        &self,
        _: &[f64],
        _: &CartesianState,
        _: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        Ok(AccelerationPartials::zeros())
    }

    fn parameter_partials(
        &self,
        _: &[f64],
        _: &CartesianState,
        _: &PropagationContext,
    ) -> Result<Vec<Vector3<f64>>, PropagationError> {
        Ok(vec![Vector3::new(1e308, 0.0, 0.0)])
    }
}

#[test]
fn variational_rk4_recovers_large_displacement() {
    check_large_variational(IntegrationMethod::RungeKutta4, 1e308, &[]);
}

#[test]
fn variational_dp54_recovers_large_displacement() {
    check_large_variational(IntegrationMethod::DormandPrince54, 1e308, &[]);
}

#[test]
fn variational_rk4_recovers_large_parameter_column() {
    check_large_variational(IntegrationMethod::RungeKutta4, 0.0, &[0]);
}

#[test]
fn variational_dp54_recovers_large_parameter_column() {
    check_large_variational(IntegrationMethod::DormandPrince54, 0.0, &[0]);
}

fn check_large_variational(method: IntegrationMethod, speed: f64, columns: &[usize]) {
    let initial = CartesianState::new(0.0, [0.0; 3], [speed, 0.0, 0.0]);
    let epoch = VariationalEpoch::from_tdb_seconds(0.0, 0.01);
    let dt = epoch.elapsed_tt_s;
    let mut options = IntegratorOptions::default();
    options.method = Some(method);
    options.initial_step = 0.02;
    options.max_steps = 1;
    let result = propagate_variational(
        initial,
        &[epoch],
        &VariationalEquations {
            force: &ZeroForceWithLargePartial,
            parameters: &[0.0],
            sensitivity_parameters: columns,
        },
        IntegratorKind::Dp54,
        &options,
        &PropagationContext::default(),
    )
    .unwrap();
    // Constant translation and uniform acceleration give the exact linear
    // and quadratic solutions. Allow 64 eps for the two weighted sums and
    // each multiplication by the represented step.
    let close = |actual: f64, expected: f64| {
        assert!((actual - expected).abs() <= 64.0 * f64::EPSILON * expected.abs());
    };
    let state = &result[0];
    close(state.state.position_km.x, speed * dt);
    assert_eq!(state.state.velocity_km_s.x.to_bits(), speed.to_bits());
    if !columns.is_empty() {
        close(state.sensitivity[(0, 0)], (1e308 * dt) * (dt / 2.0));
        close(state.sensitivity[(3, 0)], 1e308 * dt);
    }
}

#[test]
fn short_radius_stm_avoids_the_origin_and_matches_kepler_derivatives() {
    check_short_radius_stm(0.0);
}

#[test]
fn near_axis_stm_avoids_the_origin() {
    // The relative transverse offset is 1e-194, below the derivative bound.
    check_short_radius_stm(1e-200);
}

fn check_short_radius_stm(y: f64) {
    let initial = CartesianState::new(0.0, [1e-6, y, 0.0], [0.0, 1e-6, 0.0]);
    let force = TwoBodyGravity { mu: 1e-18 };
    let mut propagator = StatePropagator::new(
        initial.epoch_tdb_seconds,
        initial.position_array(),
        initial.velocity_array(),
        ForceModelKind::TwoBody {
            mu_km3_s2: force.mu,
        },
        IntegratorKind::Dp54,
    );
    let default = propagator.state_transition_matrix_for_span(0.01).unwrap();
    propagator.options.method = Some(IntegrationMethod::RungeKutta4);
    propagator.options.initial_step = 0.0001;
    let rk4 = propagator.state_transition_matrix_for_span(0.01).unwrap();
    let epoch = VariationalEpoch::from_tdb_seconds(0.0, 0.01);
    let explicit = propagate_variational(
        initial,
        &[epoch],
        &VariationalEquations {
            force: &force,
            parameters: &[],
            sensitivity_parameters: &[],
        },
        IntegratorKind::Rk4,
        &propagator.options,
        &PropagationContext::default(),
    )
    .unwrap();
    // mpmath 1.4.1 Jacobian of the Kepler f,g solution at 0.01 s for
    // the represented inputs. TDB differs from elapsed TT by < 4e-12 s.
    // For the position columns, delta/r = 1e-6: central truncation in
    // acceleration is at most 5(delta/r)^2 in radius units. Allow two
    // eps per accumulated state per step, amplified by r/delta over
    // 100 RK4 steps (4.45e-8), plus 5e-9 for integration and time error.
    let expected = [
        [1.000_099_999_166_644_4, 4.999_875_001_249_995e-7, 0.0],
        [5.000_024_999_107_15e-7, 0.999_950_002_916_623_6, 0.0],
        [0.0, 0.0, 0.999_950_000_416_665_3],
        [0.019_999_666_653_333_55, 0.000_149_993_750_087_499_4, 0.0],
        [0.000_150_001_249_937_500_6, -0.009_998_833_359_166_417, 0.0],
        [0.0, 0.0, -0.009_999_833_334_166_666],
    ];
    for (row, values) in expected.iter().enumerate() {
        for (column, &value) in values.iter().enumerate() {
            for matrix in [&default, &rk4] {
                assert!((matrix[row][column] - value).abs() < 5e-8);
            }
            assert!((explicit[0].state_transition[(row, column)] - value).abs() < 2e-11);
        }
    }
}
