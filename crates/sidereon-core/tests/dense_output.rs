use nalgebra::Vector3;
use sidereon_core::astro::forces::TwoBodyGravity;
use sidereon_core::astro::integrators::{Integrator, DP54};
use sidereon_core::astro::propagator::dense_output::{DenseOutput, DenseOutputError};
use sidereon_core::astro::propagator::{
    api::IntegratorOptions, OrbitalDynamics, PropagationContext,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::constants::SECONDS_PER_HOUR;

#[test]
fn test_dense_output_endpoint_exactness() {
    let mu: f64 = 398600.4418;
    let r_mag: f64 = 7000.0;
    let v_mag: f64 = (mu / r_mag).sqrt();

    let initial_state = CartesianState {
        epoch_tdb_seconds: 0.0,
        position_km: Vector3::new(r_mag, 0.0, 0.0),
        velocity_km_s: Vector3::new(0.0, v_mag, 0.0),
    };

    let force = TwoBodyGravity::default();
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let integrator = DP54;
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1e-12;
    opts.rel_tol = 1e-12;
    opts.dense_output = true;

    let result = integrator
        .propagate(initial_state, SECONDS_PER_HOUR, &dynamics, &ctx, &opts)
        .expect("Propagation failed");
    let dense = result.dense.expect("Dense output missing");

    for (i, seg) in dense.segments.iter().enumerate() {
        // Evaluate at start
        let y_start_eval = seg.eval(seg.t_start).expect("Eval failed");
        assert_eq!(
            y_start_eval.position_km, seg.y_start.position_km,
            "Start position bit-exactly fail at step {}",
            i
        );
        assert_eq!(
            y_start_eval.velocity_km_s, seg.y_start.velocity_km_s,
            "Start velocity bit-exactly fail at step {}",
            i
        );

        // Evaluate at end
        let y_end_eval = seg.eval(seg.t_end()).expect("Eval failed");
        let next_point = &result.points[i + 1];

        // Check if bit-exact with the point recorded at step end
        assert_eq!(
            y_end_eval.position_km.x, next_point.position_km[0],
            "End position X bit-exactly fail at step {}",
            i
        );
        assert_eq!(
            y_end_eval.position_km.y, next_point.position_km[1],
            "End position Y bit-exactly fail at step {}",
            i
        );
        assert_eq!(
            y_end_eval.position_km.z, next_point.position_km[2],
            "End position Z bit-exactly fail at step {}",
            i
        );
    }
}

#[test]
fn test_dense_output_matches_analytic_circular_orbit() {
    let mu: f64 = 398600.4418;
    let r_mag: f64 = 7000.0;
    let v_mag: f64 = (mu / r_mag).sqrt();
    #[allow(clippy::disallowed_methods)] // literal exponent
    let n = (mu / r_mag.powi(3)).sqrt();

    let initial_state = CartesianState {
        epoch_tdb_seconds: 0.0,
        position_km: Vector3::new(r_mag, 0.0, 0.0),
        velocity_km_s: Vector3::new(0.0, v_mag, 0.0),
    };

    let force = TwoBodyGravity::default();
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let integrator = DP54;
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1e-12;
    opts.rel_tol = 1e-12;
    opts.dense_output = true;

    let t_end = SECONDS_PER_HOUR;
    let result = integrator
        .propagate(initial_state, t_end, &dynamics, &ctx, &opts)
        .expect("Propagation failed");
    let dense = result.dense.expect("Dense output missing");

    // Evaluate at 50 intermediate times
    for i in 0..=50 {
        let t = (i as f64) / 50.0 * t_end;
        let interpolated = dense.eval(t).expect("Interpolation failed");

        // Analytical circular orbit
        let theta = n * t;
        let expected_pos = Vector3::new(r_mag * libm::cos(theta), r_mag * libm::sin(theta), 0.0);
        let expected_vel = Vector3::new(-v_mag * libm::sin(theta), v_mag * libm::cos(theta), 0.0);

        let pos_err = (interpolated.position_km - expected_pos).norm();
        let vel_err = (interpolated.velocity_km_s - expected_vel).norm();

        // Interpolation error should be bounded by tolerance (approx)
        // Actually, DP54 with 1e-12 should be very accurate.
        assert!(
            pos_err < 1e-7,
            "Position error too large at t={}: {}",
            t,
            pos_err
        );
        assert!(
            vel_err < 1e-10,
            "Velocity error too large at t={}: {}",
            t,
            vel_err
        );
    }
}

#[test]
fn test_dense_output_elliptic_orbit_invariants() {
    let mu: f64 = 398600.4418;
    let initial_state = CartesianState {
        epoch_tdb_seconds: 0.0,
        position_km: Vector3::new(7000.0, 0.0, 0.0),
        velocity_km_s: Vector3::new(0.0, 8.5, 0.0),
    };

    let initial_energy =
        initial_state.velocity_km_s.norm_squared() / 2.0 - mu / initial_state.position_km.norm();

    let force = TwoBodyGravity::default();
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let integrator = DP54;
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1e-12;
    opts.rel_tol = 1e-12;
    opts.dense_output = true;

    let t_end = 5000.0;
    let result = integrator
        .propagate(initial_state, t_end, &dynamics, &ctx, &opts)
        .expect("Propagation failed");
    let dense = result.dense.expect("Dense output missing");

    // Evaluate at many times and check energy conservation
    for i in 0..=100 {
        let t = (i as f64) / 100.0 * t_end;
        let y = dense.eval(t).expect("Interpolation failed");

        let energy = y.velocity_km_s.norm_squared() / 2.0 - mu / y.position_km.norm();
        let energy_err = (energy - initial_energy).abs();

        // Energy drift should be small even at interpolated points
        assert!(
            energy_err < 1e-8,
            "Energy drift too large at t={}: {}",
            t,
            energy_err
        );
    }
}

#[test]
fn test_dense_output_monotonic_continuity() {
    let mu: f64 = MU_EARTH_DEFAULT;
    let r_mag: f64 = 7000.0;
    let v_mag: f64 = (mu / r_mag).sqrt();

    let initial_state = CartesianState {
        epoch_tdb_seconds: 0.0,
        position_km: Vector3::new(r_mag, 0.0, 0.0),
        velocity_km_s: Vector3::new(0.0, v_mag, 0.0),
    };

    let force = TwoBodyGravity::default();
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let integrator = DP54;
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = 1e-10;
    opts.rel_tol = 1e-10;
    opts.dense_output = true;

    let t_end = 10000.0;
    let result = integrator
        .propagate(initial_state, t_end, &dynamics, &ctx, &opts)
        .expect("Propagation failed");
    let dense = result.dense.expect("Dense output missing");

    for i in 0..=1000 {
        let t = (i as f64) / 1000.0 * t_end;
        let _y = dense.eval(t).expect("Interpolation failed");
    }

    // Check boundaries specifically
    for i in 0..dense.segments.len() - 1 {
        let t_boundary = dense.segments[i].t_end();
        let y_left = dense.segments[i].eval(t_boundary).unwrap();
        let y_right = dense.segments[i + 1].eval(t_boundary).unwrap();

        let jump_pos = (y_left.position_km - y_right.position_km).norm();
        let jump_vel = (y_left.velocity_km_s - y_right.velocity_km_s).norm();

        assert!(
            jump_pos < 1e-11,
            "Boundary jump pos too large at t={}: {}",
            t_boundary,
            jump_pos
        );
        assert!(
            jump_vel < 1e-13,
            "Boundary jump vel too large at t={}: {}",
            t_boundary,
            jump_vel
        );
    }
}

#[test]
fn dense_output_coverage_and_range_errors_in_both_directions() {
    let force = TwoBodyGravity::default();
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let integrator = DP54;
    let ctx = PropagationContext::default();
    let mut opts = IntegratorOptions::default();
    opts.dense_output = true;

    for (start, end) in [(100.0, 200.0), (200.0, 100.0)] {
        let initial_state = CartesianState::new(start, [7000.0, 0.0, 0.0], [0.0, 7.5, 0.0]);
        let result = integrator
            .propagate(initial_state, end, &dynamics, &ctx, &opts)
            .expect("Propagation failed");
        let dense = result.dense.expect("Dense output missing");

        assert_eq!(dense.coverage_tdb_seconds(), Some((100.0, 200.0)));
        let (t_min, t_max) = dense.coverage_tdb_seconds().unwrap();
        assert_eq!(dense.eval(start), Ok(initial_state));
        assert_eq!(dense.eval(end), Ok(result.final_state));
        assert!(dense.eval(150.0).is_ok());

        let lower_limit = t_min - 1e-7;
        let upper_limit = t_max + 1e-7;
        for t in [lower_limit, upper_limit] {
            assert!(matches!(
                dense.eval(t),
                Err(DenseOutputError::SegmentOutOfRange { .. })
            ));
        }
        for t in [lower_limit.next_down(), upper_limit.next_up()] {
            assert_eq!(
                dense.eval(t),
                Err(DenseOutputError::OutputOutOfRange { t, t_min, t_max })
            );
        }
    }
}

#[test]
fn empty_dense_output_has_no_coverage() {
    let dense = DenseOutput::default();
    assert_eq!(dense.coverage_tdb_seconds(), None);
    assert_eq!(dense.eval(0.0), Err(DenseOutputError::Empty));
}

const MU_EARTH_DEFAULT: f64 = 398600.4418;

#[test]
fn dense_preserves_tiny_quadratic_displacement() {
    use sidereon_core::astro::integrators::tableau::DP54Tableau;
    use sidereon_core::astro::propagator::dense_output::DenseSegment;
    use sidereon_core::astro::state::StateDerivative;

    for h in [1e-20_f64, -1e-20] {
        let a = 1e300;
        let start = CartesianState::new(0.0, [0.0; 3], [0.0; 3]);
        let end = CartesianState::new(h, [a * h * h * 0.5, 0.0, 0.0], [a * h, 0.0, 0.0]);
        let stages = DP54Tableau::default()
            .c
            .map(|c| StateDerivative::new(Vector3::x() * (a * (h * c)), Vector3::x() * a));
        let segment = DenseSegment::from_dp54_stages(0.0, h, start, end, &stages);
        let output = DenseOutput {
            segments: vec![segment.clone()],
        };
        let t = h * 1e-200;
        for query in [segment.eval(t), output.eval(t)] {
            let state = query.unwrap();
            // mpmath 1.4.1: a*t^2/2 = 5.00000000000000019e-141.
            // The absolute sum of c_i P_i1 is < 12, the higher powers
            // contribute < 1e-198 relative. Allow 24 operations per term
            // and a factor two for the quadratic coefficient 1/2.
            assert!((state.position_km.x / 5e-141 - 1.0).abs() <= 2.0 * 12.0 * 24.0 * f64::EPSILON);
            assert!((state.velocity_km_s.x / (a * t) - 1.0).abs() <= 8.0 * f64::EPSILON);
        }
    }
}

#[test]
fn dense_tiny_segments_use_the_full_signed_fraction() {
    use sidereon_core::astro::propagator::dense_output::DenseSegment;
    use sidereon_core::astro::state::StateDerivative;

    for h in [-1.0e-20_f64, 1.0e-20] {
        let start = CartesianState::new(0.0, [0.0; 3], [1.0, 0.0, 0.0]);
        let end = CartesianState::new(h, [h, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let rates = [StateDerivative {
            dpos_km_s: Vector3::x(),
            dvel_km_s2: Vector3::zeros(),
        }; 7];
        let segment = DenseSegment::from_dp54_stages(0.0, h, start, end, &rates);
        let output = DenseOutput {
            segments: vec![segment.clone()],
        };
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, h * 2.0] {
            assert!(segment.eval(invalid).is_err());
            assert!(output.eval(invalid).is_err());
        }
        assert!(
            matches!(segment.eval(h * 2.0), Err(DenseOutputError::SegmentOutOfRange { theta, .. }) if theta.to_bits() == 0.0_f64.to_bits())
        );
        for query in [segment.eval(0.0), output.eval(0.0)] {
            assert_eq!(query.unwrap().position_km.x.to_bits(), 0.0_f64.to_bits());
        }
        for query in [segment.eval(h), output.eval(h)] {
            assert_eq!(query.unwrap().position_km.x.to_bits(), h.to_bits());
        }
        // At theta=1/2, mpmath 1.4.1 gives 0.5000000000000001 from the
        // represented coefficients. The absolute polynomial terms sum to
        // less than 10 and the seven absolute stage weights to less than 1.
        // Three additions per weight, the stage sum and scaling cost < 32 eps.
        let expected_fraction = 0.500_000_000_000_000_1;
        for query in [segment.eval(h * 0.5), output.eval(h * 0.5)] {
            assert!(
                (query.unwrap().position_km.x / h - expected_fraction).abs() <= 32.0 * f64::EPSILON
            );
        }
    }
}

#[test]
fn dense_segment_refuses_nonfinite_interior_state() {
    use sidereon_core::astro::propagator::dense_output::DenseSegment;
    use sidereon_core::astro::state::StateDerivative;

    let start = CartesianState::new(0.0, [0.0; 3], [0.0; 3]);
    let end = CartesianState::new(1.0, [0.0; 3], [0.0; 3]);
    let mut rates = [StateDerivative {
        dpos_km_s: Vector3::zeros(),
        dvel_km_s2: Vector3::zeros(),
    }; 7];
    rates[2].dvel_km_s2.x = f64::INFINITY;
    let segment = DenseSegment::from_dp54_stages(0.0, 1.0, start, end, &rates);
    assert!(segment.eval(0.5).is_err());
    assert_eq!(segment.eval(0.0).unwrap(), start);
    assert_eq!(segment.eval(1.0).unwrap(), end);
}
