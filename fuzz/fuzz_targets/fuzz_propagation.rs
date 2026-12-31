#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::*;
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::{
    covariance::Covariance6,
    error::PropagationError,
    forces::TwoBodyGravity,
    integrators::{DormandPrince853, Integrator, DP54, RK4},
    math::least_squares::{NetlibNumerics, SolveOptions},
    propagator::{
        api::{IntegratorOptions, PropagationContext},
        ForceModelKind, IntegrationMethod, IntegratorKind, OrbitalDynamics, StatePropagator,
    },
    sgp4::{ElementSet, JulianDate, MinutesSinceEpoch, OpsMode, Satellite},
    CartesianState,
};
use sidereon_core::orbit::{self, CalendarEpoch, EcefSample, Elements, Frame, Model};

#[derive(Debug, Arbitrary)]
struct Input {
    epoch_s: f64,
    pos: [f64; 3],
    vel: [f64; 3],
    t_end: f64,
    opts: [f64; 5],
    opt_bits: [u8; 5],
    cov_diag: [f64; 6],
    sgp4: [f64; 11],
    year: i32,
    day: f64,
    catalog: u32,
    orbit_scalars: [f64; 12],
    samples_xyz: Vec<[f64; 3]>,
    samples_sec: Vec<f64>,
    scale: u8,
    frame: u8,
}

fn integrator_options(input: &Input) -> IntegratorOptions {
    let mut opts = IntegratorOptions::default();
    opts.abs_tol = input.opts[0];
    opts.rel_tol = input.opts[1];
    opts.min_step = input.opts[2];
    opts.max_step = bounded_positive_or_raw(input.opts[3], 1.0, 600.0);
    opts.initial_step = bounded_positive_or_raw(input.opts[4], 1.0, 120.0);
    opts.max_steps = bounded_usize(input.opt_bits[0], 1, 32) as u32;
    opts.dense_output = input.opt_bits[1] & 1 == 1;
    opts.method = match (input.opt_bits[4] >> 1) % 5 {
        0 => Some(IntegrationMethod::Automatic),
        1 => Some(IntegrationMethod::RungeKutta4),
        2 => Some(IntegrationMethod::DormandPrince54),
        3 => Some(IntegrationMethod::DormandPrince853),
        _ => None,
    };
    opts
}

/// `opts` with the fields that RK4 does not read, and refuses, at their defaults.
fn rk4_options(opts: IntegratorOptions) -> IntegratorOptions {
    let defaults = IntegratorOptions::default();
    opts.with_abs_tol(defaults.abs_tol)
        .with_rel_tol(defaults.rel_tol)
        .with_min_step(defaults.min_step)
        .with_max_step(defaults.max_step)
}

/// The same for Dormand-Prince 8(5,3).
fn dp853_options(opts: IntegratorOptions) -> IntegratorOptions {
    let defaults = IntegratorOptions::default();
    opts.with_rel_tol(defaults.rel_tol)
        .with_initial_step(defaults.initial_step)
}

fn elements(input: &Input) -> ElementSet {
    ElementSet {
        epoch: JulianDate(input.year as f64, input.day),
        bstar: input.sgp4[0],
        mean_motion_dot: Some(input.sgp4[1]),
        mean_motion_double_dot: Some(input.sgp4[2]),
        eccentricity: input.sgp4[3],
        argument_of_perigee_deg: input.sgp4[4],
        inclination_deg: input.sgp4[5],
        mean_anomaly_deg: input.sgp4[6],
        mean_motion_rev_per_day: input.sgp4[7],
        right_ascension_deg: input.sgp4[8],
        catalog_number: Some(input.catalog),
        omm_epoch_days: None,
    }
}

fn calendar(input: &Input, idx: usize) -> CalendarEpoch {
    CalendarEpoch::new(
        2020 + (idx as i32),
        1,
        1,
        0,
        0,
        input
            .samples_sec
            .get(idx)
            .copied()
            .unwrap_or(input.orbit_scalars[0]),
    )
}

fn reduced_elements(input: &Input) -> Elements {
    Elements {
        model: if input.opt_bits[2] & 1 == 0 {
            Model::CircularSecular
        } else {
            Model::EccentricSecular
        },
        epoch: calendar(input, 0),
        a_m: input.orbit_scalars[0],
        e: input.orbit_scalars[1],
        i_rad: input.orbit_scalars[2],
        raan_rad: input.orbit_scalars[3],
        raan_rate_rad_s: input.orbit_scalars[4],
        raan_rate_j2_rad_s: input.orbit_scalars[5],
        arg_lat_rad: input.orbit_scalars[6],
        mean_motion_rad_s: input.orbit_scalars[7],
        h: input.orbit_scalars[8],
        k: input.orbit_scalars[9],
        arg_perigee_rad: input.orbit_scalars[10],
    }
}

/// Largest |minutes since epoch| given to SGP4 without a step budget.
const SGP4_UNBUDGETED_MINUTES: f64 = 1.0e7;
/// Resonance integrator steps allowed for the full fuzzed time.
const SGP4_FUZZ_STEP_BUDGET: u64 = 20_000;

fuzz_target!(|data: &[u8]| {
    let Some(input) = fuzz_input::<Input>(data) else {
        return;
    };

    let opts = integrator_options(&input);
    let dp853 = DormandPrince853::new(opts.min_step, opts.max_step, opts.max_steps as usize);
    let times = [
        input.epoch_s,
        input.epoch_s.midpoint(input.t_end),
        input.t_end,
    ];
    if let Ok(states) = dp853.integrate(
        input.epoch_s,
        &input.pos,
        &times,
        &[opts.abs_tol; 3],
        &[opts.rel_tol; 3],
        |_, _, out| {
            out.copy_from_slice(&input.vel);
            Ok(())
        },
    ) {
        assert_eq!(states.len(), times.len());
        assert_eq!(states[0].as_slice(), input.pos);
        for state in &states {
            assert_eq!(state.len(), 3);
            assert_all_finite("DormandPrince853::integrate", state.iter().copied());
        }
    }
    let state = CartesianState::new(input.epoch_s, input.pos, input.vel);
    let force_model = if input.opt_bits[3] & 1 == 0 {
        ForceModelKind::TwoBody {
            mu_km3_s2: input.sgp4[9],
        }
    } else {
        ForceModelKind::TwoBodyJ2 {
            mu_km3_s2: input.sgp4[9],
            re_km: input.sgp4[10],
            j2: input.orbit_scalars[11],
        }
    };
    let integrator = if input.opt_bits[4] & 1 == 0 {
        IntegratorKind::Rk4
    } else {
        IntegratorKind::Dp54
    };
    // Some inputs keep a field that the method refuses.
    let propagator_options = match (opts.method, integrator) {
        _ if input.opt_bits[1] & 6 == 6 => opts,
        (Some(IntegrationMethod::RungeKutta4), _)
        | (None | Some(IntegrationMethod::Automatic), IntegratorKind::Rk4) => rk4_options(opts),
        (Some(IntegrationMethod::DormandPrince853), _)
        | (Some(IntegrationMethod::Automatic), IntegratorKind::Dp54) => dp853_options(opts),
        _ => opts,
    };
    let propagator = StatePropagator {
        initial: state,
        force_model,
        integrator,
        options: propagator_options,
        drag: None,
        space_weather: None,
    };
    if let Ok(result) = propagator.propagate_to(input.t_end) {
        let forward = input.t_end >= input.epoch_s;
        assert!(result.points.windows(2).all(|pair| {
            let [from, to] = [pair[0].epoch_tdb_seconds, pair[1].epoch_tdb_seconds];
            if forward {
                from <= to
            } else {
                from >= to
            }
        }));
        assert_success("StatePropagator::propagate_to", result);
    }
    assert_ok_finite_or_err(
        "StatePropagator::state_transition_matrix_for_span",
        propagator.state_transition_matrix_for_span(bounded_abs_or_raw(input.t_end, 60.0)),
    );
    let epochs = [
        input.epoch_s,
        input.epoch_s + bounded_abs_or_raw(input.t_end, 60.0),
    ];
    assert_ok_finite_or_err("StatePropagator::ephemeris", propagator.ephemeris(&epochs));
    if let Ok(cov) = Covariance6::from_diagonal(input.cov_diag) {
        assert_ok_finite_or_err(
            "StatePropagator::propagate_state_with_covariance",
            propagator.propagate_state_with_covariance(cov, bounded_abs_or_raw(input.t_end, 30.0)),
        );
    }

    let force = TwoBodyGravity { mu: input.sgp4[9] };
    let dynamics = OrbitalDynamics {
        force_model: &force,
    };
    let ctx = PropagationContext::default();
    for (method, result) in [
        (
            IntegrationMethod::RungeKutta4,
            RK4.propagate(state, input.t_end, &dynamics, &ctx, &rk4_options(opts)),
        ),
        (
            IntegrationMethod::DormandPrince54,
            DP54.propagate(state, input.t_end, &dynamics, &ctx, &opts),
        ),
    ] {
        if ![None, Some(IntegrationMethod::Automatic), Some(method)].contains(&opts.method) {
            assert!(matches!(result, Err(PropagationError::InvalidInput(_))));
        } else {
            assert_ok_finite_or_err("Integrator::propagate", result);
        }
    }

    // A deep-space resonant orbit integrates in 720-minute steps from epoch,
    // so SGP4's cost grows with |t|; the unbudgeted calls take times within
    // 1e7 minutes (under 14 000 steps), and the full time goes through the
    // step-budgeted call.
    let elset = elements(&input);
    let t_sgp4 = if input.t_end.is_finite() {
        input
            .t_end
            .clamp(-SGP4_UNBUDGETED_MINUTES, SGP4_UNBUDGETED_MINUTES)
    } else {
        input.t_end
    };
    assert_ok_finite_or_err(
        "sgp4::propagate_elements",
        sidereon_core::astro::sgp4::propagate_elements(&elset, MinutesSinceEpoch(t_sgp4)),
    );
    assert_ok_finite_or_err(
        "sgp4::propagate_elements_with_opsmode",
        sidereon_core::astro::sgp4::propagate_elements_with_opsmode(
            &elset,
            MinutesSinceEpoch(t_sgp4),
            OpsMode::Afspc,
        ),
    );
    if let Ok(sat) = Satellite::from_elements(&elset) {
        assert_ok_finite_or_err(
            "Satellite::propagate",
            sat.propagate(MinutesSinceEpoch(t_sgp4)),
        );
        assert_ok_finite_or_err(
            "Satellite::propagate_with_step_budget",
            sat.propagate_with_step_budget(MinutesSinceEpoch(input.t_end), SGP4_FUZZ_STEP_BUDGET),
        );
        let JulianDate(epoch_whole, epoch_fraction) = sat.epoch_jd();
        let jd = JulianDate(input.sgp4[9], input.sgp4[10]);
        let minutes = (jd.0 - epoch_whole) * 1440.0 + (jd.1 - epoch_fraction) * 1440.0;
        if !(minutes.abs() > SGP4_UNBUDGETED_MINUTES) {
            assert_ok_finite_or_err("Satellite::propagate_jd", sat.propagate_jd(jd));
        }
    }

    let reduced = reduced_elements(&input);
    let scale = time_scale(input.scale);
    assert_ok_finite_or_err(
        "position_velocity_gcrs_at_offset",
        orbit::position_velocity_gcrs_at_offset(&reduced, input.t_end, scale),
    );
    let raw_samples: Vec<_> = input
        .samples_sec
        .iter()
        .copied()
        .zip(input.samples_xyz.iter().copied())
        .take(8)
        .collect();
    let mut seed = Elements {
        epoch: CalendarEpoch {
            year: 2026,
            month: 5,
            day: 13,
            hour: 0,
            minute: 0,
            second: 0.0,
        },
        a_m: 26.56e6,
        i_rad: 0.9,
        e: 0.0,
        h: 0.0,
        k: 0.0,
        mean_motion_rad_s: 1.46e-4,
        raan_rad: 0.7,
        raan_rate_rad_s: -8.0e-9,
        raan_rate_j2_rad_s: -8.0e-9,
        arg_lat_rad: 0.4,
        arg_perigee_rad: 0.0,
        model: reduced.model,
    };
    let nominal_samples: Vec<_> = (0..6)
        .map(|i| {
            let elapsed = 1200.0 * f64::from(i);
            let (mut position, _) = orbit::position_velocity_gcrs_at_offset(&seed, elapsed, scale)
                .expect("secular orbit state");
            position[0] += f64::from(input.opt_bits[i as usize % 5]) * 0.01;
            (elapsed, position)
        })
        .collect();
    seed.arg_lat_rad += 1.0e-7;
    let mut scales = [1.0e4, 1.0, 1.0, 1.0e-5, 0.1, 0.1, 1.0, 1.0e-4];
    let count = if seed.model == Model::CircularSecular {
        scales[4] = scales[6];
        scales[5] = scales[7];
        6
    } else {
        8
    };
    let mut solve_options = SolveOptions::default();
    solve_options.max_nfev = 8;
    if input.opt_bits[2] & 2 != 0 {
        scales[usize::from(input.opt_bits[1]) % count] = input.opts[0];
    }
    for (samples, initial) in [
        (raw_samples.as_slice(), &reduced),
        (nominal_samples.as_slice(), &seed),
    ] {
        if let Ok(fit) = orbit::fit_gcrs_trust_region(
            samples,
            initial,
            scale,
            &scales[..count],
            &solve_options,
            &NetlibNumerics,
        ) {
            assert!(fit.elements.a_m > 0.0 && (0.0..1.0).contains(&fit.elements.e));
            assert!((0.0..=std::f64::consts::PI).contains(&fit.elements.i_rad));
            assert_eq!(fit.stats.n_samples, samples.len());
            assert!(fit.stats.rms_m >= 0.0 && fit.stats.max_m >= 0.0);
            assert_success("fit_gcrs_trust_region", fit);
        }
    }
    let frame = if input.frame & 1 == 0 {
        Frame::Gcrs
    } else {
        Frame::Ecef
    };
    let query_epoch = calendar(&input, 1);
    assert_ok_finite_or_err(
        "orbit::position",
        orbit::position(&reduced, query_epoch, scale, frame),
    );
    assert_ok_finite_or_err(
        "orbit::position_velocity",
        orbit::position_velocity(&reduced, query_epoch, scale, frame),
    );
    let samples: Vec<EcefSample> = cap_vec(input.samples_xyz.clone(), 6)
        .into_iter()
        .enumerate()
        .map(|(idx, xyz)| EcefSample::new(calendar(&input, idx), xyz[0], xyz[1], xyz[2]))
        .collect();
    assert_ok_finite_or_err(
        "orbit::drift",
        orbit::drift(&reduced, &samples, scale, input.orbit_scalars[11]),
    );
    assert_ok_finite_or_err("orbit::fit", orbit::fit(&samples, scale));
    assert_ok_finite_or_err(
        "orbit::fit_with_model",
        orbit::fit_with_model(&samples, scale, reduced.model),
    );
});
