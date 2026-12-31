#![no_main]

use std::sync::{Arc, OnceLock};

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::events::eclipse::{EarthShadowModel, ShadowFunction};
use sidereon_core::astro::forces::{
    CompositeForceModel, EmpiricalHarmonic, EmpiricalRtnAcceleration, ForceModel, RtnAxis,
    SolarRadiationPressure, ThirdBodyGravity, TwoBodyGravity, ZonalGravity,
};
use sidereon_core::astro::frames::{Iers2010EarthOrientationProvider, Iers2010EopSample};
use sidereon_core::astro::propagator::{
    propagate_variational, ForceModelComponents, ForceModelKind, IntegrationMethod, IntegratorKind,
    IntegratorOptions, PropagationContext, VariationalEpoch, VariationalEquations,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::model::{Instant, TimeScale};
use sidereon_core::astro::time::ValidityMode;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::orbit_determination::{
    fit_inertial_orbit_parameters, fit_inertial_orbit_parameters_with_formal_covariance,
    fit_inertial_orbit_parameters_with_formal_covariance_and_validity,
    fit_sp3_ecef_orbit_parameters_with_formal_covariance,
    fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity, FormalOrbitParameterFit,
    InertialPositionSample, NormalizedQrOptions, OrbitParameterCovariance, OrbitParameterEstimator,
    OrbitParameterFit, OrbitParameterFitOptions,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

#[derive(Debug, Arbitrary)]
struct Input {
    epoch_s: f64,
    position: [f64; 3],
    velocity: [f64; 3],
    term_bits: u16,
    coefficients: [f64; 9],
    cr: f64,
    area_to_mass: f64,
    span_s: f64,
    integrator: bool,
    options: [f64; 3],
    selection_bits: u16,
    samples: Vec<([f64; 3], i16)>,
    fit_options: [f64; 3],
    iterations: u8,
    method: u8,
}

fn finite3(values: impl IntoIterator<Item = f64>) -> bool {
    values.into_iter().all(f64::is_finite)
}

/// Bit `index` of `bits`, false past its width.
fn bit(bits: u16, index: usize) -> bool {
    u32::try_from(index)
        .ok()
        .and_then(|shift| bits.checked_shr(shift))
        .is_some_and(|value| value & 1 == 1)
}

fn check_fit(fit: &OrbitParameterFit) {
    assert!(fit.initial_state.epoch_tdb_seconds.is_finite());
    assert!(fit.condition_number >= 0.0);
    assert!(finite3(fit.initial_state.position_km.iter().copied()));
    assert!(finite3(fit.initial_state.velocity_km_s.iter().copied()));
    assert!(fit.force_parameters.iter().all(|p| p.value.is_finite()));
    let stats = fit.residual_stats;
    assert_eq!(stats.n, fit.residuals.len());
    assert!(finite3([
        stats.radial_rms_m,
        stats.along_rms_m,
        stats.cross_rms_m,
        stats.rms_3d_m,
        fit.seed_rms_3d_m
    ]));
    assert!(fit.residuals.iter().all(|r| finite3([
        r.radial_m,
        r.along_m,
        r.cross_m,
        r.elapsed_tt_s,
        r.epoch_tdb_j2000_s
    ])));
    assert!(fit
        .residuals
        .windows(2)
        .all(|w| w[0].elapsed_tt_s <= w[1].elapsed_tt_s));
    if let OrbitParameterCovariance::Estimated {
        matrix,
        correlation,
        variance_factor,
        ..
    } = &fit.covariance
    {
        assert!(variance_factor.is_finite() && *variance_factor >= 0.0);
        assert!(finite3(matrix.iter().copied()));
        assert!(finite3(correlation.iter().copied()));
    }
}

fn check_formal(formal: FormalOrbitParameterFit) {
    let fit = &formal.fit;
    check_fit(fit);
    assert_eq!(formal.sigma("unknown"), None);
    assert_eq!(formal.correlation("unknown", "unknown"), None);
    if let Some(cov) = &formal.formal_covariance {
        let n = fit.parameter_names.len();
        assert_eq!(cov.matrix.shape(), (n, n));
        assert_eq!(cov.correlation.shape(), (n, n));
        assert!(finite3(cov.matrix.iter().copied()));
        assert!(finite3(cov.correlation.iter().copied()));
        assert_eq!(
            (3 * fit.residuals.len()).checked_sub(n),
            Some(cov.degrees_of_freedom)
        );
        assert_eq!(cov.variance_factor.is_none(), cov.degrees_of_freedom == 0);
        if let Some(factor) = cov.variance_factor {
            assert!(factor.is_finite() && factor >= 0.0);
        } else {
            assert!(matches!(
                fit.covariance,
                OrbitParameterCovariance::Unbounded
            ));
        }
        for name in &fit.parameter_names {
            let sigma = formal.sigma(name).expect("formal parameter sigma");
            assert!(sigma.is_finite() && sigma >= 0.0);
            let correlation = formal
                .correlation(name, name)
                .expect("formal parameter correlation");
            assert_eq!(correlation.to_bits(), 1.0_f64.to_bits());
        }
    } else {
        for name in &fit.parameter_names {
            assert_eq!(formal.sigma(name), None);
            assert_eq!(formal.correlation(name, name), None);
        }
    }
}

fn check_formal_fits(
    input: &Input,
    samples: &[InertialPositionSample],
    satellite: GnssSatelliteId,
) {
    let mut options = OrbitParameterFitOptions::default();
    options.estimator = OrbitParameterEstimator::NormalizedQr(NormalizedQrOptions::default());
    options.force_model = ForceModelKind::TwoBody {
        mu_km3_s2: 398_600.4418,
    };
    options.max_iterations = 5;
    options.integrator_options.max_steps = 128;
    options.integrator_options.method = Some(match input.method % 3 {
        0 => IntegrationMethod::RungeKutta4,
        1 => IntegrationMethod::DormandPrince54,
        _ => IntegrationMethod::DormandPrince853,
    });
    let epoch =
        |elapsed| Instant::from_nanos(TimeScale::Tt, (831_902_400 + elapsed) * 1_000_000_000);
    let radius: f64 = 26_560_000.0;
    let angular_rate = (3.986_004_418e14 / radius.powi(3)).sqrt();
    let nominal: Vec<_> = (0..2 + i128::from(input.iterations % 5))
        .map(|i| {
            let t = 180 * i;
            let (s, c) = (angular_rate * t as f64).sin_cos();
            InertialPositionSample {
                epoch: epoch(t),
                position_gcrf_m: [
                    radius * c,
                    radius * s,
                    f64::from(input.method) * 0.01 * i as f64,
                ],
            }
        })
        .collect();
    if let Ok(fit) =
        fit_inertial_orbit_parameters_with_formal_covariance(&nominal, satellite, None, &options)
    {
        check_formal(fit);
    }
    let mut varied_options = options.clone();
    if let OrbitParameterEstimator::NormalizedQr(qr) = &mut varied_options.estimator {
        qr.position_tolerance_m = (input.method & 16 != 0).then_some(input.fit_options[0]);
        qr.qr_threshold = input.fit_options[1];
        qr.covariance_threshold = input.fit_options[2];
    }
    if let Ok(fit) = fit_inertial_orbit_parameters_with_formal_covariance_and_validity(
        samples,
        satellite,
        None,
        &varied_options,
        ValidityMode::Permissive,
    ) {
        check_formal(fit.value);
    }

    if input.method & 4 != 0 {
        static PRODUCT: OnceLock<Sp3> = OnceLock::new();
        let product = PRODUCT.get_or_init(|| Sp3::parse(include_bytes!(
            "../../crates/sidereon-core/tests/fixtures/sp3/COD0OPSFIN_20261200945_02H30M_15M_ORB_trim.SP3"
        )).expect("COD GPS arc"));
        let satellite = *product
            .states_at(0)
            .expect("first GPS epoch")
            .keys()
            .next()
            .expect("GPS record");
        let eop = [61_159, 61_160, 61_161, 61_162].map(|mjd_utc| Iers2010EopSample {
            mjd_utc,
            xp_arcsec: 0.1,
            yp_arcsec: 0.2,
            ut1_minus_utc_s: 0.01,
            lod_s: 0.0,
            dx_arcsec: 0.0,
            dy_arcsec: 0.0,
            pole_rates_rad_s: None,
        });
        let provider = Iers2010EarthOrientationProvider::new(eop.into()).expect("EOP series");
        let result = if input.method & 8 == 0 {
            fit_sp3_ecef_orbit_parameters_with_formal_covariance(
                product, satellite, &provider, None, &options,
            )
        } else {
            let provider = provider.with_validity(ValidityMode::Permissive);
            fit_sp3_ecef_orbit_parameters_with_formal_covariance_and_validity(
                product,
                satellite,
                &provider,
                None,
                &options,
                ValidityMode::Permissive,
            )
            .map(|fit| fit.value)
        };
        if let Ok(fit) = result {
            check_formal(fit);
        }
    }
}

// Force-model partials, variational propagation and the force-parameter fit
// on arbitrary states, parameters, options and observations: finite results
// or typed errors, never a panic, a non-finite output or a long run.
fuzz_target!(|input: Input| {
    let state = CartesianState::new(input.epoch_s, input.position, input.velocity);
    let ctx = PropagationContext::default();

    let mut empirical = EmpiricalRtnAcceleration::new();
    for (index, (axis, harmonic)) in RtnAxis::ALL
        .into_iter()
        .flat_map(|axis| EmpiricalHarmonic::ALL.into_iter().map(move |h| (axis, h)))
        .enumerate()
    {
        if bit(input.term_bits, index) {
            if let Ok(model) = empirical.with_term(axis, harmonic, input.coefficients[index]) {
                empirical = model;
            }
        }
    }
    // Bits 9, 10, and 11, past the nine empirical terms, select lunar
    // occultation, the Earth figure, and the shadow function.
    let earth_shadow_model = if bit(input.term_bits, 10) {
        EarthShadowModel::Wgs84Oblate
    } else {
        EarthShadowModel::Spherical
    };
    let srp = SolarRadiationPressure::new(input.cr, input.area_to_mass)
        .ok()
        .map(|srp| {
            let srp = srp.with_earth_shadow_model(earth_shadow_model);
            if bit(input.term_bits, 11) {
                srp.with_shadow_function(ShadowFunction::Conical)
            } else {
                srp.with_moon_eclipse(bit(input.term_bits, 9))
            }
        });

    // Partials of every closed-form model at caller-supplied parameters.
    let mut models: Vec<Box<dyn ForceModel>> = vec![
        Box::new(TwoBodyGravity::default()),
        Box::new(ZonalGravity::earth_j2_through_j6()),
        Box::new(ThirdBodyGravity::default()),
        Box::new(empirical),
    ];
    if let Some(srp) = srp {
        models.push(Box::new(srp));
    }
    for model in &models {
        if let Ok(acceleration) = model.acceleration(&state, &ctx) {
            assert!(finite3(acceleration.iter().copied()), "{acceleration:?}");
        }
        let parameters: Vec<f64> = (0..model.parameter_count())
            .map(|index| input.coefficients[index % 9] * if index == 0 { 1.0e12 } else { 1.0 })
            .collect();
        if let Ok(acceleration) = model.acceleration_with_parameters(&parameters, &state, &ctx) {
            assert!(finite3(acceleration.iter().copied()), "{acceleration:?}");
        }
        if let Ok(partials) = model.acceleration_partials(&parameters, &state, &ctx) {
            assert!(
                finite3(partials.wrt_position.iter().copied()),
                "{partials:?}"
            );
            assert!(
                finite3(partials.wrt_velocity.iter().copied()),
                "{partials:?}"
            );
        }
        if let Ok(partials) = model.parameter_partials(&parameters, &state, &ctx) {
            assert_eq!(partials.len(), parameters.len());
            assert!(
                partials.iter().all(|p| finite3(p.iter().copied())),
                "{partials:?}"
            );
        }
    }

    // Variational propagation over a bounded number of steps.
    let mut composite = CompositeForceModel::new();
    composite.add(Box::new(TwoBodyGravity::default()));
    composite.add(Box::new(empirical));
    let values: Vec<f64> = composite.parameters().iter().map(|p| p.value).collect();
    let selected: Vec<usize> = (0..values.len())
        .filter(|&index| bit(input.selection_bits, index))
        .collect();
    let mut options = IntegratorOptions::default();
    options.max_steps = 64;
    // RK4 refuses stated tolerances, and Dormand-Prince 8(5,3) a stated
    // relative tolerance or initial step.
    let integrator = if input.integrator {
        options.initial_step = input.options[2];
        IntegratorKind::Rk4
    } else {
        options.abs_tol = input.options[0];
        IntegratorKind::Dp54
    };
    if bit(input.selection_bits, 6) {
        options.rel_tol = input.options[1];
    }
    let equations = VariationalEquations {
        force: &composite,
        parameters: &values,
        sensitivity_parameters: &selected,
    };
    // An epoch from the TDB seconds, and the same TDB with the span taken as
    // the elapsed TT, which the propagator refuses when the two disagree.
    let epochs = [
        VariationalEpoch::from_tdb_seconds(input.epoch_s, input.epoch_s + input.span_s),
        VariationalEpoch {
            tdb_j2000_s: input.epoch_s + input.span_s,
            elapsed_tt_s: input.span_s,
        },
    ];
    if let Ok(states) =
        propagate_variational(state, &epochs, &equations, integrator, &options, &ctx)
    {
        for propagated in &states {
            assert!(finite3(propagated.state.position_km.iter().copied()));
            assert!(finite3(propagated.state.velocity_km_s.iter().copied()));
            assert!(finite3(propagated.state_transition.iter().copied()));
            assert!(finite3(propagated.sensitivity.iter().copied()));
        }
    }

    // A fit of a few arbitrary observations with bounded work.
    let samples: Vec<InertialPositionSample> = input
        .samples
        .iter()
        .take(6)
        .map(|(position, offset)| InertialPositionSample {
            epoch: Instant::from_nanos(
                TimeScale::Tt,
                (831_902_400 + i128::from(*offset) * 60) * 1_000_000_000,
            ),
            position_gcrf_m: *position,
        })
        .collect();
    let mut fit_options = OrbitParameterFitOptions::default();
    fit_options.force_model = ForceModelKind::composite(ForceModelComponents {
        two_body_mu_km3_s2: Some(398_600.4418),
        solar_radiation_pressure: srp,
        ..ForceModelComponents::default()
    });
    fit_options.additional_forces = vec![Arc::new(empirical)];
    fit_options.estimated_parameters = composite
        .parameters()
        .into_iter()
        .zip(0_usize..)
        .filter(|&(_, index)| bit(input.selection_bits, index + 7))
        .map(|(parameter, _)| parameter.name)
        .collect();
    if srp.is_some() && bit(input.selection_bits, 0) {
        fit_options
            .estimated_parameters
            .push(SolarRadiationPressure::CR_PARAMETER.to_string());
    }
    fit_options.observation_sigma_m = input.fit_options[0];
    fit_options.convergence_threshold = input.fit_options[1];
    fit_options.max_condition_number = input.fit_options[2];
    fit_options.max_iterations = usize::from(input.iterations % 4);
    fit_options.integrator_options.max_steps = 200;
    let satellite = GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite");
    if let Ok(fit) = fit_inertial_orbit_parameters(&samples, satellite, None, &fit_options) {
        check_fit(&fit);
    }
    check_formal_fits(&input, &samples, satellite);
});
